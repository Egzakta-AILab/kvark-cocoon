//! Work Order #3 (W1) Model Factory — Declarative Model Description (`model_spec.rs`).
//!
//! Describes a model architecture purely as data:
//! - layer graph (prelude / looped core / postlude or linear sequence of layer types),
//! - published checkpoint tensor-name mapping patterns,
//! - quantization & KV-cache scheme,
//! - tokenizer and chat-template family, and
//! - reusable block descriptors (`blocks::*`) from which engines are assembled.

use crate::blocks::{
    AttentionBlock, AttentionKind, DrafterKind, LmHeadBlock, MoeBlock, RmsNormBlock, RmsNormKind,
    RouterActivation, ShortConvBlock, TokenEmbeddingBlock,
};

/// Checkpoint quantization layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantScheme {
    Bf16,
    Fp8Block128,
    Bf16DenseFp8MoeBlock128,
    NvFp4Group16,
    MxFp4,
    MxFp8,
    Exl3,
}

/// Tokenizer / chat-template family identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemplateFamily {
    Qwen4,
    Qwen38,
    Inkling2,
    Gemma4,
    MuseGlimmer,
    DeepSeekV41,
    Mistral,
}

/// Per-layer mixing operator in the layer graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerMixerKind {
    None,
    DenseGqa,
    SlidingGqa { window: u32 },
    SparseIndexedGqa { index_topk: u32 },
    SparseIndexedQsa { block_size: u32, top_k_blocks: u32 },
    GatedDeltaNet,
    GatedDeltaProduct { num_householder: u32 },
    KimiDeltaAttention,
    LightningAttention,
    Mamba2 {
        num_heads: u32,
        head_dim: u32,
        ssm_state_size: u32,
        n_groups: u32,
        conv_kernel: u32,
    },
    RelativeBiasSinkGqa { window: u32 },
    LatentMla {
        kv_lora_rank: u32,
        qk_nope_head_dim: u32,
        qk_rope_head_dim: u32,
        v_head_dim: u32,
        index_topk: u32,
    },
    LatentMlaCsa2,
}

/// Per-layer feed-forward operator in the layer graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerFfnKind {
    None,
    DenseSwiGlu { intermediate_size: u32 },
    DenseGeGlu { intermediate_size: u32 },
    DenseSiTuGlu { intermediate_size: u32 },
    DenseClampedRelu2 { intermediate_size: u32 },
    DenseRelu2 { intermediate_size: u32 },
    RoutedMoe { num_experts: u32, top_k: u32, intermediate_size: u32, has_shared: bool },
}

/// One node in the declarative layer graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerNodeSpec {
    pub physical_layer: usize,
    pub mixer: LayerMixerKind,
    pub ffn: LayerFfnKind,
    pub is_block_boundary: bool,
}

/// Tensor-name mapping templates for loading directly from HF SafeTensors shards.
#[derive(Debug, Clone)]
pub struct TensorNameMap {
    pub embed_tokens: String,
    pub final_norm: String,
    pub lm_head: String,
    pub layer_prefix_fmt: String,
    pub attn_norm: String,
    pub mlp_norm: String,
    pub router_weight: String,
    pub router_bias: Option<String>,
}

/// Execution schedule over physical layers: supports sequential stacks and repeated shared-weight
/// looped stacks (e.g., Inkling-2 and looped transformer architectures per Amendment 2 S6.3).
/// Note: Model-description schema only; no new engine runtime work for looped models without controller sign-off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopSchedule {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub shared_weights: bool,
}

impl LoopSchedule {
    pub const fn sequential(num_layers: usize) -> Self {
        Self { core_start: num_layers, core_end: num_layers, num_passes: 1, shared_weights: false }
    }

    /// Express a contiguous physical stack `[core_start..core_end)` repeated `num_passes` times with shared weights.
    pub const fn shared_stack(core_start: usize, core_end: usize, num_passes: usize) -> Self {
        Self { core_start, core_end, num_passes, shared_weights: true }
    }

    /// Expand the physical layer indices visited in execution order.
    pub fn expanded_physical_layers(&self, num_physical: usize) -> Vec<usize> {
        if self.num_passes <= 1 || self.core_end <= self.core_start || self.core_end > num_physical {
            return (0..num_physical).collect();
        }
        let mut out = Vec::with_capacity(self.virtual_layers(num_physical));
        out.extend(0..self.core_start);
        for _ in 0..self.num_passes {
            out.extend(self.core_start..self.core_end);
        }
        out.extend(self.core_end..num_physical);
        out
    }

    /// Total virtual layer visits executed per forward step.
    pub const fn virtual_layers(&self, num_physical: usize) -> usize {
        if self.num_passes <= 1 || self.core_end <= self.core_start {
            num_physical
        } else {
            let core = self.core_end - self.core_start;
            (num_physical - core) + core * self.num_passes
        }
    }
}

/// Declarative speculative drafter attachment on a `ModelSpec` (Amendment 2 S6.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDrafterSpec {
    pub kind: DrafterKind,
    pub name: String,
    pub block_len: usize,
    pub tap_layers: Vec<usize>,
}

/// Complete declarative model specification assembled from reusable `blocks::*`.
#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub arch_id: &'static str,
    pub display_name: &'static str,
    pub template: TemplateFamily,
    pub quant: QuantScheme,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub rms_norm_eps: f32,
    pub embedding: TokenEmbeddingBlock,
    pub norm: RmsNormBlock,
    pub lm_head: LmHeadBlock,
    pub schedule: LoopSchedule,
    pub layers: Vec<LayerNodeSpec>,
    pub tensors: TensorNameMap,
    pub short_conv: Option<ShortConvBlock>,
    pub moe: Option<MoeBlock>,
    pub drafter: Option<ModelDrafterSpec>,
}

impl ModelSpec {
    /// Build a `ModelSpec` for `thinkingmachines/Inkling-2-Mini` from its parsed config.
    pub fn from_inkling2(cfg: &crate::inkling2::Inkling2Config) -> Self {
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let blk_span = cfg.n_layers_per_attn_res_block.max(1);
        for l in 0..cfg.num_hidden_layers {
            let mixer = if cfg.layer_is_full[l] {
                LayerMixerKind::RelativeBiasSinkGqa { window: 0 }
            } else {
                LayerMixerKind::RelativeBiasSinkGqa { window: cfg.sliding_window_size as u32 }
            };
            layers.push(LayerNodeSpec {
                physical_layer: l,
                mixer,
                ffn: LayerFfnKind::RoutedMoe {
                    num_experts: cfg.n_routed_experts as u32,
                    top_k: cfg.num_experts_per_tok as u32,
                    intermediate_size: cfg.intermediate_size as u32,
                    has_shared: false,
                },
                is_block_boundary: (l + 1) % blk_span == 0,
            });
        }
        Self {
            arch_id: "inkling2_loop_text",
            display_name: "Inkling-2-Mini",
            template: TemplateFamily::Inkling2,
            quant: QuantScheme::NvFp4Group16,
            hidden_size: cfg.hidden_size as u32,
            vocab_size: cfg.unpadded_vocab_size as u32,
            rms_norm_eps: cfg.rms_norm_eps,
            embedding: TokenEmbeddingBlock::new(cfg.vocab_size, cfg.hidden_size, 1.0),
            norm: RmsNormBlock::new(cfg.hidden_size as u32, cfg.rms_norm_eps, RmsNormKind::Standard),
            lm_head: LmHeadBlock::new(
                cfg.unpadded_vocab_size as u32,
                cfg.hidden_size as u32,
                cfg.final_logit_softcapping,
            ),
            schedule: LoopSchedule::shared_stack(
                cfg.loop_core_start,
                cfg.loop_core_end,
                cfg.loop_num_passes,
            ),
            layers,
            tensors: TensorNameMap {
                embed_tokens: "model.llm.tok_embeddings.weight".to_string(),
                final_norm: "model.llm.norm.weight".to_string(),
                lm_head: "model.llm.output.weight".to_string(),
                layer_prefix_fmt: "model.llm.layers.{layer}".to_string(),
                attn_norm: "attn_norm.weight".to_string(),
                mlp_norm: "mlp_norm.weight".to_string(),
                router_weight: "mlp.gate.weight".to_string(),
                router_bias: Some("mlp.gate.e_score_correction_bias".to_string()),
            },
            short_conv: Some(ShortConvBlock::new(cfg.hidden_size as u32, 4)),
            moe: Some(MoeBlock::new(
                cfg.hidden_size as u32,
                cfg.intermediate_size as u32,
                cfg.n_routed_experts as u32,
                cfg.num_experts_per_tok as u32,
                RouterActivation::SigmoidBias { route_scale_bits: cfg.route_scale.to_bits() },
                cfg.mlp_gate_softcap,
                cfg.mlp_up_softcap,
            )),
            drafter: None,
        }
    }

    /// Build a declarative `ModelSpec` for `Qwen4-35B-A3B` (30 GDN + 10 QSA sparse attention + 256-expert MoE + MTP/DFlash2).
    pub fn from_qwen4(cfg: &crate::qwen4::Qwen4Config, quant: QuantScheme) -> Self {
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let qsa_blk = cfg.indexer_compress_ratio.max(1) as u32;
        let qsa_topk = cfg.indexer_budget.div_ceil(cfg.indexer_compress_ratio.max(1)) as u32;
        for l in 0..cfg.num_hidden_layers {
            let is_gdn = cfg.layer_types.get(l).copied().unwrap_or(true);
            let mixer = if is_gdn {
                LayerMixerKind::GatedDeltaNet
            } else {
                LayerMixerKind::SparseIndexedQsa { block_size: qsa_blk, top_k_blocks: qsa_topk }
            };
            layers.push(LayerNodeSpec {
                physical_layer: l,
                mixer,
                ffn: LayerFfnKind::RoutedMoe {
                    num_experts: cfg.num_experts as u32,
                    top_k: cfg.num_experts_per_tok as u32,
                    intermediate_size: cfg.moe_intermediate_size as u32,
                    has_shared: cfg.shared_expert_intermediate_size > 0,
                },
                is_block_boundary: false,
            });
        }
        Self {
            arch_id: "qwen4_exp_text",
            display_name: "Qwen4-35B-A3B",
            template: TemplateFamily::Qwen4,
            quant,
            hidden_size: cfg.hidden_size as u32,
            vocab_size: cfg.vocab_size as u32,
            rms_norm_eps: cfg.rms_norm_eps,
            embedding: TokenEmbeddingBlock::new(cfg.vocab_size, cfg.hidden_size, 1.0),
            norm: RmsNormBlock::new(cfg.hidden_size as u32, cfg.rms_norm_eps, RmsNormKind::UnitOffset),
            lm_head: LmHeadBlock::new(cfg.vocab_size as u32, cfg.hidden_size as u32, 0.0),
            schedule: LoopSchedule::sequential(cfg.num_hidden_layers),
            layers,
            tensors: TensorNameMap {
                embed_tokens: "model.language_model.embed_tokens.weight".to_string(),
                final_norm: "model.language_model.norm.weight".to_string(),
                lm_head: "lm_head.weight".to_string(),
                layer_prefix_fmt: "model.language_model.layers.{layer}".to_string(),
                attn_norm: "input_layernorm.weight".to_string(),
                mlp_norm: "post_attention_layernorm.weight".to_string(),
                router_weight: "mlp.gate.weight".to_string(),
                router_bias: None,
            },
            short_conv: Some(ShortConvBlock::new(cfg.hidden_size as u32, cfg.linear_conv_kernel_dim as u32)),
            moe: Some(MoeBlock::new(
                cfg.hidden_size as u32,
                cfg.moe_intermediate_size as u32,
                cfg.num_experts as u32,
                cfg.num_experts_per_tok as u32,
                RouterActivation::Softmax { norm_topk_prob: true },
                0.0,
                0.0,
            )),
            drafter: Some(ModelDrafterSpec {
                kind: DrafterKind::BlockDFlash2,
                name: "RadixArk/Qwen4-35B-A3B-Dflash2".to_string(),
                block_len: 8,
                tap_layers: vec![19, 23, 27, 31, 35],
            }),
        }
    }

    /// Build a declarative `ModelSpec` for `Qwen3.8-27B` (hybrid GDN + Dense GQA + Dense SwiGLU + optional MTP).
    pub fn from_qwen38(cfg: &crate::qwen38::Qwen38Config, quant: QuantScheme) -> Self {
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let is_gdn = cfg.layer_types.get(l).copied().unwrap_or(true);
            layers.push(LayerNodeSpec {
                physical_layer: l,
                mixer: if is_gdn { LayerMixerKind::GatedDeltaNet } else { LayerMixerKind::DenseGqa },
                ffn: LayerFfnKind::DenseSwiGlu { intermediate_size: cfg.intermediate_size as u32 },
                is_block_boundary: false,
            });
        }
        Self {
            arch_id: "qwen3_5_text",
            display_name: "Qwen3.8-27B",
            template: TemplateFamily::Qwen38,
            quant,
            hidden_size: cfg.hidden_size as u32,
            vocab_size: cfg.vocab_size as u32,
            rms_norm_eps: cfg.rms_norm_eps,
            embedding: TokenEmbeddingBlock::new(cfg.vocab_size, cfg.hidden_size, 1.0),
            norm: RmsNormBlock::new(cfg.hidden_size as u32, cfg.rms_norm_eps, RmsNormKind::UnitOffset),
            lm_head: LmHeadBlock::new(cfg.vocab_size as u32, cfg.hidden_size as u32, 0.0),
            schedule: LoopSchedule::sequential(cfg.num_hidden_layers),
            layers,
            tensors: TensorNameMap {
                embed_tokens: "model.language_model.embed_tokens.weight".to_string(),
                final_norm: "model.language_model.norm.weight".to_string(),
                lm_head: "lm_head.weight".to_string(),
                layer_prefix_fmt: "model.language_model.layers.{layer}".to_string(),
                attn_norm: "input_layernorm.weight".to_string(),
                mlp_norm: "post_attention_layernorm.weight".to_string(),
                router_weight: String::new(),
                router_bias: None,
            },
            short_conv: Some(ShortConvBlock::new(cfg.hidden_size as u32, cfg.linear_conv_kernel_dim as u32)),
            moe: None,
            drafter: if cfg.has_mtp {
                Some(ModelDrafterSpec {
                    kind: DrafterKind::BuiltinMtp,
                    name: "builtin-mtp".to_string(),
                    block_len: 4,
                    tap_layers: vec![cfg.num_hidden_layers.saturating_sub(1)],
                })
            } else {
                None
            },
        }
    }

    /// Build a declarative `ModelSpec` for `Gemma-4-31B-IT` (interleaved sliding/global GQA + GeGLU).
    pub fn from_gemma4(cfg: &crate::gemma4::Gemma4Config) -> Self {
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let is_full = cfg.layer_is_full.get(l).copied().unwrap_or(false);
            layers.push(LayerNodeSpec {
                physical_layer: l,
                mixer: if is_full {
                    LayerMixerKind::DenseGqa
                } else {
                    LayerMixerKind::SlidingGqa { window: cfg.sliding_window as u32 }
                },
                ffn: LayerFfnKind::DenseGeGlu { intermediate_size: cfg.intermediate_size as u32 },
                is_block_boundary: false,
            });
        }
        Self {
            arch_id: "gemma4_text",
            display_name: "Gemma-4-31B-IT",
            template: TemplateFamily::Gemma4,
            quant: QuantScheme::Bf16,
            hidden_size: cfg.hidden_size as u32,
            vocab_size: cfg.vocab_size as u32,
            rms_norm_eps: cfg.rms_norm_eps,
            embedding: TokenEmbeddingBlock::new(cfg.vocab_size, cfg.hidden_size, (cfg.hidden_size as f32).sqrt()),
            norm: RmsNormBlock::new(cfg.hidden_size as u32, cfg.rms_norm_eps, RmsNormKind::Standard),
            lm_head: LmHeadBlock::new(cfg.vocab_size as u32, cfg.hidden_size as u32, cfg.final_logit_softcapping),
            schedule: LoopSchedule::sequential(cfg.num_hidden_layers),
            layers,
            tensors: TensorNameMap {
                embed_tokens: "model.language_model.embed_tokens.weight".to_string(),
                final_norm: "model.language_model.norm.weight".to_string(),
                lm_head: "model.language_model.embed_tokens.weight".to_string(),
                layer_prefix_fmt: "model.language_model.layers.{layer}".to_string(),
                attn_norm: "input_layernorm.weight".to_string(),
                mlp_norm: "post_attention_layernorm.weight".to_string(),
                router_weight: String::new(),
                router_bias: None,
            },
            short_conv: None,
            moe: None,
            drafter: None,
        }
    }

    /// Build a declarative `ModelSpec` for a generalized `qwen4_exp_text` model
    /// (e.g., `Qwen3.8-Flash-Next`: `H=2560, L=48, E=512, top_k=10, I=640, GDN=16/48/128, FullAttn=24/2/256`).
    pub fn from_qwen4_exp(cfg: &crate::blocks::qwen4_exp::Qwen4ExpConfig) -> Self {
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let qsa_blk = cfg.indexer_compress_ratio.max(1) as u32;
        let qsa_topk = cfg.indexer_budget.div_ceil(cfg.indexer_compress_ratio.max(1)) as u32;
        for l in 0..cfg.num_hidden_layers {
            let is_gdn = cfg.layer_types.get(l).copied().unwrap_or(true);
            let mixer = if is_gdn {
                LayerMixerKind::GatedDeltaNet
            } else {
                LayerMixerKind::SparseIndexedQsa { block_size: qsa_blk, top_k_blocks: qsa_topk }
            };
            layers.push(LayerNodeSpec {
                physical_layer: l,
                mixer,
                ffn: LayerFfnKind::RoutedMoe {
                    num_experts: cfg.num_experts as u32,
                    top_k: cfg.num_experts_per_tok as u32,
                    intermediate_size: cfg.moe_intermediate_size as u32,
                    has_shared: cfg.shared_expert_intermediate_size > 0,
                },
                is_block_boundary: false,
            });
        }
        Self {
            arch_id: "qwen4_exp_text",
            display_name: "Qwen3.8-Flash-Next",
            template: TemplateFamily::Qwen4,
            quant: QuantScheme::NvFp4Group16,
            hidden_size: cfg.hidden_size as u32,
            vocab_size: cfg.vocab_size as u32,
            rms_norm_eps: cfg.rms_norm_eps,
            embedding: TokenEmbeddingBlock::new(cfg.vocab_size, cfg.hidden_size, 1.0),
            norm: RmsNormBlock::new(cfg.hidden_size as u32, cfg.rms_norm_eps, RmsNormKind::UnitOffset),
            lm_head: LmHeadBlock::new(cfg.vocab_size as u32, cfg.hidden_size as u32, 0.0),
            schedule: LoopSchedule::sequential(cfg.num_hidden_layers),
            layers,
            tensors: TensorNameMap {
                embed_tokens: "model.language_model.embed_tokens.weight".to_string(),
                final_norm: "model.language_model.hyper_connection_mixer.hc_norm.weight".to_string(),
                lm_head: "lm_head.weight".to_string(),
                layer_prefix_fmt: "model.language_model.layers.{layer}".to_string(),
                attn_norm: "attn_hyper_connection.hc_norm.weight".to_string(),
                mlp_norm: "mlp_hyper_connection.hc_norm.weight".to_string(),
                router_weight: "mlp.gate.weight".to_string(),
                router_bias: None,
            },
            short_conv: Some(ShortConvBlock::new(
                (cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2
                    + cfg.linear_num_value_heads * cfg.linear_value_head_dim) as u32,
                cfg.linear_conv_kernel_dim as u32,
            )),
            moe: Some(MoeBlock::new(
                cfg.hidden_size as u32,
                cfg.moe_intermediate_size as u32,
                cfg.num_experts as u32,
                cfg.num_experts_per_tok as u32,
                RouterActivation::Softmax { norm_topk_prob: cfg.norm_topk_prob },
                0.0,
                0.0,
            )),
            drafter: None,
        }
    }

    /// Build an `AttentionBlock` descriptor for physical layer `l` of an Inkling-2 spec.
    pub fn inkling2_attention_block(&self, cfg: &crate::inkling2::Inkling2Config, physical_layer: usize) -> AttentionBlock {
        let window = if cfg.layer_is_full[physical_layer] {
            0
        } else {
            cfg.sliding_window_size as u32
        };
        AttentionBlock::new(
            cfg.num_attention_heads as u32,
            cfg.num_key_value_heads as u32,
            cfg.head_dim as u32,
            AttentionKind::RelativeBiasSinkGqa {
                window,
                d_rel: cfg.d_rel as u32,
                rel_extent: cfg.rel_extent as u32,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::MAX_DRAFTER_BLOCK_LEN;

    #[test]
    fn loop_schedule_virtual_layer_count_matches_inkling2() {
        let sched = LoopSchedule::shared_stack(6, 18, 3);
        assert!(sched.shared_weights);
        assert_eq!(sched.virtual_layers(24), 48);
        let expanded = sched.expanded_physical_layers(24);
        assert_eq!(expanded.len(), 48);
        assert_eq!(&expanded[0..6], &[0, 1, 2, 3, 4, 5]);
        assert_eq!(&expanded[6..18], &expanded[18..30]);
        assert_eq!(&expanded[18..30], &expanded[30..42]);
        assert_eq!(&expanded[42..48], &[18, 19, 20, 21, 22, 23]);
        let seq = LoopSchedule::sequential(40);
        assert!(!seq.shared_weights);
        assert_eq!(seq.virtual_layers(40), 40);
        assert_eq!(seq.expanded_physical_layers(40).len(), 40);
        assert_eq!(MAX_DRAFTER_BLOCK_LEN, 16);
    }
}
