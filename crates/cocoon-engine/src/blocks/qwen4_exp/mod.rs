//! Work Order #3 (W1) Model Factory — Generalized qwen4_exp_text Block Engine (locks::qwen4_exp).
//!
//! Modularized under locks/qwen4_exp/{mod.rs, config.rs, loader.rs, runtime.rs} (< 950 LOC/file).
//! Uses compacted vectorized block-library MoE (ptx_blocks_moe_fast.rs) and per-batch-size
//! CUDA Graph capture for decode (B = 1..=max_batch).

mod config;
mod loader;
mod runtime;

pub use config::Qwen4ExpConfig;

use config::*;
use crate::blocks::{GdnRecurrentBlock, MoeBlock};
use crate::model_spec::ModelSpec;
use crate::sampling::GpuLogitsSampler;
use cocoon_nv::driver::{CuDevicePtr, CuGraphExec, CuStream};
use cocoon_nv::CocoonNvBackend;

pub(self) const DEFAULT_MAX_BATCH: usize = 8;
pub(self) const MAX_BATCH_CAP: usize = 16;

/// Block-library-assembled inference engine for `qwen4_exp_text` (`Qwen3.8-Flash-Next`).
pub struct Qwen4ExpBlockEngine {
    pub nv: CocoonNvBackend,
    pub cfg: Qwen4ExpConfig,
    pub spec: ModelSpec,
    pub prefill_chunk: usize,
    pub vram_allocated_bytes: usize,
    max_seq: usize,
    stream: CuStream,
    owned_ptrs: Vec<CuDevicePtr>,

    // Reusable block descriptors from `blocks::*`
    gdn_block: GdnRecurrentBlock,
    moe_block: MoeBlock,
    slab_layout: Nvfp4SlabLayout,

    // Model weights
    d_embed_bf16: CuDevicePtr,
    d_lm_head_bf16: CuDevicePtr,
    final_hc: HcWeights,
    ple_gpu: Option<PleGpuWeights>,
    ple_table: Option<DynamicPleTable>,
    layers: Vec<LayerWeights>,
    layer_to_subidx: Vec<usize>, // maps layer l -> linear_idx or full_idx

    // RoPE tables [max_seq, 32]
    d_rope_cos: CuDevicePtr,
    d_rope_sin: CuDevicePtr,

    // Scratch buffers (sized for prefill_chunk)
    d_tok_ids: CuDevicePtr,
    d_h: CuDevicePtr,
    d_xn: CuDevicePtr,
    d_blk_out: CuDevicePtr,
    d_block_in: CuDevicePtr,
    d_hc_down: CuDevicePtr,
    d_hc_up: CuDevicePtr,
    d_hc_inj: CuDevicePtr,
    d_ple_emb: CuDevicePtr,
    d_ple_key: CuDevicePtr,
    d_ple_val: CuDevicePtr,
    d_ple_gv: CuDevicePtr,
    d_ple_gvn: CuDevicePtr,
    d_qkv: CuDevicePtr,
    d_qkv_conv: CuDevicePtr,
    d_z: CuDevicePtr,
    d_a: CuDevicePtr,
    d_b: CuDevicePtr,
    d_k_in: CuDevicePtr,
    d_v_in: CuDevicePtr,
    d_q_split: CuDevicePtr,
    d_q_gate: CuDevicePtr,
    d_attn_tmp: CuDevicePtr,
    d_attn_out: CuDevicePtr,
    d_wy_scratch: CuDevicePtr,
    d_wy_decay: CuDevicePtr,
    d_router: CuDevicePtr,
    d_top_eids: CuDevicePtr,
    d_top_wts: CuDevicePtr,
    d_bkt_pairs: CuDevicePtr,
    d_bkt_wts: CuDevicePtr,
    d_bkt_cnt: CuDevicePtr,
    d_moe_act: CuDevicePtr,
    d_moe_tmp: CuDevicePtr,
    d_sh_gate: CuDevicePtr,
    d_sh_up: CuDevicePtr,
    d_sh_out: CuDevicePtr,
    d_sh_scalar: CuDevicePtr,
    d_logits: CuDevicePtr,
    d_am_vals: CuDevicePtr,
    d_am_idxs: CuDevicePtr,
    d_single_pos: CuDevicePtr,
    sampler: GpuLogitsSampler,
    use_graphs: bool,
    decode_graphs: Vec<Option<CuGraphExec>>,

    // Single-slot (slot 0 alias) + multi-slot state pool
    batch_pool: BatchStatePool,
}

impl Drop for Qwen4ExpBlockEngine {
    fn drop(&mut self) {
        let _ = self.nv.drv.sync_stream(self.stream);
        for g in &mut self.decode_graphs {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_spec::{LayerMixerKind, QuantScheme};

    #[test]
    fn qwen38_flash_next_config_and_model_spec_assembly() {
        let sample_cfg = r#"{
            "model_type": "qwen4_exp",
            "text_config": {
                "hidden_size": 2560,
                "num_hidden_layers": 48,
                "hc_count": 4,
                "hc_lowrank": 320,
                "num_attention_heads": 24,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 48,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "moe_intermediate_size": 640,
                "shared_expert_intermediate_size": 640,
                "vocab_size": 248320,
                "rms_norm_eps": 1e-6,
                "full_attention_interval": 4,
                "ple_layer_ids": [2],
                "ple_embed_dim": 2560,
                "ngram_size": 3,
                "heads_per_ngram": 8,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "norm_topk_prob": true,
                "eos_token_id": 248044
            }
        }"#;
        let cfg = Qwen4ExpConfig::from_json_str(sample_cfg).expect("parse cfg");
        assert_eq!(cfg.hidden_size, 2560);
        assert_eq!(cfg.hc_dim(), 10240);
        assert_eq!(cfg.qkv_dim(), 10240);
        assert_eq!(cfg.gdn_v_dim(), 6144);
        assert_eq!(cfg.full_q_dim(), 6144);
        assert_eq!(cfg.full_kv_dim(), 512);
        assert_eq!(cfg.ple_layer_idx, Some(1));
        assert_eq!(cfg.total_ple_heads(), 16);

        let spec = ModelSpec::from_qwen4_exp(&cfg);
        assert_eq!(spec.arch_id, "qwen4_exp_text");
        assert_eq!(spec.quant, QuantScheme::NvFp4Group16);
        assert_eq!(spec.layers.len(), 48);
        let n_gdn = spec.layers.iter().filter(|l| l.mixer == LayerMixerKind::GatedDeltaNet).count();
        assert_eq!(n_gdn, 36);

        // Verify slab layout alignment & size for E=512, H=2560, I=640
        let sl = Nvfp4SlabLayout::new(cfg.hidden_size, cfg.moe_intermediate_size);
        assert_eq!(sl.exp_stride, 2_764_800);
        assert_eq!(sl.exp_stride % 16, 0);

        // Verify PLE row hashing is deterministic & invariant to chunk segmentation
        let mults = [1000003i64, 1000033, 1000037];
        let offsets: Vec<i64> = (0..16).map(|h| h * 10000).collect();
        let vocabs = vec![9973i64; 16];
        let toks = [10u32, 20, 30, 248044, 40, 50];
        let mut h_all = [248044u32, 248044u32];
        let ids_all = DynamicPleTable::compute_row_ids(mults, &offsets, &vocabs, &mut h_all, &toks, 248044);
        let mut h_seg = [248044u32, 248044u32];
        let mut ids_seg = DynamicPleTable::compute_row_ids(mults, &offsets, &vocabs, &mut h_seg, &toks[..3], 248044);
        ids_seg.extend(DynamicPleTable::compute_row_ids(mults, &offsets, &vocabs, &mut h_seg, &toks[3..], 248044));
        assert_eq!(ids_all, ids_seg);
        assert_eq!(h_all, h_seg);
    }
}
