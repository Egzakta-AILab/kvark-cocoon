//! **Cocoon Thinking Machines Inkling-2-Mini Native Pure-Rust + PTX 8.0/8.1 Engine (`inkling2.rs`)**
//!
//! Direct zero-conversion HuggingFace SafeTensors inference engine for `thinkingmachines/Inkling-2-Mini`
//! (`Inkling2LoopForConditionalGeneration` / `inkling2_loop_text`):
//! - 24 physical layers, looped core `[6, 18)` executed for `num_passes = 3` (**48 virtual layer visits**,
//!   48 independent KV + 4×ShortConv cache slots!)
//! - Block Attention Residuals (`n_layers_per_attn_res_block = 6`, normalized values) +
//!   Cross-Pass Loop Messages & Low-Rank Tanh Forget/Gain Controllers (`rank = 64`)
//! - 20 Sliding Window Attention layers (`W = 1024`, static `k = 4` K/V ShortConv) +
//!   4 Full Global Attention layers (`5, 11, 17, 23`, dynamic per-head `k = 4` K/V ShortConv,
//!   logarithmic position scaling `tau(pos) = 1 + 0.1 * ln(max(1, (pos+1)/8192))`)
//! - No RoPE: Hidden-conditioned relative position bias (`d_rel = 16`, `rel_extent = 1024`),
//!   exact per-token attention sinks, L2-clipped Q/K/R, parameter-free V RMSNorm, sigmoid output gate,
//!   and post-attention / post-MLP static `k = 4` ShortConvs
//! - Native ModelOpt NVFP4 128-expert Top-8 MoE (`intermediate_size = 1152`, `route_scale = 8.0`,
//!   sigmoid router + bias, Softcapped SwiGLU `gate_cap = 4.0`, `up_cap = 25.0`), unpadded LM head
//!   (`200058` vocab rows) + `final_logit_softcapping = 30.0`
//! - ~15.5 GiB total VRAM (100% native checkpoint precision — zero re-quantization!), V7.3 Tensor Core
//!   prefill + 100% CUDA-Graphed `M=1` & Continuous Batching `B=1..=8` with `0.0%` Rashomon drift!

use crate::blocks::{BatchGraphTable, DenseLinearBlock, BLOCK_MAX_BATCH};
use crate::olmoe::{GenParams, GenStats};
use crate::qwen4::{BatchGenResult, ShardRepo};
use crate::sampling::{GpuLogitsSampler, SampleSpec, SampledToken};
use cocoon_core::BackendError;
use cocoon_format::json::parse_json;
use cocoon_format::safetensors::SafeDtype;
use cocoon_nv::driver::{CuDevicePtr, CuGraphExec, CuStream};
use cocoon_nv::CocoonNvBackend;
use std::fs;
use std::path::Path;
use std::time::Instant;

const MAX_BATCH: usize = BLOCK_MAX_BATCH;

#[derive(Debug, Clone)]
pub struct Inkling2Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub sliding_window_size: usize,
    pub rms_norm_eps: f32,
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub log_scaling_n_floor: usize,
    pub log_scaling_alpha: f32,
    pub n_layers_per_attn_res_block: usize,
    pub final_logit_softcapping: f32,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub intermediate_size: usize,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub route_scale: f32,
    pub loop_core_start: usize,
    pub loop_core_end: usize,
    pub loop_num_passes: usize,
    pub loop_gate_rank: usize,
    pub eos_token_id: u32,
    pub pad_eos_token_id: u32,
    /// `true` = full global attention (`5, 11, 17, 23`), `false` = sliding attention.
    pub layer_is_full: Vec<bool>,
}

impl Inkling2Config {
    pub fn is_inkling2_dir(dir: &Path) -> bool {
        let p = dir.join("config.json");
        if !p.exists() {
            return false;
        }
        if let Ok(txt) = fs::read_to_string(p) {
            return txt.contains("\"inkling2_loop\"")
                || txt.contains("\"inkling2_loop_text\"")
                || txt.contains("Inkling2LoopForConditionalGeneration")
                || txt.contains("Inkling2LoopForCausalLM");
        }
        false
    }

    pub fn from_dir(dir: &Path) -> Result<Self, BackendError> {
        let cfg_txt = fs::read_to_string(dir.join("config.json"))
            .map_err(|e| BackendError::Device(format!("read config.json: {e}")))?;
        let root = parse_json(&cfg_txt)
            .map_err(|e| BackendError::Shape(format!("parse config.json: {e}")))?;
        let tc = root.get("text_config").unwrap_or(&root);
        let lc = tc.get("loop_config");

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

        let hidden_size = get_u("hidden_size", 2304);
        let num_hidden_layers = get_u("num_hidden_layers", 24);
        let vocab_size = get_u("vocab_size", 201024);
        let unpadded_vocab_size = get_u("unpadded_vocab_size", 200058).min(vocab_size);
        let num_attention_heads = get_u("num_attention_heads", 24);
        let num_key_value_heads = get_u("num_key_value_heads", 8);
        let head_dim = get_u("head_dim", 128);
        let d_rel = get_u("d_rel", 16);
        let rel_extent = get_u("rel_extent", 1024);
        let sliding_window_size = get_u("sliding_window_size", 1024);
        let rms_norm_eps = get_f("rms_norm_eps", 1e-6) as f32;
        let qk_l2_clip_threshold = get_f("qk_l2_clip_threshold", 22.627416997969522) as f32;
        let rel_l2_clip_threshold = get_f("rel_l2_clip_threshold", 8.0) as f32;
        let log_scaling_n_floor = get_u("log_scaling_n_floor", 8192);
        let log_scaling_alpha = get_f("log_scaling_alpha", 0.1) as f32;
        let n_layers_per_attn_res_block = get_u("n_layers_per_attn_res_block", 6);
        let final_logit_softcapping = get_f("final_logit_softcapping", 30.0) as f32;
        let n_routed_experts = get_u("n_routed_experts", 128);
        let num_experts_per_tok = get_u("num_experts_per_tok", 8);
        let intermediate_size = get_u("intermediate_size", 1152);
        let mlp_gate_softcap = get_f("mlp_gate_softcap", 4.0) as f32;
        let mlp_up_softcap = get_f("mlp_up_softcap", 25.0) as f32;
        let route_scale = get_f("route_scale", 8.0) as f32;

        let loop_core_start = lc
            .and_then(|c| c.get("core_start"))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .unwrap_or(6);
        let loop_core_end = lc
            .and_then(|c| c.get("core_end"))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .unwrap_or(18);
        let loop_num_passes = lc
            .and_then(|c| c.get("num_passes"))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .unwrap_or(3);
        let loop_gate_rank = lc
            .and_then(|c| c.get("gate_rank"))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .unwrap_or(64);

        let eos_token_id = get_u("eos_token_id", 200006) as u32;
        let pad_eos_token_id = 199999u32;

        let mut layer_is_full = vec![true; num_hidden_layers];
        if let Some(arr) = tc.get("local_layer_ids").and_then(|v| v.as_arr()) {
            for v in arr {
                if let Some(id) = v.as_u64() {
                    let idx = id as usize;
                    if idx < num_hidden_layers {
                        layer_is_full[idx] = false;
                    }
                }
            }
        } else {
            for l in 0..num_hidden_layers {
                layer_is_full[l] = (l + 1) % 6 == 0;
            }
        }

        Ok(Self {
            hidden_size,
            num_hidden_layers,
            vocab_size,
            unpadded_vocab_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            d_rel,
            rel_extent,
            sliding_window_size,
            rms_norm_eps,
            qk_l2_clip_threshold,
            rel_l2_clip_threshold,
            log_scaling_n_floor,
            log_scaling_alpha,
            n_layers_per_attn_res_block,
            final_logit_softcapping,
            n_routed_experts,
            num_experts_per_tok,
            intermediate_size,
            mlp_gate_softcap,
            mlp_up_softcap,
            route_scale,
            loop_core_start,
            loop_core_end,
            loop_num_passes,
            loop_gate_rank,
            eos_token_id,
            pad_eos_token_id,
            layer_is_full,
        })
    }

    #[inline]
    pub fn total_cache_slots(&self) -> usize {
        self.num_hidden_layers
            + self.loop_num_passes.saturating_sub(1) * (self.loop_core_end - self.loop_core_start)
    }

    #[inline]
    pub fn num_loop_layers(&self) -> usize {
        self.loop_core_end - self.loop_core_start
    }

    #[inline]
    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    #[inline]
    pub fn r_dim(&self) -> usize {
        self.num_attention_heads * self.d_rel
    }
}

#[derive(Clone, Copy)]
struct ControllerWeights {
    d_down: CuDevicePtr,   // BF16 [rank, 2*H]
    d_forget: CuDevicePtr, // BF16 [H, rank]
    d_gain: CuDevicePtr,   // BF16 [H, rank]
}

struct Inkling2LayerWeights {
    is_full: bool,
    is_block_boundary: bool,
    // AttnRes queries (F32)
    d_attn_res_q: Option<CuDevicePtr>, // [H] sliding or [3, H] full (None on layer 0)
    d_mlp_res_q: CuDevicePtr,          // [H]
    // Norms (BF16)
    d_attn_norm: CuDevicePtr,  // sliding: attn_norm; full: q_input_norm
    d_k_in_norm: CuDevicePtr,  // full only (0 for sliding)
    d_v_in_norm: CuDevicePtr,  // full only (0 for sliding)
    d_mlp_norm: CuDevicePtr,
    // Attention projections (BF16)
    d_wq: CuDevicePtr,         // [q_dim, H]
    d_wk: CuDevicePtr,         // [kv_dim, H]
    d_wv: CuDevicePtr,         // [kv_dim, H]
    d_wo: CuDevicePtr,         // [H, q_dim]
    d_gate_attn: CuDevicePtr,  // [q_dim, H]
    d_wr: CuDevicePtr,         // [r_dim, H]
    d_sink_proj: CuDevicePtr,  // [nq, H]
    d_q_l2_scale: CuDevicePtr, // BF16 [nq, hd]
    d_r_l2_scale: CuDevicePtr, // BF16 [nq, d_rel]
    d_rel_proj_t: CuDevicePtr, // BF16 [rel_extent, d_rel] (transposed from [d_rel, rel_extent]!)
    // Short Convs (BF16)
    d_k_sconv_w: CuDevicePtr,    // sliding: [kv_dim, 4]; full: static_w [4, kv_dim]
    d_k_sconv_proj: CuDevicePtr, // full only: [nkv*4, H] (0 for sliding)
    d_v_sconv_w: CuDevicePtr,    // sliding: [kv_dim, 4]; full: static_w [4, kv_dim]
    d_v_sconv_proj: CuDevicePtr, // full only: [nkv*4, H] (0 for sliding)
    d_attn_sconv_w: CuDevicePtr, // [H, 4]
    d_mlp_sconv_w: CuDevicePtr,  // [H, 4]
    // Cross-pass loop controllers (layers 6..18 only: [0]=Q, [1]=K, [2]=V, [3]=MLP)
    controllers: Option<[ControllerWeights; 4]>,
    // MoE Router & Native NVFP4 (layers 0..19) or MXFP8 (layers 20..23) Experts
    d_router_w: CuDevicePtr, // BF16 [128, H]
    d_router_b: CuDevicePtr, // F32  [128]
    d_slab: CuDevicePtr,
    d_scale2: CuDevicePtr, // F32 [128 * 3] for NVFP4; 0 for MXFP8
    is_mxfp8: bool,
    marlin_packed: bool,
}

struct Inkling2SlotCache {
    d_k: CuDevicePtr,
    d_v: CuDevicePtr,
    kv_slot_stride: u64,
    // 4 causal k=4 conv states per batch slot: [MAX_SLOTS, 3, C] F32
    d_k_conv: CuDevicePtr,
    d_v_conv: CuDevicePtr,
    kv_conv_stride: u64,
    d_attn_conv: CuDevicePtr,
    d_mlp_conv: CuDevicePtr,
    h_conv_stride: u64,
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
            "expected BF16/F32 tensor, got {other:?}"
        ))),
    }
}

fn raw_to_f32_vec(dt: SafeDtype, raw: Vec<u8>) -> Result<Vec<f32>, BackendError> {
    match dt {
        SafeDtype::F32 => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        SafeDtype::BF16 => Ok(raw
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect()),
        other => Err(BackendError::Shape(format!(
            "expected F32/BF16 tensor, got {other:?}"
        ))),
    }
}

#[inline]
fn align256(v: usize) -> usize {
    (v + 255) & !255
}

#[derive(Default)]
struct I2Prof {
    attn_res: f64,
    ctrl: f64,
    qkv: f64,
    sconv: f64,
    attn: f64,
    oproj: f64,
    moe_nvfp4: f64,
    moe_mxfp8: f64,
    lm_head: f64,
}

pub struct Inkling2Engine {
    pub nv: CocoonNvBackend,
    pub cfg: Inkling2Config,
    pub spec: crate::model_spec::ModelSpec,
    pub vram_allocated_bytes: usize,
    pub prefill_chunk: usize,
    stream: CuStream,
    max_seq: usize,
    cur_pos: usize,
    // CPU embedding table + embed_norm (+ direct VRAM copies on >= 48 GiB GPUs)
    embed_bf16: Vec<u16>,
    embed_norm_f32: Vec<f32>,
    d_embed_bf16: CuDevicePtr,
    d_embed_norm: CuDevicePtr,
    d_tok_ids: CuDevicePtr,
    profile_once: std::sync::atomic::AtomicBool,
    // Model weights
    layers: Vec<Inkling2LayerWeights>,
    d_msg_queries: Vec<CuDevicePtr>, // 12 x F32 [4, H]
    d_output_query: CuDevicePtr,     // F32 [H]
    d_final_norm: CuDevicePtr,       // BF16 [H]
    d_lm_head: CuDevicePtr,          // BF16 [padded_vocab_size, H] (128-aligned for Hopper WGMMA)
    padded_vocab_size: usize,
    logits_max_batch: usize,
    // NVFP4 expert slab offsets (layers 0..19)
    exp_stride: u64,
    off_gw: u32,
    off_gs: u32,
    off_uw: u32,
    off_us: u32,
    off_dw: u32,
    off_ds: u32,
    // MXFP8 expert slab offsets (layers 20..23)
    mx_exp_stride: u64,
    mx_off_gw: u32,
    mx_off_gs: u32,
    mx_off_uw: u32,
    mx_off_us: u32,
    mx_off_dw: u32,
    mx_off_ds: u32,
    // 48-slot single-sequence cache
    cache_single: Vec<Inkling2SlotCache>,
    // Activation & residual scratch buffers (sized for `prefill_chunk`)
    d_h: CuDevicePtr,
    d_h_partial: CuDevicePtr,
    d_blk_saved: [CuDevicePtr; 4], // blocks pushed at l = 0, 6, 12, 18
    d_prelude_h: CuDevicePtr,
    d_prev_blk: CuDevicePtr,
    d_prev_h: CuDevicePtr,
    d_msgs: CuDevicePtr,     // 4 * prefill_chunk * H
    d_attn_in: CuDevicePtr,  // 3 * prefill_chunk * H
    d_xn_q: CuDevicePtr,     // prefill_chunk * H
    d_xn_k: CuDevicePtr,     // prefill_chunk * H
    d_xn_v: CuDevicePtr,     // prefill_chunk * H
    d_ctrl_cat: CuDevicePtr, // prefill_chunk * 2 * H
    d_ctrl_g: CuDevicePtr,   // prefill_chunk * rank
    d_ctrl_f: CuDevicePtr,   // prefill_chunk * H
    d_ctrl_m: CuDevicePtr,   // prefill_chunk * H
    d_q_in: CuDevicePtr,     // prefill_chunk * q_dim
    d_k_in: CuDevicePtr,     // prefill_chunk * kv_dim
    d_v_in: CuDevicePtr,     // prefill_chunk * kv_dim
    d_r_in: CuDevicePtr,     // prefill_chunk * r_dim
    d_dyn_w: CuDevicePtr,    // prefill_chunk * nkv * 4
    d_q_out: CuDevicePtr,    // prefill_chunk * q_dim
    d_r_out: CuDevicePtr,    // prefill_chunk * r_dim
    d_gate_attn: CuDevicePtr, // prefill_chunk * q_dim
    d_sinks: CuDevicePtr,    // prefill_chunk * nq
    d_attn_out: CuDevicePtr, // prefill_chunk * q_dim
    d_blk_out: CuDevicePtr,  // prefill_chunk * H
    d_router_logits: CuDevicePtr, // prefill_chunk * 128
    d_eids: CuDevicePtr,     // prefill_chunk * 8
    d_ewts: CuDevicePtr,     // prefill_chunk * 8
    d_moe_act: CuDevicePtr,  // prefill_chunk * 8 * I
    d_moe_tmp: CuDevicePtr,  // prefill_chunk * 8 * H
    d_bucket_pairs: CuDevicePtr, // 256 * prefill_chunk
    d_bucket_wts: CuDevicePtr,   // 256 * prefill_chunk
    d_bucket_cnt: CuDevicePtr,   // 256
    d_logits: CuDevicePtr,     // [logits_max_batch, unpadded_vocab_size] (at least padded_vocab_size for M=1)
    d_logits_pad: CuDevicePtr, // [logits_max_batch, padded_vocab_size] for B>1 padded WGMMA LM head
    d_am_vals: CuDevicePtr,    // logits_max_batch * 64
    d_am_idxs: CuDevicePtr,    // logits_max_batch * 64
    d_pos: CuDevicePtr,        // 1 u32
    d_pack_pos: CuDevicePtr,   // MAX_BATCH u32 for packed multi-slot prefill
    d_pack_meta: CuDevicePtr,  // MAX_BATCH * 4 u32 (row_off, len, 0, sid) for packed attention Grid.z
    // Graphs & Sampling
    use_graphs: bool,
    decode_graph: Option<CuGraphExec>,
    sampler: GpuLogitsSampler,
    // Block-library Continuous Batching Pool (`B = 1..=64`, lazily allocated on `batch_prepare_with_cap`)
    batch_graph_table: Option<BatchGraphTable>,
    cache_batch: Vec<Inkling2SlotCache>,
    batch_kv_cap: usize,
    slot0_uses_single: bool,
    owned_ptrs: Vec<CuDevicePtr>,
}

impl Drop for Inkling2Engine {
    fn drop(&mut self) {
        if let Some(g) = self.decode_graph.take() {
            self.nv.drv.destroy_graph_exec(g);
        }
        if let Some(ref mut bt) = self.batch_graph_table {
            bt.destroy(&self.nv);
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

impl Inkling2Engine {
    pub fn load(
        nv: CocoonNvBackend,
        model_dir: &Path,
        max_seq: usize,
    ) -> Result<Self, BackendError> {
        let t0 = Instant::now();
        let cfg = Inkling2Config::from_dir(model_dir)?;
        let repo = ShardRepo::open(model_dir)?;
        let stream = nv.drv.create_stream()?;

        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let n_exp = cfg.n_routed_experts;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let r_dim = cfg.r_dim();
        let rank = cfg.loop_gate_rank;
        let total_slots = cfg.total_cache_slots();

        eprintln!(
            "[cocoon-inkling2] Loading Inkling-2-Mini ({} phys layers, core [{}..{}) x {} passes = {} visits, {}x top-{} native NVFP4 MoE, vocab={}/{}) max_seq={}...",
            cfg.num_hidden_layers,
            cfg.loop_core_start,
            cfg.loop_core_end,
            cfg.loop_num_passes,
            total_slots,
            n_exp,
            cfg.num_experts_per_tok,
            cfg.unpadded_vocab_size,
            cfg.vocab_size,
            max_seq,
        );

        let mut owned_ptrs: Vec<CuDevicePtr> = Vec::with_capacity(1536);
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

        let load_bf16 = |name: &str,
                         ptrs: &mut Vec<CuDevicePtr>,
                         vb: &mut usize|
         -> Result<CuDevicePtr, BackendError> {
            let (dt, _, raw) = repo.read_bytes(name)?;
            let bf16 = raw_to_bf16_bytes(dt, raw)?;
            upload_bytes(&bf16, ptrs, vb)
        };
        let load_f32 = |name: &str,
                        ptrs: &mut Vec<CuDevicePtr>,
                        vb: &mut usize|
         -> Result<CuDevicePtr, BackendError> {
            let (dt, _, raw) = repo.read_bytes(name)?;
            let f32v = raw_to_f32_vec(dt, raw)?;
            upload_f32(&f32v, ptrs, vb)
        };

        // 1. Embeddings (CPU) + embed_norm (CPU F32)
        let (emb_dt, emb_shape, emb_raw) = repo.read_bytes("model.llm.embed.weight")?;
        if emb_shape.len() != 2 || emb_shape[0] != cfg.vocab_size || emb_shape[1] != h {
            return Err(BackendError::Shape(format!(
                "model.llm.embed.weight shape {emb_shape:?} != [{}, {h}]",
                cfg.vocab_size
            )));
        }
        let emb_bf16_bytes = raw_to_bf16_bytes(emb_dt, emb_raw)?;
        let (_, tot_vram_early) = nv.drv.mem_get_info().unwrap_or((0, 0));
        let d_embed_bf16 = if tot_vram_early >= 48 * 1024 * 1024 * 1024
            && nv.fn_q4_embed_gather_bf16_to_hc.is_some()
        {
            upload_bytes(&emb_bf16_bytes, &mut owned_ptrs, &mut vram_bytes)?
        } else {
            0
        };
        let embed_bf16: Vec<u16> = emb_bf16_bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        drop(emb_bf16_bytes);

        let (en_dt, _, en_raw) = repo.read_bytes("model.llm.embed_norm.weight")?;
        let embed_norm_f32 = raw_to_f32_vec(en_dt, en_raw)?;
        let d_embed_norm = if d_embed_bf16 != 0 {
            load_bf16("model.llm.embed_norm.weight", &mut owned_ptrs, &mut vram_bytes)?
        } else {
            0
        };

        // 2. Final norm, unpadded unembed (LM head), and output AttnRes query
        let d_final_norm = load_bf16("model.llm.norm.weight", &mut owned_ptrs, &mut vram_bytes)?;
        let d_output_query = load_f32(
            "model.llm.attn_res.output_query",
            &mut owned_ptrs,
            &mut vram_bytes,
        )?;
        let (un_dt, un_shape, un_raw) = repo.read_bytes("model.llm.unembed.weight")?;
        if un_shape.len() != 2 || un_shape[0] != cfg.vocab_size || un_shape[1] != h {
            return Err(BackendError::Shape(format!(
                "model.llm.unembed.weight shape {un_shape:?} != [{}, {h}]",
                cfg.vocab_size
            )));
        }
        let un_bf16 = raw_to_bf16_bytes(un_dt, un_raw)?;
        let padded_vocab_size = cfg.unpadded_vocab_size.div_ceil(128) * 128;
        let padded_bytes = padded_vocab_size * h * 2;
        let d_lm_head = if padded_vocab_size <= cfg.vocab_size {
            upload_bytes(&un_bf16[..padded_bytes], &mut owned_ptrs, &mut vram_bytes)?
        } else {
            let mut pad_buf = vec![0u8; padded_bytes];
            let copy_bytes = cfg.unpadded_vocab_size * h * 2;
            pad_buf[..copy_bytes].copy_from_slice(&un_bf16[..copy_bytes]);
            upload_bytes(&pad_buf, &mut owned_ptrs, &mut vram_bytes)?
        };
        drop(un_bf16);

        // 3. Cross-pass message queries: merge [24, H] (q, mlp) + [24, H] (k, v) -> 12 x [4, H] (q, k, v, mlp)
        let (mq_dt, _, mq_raw) = repo.read_bytes("model.llm.middle_cycle_cross_pass_queries")?;
        let (mk_dt, _, mk_raw) = repo.read_bytes("model.llm.middle_cycle_cross_pass_kv_queries")?;
        let mq = raw_to_f32_vec(mq_dt, mq_raw)?;
        let mk = raw_to_f32_vec(mk_dt, mk_raw)?;
        let n_loop = cfg.num_loop_layers();
        let mut d_msg_queries = Vec::with_capacity(n_loop);
        for li in 0..n_loop {
            let mut merged = Vec::with_capacity(4 * h);
            let q_off = (2 * li) * h;
            let mlp_off = (2 * li + 1) * h;
            let k_off = (2 * li) * h;
            let v_off = (2 * li + 1) * h;
            merged.extend_from_slice(&mq[q_off..q_off + h]);
            merged.extend_from_slice(&mk[k_off..k_off + h]);
            merged.extend_from_slice(&mk[v_off..v_off + h]);
            merged.extend_from_slice(&mq[mlp_off..mlp_off + h]);
            d_msg_queries.push(upload_f32(&merged, &mut owned_ptrs, &mut vram_bytes)?);
        }

        // 4. Native NVFP4 MoE slab layout (identical to Qwen4!)
        let gw_sz = inter * (h / 2);
        let gs_sz = inter * (h / 16);
        let dw_sz = h * (inter / 2);
        let ds_sz = h * (inter / 16);
        let off_gw = 0usize;
        let off_gs = align256(off_gw + gw_sz);
        let off_uw = align256(off_gs + gs_sz);
        let off_us = align256(off_uw + gw_sz);
        let off_dw = align256(off_us + gs_sz);
        let off_ds = align256(off_dw + dw_sz);
        let exp_stride = align256(off_ds + ds_sz);

        // MXFP8 expert slab offsets (E4M3 weights + UE8M0 block-32 scales, layers 20..23)
        let mx_gw_sz = inter * h;
        let mx_gs_sz = inter * (h / 32);
        let mx_dw_sz = h * inter;
        let mx_ds_sz = h * (inter / 32);
        let mx_off_gw = 0usize;
        let mx_off_gs = align256(mx_off_gw + mx_gw_sz);
        let mx_off_uw = align256(mx_off_gs + mx_gs_sz);
        let mx_off_us = align256(mx_off_uw + mx_gw_sz);
        let mx_off_dw = align256(mx_off_us + mx_gs_sz);
        let mx_off_ds = align256(mx_off_dw + mx_dw_sz);
        let mx_exp_stride = align256(mx_off_ds + mx_ds_sz);

        // 5. Load all 24 physical layers
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let is_full = cfg.layer_is_full[l];
            let is_block_boundary = l % cfg.n_layers_per_attn_res_block == 0;
            let lp = format!("model.llm.layers.{l}");

            // AttnRes queries: NOTE `attn_queries.{l - 1}` belongs to physical layer `l` (`l > 0`)!
            let d_attn_res_q = if l > 0 {
                Some(load_f32(
                    &format!("model.llm.attn_res.attn_queries.{}", l - 1),
                    &mut owned_ptrs,
                    &mut vram_bytes,
                )?)
            } else {
                None
            };
            let d_mlp_res_q = load_f32(
                &format!("model.llm.attn_res.mlp_queries.{l}"),
                &mut owned_ptrs,
                &mut vram_bytes,
            )?;

            // Norms
            let (d_attn_norm, d_k_in_norm, d_v_in_norm) = if is_full {
                (
                    load_bf16(&format!("{lp}.q_input_norm.weight"), &mut owned_ptrs, &mut vram_bytes)?,
                    load_bf16(&format!("{lp}.k_input_norm.weight"), &mut owned_ptrs, &mut vram_bytes)?,
                    load_bf16(&format!("{lp}.v_input_norm.weight"), &mut owned_ptrs, &mut vram_bytes)?,
                )
            } else {
                (
                    load_bf16(&format!("{lp}.attn_norm.weight"), &mut owned_ptrs, &mut vram_bytes)?,
                    0,
                    0,
                )
            };
            let d_mlp_norm = load_bf16(&format!("{lp}.mlp_norm.weight"), &mut owned_ptrs, &mut vram_bytes)?;

            // Attention projections
            let d_wq = load_bf16(&format!("{lp}.attn.wq_du.weight"), &mut owned_ptrs, &mut vram_bytes)?;
            let d_wk = load_bf16(&format!("{lp}.attn.wk_dv.weight"), &mut owned_ptrs, &mut vram_bytes)?;
            let d_wv = load_bf16(&format!("{lp}.attn.wv_dv.weight"), &mut owned_ptrs, &mut vram_bytes)?;
            let d_wo = load_bf16(&format!("{lp}.attn.wo_ud.weight"), &mut owned_ptrs, &mut vram_bytes)?;
            let d_gate_attn =
                load_bf16(&format!("{lp}.attn.gate_attn.weight"), &mut owned_ptrs, &mut vram_bytes)?;
            let d_wr = load_bf16(&format!("{lp}.attn.wr_du.weight"), &mut owned_ptrs, &mut vram_bytes)?;
            let d_sink_proj = load_bf16(
                &format!("{lp}.attn.attn_sink_proj.weight"),
                &mut owned_ptrs,
                &mut vram_bytes,
            )?;
            let d_q_l2_scale =
                load_bf16(&format!("{lp}.attn.q_l2_clip.scale"), &mut owned_ptrs, &mut vram_bytes)?;
            let d_r_l2_scale =
                load_bf16(&format!("{lp}.attn.rel_l2_clip.scale"), &mut owned_ptrs, &mut vram_bytes)?;

            // Transpose rel_logits_proj.proj [d_rel=16, rel_extent=1024] -> [1024, 16] BF16!
            let (rp_dt, rp_sh, rp_raw) = repo.read_bytes(&format!("{lp}.attn.rel_logits_proj.proj"))?;
            if rp_sh.len() != 2 || rp_sh[0] != cfg.d_rel || rp_sh[1] != cfg.rel_extent {
                return Err(BackendError::Shape(format!(
                    "{lp}.attn.rel_logits_proj.proj shape {rp_sh:?} != [{}, {}]",
                    cfg.d_rel, cfg.rel_extent
                )));
            }
            let rp_bf16 = raw_to_bf16_bytes(rp_dt, rp_raw)?;
            let mut rp_t = vec![0u8; cfg.rel_extent * cfg.d_rel * 2];
            for j in 0..cfg.d_rel {
                for dist in 0..cfg.rel_extent {
                    let src = (j * cfg.rel_extent + dist) * 2;
                    let dst = (dist * cfg.d_rel + j) * 2;
                    rp_t[dst] = rp_bf16[src];
                    rp_t[dst + 1] = rp_bf16[src + 1];
                }
            }
            let d_rel_proj_t = upload_bytes(&rp_t, &mut owned_ptrs, &mut vram_bytes)?;

            // Short Convs
            let (d_k_sconv_w, d_k_sconv_proj, d_v_sconv_w, d_v_sconv_proj) = if is_full {
                (
                    load_bf16(&format!("{lp}.attn.k_sconv.static_w"), &mut owned_ptrs, &mut vram_bytes)?,
                    load_bf16(&format!("{lp}.attn.k_sconv.weight_proj"), &mut owned_ptrs, &mut vram_bytes)?,
                    load_bf16(&format!("{lp}.attn.v_sconv.static_w"), &mut owned_ptrs, &mut vram_bytes)?,
                    load_bf16(&format!("{lp}.attn.v_sconv.weight_proj"), &mut owned_ptrs, &mut vram_bytes)?,
                )
            } else {
                (
                    load_bf16(&format!("{lp}.attn.k_sconv.weight"), &mut owned_ptrs, &mut vram_bytes)?,
                    0,
                    load_bf16(&format!("{lp}.attn.v_sconv.weight"), &mut owned_ptrs, &mut vram_bytes)?,
                    0,
                )
            };
            let d_attn_sconv_w =
                load_bf16(&format!("{lp}.attn_sconv.weight"), &mut owned_ptrs, &mut vram_bytes)?;
            let d_mlp_sconv_w =
                load_bf16(&format!("{lp}.mlp_sconv.weight"), &mut owned_ptrs, &mut vram_bytes)?;

            // Cross-pass loop controllers for core layers [6, 18)
            let controllers = if l >= cfg.loop_core_start && l < cfg.loop_core_end {
                let mut ctrls = [ControllerWeights {
                    d_down: 0,
                    d_forget: 0,
                    d_gain: 0,
                }; 4];
                for (ci, cname) in ["attn", "k", "v", "mlp"].iter().enumerate() {
                    ctrls[ci] = ControllerWeights {
                        d_down: load_bf16(
                            &format!("{lp}.controllers.{cname}.down_weight"),
                            &mut owned_ptrs,
                            &mut vram_bytes,
                        )?,
                        d_forget: load_bf16(
                            &format!("{lp}.controllers.{cname}.forget_weight"),
                            &mut owned_ptrs,
                            &mut vram_bytes,
                        )?,
                        d_gain: load_bf16(
                            &format!("{lp}.controllers.{cname}.gain_weight"),
                            &mut owned_ptrs,
                            &mut vram_bytes,
                        )?,
                    };
                }
                Some(ctrls)
            } else {
                None
            };

            // MoE Router
            let d_router_w =
                load_bf16(&format!("{lp}.mlp.gate.weight"), &mut owned_ptrs, &mut vram_bytes)?;
            let d_router_b =
                load_f32(&format!("{lp}.mlp.gate.bias"), &mut owned_ptrs, &mut vram_bytes)?;

            // MoE Experts: NVFP4 (U8 nibbles + F8_E4M3 g16 + F32 amax) OR MXFP8 (F8_E4M3 + U8 UE8M0 g32)!
            let (w13_dt, w13_sh, w13_w) = repo.read_bytes(&format!("{lp}.mlp.experts.w13_weight"))?;
            let (_, _, w13_s) = repo.read_bytes(&format!("{lp}.mlp.experts.w13_weight_scale"))?;
            let (_, w2_sh, w2_w) = repo.read_bytes(&format!("{lp}.mlp.experts.w2_weight"))?;
            let (_, _, w2_s) = repo.read_bytes(&format!("{lp}.mlp.experts.w2_weight_scale"))?;

            let use_marlin = nv.has_hopper_i2_marlin()
                && h % 128 == 0
                && inter % 128 == 0
                && n_exp <= 256;
            let (d_slab, d_scale2, is_mxfp8, marlin_packed) = if w13_dt == SafeDtype::F8E4M3 {
                if w13_sh != vec![n_exp, 2 * inter, h] || w2_sh != vec![n_exp, h, inter] {
                    return Err(BackendError::Shape(format!(
                        "{lp} MXFP8 expert shapes w13={w13_sh:?} w2={w2_sh:?} mismatch expected [{n_exp}, {}, {h}] / [{n_exp}, {h}, {inter}]",
                        2 * inter
                    )));
                }
                let mut slab = vec![0u8; n_exp * mx_exp_stride];
                let row_w13_bytes = h;
                let row_s13_bytes = h / 32;
                let exp_w13_bytes = 2 * inter * row_w13_bytes;
                let exp_s13_bytes = 2 * inter * row_s13_bytes;
                for e in 0..n_exp {
                    let dst_base = e * mx_exp_stride;
                    let src_w13 = e * exp_w13_bytes;
                    let src_s13 = e * exp_s13_bytes;
                    // De-interleave along dim=1: even rows (2*r) -> gate, odd rows (2*r+1) -> up!
                    for r in 0..inter {
                        let g_src_w = src_w13 + (2 * r) * row_w13_bytes;
                        let u_src_w = src_w13 + (2 * r + 1) * row_w13_bytes;
                        let g_dst_w = dst_base + mx_off_gw + r * row_w13_bytes;
                        let u_dst_w = dst_base + mx_off_uw + r * row_w13_bytes;
                        slab[g_dst_w..g_dst_w + row_w13_bytes]
                            .copy_from_slice(&w13_w[g_src_w..g_src_w + row_w13_bytes]);
                        slab[u_dst_w..u_dst_w + row_w13_bytes]
                            .copy_from_slice(&w13_w[u_src_w..u_src_w + row_w13_bytes]);

                        let g_src_s = src_s13 + (2 * r) * row_s13_bytes;
                        let u_src_s = src_s13 + (2 * r + 1) * row_s13_bytes;
                        let g_dst_s = dst_base + mx_off_gs + r * row_s13_bytes;
                        let u_dst_s = dst_base + mx_off_us + r * row_s13_bytes;
                        slab[g_dst_s..g_dst_s + row_s13_bytes]
                            .copy_from_slice(&w13_s[g_src_s..g_src_s + row_s13_bytes]);
                        slab[u_dst_s..u_dst_s + row_s13_bytes]
                            .copy_from_slice(&w13_s[u_src_s..u_src_s + row_s13_bytes]);
                    }
                    let src_w2 = e * mx_dw_sz;
                    let src_s2 = e * mx_ds_sz;
                    slab[dst_base + mx_off_dw..dst_base + mx_off_dw + mx_dw_sz]
                        .copy_from_slice(&w2_w[src_w2..src_w2 + mx_dw_sz]);
                    slab[dst_base + mx_off_ds..dst_base + mx_off_ds + mx_ds_sz]
                        .copy_from_slice(&w2_s[src_s2..src_s2 + mx_ds_sz]);
                }
                let d_slab = if use_marlin {
                    let d_raw = nv.drv.upload(&slab)?;
                    let d_pak = alloc_bytes(slab.len(), &mut owned_ptrs, &mut vram_bytes)?;
                    nv.repack_mxfp8_moe_slab_marlin(
                        d_raw,
                        d_pak,
                        mx_exp_stride as u64,
                        mx_off_gw as u32,
                        mx_off_gs as u32,
                        mx_off_uw as u32,
                        mx_off_us as u32,
                        mx_off_dw as u32,
                        mx_off_ds as u32,
                        h as u32,
                        inter as u32,
                        n_exp as u32,
                        stream,
                    )?;
                    nv.drv.sync_stream(stream)?;
                    nv.drv.free(d_raw);
                    d_pak
                } else {
                    upload_bytes(&slab, &mut owned_ptrs, &mut vram_bytes)?
                };
                (d_slab, 0u64, true, use_marlin)
            } else {
                let (a13_dt, _, a13_raw) =
                    repo.read_bytes(&format!("{lp}.mlp.experts.w13_weight_amax"))?;
                let w13_amax = raw_to_f32_vec(a13_dt, a13_raw)?;
                let w13_denom = repo.read_f32_scalar(&format!(
                    "{lp}.mlp.experts.w13_weight_outer_scale_denominator"
                ))?;
                let (a2_dt, _, a2_raw) =
                    repo.read_bytes(&format!("{lp}.mlp.experts.w2_weight_amax"))?;
                let w2_amax = raw_to_f32_vec(a2_dt, a2_raw)?;
                let w2_denom = repo.read_f32_scalar(&format!(
                    "{lp}.mlp.experts.w2_weight_outer_scale_denominator"
                ))?;

                if w13_sh != vec![n_exp, 2 * inter, h / 2] || w2_sh != vec![n_exp, h, inter / 2] {
                    return Err(BackendError::Shape(format!(
                        "{lp} NVFP4 expert shapes w13={w13_sh:?} w2={w2_sh:?} mismatch expected [{n_exp}, {}, {}] / [{n_exp}, {h}, {}]",
                        2 * inter,
                        h / 2,
                        inter / 2
                    )));
                }

                let mut slab = vec![0u8; n_exp * exp_stride];
                let mut scale2 = vec![0.0f32; n_exp * 3];
                let row_w13_bytes = h / 2;
                let row_s13_bytes = h / 16;
                let exp_w13_bytes = 2 * inter * row_w13_bytes;
                let exp_s13_bytes = 2 * inter * row_s13_bytes;

                for e in 0..n_exp {
                    let s13 = w13_amax[e] / w13_denom;
                    let s2 = w2_amax[e] / w2_denom;
                    scale2[e * 3] = s13;
                    scale2[e * 3 + 1] = s13;
                    scale2[e * 3 + 2] = s2;

                    let dst_base = e * exp_stride;
                    let src_w13 = e * exp_w13_bytes;
                    let src_s13 = e * exp_s13_bytes;
                    // De-interleave along dim=1: even rows (2*r) -> gate, odd rows (2*r+1) -> up!
                    for r in 0..inter {
                        let g_src_w = src_w13 + (2 * r) * row_w13_bytes;
                        let u_src_w = src_w13 + (2 * r + 1) * row_w13_bytes;
                        let g_dst_w = dst_base + off_gw + r * row_w13_bytes;
                        let u_dst_w = dst_base + off_uw + r * row_w13_bytes;
                        slab[g_dst_w..g_dst_w + row_w13_bytes]
                            .copy_from_slice(&w13_w[g_src_w..g_src_w + row_w13_bytes]);
                        slab[u_dst_w..u_dst_w + row_w13_bytes]
                            .copy_from_slice(&w13_w[u_src_w..u_src_w + row_w13_bytes]);

                        let g_src_s = src_s13 + (2 * r) * row_s13_bytes;
                        let u_src_s = src_s13 + (2 * r + 1) * row_s13_bytes;
                        let g_dst_s = dst_base + off_gs + r * row_s13_bytes;
                        let u_dst_s = dst_base + off_us + r * row_s13_bytes;
                        slab[g_dst_s..g_dst_s + row_s13_bytes]
                            .copy_from_slice(&w13_s[g_src_s..g_src_s + row_s13_bytes]);
                        slab[u_dst_s..u_dst_s + row_s13_bytes]
                            .copy_from_slice(&w13_s[u_src_s..u_src_s + row_s13_bytes]);
                    }
                    let src_w2 = e * dw_sz;
                    let src_s2 = e * ds_sz;
                    slab[dst_base + off_dw..dst_base + off_dw + dw_sz]
                        .copy_from_slice(&w2_w[src_w2..src_w2 + dw_sz]);
                    slab[dst_base + off_ds..dst_base + off_ds + ds_sz]
                        .copy_from_slice(&w2_s[src_s2..src_s2 + ds_sz]);
                }
                let d_slab = if use_marlin {
                    let d_raw = nv.drv.upload(&slab)?;
                    let d_pak = alloc_bytes(slab.len(), &mut owned_ptrs, &mut vram_bytes)?;
                    nv.repack_nvfp4_moe_slab_marlin(
                        d_raw,
                        d_pak,
                        exp_stride as u64,
                        off_gw as u32,
                        off_gs as u32,
                        off_uw as u32,
                        off_us as u32,
                        off_dw as u32,
                        off_ds as u32,
                        h as u32,
                        inter as u32,
                        n_exp as u32,
                        stream,
                    )?;
                    nv.drv.sync_stream(stream)?;
                    nv.drv.free(d_raw);
                    d_pak
                } else {
                    upload_bytes(&slab, &mut owned_ptrs, &mut vram_bytes)?
                };
                let d_scale2 = upload_f32(&scale2, &mut owned_ptrs, &mut vram_bytes)?;
                (d_slab, d_scale2, false, use_marlin)
            };

            layers.push(Inkling2LayerWeights {
                is_full,
                is_block_boundary,
                d_attn_res_q,
                d_mlp_res_q,
                d_attn_norm,
                d_k_in_norm,
                d_v_in_norm,
                d_mlp_norm,
                d_wq,
                d_wk,
                d_wv,
                d_wo,
                d_gate_attn,
                d_wr,
                d_sink_proj,
                d_q_l2_scale,
                d_r_l2_scale,
                d_rel_proj_t,
                d_k_sconv_w,
                d_k_sconv_proj,
                d_v_sconv_w,
                d_v_sconv_proj,
                d_attn_sconv_w,
                d_mlp_sconv_w,
                controllers,
                d_router_w,
                d_router_b,
                d_slab,
                d_scale2,
                is_mxfp8,
                marlin_packed,
            });

            if (l + 1) % 6 == 0 || l + 1 == cfg.num_hidden_layers {
                eprintln!(
                    "[cocoon-inkling2]   loaded {}/{} layers ({:.2} GiB VRAM, {:.1}s)",
                    l + 1,
                    cfg.num_hidden_layers,
                    vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    t0.elapsed().as_secs_f64()
                );
            }
        }

        // 6. Allocate 48 single-sequence KV + ShortConv cache slots
        let kv_bytes = max_seq * kv_dim * 2;
        let kv_conv_bytes = 3 * kv_dim * 4;
        let h_conv_bytes = 3 * h * 4;
        let mut cache_single = Vec::with_capacity(total_slots);
        for _ in 0..total_slots {
            cache_single.push(Inkling2SlotCache {
                d_k: alloc_bytes(kv_bytes, &mut owned_ptrs, &mut vram_bytes)?,
                d_v: alloc_bytes(kv_bytes, &mut owned_ptrs, &mut vram_bytes)?,
                kv_slot_stride: kv_bytes as u64,
                d_k_conv: alloc_bytes(kv_conv_bytes, &mut owned_ptrs, &mut vram_bytes)?,
                d_v_conv: alloc_bytes(kv_conv_bytes, &mut owned_ptrs, &mut vram_bytes)?,
                kv_conv_stride: kv_conv_bytes as u64,
                d_attn_conv: alloc_bytes(h_conv_bytes, &mut owned_ptrs, &mut vram_bytes)?,
                d_mlp_conv: alloc_bytes(h_conv_bytes, &mut owned_ptrs, &mut vram_bytes)?,
                h_conv_stride: h_conv_bytes as u64,
            });
        }

        // 7. Scratch buffers (sized for canonical prefill chunks up to 2048 + B = 1..=64)
        let (_, tot_vram_boot) = nv.drv.mem_get_info().unwrap_or((0, 0));
        let default_pc = if tot_vram_boot >= 100 * 1024 * 1024 * 1024 {
            16384
        } else if tot_vram_boot >= 40 * 1024 * 1024 * 1024 {
            2048
        } else if tot_vram_boot >= 20 * 1024 * 1024 * 1024 {
            512
        } else {
            128
        };
        let prefill_chunk = std::env::var("COCOON_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(default_pc)
            .clamp(8, 16384);
        let logits_max_batch = if tot_vram_boot > 0 && tot_vram_boot < 32 * 1024 * 1024 * 1024 {
            8
        } else {
            MAX_BATCH
        };
        let sc = prefill_chunk.max(logits_max_batch);
        let d_tok_ids = alloc_bytes(sc * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_h = alloc_bytes(sc * h * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_h_partial = alloc_bytes(sc * h * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_blk_saved = [
            alloc_bytes(sc * h * 4, &mut owned_ptrs, &mut vram_bytes)?,
            alloc_bytes(sc * h * 4, &mut owned_ptrs, &mut vram_bytes)?,
            alloc_bytes(sc * h * 4, &mut owned_ptrs, &mut vram_bytes)?,
            alloc_bytes(sc * h * 4, &mut owned_ptrs, &mut vram_bytes)?,
        ];
        let d_prelude_h = alloc_bytes(sc * h * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_prev_blk = alloc_bytes(sc * h * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_prev_h = alloc_bytes(sc * h * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_msgs = alloc_bytes(4 * sc * h * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_attn_in = alloc_bytes(3 * sc * h * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_xn_q = alloc_bytes(sc * h * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_xn_k = alloc_bytes(sc * h * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_xn_v = alloc_bytes(sc * h * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_ctrl_cat = alloc_bytes(sc * 3 * h * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_ctrl_g = alloc_bytes(3 * sc * rank * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_ctrl_f = alloc_bytes(sc * h * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_ctrl_m = alloc_bytes(sc * h * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_q_in = alloc_bytes(sc * q_dim * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_k_in = alloc_bytes(sc * kv_dim * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_v_in = alloc_bytes(sc * kv_dim * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_r_in = alloc_bytes(sc * r_dim * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_dyn_w = alloc_bytes(
            sc * cfg.num_key_value_heads * 4 * 4,
            &mut owned_ptrs,
            &mut vram_bytes,
        )?;
        let d_q_out = alloc_bytes(sc * q_dim * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_r_out = alloc_bytes(sc * r_dim * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_gate_attn = alloc_bytes(sc * q_dim * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_sinks = alloc_bytes(
            sc * cfg.num_attention_heads * 4,
            &mut owned_ptrs,
            &mut vram_bytes,
        )?;
        let d_attn_out = alloc_bytes(sc * q_dim * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_blk_out = alloc_bytes(sc * h * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_router_logits = alloc_bytes(sc * n_exp * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_eids = alloc_bytes(sc * 8 * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_ewts = alloc_bytes(sc * 8 * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_moe_act = alloc_bytes(sc * 8 * inter * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_moe_tmp = alloc_bytes(sc * 8 * h * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_bucket_pairs = alloc_bytes(256 * sc * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_bucket_wts = alloc_bytes(256 * sc * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_bucket_cnt = alloc_bytes(8192 * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let logits_elems = (logits_max_batch * cfg.unpadded_vocab_size).max(padded_vocab_size);
        let d_logits = alloc_bytes(logits_elems * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_logits_pad = alloc_bytes(
            logits_max_batch * padded_vocab_size * 4,
            &mut owned_ptrs,
            &mut vram_bytes,
        )?;
        let d_am_vals = alloc_bytes(logits_max_batch * 64 * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_am_idxs = alloc_bytes(logits_max_batch * 64 * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_pos = alloc_bytes(4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_pack_pos = alloc_bytes(MAX_BATCH * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_pack_meta = alloc_bytes(MAX_BATCH * 16, &mut owned_ptrs, &mut vram_bytes)?;

        let sampler = GpuLogitsSampler::alloc(&nv, logits_max_batch)?;
        let use_graphs = std::env::var("COCOON_NO_GRAPH").ok().as_deref() != Some("1");

        nv.drv.sync_stream(stream)?;
        eprintln!(
            "[cocoon-inkling2] READY in {:.2}s | VRAM={:.2} GiB | 48 looped cache slots | prefill_chunk={} | padded_vocab={} | CUDA Graphs={}",
            t0.elapsed().as_secs_f64(),
            vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            prefill_chunk,
            padded_vocab_size,
            use_graphs,
        );

        let spec = crate::model_spec::ModelSpec::from_inkling2(&cfg);
        Ok(Self {
            nv,
            cfg,
            spec,
            vram_allocated_bytes: vram_bytes,
            prefill_chunk,
            stream,
            max_seq,
            cur_pos: 0,
            embed_bf16,
            embed_norm_f32,
            d_embed_bf16,
            d_embed_norm,
            d_tok_ids,
            profile_once: std::sync::atomic::AtomicBool::new(
                std::env::var("COCOON_PROFILE").is_ok(),
            ),
            layers,
            d_msg_queries,
            d_output_query,
            d_final_norm,
            d_lm_head,
            padded_vocab_size,
            logits_max_batch,
            exp_stride: exp_stride as u64,
            off_gw: off_gw as u32,
            off_gs: off_gs as u32,
            off_uw: off_uw as u32,
            off_us: off_us as u32,
            off_dw: off_dw as u32,
            off_ds: off_ds as u32,
            mx_exp_stride: mx_exp_stride as u64,
            mx_off_gw: mx_off_gw as u32,
            mx_off_gs: mx_off_gs as u32,
            mx_off_uw: mx_off_uw as u32,
            mx_off_us: mx_off_us as u32,
            mx_off_dw: mx_off_dw as u32,
            mx_off_ds: mx_off_ds as u32,
            cache_single,
            d_h,
            d_h_partial,
            d_blk_saved,
            d_prelude_h,
            d_prev_blk,
            d_prev_h,
            d_msgs,
            d_attn_in,
            d_xn_q,
            d_xn_k,
            d_xn_v,
            d_ctrl_cat,
            d_ctrl_g,
            d_ctrl_f,
            d_ctrl_m,
            d_q_in,
            d_k_in,
            d_v_in,
            d_r_in,
            d_dyn_w,
            d_q_out,
            d_r_out,
            d_gate_attn,
            d_sinks,
            d_attn_out,
            d_blk_out,
            d_router_logits,
            d_eids,
            d_ewts,
            d_moe_act,
            d_moe_tmp,
            d_bucket_pairs,
            d_bucket_wts,
            d_bucket_cnt,
            d_logits,
            d_logits_pad,
            d_am_vals,
            d_am_idxs,
            d_pos,
            d_pack_pos,
            d_pack_meta,
            use_graphs,
            decode_graph: None,
            sampler,
            batch_graph_table: None,
            cache_batch: Vec::new(),
            batch_kv_cap: 0,
            slot0_uses_single: false,
            owned_ptrs,
        })
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub fn reset_state(&mut self) -> Result<(), BackendError> {
        self.cur_pos = 0;
        for c in &self.cache_single {
            self.nv
                .drv
                .memset_zero_async(c.d_k_conv, c.kv_conv_stride as usize, self.stream)?;
            self.nv
                .drv
                .memset_zero_async(c.d_v_conv, c.kv_conv_stride as usize, self.stream)?;
            self.nv
                .drv
                .memset_zero_async(c.d_attn_conv, c.h_conv_stride as usize, self.stream)?;
            self.nv
                .drv
                .memset_zero_async(c.d_mlp_conv, c.h_conv_stride as usize, self.stream)?;
        }
        Ok(())
    }

    fn upload_embeddings(&self, tokens: &[u32]) -> Result<(), BackendError> {
        if self.upload_token_ids_or_cpu_embed(tokens)? {
            self.launch_gpu_embed(tokens.len())?;
        }
        Ok(())
    }

    /// Uploads token IDs for GPU embed+norm (returning `true`), or computes & uploads
    /// embeddings on CPU when GPU embed tables are absent (returning `false`).
    fn upload_token_ids_or_cpu_embed(&self, tokens: &[u32]) -> Result<bool, BackendError> {
        let m = tokens.len();
        let h = self.cfg.hidden_size;
        if self.d_embed_bf16 != 0 && self.d_embed_norm != 0 {
            self.nv.drv.upload_into_stream(self.d_tok_ids, tokens, self.stream)?;
            return Ok(true);
        }
        let eps = self.cfg.rms_norm_eps as f64;
        let mut h_emb = vec![0.0f32; m * h];
        for (ti, &tok) in tokens.iter().enumerate() {
            let base = (tok as usize).min(self.cfg.vocab_size - 1) * h;
            let dst = &mut h_emb[ti * h..(ti + 1) * h];
            let mut ss = 0.0f64;
            for j in 0..h {
                let v = f32::from_bits((self.embed_bf16[base + j] as u32) << 16);
                dst[j] = v;
                ss += (v as f64) * (v as f64);
            }
            let inv = (ss / (h as f64) + eps).sqrt().recip() as f32;
            for j in 0..h {
                dst[j] = dst[j] * inv * self.embed_norm_f32[j];
            }
        }
        self.nv.drv.upload_into_stream(self.d_h, &h_emb, self.stream)?;
        Ok(false)
    }

    fn launch_gpu_embed(&self, m: usize) -> Result<(), BackendError> {
        let h = self.cfg.hidden_size;
        self.nv.launch_q4_embed_gather_bf16_to_hc(
            self.d_embed_bf16,
            self.d_tok_ids,
            self.d_h_partial,
            m as u32,
            h as u32,
            1,
            self.cfg.vocab_size as u32,
            self.stream,
        )?;
        self.nv.launch_g4_rmsnorm(
            self.d_h_partial,
            self.d_embed_norm,
            self.d_h,
            m as u32,
            h as u32,
            self.cfg.rms_norm_eps,
            self.stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_message_gate(
        &self,
        d_x: CuDevicePtr,
        d_msg: CuDevicePtr,
        ctrl: ControllerWeights,
        d_out: CuDevicePtr,
        m: u32,
    ) -> Result<(), BackendError> {
        let h = self.cfg.hidden_size as u32;
        let rank = self.cfg.loop_gate_rank as u32;
        if self.nv.launch_blocks_i2_msg_gate_fused_wgmma(
            d_x,
            d_msg,
            self.d_ctrl_cat,
            self.d_ctrl_g,
            ctrl.d_down,
            ctrl.d_forget,
            ctrl.d_gain,
            d_out,
            m,
            h,
            rank,
            self.cfg.rms_norm_eps,
            self.stream,
        )? {
            return Ok(());
        }
        self.nv.launch_i2_msg_gate_prep(
            d_x,
            d_msg,
            self.d_ctrl_cat,
            m,
            h,
            self.cfg.rms_norm_eps,
            self.stream,
        )?;
        DenseLinearBlock::forward_smalln_pair_bf16_gpu(
            &self.nv,
            self.d_ctrl_cat,
            ctrl.d_down,
            self.d_ctrl_g,
            0,
            0,
            m,
            rank,
            2 * h,
            self.stream,
        )?;
        DenseLinearBlock::forward_multi4_bf16_gpu(
            &self.nv,
            self.d_ctrl_g,
            ctrl.d_forget,
            self.d_ctrl_f,
            h,
            ctrl.d_gain,
            self.d_ctrl_m,
            h,
            0,
            0,
            0,
            0,
            0,
            0,
            m,
            rank,
            self.stream,
        )?;
        self.nv.launch_i2_msg_gate_apply(
            d_x,
            d_msg,
            self.d_ctrl_f,
            self.d_ctrl_m,
            d_out,
            m * h,
            self.stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &self,
        phys_idx: usize,
        cache_idx: usize,
        m: usize,
        blocks: &mut Vec<CuDevicePtr>,
        next_blk_slot: usize,
        has_messages: bool,
        caches: &[Inkling2SlotCache],
        slot_offset: usize,
        d_meta: CuDevicePtr,
        is_batched: bool,
        pack_segs: Option<&[(usize, usize, usize, CuDevicePtr)]>,
        mut prof: Option<&mut I2Prof>,
    ) -> Result<(), BackendError> {
        let mark = |p: &Option<&mut I2Prof>| -> Option<std::time::Instant> {
            if p.is_some() {
                let _ = self.nv.drv.sync_stream(self.stream);
                Some(std::time::Instant::now())
            } else {
                None
            }
        };
        let add_t = |t0: Option<std::time::Instant>, acc: Option<&mut f64>| {
            if let (Some(t), Some(a)) = (t0, acc) {
                let _ = self.nv.drv.sync_stream(self.stream);
                *a += t.elapsed().as_secs_f64() * 1000.0;
            }
        };
        let layer = &self.layers[phys_idx];
        let cache = &caches[cache_idx];
        let m_u32 = m as u32;
        let h = self.cfg.hidden_size;
        let h_u32 = h as u32;
        let nq = self.cfg.num_attention_heads as u32;
        let nkv = self.cfg.num_key_value_heads as u32;
        let hd = self.cfg.head_dim as u32;
        let q_dim = self.cfg.q_dim() as u32;
        let kv_dim = self.cfg.kv_dim() as u32;
        let r_dim = self.cfg.r_dim() as u32;
        let eps = self.cfg.rms_norm_eps;
        let mh_bytes = m * h * 4;

        let kv_off = (slot_offset as u64) * cache.kv_slot_stride;
        let kvc_off = (slot_offset as u64) * cache.kv_conv_stride;
        let hc_off = (slot_offset as u64) * cache.h_conv_stride;
        let d_kc = cache.d_k + kv_off;
        let d_vc = cache.d_v + kv_off;
        let d_k_conv = cache.d_k_conv + kvc_off;
        let d_v_conv = cache.d_v_conv + kvc_off;
        let d_attn_conv = cache.d_attn_conv + hc_off;
        let d_mlp_conv = cache.d_mlp_conv + hc_off;

        // If block boundary, snapshot `d_h` into `d_blk_saved[next_blk_slot]` BEFORE attention!
        let d_block_res = if layer.is_block_boundary {
            let dst = self.d_blk_saved[next_blk_slot];
            self.nv.drv.copy_dtod_async(dst, self.d_h, mh_bytes, self.stream)?;
            dst
        } else {
            self.d_h
        };

        // 1. Attention input via Block Attention Residual
        let t_ar0 = mark(&prof);
        let (mut d_qin, mut d_kin, mut d_vin) = if let Some(d_aq) = layer.d_attn_res_q {
            let mut stack: Vec<CuDevicePtr> = Vec::with_capacity(blocks.len() + 1);
            stack.extend_from_slice(blocks);
            stack.push(self.d_h);
            let n_q = if layer.is_full { 3u32 } else { 1u32 };
            self.nv.launch_i2_attn_res_mix(
                &stack,
                d_aq,
                self.d_attn_in,
                n_q,
                m_u32,
                h_u32,
                eps,
                self.stream,
            )?;
            if layer.is_full {
                (
                    self.d_attn_in,
                    self.d_attn_in + mh_bytes as u64,
                    self.d_attn_in + (2 * mh_bytes) as u64,
                )
            } else {
                (self.d_attn_in, self.d_attn_in, self.d_attn_in)
            }
        } else {
            (self.d_h, self.d_h, self.d_h)
        };

        // 2. Optional Cross-Pass Loop Message Gates (Q, K, V)
        add_t(t_ar0, prof.as_deref_mut().map(|p| &mut p.attn_res));
        let t_ct0 = mark(&prof);
        if has_messages {
            let ctrls = layer.controllers.unwrap();
            let msg_q = self.d_msgs;
            let msg_k = self.d_msgs + mh_bytes as u64;
            let msg_v = self.d_msgs + (2 * mh_bytes) as u64;
            let rank = self.cfg.loop_gate_rank as u32;
            if self.nv.launch_blocks_i2_msg_gate_fused_wgmma_3(
                [d_qin, d_kin, d_vin],
                [msg_q, msg_k, msg_v],
                self.d_ctrl_cat,
                self.d_ctrl_g,
                [ctrls[0].d_down, ctrls[1].d_down, ctrls[2].d_down],
                [ctrls[0].d_forget, ctrls[1].d_forget, ctrls[2].d_forget],
                [ctrls[0].d_gain, ctrls[1].d_gain, ctrls[2].d_gain],
                [self.d_xn_q, self.d_xn_k, self.d_xn_v],
                m_u32,
                h_u32,
                rank,
                eps,
                self.stream,
            )? {
                d_qin = self.d_xn_q;
                d_kin = self.d_xn_k;
                d_vin = self.d_xn_v;
            } else {
                // Write gated Q/K/V into distinct scratch streams (d_xn_q/k/v -> then norm in-place or separate)
                // Note: d_attn_in has 3*mh_bytes; on sliding layers d_qin==d_kin==d_vin==d_attn_in[0],
                // so write K -> d_attn_in[1], V -> d_attn_in[2], Q -> d_attn_in[0] (Q last since K/V read d_attn_in[0]!).
                let dst_q = self.d_attn_in;
                let dst_k = self.d_attn_in + mh_bytes as u64;
                let dst_v = self.d_attn_in + (2 * mh_bytes) as u64;
                self.apply_message_gate(d_kin, msg_k, ctrls[1], dst_k, m_u32)?;
                self.apply_message_gate(d_vin, msg_v, ctrls[2], dst_v, m_u32)?;
                self.apply_message_gate(d_qin, msg_q, ctrls[0], dst_q, m_u32)?;
                d_qin = dst_q;
                d_kin = dst_k;
                d_vin = dst_v;
            }
        }

        // 3. Pre-Attention RMSNorm(s)
        add_t(t_ct0, prof.as_deref_mut().map(|p| &mut p.ctrl));
        let t_qkv0 = mark(&prof);
        let (d_q_normed, d_k_normed, d_v_normed) = if layer.is_full {
            if !self.nv.launch_blocks_rmsnorm_v4_3(
                [d_qin, d_kin, d_vin],
                [layer.d_attn_norm, layer.d_k_in_norm, layer.d_v_in_norm],
                [self.d_xn_q, self.d_xn_k, self.d_xn_v],
                m_u32,
                h_u32,
                eps,
                self.stream,
            )? {
                self.nv
                    .launch_g4_rmsnorm(d_qin, layer.d_attn_norm, self.d_xn_q, m_u32, h_u32, eps, self.stream)?;
                self.nv
                    .launch_g4_rmsnorm(d_kin, layer.d_k_in_norm, self.d_xn_k, m_u32, h_u32, eps, self.stream)?;
                self.nv
                    .launch_g4_rmsnorm(d_vin, layer.d_v_in_norm, self.d_xn_v, m_u32, h_u32, eps, self.stream)?;
            }
            (self.d_xn_q, self.d_xn_k, self.d_xn_v)
        } else if has_messages {
            if !self.nv.launch_blocks_rmsnorm_v4_3(
                [d_qin, d_kin, d_vin],
                [layer.d_attn_norm, layer.d_attn_norm, layer.d_attn_norm],
                [self.d_xn_q, self.d_xn_k, self.d_xn_v],
                m_u32,
                h_u32,
                eps,
                self.stream,
            )? {
                self.nv
                    .launch_g4_rmsnorm(d_qin, layer.d_attn_norm, self.d_xn_q, m_u32, h_u32, eps, self.stream)?;
                self.nv
                    .launch_g4_rmsnorm(d_kin, layer.d_attn_norm, self.d_xn_k, m_u32, h_u32, eps, self.stream)?;
                self.nv
                    .launch_g4_rmsnorm(d_vin, layer.d_attn_norm, self.d_xn_v, m_u32, h_u32, eps, self.stream)?;
            }
            (self.d_xn_q, self.d_xn_k, self.d_xn_v)
        } else {
            self.nv
                .launch_g4_rmsnorm(d_qin, layer.d_attn_norm, self.d_xn_q, m_u32, h_u32, eps, self.stream)?;
            (self.d_xn_q, self.d_xn_q, self.d_xn_q)
        };

        // 4. Q, K, V, R, Sink, Gate projections (fused Hopper BF16 multi-matrix + small-N WGMMA)
        if d_q_normed == d_k_normed && d_q_normed == d_v_normed {
            DenseLinearBlock::forward_multi4_bf16_gpu(
                &self.nv,
                d_q_normed,
                layer.d_wq,
                self.d_q_in,
                q_dim,
                layer.d_wk,
                self.d_k_in,
                kv_dim,
                layer.d_wv,
                self.d_v_in,
                kv_dim,
                layer.d_gate_attn,
                self.d_gate_attn,
                q_dim,
                m_u32,
                h_u32,
                self.stream,
            )?;
            self.nv
                .launch_q4_bf16_gemm_m8(d_q_normed, layer.d_wr, self.d_r_in, m_u32, r_dim, h_u32, self.stream)?;
        } else {
            DenseLinearBlock::forward_multi4_bf16_gpu(
                &self.nv,
                d_q_normed,
                layer.d_wq,
                self.d_q_in,
                q_dim,
                layer.d_gate_attn,
                self.d_gate_attn,
                q_dim,
                layer.d_wr,
                self.d_r_in,
                r_dim,
                0,
                0,
                0,
                m_u32,
                h_u32,
                self.stream,
            )?;
            self.nv
                .launch_q4_bf16_gemm_m8(d_k_normed, layer.d_wk, self.d_k_in, m_u32, kv_dim, h_u32, self.stream)?;
            self.nv
                .launch_q4_bf16_gemm_m8(d_v_normed, layer.d_wv, self.d_v_in, m_u32, kv_dim, h_u32, self.stream)?;
        }
        DenseLinearBlock::forward_smalln_pair_bf16_gpu(
            &self.nv,
            d_q_normed,
            layer.d_sink_proj,
            self.d_sinks,
            0,
            0,
            m_u32,
            nq,
            h_u32,
            self.stream,
        )?;

        // 5. K & V Short Convolutions (static on sliding, dynamic on full)
        // Prefill uses non-aliasing scratch outputs (d_attn_out / d_blk_out, both free until step 7/8)
        // to eliminate all 192 per-layer copy_dtod_async alias copies; decode fuses K+V static into 1 launch!
        add_t(t_qkv0, prof.as_deref_mut().map(|p| &mut p.qkv));
        let t_sc0 = mark(&prof);
        let is_pre = !is_batched && self.nv.is_prefill_phase(m_u32);
        let (d_k_post, d_v_post) = if is_pre {
            (self.d_attn_out, self.d_blk_out)
        } else {
            (self.d_k_in, self.d_v_in)
        };
        if layer.is_full {
            DenseLinearBlock::forward_smalln_pair_bf16_gpu(
                &self.nv,
                d_k_normed,
                layer.d_k_sconv_proj,
                self.d_dyn_w,
                0,
                0,
                m_u32,
                nkv * 4,
                h_u32,
                self.stream,
            )?;
            if let Some(segs) = pack_segs {
                for &(sid, ro, len, d_p) in segs {
                    let kv_in_off = (ro * (kv_dim as usize) * 4) as u64;
                    let dw_off = (ro * ((nkv * 4) as usize) * 4) as u64;
                    let dk_c = cache.d_k_conv + (sid as u64) * cache.kv_conv_stride;
                    self.nv.launch_i2_sconv_dynamic(
                        self.d_k_in + kv_in_off,
                        self.d_dyn_w + dw_off,
                        dk_c,
                        layer.d_k_sconv_w,
                        d_k_post + kv_in_off,
                        d_p,
                        len as u32,
                        kv_dim,
                        nkv,
                        hd,
                        cache.kv_conv_stride,
                        false,
                        self.stream,
                    )?;
                }
            } else {
                self.nv.launch_i2_sconv_dynamic(
                    self.d_k_in,
                    self.d_dyn_w,
                    d_k_conv,
                    layer.d_k_sconv_w,
                    d_k_post,
                    d_meta,
                    m_u32,
                    kv_dim,
                    nkv,
                    hd,
                    cache.kv_conv_stride,
                    is_batched,
                    self.stream,
                )?;
            }
            DenseLinearBlock::forward_smalln_pair_bf16_gpu(
                &self.nv,
                d_v_normed,
                layer.d_v_sconv_proj,
                self.d_dyn_w,
                0,
                0,
                m_u32,
                nkv * 4,
                h_u32,
                self.stream,
            )?;
            if let Some(segs) = pack_segs {
                for &(sid, ro, len, d_p) in segs {
                    let kv_in_off = (ro * (kv_dim as usize) * 4) as u64;
                    let dw_off = (ro * ((nkv * 4) as usize) * 4) as u64;
                    let dv_c = cache.d_v_conv + (sid as u64) * cache.kv_conv_stride;
                    self.nv.launch_i2_sconv_dynamic(
                        self.d_v_in + kv_in_off,
                        self.d_dyn_w + dw_off,
                        dv_c,
                        layer.d_v_sconv_w,
                        d_v_post + kv_in_off,
                        d_p,
                        len as u32,
                        kv_dim,
                        nkv,
                        hd,
                        cache.kv_conv_stride,
                        false,
                        self.stream,
                    )?;
                }
            } else {
                self.nv.launch_i2_sconv_dynamic(
                    self.d_v_in,
                    self.d_dyn_w,
                    d_v_conv,
                    layer.d_v_sconv_w,
                    d_v_post,
                    d_meta,
                    m_u32,
                    kv_dim,
                    nkv,
                    hd,
                    cache.kv_conv_stride,
                    is_batched,
                    self.stream,
                )?;
            }
        } else if let Some(segs) = pack_segs {
            for &(sid, ro, len, d_p) in segs {
                let kv_in_off = (ro * (kv_dim as usize) * 4) as u64;
                let dk_c = cache.d_k_conv + (sid as u64) * cache.kv_conv_stride;
                let dv_c = cache.d_v_conv + (sid as u64) * cache.kv_conv_stride;
                self.nv.launch_i2_sconv_static(
                    self.d_k_in + kv_in_off,
                    dk_c,
                    layer.d_k_sconv_w,
                    d_k_post + kv_in_off,
                    d_p,
                    len as u32,
                    kv_dim,
                    cache.kv_conv_stride,
                    false,
                    self.stream,
                )?;
                self.nv.launch_i2_sconv_static(
                    self.d_v_in + kv_in_off,
                    dv_c,
                    layer.d_v_sconv_w,
                    d_v_post + kv_in_off,
                    d_p,
                    len as u32,
                    kv_dim,
                    cache.kv_conv_stride,
                    false,
                    self.stream,
                )?;
            }
        } else if !is_pre
            && self.nv.launch_blocks_i2_sconv_static_v4_dec(
                self.d_k_in,
                d_k_conv,
                layer.d_k_sconv_w,
                d_k_post,
                self.d_v_in,
                d_v_conv,
                layer.d_v_sconv_w,
                d_v_post,
                0,
                d_meta,
                m_u32,
                kv_dim,
                cache.kv_conv_stride,
                is_batched,
                self.stream,
            )?
        {
            // Fused K+V static decode sconv completed in 1 launch.
        } else {
            self.nv.launch_i2_sconv_static(
                self.d_k_in,
                d_k_conv,
                layer.d_k_sconv_w,
                d_k_post,
                d_meta,
                m_u32,
                kv_dim,
                cache.kv_conv_stride,
                is_batched,
                self.stream,
            )?;
            self.nv.launch_i2_sconv_static(
                self.d_v_in,
                d_v_conv,
                layer.d_v_sconv_w,
                d_v_post,
                d_meta,
                m_u32,
                kv_dim,
                cache.kv_conv_stride,
                is_batched,
                self.stream,
            )?;
        }

        // 6. Fused Q/K/V/R L2-clip + V-norm + optional log-scale + BF16 KV store
        // 7. Zero-atomic Relative-Bias Per-Token-Sink GQA + Fused Sigmoid Gate (via W1 blocks::attention)
        // Legacy 8-slot batched metadata (+32 byte pos offset) is wave-sliced via BatchGraphTable::d_wave_ptr(w)
        // so B = 1..=64 runs inside one captured CUDA Graph with 0-ULP batch invariance.
        add_t(t_sc0, prof.as_deref_mut().map(|p| &mut p.sconv));
        let t_at0 = mark(&prof);
        let attn_blk = self.spec.inkling2_attention_block(&self.cfg, phys_idx);
        if let Some(segs) = pack_segs {
            // Run ALL qkvr_prep before ANY attention launch (d_k_post aliases d_attn_out in prefill!)
            let mut max_len = 0u32;
            for &(sid, ro, len, d_p) in segs {
                max_len = max_len.max(len as u32);
                let s_kv_off = (sid as u64) * cache.kv_slot_stride;
                let s_dkc = cache.d_k + s_kv_off;
                let s_dvc = cache.d_v + s_kv_off;
                let q_off = (ro * (q_dim as usize) * 4) as u64;
                let kv_in_off = (ro * (kv_dim as usize) * 4) as u64;
                let r_off = (ro * (r_dim as usize) * 4) as u64;
                if !self.nv.launch_i2_qkvr_prep_v2(
                    self.d_q_in + q_off,
                    d_k_post + kv_in_off,
                    d_v_post + kv_in_off,
                    self.d_r_in + r_off,
                    layer.d_q_l2_scale,
                    layer.d_r_l2_scale,
                    self.d_q_out + q_off,
                    self.d_r_out + r_off,
                    s_dkc,
                    s_dvc,
                    d_p,
                    len as u32,
                    nq,
                    nkv,
                    self.cfg.qk_l2_clip_threshold,
                    self.cfg.rel_l2_clip_threshold,
                    eps,
                    layer.is_full,
                    self.cfg.log_scaling_n_floor as u32,
                    self.cfg.log_scaling_alpha,
                    cache.kv_slot_stride,
                    false,
                    0,
                    self.stream,
                )? {
                    self.nv.launch_i2_qkvr_prep(
                        self.d_q_in + q_off,
                        d_k_post + kv_in_off,
                        d_v_post + kv_in_off,
                        self.d_r_in + r_off,
                        layer.d_q_l2_scale,
                        layer.d_r_l2_scale,
                        self.d_q_out + q_off,
                        self.d_r_out + r_off,
                        s_dkc,
                        s_dvc,
                        d_p,
                        len as u32,
                        nq,
                        nkv,
                        self.cfg.qk_l2_clip_threshold,
                        self.cfg.rel_l2_clip_threshold,
                        eps,
                        layer.is_full,
                        self.cfg.log_scaling_n_floor as u32,
                        self.cfg.log_scaling_alpha,
                        cache.kv_slot_stride,
                        false,
                        self.stream,
                    )?;
                }
            }
            if !attn_blk.forward_rel_sink_packed_gpu(
                &self.nv,
                self.d_q_out,
                self.d_r_out,
                self.d_gate_attn,
                self.d_sinks,
                layer.d_rel_proj_t,
                cache.d_k,
                cache.d_v,
                self.d_attn_out,
                self.d_pack_pos,
                self.d_pack_meta,
                cache.kv_slot_stride,
                max_len,
                segs.len() as u32,
                self.stream,
            )? {
                for &(sid, ro, len, d_p) in segs {
                    let s_kv_off = (sid as u64) * cache.kv_slot_stride;
                    let s_dkc = cache.d_k + s_kv_off;
                    let s_dvc = cache.d_v + s_kv_off;
                    let q_off = (ro * (q_dim as usize) * 4) as u64;
                    let r_off = (ro * (r_dim as usize) * 4) as u64;
                    let s_off = (ro * (nq as usize) * 4) as u64;
                    attn_blk.forward_rel_sink_gpu(
                        &self.nv,
                        self.d_q_out + q_off,
                        self.d_r_out + r_off,
                        self.d_gate_attn + q_off,
                        self.d_sinks + s_off,
                        layer.d_rel_proj_t,
                        s_dkc,
                        s_dvc,
                        self.d_attn_out + q_off,
                        d_p,
                        len as u32,
                        cache.kv_slot_stride,
                        false,
                        32,
                        self.stream,
                    )?;
                }
            }
        } else if is_batched {
            let bt = self
                .batch_graph_table
                .as_ref()
                .ok_or_else(|| BackendError::Shape("batch_graph_table not initialized".into()))?;
            let single_launch_attn = self.nv.fn_q_blocks_i2_gqa_rel_sink_dec_sk8.is_some()
                || self.nv.fn_q_blocks_i2_gqa_rel_sink_dec_tc_async.is_some();
            let single_launch_prep = self.nv.launch_i2_qkvr_prep_v2(
                self.d_q_in,
                d_k_post,
                d_v_post,
                self.d_r_in,
                layer.d_q_l2_scale,
                layer.d_r_l2_scale,
                self.d_q_out,
                self.d_r_out,
                d_kc,
                d_vc,
                bt.d_slot_ids(),
                m_u32,
                nq,
                nkv,
                self.cfg.qk_l2_clip_threshold,
                self.cfg.rel_l2_clip_threshold,
                eps,
                layer.is_full,
                self.cfg.log_scaling_n_floor as u32,
                self.cfg.log_scaling_alpha,
                cache.kv_slot_stride,
                true,
                (bt.max_batch * 4) as u32,
                self.stream,
            )?;
            if !single_launch_prep || !single_launch_attn {
                let n_waves = m.div_ceil(8);
                for w in 0..n_waves {
                    let off = w * 8;
                    let take = (m - off).min(8) as u32;
                    let d_wave = bt.d_wave_ptr(w);
                    let q_off = (off * (q_dim as usize) * 4) as u64;
                    let kv_in_off = (off * (kv_dim as usize) * 4) as u64;
                    let r_off = (off * (r_dim as usize) * 4) as u64;
                    let s_off = (off * (nq as usize) * 4) as u64;
                    if !single_launch_prep {
                        self.nv.launch_i2_qkvr_prep(
                            self.d_q_in + q_off,
                            d_k_post + kv_in_off,
                            d_v_post + kv_in_off,
                            self.d_r_in + r_off,
                            layer.d_q_l2_scale,
                            layer.d_r_l2_scale,
                            self.d_q_out + q_off,
                            self.d_r_out + r_off,
                            d_kc,
                            d_vc,
                            d_wave,
                            take,
                            nq,
                            nkv,
                            self.cfg.qk_l2_clip_threshold,
                            self.cfg.rel_l2_clip_threshold,
                            eps,
                            layer.is_full,
                            self.cfg.log_scaling_n_floor as u32,
                            self.cfg.log_scaling_alpha,
                            cache.kv_slot_stride,
                            true,
                            self.stream,
                        )?;
                    }
                    if !single_launch_attn {
                        attn_blk.forward_rel_sink_gpu(
                            &self.nv,
                            self.d_q_out + q_off,
                            self.d_r_out + r_off,
                            self.d_gate_attn + q_off,
                            self.d_sinks + s_off,
                            layer.d_rel_proj_t,
                            d_kc,
                            d_vc,
                            self.d_attn_out + q_off,
                            d_wave,
                            take,
                            cache.kv_slot_stride,
                            true,
                            32,
                            self.stream,
                        )?;
                    }
                }
            }
            if single_launch_attn {
                attn_blk.forward_rel_sink_gpu(
                    &self.nv,
                    self.d_q_out,
                    self.d_r_out,
                    self.d_gate_attn,
                    self.d_sinks,
                    layer.d_rel_proj_t,
                    d_kc,
                    d_vc,
                    self.d_attn_out,
                    bt.d_slot_ids(),
                    m_u32,
                    cache.kv_slot_stride,
                    true,
                    (bt.max_batch * 4) as u32,
                    self.stream,
                )?;
            }
        } else {
            if !self.nv.launch_i2_qkvr_prep_v2(
                self.d_q_in,
                d_k_post,
                d_v_post,
                self.d_r_in,
                layer.d_q_l2_scale,
                layer.d_r_l2_scale,
                self.d_q_out,
                self.d_r_out,
                d_kc,
                d_vc,
                d_meta,
                m_u32,
                nq,
                nkv,
                self.cfg.qk_l2_clip_threshold,
                self.cfg.rel_l2_clip_threshold,
                eps,
                layer.is_full,
                self.cfg.log_scaling_n_floor as u32,
                self.cfg.log_scaling_alpha,
                cache.kv_slot_stride,
                false,
                0,
                self.stream,
            )? {
                self.nv.launch_i2_qkvr_prep(
                    self.d_q_in,
                    d_k_post,
                    d_v_post,
                    self.d_r_in,
                    layer.d_q_l2_scale,
                    layer.d_r_l2_scale,
                    self.d_q_out,
                    self.d_r_out,
                    d_kc,
                    d_vc,
                    d_meta,
                    m_u32,
                    nq,
                    nkv,
                    self.cfg.qk_l2_clip_threshold,
                    self.cfg.rel_l2_clip_threshold,
                    eps,
                    layer.is_full,
                    self.cfg.log_scaling_n_floor as u32,
                    self.cfg.log_scaling_alpha,
                    cache.kv_slot_stride,
                    false,
                    self.stream,
                )?;
            }
            attn_blk.forward_rel_sink_gpu(
                &self.nv,
                self.d_q_out,
                self.d_r_out,
                self.d_gate_attn,
                self.d_sinks,
                layer.d_rel_proj_t,
                d_kc,
                d_vc,
                self.d_attn_out,
                d_meta,
                m_u32,
                cache.kv_slot_stride,
                false,
                32,
                self.stream,
            )?;
        }

        // 8. O-proj + Post-Attention Static ShortConv + 9. Block boundary vs intra-block residual update
        // Decode fuses post-attn sconv + residual_add (or direct write to d_h_partial at boundary) into 1 launch!
        // Prefill writes to non-aliasing d_h_partial (boundary) or d_xn_q (intra-block) -> ZERO alias copies!
        add_t(t_at0, prof.as_deref_mut().map(|p| &mut p.attn));
        let t_op0 = mark(&prof);
        self.nv.launch_q4_bf16_gemm_m8(
            self.d_attn_out,
            layer.d_wo,
            self.d_blk_out,
            m_u32,
            h_u32,
            q_dim,
            self.stream,
        )?;
        let mut attn_res_fused = false;
        if let Some(segs) = pack_segs {
            let sconv = self.spec.short_conv.unwrap();
            let dst_sc = if layer.is_block_boundary {
                self.d_h_partial
            } else {
                self.d_xn_q
            };
            for &(sid, ro, len, d_p) in segs {
                let h_off = (ro * h * 4) as u64;
                let d_ac = cache.d_attn_conv + (sid as u64) * cache.h_conv_stride;
                sconv.forward_static_gpu(
                    &self.nv,
                    self.d_blk_out + h_off,
                    d_ac,
                    layer.d_attn_sconv_w,
                    dst_sc + h_off,
                    d_p,
                    len as u32,
                    cache.h_conv_stride,
                    false,
                    self.stream,
                )?;
            }
            if layer.is_block_boundary {
                blocks.push(d_block_res);
                attn_res_fused = true;
            }
        } else if !is_pre
            && self.nv.launch_blocks_i2_sconv_static_v4_dec(
                self.d_blk_out,
                d_attn_conv,
                layer.d_attn_sconv_w,
                self.d_h_partial,
                0,
                0,
                0,
                0,
                if layer.is_block_boundary { 0 } else { d_block_res },
                d_meta,
                m_u32,
                h_u32,
                cache.h_conv_stride,
                is_batched,
                self.stream,
            )?
        {
            if layer.is_block_boundary {
                blocks.push(d_block_res);
            }
            attn_res_fused = true;
        } else {
            let dst_sc = if layer.is_block_boundary {
                self.d_h_partial
            } else {
                self.d_xn_q
            };
            self.spec.short_conv.unwrap().forward_static_gpu(
                &self.nv,
                self.d_blk_out,
                d_attn_conv,
                layer.d_attn_sconv_w,
                dst_sc,
                d_meta,
                m_u32,
                cache.h_conv_stride,
                is_batched,
                self.stream,
            )?;
            if layer.is_block_boundary {
                blocks.push(d_block_res);
                attn_res_fused = true;
            }
        }

        // 9. Intra-block residual add (when not already fused/written to d_h_partial)
        add_t(t_op0, prof.as_deref_mut().map(|p| &mut p.oproj));
        let t_mar0 = mark(&prof);
        if !attn_res_fused {
            self.spec.norm.residual_add_gpu(
                &self.nv,
                d_block_res,
                self.d_xn_q,
                self.d_h_partial,
                m_u32,
                self.stream,
            )?;
        }

        // 10. MLP input via Block Attention Residual + optional MLP Message Gate + MLP RMSNorm
        let mut mlp_stack: Vec<CuDevicePtr> = Vec::with_capacity(blocks.len() + 1);
        mlp_stack.extend_from_slice(blocks);
        mlp_stack.push(self.d_h_partial);
        self.nv.launch_i2_attn_res_mix(
            &mlp_stack,
            layer.d_mlp_res_q,
            self.d_attn_in,
            1,
            m_u32,
            h_u32,
            eps,
            self.stream,
        )?;
        let d_mlp_in = if has_messages {
            add_t(t_mar0, prof.as_deref_mut().map(|p| &mut p.attn_res));
            let t_mct = mark(&prof);
            let ctrls = layer.controllers.unwrap();
            let msg_mlp = self.d_msgs + (3 * mh_bytes) as u64;
            let dst_mlp = self.d_attn_in + mh_bytes as u64;
            self.apply_message_gate(self.d_attn_in, msg_mlp, ctrls[3], dst_mlp, m_u32)?;
            add_t(t_mct, prof.as_deref_mut().map(|p| &mut p.ctrl));
            dst_mlp
        } else {
            add_t(t_mar0, prof.as_deref_mut().map(|p| &mut p.attn_res));
            self.d_attn_in
        };
        self.spec.norm.forward_gpu(&self.nv, d_mlp_in, layer.d_mlp_norm, self.d_xn_q, m_u32, self.stream)?;

        // 11. MoE Sigmoid Top-8 Router + Native NVFP4/MXFP8 Experts (via W1 blocks::moe)
        let t_moe0 = mark(&prof);
        let (exp_s, ogw, ogs, ouw, ous, odw, ods) = if layer.is_mxfp8 {
            (
                self.mx_exp_stride,
                self.mx_off_gw,
                self.mx_off_gs,
                self.mx_off_uw,
                self.mx_off_us,
                self.mx_off_dw,
                self.mx_off_ds,
            )
        } else {
            (
                self.exp_stride,
                self.off_gw,
                self.off_gs,
                self.off_uw,
                self.off_us,
                self.off_dw,
                self.off_ds,
            )
        };
        self.spec.moe.unwrap().forward_inkling2_gpu(
            &self.nv,
            self.d_xn_q,
            layer.d_router_w,
            layer.d_router_b,
            self.d_router_logits,
            self.d_eids,
            self.d_ewts,
            layer.d_slab,
            layer.d_scale2,
            self.d_bucket_pairs,
            self.d_bucket_wts,
            self.d_bucket_cnt,
            self.d_moe_act,
            self.d_moe_tmp,
            self.d_blk_out,
            layer.is_mxfp8,
            layer.marlin_packed,
            exp_s,
            ogw,
            ogs,
            ouw,
            ous,
            odw,
            ods,
            m_u32,
            self.prefill_chunk as u32,
            self.stream,
        )?;

        // 12. Post-MLP Static ShortConv + Residual Add into d_h (via W1 blocks::recurrent + blocks::norms)
        // Decode fuses sconv + residual_add into 1 launch; prefill writes to non-aliasing d_xn_q (ZERO alias copies!).
        add_t(t_moe0, prof.as_deref_mut().map(|p| if layer.is_mxfp8 { &mut p.moe_mxfp8 } else { &mut p.moe_nvfp4 }));
        let t_sc2 = mark(&prof);
        let mut mlp_res_fused = false;
        if let Some(segs) = pack_segs {
            let sconv = self.spec.short_conv.unwrap();
            for &(sid, ro, len, d_p) in segs {
                let h_off = (ro * h * 4) as u64;
                let d_mc = cache.d_mlp_conv + (sid as u64) * cache.h_conv_stride;
                sconv.forward_static_gpu(
                    &self.nv,
                    self.d_blk_out + h_off,
                    d_mc,
                    layer.d_mlp_sconv_w,
                    self.d_xn_q + h_off,
                    d_p,
                    len as u32,
                    cache.h_conv_stride,
                    false,
                    self.stream,
                )?;
            }
        } else if !is_pre
            && self.nv.launch_blocks_i2_sconv_static_v4_dec(
                self.d_blk_out,
                d_mlp_conv,
                layer.d_mlp_sconv_w,
                self.d_h,
                0,
                0,
                0,
                0,
                self.d_h_partial,
                d_meta,
                m_u32,
                h_u32,
                cache.h_conv_stride,
                is_batched,
                self.stream,
            )?
        {
            mlp_res_fused = true;
        } else {
            self.spec.short_conv.unwrap().forward_static_gpu(
                &self.nv,
                self.d_blk_out,
                d_mlp_conv,
                layer.d_mlp_sconv_w,
                self.d_xn_q,
                d_meta,
                m_u32,
                cache.h_conv_stride,
                is_batched,
                self.stream,
            )?;
        }
        if !mlp_res_fused {
            self.spec.norm.residual_add_gpu(&self.nv, self.d_h_partial, self.d_xn_q, self.d_h, m_u32, self.stream)?;
        }
        add_t(t_sc2, prof.as_deref_mut().map(|p| &mut p.sconv));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_forward_body(
        &self,
        m: usize,
        caches: &[Inkling2SlotCache],
        slot_offset: usize,
        d_meta: CuDevicePtr,
        is_batched: bool,
        compute_logits: bool,
        last_only_logits: bool,
    ) -> Result<(), BackendError> {
        self.run_forward_body_packed(
            m,
            caches,
            slot_offset,
            d_meta,
            is_batched,
            compute_logits,
            last_only_logits,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_forward_body_packed(
        &self,
        m: usize,
        caches: &[Inkling2SlotCache],
        slot_offset: usize,
        d_meta: CuDevicePtr,
        is_batched: bool,
        compute_logits: bool,
        last_only_logits: bool,
        pack_segs: Option<&[(usize, usize, usize, CuDevicePtr)]>,
        pack_logit_rows: Option<&[usize]>,
    ) -> Result<(), BackendError> {
        let h = self.cfg.hidden_size;
        let h_u32 = h as u32;
        let m_u32 = m as u32;
        let mh_bytes = m * h * 4;
        let eps = self.cfg.rms_norm_eps;
        let start = self.cfg.loop_core_start;
        let end = self.cfg.loop_core_end;
        let n_phys = self.cfg.num_hidden_layers;
        let n_loop = self.cfg.num_loop_layers();

        let prof_env = std::env::var("COCOON_PROFILE").ok();
        let want_prof = prof_env.as_deref().map_or(false, |v| {
            let match_m = if v == "prefill" {
                m >= 256
            } else if let Ok(tm) = v.parse::<usize>() {
                m == tm
            } else {
                m == 1
            };
            match_m && self.profile_once.swap(false, std::sync::atomic::Ordering::Relaxed)
        });
        let mut prof_acc = I2Prof::default();
        let t_tot0 = if want_prof {
            let _ = self.nv.drv.sync_stream(self.stream);
            Some(std::time::Instant::now())
        } else {
            None
        };

        let mut blocks: Vec<CuDevicePtr> = Vec::with_capacity(5);

        // 1. Prelude layers [0, core_start)
        for l in 0..start {
            let blk_slot = blocks.len();
            self.run_layer(
                l,
                l,
                m,
                &mut blocks,
                blk_slot,
                false,
                caches,
                slot_offset,
                d_meta,
                is_batched,
                pack_segs,
                if want_prof { Some(&mut prof_acc) } else { None },
            )?;
        }

        // Snapshot prelude state for subsequent loop passes
        self.nv
            .drv
            .copy_dtod_async(self.d_prelude_h, self.d_h, mh_bytes, self.stream)?;
        let pre_loop_blocks = blocks.clone();
        let num_pre_loop_blocks = pre_loop_blocks.len();

        // 2. Looped core [core_start, core_end) x num_passes
        for pass in 0..self.cfg.loop_num_passes {
            if pass > 0 {
                // Previous pass bank: blocks[num_pre_loop_blocks + 1..] + previous hidden_states
                debug_assert_eq!(blocks.len(), num_pre_loop_blocks + 2);
                self.nv.drv.copy_dtod_async(
                    self.d_prev_blk,
                    blocks[num_pre_loop_blocks + 1],
                    mh_bytes,
                    self.stream,
                )?;
                self.nv
                    .drv
                    .copy_dtod_async(self.d_prev_h, self.d_h, mh_bytes, self.stream)?;
                self.nv
                    .drv
                    .copy_dtod_async(self.d_h, self.d_prelude_h, mh_bytes, self.stream)?;
                blocks = pre_loop_blocks.clone();
            }

            for li in 0..n_loop {
                let phys_l = start + li;
                let cache_l = if pass == 0 {
                    phys_l
                } else {
                    n_phys + (pass - 1) * n_loop + li
                };
                if pass > 0 {
                    self.nv.launch_i2_attn_res_mix(
                        &[self.d_prev_blk, self.d_prev_h],
                        self.d_msg_queries[li],
                        self.d_msgs,
                        4,
                        m_u32,
                        h_u32,
                        eps,
                        self.stream,
                    )?;
                }
                let blk_slot = blocks.len();
                self.run_layer(
                    phys_l,
                    cache_l,
                    m,
                    &mut blocks,
                    blk_slot,
                    pass > 0,
                    caches,
                    slot_offset,
                    d_meta,
                    is_batched,
                    pack_segs,
                    if want_prof { Some(&mut prof_acc) } else { None },
                )?;
            }
        }

        // 3. Coda layers [core_end, num_hidden_layers)
        for l in end..n_phys {
            let blk_slot = blocks.len();
            self.run_layer(
                l,
                l,
                m,
                &mut blocks,
                blk_slot,
                false,
                caches,
                slot_offset,
                d_meta,
                is_batched,
                pack_segs,
                if want_prof { Some(&mut prof_acc) } else { None },
            )?;
        }

        // 4. Final Output AttnRes + Final Norm + Unpadded LM Head + Softcap(30.0) + Argmax
        if compute_logits {
            let t_lm0 = if want_prof {
                let _ = self.nv.drv.sync_stream(self.stream);
                Some(std::time::Instant::now())
            } else {
                None
            };
            if pack_logit_rows.is_some() || last_only_logits {
                self.nv.set_exec_phase(cocoon_nv::ExecPhase::Decode);
            }
            let mut final_stack: Vec<CuDevicePtr> = Vec::with_capacity(blocks.len() + 1);
            final_stack.extend_from_slice(&blocks);
            final_stack.push(self.d_h);
            self.nv.launch_i2_attn_res_mix(
                &final_stack,
                self.d_output_query,
                self.d_attn_in,
                1,
                m_u32,
                h_u32,
                eps,
                self.stream,
            )?;

            let (rows, src_h) = if let Some(lrows) = pack_logit_rows {
                let row_bytes = h * 4;
                for (i, &r) in lrows.iter().enumerate() {
                    self.nv.drv.copy_dtod_async(
                        self.d_blk_out + (i * row_bytes) as u64,
                        self.d_attn_in + (r * row_bytes) as u64,
                        row_bytes,
                        self.stream,
                    )?;
                }
                (lrows.len() as u32, self.d_blk_out)
            } else if last_only_logits {
                (1u32, self.d_attn_in + ((m - 1) * h * 4) as u64)
            } else {
                (m_u32, self.d_attn_in)
            };
            let v_unpad = self.cfg.unpadded_vocab_size as u32;
            let v_pad = self.padded_vocab_size as u32;
            self.spec.norm.forward_gpu(&self.nv, src_h, self.d_final_norm, self.d_xn_q, rows, self.stream)?;
            if rows == 1 || v_pad == v_unpad {
                self.spec.lm_head.forward_bf16_padded_gpu(
                    &self.nv,
                    self.d_xn_q,
                    self.d_lm_head,
                    self.d_logits,
                    rows,
                    v_pad,
                    self.stream,
                )?;
            } else {
                self.spec.lm_head.forward_bf16_padded_gpu(
                    &self.nv,
                    self.d_xn_q,
                    self.d_lm_head,
                    self.d_logits_pad,
                    rows,
                    v_pad,
                    self.stream,
                )?;
                if !self.nv.launch_blocks_strip_pad_f32(
                    self.d_logits_pad,
                    self.d_logits,
                    rows,
                    v_pad,
                    v_unpad,
                    self.stream,
                )? {
                    let unpad_bytes = (v_unpad as usize) * 4;
                    let pad_stride = (v_pad as usize) * 4;
                    for r in 0..(rows as usize) {
                        self.nv.drv.copy_dtod_async(
                            self.d_logits + (r * unpad_bytes) as u64,
                            self.d_logits_pad + (r * pad_stride) as u64,
                            unpad_bytes,
                            self.stream,
                        )?;
                    }
                }
            }
            self.nv.launch_q4_argmax_part64(
                self.d_logits,
                self.d_am_vals,
                self.d_am_idxs,
                rows,
                v_unpad,
                self.stream,
            )?;
            if let Some(t) = t_lm0 {
                let _ = self.nv.drv.sync_stream(self.stream);
                prof_acc.lm_head += t.elapsed().as_secs_f64() * 1000.0;
            }
        }
        if let Some(t0) = t_tot0 {
            let _ = self.nv.drv.sync_stream(self.stream);
            let tot = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[I2 PROFILE M={m}] total={tot:.2}ms | attn_res={:.2} ctrl={:.2} qkv={:.2} sconv={:.2} attn={:.2} oproj={:.2} moe_nvfp4={:.2} moe_mxfp8={:.2} lm_head={:.2}",
                prof_acc.attn_res,
                prof_acc.ctrl,
                prof_acc.qkv,
                prof_acc.sconv,
                prof_acc.attn,
                prof_acc.oproj,
                prof_acc.moe_nvfp4,
                prof_acc.moe_mxfp8,
                prof_acc.lm_head,
            );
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
        let gpu_embed = self.upload_token_ids_or_cpu_embed(tokens)?;
        let pos_u32 = self.cur_pos as u32;
        self.nv.drv.upload_into_stream(self.d_pos, &[pos_u32], self.stream)?;

        if !is_prefill && m == 1 && compute_logits && self.use_graphs {
            if self.decode_graph.is_none() {
                self.nv.drv.sync_stream(self.stream)?;
                self.nv.drv.begin_capture(self.stream)?;
                let cap = (|| -> Result<(), BackendError> {
                    if gpu_embed {
                        self.launch_gpu_embed(1)?;
                    }
                    self.run_forward_body(1, &self.cache_single, 0, self.d_pos, false, true, true)
                })();
                let g = self.nv.drv.end_capture(self.stream)?;
                cap?;
                let exec = self.nv.drv.instantiate_graph(g)?;
                self.nv.drv.destroy_graph(g);
                self.decode_graph = Some(exec);
            }
            self.nv
                .drv
                .launch_graph(self.decode_graph.unwrap(), self.stream)?;
        } else {
            if gpu_embed {
                self.launch_gpu_embed(m)?;
            }
            self.run_forward_body(
                m,
                &self.cache_single,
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

    /// Independent reference-fidelity evaluation: resets ShortConv/KV state, runs exact chunked
    /// prefill on `prompt_tokens`, and returns the full-vocabulary `f32` next-token logits vector.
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
        self.reset_state()?;
        let mut off = 0usize;
        while off < prompt_tokens.len() {
            let take = self.prefill_chunk.min(prompt_tokens.len() - off);
            let is_last = off + take == prompt_tokens.len();
            let _ = self.forward_single_chunk(&prompt_tokens[off..off + take], is_last, true)?;
            off += take;
        }
        self.nv.drv.sync_stream(self.stream)?;
        let mut logits = vec![0.0f32; self.cfg.unpadded_vocab_size];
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

        // Single-stream B=1 fast path uses `cache_single` + captured `self.decode_graph`
        // (with in-graph embed_gather + rmsnorm, 0-ULP identical to batched `cache_batch`).
        // Always reset recurrent ShortConv states cleanly for each independent generation
        self.reset_state()?;

        let t_pre = Instant::now();
        let mut off = 0usize;
        let mut first_greedy = 0u32;
        while off < prompt_tokens.len() {
            let take = self.prefill_chunk.min(prompt_tokens.len() - off);
            let is_last = off + take == prompt_tokens.len();
            if let Some(tok) = self.forward_single_chunk(&prompt_tokens[off..off + take], is_last, true)? {
                first_greedy = tok;
            }
            off += take;
        }

        let mut cur_sampled = if spec.needs_lse() {
            self.sampler
                .sample_batch(
                    &self.nv,
                    self.stream,
                    self.d_logits,
                    self.d_am_vals,
                    self.d_am_idxs,
                    self.cfg.unpadded_vocab_size,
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
            cur_sampled = if spec.needs_lse() {
                self.sampler
                    .sample_batch(
                        &self.nv,
                        self.stream,
                        self.d_logits,
                        self.d_am_vals,
                        self.d_am_idxs,
                        self.cfg.unpadded_vocab_size,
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
            (prompt_tokens.len() as f64) / (prefill_ms / 1000.0)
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
            prefix_cached_tokens: 0,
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

    // ─── Continuous Batch-Invariant Multi-Request Engine (`B = 1..=64`, Block Library) ────────

    pub fn max_batch(&self) -> usize {
        self.batch_graph_table
            .as_ref()
            .map(|t| t.max_batch)
            .unwrap_or(self.logits_max_batch)
    }

    /// Effective per-slot KV capacity for batched execution (`batch_kv_cap` when the batch pool
    /// is allocated, otherwise `max_seq`). Used by the HTTP scheduler so batched requests can never
    /// overrun `cache_batch` and trigger `CUDA_ERROR_ILLEGAL_ADDRESS (700)`.
    pub fn batch_kv_cap(&self) -> usize {
        if self.batch_kv_cap > 0 {
            self.batch_kv_cap
        } else {
            self.max_seq
        }
    }

    pub fn batch_free_slot(&mut self, sid: usize) {
        if let Some(ref mut bt) = self.batch_graph_table {
            if sid < bt.slot_pos.len() {
                bt.slot_pos[sid] = 0;
            }
        }
        if sid == 0 {
            self.slot0_uses_single = false;
        }
    }

    pub fn batch_prepare(&mut self) -> Result<(), BackendError> {
        self.batch_prepare_with_cap(self.logits_max_batch).map(|_| ())
    }

    pub fn batch_prepare_with_cap(&mut self, req_max_batch: usize) -> Result<usize, BackendError> {
        if let Some(ref bt) = self.batch_graph_table {
            return Ok(bt.max_batch);
        }
        let h = self.cfg.hidden_size;
        let kv_dim = self.cfg.kv_dim();
        let total_slots = self.cfg.total_cache_slots();
        let kv_conv_slot = 3 * kv_dim * 4;
        let h_conv_slot = 3 * h * 4;

        let req = if req_max_batch == 0 { self.logits_max_batch } else { req_max_batch };
        let eff_batch = req.clamp(1, self.logits_max_batch);
        let (free_vram, _) = self.nv.drv.mem_get_info().unwrap_or((0, 0));
        let conv_total = eff_batch * total_slots * (2 * kv_conv_slot + 2 * h_conv_slot);
        let bytes_per_tok_all_slots = total_slots * 2 * kv_dim * 2;
        let batch_kv_cap = if free_vram > 0 {
            let headroom = if free_vram > 8 * 1024 * 1024 * 1024 {
                4 * 1024 * 1024 * 1024
            } else {
                1024 * 1024 * 1024
            };
            let avail_kv = free_vram.saturating_sub(headroom + conv_total);
            let per_slot_toks = avail_kv / (eff_batch * bytes_per_tok_all_slots).max(1);
            let aligned = (per_slot_toks / 1024) * 1024;
            aligned.clamp(2048, self.max_seq).min(self.max_seq)
        } else {
            self.max_seq.min(4096)
        };
        let kv_slot = batch_kv_cap * kv_dim * 2;
        let mut added = 0usize;

        for _ in 0..total_slots {
            let d_k = self.nv.drv.alloc(eff_batch * kv_slot)?;
            let d_v = self.nv.drv.alloc(eff_batch * kv_slot)?;
            let d_kc = self.nv.drv.alloc(eff_batch * kv_conv_slot)?;
            let d_vc = self.nv.drv.alloc(eff_batch * kv_conv_slot)?;
            let d_ac = self.nv.drv.alloc(eff_batch * h_conv_slot)?;
            let d_mc = self.nv.drv.alloc(eff_batch * h_conv_slot)?;
            self.nv
                .drv
                .memset_zero_async(d_k, eff_batch * kv_slot, self.stream)?;
            self.nv
                .drv
                .memset_zero_async(d_v, eff_batch * kv_slot, self.stream)?;
            self.nv
                .drv
                .memset_zero_async(d_kc, eff_batch * kv_conv_slot, self.stream)?;
            self.nv
                .drv
                .memset_zero_async(d_vc, eff_batch * kv_conv_slot, self.stream)?;
            self.nv
                .drv
                .memset_zero_async(d_ac, eff_batch * h_conv_slot, self.stream)?;
            self.nv
                .drv
                .memset_zero_async(d_mc, eff_batch * h_conv_slot, self.stream)?;
            for p in [d_k, d_v, d_kc, d_vc, d_ac, d_mc] {
                self.owned_ptrs.push(p);
            }
            added += eff_batch * (2 * kv_slot + 2 * kv_conv_slot + 2 * h_conv_slot);
            self.cache_batch.push(Inkling2SlotCache {
                d_k,
                d_v,
                kv_slot_stride: kv_slot as u64,
                d_k_conv: d_kc,
                d_v_conv: d_vc,
                kv_conv_stride: kv_conv_slot as u64,
                d_attn_conv: d_ac,
                d_mlp_conv: d_mc,
                h_conv_stride: h_conv_slot as u64,
            });
        }
        let (bt, bt_bytes) = BatchGraphTable::alloc(&self.nv, eff_batch, self.stream)?;
        added += bt_bytes;
        self.batch_graph_table = Some(bt);
        self.batch_kv_cap = batch_kv_cap;
        self.slot0_uses_single = false;
        self.vram_allocated_bytes += added;
        self.nv.drv.sync_stream(self.stream)?;
        eprintln!(
            "[cocoon-inkling2] Block-library Batch Pool ready (B=1..={}, batch_kv_cap={}, single_max_seq={}): +{:.2} GiB VRAM (total {:.2} GiB)",
            eff_batch,
            batch_kv_cap,
            self.max_seq,
            added as f64 / (1024.0 * 1024.0 * 1024.0),
            self.vram_allocated_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        Ok(eff_batch)
    }

    pub fn batch_reset_slot(&mut self, sid: usize) -> Result<(), BackendError> {
        let len = self
            .batch_graph_table
            .as_ref()
            .map(|t| t.slot_pos.len())
            .unwrap_or(0);
        if sid < len {
            self.batch_graph_table.as_mut().unwrap().slot_pos[sid] = 0;
            if sid == 0 {
                self.slot0_uses_single = false;
            }
            for c in &self.cache_batch {
                let kvc = (sid as u64) * c.kv_conv_stride;
                let hc = (sid as u64) * c.h_conv_stride;
                self.nv
                    .drv
                    .memset_zero_async(c.d_k_conv + kvc, c.kv_conv_stride as usize, self.stream)?;
                self.nv
                    .drv
                    .memset_zero_async(c.d_v_conv + kvc, c.kv_conv_stride as usize, self.stream)?;
                self.nv
                    .drv
                    .memset_zero_async(c.d_attn_conv + hc, c.h_conv_stride as usize, self.stream)?;
                self.nv
                    .drv
                    .memset_zero_async(c.d_mlp_conv + hc, c.h_conv_stride as usize, self.stream)?;
            }
        }
        Ok(())
    }

    /// Promote slot 0 seamlessly into `cache_single` (full `self.max_seq`) when a single long-context
    /// request (e.g. 32K TTFT) exceeds per-slot `batch_kv_cap`. Bit-identical to `cache_batch`.
    fn promote_slot0_to_single(&mut self, pos: usize) -> Result<(), BackendError> {
        let kv_copy = pos * self.cfg.kv_dim() * 2;
        for (dst, src) in self.cache_single.iter().zip(self.cache_batch.iter()) {
            if kv_copy > 0 {
                self.nv.drv.copy_dtod_async(dst.d_k, src.d_k, kv_copy, self.stream)?;
                self.nv.drv.copy_dtod_async(dst.d_v, src.d_v, kv_copy, self.stream)?;
            }
            self.nv
                .drv
                .copy_dtod_async(dst.d_k_conv, src.d_k_conv, dst.kv_conv_stride as usize, self.stream)?;
            self.nv
                .drv
                .copy_dtod_async(dst.d_v_conv, src.d_v_conv, dst.kv_conv_stride as usize, self.stream)?;
            self.nv
                .drv
                .copy_dtod_async(dst.d_attn_conv, src.d_attn_conv, dst.h_conv_stride as usize, self.stream)?;
            self.nv
                .drv
                .copy_dtod_async(dst.d_mlp_conv, src.d_mlp_conv, dst.h_conv_stride as usize, self.stream)?;
        }
        self.slot0_uses_single = true;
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
        let pos = self
            .batch_graph_table
            .as_ref()
            .and_then(|t| t.slot_pos.get(sid).copied())
            .unwrap_or(0);
        if pos + m > self.batch_kv_cap {
            if sid == 0 && pos + m <= self.max_seq {
                if !self.slot0_uses_single {
                    self.promote_slot0_to_single(pos)?;
                }
            } else {
                return Err(BackendError::Shape(format!(
                    "inkling2 slot {sid} pos {pos}+{m} exceeds batch_kv_cap {}",
                    self.batch_kv_cap
                )));
            }
        }
        self.nv.set_exec_phase(cocoon_nv::ExecPhase::Prefill);
        self.upload_embeddings(tokens)?;
        let pos_u32 = pos as u32;
        self.nv.drv.upload_into_stream(self.d_pos, &[pos_u32], self.stream)?;

        if sid == 0 && self.slot0_uses_single {
            self.run_forward_body(
                m,
                &self.cache_single,
                0,
                self.d_pos,
                false,
                compute_logits,
                true,
            )?;
        } else {
            self.run_forward_body(
                m,
                &self.cache_batch,
                sid,
                self.d_pos,
                false,
                compute_logits,
                true,
            )?;
        }
        if let Some(ref mut bt) = self.batch_graph_table {
            bt.slot_pos[sid] += m;
        }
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
            self.cfg.unpadded_vocab_size,
            &[spec],
            &[step_idx],
        )?;
        Ok(sampled.pop())
    }

    /// Block-library Multi-Slot Packed Prefill for `Inkling-2-Mini`:
    /// Packs `items` (`sum(tokens.len()) <= self.prefill_chunk`) through all 48 looped
    /// BF16 WGMMA + NVFP4/MXFP8 WGMMA MoE visits once while slicing ShortConv/attention per slot.
    pub fn batch_prefill_packed_sampled(
        &mut self,
        items: &[(usize, &[u32], bool, SampleSpec, u64)],
    ) -> Result<Vec<Option<SampledToken>>, BackendError> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let m_tot: usize = items.iter().map(|it| it.1.len()).sum();
        let can_pack = items.len() > 1
            && items.len() <= MAX_BATCH
            && m_tot > 0
            && m_tot <= self.prefill_chunk
            && !self.slot0_uses_single
            && items.iter().all(|&(sid, toks, _, _, _)| {
                let pos = self
                    .batch_graph_table
                    .as_ref()
                    .and_then(|t| t.slot_pos.get(sid).copied())
                    .unwrap_or(0);
                pos + toks.len() <= self.batch_kv_cap
            });
        if !can_pack {
            let mut out = Vec::with_capacity(items.len());
            for &(sid, toks, cl, spec, step_idx) in items {
                out.push(self.batch_prefill_chunk_sampled(sid, toks, cl, spec, step_idx)?);
            }
            return Ok(out);
        }

        let mut packed_toks = Vec::with_capacity(m_tot);
        let mut h_pos = Vec::with_capacity(items.len());
        let mut h_pack_meta: Vec<u32> = Vec::with_capacity(items.len() * 4);
        let mut segs: Vec<(usize, usize, usize, CuDevicePtr)> = Vec::with_capacity(items.len());
        let mut logit_rows: Vec<usize> = Vec::new();
        let mut logit_indices: Vec<usize> = Vec::new();
        let mut specs: Vec<SampleSpec> = Vec::new();
        let mut step_idxs: Vec<u64> = Vec::new();
        let mut row_off = 0usize;
        for (idx, &(sid, toks, cl, spec, step_idx)) in items.iter().enumerate() {
            let pos = self
                .batch_graph_table
                .as_ref()
                .and_then(|t| t.slot_pos.get(sid).copied())
                .unwrap_or(0);
            h_pos.push(pos as u32);
            h_pack_meta.push(row_off as u32);
            h_pack_meta.push(toks.len() as u32);
            h_pack_meta.push(0u32);
            h_pack_meta.push(sid as u32);
            let d_p = self.d_pack_pos + (idx * 4) as u64;
            segs.push((sid, row_off, toks.len(), d_p));
            packed_toks.extend_from_slice(toks);
            if cl {
                logit_rows.push(row_off + toks.len() - 1);
                logit_indices.push(idx);
                specs.push(spec);
                step_idxs.push(step_idx);
            }
            row_off += toks.len();
        }
        self.nv.set_exec_phase(cocoon_nv::ExecPhase::Prefill);
        self.upload_embeddings(&packed_toks)?;
        self.nv.drv.upload_into_stream(self.d_pack_pos, &h_pos, self.stream)?;
        self.nv.drv.upload_into_stream(self.d_pack_meta, &h_pack_meta, self.stream)?;

        let compute_any = !logit_rows.is_empty();
        self.run_forward_body_packed(
            m_tot,
            &self.cache_batch,
            0,
            self.d_pack_pos,
            false,
            compute_any,
            false,
            Some(&segs),
            if compute_any { Some(&logit_rows) } else { None },
        )?;
        if let Some(ref mut bt) = self.batch_graph_table {
            for &(sid, _ro, len, _dp) in &segs {
                bt.slot_pos[sid] += len;
            }
        }
        let mut out: Vec<Option<SampledToken>> = vec![None; items.len()];
        if compute_any {
            let nl = logit_indices.len();
            let sampled = if specs.iter().any(|s| s.needs_lse()) {
                self.sampler.sample_batch(
                    &self.nv,
                    self.stream,
                    self.d_logits,
                    self.d_am_vals,
                    self.d_am_idxs,
                    self.cfg.unpadded_vocab_size,
                    &specs,
                    &step_idxs,
                )?
            } else {
                self.download_argmax(nl)?
                    .into_iter()
                    .map(SampledToken::greedy_only)
                    .collect()
            };
            for (k, &orig_idx) in logit_indices.iter().enumerate() {
                out[orig_idx] = Some(sampled[k].clone());
            }
        }
        Ok(out)
    }

    fn batch_step_launch(
        &mut self,
        sids: &[usize],
        tokens: &[u32],
        compute_logits: bool,
    ) -> Result<(), BackendError> {
        let b = sids.len();
        let cap = self.max_batch();
        if b == 0 || b > cap {
            return Err(BackendError::Shape(format!("inkling2 batch_step B={b} outside 1..={cap}")));
        }
        self.nv.set_exec_phase(cocoon_nv::ExecPhase::Decode);
        let gpu_embed = self.upload_token_ids_or_cpu_embed(tokens)?;

        // Single-slot long-context fast path when slot 0 promoted into cache_single
        if b == 1 && sids[0] == 0 {
            let pos0 = self.batch_graph_table.as_ref().unwrap().slot_pos[0];
            if !self.slot0_uses_single && pos0 + 1 > self.batch_kv_cap && pos0 + 1 <= self.max_seq {
                self.promote_slot0_to_single(pos0)?;
            }
            if self.slot0_uses_single {
                self.nv.drv.upload_into_stream(self.d_pos, &[pos0 as u32], self.stream)?;
                if compute_logits && self.use_graphs {
                    if self.decode_graph.is_none() {
                        self.nv.drv.sync_stream(self.stream)?;
                        self.nv.drv.begin_capture(self.stream)?;
                        let cap_res = (|| -> Result<(), BackendError> {
                            if gpu_embed {
                                self.launch_gpu_embed(1)?;
                            }
                            self.run_forward_body(1, &self.cache_single, 0, self.d_pos, false, true, true)
                        })();
                        let g = self.nv.drv.end_capture(self.stream)?;
                        cap_res?;
                        let exec = self.nv.drv.instantiate_graph(g)?;
                        self.nv.drv.destroy_graph(g);
                        self.decode_graph = Some(exec);
                    }
                    self.nv.drv.launch_graph(self.decode_graph.unwrap(), self.stream)?;
                } else {
                    if gpu_embed {
                        self.launch_gpu_embed(1)?;
                    }
                    self.run_forward_body(1, &self.cache_single, 0, self.d_pos, false, compute_logits, true)?;
                }
                self.batch_graph_table.as_mut().unwrap().slot_pos[0] += 1;
                return Ok(());
            }
        } else if self.slot0_uses_single && sids.contains(&0) {
            return Err(BackendError::Shape("inkling2 slot 0 promoted to single-seq long-context cache cannot co-batch".into()));
        }

        let d_slot_ids = {
            let bt = self.batch_graph_table.as_mut().unwrap();
            for &sid in sids {
                let p = bt.slot_pos[sid];
                if p >= self.batch_kv_cap {
                    return Err(BackendError::Shape(format!(
                        "inkling2 batch_step slot {sid} pos {p} reached batch_kv_cap {}",
                        self.batch_kv_cap
                    )));
                }
            }
            bt.upload_step_meta(&self.nv, sids, self.stream)?;
            bt.d_slot_ids()
        };

        let existing = if self.use_graphs {
            let bt = self.batch_graph_table.as_ref().unwrap();
            if compute_logits {
                bt.decode_graphs[b]
            } else {
                bt.prefill_graphs[b]
            }
        } else {
            None
        };
        if let Some(exec) = existing {
            self.nv.drv.launch_graph(exec, self.stream)?;
        } else if self.use_graphs {
            self.nv.drv.sync_stream(self.stream)?;
            self.nv.drv.begin_capture(self.stream)?;
            let cap_res = (|| -> Result<(), BackendError> {
                if gpu_embed {
                    self.launch_gpu_embed(b)?;
                }
                self.run_forward_body(
                    b,
                    &self.cache_batch,
                    0,
                    d_slot_ids,
                    true,
                    compute_logits,
                    false,
                )
            })();
            let g = self.nv.drv.end_capture(self.stream)?;
            cap_res?;
            let exec = self.nv.drv.instantiate_graph(g)?;
            self.nv.drv.destroy_graph(g);
            let bt = self.batch_graph_table.as_mut().unwrap();
            if compute_logits {
                bt.decode_graphs[b] = Some(exec);
            } else {
                bt.prefill_graphs[b] = Some(exec);
            }
            self.nv.drv.launch_graph(exec, self.stream)?;
        } else {
            if gpu_embed {
                self.launch_gpu_embed(b)?;
            }
            self.run_forward_body(
                b,
                &self.cache_batch,
                0,
                d_slot_ids,
                true,
                compute_logits,
                false,
            )?;
        }

        let bt = self.batch_graph_table.as_mut().unwrap();
        for &sid in sids {
            bt.slot_pos[sid] += 1;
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
            self.cfg.unpadded_vocab_size,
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
        let cap = self.batch_prepare_with_cap(n_req)?;
        if n_req > cap {
            return Err(BackendError::Shape(format!(
                "batch size {n_req} exceeds allocated cap {cap}"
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

        // Phase 1: Chunked TC Prefill per slot
        let mut next_tok = vec![0u32; n_req];
        let mut active = vec![true; n_req];
        for sid in 0..n_req {
            let prompt = reqs[sid].0;
            let mut off = 0usize;
            while off < prompt.len() {
                let take = self.prefill_chunk.min(prompt.len() - off);
                let is_last = off + take == prompt.len();
                if let Some(tok) = self.batch_prefill_chunk(sid, &prompt[off..off + take], is_last)? {
                    next_tok[sid] = tok;
                }
                off += take;
            }
            results[sid].prefill_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
            let tok = next_tok[sid];
            if reqs[sid].1 == 0
                || tok == self.cfg.eos_token_id
                || tok == self.cfg.pad_eos_token_id
                || reqs[sid].2.contains(&tok)
            {
                active[sid] = false;
            } else {
                results[sid].token_ids.push(tok);
                if results[sid].token_ids.len() >= reqs[sid].1 {
                    active[sid] = false;
                }
            }
        }

        // Phase 2: Continuous Batched CUDA-Graphed Decode (B = active count)
        let t_dec = Instant::now();
        loop {
            let mut sids = Vec::with_capacity(n_req);
            let mut toks = Vec::with_capacity(n_req);
            for sid in 0..n_req {
                if active[sid] {
                    sids.push(sid);
                    toks.push(next_tok[sid]);
                }
            }
            if sids.is_empty() {
                break;
            }
            let out_toks = self.batch_step(&sids, &toks, true)?;
            let dec_now = t_dec.elapsed().as_secs_f64() * 1000.0;
            for (bi, &sid) in sids.iter().enumerate() {
                let tok = out_toks[bi];
                next_tok[sid] = tok;
                if tok == self.cfg.eos_token_id
                    || tok == self.cfg.pad_eos_token_id
                    || reqs[sid].2.contains(&tok)
                {
                    active[sid] = false;
                    results[sid].decode_ms = dec_now;
                } else {
                    results[sid].token_ids.push(tok);
                    if results[sid].token_ids.len() >= reqs[sid].1 {
                        active[sid] = false;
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
        let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
        Ok((results, wall_ms))
    }
}
