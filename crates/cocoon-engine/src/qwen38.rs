//! **Cocoon Qwen3.8 / Kvark-Sparkle-1.x Dense Native Pure-Rust + PTX 8.0 Engine (`qwen38.rs`)**
//!
//! Direct zero-conversion HuggingFace SafeTensors inference engine for the Dense Hybrid GDN+GQA line:
//! - `Egzakta/Kvark-Sparkle-1.0-27B` (Native ModelOpt NVFP4 + grafted MTP, & Native FP8-b128)
//! - `Egzakta/Kvark-Sparkle-1.1-27B` (BF16 -> native BF16 / boot FP8 / boot NVFP4)
//! - `Egzakta/Kvark-Sparkle-1.2-27B` (Native FP8-b128)
//! - `Egzakta/Kvark-Sparkle-1.5-27B` (Native FP8-b128)
//! - `Qwen/Qwen3.8-27B` (Native FP8-b128 & BF16, `Qwen3_5ForConditionalGeneration` / `qwen3_5_text`)
//!
//! Architecture highlights:
//! - 64 layers (`3:1` Gated DeltaNet `16K/48V, d=128` + Full Attention GQA `24Q/4KV, d=256, rope=64`)
//! - Dense SwiGLU MLP (`H=5120, I=17408`) using fused `q4_shared_gu_swiglu_{fp8,nvfp4,bf16}` + SM89+ HW FP8
//! - Fused Residual-Add + GemmaRMSNorm (`1 + w`) via `q4_hc_combine_norm` (`hc=1`) -> 64 launches saved!
//! - Exact `norm(x) * w * SiLU(z)` GDN output gate (`q38_rmsnorm_gated_silu_f32`)
//! - 100% CUDA Graph captured (`main_graphs[0..4]`, `mtp_draft_graph`, `snapshot_graph`)
//! - Built-in `MTP=0..3` speculative decoding with exact CoW GDN/Conv state rollback
//! - Built-in Horizon thinking-budget enforcer (`COCOON_THINK_BUDGET`)

use crate::blocks::pp_stage::{PpMicroBatchSchedule, PpTopology};
use crate::blocks::tp_comm::{TpPcieArena, TpRankHandle, TpTopology};
use crate::blocks::{
    AttentionBlock, AttentionKind, BatchGraphTable, DenseLinearBlock, GdnRecurrentBlock,
    PagedKvPool, SwiGluMlpBlock, BLOCK_MAX_BATCH, PAGED_KV_NUM_SPLITS,
};
use crate::olmoe::{GenParams, GenStats};
use crate::sampling::{GpuLogitsSampler, SampleSpec, SampledToken};
use crate::qwen4::{
    build_e4m3_lut, quantize_bf16_to_fp8_b128, quantize_bf16_to_nvfp4_g16, BatchGenResult,
    DenseMode, DenseWeight, ShardRepo,
};
use cocoon_core::BackendError;
use cocoon_format::json::parse_json;
use cocoon_format::safetensors::SafeDtype;
use cocoon_nv::driver::{CuDevicePtr, CuEvent, CuGraphExec, CuStream, PinnedHostBuf};
use cocoon_nv::CocoonNvBackend;
use std::fs;
use std::path::Path;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::Instant;

const MAX_BATCH: usize = BLOCK_MAX_BATCH;
const MTP_SAVE_SLOTS: usize = 8;

#[derive(Debug, Clone)]
pub struct Qwen38Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub eos_token_id: u32,
    pub pad_eos_token_id: u32,
    pub layer_types: Vec<bool>, // true = linear_attention, false = full_attention
    pub has_mtp: bool,
}

impl Qwen38Config {
    pub fn is_qwen38_dir(dir: &Path) -> bool {
        let p = dir.join("config.json");
        if !p.exists() {
            return false;
        }
        if let Ok(txt) = fs::read_to_string(p) {
            let is_q35 = txt.contains("\"qwen3_5\"")
                || txt.contains("\"qwen3_5_text\"")
                || txt.contains("Qwen3_5ForConditionalGeneration");
            let is_moe = txt.contains("\"num_experts\"");
            return is_q35 && !is_moe;
        }
        false
    }

    pub fn from_dir(dir: &Path) -> Result<Self, BackendError> {
        let cfg_txt = fs::read_to_string(dir.join("config.json"))
            .map_err(|e| BackendError::Device(format!("read config.json: {e}")))?;
        let root = parse_json(&cfg_txt)
            .map_err(|e| BackendError::Shape(format!("parse config.json: {e}")))?;
        let tc = root.get("text_config").unwrap_or(&root);

        let get_u = |k: &str, def: usize| -> usize {
            tc.get(k).and_then(|v| v.as_u64()).map(|x| x as usize).unwrap_or(def)
        };
        let get_f = |k: &str, def: f64| -> f64 {
            tc.get(k).and_then(|v| v.as_f64()).unwrap_or(def)
        };

        let hidden_size = get_u("hidden_size", 5120);
        let intermediate_size = get_u("intermediate_size", 17408);
        let num_hidden_layers = get_u("num_hidden_layers", 64);
        let num_attention_heads = get_u("num_attention_heads", 24);
        let num_key_value_heads = get_u("num_key_value_heads", 4);
        let head_dim = get_u("head_dim", 256);
        let linear_num_key_heads = get_u("linear_num_key_heads", 16);
        let linear_num_value_heads = get_u("linear_num_value_heads", 48);
        let linear_key_head_dim = get_u("linear_key_head_dim", 128);
        let linear_value_head_dim = get_u("linear_value_head_dim", 128);
        let linear_conv_kernel_dim = get_u("linear_conv_kernel_dim", 4);
        let vocab_size = get_u("vocab_size", 248320);
        let rms_norm_eps = get_f("rms_norm_eps", 1e-6) as f32;
        let rope_params = tc.get("rope_parameters");
        let rope_theta = rope_params
            .and_then(|r| r.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .unwrap_or_else(|| get_f("rope_theta", 10_000_000.0));
        let partial_rotary_factor = rope_params
            .and_then(|r| r.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
            .unwrap_or_else(|| get_f("partial_rotary_factor", 0.25));

        let pad_eos_token_id = tc
            .get("eos_token_id")
            .and_then(|v| v.as_u64().or_else(|| v.as_arr().and_then(|a| a.first()?.as_u64())))
            .unwrap_or(248044) as u32;
        let eos_token_id = 248046u32; // <|im_end|>

        let full_interval = get_u("full_attention_interval", 4);
        let mut layer_types = Vec::with_capacity(num_hidden_layers);
        if let Some(arr) = tc.get("layer_types").and_then(|v| v.as_arr()) {
            for v in arr {
                layer_types.push(v.as_str() == Some("linear_attention"));
            }
        }
        if layer_types.len() != num_hidden_layers {
            layer_types.clear();
            for l in 0..num_hidden_layers {
                layer_types.push((l + 1) % full_interval != 0);
            }
        }
        let has_mtp = get_u("mtp_num_hidden_layers", 0) > 0;

        Ok(Self {
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            vocab_size,
            rms_norm_eps,
            rope_theta,
            partial_rotary_factor,
            eos_token_id,
            pad_eos_token_id,
            layer_types,
            has_mtp,
        })
    }

    #[inline]
    pub fn conv_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim * 2
            + self.linear_num_value_heads * self.linear_value_head_dim
    }

    #[inline]
    pub fn gdn_v_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    #[inline]
    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }
}

struct LinearAttnWeights {
    in_proj_qkv: DenseWeight,
    in_proj_z: DenseWeight,
    in_proj_a: CuDevicePtr, // BF16 [nv, H]
    in_proj_b: CuDevicePtr, // BF16 [nv, H]
    conv1d_w: CuDevicePtr,  // BF16 [conv_dim, 4]
    a_log: CuDevicePtr,     // BF16 [nv]
    dt_bias: CuDevicePtr,   // BF16 [nv]
    norm_w: CuDevicePtr,    // BF16 [128]
    out_proj: DenseWeight,
}

struct FullAttnWeights {
    q_proj: DenseWeight, // [2 * nq * head_dim, H]
    k_proj: DenseWeight, // [nkv * head_dim, H]
    v_proj: DenseWeight, // [nkv * head_dim, H]
    o_proj: DenseWeight, // [H, nq * head_dim]
    q_norm: CuDevicePtr, // BF16 [head_dim]
    k_norm: CuDevicePtr, // BF16 [head_dim]
}

enum AttnWeights {
    Linear(LinearAttnWeights),
    Full(FullAttnWeights),
}

struct DenseLayerWeights {
    input_layernorm: CuDevicePtr,          // BF16 [H] (GemmaRMSNorm 1+w)
    attn: AttnWeights,
    post_attention_layernorm: CuDevicePtr, // BF16 [H] (GemmaRMSNorm 1+w)
    gate_proj: DenseWeight,                // [I, H]
    up_proj: DenseWeight,                  // [I, H]
    down_proj: DenseWeight,                // [H, I]
}

struct MtpWeights {
    pre_fc_norm_emb: CuDevicePtr, // BF16 [H]
    pre_fc_norm_hid: CuDevicePtr, // BF16 [H]
    fc: DenseWeight,              // [H, 2*H] (input = concat[norm(emb), norm(hid)])
    layer: DenseLayerWeights,     // Full Attn + Dense MLP
    final_norm: CuDevicePtr,      // BF16 [H]
}

struct LinearLayerState {
    d_conv_state: CuDevicePtr, // F32 [3, conv_dim]
    d_gdn_state: CuDevicePtr,  // F32 [nv, 128, 128]
    d_conv_snap: CuDevicePtr,
    d_gdn_snap: CuDevicePtr,
    d_qkv_save: CuDevicePtr,   // F32 [MAX_BATCH, conv_dim]
    d_a_save: CuDevicePtr,     // F32 [MAX_BATCH, nv]
    d_b_save: CuDevicePtr,     // F32 [MAX_BATCH, nv]
}

struct FullLayerState {
    d_k_cache: CuDevicePtr, // BF16 [max_seq, nkv * head_dim]
    d_v_cache: CuDevicePtr, // BF16 [max_seq, nkv * head_dim]
}

enum LayerState {
    Linear(LinearLayerState),
    Full(FullLayerState),
}

enum BatchLayerPool {
    Linear {
        d_conv_base: CuDevicePtr, // F32 [max_batch, 3, conv_dim]
        d_gdn_base: CuDevicePtr,  // F32 [max_batch, nv, 128, 128]
    },
    PagedFull {
        full_idx: usize,
    },
}

/// Dequantize native FP8 block-128 weight to BF16 bytes (used only when user forces
/// `COCOON_QWEN38_DENSE=nvfp4` on an FP8 checkpoint so 27B fits inside 24 GB VRAM!).
fn dequant_fp8_b128_to_bf16(w_fp8: &[u8], scales_f32: &[f32], n: usize, k: usize) -> Vec<u8> {
    let lut = build_e4m3_lut();
    let bk = k / 128;
    let mut out = vec![0u8; n * k * 2];
    let threads = cocoon_format::num_cpus().min(16).max(1);
    let chunk = (n + threads - 1) / threads;
    std::thread::scope(|s| {
        let mut rest = out.as_mut_slice();
        let mut r0 = 0usize;
        let lut_ref = &lut;
        while r0 < n {
            let take = chunk.min(n - r0);
            let (part, next) = rest.split_at_mut(take * k * 2);
            s.spawn(move || {
                for lr in 0..take {
                    let r = r0 + lr;
                    let rb = r / 128;
                    let w_row = &w_fp8[r * k..(r + 1) * k];
                    let dst = &mut part[lr * k * 2..(lr + 1) * k * 2];
                    for cb in 0..bk {
                        let sc = scales_f32[rb * bk + cb];
                        let base = cb * 128;
                        for j in 0..128 {
                            let v = lut_ref[w_row[base + j] as usize] * sc;
                            let b = ((v.to_bits() + 0x7FFF + ((v.to_bits() >> 16) & 1)) >> 16) as u16;
                            let o = (base + j) * 2;
                            dst[o..o + 2].copy_from_slice(&b.to_le_bytes());
                        }
                    }
                }
            });
            r0 += take;
            rest = next;
        }
    });
    out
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
        other => Err(BackendError::Shape(format!("expected BF16/F32 norm tensor, got {other:?}"))),
    }
}

fn raw_to_f32_vec(dt: SafeDtype, raw: &[u8]) -> Result<Vec<f32>, BackendError> {
    match dt {
        SafeDtype::F32 => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        SafeDtype::BF16 => Ok(raw
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect()),
        other => Err(BackendError::Shape(format!("expected F32/BF16 scale tensor, got {other:?}"))),
    }
}

struct Q38BoundaryData {
    h_f32: Vec<f32>,
    xn_f32: Vec<f32>,
    preq: (bool, bool),
    xq_u8: Vec<u8>,
    xs_f32: Vec<f32>,
    xb_u16: Vec<u16>,
}

enum Q38PpCmd {
    ResetState,
    BatchPrepare { req_max_batch: usize },
    BatchResetSlot { sid: usize },
    BatchFreeSlot { sid: usize },
    SingleForward {
        m: usize,
        pos: usize,
        is_prefill: bool,
        save_recurrent: bool,
        compute_logits: bool,
        last_only_logits: bool,
        want_raw_logits: bool,
        sample_spec: Option<(SampleSpec, u64)>,
        bnd: Q38BoundaryData,
    },
    BatchStepMicro {
        micro_idx: usize,
        sids: Vec<usize>,
        compute_logits: bool,
        specs: Vec<SampleSpec>,
        step_idxs: Vec<u64>,
        want_sampled: bool,
        bnd: Q38BoundaryData,
    },
    BatchPrefillChunk {
        sid: usize,
        m: usize,
        compute_logits: bool,
        spec: SampleSpec,
        step_idx: u64,
        want_sampled: bool,
        bnd: Q38BoundaryData,
    },
    BatchPrefillPacked {
        seg_meta: Vec<(usize, usize, usize, usize)>,
        logit_flags: Vec<(bool, SampleSpec, u64)>,
        bnd: Q38BoundaryData,
    },
    Shutdown,
}

enum Q38PpResp {
    Ack,
    BatchPrepared(usize),
    SingleOut {
        greedy_ids: Vec<u32>,
        raw_logits: Option<Vec<f32>>,
        sampled: Option<SampledToken>,
    },
    BatchStepMicroOut {
        micro_idx: usize,
        greedy_ids: Vec<u32>,
        sampled: Vec<SampledToken>,
    },
    BatchPrefillChunkOut {
        greedy: Option<u32>,
        sampled: Option<SampledToken>,
    },
    BatchPrefillPackedOut(Vec<Option<SampledToken>>),
}

struct Qwen38PpTail {
    tx_in: Sender<Q38PpCmd>,
    rx_out: Receiver<Result<Q38PpResp, BackendError>>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl Qwen38PpTail {
    fn roundtrip(&self, cmd: Q38PpCmd) -> Result<Q38PpResp, BackendError> {
        self.tx_in
            .send(cmd)
            .map_err(|_| BackendError::Device("qwen38 PP pipeline channel closed".into()))?;
        self.rx_out
            .recv()
            .map_err(|_| BackendError::Device("qwen38 PP pipeline response closed".into()))?
    }
}

impl Drop for Qwen38PpTail {
    fn drop(&mut self) {
        let _ = self.tx_in.send(Q38PpCmd::Shutdown);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Weight slicing specification for Tensor Parallelism (`TP = 1, 2, 4, 8`).
#[derive(Clone, Copy, Debug)]
enum TpSlice {
    Full,
    Rows(usize, usize),
    Cols(usize, usize),
    /// Three disjoint row ranges concatenated (for GDN `in_proj_qkv` and `conv1d_w`).
    QkvRows([(usize, usize); 3]),
}

impl TpSlice {
    fn out_dims(self, n: usize, k: usize) -> (usize, usize) {
        match self {
            Self::Full => (n, k),
            Self::Rows(r0, r1) => (r1 - r0, k),
            Self::Cols(c0, c1) => (n, c1 - c0),
            Self::QkvRows(rs) => (rs.iter().map(|&(a, b)| b - a).sum(), k),
        }
    }
}

fn slice_u8_matrix(src: &[u8], n: usize, row_bytes: usize, sl: TpSlice, col_div: usize, col_mul: usize) -> Vec<u8> {
    match sl {
        TpSlice::Full => src.to_vec(),
        TpSlice::Rows(r0, r1) => src[r0 * row_bytes..r1 * row_bytes].to_vec(),
        TpSlice::Cols(c0, c1) => {
            let b0 = (c0 / col_div) * col_mul;
            let b1 = (c1 / col_div) * col_mul;
            let len = b1 - b0;
            let mut out = Vec::with_capacity(n * len);
            for r in 0..n {
                let base = r * row_bytes;
                out.extend_from_slice(&src[base + b0..base + b1]);
            }
            out
        }
        TpSlice::QkvRows(rs) => {
            let tot_rows: usize = rs.iter().map(|&(a, b)| b - a).sum();
            let mut out = Vec::with_capacity(tot_rows * row_bytes);
            for (r0, r1) in rs {
                out.extend_from_slice(&src[r0 * row_bytes..r1 * row_bytes]);
            }
            out
        }
    }
}

fn slice_fp8_scales(src: &[f32], n: usize, k: usize, sl: TpSlice) -> Vec<f32> {
    let nb = n / 128;
    let kb = k / 128;
    match sl {
        TpSlice::Full => src.to_vec(),
        TpSlice::Rows(r0, r1) => src[(r0 / 128) * kb..(r1 / 128) * kb].to_vec(),
        TpSlice::Cols(c0, c1) => {
            let cb0 = c0 / 128;
            let cb1 = c1 / 128;
            let mut out = Vec::with_capacity(nb * (cb1 - cb0));
            for rb in 0..nb {
                out.extend_from_slice(&src[rb * kb + cb0..rb * kb + cb1]);
            }
            out
        }
        TpSlice::QkvRows(rs) => {
            let tot_rb: usize = rs.iter().map(|&(a, b)| (b - a) / 128).sum();
            let mut out = Vec::with_capacity(tot_rb * kb);
            for (r0, r1) in rs {
                out.extend_from_slice(&src[(r0 / 128) * kb..(r1 / 128) * kb]);
            }
            out
        }
    }
}

enum Q38TpCmd {
    ResetState,
    BatchPrepare { req_max_batch: usize },
    BatchResetSlot { sid: usize },
    BatchFreeSlot { sid: usize },
    SingleForward {
        tokens: Vec<u32>,
        pos: usize,
        is_prefill: bool,
        save_recurrent: bool,
        compute_logits: bool,
        last_only_logits: bool,
    },
    BatchStepExec {
        sids: Vec<usize>,
        tokens: Vec<u32>,
        compute_logits: bool,
    },
    BatchStepExecGreedy {
        sids: Vec<usize>,
        tokens: Vec<u32>,
    },
    BatchPrefillChunk {
        sid: usize,
        tokens: Vec<u32>,
        compute_logits: bool,
    },
    BatchPrefillPacked {
        seg_meta: Vec<(usize, usize, usize, usize)>,
        packed_toks: Vec<u32>,
        logit_flags: Vec<bool>,
    },
    Shutdown,
}

enum Q38TpResp {
    Ack,
    BatchPrepared(usize),
    LocalArgmax(Vec<(f32, u32)>),
}

struct Qwen38TpPool {
    arena: Arc<TpPcieArena>,
    txs: Vec<Sender<Q38TpCmd>>,
    rxs: Vec<Receiver<Result<Q38TpResp, BackendError>>>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl Qwen38TpPool {
    fn broadcast_async(&self, mk: impl Fn() -> Q38TpCmd) -> Result<(), BackendError> {
        for tx in &self.txs {
            tx.send(mk())
                .map_err(|_| BackendError::Device("qwen38 TP worker channel closed".into()))?;
        }
        Ok(())
    }

    fn wait_acks(&self) -> Result<(), BackendError> {
        for rx in &self.rxs {
            let _ = rx
                .recv()
                .map_err(|_| BackendError::Device("qwen38 TP worker ack closed".into()))??;
        }
        Ok(())
    }

    fn wait_batch_prepared(&self, cap0: usize) -> Result<usize, BackendError> {
        let mut cap = cap0;
        for rx in &self.rxs {
            match rx
                .recv()
                .map_err(|_| BackendError::Device("qwen38 TP worker prepare closed".into()))??
            {
                Q38TpResp::BatchPrepared(wcap) => cap = cap.min(wcap),
                _ => return Err(BackendError::Device("unexpected TP response to BatchPrepare".into())),
            }
        }
        Ok(cap)
    }
}

impl Drop for Qwen38TpPool {
    fn drop(&mut self) {
        for tx in &self.txs {
            let _ = tx.send(Q38TpCmd::Shutdown);
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

pub struct Qwen38Engine {
    pub cfg: Qwen38Config,
    pub spec: crate::model_spec::ModelSpec,
    pub nv: CocoonNvBackend,
    pub pp_topo: PpTopology,
    pub tp_topo: TpTopology,
    tp_rank: Option<TpRankHandle>,
    tp_pool: Option<Qwen38TpPool>,
    use_sm120_fp8_ktree: bool,
    v_offset: usize,
    v_local: usize,
    d_logits_local: CuDevicePtr,
    d_tp_chunk_out: CuDevicePtr,
    tp_chunk_out_bytes: usize,
    layer_start: usize,
    layer_end: usize,
    is_first_stage: bool,
    is_last_stage: bool,
    boundary_next_is_linear: bool,
    boundary_next_all_fp8: bool,
    pp_tail: Option<Qwen38PpTail>,
    stream: CuStream,
    stream_aux: CuStream,
    ev_aux_fork: CuEvent,
    ev_aux_join: CuEvent,
    ev_df_ingest: CuEvent,
    df_ingest_pending: bool,
    ev_rb_done: CuEvent,
    rb_pending: bool,
    pub vram_allocated_bytes: usize,
    max_seq: usize,

    embed_tokens_bf16: Arc<Vec<u16>>, // [vocab_size, H] shared across TP ranks on host
    d_embed_bf16: CuDevicePtr,        // Optional VRAM-resident BF16 embed table (zero CPU gather!)
    d_tok_ids: CuDevicePtr,      // U32 [scratch_rows] for GPU embedding gather
    d_pack_pos: CuDevicePtr,     // U32 [MAX_BATCH] for packed multi-slot prefill
    d_pack_sids: CuDevicePtr,    // U32 [MAX_BATCH] for packed multi-slot prefill
    layers: Vec<DenseLayerWeights>,
    final_norm: CuDevicePtr,     // BF16 [H]
    lm_head: DenseWeight,        // [vocab_size, H]
    lm_head_draft: DenseWeight,  // NVFP4 [vocab_size, H] for fast MTP draft
    mtp: Option<MtpWeights>,

    d_rope_cos: CuDevicePtr,     // F32 [max_seq, 32]
    d_rope_sin: CuDevicePtr,     // F32 [max_seq, 32]
    d_pos: CuDevicePtr,          // U32 [1]
    d_single_sid: CuDevicePtr,   // U32 [1] for single-slot paged prefill
    d_wy_scratch: CuDevicePtr,   // Chunk-64 WY GDN scratch [(ceil(pc/64) + max_b) * nv * 73728]
    d_wy_decay: CuDevicePtr,     // Chunk-64 WY GDN decay [(ceil(pc/64) + max_b) * nv * 4]
    d_wy_meta: CuDevicePtr,      // Packed WY slot metadata [MAX_BATCH * 4] U32
    d_conv_meta: CuDevicePtr,    // Packed Conv1D metadata [MAX_BATCH * 4] U32 ([sid, tok_off, len, 0])
    wy_chunks_cap: usize,
    logits_max_batch: usize,

    use_graphs: bool,
    main_graphs: [Option<CuGraphExec>; 4],
    mtp_draft_graph: Option<CuGraphExec>,
    snapshot_graph: Option<CuGraphExec>,

    layer_states: Vec<LayerState>,
    mtp_kv_state: Option<FullLayerState>,
    cur_pos: usize,
    cached_tokens: Vec<u32>,

    // Reusable scratch buffers
    d_h: CuDevicePtr,        // F32 [MAX_BATCH, H]
    d_xn: CuDevicePtr,       // F32 [MAX_BATCH, H]
    d_blk_out: CuDevicePtr,  // F32 [MAX_BATCH, H]
    d_qkv: CuDevicePtr,      // F32 [MAX_BATCH, conv_dim]
    d_qkv_conv: CuDevicePtr, // F32 [MAX_BATCH, conv_dim]
    d_z: CuDevicePtr,        // F32 [MAX_BATCH, gdn_v_dim]
    d_a: CuDevicePtr,        // F32 [MAX_BATCH, nv]
    d_b: CuDevicePtr,        // F32 [MAX_BATCH, nv]
    d_attn_tmp: CuDevicePtr, // F32 [MAX_BATCH, max(gdn_v_dim, q_dim)]
    d_attn_out: CuDevicePtr, // F32 [MAX_BATCH, max(gdn_v_dim, q_dim)]
    d_qproj: CuDevicePtr,    // F32 [MAX_BATCH, 2 * q_dim]
    d_k_in: CuDevicePtr,     // F32 [MAX_BATCH, kv_dim]
    d_v_in: CuDevicePtr,     // F32 [MAX_BATCH, kv_dim]
    d_q_split: CuDevicePtr,  // F32 [MAX_BATCH, q_dim]
    d_q_gate: CuDevicePtr,   // F32 [MAX_BATCH, q_dim]
    d_mlp_mid: CuDevicePtr,  // F32 [prefill_chunk, intermediate_size] (also gate scratch on Hopper)
    d_mlp_up: CuDevicePtr,   // F32 [prefill_chunk, intermediate_size] (up scratch on Hopper WGMMA)
    d_logits: CuDevicePtr,   // F32 [MAX_BATCH, vocab_size]
    d_am_vals: CuDevicePtr,  // F32 [MAX_BATCH, 64]
    d_am_idxs: CuDevicePtr,  // U32 [MAX_BATCH, 64]
    d_mtp_emb: CuDevicePtr,  // F32 [prefill_chunk, H]
    d_mtp_cat: CuDevicePtr,  // F32 [prefill_chunk, 2 * H] ([e_norm, h_norm])
    d_mtp_h: CuDevicePtr,    // F32 [H]
    d_mtp_xn: CuDevicePtr,   // F32 [prefill_chunk, H]
    pub prefill_chunk: usize,
    sampler: Option<GpuLogitsSampler>,

    owned_ptrs: Vec<CuDevicePtr>,
    /// Shared block-library `B = 1..=64` batch state, CUDA Graphs, and 64-token Paged BF16 KV Pool.
    batch_graph_table: Option<BatchGraphTable>,
    paged_kv: Option<PagedKvPool>,
    full_layer_idx: Vec<usize>,
    batch_layer_pools: Vec<BatchLayerPool>,
    pub mtp_steps: usize,
    pub think_budget: Option<usize>,
    pub gdn_state_bf16: bool,
    profile_once: bool,
    pub dflash2: Option<crate::blocks::dflash2::DFlash2Engine>,
    pub dflash2_governor_enabled: bool,
    pub dflash2_prefill_skip_mask: u64,
    pub solospec: Option<crate::blocks::solospec::SoloSpecEngine>,
    solospec_carry: Vec<crate::blocks::solospec::SoloSpecCarryState>,
    solospec_embed_scratch: Vec<f32>,
    d_solospec_pos_bidir: CuDevicePtr,
    solospec_draft_graphs: Vec<Option<CuGraphExec>>,
    pub spec_telemetry: crate::qwen4::SpecTelemetry,
    dflash2_verify_max_b: usize,
    dflash2_verify_use_s0: bool,
    d_ver_sids: CuDevicePtr,
    d_ver_pos: CuDevicePtr,
    d_ver_slot_sids: CuDevicePtr,
    d_ver_n_match: CuDevicePtr,
    d_ver_rej_mask: CuDevicePtr,
    d_ver_rb_const: CuDevicePtr,
    d_ver_sub_sids: CuDevicePtr,
    d_ver_sub_src: CuDevicePtr,
    d_ver_part_o: CuDevicePtr,
    d_ver_part_ml: CuDevicePtr,
    d_ver_conv_snaps: Vec<CuDevicePtr>,
    d_ver_gdn_snaps: Vec<CuDevicePtr>,
    d_ver_save_qkv: Vec<CuDevicePtr>,
    d_ver_save_a: Vec<CuDevicePtr>,
    d_ver_save_b: Vec<CuDevicePtr>,
    verify_graphs: Vec<Vec<Option<CuGraphExec>>>,
    rollback_graphs: Vec<Vec<Option<CuGraphExec>>>,
    b1_s0_rollback_graphs: Vec<Option<CuGraphExec>>,
    s0_restore_graphs: Vec<Option<CuGraphExec>>,
    s0_replay_step_graphs: Vec<Vec<Option<CuGraphExec>>>,
    /// Persistent 8 KiB pinned host buffer (Verify [0..2304) disjoint from Rollback [2560..5120); Lean 4 verified).
    h_ver_pinned: Option<PinnedHostBuf>,
    sam_pool: crate::blocks::SamLookupPool,
}

impl Drop for Qwen38Engine {
    fn drop(&mut self) {
        let _ = self.nv.drv.sync_stream(self.stream);
        for g in &mut self.main_graphs {
            if let Some(exec) = g.take() {
                self.nv.drv.destroy_graph_exec(exec);
            }
        }
        if let Some(exec) = self.mtp_draft_graph.take() {
            self.nv.drv.destroy_graph_exec(exec);
        }
        if let Some(exec) = self.snapshot_graph.take() {
            self.nv.drv.destroy_graph_exec(exec);
        }
        if let Some(ref mut bt) = self.batch_graph_table {
            bt.destroy(&self.nv);
        }
        if let Some(ref mut pkv) = self.paged_kv {
            pkv.destroy(&self.nv);
        }
        for row in &mut self.verify_graphs {
            for g in row.iter_mut() {
                if let Some(exec) = g.take() {
                    self.nv.drv.destroy_graph_exec(exec);
                }
            }
        }
        for row in &mut self.rollback_graphs {
            for g in row.iter_mut() {
                if let Some(exec) = g.take() {
                    self.nv.drv.destroy_graph_exec(exec);
                }
            }
        }
        for g in &mut self.b1_s0_rollback_graphs {
            if let Some(exec) = g.take() {
                self.nv.drv.destroy_graph_exec(exec);
            }
        }
        for g in &mut self.s0_restore_graphs {
            if let Some(exec) = g.take() {
                self.nv.drv.destroy_graph_exec(exec);
            }
        }
        for row in &mut self.s0_replay_step_graphs {
            for g in row.iter_mut() {
                if let Some(exec) = g.take() {
                    self.nv.drv.destroy_graph_exec(exec);
                }
            }
        }
        if let Some(ref mut df) = self.dflash2 {
            df.free_gpu(&self.nv);
        }
        for g in &mut self.solospec_draft_graphs {
            if let Some(exec) = g.take() {
                self.nv.drv.destroy_graph_exec(exec);
            }
        }
        if let Some(ref mut ss) = self.solospec {
            ss.free_gpu(&self.nv);
        }
        for &p in &self.owned_ptrs {
            if p != 0 {
                self.nv.drv.free(p);
            }
        }
        self.h_ver_pinned = None;
        if let Some(ref mut sampler) = self.sampler {
            sampler.free(&self.nv);
        }
        let _ = self.nv.drv.sync_stream(self.stream_aux);
        self.nv.drv.destroy_event(self.ev_aux_fork);
        self.nv.drv.destroy_event(self.ev_aux_join);
        self.nv.drv.destroy_event(self.ev_df_ingest);
        self.nv.drv.destroy_event(self.ev_rb_done);
        self.nv.drv.destroy_stream(self.stream_aux);
        self.nv.drv.destroy_stream(self.stream);
    }
}

impl Qwen38Engine {
    pub fn gpu_count(&self) -> usize {
        if self.tp_topo.is_distributed() {
            self.tp_topo.world_size()
        } else {
            self.pp_topo.gpu_count()
        }
    }

    pub fn gpu_interconnect_topology(&self) -> &str {
        if self.tp_topo.is_distributed() {
            &self.tp_topo.interconnect_label
        } else {
            &self.pp_topo.interconnect_label
        }
    }

    #[inline]
    pub fn use_sm120_fp8_ktree(&self) -> bool {
        self.use_sm120_fp8_ktree
    }

    #[inline]
    fn ktree_chunks_for_k(&self, k: u32, is_row_parallel: bool) -> Option<u32> {
        if !self.use_sm120_fp8_ktree || k % 128 != 0 {
            return None;
        }
        let kb = k / 128;
        let target = if is_row_parallel {
            self.tp_topo.local_k_chunks()
        } else {
            8u32
        };
        if kb % target == 0 {
            return Some(target);
        }
        if !is_row_parallel {
            for &c in &[4u32, 2, 1] {
                if kb % c == 0 {
                    return Some(c);
                }
            }
        }
        None
    }

    #[inline]
    fn ktree_h_chunks(&self) -> Option<u32> {
        self.ktree_chunks_for_k(self.cfg.hidden_size as u32, false)
    }

    #[inline]
    fn ktree_row_chunks(&self, k_local: u32) -> Option<u32> {
        self.ktree_chunks_for_k(k_local, true)
    }

    #[inline]
    fn tp_allreduce_blk(&self, m: usize, barrier_idx: usize) -> Result<(), BackendError> {
        if let Some(ref tr) = self.tp_rank {
            tr.allreduce_sum_f32(&self.nv, self.d_blk_out, m * self.cfg.hidden_size, barrier_idx, self.stream)?;
        }
        Ok(())
    }

    pub fn load(
        nv: CocoonNvBackend,
        dir: &Path,
        max_seq: usize,
    ) -> Result<Self, BackendError> {
        let cfg = Qwen38Config::from_dir(dir)?;
        let tp_topo = TpTopology::from_env_or_single(0).map_err(BackendError::Shape)?;
        let pp_topo = PpTopology::from_env_or_single(0, cfg.num_hidden_layers, 1)
            .map_err(BackendError::Shape)?;
        if tp_topo.is_distributed() && pp_topo.is_distributed() {
            return Err(BackendError::Shape(
                "COCOON_TP_GPUS and COCOON_PP_GPUS cannot be combined on qwen38".into(),
            ));
        }

        if tp_topo.is_distributed() {
            let g = tp_topo.world_size();
            if cfg.num_attention_heads % g != 0
                || cfg.linear_num_key_heads % g != 0
                || cfg.linear_num_value_heads % g != 0
                || cfg.intermediate_size % (128 * g) != 0
                || (cfg.linear_num_value_heads * 128) % (128 * g) != 0
                || (cfg.num_attention_heads * cfg.head_dim) % (128 * g) != 0
                || cfg.vocab_size % 128 != 0
            {
                return Err(BackendError::Shape(format!(
                    "qwen38 dims (nq={}, nk={}, nv={}, I={}, V={}) not evenly shardable for TP={g}",
                    cfg.num_attention_heads,
                    cfg.linear_num_key_heads,
                    cfg.linear_num_value_heads,
                    cfg.intermediate_size,
                    cfg.vocab_size
                )));
            }
            // Read embed_tokens ONCE on host and share across all TP ranks.
            let repo0 = ShardRepo::open(dir)?;
            let lm_pfx = if repo0.map.contains_key("model.language_model.embed_tokens.weight") {
                "model.language_model"
            } else {
                "model"
            };
            let (_, _, emb_raw) = repo0.read_bytes(&format!("{lm_pfx}.embed_tokens.weight"))?;
            let shared_emb: Arc<Vec<u16>> = Arc::new(
                emb_raw
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect(),
            );
            drop(emb_raw);
            drop(repo0);

            // Cap TP prefill_chunk at 2048 so every layer allreduce fits in a single barrier slot.
            let max_ar_elems = 2048usize.saturating_mul(cfg.hidden_size);
            let max_logits_elems = MAX_BATCH.saturating_mul(cfg.vocab_size);
            let arena = TpPcieArena::allocate(&nv, g, max_ar_elems, max_logits_elems)?;

            let mut init_rxs: Vec<Receiver<Result<(usize, usize), BackendError>>> = Vec::with_capacity(g - 1);
            let mut txs: Vec<Sender<Q38TpCmd>> = Vec::with_capacity(g - 1);
            let mut rxs: Vec<Receiver<Result<Q38TpResp, BackendError>>> = Vec::with_capacity(g - 1);
            let mut handles = Vec::with_capacity(g - 1);

            for r in 1..g {
                let ord = tp_topo.gpu_ordinals[r];
                let d_clone = dir.to_path_buf();
                let tp_clone = tp_topo.clone();
                let pp_clone = pp_topo.clone();
                let arena_clone = Arc::clone(&arena);
                let emb_clone = Arc::clone(&shared_emb);
                let (init_tx, init_rx) = mpsc::channel::<Result<(usize, usize), BackendError>>();
                let (cmd_tx, cmd_rx) = mpsc::channel::<Q38TpCmd>();
                let (resp_tx, resp_rx) = mpsc::channel::<Result<Q38TpResp, BackendError>>();
                init_rxs.push(init_rx);
                txs.push(cmd_tx);
                rxs.push(resp_rx);

                let h = std::thread::Builder::new()
                    .name(format!("cocoon-q38-tp-{r}"))
                    .spawn(move || {
                        let rank_res = (|| -> Result<Qwen38Engine, BackendError> {
                            let w_nv = CocoonNvBackend::init(ord)?;
                            let tr = arena_clone.attach_rank(&w_nv, r)?;
                            Qwen38Engine::load_stage(
                                w_nv,
                                &d_clone,
                                max_seq,
                                0,
                                cfg.num_hidden_layers,
                                true,
                                true,
                                pp_clone,
                                tp_clone,
                                Some(tr),
                                Some(emb_clone),
                            )
                        })();
                        let mut eng = match rank_res {
                            Ok(s) => {
                                let _ = init_tx.send(Ok((s.vram_allocated_bytes, s.prefill_chunk)));
                                s
                            }
                            Err(e) => {
                                let _ = init_tx.send(Err(e));
                                return;
                            }
                        };
                        Self::tp_worker_loop(&mut eng, cmd_rx, resp_tx);
                    })
                    .map_err(|e| BackendError::Device(format!("spawn cocoon-q38-tp-{r}: {e}")))?;
                handles.push(h);
            }

            let tr0 = arena.attach_rank(&nv, 0)?;
            let mut eng0 = Self::load_stage(
                nv,
                dir,
                max_seq,
                0,
                cfg.num_hidden_layers,
                true,
                true,
                pp_topo,
                tp_topo,
                Some(tr0),
                Some(shared_emb),
            )?;
            let mut total_vram = eng0.vram_allocated_bytes;
            let mut min_pc = eng0.prefill_chunk;
            for (i, rx) in init_rxs.into_iter().enumerate() {
                let (wvram, wpc) = rx
                    .recv()
                    .map_err(|_| BackendError::Device(format!("qwen38 TP rank {} init channel closed", i + 1)))??;
                total_vram += wvram;
                min_pc = min_pc.min(wpc);
            }
            eng0.vram_allocated_bytes = total_vram;
            eng0.prefill_chunk = min_pc;
            eng0.tp_pool = Some(Qwen38TpPool {
                arena,
                txs,
                rxs,
                handles,
            });
            eprintln!(
                "[cocoon-qwen38] Multi-GPU TP={g} ready (topology={}, gpus={:?}, total_vram={:.2} GiB, prefill_chunk={min_pc}, ktree={})",
                eng0.tp_topo.interconnect_label,
                eng0.tp_topo.gpu_ordinals,
                total_vram as f64 / 1073741824.0,
                eng0.use_sm120_fp8_ktree,
            );
            return Ok(eng0);
        }

        if !pp_topo.is_distributed() {
            return Self::load_stage(
                nv,
                dir,
                max_seq,
                0,
                cfg.num_hidden_layers,
                true,
                true,
                pp_topo,
                tp_topo,
                None,
                None,
            );
        }

        let g = pp_topo.gpu_count();
        let ranges = pp_topo.stage_ranges.clone();
        let ordinals = pp_topo.gpu_ordinals.clone();
        let dir_owned = dir.to_path_buf();
        let topo_for_workers = pp_topo.clone();

        // Load Stage 0 on the caller's CUDA backend while spawning stages 1..G-1 in parallel!
        let mut init_rxs: Vec<Receiver<Result<(usize, usize), BackendError>>> = Vec::with_capacity(g - 1);
        let (tx_head, mut cur_rx) = mpsc::channel::<Q38PpCmd>();
        let (tx_final, rx_final) = mpsc::channel::<Result<Q38PpResp, BackendError>>();
        let mut handles = Vec::with_capacity(g - 1);

        for r in 1..g {
            let is_last = r + 1 == g;
            let (ls, le) = ranges[r];
            let ord = ordinals[r];
            let d_clone = dir_owned.clone();
            let topo_clone = topo_for_workers.clone();
            let tp_single = tp_topo.clone();
            let (init_tx, init_rx) = mpsc::channel::<Result<(usize, usize), BackendError>>();
            init_rxs.push(init_rx);

            let (next_tx_opt, next_rx_opt) = if is_last {
                (None, None)
            } else {
                let (t, rx) = mpsc::channel::<Q38PpCmd>();
                (Some(t), Some(rx))
            };
            let rx_me = cur_rx;
            let tx_done = tx_final.clone();

            let h = std::thread::Builder::new()
                .name(format!("cocoon-q38-pp-{r}"))
                .spawn(move || {
                    let stage_res = (|| -> Result<Qwen38Engine, BackendError> {
                        let w_nv = CocoonNvBackend::init(ord)?;
                        Qwen38Engine::load_stage(
                            w_nv,
                            &d_clone,
                            max_seq,
                            ls,
                            le,
                            false,
                            is_last,
                            topo_clone,
                            tp_single,
                            None,
                            None,
                        )
                    })();
                    let mut stage = match stage_res {
                        Ok(s) => {
                            let _ = init_tx.send(Ok((s.vram_allocated_bytes, s.prefill_chunk)));
                            s
                        }
                        Err(e) => {
                            let _ = init_tx.send(Err(e));
                            return;
                        }
                    };
                    Self::pp_worker_loop(&mut stage, rx_me, next_tx_opt, tx_done);
                })
                .map_err(|e| BackendError::Device(format!("spawn cocoon-q38-pp-{r}: {e}")))?;
            handles.push(h);
            if let Some(nrx) = next_rx_opt {
                cur_rx = nrx;
            } else {
                let (_dt, dr) = mpsc::channel();
                cur_rx = dr;
            }
        }

        let mut eng0 = Self::load_stage(
            nv,
            dir,
            max_seq,
            ranges[0].0,
            ranges[0].1,
            true,
            false,
            pp_topo,
            tp_topo,
            None,
            None,
        )?;
        let mut total_vram = eng0.vram_allocated_bytes;
        let mut min_pc = eng0.prefill_chunk;
        for (i, rx) in init_rxs.into_iter().enumerate() {
            let (wvram, wpc) = rx
                .recv()
                .map_err(|_| BackendError::Device(format!("qwen38 PP stage {} init channel closed", i + 1)))??;
            total_vram += wvram;
            min_pc = min_pc.min(wpc);
        }
        eng0.vram_allocated_bytes = total_vram;
        eng0.prefill_chunk = min_pc;
        eng0.pp_tail = Some(Qwen38PpTail {
            tx_in: tx_head,
            rx_out: rx_final,
            handles,
        });
        eprintln!(
            "[cocoon-qwen38] Multi-GPU PP={g} ready (topology={}, ranges={:?}, total_vram={:.2} GiB, prefill_chunk={min_pc})",
            eng0.pp_topo.interconnect_label,
            eng0.pp_topo.stage_ranges,
            total_vram as f64 / 1073741824.0,
        );
        Ok(eng0)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_stage(
        nv: CocoonNvBackend,
        dir: &Path,
        max_seq: usize,
        layer_start: usize,
        layer_end: usize,
        is_first_stage: bool,
        is_last_stage: bool,
        pp_topo: PpTopology,
        tp_topo: TpTopology,
        tp_rank: Option<TpRankHandle>,
        shared_emb: Option<Arc<Vec<u16>>>,
    ) -> Result<Self, BackendError> {
        let t0 = Instant::now();
        let mut cfg = Qwen38Config::from_dir(dir)?;
        let repo = ShardRepo::open(dir)?;
        let stream = nv.drv.create_stream()?;
        let stream_aux = nv.drv.create_stream()?;
        let ev_aux_fork = nv.drv.create_fast_event()?;
        let ev_aux_join = nv.drv.create_fast_event()?;
        let ev_df_ingest = nv.drv.create_fast_event()?;
        let ev_rb_done = nv.drv.create_fast_event()?;

        let tp_world = tp_topo.world_size();
        let tp_r = tp_rank.as_ref().map(|t| t.rank as usize).unwrap_or(0);
        let is_tp_rank0 = tp_r == 0;

        let lm_pfx = if repo.map.contains_key("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else {
            "model"
        };
        cfg.has_mtp = !pp_topo.is_distributed() && !tp_topo.is_distributed() && repo.map.contains_key("mtp.fc.weight");

        // Optional precision override: `auto` (keep native NVFP4/FP8; quantize BF16->FP8),
        // `bf16`, `fp8`, or `nvfp4` (fits 27B Dense in ~16.5 GiB on RTX 4090 / Spark!).
        let env_mode = std::env::var("COCOON_QWEN38_DENSE").ok();
        let is_nvfp4_ckpt = repo.map.keys().any(|k| k.ends_with(".weight_scale_2"));
        // On non-Hopper consumer/prosumer/workstation GPUs (8..96 GB), quantize ALL residual FP8 & BF16
        // dense layers of an NVFP4 checkpoint to NVFP4-g16 (409 NVFP4 / 0 FP8, ~16.5 GiB, C2-500 verified
        // 91.00% acc / 0.2% trunc, and 0-ULP sm_120 identical across RTX 5090 & RTX PRO 6000; opt-out via
        // COCOON_QWEN38_DENSE=auto/fp8). Hopper GPUs (H100/H200) keep native FP8 unchanged.
        let override_mode: Option<DenseMode> = match env_mode.as_deref() {
            Some("bf16") | Some("BF16") => Some(DenseMode::Bf16),
            Some("fp8") | Some("FP8") => Some(DenseMode::Fp8),
            Some("nvfp4") | Some("NVFP4") | Some("q4") => Some(DenseMode::NvFp4),
            Some("auto") | Some("AUTO") => None,
            _ if !nv.use_hopper_wgmma && is_nvfp4_ckpt => Some(DenseMode::NvFp4),
            _ => None,
        };
        let default_bf16_mode = override_mode.unwrap_or(DenseMode::Fp8);

        let use_sm120_fp8_ktree = !nv.use_hopper_wgmma
            && nv.fn_sm120_fp8_decode_preq_ktree.is_some()
            && nv.fn_sm120_fp8_prefill_preq_ktree.is_some()
            && nv.sm120_fp8_xq_cap > 0
            && std::env::var("COCOON_SM120_FP8_KTREE").ok().as_deref() != Some("0");

        let use_graphs = std::env::var("COCOON_CUDA_GRAPHS")
            .ok()
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
            && nv.drv.graphs_supported();
        let mtp_env = std::env::var("COCOON_QWEN38_MTP")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());
        let think_budget = std::env::var("COCOON_THINK_BUDGET")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0);

        struct Alloc<'a> {
            nv: &'a CocoonNvBackend,
            repo: &'a ShardRepo,
            override_mode: Option<DenseMode>,
            default_bf16_mode: DenseMode,
            owned_ptrs: Vec<CuDevicePtr>,
            vram_bytes: usize,
            cnt_nvfp4: usize,
            cnt_fp8: usize,
            cnt_bf16: usize,
        }
        impl<'a> Alloc<'a> {
            fn alloc(&mut self, bytes: usize) -> Result<CuDevicePtr, BackendError> {
                let p = self.nv.drv.alloc(bytes.max(16))?;
                self.owned_ptrs.push(p);
                self.vram_bytes += bytes;
                Ok(p)
            }
            fn upload_u8(&mut self, bytes: &[u8]) -> Result<CuDevicePtr, BackendError> {
                let p = self.nv.drv.upload(bytes)?;
                self.owned_ptrs.push(p);
                self.vram_bytes += bytes.len();
                Ok(p)
            }
            fn upload_f32(&mut self, vals: &[f32]) -> Result<CuDevicePtr, BackendError> {
                let p = self.nv.drv.upload(vals)?;
                self.owned_ptrs.push(p);
                self.vram_bytes += vals.len() * 4;
                Ok(p)
            }
            fn load_bf16(&mut self, name: &str) -> Result<CuDevicePtr, BackendError> {
                let (dt, _, raw) = self.repo.read_bytes(name)?;
                let b16 = raw_to_bf16_bytes(dt, raw)?;
                self.upload_u8(&b16)
            }
            fn load_bf16_slice(
                &mut self,
                name: &str,
                n_full: usize,
                row_elems: usize,
                sl: TpSlice,
            ) -> Result<CuDevicePtr, BackendError> {
                let (dt, _, raw) = self.repo.read_bytes(name)?;
                let b16 = raw_to_bf16_bytes(dt, raw)?;
                let sliced = slice_u8_matrix(&b16, n_full, row_elems * 2, sl, 1, 2);
                self.upload_u8(&sliced)
            }
            fn load_linear_mode(
                &mut self,
                prefix: &str,
                n: usize,
                k: usize,
                mode: DenseMode,
            ) -> Result<DenseWeight, BackendError> {
                self.load_linear_sliced(prefix, n, k, TpSlice::Full, Some(mode))
            }
            fn load_linear_sliced(
                &mut self,
                prefix: &str,
                n_full: usize,
                k_full: usize,
                sl: TpSlice,
                forced_mode: Option<DenseMode>,
            ) -> Result<DenseWeight, BackendError> {
                let w_key = format!("{prefix}.weight");
                let s_nv_key = format!("{prefix}.weight_scale");
                let s2_nv_key = format!("{prefix}.weight_scale_2");
                let s_fp8_key = format!("{prefix}.weight_scale_inv");
                let (n, k) = sl.out_dims(n_full, k_full);
                let eff_override = forced_mode.or(self.override_mode);

                // 1. Native ModelOpt NVFP4
                if self.repo.map.contains_key(&s_nv_key) && self.repo.map.contains_key(&s2_nv_key) {
                    let (_, _, w_u8) = self.repo.read_bytes(&w_key)?;
                    let (_, _, s_e4m3) = self.repo.read_bytes(&s_nv_key)?;
                    let scale2 = self.repo.read_f32_scalar(&s2_nv_key)?;
                    let w_s = slice_u8_matrix(&w_u8, n_full, k_full / 2, sl, 2, 1);
                    let s_s = slice_u8_matrix(&s_e4m3, n_full, k_full / 16, sl, 16, 1);
                    let d_w = self.upload_u8(&w_s)?;
                    let d_s = self.upload_u8(&s_s)?;
                    self.cnt_nvfp4 += 1;
                    return Ok(DenseWeight::NvFp4 { d_w, d_s, scale2 });
                }

                // 2. Native FP8 block-128
                if self.repo.map.contains_key(&s_fp8_key) {
                    let (_, _, w_fp8) = self.repo.read_bytes(&w_key)?;
                    let (sdt, _, s_raw) = self.repo.read_bytes(&s_fp8_key)?;
                    let scales_full = raw_to_f32_vec(sdt, &s_raw)?;
                    let w_s = slice_u8_matrix(&w_fp8, n_full, k_full, sl, 1, 1);
                    let scales = slice_fp8_scales(&scales_full, n_full, k_full, sl);
                    if eff_override == Some(DenseMode::NvFp4) && k % 16 == 0 {
                        let bf16 = dequant_fp8_b128_to_bf16(&w_s, &scales, n, k);
                        let (w4, s8, sc2) = quantize_bf16_to_nvfp4_g16(&bf16, n, k);
                        let d_w = self.upload_u8(&w4)?;
                        let d_s = self.upload_u8(&s8)?;
                        self.cnt_nvfp4 += 1;
                        return Ok(DenseWeight::NvFp4 { d_w, d_s, scale2: sc2 });
                    }
                    let d_w = self.upload_u8(&w_s)?;
                    let d_s = self.upload_f32(&scales)?;
                    self.cnt_fp8 += 1;
                    return Ok(DenseWeight::Fp8 { d_w, d_s });
                }

                // 2b. Native ModelOpt per-tensor FP8 (`F8_E4M3` + scalar `weight_scale`, no `weight_scale_2`)
                if self.repo.map.contains_key(&s_nv_key) && !self.repo.map.contains_key(&s2_nv_key) {
                    let (wdt, _, w_fp8) = self.repo.read_bytes(&w_key)?;
                    if wdt == SafeDtype::F8E4M3 && n % 128 == 0 && k % 128 == 0 {
                        let scale = self.repo.read_f32_scalar(&s_nv_key)?;
                        let w_s = slice_u8_matrix(&w_fp8, n_full, k_full, sl, 1, 1);
                        let scales = vec![scale; (n / 128) * (k / 128)];
                        if eff_override == Some(DenseMode::NvFp4) && k % 16 == 0 {
                            let bf16 = dequant_fp8_b128_to_bf16(&w_s, &scales, n, k);
                            let (w4, s8, sc2) = quantize_bf16_to_nvfp4_g16(&bf16, n, k);
                            let d_w = self.upload_u8(&w4)?;
                            let d_s = self.upload_u8(&s8)?;
                            self.cnt_nvfp4 += 1;
                            return Ok(DenseWeight::NvFp4 { d_w, d_s, scale2: sc2 });
                        }
                        let d_w = self.upload_u8(&w_s)?;
                        let d_s = self.upload_f32(&scales)?;
                        self.cnt_fp8 += 1;
                        return Ok(DenseWeight::Fp8 { d_w, d_s });
                    }
                }

                // 3. Native BF16 (e.g. Sparkle-1.1 BF16, lm_head, or MTP)
                let (dt, _, raw) = self.repo.read_bytes(&w_key)?;
                let b16 = raw_to_bf16_bytes(dt, raw)?;
                let b16_s = slice_u8_matrix(&b16, n_full, k_full * 2, sl, 1, 2);
                let target_mode = forced_mode.unwrap_or(self.default_bf16_mode);
                self.upload_bf16_with_mode(&b16_s, n, k, target_mode)
            }
            fn upload_bf16_with_mode(
                &mut self,
                raw: &[u8],
                n: usize,
                k: usize,
                mode: DenseMode,
            ) -> Result<DenseWeight, BackendError> {
                match mode {
                    DenseMode::NvFp4 if k % 16 == 0 => {
                        let (w4, s8, sc2) = quantize_bf16_to_nvfp4_g16(raw, n, k);
                        let d_w = self.upload_u8(&w4)?;
                        let d_s = self.upload_u8(&s8)?;
                        self.cnt_nvfp4 += 1;
                        Ok(DenseWeight::NvFp4 { d_w, d_s, scale2: sc2 })
                    }
                    DenseMode::Fp8 if n % 128 == 0 && k % 128 == 0 => {
                        let (w8, s32) = quantize_bf16_to_fp8_b128(raw, n, k);
                        let d_w = self.upload_u8(&w8)?;
                        let d_s = self.upload_f32(&s32)?;
                        self.cnt_fp8 += 1;
                        Ok(DenseWeight::Fp8 { d_w, d_s })
                    }
                    _ => {
                        let d_w = self.upload_u8(raw)?;
                        self.cnt_bf16 += 1;
                        Ok(DenseWeight::Bf16(d_w))
                    }
                }
            }
            fn will_be_fp8(&self, prefix: &str, n: usize, k: usize) -> bool {
                let s_nv = format!("{prefix}.weight_scale");
                let s2_nv = format!("{prefix}.weight_scale_2");
                let s_fp8 = format!("{prefix}.weight_scale_inv");
                if self.repo.map.contains_key(&s_nv) && self.repo.map.contains_key(&s2_nv) {
                    return false;
                }
                if self.repo.map.contains_key(&s_fp8) {
                    return !(self.override_mode == Some(DenseMode::NvFp4) && k % 16 == 0);
                }
                if self.repo.map.contains_key(&s_nv) && !self.repo.map.contains_key(&s2_nv) {
                    return !(self.override_mode == Some(DenseMode::NvFp4) && k % 16 == 0)
                        && n % 128 == 0
                        && k % 128 == 0;
                }
                self.default_bf16_mode == DenseMode::Fp8 && n % 128 == 0 && k % 128 == 0
            }
        }

        let mut mem = Alloc {
            nv: &nv,
            repo: &repo,
            override_mode,
            default_bf16_mode,
            owned_ptrs: Vec::with_capacity(1024),
            vram_bytes: 0,
            cnt_nvfp4: 0,
            cnt_fp8: 0,
            cnt_bf16: 0,
        };
        if let Some(ref tr) = tp_rank {
            let sp = tr.stage_vram_ptr();
            if sp != 0 {
                mem.owned_ptrs.push(sp);
            }
        }

        // Record global dims before applying TP rank-local sharding to `cfg`.
        let h = cfg.hidden_size;
        let global_i = cfg.intermediate_size;
        let global_nk = cfg.linear_num_key_heads;
        let global_nv = cfg.linear_num_value_heads;
        let global_nq = cfg.num_attention_heads;
        let global_nkv = cfg.num_key_value_heads;
        let global_conv_dim = cfg.conv_dim();
        let global_k_dim = global_nk * cfg.linear_key_head_dim;
        let global_v_dim = cfg.gdn_v_dim();
        let global_q_dim = cfg.q_dim();
        let global_kv_dim = cfg.kv_dim();

        let (v_offset, v_local) = if tp_world > 1 {
            let v_blks = cfg.vocab_size / 128;
            let s = ((tp_r * v_blks) / tp_world) * 128;
            let e = (((tp_r + 1) * v_blks) / tp_world) * 128;
            cfg.intermediate_size = global_i / tp_world;
            cfg.linear_num_key_heads = global_nk / tp_world;
            cfg.linear_num_value_heads = global_nv / tp_world;
            cfg.num_attention_heads = global_nq / tp_world;
            cfg.num_key_value_heads = (global_nkv / tp_world).max(1);
            (s, e - s)
        } else {
            (0, cfg.vocab_size)
        };

        let i_dim = cfg.intermediate_size;
        let conv_dim = cfg.conv_dim();
        let v_dim = cfg.gdn_v_dim();
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let nv_h = cfg.linear_num_value_heads;
        let k_dim_local = cfg.linear_num_key_heads * cfg.linear_key_head_dim;

        let sl_i_rows = if tp_world > 1 { TpSlice::Rows(tp_r * i_dim, (tp_r + 1) * i_dim) } else { TpSlice::Full };
        let sl_i_cols = if tp_world > 1 { TpSlice::Cols(tp_r * i_dim, (tp_r + 1) * i_dim) } else { TpSlice::Full };
        let sl_qkv_rows = if tp_world > 1 {
            TpSlice::QkvRows([
                (tp_r * k_dim_local, (tp_r + 1) * k_dim_local),
                (global_k_dim + tp_r * k_dim_local, global_k_dim + (tp_r + 1) * k_dim_local),
                (2 * global_k_dim + tp_r * v_dim, 2 * global_k_dim + (tp_r + 1) * v_dim),
            ])
        } else {
            TpSlice::Full
        };
        let sl_v_rows = if tp_world > 1 { TpSlice::Rows(tp_r * v_dim, (tp_r + 1) * v_dim) } else { TpSlice::Full };
        let sl_v_cols = if tp_world > 1 { TpSlice::Cols(tp_r * v_dim, (tp_r + 1) * v_dim) } else { TpSlice::Full };
        let sl_nv_rows = if tp_world > 1 { TpSlice::Rows(tp_r * nv_h, (tp_r + 1) * nv_h) } else { TpSlice::Full };
        let sl_q2_rows = if tp_world > 1 { TpSlice::Rows(tp_r * 2 * q_dim, (tp_r + 1) * 2 * q_dim) } else { TpSlice::Full };
        let sl_q_cols = if tp_world > 1 { TpSlice::Cols(tp_r * q_dim, (tp_r + 1) * q_dim) } else { TpSlice::Full };
        let kv_head_start = (tp_r * global_nkv) / tp_world;
        let sl_kv_rows = if tp_world > 1 {
            let r0 = kv_head_start * cfg.head_dim;
            TpSlice::Rows(r0, r0 + kv_dim)
        } else {
            TpSlice::Full
        };
        let sl_lm_rows = if tp_world > 1 { TpSlice::Rows(v_offset, v_offset + v_local) } else { TpSlice::Full };

        // 1. Host-resident BF16 embed_tokens (+ direct VRAM copy on >= 28 GiB GPUs, e.g. RTX 5090 / 48+ GiB)
        let (_, tot_vram_early) = nv.drv.mem_get_info().unwrap_or((0, 0));
        let (d_embed_bf16, embed_tokens_bf16) = if is_first_stage {
            let want_vram_emb = tot_vram_early >= 28 * 1024 * 1024 * 1024
                && nv.fn_q4_embed_gather_bf16_to_hc.is_some();
            if let Some(emb_arc) = shared_emb {
                let d_emb = if want_vram_emb {
                    let bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(emb_arc.as_ptr() as *const u8, emb_arc.len() * 2)
                    };
                    mem.upload_u8(bytes)?
                } else {
                    0
                };
                (d_emb, emb_arc)
            } else {
                let (_, _, emb_raw) = repo.read_bytes(&format!("{lm_pfx}.embed_tokens.weight"))?;
                let d_emb = if want_vram_emb {
                    mem.upload_u8(&emb_raw)?
                } else {
                    0
                };
                let host_emb: Vec<u16> = emb_raw
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                (d_emb, Arc::new(host_emb))
            }
        } else {
            (0, Arc::new(Vec::new()))
        };

        // 2. Final norm + LM head (on last stage), or boundary next-layer input_layernorm (10 KiB on non-last stages)
        let (final_norm, lm_head, lm_head_draft, boundary_next_is_linear, boundary_next_all_fp8) = if is_last_stage {
            let f_norm = mem.load_bf16(&format!("{lm_pfx}.norm.weight"))?;
            let lm_head_key = if repo.map.contains_key("lm_head.weight") {
                "lm_head"
            } else {
                &format!("{lm_pfx}.embed_tokens")
            };
            let lm_head_mode = override_mode.unwrap_or(
                if repo
                    .map
                    .contains_key(&format!("{lm_pfx}.layers.0.mlp.gate_proj.weight_scale_2"))
                {
                    DenseMode::NvFp4
                } else {
                    DenseMode::Fp8
                },
            );
            let lm_h = mem.load_linear_sliced(lm_head_key, cfg.vocab_size, h, sl_lm_rows, Some(lm_head_mode))?;
            let lm_hd = if cfg.has_mtp {
                if matches!(lm_h, DenseWeight::NvFp4 { .. }) {
                    lm_h
                } else {
                    mem.load_linear_mode(lm_head_key, cfg.vocab_size, h, DenseMode::NvFp4)?
                }
            } else {
                lm_h
            };
            (f_norm, lm_h, lm_hd, false, false)
        } else {
            let b_pfx = format!("{lm_pfx}.layers.{layer_end}");
            let b_norm = mem.load_bf16(&format!("{b_pfx}.input_layernorm.weight"))?;
            let next_lin = cfg.layer_types[layer_end];
            let next_fp8 = if next_lin {
                mem.will_be_fp8(&format!("{b_pfx}.linear_attn.in_proj_qkv"), conv_dim, h)
                    && mem.will_be_fp8(&format!("{b_pfx}.linear_attn.in_proj_z"), v_dim, h)
            } else {
                mem.will_be_fp8(&format!("{b_pfx}.self_attn.q_proj"), 2 * q_dim, h)
                    && mem.will_be_fp8(&format!("{b_pfx}.self_attn.k_proj"), kv_dim, h)
                    && mem.will_be_fp8(&format!("{b_pfx}.self_attn.v_proj"), kv_dim, h)
            };
            (b_norm, DenseWeight::Bf16(0), DenseWeight::Bf16(0), next_lin, next_fp8)
        };

        // 3. Load this stage's transformer layers [layer_start..layer_end)
        let local_layers = layer_end - layer_start;
        let mut layers = Vec::with_capacity(local_layers);
        let mut n_lin = 0usize;
        let mut n_full = 0usize;
        for l in layer_start..layer_end {
            let pfx = format!("{lm_pfx}.layers.{l}");
            let input_layernorm = mem.load_bf16(&format!("{pfx}.input_layernorm.weight"))?;
            let attn = if cfg.layer_types[l] {
                n_lin += 1;
                AttnWeights::Linear(LinearAttnWeights {
                    in_proj_qkv: mem.load_linear_sliced(&format!("{pfx}.linear_attn.in_proj_qkv"), global_conv_dim, h, sl_qkv_rows, None)?,
                    in_proj_z: mem.load_linear_sliced(&format!("{pfx}.linear_attn.in_proj_z"), global_v_dim, h, sl_v_rows, None)?,
                    in_proj_a: mem.load_bf16_slice(&format!("{pfx}.linear_attn.in_proj_a.weight"), global_nv, h, sl_nv_rows)?,
                    in_proj_b: mem.load_bf16_slice(&format!("{pfx}.linear_attn.in_proj_b.weight"), global_nv, h, sl_nv_rows)?,
                    conv1d_w: mem.load_bf16_slice(&format!("{pfx}.linear_attn.conv1d.weight"), global_conv_dim, 4, sl_qkv_rows)?,
                    a_log: mem.load_bf16_slice(&format!("{pfx}.linear_attn.A_log"), global_nv, 1, sl_nv_rows)?,
                    dt_bias: mem.load_bf16_slice(&format!("{pfx}.linear_attn.dt_bias"), global_nv, 1, sl_nv_rows)?,
                    norm_w: mem.load_bf16(&format!("{pfx}.linear_attn.norm.weight"))?,
                    out_proj: mem.load_linear_sliced(&format!("{pfx}.linear_attn.out_proj"), h, global_v_dim, sl_v_cols, None)?,
                })
            } else {
                n_full += 1;
                AttnWeights::Full(FullAttnWeights {
                    q_proj: mem.load_linear_sliced(&format!("{pfx}.self_attn.q_proj"), 2 * global_q_dim, h, sl_q2_rows, None)?,
                    k_proj: mem.load_linear_sliced(&format!("{pfx}.self_attn.k_proj"), global_kv_dim, h, sl_kv_rows, None)?,
                    v_proj: mem.load_linear_sliced(&format!("{pfx}.self_attn.v_proj"), global_kv_dim, h, sl_kv_rows, None)?,
                    o_proj: mem.load_linear_sliced(&format!("{pfx}.self_attn.o_proj"), h, global_q_dim, sl_q_cols, None)?,
                    q_norm: mem.load_bf16(&format!("{pfx}.self_attn.q_norm.weight"))?,
                    k_norm: mem.load_bf16(&format!("{pfx}.self_attn.k_norm.weight"))?,
                })
            };
            let post_attention_layernorm =
                mem.load_bf16(&format!("{pfx}.post_attention_layernorm.weight"))?;
            let gate_proj = mem.load_linear_sliced(&format!("{pfx}.mlp.gate_proj"), global_i, h, sl_i_rows, None)?;
            let up_proj = mem.load_linear_sliced(&format!("{pfx}.mlp.up_proj"), global_i, h, sl_i_rows, None)?;
            let down_proj = mem.load_linear_sliced(&format!("{pfx}.mlp.down_proj"), h, global_i, sl_i_cols, None)?;
            layers.push(DenseLayerWeights {
                input_layernorm,
                attn,
                post_attention_layernorm,
                gate_proj,
                up_proj,
                down_proj,
            });
        }

        // 4. Optional MTP speculative draft head (`mtp.layers.0`)
        let mtp = if cfg.has_mtp {
            let pfx = "mtp.layers.0";
            let mtp_mode = DenseMode::NvFp4; // Fast & tiny draft head (0% impact on exact parity!)
            Some(MtpWeights {
                pre_fc_norm_emb: mem.load_bf16("mtp.pre_fc_norm_embedding.weight")?,
                pre_fc_norm_hid: mem.load_bf16("mtp.pre_fc_norm_hidden.weight")?,
                fc: mem.load_linear_mode("mtp.fc", h, 2 * h, mtp_mode)?,
                layer: DenseLayerWeights {
                    input_layernorm: mem.load_bf16(&format!("{pfx}.input_layernorm.weight"))?,
                    attn: AttnWeights::Full(FullAttnWeights {
                        q_proj: mem.load_linear_mode(&format!("{pfx}.self_attn.q_proj"), 2 * q_dim, h, mtp_mode)?,
                        k_proj: mem.load_linear_mode(&format!("{pfx}.self_attn.k_proj"), kv_dim, h, mtp_mode)?,
                        v_proj: mem.load_linear_mode(&format!("{pfx}.self_attn.v_proj"), kv_dim, h, mtp_mode)?,
                        o_proj: mem.load_linear_mode(&format!("{pfx}.self_attn.o_proj"), h, q_dim, mtp_mode)?,
                        q_norm: mem.load_bf16(&format!("{pfx}.self_attn.q_norm.weight"))?,
                        k_norm: mem.load_bf16(&format!("{pfx}.self_attn.k_norm.weight"))?,
                    }),
                    post_attention_layernorm: mem.load_bf16(&format!("{pfx}.post_attention_layernorm.weight"))?,
                    gate_proj: mem.load_linear_mode(&format!("{pfx}.mlp.gate_proj"), i_dim, h, mtp_mode)?,
                    up_proj: mem.load_linear_mode(&format!("{pfx}.mlp.up_proj"), i_dim, h, mtp_mode)?,
                    down_proj: mem.load_linear_mode(&format!("{pfx}.mlp.down_proj"), h, i_dim, mtp_mode)?,
                },
                final_norm: mem.load_bf16("mtp.norm.weight")?,
            })
        } else {
            None
        };

        // 5. Precompute partial NeoX RoPE cos/sin [max_seq, 32]
        let half_rot = ((cfg.head_dim as f64 * cfg.partial_rotary_factor) as usize) / 2;
        let mut rope_cos = vec![0.0f32; max_seq * half_rot];
        let mut rope_sin = vec![0.0f32; max_seq * half_rot];
        for pos in 0..max_seq {
            for j in 0..half_rot {
                let freq = 1.0f64 / cfg.rope_theta.powf((2 * j) as f64 / (2 * half_rot) as f64);
                let ang = (pos as f64) * freq;
                rope_cos[pos * half_rot + j] = ang.cos() as f32;
                rope_sin[pos * half_rot + j] = ang.sin() as f32;
            }
        }
        let d_rope_cos = mem.upload_f32(&rope_cos)?;
        let d_rope_sin = mem.upload_f32(&rope_sin)?;
        let d_pos = mem.alloc(16)?;
        let d_single_sid = mem.alloc(16)?;
        let d_pack_pos = mem.alloc(MAX_BATCH * 4)?;
        let d_pack_sids = mem.alloc(MAX_BATCH * 4)?;

        // 6. Sequence states for this stage's layers [layer_start..layer_end)
        let mut layer_states = Vec::with_capacity(local_layers);
        for l in layer_start..layer_end {
            if cfg.layer_types[l] {
                layer_states.push(LayerState::Linear(LinearLayerState {
                    d_conv_state: mem.alloc(3 * conv_dim * 4)?,
                    d_gdn_state: mem.alloc(nv_h * 128 * 128 * 4)?,
                    d_conv_snap: mem.alloc(3 * conv_dim * 4)?,
                    d_gdn_snap: mem.alloc(nv_h * 128 * 128 * 4)?,
                    d_qkv_save: mem.alloc(MTP_SAVE_SLOTS * conv_dim * 4)?,
                    d_a_save: mem.alloc(MTP_SAVE_SLOTS * nv_h * 4)?,
                    d_b_save: mem.alloc(MTP_SAVE_SLOTS * nv_h * 4)?,
                }));
            } else {
                let dkc = mem.alloc(max_seq * kv_dim * 2)?;
                let dvc = mem.alloc(max_seq * kv_dim * 2)?;
                nv.drv.memset_zero_async(dkc, max_seq * kv_dim * 2, stream)?;
                nv.drv.memset_zero_async(dvc, max_seq * kv_dim * 2, stream)?;
                layer_states.push(LayerState::Full(FullLayerState {
                    d_k_cache: dkc,
                    d_v_cache: dvc,
                }));
            }
        }
        let mtp_kv_state = if mtp.is_some() {
            let dkc = mem.alloc(max_seq * kv_dim * 2)?;
            let dvc = mem.alloc(max_seq * kv_dim * 2)?;
            nv.drv.memset_zero_async(dkc, max_seq * kv_dim * 2, stream)?;
            nv.drv.memset_zero_async(dvc, max_seq * kv_dim * 2, stream)?;
            Some(FullLayerState {
                d_k_cache: dkc,
                d_v_cache: dvc,
            })
        } else {
            None
        };

        // 7. Scratch buffers (sized for V7 Chunked Tensor Core Prefill!)
        let (_, tot_vram_boot) = nv.drv.mem_get_info().unwrap_or((0, 0));
        let prefill_chunk_raw: usize = std::env::var("COCOON_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if tot_vram_boot > 0 && tot_vram_boot < 12 * 1024 * 1024 * 1024 {
                32
            } else if tot_vram_boot >= 100 * 1024 * 1024 * 1024 {
                16384
            } else if tot_vram_boot >= 28 * 1024 * 1024 * 1024 {
                4096
            } else if tot_vram_boot >= 20 * 1024 * 1024 * 1024 {
                2560
            } else {
                128
            })
            .clamp(8, 16384);
        let prefill_chunk = if tp_world > 1 {
            prefill_chunk_raw.min(2048)
        } else {
            prefill_chunk_raw
        };
        let pc = prefill_chunk;
        let logits_max_batch = if tot_vram_boot > 0 && tot_vram_boot < 12 * 1024 * 1024 * 1024 {
            8
        } else {
            MAX_BATCH
        };
        let wy_chunks_cap = pc.div_ceil(64) + logits_max_batch;
        let d_wy_scratch = mem.alloc(wy_chunks_cap * nv_h * 73728)?;
        let d_wy_decay = mem.alloc(wy_chunks_cap * nv_h * 4)?;
        let d_wy_meta = mem.alloc(MAX_BATCH * 16)?;
        let d_conv_meta = mem.alloc(MAX_BATCH * 16)?;
        let scratch_rows = pc.max(logits_max_batch);
        let d_tok_ids = mem.alloc(scratch_rows * 4)?;
        let attn_dim = v_dim.max(q_dim);
        let d_h = mem.alloc(scratch_rows * h * 4)?;
        let d_xn = mem.alloc(scratch_rows * h * 4)?;
        let d_blk_out = mem.alloc(scratch_rows * h * 4)?;
        let d_qkv = mem.alloc(scratch_rows * conv_dim * 4)?;
        let d_qkv_conv = mem.alloc(scratch_rows * conv_dim * 4)?;
        let d_z = mem.alloc(scratch_rows * v_dim * 4)?;
        let d_a = mem.alloc(scratch_rows * nv_h * 4)?;
        let d_b = mem.alloc(scratch_rows * nv_h * 4)?;
        let d_attn_tmp = mem.alloc(scratch_rows * attn_dim * 4)?;
        let d_attn_out = mem.alloc(scratch_rows * attn_dim * 4)?;
        let d_qproj = mem.alloc(scratch_rows * 2 * q_dim * 4)?;
        let d_k_in = mem.alloc(scratch_rows * kv_dim * 4)?;
        let d_v_in = mem.alloc(scratch_rows * kv_dim * 4)?;
        let d_q_split = mem.alloc(scratch_rows * q_dim * 4)?;
        let d_q_gate = mem.alloc(scratch_rows * q_dim * 4)?;
        let d_mlp_mid = mem.alloc(scratch_rows * i_dim * 4)?;
        let d_mlp_up = if nv.use_hopper_wgmma || use_sm120_fp8_ktree || nv.fp16_x_cap > 0 {
            mem.alloc(scratch_rows * i_dim * 4)?
        } else {
            0
        };
        let (d_tp_chunk_out, tp_chunk_out_bytes) = if use_sm120_fp8_ktree {
            let max_n_local = i_dim.max(h).max(2 * q_dim).max(conv_dim);
            // Size chunk scratch to avoid 16x weight re-reads during 2K prefill on >=24 GB cards (0-ULP neutral).
            let cap_bytes: usize = if tot_vram_boot >= 28 * 1024 * 1024 * 1024 {
                600 * 1024 * 1024
            } else if tot_vram_boot >= 20 * 1024 * 1024 * 1024 {
                256 * 1024 * 1024
            } else {
                32 * 1024 * 1024
            };
            let row_bytes = 8usize * max_n_local * 4;
            let raw_rows = (cap_bytes / row_bytes.max(1)).min(2048);
            let tile_rows = if raw_rows >= 64 { (raw_rows / 64) * 64 } else { raw_rows.max(32) };
            let bytes = tile_rows * row_bytes;
            (mem.alloc(bytes)?, bytes)
        } else {
            (0, 0)
        };
        let (d_logits, d_logits_local, d_am_vals, d_am_idxs) = if is_last_stage {
            if tp_world > 1 {
                let dl_loc = mem.alloc(logits_max_batch * v_local * 4)?;
                if is_tp_rank0 {
                    (
                        mem.alloc(logits_max_batch * cfg.vocab_size * 4)?,
                        dl_loc,
                        mem.alloc(logits_max_batch * 64 * 4)?,
                        mem.alloc(logits_max_batch * 64 * 4)?,
                    )
                } else {
                    (
                        0,
                        dl_loc,
                        mem.alloc(logits_max_batch * 64 * 4)?,
                        mem.alloc(logits_max_batch * 64 * 4)?,
                    )
                }
            } else {
                let dl = mem.alloc(logits_max_batch * cfg.vocab_size * 4)?;
                (
                    dl,
                    dl,
                    mem.alloc(logits_max_batch * 64 * 4)?,
                    mem.alloc(logits_max_batch * 64 * 4)?,
                )
            }
        } else {
            (0, 0, 0, 0)
        };
        let mtp_pc = if mtp.is_some() { pc } else { 1 };
        let d_mtp_emb = mem.alloc(mtp_pc * h * 4)?;
        let d_mtp_cat = mem.alloc(mtp_pc * 2 * h * 4)?;
        let d_mtp_h = mem.alloc(h * 4)?;
        let d_mtp_xn = mem.alloc(mtp_pc * h * 4)?;

        let mut vram_bytes = mem.vram_bytes;
        let owned_ptrs = mem.owned_ptrs;
        let (c_nv4, c_fp8, c_bf16) = (mem.cnt_nvfp4, mem.cnt_fp8, mem.cnt_bf16);
        // cycle3-r85: Enable coalesced native Blackwell MXF4 (`fast21`, 838 TFLOP/s m16n8k64,
        // 0-ULP BI64 M=1..64) for Qwen3.8 NVFP4 on sm_120+/sm_121+. Verified C2-500 91.40% (0 trunc)
        // vs W4A16 90.60% (1 trunc), Basalt 89.80%, NInfer 91.00%. Opt out via COCOON_SM120_MXF4_DECODE=0.
        if !nv.use_hopper_wgmma
            && c_nv4 > 0
            && nv.fn_sm120_mxf4_coal_dec_bm8_bn16_sk4.is_some()
        {
            nv.set_mxf4_decode(true);
        }

        // Optional DFlash2 parallel block-8 drafter (`z-lab/Qwen3.8-27B-DFlash2`, Amendment 2 S1).
        let dflash2_governor_enabled = !matches!(
            std::env::var("COCOON_DFLASH2_GOVERNOR").ok().as_deref(),
            Some("0") | Some("off") | Some("OFF") | Some("false") | Some("FALSE")
        );
        let mut dflash2: Option<crate::blocks::dflash2::DFlash2Engine> = None;
        if is_first_stage && is_last_stage && !pp_topo.is_distributed() && !tp_topo.is_distributed() {
            if let Ok(df_path) = std::env::var("COCOON_DFLASH2_DIR") {
                let df_dir = Path::new(df_path.trim());
                if !df_path.trim().is_empty() && df_dir.exists() {
                    let df_prec = match std::env::var("COCOON_DFLASH2_PREC")
                        .ok()
                        .map(|s| s.trim().to_ascii_lowercase())
                        .as_deref()
                    {
                        Some("bf16") | Some("fp16") => crate::blocks::dflash2::DFlash2Precision::Bf16,
                        Some("fp8") | Some("e4m3") => crate::blocks::dflash2::DFlash2Precision::Fp8,
                        Some("nvfp4") | Some("fp4") => crate::blocks::dflash2::DFlash2Precision::NvFp4,
                        // Wave 2 (w2-r25 R25.1): Reverted w2-r23 R23.5 FP8 default — exact arena_b probe
                        // on clean 575W RTX 5090 proved NVFP4 DFlash2 beats FP8 across all 3 Qwen3.8 B=1
                        // workloads (+19.6% structured 498.2 vs 416.4, +2.7% code, +0.7% prose).
                        _ if !nv.use_hopper_wgmma && nv.mxf4_decode_active() => {
                            crate::blocks::dflash2::DFlash2Precision::NvFp4
                        }
                        // cycle3-r95: Lowered >=28 GB -> >=22 GB so 24 GB RTX 4090 (SM89) also uses
                        // native FP8 block-128 DFlash2 drafter (1.92 GB fits comfortably with 16.5 GB Qwen3.8).
                        _ if !nv.use_hopper_wgmma && tot_vram_boot >= 22 * 1024 * 1024 * 1024 && nv.use_native_fp8_mma => {
                            crate::blocks::dflash2::DFlash2Precision::Fp8
                        }
                        _ if !nv.use_hopper_wgmma => crate::blocks::dflash2::DFlash2Precision::NvFp4,
                        _ => crate::blocks::dflash2::DFlash2Precision::Bf16,
                    };
                    let (df_streams, df_max_b) = if tot_vram_boot > 0 && tot_vram_boot < 20 * 1024 * 1024 * 1024 {
                        (2usize, 1usize)
                    } else if tot_vram_boot > 0 && tot_vram_boot < 28 * 1024 * 1024 * 1024 {
                        // cycle3-r71: 24 GB cards (RTX 4090 / 3090) unlock B=8 DFlash2 via 7x smaller s0 ring
                        // (+60 MiB ring KV for 8 streams vs 2 streams).
                        (8usize, 8usize)
                    } else if tot_vram_boot > 0 && tot_vram_boot < 44 * 1024 * 1024 * 1024 {
                        (16usize, 8usize)
                    } else {
                        (64usize, 8usize)
                    };
                    let mut df_eng = crate::blocks::dflash2::DFlash2Engine::load(
                        &nv,
                        df_dir,
                        df_prec,
                        df_streams,
                        df_max_b,
                        max_seq,
                        prefill_chunk.max(64),
                        0,
                        stream,
                    )?;
                    if !nv.use_hopper_wgmma {
                        // cycle3-r93: Calibrate Qwen3.8 B=1 governor to actual verify/off ratio
                        // (13.4 ms / 10.7 ms = 1.25) with fast 4-step cooldown (was 1.45 / 12,
                        // which dropped 8-10 steps/req on prose into slow off-mode despite AL~3.0).
                        let be: f32 = std::env::var("COCOON_DFLASH2_BREAKEVEN_B1")
                            .ok()
                            .and_then(|v| v.parse::<f32>().ok())
                            .unwrap_or(1.25);
                        df_eng.governor_mut().set_breakeven_b1(be);
                        df_eng.governor_mut().set_cooldown_len(4);
                        if df_max_b >= 8 {
                            // cycle3-r85: With fast21 coalesced MXF4 BM=32 (or fast20 BM=32 on Ada/Ampere),
                            // M=32 (B=8, k=3) reads the 16.6 GB dense weights ONLY ONCE at native 838 TFLOP/s,
                            // unlocking B=8 DFlash2 on 24..32+ GB GPUs while preserving Amendment 2 B3 via breakeven_b8.
                            // cycle3-r96: Keep B=8 DFlash2 on Ada/Blackwell only; on Ampere sm_86 (RTX 3090),
                            // W4A16 M=32 verify slightly trails spec-off B=8 (26.9 vs 28.4 tok/s -> Amendment 2 B3).
                            let (sm_maj, sm_min) = cocoon_core::CocoonBackend::capabilities(&nv).compute_capability;
                            let has_mxf4_bm32 = nv.mxf4_decode_active()
                                && nv.fn_sm120_mxf4_coal_dec_bm32_bn16_sk4.is_some();
                            let has_bm32 = (has_mxf4_bm32
                                || (nv.fn_sm120_nvfp4_smem_zstc_dec_bm32_bn16_sk4.is_some()
                                    && cocoon_nv::CocoonNvBackend::sm120_fast20_enabled()
                                    && !(sm_maj == 8 && sm_min < 9)))
                                && tot_vram_boot >= 22 * 1024 * 1024 * 1024;
                            let max_b: usize = std::env::var("COCOON_DFLASH2_MAX_BATCH")
                                .ok()
                                .and_then(|v| v.parse().ok())
                                .filter(|&v| v > 0)
                                .unwrap_or(if has_bm32 { 8 } else { 1 });
                            let be_b8: f32 = std::env::var("COCOON_DFLASH2_BREAKEVEN_B8")
                                .ok()
                                .and_then(|v| v.parse::<f32>().ok())
                                .filter(|v| v.is_finite() && *v > 0.0)
                                .unwrap_or(if has_mxf4_bm32 { 1.55 } else if has_bm32 { 1.65 } else { 2.20 });
                            df_eng.governor_mut().set_max_batch(max_b);
                            df_eng.governor_mut().set_breakeven_b8(be_b8);
                        }
                    }
                    vram_bytes += df_eng.vram_budget_info().total_bytes() as usize;
                    dflash2 = Some(df_eng);
                }
            }
        }

        // Optional SoloSpec two-pass self-speculation LoRA adapter (`nvidia/Qwen3.8-27B-SoloSpec`, Amendment 10 SS-2).
        let mut solospec: Option<crate::blocks::solospec::SoloSpecEngine> = None;
        if dflash2.is_none() && is_first_stage && is_last_stage && !pp_topo.is_distributed() && !tp_topo.is_distributed() {
            if let Ok(ss_path) = std::env::var("COCOON_SOLOSPEC_DIR") {
                let ss_dir = Path::new(ss_path.trim());
                if !ss_path.trim().is_empty() && ss_dir.exists() {
                    let ss_width: usize = std::env::var("COCOON_SOLOSPEC_WIDTH")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(crate::blocks::solospec::SOLOSPEC_DEFAULT_WIDTH)
                        .clamp(4, 32);
                    let ss_mask_tok: u32 = std::env::var("COCOON_SOLOSPEC_MASK_TOKEN")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(248077u32);
                    let ss_eng = crate::blocks::solospec::SoloSpecEngine::load(
                        &nv,
                        ss_dir,
                        cfg.num_hidden_layers,
                        &cfg.layer_types,
                        ss_mask_tok,
                        ss_width,
                    )?;
                    vram_bytes += ss_eng.vram_bytes;
                    solospec = Some(ss_eng);
                }
            }
        }

        let mtp_default = if nv.profile_mode == cocoon_format::profile::ProfileMode::Attested { 0 } else { 1 };
        let mtp_steps = if dflash2.is_some() || solospec.is_some() {
            0
        } else if mtp.is_some() {
            mtp_env.unwrap_or(mtp_default).min(3)
        } else {
            0
        };

        let boot_s = t0.elapsed().as_secs_f64();
        let fmt_tag = if c_nv4 > c_fp8 && c_nv4 > c_bf16 {
            "NVFP4-g16"
        } else if c_fp8 >= c_bf16 {
            "FP8-b128"
        } else {
            "BF16"
        };
        let spec_label = if let Some(ref df) = dflash2 {
            format!(
                "DFlash2(block={}, prec={}, gov={})",
                df.block_size(),
                df.precision().as_str(),
                if dflash2_governor_enabled { "ON" } else { "OFF" },
            )
        } else if let Some(ref ss) = solospec {
            format!(
                "SoloSpec(width={}, rank={}, scale={:.1}, litetree={})",
                ss.cfg.width, ss.cfg.rank, ss.cfg.scale, ss.cfg.has_litetree
            )
        } else if mtp_steps > 0 {
            format!("ACTIVE (K={} / MTP={}, NVFP4-draft)", mtp_steps + 1, mtp_steps)
        } else {
            "OFF".into()
        };
        eprintln!(
            "[cocoon-qwen38] Booted Qwen3.8/Sparkle-1.x Dense ({fmt_tag}, prefill={prefill_chunk}, graphs={}) in {boot_s:.2}s | VRAM: {:.2} GiB | L={} ({n_lin} GDN + {n_full} QSA) H={h} I={i_dim} | Weights: {c_nv4} NVFP4, {c_fp8} FP8, {c_bf16} BF16 | Spec: {spec_label}",
            if use_graphs { "ON" } else { "OFF" },
            vram_bytes as f64 / 1073741824.0,
            cfg.num_hidden_layers,
        );

        let sampler = if is_last_stage && is_tp_rank0 {
            Some(GpuLogitsSampler::alloc(&nv, logits_max_batch)?)
        } else {
            None
        };
        let mut full_layer_idx = vec![0usize; local_layers];
        let mut fi = 0usize;
        for (local_l, l) in (layer_start..layer_end).enumerate() {
            if !cfg.layer_types[l] {
                full_layer_idx[local_l] = fi;
                fi += 1;
            }
        }
        let quant = if c_nv4 > 0 {
            crate::model_spec::QuantScheme::NvFp4Group16
        } else if c_fp8 > 0 {
            crate::model_spec::QuantScheme::Fp8Block128
        } else {
            crate::model_spec::QuantScheme::Bf16
        };
        let spec = crate::model_spec::ModelSpec::from_qwen38(&cfg, quant);
        let h_ver_pinned = nv.drv.alloc_pinned_host(8192).ok();
        let mut eng = Self {
            cfg,
            spec,
            nv,
            pp_topo,
            tp_topo,
            tp_rank,
            tp_pool: None,
            use_sm120_fp8_ktree,
            v_offset,
            v_local,
            d_logits_local,
            d_tp_chunk_out,
            tp_chunk_out_bytes,
            layer_start,
            layer_end,
            is_first_stage,
            is_last_stage,
            boundary_next_is_linear,
            boundary_next_all_fp8,
            pp_tail: None,
            stream,
            stream_aux,
            ev_aux_fork,
            ev_aux_join,
            ev_df_ingest,
            df_ingest_pending: false,
            ev_rb_done,
            rb_pending: false,
            vram_allocated_bytes: vram_bytes,
            max_seq,
            embed_tokens_bf16,
            d_embed_bf16,
            d_tok_ids,
            d_pack_pos,
            d_pack_sids,
            layers,
            final_norm,
            lm_head,
            lm_head_draft,
            mtp,
            d_rope_cos,
            d_rope_sin,
            d_pos,
            d_single_sid,
            d_wy_scratch,
            d_wy_decay,
            d_wy_meta,
            d_conv_meta,
            wy_chunks_cap,
            logits_max_batch,
            use_graphs,
            main_graphs: [None, None, None, None],
            mtp_draft_graph: None,
            snapshot_graph: None,
            layer_states,
            mtp_kv_state,
            cur_pos: 0,
            cached_tokens: Vec::new(),
            d_h,
            d_xn,
            d_blk_out,
            d_qkv,
            d_qkv_conv,
            d_z,
            d_a,
            d_b,
            d_attn_tmp,
            d_attn_out,
            d_qproj,
            d_k_in,
            d_v_in,
            d_q_split,
            d_q_gate,
            d_mlp_mid,
            d_mlp_up,
            d_logits,
            d_am_vals,
            d_am_idxs,
            d_mtp_emb,
            d_mtp_cat,
            d_mtp_h,
            d_mtp_xn,
            prefill_chunk,
            sampler,
            owned_ptrs,
            batch_graph_table: None,
            paged_kv: None,
            full_layer_idx,
            batch_layer_pools: Vec::new(),
            mtp_steps,
            think_budget,
            // Default to F32 GDN recurrent state matching config.json `mamba_ssm_dtype = float32`
            // (Amendment 8 A3.2/A3.3 proved BF16 GDN stalls long-horizon decay above 12K tokens;
            // explicit COCOON_GDN_STATE_BF16=1 or COCOON_GDN_STATE_F32=0 opt-in stays available).
            gdn_state_bf16: std::env::var("COCOON_GDN_STATE_BF16").ok().as_deref() == Some("1")
                || std::env::var("COCOON_GDN_STATE_F32").ok().as_deref() == Some("0"),
            profile_once: matches!(std::env::var("COCOON_PROFILE").ok().as_deref(), Some("1") | Some("prefill"))
                || std::env::var("COCOON_Q38_PROF").ok().as_deref() == Some("1"),
            dflash2,
            dflash2_governor_enabled,
            dflash2_prefill_skip_mask: 0,
            solospec,
            solospec_carry: Vec::new(),
            solospec_embed_scratch: Vec::new(),
            d_solospec_pos_bidir: 0,
            solospec_draft_graphs: Vec::new(),
            spec_telemetry: crate::qwen4::SpecTelemetry::default(),
            dflash2_verify_max_b: 0,
            dflash2_verify_use_s0: false,
            d_ver_sids: 0,
            d_ver_pos: 0,
            d_ver_slot_sids: 0,
            d_ver_n_match: 0,
            d_ver_rej_mask: 0,
            d_ver_rb_const: 0,
            d_ver_sub_sids: 0,
            d_ver_sub_src: 0,
            d_ver_part_o: 0,
            d_ver_part_ml: 0,
            d_ver_conv_snaps: Vec::new(),
            d_ver_gdn_snaps: Vec::new(),
            d_ver_save_qkv: Vec::new(),
            d_ver_save_a: Vec::new(),
            d_ver_save_b: Vec::new(),
            verify_graphs: Vec::new(),
            rollback_graphs: Vec::new(),
            b1_s0_rollback_graphs: Vec::new(),
            s0_restore_graphs: Vec::new(),
            s0_replay_step_graphs: Vec::new(),
            h_ver_pinned,
            sam_pool: crate::blocks::SamLookupPool::new(0, max_seq),
        };
        eng.reset_state()?;
        Ok(eng)
    }

    pub fn set_mtp_steps(&mut self, k: usize) {
        if self.mtp.is_some() {
            self.mtp_steps = k.min(3);
        } else {
            self.mtp_steps = 0;
        }
    }

    pub fn reset_state(&mut self) -> Result<(), BackendError> {
        self.cur_pos = 0;
        self.cached_tokens.clear();
        let conv_bytes = 3 * self.cfg.conv_dim() * 4;
        let gdn_bytes = self.cfg.linear_num_value_heads * 128 * 128 * 4;
        for st in &self.layer_states {
            if let LayerState::Linear(ls) = st {
                self.nv.drv.memset_zero_async(ls.d_conv_state, conv_bytes, self.stream)?;
                self.nv.drv.memset_zero_async(ls.d_gdn_state, gdn_bytes, self.stream)?;
            }
        }
        if let Some(ref kv) = self.mtp_kv_state {
            let kv_bytes = self.max_seq * self.cfg.kv_dim() * 2;
            self.nv.drv.memset_zero_async(kv.d_k_cache, kv_bytes, self.stream)?;
            self.nv.drv.memset_zero_async(kv.d_v_cache, kv_bytes, self.stream)?;
        }
        self.nv.drv.sync_stream(self.stream)?;
        if let Some(ref tail) = self.pp_tail {
            let _ = tail.roundtrip(Q38PpCmd::ResetState)?;
        }
        if let Some(ref pool) = self.tp_pool {
            pool.broadcast_async(|| Q38TpCmd::ResetState)?;
            pool.wait_acks()?;
        }
        Ok(())
    }

    fn snapshot_recurrent_states(&mut self) -> Result<(), BackendError> {
        let conv_bytes = 3 * self.cfg.conv_dim() * 4;
        let gdn_bytes = self.cfg.linear_num_value_heads * 128 * 128 * 4;
        if self.use_graphs {
            if self.snapshot_graph.is_none() {
                self.nv.drv.sync_stream(self.stream)?;
                self.nv.drv.begin_capture(self.stream)?;
                let cap_res: Result<(), BackendError> = (|| {
                    for st in &self.layer_states {
                        if let LayerState::Linear(ls) = st {
                            self.nv.drv.copy_dtod_async(ls.d_conv_snap, ls.d_conv_state, conv_bytes, self.stream)?;
                            self.nv.drv.copy_dtod_async(ls.d_gdn_snap, ls.d_gdn_state, gdn_bytes, self.stream)?;
                        }
                    }
                    Ok(())
                })();
                let graph = self.nv.drv.end_capture(self.stream)?;
                cap_res?;
                let exec = self.nv.drv.instantiate_graph(graph)?;
                self.nv.drv.destroy_graph(graph);
                self.snapshot_graph = Some(exec);
            }
            return self.nv.drv.launch_graph(self.snapshot_graph.unwrap(), self.stream);
        }
        for st in &self.layer_states {
            if let LayerState::Linear(ls) = st {
                self.nv.drv.copy_dtod_async(ls.d_conv_snap, ls.d_conv_state, conv_bytes, self.stream)?;
                self.nv.drv.copy_dtod_async(ls.d_gdn_snap, ls.d_gdn_state, gdn_bytes, self.stream)?;
            }
        }
        Ok(())
    }

    fn rollback_and_replay_recurrent(&mut self, n_keep: usize) -> Result<(), BackendError> {
        let conv_dim = self.cfg.conv_dim() as u32;
        let nk = self.cfg.linear_num_key_heads as u32;
        let nv_h = self.cfg.linear_num_value_heads as u32;
        let conv_bytes = 3 * (conv_dim as usize) * 4;
        let gdn_bytes = (nv_h as usize) * 128 * 128 * 4;
        for (l, st) in self.layer_states.iter().enumerate() {
            if let LayerState::Linear(ls) = st {
                self.nv.drv.copy_dtod_async(ls.d_conv_state, ls.d_conv_snap, conv_bytes, self.stream)?;
                self.nv.drv.copy_dtod_async(ls.d_gdn_state, ls.d_gdn_snap, gdn_bytes, self.stream)?;
                if n_keep > 0 {
                    if let AttnWeights::Linear(ref lw) = self.layers[l].attn {
                        self.nv.launch_q4_conv1d_silu(
                            ls.d_qkv_save,
                            ls.d_conv_state,
                            lw.conv1d_w,
                            self.d_qkv_conv,
                            n_keep as u32,
                            conv_dim,
                            self.stream,
                        )?;
                        self.nv.launch_q38_gdn_step(
                            self.d_qkv_conv,
                            ls.d_a_save,
                            ls.d_b_save,
                            lw.a_log,
                            lw.dt_bias,
                            ls.d_gdn_state,
                            self.d_attn_tmp,
                            n_keep as u32,
                            nk,
                            nv_h,
                            self.stream,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn upload_embeddings_to_h(&self, tokens: &[u32]) -> Result<(), BackendError> {
        let m = tokens.len();
        let h = self.cfg.hidden_size;
        if self.d_embed_bf16 != 0 {
            self.nv.drv.upload_into_stream(self.d_tok_ids, tokens, self.stream)?;
            return self.nv.launch_q4_embed_gather_bf16_to_hc(
                self.d_embed_bf16,
                self.d_tok_ids,
                self.d_h,
                m as u32,
                h as u32,
                1,
                self.cfg.vocab_size as u32,
                self.stream,
            );
        }
        let mut h_emb = vec![0.0f32; m * h];
        for (ti, &tok) in tokens.iter().enumerate() {
            let base = (tok as usize).min(self.cfg.vocab_size - 1) * h;
            let dst = &mut h_emb[ti * h..(ti + 1) * h];
            for j in 0..h {
                dst[j] = f32::from_bits((self.embed_tokens_bf16[base + j] as u32) << 16);
            }
        }
        self.nv.drv.upload_into_stream(self.d_h, &h_emb, self.stream)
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
        self.launch_dense_ktree(d_x, w, d_out, m, n, k, self.ktree_chunks_for_k(k, false))
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn launch_dense_ktree_preq(
        &self,
        d_x: CuDevicePtr,
        w: DenseWeight,
        d_out: CuDevicePtr,
        m: u32,
        n: u32,
        k: u32,
        reuse_prequant: bool,
        ktree_chunks: Option<u32>,
    ) -> Result<(), BackendError> {
        DenseLinearBlock::new(k, n).forward_gpu_ktree(
            &self.nv,
            d_x,
            w,
            d_out,
            m,
            reuse_prequant,
            ktree_chunks,
            self.d_tp_chunk_out,
            self.tp_chunk_out_bytes,
            self.stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dense_ktree(
        &self,
        d_x: CuDevicePtr,
        w: DenseWeight,
        d_out: CuDevicePtr,
        m: u32,
        n: u32,
        k: u32,
        ktree_chunks: Option<u32>,
    ) -> Result<(), BackendError> {
        self.launch_dense_ktree_preq(d_x, w, d_out, m, n, k, false, ktree_chunks)
    }

    /// Execute `lm_head` (full or TP-vocab-sharded) + `gather_sharded_logits` (when TP>1)
    /// + Rank-0 `argmax_part64` (100% graph-capturable!).
    #[inline]
    fn launch_lm_head_and_argmax(
        &self,
        d_in: CuDevicePtr,
        m_lm: u32,
        barrier_idx: usize,
    ) -> Result<(), BackendError> {
        self.launch_lm_head_and_argmax_preq(d_in, m_lm, barrier_idx, false)
    }

    #[inline]
    fn launch_lm_head_and_argmax_preq(
        &self,
        d_in: CuDevicePtr,
        m_lm: u32,
        barrier_idx: usize,
        reuse_prequant: bool,
    ) -> Result<(), BackendError> {
        let h_u32 = self.cfg.hidden_size as u32;
        let preq = reuse_prequant && matches!(self.lm_head, DenseWeight::NvFp4 { .. });
        if let Some(ref tr) = self.tp_rank {
            self.launch_dense_ktree_preq(
                d_in,
                self.lm_head,
                self.d_logits_local,
                m_lm,
                self.v_local as u32,
                h_u32,
                preq,
                self.ktree_h_chunks(),
            )?;
            tr.gather_sharded_logits(
                &self.nv,
                self.d_logits_local,
                if tr.rank == 0 { self.d_logits } else { 0 },
                m_lm as usize,
                self.v_offset,
                self.v_local,
                self.cfg.vocab_size,
                barrier_idx,
                self.stream,
            )?;
            if tr.rank == 0 {
                self.nv.launch_q4_argmax_part64(
                    self.d_logits,
                    self.d_am_vals,
                    self.d_am_idxs,
                    m_lm,
                    self.cfg.vocab_size as u32,
                    self.stream,
                )?;
            }
            return Ok(());
        }
        self.launch_dense_ktree_preq(
            d_in,
            self.lm_head,
            self.d_logits,
            m_lm,
            self.cfg.vocab_size as u32,
            h_u32,
            preq,
            self.ktree_h_chunks(),
        )?;
        self.nv.launch_q4_argmax_part64(
            self.d_logits,
            self.d_am_vals,
            self.d_am_idxs,
            m_lm,
            self.cfg.vocab_size as u32,
            self.stream,
        )
    }

    /// TP greedy fast path: run local sharded `lm_head` + `argmax_part64` over `d_logits_local`
    /// with ZERO `gather_sharded_logits` PCIe transfer (`31.8 MB -> 8 KB` at B=32, 0-ULP identical!).
    #[inline]
    fn launch_lm_head_and_local_argmax_preq(
        &self,
        d_in: CuDevicePtr,
        m_lm: u32,
        reuse_prequant: bool,
    ) -> Result<(), BackendError> {
        let h_u32 = self.cfg.hidden_size as u32;
        let preq = reuse_prequant && matches!(self.lm_head, DenseWeight::NvFp4 { .. });
        self.launch_dense_ktree_preq(
            d_in,
            self.lm_head,
            self.d_logits_local,
            m_lm,
            self.v_local as u32,
            h_u32,
            preq,
            self.ktree_h_chunks(),
        )?;
        self.nv.launch_q4_argmax_part64(
            self.d_logits_local,
            self.d_am_vals,
            self.d_am_idxs,
            m_lm,
            self.v_local as u32,
            self.stream,
        )
    }

    #[inline]
    fn nvfp4_fused_norm_active(&self, m: u32) -> bool {
        if self.nv.use_hopper_wgmma
            || !cocoon_nv::CocoonNvBackend::sm120_fast22_enabled()
            || self.nv.fn_sm120_res_add_gemma_rmsnorm_quant_nvfp4_g16_boost.is_none()
            || self.nv.d_mxf4_xq == 0
            || (m as usize).saturating_mul(self.cfg.hidden_size) > self.nv.mxf4_xq_cap
        {
            return false;
        }
        if self.nv.is_prefill_phase(m) {
            cocoon_nv::CocoonNvBackend::sm120_fast23_enabled()
                && !self.nv.want_w4a8_dense_for_shape(
                    self.cfg.intermediate_size as u32,
                    self.cfg.hidden_size as u32,
                )
        } else {
            self.nv.mxf4_decode_active()
        }
    }

    #[inline]
    fn layer_attn_is_nvfp4(&self, l: usize) -> bool {
        if l >= self.layers.len() {
            return self.is_last_stage && matches!(self.lm_head, DenseWeight::NvFp4 { .. });
        }
        match &self.layers[l].attn {
            AttnWeights::Full(fw) => {
                matches!(fw.q_proj, DenseWeight::NvFp4 { .. })
                    && matches!(fw.k_proj, DenseWeight::NvFp4 { .. })
                    && matches!(fw.v_proj, DenseWeight::NvFp4 { .. })
            }
            AttnWeights::Linear(lw) => {
                matches!(lw.in_proj_qkv, DenseWeight::NvFp4 { .. })
                    && matches!(lw.in_proj_z, DenseWeight::NvFp4 { .. })
            }
        }
    }

    #[inline]
    fn layer_mlp_is_nvfp4(&self, l: usize) -> bool {
        matches!(self.layers[l].gate_proj, DenseWeight::NvFp4 { .. })
            && matches!(self.layers[l].up_proj, DenseWeight::NvFp4 { .. })
    }

    #[inline]
    fn layer_attn_x_targets(&self, l: usize, m: u32) -> (CuDevicePtr, CuDevicePtr) {
        if l >= self.layers.len() {
            if !self.is_last_stage
                && self.boundary_next_is_linear
                && self.nv.use_hopper_wgmma
                && self.nv.d_bf16_x != 0
                && self.boundary_next_all_fp8
                && (m as usize).saturating_mul(self.cfg.hidden_size)
                    <= self.nv.bf16_scratch_max_m.saturating_mul(8192)
            {
                return (self.d_xn, self.nv.d_bf16_x);
            }
            return (self.d_xn, 0);
        }
        let nv4 = self.nvfp4_fused_norm_active(m);
        match &self.layers[l].attn {
            AttnWeights::Full(fw)
                if (matches!(fw.q_proj, DenseWeight::Fp8 { .. })
                    && matches!(fw.k_proj, DenseWeight::Fp8 { .. })
                    && matches!(fw.v_proj, DenseWeight::Fp8 { .. }))
                    || (nv4
                        && matches!(fw.q_proj, DenseWeight::NvFp4 { .. })
                        && matches!(fw.k_proj, DenseWeight::NvFp4 { .. })
                        && matches!(fw.v_proj, DenseWeight::NvFp4 { .. })) =>
            {
                (0, 0)
            }
            AttnWeights::Linear(lw)
                if self.nv.use_hopper_wgmma
                    && self.nv.d_bf16_x != 0
                    && matches!(lw.in_proj_qkv, DenseWeight::Fp8 { .. })
                    && matches!(lw.in_proj_z, DenseWeight::Fp8 { .. })
                    && (m as usize).saturating_mul(self.cfg.hidden_size)
                        <= self.nv.bf16_scratch_max_m.saturating_mul(8192) =>
            {
                (0, self.nv.d_bf16_x)
            }
            _ => (self.d_xn, 0),
        }
    }

    /// Predict the `(fp8_preq, bf16_preq)` state produced by `layer_end - 1`'s boundary norm.
    #[inline]
    fn expected_boundary_preq(&self, m: u32) -> (bool, bool) {
        let h = self.cfg.hidden_size as u32;
        let fp8_ok = if self.nv.use_hopper_wgmma {
            m > 0
                && h % 128 == 0
                && self.nv.d_wgmma_xq != 0
                && (m as usize).saturating_mul(h as usize) <= self.nv.wgmma_xq_cap
                && self.nv.fn_q_blocks_res_add_gemma_rmsnorm_quant_fp8_b128.is_some()
        } else {
            m > 0
                && h % 128 == 0
                && self.nv.d_sm120_fp8_xq != 0
                && (m as usize).saturating_mul(h as usize) <= self.nv.sm120_fp8_xq_cap
                && self.nv.fn_sm120_res_add_gemma_rmsnorm_quant_fp8_b128.is_some()
        };
        if !fp8_ok {
            return (false, false);
        }
        let (_, xb) = self.layer_attn_x_targets(self.layers.len(), m);
        (true, xb != 0)
    }

    fn download_boundary(&self, m: usize, preq: (bool, bool)) -> Result<Q38BoundaryData, BackendError> {
        let h = self.cfg.hidden_size;
        self.nv.drv.sync_stream(self.stream)?;
        let mut h_f32 = vec![0.0f32; m * h];
        let mut xn_f32 = vec![0.0f32; m * h];
        self.nv.drv.download(self.d_h, &mut h_f32)?;
        self.nv.drv.download(self.d_xn, &mut xn_f32)?;
        let (d_xq, d_xs) = if self.nv.use_hopper_wgmma {
            (self.nv.d_wgmma_xq, self.nv.d_wgmma_xs)
        } else {
            (self.nv.d_sm120_fp8_xq, self.nv.d_sm120_fp8_xs)
        };
        let (xq_u8, xs_f32) = if preq.0 && d_xq != 0 && d_xs != 0 {
            let mut xq = vec![0u8; m * h];
            let mut xs = vec![0.0f32; m * (h / 128)];
            self.nv.drv.download(d_xq, &mut xq)?;
            self.nv.drv.download(d_xs, &mut xs)?;
            (xq, xs)
        } else {
            (Vec::new(), Vec::new())
        };
        let xb_u16 = if preq.1 {
            let mut xb = vec![0u16; m * h];
            self.nv.drv.download(self.nv.d_bf16_x, &mut xb)?;
            xb
        } else {
            Vec::new()
        };
        Ok(Q38BoundaryData {
            h_f32,
            xn_f32,
            preq,
            xq_u8,
            xs_f32,
            xb_u16,
        })
    }

    fn upload_boundary(&self, bnd: &Q38BoundaryData) -> Result<(bool, bool), BackendError> {
        self.nv.drv.upload_into_stream(self.d_h, &bnd.h_f32, self.stream)?;
        self.nv.drv.upload_into_stream(self.d_xn, &bnd.xn_f32, self.stream)?;
        let (d_xq, d_xs) = if self.nv.use_hopper_wgmma {
            (self.nv.d_wgmma_xq, self.nv.d_wgmma_xs)
        } else {
            (self.nv.d_sm120_fp8_xq, self.nv.d_sm120_fp8_xs)
        };
        let fp8_ok = bnd.preq.0 && d_xq != 0 && d_xs != 0 && !bnd.xq_u8.is_empty();
        if fp8_ok {
            self.nv.drv.upload_into_stream(d_xq, &bnd.xq_u8, self.stream)?;
            self.nv.drv.upload_into_stream(d_xs, &bnd.xs_f32, self.stream)?;
        }
        let bf16_ok = bnd.preq.1 && self.nv.d_bf16_x != 0;
        if bf16_ok {
            self.nv.drv.upload_into_stream(self.nv.d_bf16_x, &bnd.xb_u16, self.stream)?;
        }
        Ok((fp8_ok, bf16_ok))
    }

    #[inline]
    fn ab_overlap_enabled(&self, m: u32) -> bool {
        let sm_maj = cocoon_core::CocoonBackend::capabilities(&self.nv).compute_capability.0;
        ((!self.nv.is_prefill_phase(m) && m <= 64) || sm_maj >= 12) && !self.nv.use_hopper_wgmma && {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| std::env::var("COCOON_Q38_AB_OVERLAP").ok().as_deref() != Some("0"))
        }
    }

    #[inline]
    fn wait_df_ingest(&mut self) -> Result<(), BackendError> {
        if self.df_ingest_pending {
            self.nv.drv.stream_wait_event(self.stream, self.ev_df_ingest)?;
            self.df_ingest_pending = false;
        }
        Ok(())
    }

    #[inline]
    fn wait_rb_done(&mut self) -> Result<(), BackendError> {
        if self.rb_pending {
            self.nv.drv.stream_wait_event(self.stream, self.ev_rb_done)?;
            self.rb_pending = false;
        }
        Ok(())
    }

    #[inline]
    fn wait_aux_all(&mut self) -> Result<(), BackendError> {
        self.wait_df_ingest()?;
        self.wait_rb_done()
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn launch_smalln_ab(
        &self,
        d_xn: CuDevicePtr,
        in_xbf16: bool,
        d_wa: CuDevicePtr,
        d_oa: CuDevicePtr,
        d_wb: CuDevicePtr,
        d_ob: CuDevicePtr,
        m: u32,
        nv_h: u32,
        h: u32,
    ) -> Result<(), BackendError> {
        self.launch_smalln_ab_on_stream(d_xn, in_xbf16, d_wa, d_oa, d_wb, d_ob, m, nv_h, h, self.stream)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn launch_smalln_ab_on_stream(
        &self,
        d_xn: CuDevicePtr,
        in_xbf16: bool,
        d_wa: CuDevicePtr,
        d_oa: CuDevicePtr,
        d_wb: CuDevicePtr,
        d_ob: CuDevicePtr,
        m: u32,
        nv_h: u32,
        h: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if in_xbf16
            && self.nv.launch_blocks_bf16_smalln_sk_wgmma(
                self.nv.d_bf16_x,
                true,
                d_wa,
                d_oa,
                d_wb,
                d_ob,
                m,
                nv_h,
                h,
                stream,
            )?
        {
            return Ok(());
        }
        DenseLinearBlock::forward_smalln_pair_bf16_gpu(
            &self.nv,
            d_xn,
            d_wa,
            d_oa,
            d_wb,
            d_ob,
            m,
            nv_h,
            h,
            stream,
        )
    }

    #[inline]
    fn layer_mlp_all_fp8(&self, l: usize) -> bool {
        matches!(self.layers[l].gate_proj, DenseWeight::Fp8 { .. })
            && matches!(self.layers[l].up_proj, DenseWeight::Fp8 { .. })
            && matches!(self.layers[l].down_proj, DenseWeight::Fp8 { .. })
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn launch_res_norm_preq(
        &self,
        d_h: CuDevicePtr,
        d_blk: CuDevicePtr,
        d_w: CuDevicePtr,
        d_xn_opt: CuDevicePtr,
        d_xbf16_opt: CuDevicePtr,
        d_xn_fallback: CuDevicePtr,
        m: u32,
        h: u32,
        eps: f32,
        want_nvfp4: bool,
    ) -> Result<(bool, bool), BackendError> {
        if want_nvfp4
            && self.nvfp4_fused_norm_active(m)
            && self.nv.launch_sm120_res_add_gemma_rmsnorm_quant_nvfp4_g16_ex(
                d_h,
                d_blk,
                d_w,
                d_xn_opt,
                m,
                h,
                eps,
                if self.nv.is_prefill_phase(m) { 1.0 } else { 4.0 },
                true,
                self.stream,
            )?
        {
            return Ok((true, false));
        }
        let fp8_xn_opt = if want_nvfp4 && d_xn_opt == 0 { d_xn_fallback } else { d_xn_opt };
        if self.nv.launch_blocks_res_add_gemma_rmsnorm_quant_fp8_ex(
            d_h,
            d_blk,
            d_w,
            fp8_xn_opt,
            d_xbf16_opt,
            m,
            h,
            eps,
            self.stream,
        )? {
            return Ok((!want_nvfp4, d_xbf16_opt != 0));
        }
        if d_blk == 0 {
            self.spec
                .norm
                .forward_gpu(&self.nv, d_h, d_w, d_xn_fallback, m, self.stream)?;
        } else {
            self.nv.launch_q4_hc_combine_norm(
                d_h,
                d_blk,
                0,
                d_w,
                d_xn_fallback,
                m,
                h,
                1,
                eps,
                true,
                false,
                self.stream,
            )?;
        }
        Ok((false, false))
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn launch_gdn_norm_out(
        &self,
        d_attn_tmp: CuDevicePtr,
        d_z: CuDevicePtr,
        norm_w: CuDevicePtr,
        out_proj: DenseWeight,
        d_blk_out: CuDevicePtr,
        m: u32,
        h: u32,
        nv_h: u32,
        v_dim: u32,
        eps: f32,
    ) -> Result<(), BackendError> {
        if let DenseWeight::NvFp4 { d_w, d_s, scale2 } = out_proj {
            let allow_gdn_q4 = if self.nv.is_prefill_phase(m) {
                cocoon_nv::CocoonNvBackend::sm120_fast23_enabled()
                    && !self.nv.want_w4a8_dense_for_shape(h, v_dim)
            } else {
                self.nv.mxf4_decode_active()
            };
            if allow_gdn_q4
                && self.nv.launch_sm120_gdn_rmsnorm_gated_silu_quant_nvfp4_g16_ex(
                    d_attn_tmp,
                    d_z,
                    norm_w,
                    m,
                    nv_h,
                    eps,
                    if self.nv.is_prefill_phase(m) { 1.0 } else { 4.0 },
                    self.stream,
                )?
            {
                return self.nv.launch_q4_nvfp4_gemm_m8_accum_preq(
                    self.d_attn_out,
                    d_w,
                    d_s,
                    scale2,
                    d_blk_out,
                    0,
                    m,
                    h,
                    v_dim,
                    true,
                    self.stream,
                );
            }
        }
        if let DenseWeight::Fp8 { d_w, d_s } = out_proj {
            if self.nv.launch_blocks_gdn_rmsnorm_gated_silu_quant_fp8(
                d_attn_tmp,
                d_z,
                norm_w,
                0,
                m,
                nv_h,
                eps,
                self.stream,
            )? {
                if !self.nv.use_hopper_wgmma {
                    return DenseLinearBlock::new(v_dim, h).forward_gpu_ktree(
                        &self.nv,
                        self.d_attn_out,
                        out_proj,
                        d_blk_out,
                        m,
                        true,
                        self.ktree_row_chunks(v_dim),
                        self.d_tp_chunk_out,
                        self.tp_chunk_out_bytes,
                        self.stream,
                    );
                }
                return self.nv.launch_q4_fp8_gemm_m8_accum_preq(
                    self.d_attn_out,
                    d_w,
                    d_s,
                    d_blk_out,
                    0,
                    m,
                    h,
                    v_dim,
                    true,
                    self.stream,
                );
            }
        }
        self.nv.launch_q38_rmsnorm_gated_silu(
            d_attn_tmp,
            d_z,
            norm_w,
            self.d_attn_out,
            m * nv_h,
            eps,
            self.stream,
        )?;
        self.launch_dense_ktree(self.d_attn_out, out_proj, d_blk_out, m, h, v_dim, self.ktree_row_chunks(v_dim))
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn launch_mlp_block(
        &self,
        d_x: CuDevicePtr,
        gate: DenseWeight,
        up: DenseWeight,
        down: DenseWeight,
        d_out: CuDevicePtr,
        m: u32,
        i_dim: u32,
        h: u32,
    ) -> Result<(), BackendError> {
        self.launch_mlp_block_preq(d_x, gate, up, down, d_out, m, i_dim, h, false)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn launch_mlp_block_preq(
        &self,
        d_x: CuDevicePtr,
        gate: DenseWeight,
        up: DenseWeight,
        down: DenseWeight,
        d_out: CuDevicePtr,
        m: u32,
        i_dim: u32,
        h: u32,
        reuse_prequant: bool,
    ) -> Result<(), BackendError> {
        SwiGluMlpBlock::new(h, i_dim).forward_gpu_preq_ktree(
            &self.nv,
            d_x,
            gate,
            up,
            down,
            self.d_mlp_mid,
            self.d_mlp_up,
            d_out,
            m,
            reuse_prequant,
            self.ktree_h_chunks(),
            self.ktree_row_chunks(i_dim),
            self.d_tp_chunk_out,
            self.tp_chunk_out_bytes,
            self.stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &self,
        layer_idx: usize,
        layer: &DenseLayerWeights,
        state: &LayerState,
        next_norm: CuDevicePtr,
        next_xn_opt: CuDevicePtr,
        next_xbf16_opt: CuDevicePtr,
        d_h: CuDevicePtr,
        d_xn: CuDevicePtr,
        m: u32,
        save_recurrent: bool,
        in_preq: (bool, bool),
    ) -> Result<(bool, bool), BackendError> {
        let h = self.cfg.hidden_size as u32;
        let i_dim = self.cfg.intermediate_size as u32;
        let eps = self.cfg.rms_norm_eps;
        let conv_dim = self.cfg.conv_dim() as u32;
        let v_dim = self.cfg.gdn_v_dim() as u32;
        let nk = self.cfg.linear_num_key_heads as u32;
        let nv_h = self.cfg.linear_num_value_heads as u32;
        let nq = self.cfg.num_attention_heads as u32;
        let nkv = self.cfg.num_key_value_heads as u32;
        let q_dim = self.cfg.q_dim() as u32;
        let kv_dim = self.cfg.kv_dim() as u32;

        // 1. Attention block (input already GemmaRMSNormed in `d_xn` and/or FP8 pre-quantized)
        match (&layer.attn, state) {
            (AttnWeights::Linear(lw), LayerState::Linear(ls)) => {
                let d_qkv_dst = if save_recurrent { ls.d_qkv_save } else { self.d_qkv };
                let d_a_dst = if save_recurrent { ls.d_a_save } else { self.d_a };
                let d_b_dst = if save_recurrent { ls.d_b_save } else { self.d_b };
                let ab_forked = self.ab_overlap_enabled(m);
                if ab_forked {
                    self.nv.drv.record_event_on_stream(self.ev_aux_fork, self.stream)?;
                    self.nv.drv.stream_wait_event(self.stream_aux, self.ev_aux_fork)?;
                    self.launch_smalln_ab_on_stream(
                        d_xn,
                        in_preq.1,
                        lw.in_proj_a,
                        d_a_dst,
                        lw.in_proj_b,
                        d_b_dst,
                        m,
                        nv_h,
                        h,
                        self.stream_aux,
                    )?;
                    self.nv.drv.record_event_on_stream(self.ev_aux_join, self.stream_aux)?;
                }
                DenseLinearBlock::forward_multi3_gpu_preq_ktree(
                    &self.nv,
                    d_xn,
                    lw.in_proj_qkv,
                    d_qkv_dst,
                    conv_dim,
                    lw.in_proj_z,
                    self.d_z,
                    v_dim,
                    None,
                    m,
                    h,
                    in_preq.0,
                    self.ktree_h_chunks(),
                    self.d_tp_chunk_out,
                    self.tp_chunk_out_bytes,
                    self.stream,
                )?;
                if !ab_forked {
                    self.launch_smalln_ab(
                        d_xn,
                        in_preq.1,
                        lw.in_proj_a,
                        d_a_dst,
                        lw.in_proj_b,
                        d_b_dst,
                        m,
                        nv_h,
                        h,
                    )?;
                }
                self.nv.launch_q4_conv1d_silu(d_qkv_dst, ls.d_conv_state, lw.conv1d_w, self.d_qkv_conv, m, conv_dim, self.stream)?;
                if ab_forked {
                    self.nv.drv.stream_wait_event(self.stream, self.ev_aux_join)?;
                }
                GdnRecurrentBlock::new(nv_h, 128, 128).forward_gpu(
                    &self.nv,
                    self.d_qkv_conv,
                    d_a_dst,
                    d_b_dst,
                    lw.a_log,
                    lw.dt_bias,
                    ls.d_gdn_state,
                    self.d_attn_tmp,
                    self.d_wy_scratch,
                    self.d_wy_decay,
                    m,
                    nk,
                    self.stream,
                )?;
                self.launch_gdn_norm_out(
                    self.d_attn_tmp,
                    self.d_z,
                    lw.norm_w,
                    lw.out_proj,
                    self.d_blk_out,
                    m,
                    h,
                    nv_h,
                    v_dim,
                    eps,
                )?;
            }
            (AttnWeights::Full(fw), LayerState::Full(fs)) => {
                DenseLinearBlock::forward_multi3_gpu_preq_ktree(
                    &self.nv,
                    d_xn,
                    fw.q_proj,
                    self.d_qproj,
                    2 * q_dim,
                    fw.k_proj,
                    self.d_k_in,
                    kv_dim,
                    Some((fw.v_proj, self.d_v_in, kv_dim)),
                    m,
                    h,
                    in_preq.0,
                    self.ktree_h_chunks(),
                    self.d_tp_chunk_out,
                    self.tp_chunk_out_bytes,
                    self.stream,
                )?;
                self.nv.launch_q38_full_attn_prep(
                    self.d_qproj,
                    self.d_k_in,
                    self.d_v_in,
                    fw.q_norm,
                    fw.k_norm,
                    self.d_rope_cos,
                    self.d_rope_sin,
                    self.d_q_split,
                    self.d_q_gate,
                    fs.d_k_cache,
                    fs.d_v_cache,
                    self.d_pos,
                    m,
                    nq,
                    nkv,
                    eps,
                    self.stream,
                )?;
                AttentionBlock::new(nq, nkv, 256, AttentionKind::DenseGqa).forward_gqa_gated_gpu(
                    &self.nv,
                    self.d_q_split,
                    self.d_q_gate,
                    fs.d_k_cache,
                    fs.d_v_cache,
                    self.d_attn_out,
                    self.d_pos,
                    m,
                    self.stream,
                )?;
                self.launch_dense_ktree(self.d_attn_out, fw.o_proj, self.d_blk_out, m, h, q_dim, self.ktree_row_chunks(q_dim))?;
            }
            _ => unreachable!(),
        }
        self.tp_allreduce_blk(m as usize, 2 * layer_idx)?;

        // 2. Fused Residual (`d_h += d_blk_out`) + `post_attention_layernorm` + FP8/NVFP4 pre-quant
        let mlp_all_fp8 = matches!(layer.gate_proj, DenseWeight::Fp8 { .. })
            && matches!(layer.up_proj, DenseWeight::Fp8 { .. })
            && matches!(layer.down_proj, DenseWeight::Fp8 { .. });
        let mlp_nvfp4 = matches!(layer.gate_proj, DenseWeight::NvFp4 { .. })
            && matches!(layer.up_proj, DenseWeight::NvFp4 { .. });
        let mlp_xn_opt = if mlp_all_fp8 || (mlp_nvfp4 && self.nvfp4_fused_norm_active(m)) { 0 } else { d_xn };
        let mlp_preq = self.launch_res_norm_preq(
            d_h,
            self.d_blk_out,
            layer.post_attention_layernorm,
            mlp_xn_opt,
            0,
            d_xn,
            m,
            h,
            eps,
            mlp_nvfp4,
        )?;

        // 3. Fused Dense SwiGLU MLP (`gate_proj` + `up_proj` + `silu(g)*u`) + `down_proj`
        self.launch_mlp_block_preq(
            d_xn,
            layer.gate_proj,
            layer.up_proj,
            layer.down_proj,
            self.d_blk_out,
            m,
            i_dim,
            h,
            mlp_preq.0,
        )?;
        self.tp_allreduce_blk(m as usize, 2 * layer_idx + 1)?;

        // 4. Fused Residual (`d_h += d_blk_out`) + next layer's `input_layernorm` (or `final_norm`!) + pre-quant
        self.launch_res_norm_preq(
            d_h,
            self.d_blk_out,
            next_norm,
            next_xn_opt,
            next_xbf16_opt,
            d_xn,
            m,
            h,
            eps,
            self.layer_attn_is_nvfp4(layer_idx + 1),
        )
    }

    fn launch_main_forward_body(
        &self,
        m: usize,
        save_recurrent: bool,
        compute_logits: bool,
        last_only_logits: bool,
    ) -> Result<(), BackendError> {
        let _ = self.launch_main_forward_body_ex(
            m,
            save_recurrent,
            compute_logits,
            last_only_logits,
            (false, false),
        )?;
        Ok(())
    }

    fn launch_main_forward_body_ex(
        &self,
        m: usize,
        save_recurrent: bool,
        compute_logits: bool,
        last_only_logits: bool,
        in_preq: (bool, bool),
    ) -> Result<(bool, bool), BackendError> {
        let m_u32 = m as u32;
        let h = self.cfg.hidden_size as u32;
        let eps = self.cfg.rms_norm_eps;
        let n_layers = self.layers.len();

        let mut preq = if self.is_first_stage {
            // Layer 0 input_layernorm (+ FP8/BF16/NVFP4 pre-quant)
            let (first_xn, first_xb) = self.layer_attn_x_targets(0, m_u32);
            self.launch_res_norm_preq(
                self.d_h,
                0,
                self.layers[0].input_layernorm,
                first_xn,
                first_xb,
                self.d_xn,
                m_u32,
                h,
                eps,
                self.layer_attn_is_nvfp4(0),
            )?
        } else {
            in_preq
        };

        for l in 0..n_layers {
            let next_norm = if l + 1 < n_layers {
                self.layers[l + 1].input_layernorm
            } else {
                self.final_norm
            };
            let (next_xn, next_xb) = self.layer_attn_x_targets(l + 1, m_u32);
            preq = self.run_layer(
                l,
                &self.layers[l],
                &self.layer_states[l],
                next_norm,
                next_xn,
                next_xb,
                self.d_h,
                self.d_xn,
                m_u32,
                save_recurrent,
                preq,
            )?;
        }

        if compute_logits && self.is_last_stage {
            if last_only_logits {
                self.nv.set_exec_phase(cocoon_nv::ExecPhase::Decode);
                let last_ptr = self.d_xn + ((m - 1) * self.cfg.hidden_size * 4) as u64;
                self.launch_lm_head_and_argmax(last_ptr, 1, 2 * n_layers)?;
            } else {
                self.launch_lm_head_and_argmax_preq(self.d_xn, m_u32, 2 * n_layers, preq.0)?;
            }
        }
        Ok(preq)
    }

    fn forward_tokens_profiled(&mut self, tokens: &[u32], save_recurrent: bool) -> Result<Vec<u32>, BackendError> {
        let m = tokens.len();
        let h = self.cfg.hidden_size;
        let mut h_emb = vec![0.0f32; m * h];
        for (ti, &tok) in tokens.iter().enumerate() {
            let base = (tok as usize) * h;
            let dst = &mut h_emb[ti * h..(ti + 1) * h];
            for j in 0..h {
                dst[j] = f32::from_bits((self.embed_tokens_bf16[base + j] as u32) << 16);
            }
        }
        let pos_u32 = self.cur_pos as u32;
        self.nv.drv.upload_into_stream(self.d_h, &h_emb, self.stream)?;
        self.nv.drv.upload_into_stream(self.d_pos, &[pos_u32], self.stream)?;

        let ev = || self.nv.drv.create_event().unwrap();
        let e_start = ev();
        let e_end = ev();
        let mut t_gdn_ms = 0.0f64;
        let mut t_gdn_qkvz = 0.0f64;
        let mut t_gdn_ab = 0.0f64;
        let mut t_gdn_conv = 0.0f64;
        let mut t_gdn_rec = 0.0f64;
        let mut t_full_ms = 0.0f64;
        let mut t_mlp_ms = 0.0f64;
        let n_layers = self.cfg.num_hidden_layers;
        let m_u32 = m as u32;
        let h_u32 = h as u32;
        let i_u32 = self.cfg.intermediate_size as u32;
        let eps = self.cfg.rms_norm_eps;

        self.nv.set_exec_phase(if m > 8 {
            cocoon_nv::ExecPhase::Prefill
        } else {
            cocoon_nv::ExecPhase::Decode
        });
        self.nv.drv.record_event_on_stream(e_start, self.stream)?;
        self.spec.norm.forward_gpu(&self.nv, self.d_h, self.layers[0].input_layernorm, self.d_xn, m_u32, self.stream)?;
        for l in 0..n_layers {
            let next_norm = if l + 1 < n_layers { self.layers[l + 1].input_layernorm } else { self.final_norm };
            let e0 = ev(); let e1 = ev(); let e2 = ev();
            self.nv.drv.record_event_on_stream(e0, self.stream)?;
            match (&self.layers[l].attn, &self.layer_states[l]) {
                (AttnWeights::Linear(lw), LayerState::Linear(ls)) => {
                    let conv_dim = self.cfg.conv_dim() as u32;
                    let v_dim = self.cfg.gdn_v_dim() as u32;
                    let nk = self.cfg.linear_num_key_heads as u32;
                    let nv_h = self.cfg.linear_num_value_heads as u32;
                    let d_qkv_dst = if save_recurrent { ls.d_qkv_save } else { self.d_qkv };
                    let d_a_dst = if save_recurrent { ls.d_a_save } else { self.d_a };
                    let d_b_dst = if save_recurrent { ls.d_b_save } else { self.d_b };
                    let eg1 = ev(); let eg2 = ev(); let eg3 = ev(); let eg4 = ev();
                    DenseLinearBlock::forward_multi3_gpu(
                        &self.nv, self.d_xn, lw.in_proj_qkv, d_qkv_dst, conv_dim,
                        lw.in_proj_z, self.d_z, v_dim, None, m_u32, h_u32, self.stream,
                    )?;
                    self.nv.drv.record_event_on_stream(eg1, self.stream)?;
                    DenseLinearBlock::forward_smalln_pair_bf16_gpu(
                        &self.nv, self.d_xn, lw.in_proj_a, d_a_dst, lw.in_proj_b, d_b_dst,
                        m_u32, nv_h, h_u32, self.stream,
                    )?;
                    self.nv.drv.record_event_on_stream(eg2, self.stream)?;
                    self.nv.launch_q4_conv1d_silu(d_qkv_dst, ls.d_conv_state, lw.conv1d_w, self.d_qkv_conv, m_u32, conv_dim, self.stream)?;
                    self.nv.drv.record_event_on_stream(eg3, self.stream)?;
                    GdnRecurrentBlock::new(nv_h, 128, 128).forward_gpu(
                        &self.nv, self.d_qkv_conv, d_a_dst, d_b_dst, lw.a_log, lw.dt_bias,
                        ls.d_gdn_state, self.d_attn_tmp, self.d_wy_scratch, self.d_wy_decay,
                        m_u32, nk, self.stream,
                    )?;
                    self.nv.launch_q38_rmsnorm_gated_silu(self.d_attn_tmp, self.d_z, lw.norm_w, self.d_attn_out, m_u32 * nv_h, eps, self.stream)?;
                    self.nv.drv.record_event_on_stream(eg4, self.stream)?;
                    self.launch_dense(self.d_attn_out, lw.out_proj, self.d_blk_out, m_u32, h_u32, v_dim)?;
                    self.nv.drv.sync_event(eg4)?;
                    t_gdn_qkvz += self.nv.drv.elapsed_ms(e0, eg1)? as f64;
                    t_gdn_ab += self.nv.drv.elapsed_ms(eg1, eg2)? as f64;
                    t_gdn_conv += self.nv.drv.elapsed_ms(eg2, eg3)? as f64;
                    t_gdn_rec += self.nv.drv.elapsed_ms(eg3, eg4)? as f64;
                    self.nv.drv.destroy_event(eg1); self.nv.drv.destroy_event(eg2);
                    self.nv.drv.destroy_event(eg3); self.nv.drv.destroy_event(eg4);
                }
                (AttnWeights::Full(fw), LayerState::Full(fs)) => {
                    let nq = self.cfg.num_attention_heads as u32;
                    let nkv = self.cfg.num_key_value_heads as u32;
                    let q_dim = self.cfg.q_dim() as u32;
                    let kv_dim = self.cfg.kv_dim() as u32;
                    DenseLinearBlock::forward_multi3_gpu(
                        &self.nv, self.d_xn, fw.q_proj, self.d_qproj, 2 * q_dim,
                        fw.k_proj, self.d_k_in, kv_dim, Some((fw.v_proj, self.d_v_in, kv_dim)),
                        m_u32, h_u32, self.stream,
                    )?;
                    self.nv.launch_q38_full_attn_prep(self.d_qproj, self.d_k_in, self.d_v_in, fw.q_norm, fw.k_norm, self.d_rope_cos, self.d_rope_sin, self.d_q_split, self.d_q_gate, fs.d_k_cache, fs.d_v_cache, self.d_pos, m_u32, nq, nkv, eps, self.stream)?;
                    AttentionBlock::new(nq, nkv, 256, AttentionKind::DenseGqa).forward_gqa_gated_gpu(
                        &self.nv, self.d_q_split, self.d_q_gate, fs.d_k_cache, fs.d_v_cache,
                        self.d_attn_out, self.d_pos, m_u32, self.stream,
                    )?;
                    self.launch_dense(self.d_attn_out, fw.o_proj, self.d_blk_out, m_u32, h_u32, q_dim)?;
                }
                _ => unreachable!(),
            }
            self.nv.launch_q4_hc_combine_norm(self.d_h, self.d_blk_out, 0, self.layers[l].post_attention_layernorm, self.d_xn, m_u32, h_u32, 1, eps, true, false, self.stream)?;
            self.nv.drv.record_event_on_stream(e1, self.stream)?;
            self.launch_mlp_block(self.d_xn, self.layers[l].gate_proj, self.layers[l].up_proj, self.layers[l].down_proj, self.d_blk_out, m_u32, i_u32, h_u32)?;
            self.nv.launch_q4_hc_combine_norm(self.d_h, self.d_blk_out, 0, next_norm, self.d_xn, m_u32, h_u32, 1, eps, true, false, self.stream)?;
            self.nv.drv.record_event_on_stream(e2, self.stream)?;
            self.nv.drv.sync_event(e2)?;
            if self.cfg.layer_types[l] {
                let lg = self.nv.drv.elapsed_ms(e0, e1)? as f64;
                t_gdn_ms += lg;
            } else {
                t_full_ms += self.nv.drv.elapsed_ms(e0, e1)? as f64;
            }
            t_mlp_ms += self.nv.drv.elapsed_ms(e1, e2)? as f64;
            self.nv.drv.destroy_event(e0); self.nv.drv.destroy_event(e1); self.nv.drv.destroy_event(e2);
        }
        let t_gdn_out = (t_gdn_ms - t_gdn_qkvz - t_gdn_ab - t_gdn_conv - t_gdn_rec).max(0.0);
        let e_lm0 = ev();
        self.nv.drv.record_event_on_stream(e_lm0, self.stream)?;
        self.nv.set_exec_phase(cocoon_nv::ExecPhase::Decode);
        let last_ptr = self.d_xn + ((m - 1) * h * 4) as u64;
        self.launch_dense(last_ptr, self.lm_head, self.d_logits, 1, self.cfg.vocab_size as u32, h_u32)?;
        self.nv.launch_q4_argmax_part64(self.d_logits, self.d_am_vals, self.d_am_idxs, 1, self.cfg.vocab_size as u32, self.stream)?;
        self.nv.drv.record_event_on_stream(e_end, self.stream)?;
        self.nv.drv.sync_event(e_end)?;
        let tot = self.nv.drv.elapsed_ms(e_start, e_end)? as f64;
        let t_lm = self.nv.drv.elapsed_ms(e_lm0, e_end)? as f64;
        self.nv.drv.destroy_event(e_start); self.nv.drv.destroy_event(e_lm0); self.nv.drv.destroy_event(e_end);
        eprintln!(
            "[Q38 PROFILE M={m}] total={tot:.2}ms | gdn(48)={t_gdn_ms:.2} (qkvz={t_gdn_qkvz:.2} ab={t_gdn_ab:.2} conv={t_gdn_conv:.2} rec={t_gdn_rec:.2} out={t_gdn_out:.2}) full(16)={t_full_ms:.2} mlp(64)={t_mlp_ms:.2} lm_head={t_lm:.2}"
        );
        self.cur_pos += m;
        self.download_argmax(1)
    }

    fn download_argmax(&self, m: usize) -> Result<Vec<u32>, BackendError> {
        let mut vals = vec![0.0f32; m * 64];
        let mut idxs = vec![0u32; m * 64];
        self.nv.drv.sync_stream(self.stream)?;
        self.nv.drv.download(self.d_am_vals, &mut vals)?;
        self.nv.drv.download(self.d_am_idxs, &mut idxs)?;
        let mut out = Vec::with_capacity(m);
        for ti in 0..m {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0u32;
            for p in 0..64 {
                let v = vals[ti * 64 + p];
                if v > best_v {
                    best_v = v;
                    best_i = idxs[ti * 64 + p];
                }
            }
            out.push(best_i);
        }
        Ok(out)
    }

    fn download_argmax_val_idx(&self, m: usize) -> Result<Vec<(f32, u32)>, BackendError> {
        let mut vals = vec![0.0f32; m * 64];
        let mut idxs = vec![0u32; m * 64];
        self.nv.drv.sync_stream(self.stream)?;
        self.nv.drv.download(self.d_am_vals, &mut vals)?;
        self.nv.drv.download(self.d_am_idxs, &mut idxs)?;
        let v_off = self.v_offset as u32;
        let mut out = Vec::with_capacity(m);
        for ti in 0..m {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0u32;
            for p in 0..64 {
                let v = vals[ti * 64 + p];
                if v > best_v {
                    best_v = v;
                    best_i = idxs[ti * 64 + p];
                }
            }
            out.push((best_v, v_off + best_i));
        }
        Ok(out)
    }

    fn forward_tokens(
        &mut self,
        tokens: &[u32],
        save_recurrent: bool,
        compute_logits: bool,
        last_only_logits: bool,
    ) -> Result<Vec<u32>, BackendError> {
        let (ids, _, _) = self.forward_tokens_ex(
            tokens,
            save_recurrent,
            compute_logits,
            last_only_logits,
            false,
            None,
        )?;
        Ok(ids)
    }

    fn forward_tokens_ex(
        &mut self,
        tokens: &[u32],
        save_recurrent: bool,
        compute_logits: bool,
        last_only_logits: bool,
        want_raw_logits: bool,
        sample_spec: Option<(SampleSpec, u64)>,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>, Option<SampledToken>), BackendError> {
        let m = tokens.len();
        debug_assert!((1..=self.prefill_chunk).contains(&m));
        let prof_prefill = std::env::var("COCOON_PROFILE").ok().as_deref() == Some("prefill");
        if self.pp_tail.is_none()
            && self.tp_pool.is_none()
            && self.profile_once
            && ((prof_prefill && m > 8) || (!prof_prefill && compute_logits && m == 1))
        {
            self.profile_once = false;
            let ids = self.forward_tokens_profiled(tokens, save_recurrent)?;
            return Ok((if compute_logits { ids } else { Vec::new() }, None, None));
        }

        if let Some(ref pool) = self.tp_pool {
            let pos_now = self.cur_pos;
            let is_prefill = self.nv.is_prefill_phase(m as u32);
            pool.arena.advance_epoch();
            pool.broadcast_async(|| Q38TpCmd::SingleForward {
                tokens: tokens.to_vec(),
                pos: pos_now,
                is_prefill,
                save_recurrent,
                compute_logits,
                last_only_logits,
            })?;
        }

        self.upload_embeddings_to_h(tokens)?;
        let pos_u32 = self.cur_pos as u32;
        self.nv.drv.upload_into_stream(self.d_pos, &[pos_u32], self.stream)?;

        if self.pp_tail.is_some() {
            let out_preq = self.launch_main_forward_body_ex(
                m,
                save_recurrent,
                false,
                last_only_logits,
                (false, false),
            )?;
            let bnd = self.download_boundary(m, out_preq)?;
            let pos_now = self.cur_pos;
            self.cur_pos += m;
            let resp = self.pp_tail.as_ref().unwrap().roundtrip(Q38PpCmd::SingleForward {
                m,
                pos: pos_now,
                is_prefill: self.nv.is_prefill_phase(m as u32),
                save_recurrent,
                compute_logits,
                last_only_logits,
                want_raw_logits,
                sample_spec,
                bnd,
            })?;
            return match resp {
                Q38PpResp::SingleOut {
                    greedy_ids,
                    raw_logits,
                    sampled,
                } => Ok((greedy_ids, raw_logits, sampled)),
                _ => Err(BackendError::Device("unexpected PP response to SingleForward".into())),
            };
        }

        let can_graph = self.use_graphs
            && compute_logits
            && (1..=4).contains(&m)
            && ((m == 1 && !save_recurrent) || (m > 1 && save_recurrent && !last_only_logits));
        if can_graph {
            let slot = m - 1;
            if self.main_graphs[slot].is_none() {
                self.nv.drv.sync_stream(self.stream)?;
                self.nv.drv.begin_capture(self.stream)?;
                let cap_res = self.launch_main_forward_body(m, save_recurrent, true, m == 1);
                let graph = self.nv.drv.end_capture(self.stream)?;
                cap_res?;
                let exec = self.nv.drv.instantiate_graph(graph)?;
                self.nv.drv.destroy_graph(graph);
                self.main_graphs[slot] = Some(exec);
            }
            self.nv.drv.launch_graph(self.main_graphs[slot].unwrap(), self.stream)?;
        } else {
            self.launch_main_forward_body(m, save_recurrent, compute_logits, last_only_logits)?;
        }

        self.cur_pos += m;
        let greedy = if compute_logits && !want_raw_logits && sample_spec.is_none() {
            let n_out = if last_only_logits { 1 } else { m };
            self.download_argmax(n_out)?
        } else {
            Vec::new()
        };
        let raw_logits = if compute_logits && want_raw_logits {
            self.nv.drv.sync_stream(self.stream)?;
            let mut logits = vec![0.0f32; self.cfg.vocab_size];
            self.nv.drv.download(self.d_logits, &mut logits)?;
            Some(logits)
        } else {
            None
        };
        let sampled = if compute_logits {
            if let Some((spec, step_idx)) = sample_spec {
                if spec.needs_lse() {
                    let s = self
                        .sampler
                        .as_mut()
                        .ok_or_else(|| BackendError::Device("sampler missing on final stage".into()))?
                        .sample_batch(
                            &self.nv,
                            self.stream,
                            self.d_logits,
                            self.d_am_vals,
                            self.d_am_idxs,
                            self.cfg.vocab_size,
                            &[spec],
                            &[step_idx],
                        )?
                        .pop();
                    s
                } else {
                    let tok = self.download_argmax(1)?[0];
                    Some(SampledToken::greedy_only(tok))
                }
            } else {
                None
            }
        } else {
            None
        };
        if let Some(ref pool) = self.tp_pool {
            self.nv.drv.sync_stream(self.stream)?;
            pool.wait_acks()?;
        }
        Ok((greedy, raw_logits, sampled))
    }

    fn mtp_advance_kv(&self, tok_id: u32, pos: usize, d_src_h: CuDevicePtr) -> Result<(), BackendError> {
        self.mtp_advance_kv_chunk(&[tok_id], pos, d_src_h)
    }

    /// Batched V7 Tensor Core MTP KV cache population for `n` (`1..=prefill_chunk`) pairs `(tokens[j], d_src_h[j])`!
    fn mtp_advance_kv_chunk(&self, tokens: &[u32], start_pos: usize, d_src_h: CuDevicePtr) -> Result<(), BackendError> {
        let n = tokens.len();
        if n == 0 {
            return Ok(());
        }
        let Some(ref mtp) = self.mtp else { return Ok(()); };
        let Some(ref kv) = self.mtp_kv_state else { return Ok(()); };
        let h = self.cfg.hidden_size;
        let h_u32 = h as u32;
        let nu = n as u32;
        let eps = self.cfg.rms_norm_eps;
        let nq = self.cfg.num_attention_heads as u32;
        let nkv = self.cfg.num_key_value_heads as u32;
        let q_dim = self.cfg.q_dim() as u32;
        let kv_dim = self.cfg.kv_dim() as u32;

        let mut emb = vec![0.0f32; n * h];
        for (ti, &tok_id) in tokens.iter().enumerate() {
            let base = (tok_id as usize).min(self.cfg.vocab_size - 1) * h;
            let dst = &mut emb[ti * h..(ti + 1) * h];
            for j in 0..h {
                dst[j] = f32::from_bits((self.embed_tokens_bf16[base + j] as u32) << 16);
            }
        }
        let pos_u32 = start_pos as u32;
        self.nv.drv.upload_into_stream(self.d_mtp_emb, &emb, self.stream)?;
        self.nv.drv.upload_into_stream(self.d_pos, &[pos_u32], self.stream)?;

        if n == 1 {
            self.spec.norm.forward_gpu(&self.nv, self.d_mtp_emb, mtp.pre_fc_norm_emb, self.d_mtp_cat, 1, self.stream)?;
            self.spec.norm.forward_gpu(
                &self.nv,
                d_src_h,
                mtp.pre_fc_norm_hid,
                self.d_mtp_cat + (h * 4) as u64,
                1,
                self.stream,
            )?;
        } else {
            // Normalize embeddings -> d_blk_out `[n, H]` and hidden -> d_mtp_xn `[n, H]`,
            // then pack interleaved `[e_norm_i, h_norm_i]` into `d_mtp_cat [n, 2*H]`!
            self.spec.norm.forward_gpu(&self.nv, self.d_mtp_emb, mtp.pre_fc_norm_emb, self.d_blk_out, nu, self.stream)?;
            self.spec.norm.forward_gpu(&self.nv, d_src_h, mtp.pre_fc_norm_hid, self.d_mtp_xn, nu, self.stream)?;
            let row_bytes = h * 4;
            for ti in 0..n {
                let dst0 = self.d_mtp_cat + (ti * 2 * row_bytes) as u64;
                let dst1 = dst0 + row_bytes as u64;
                self.nv.drv.copy_dtod_async(dst0, self.d_blk_out + (ti * row_bytes) as u64, row_bytes, self.stream)?;
                self.nv.drv.copy_dtod_async(dst1, self.d_mtp_xn + (ti * row_bytes) as u64, row_bytes, self.stream)?;
            }
        }
        self.launch_dense(self.d_mtp_cat, mtp.fc, self.d_mtp_xn, nu, h_u32, 2 * h_u32)?;
        self.spec.norm.forward_gpu(&self.nv, self.d_mtp_xn, mtp.layer.input_layernorm, self.d_blk_out, nu, self.stream)?;
        if let AttnWeights::Full(ref fw) = mtp.layer.attn {
            self.launch_dense(self.d_blk_out, fw.q_proj, self.d_qproj, nu, 2 * q_dim, h_u32)?;
            self.launch_dense(self.d_blk_out, fw.k_proj, self.d_k_in, nu, kv_dim, h_u32)?;
            self.launch_dense(self.d_blk_out, fw.v_proj, self.d_v_in, nu, kv_dim, h_u32)?;
            self.nv.launch_q38_full_attn_prep(
                self.d_qproj,
                self.d_k_in,
                self.d_v_in,
                fw.q_norm,
                fw.k_norm,
                self.d_rope_cos,
                self.d_rope_sin,
                self.d_q_split,
                self.d_q_gate,
                kv.d_k_cache,
                kv.d_v_cache,
                self.d_pos,
                nu,
                nq,
                nkv,
                eps,
                self.stream,
            )?;
        }
        Ok(())
    }

    fn mtp_draft_step(&mut self, next_tok: u32, pos: usize) -> Result<u32, BackendError> {
        let Some(ref mtp) = self.mtp else { return Ok(0); };
        let Some(ref kv) = self.mtp_kv_state else { return Ok(0); };
        let h = self.cfg.hidden_size;
        let h_u32 = h as u32;

        let base = (next_tok as usize).min(self.cfg.vocab_size - 1) * h;
        let mut emb = vec![0.0f32; h];
        for j in 0..h {
            emb[j] = f32::from_bits((self.embed_tokens_bf16[base + j] as u32) << 16);
        }
        let pos_u32 = pos as u32;
        self.nv.drv.upload_into_stream(self.d_mtp_emb, &emb, self.stream)?;
        self.nv.drv.upload_into_stream(self.d_pos, &[pos_u32], self.stream)?;

        let launch_body = |this: &Self, mtp: &MtpWeights, kv: &FullLayerState| -> Result<(), BackendError> {
            // concat = [GemmaRMSNorm(emb), GemmaRMSNorm(d_mtp_h)] via ModelSpec RmsNormBlock
            this.spec.norm.forward_gpu(&this.nv, this.d_mtp_emb, mtp.pre_fc_norm_emb, this.d_mtp_cat, 1, this.stream)?;
            this.spec.norm.forward_gpu(
                &this.nv,
                this.d_mtp_h,
                mtp.pre_fc_norm_hid,
                this.d_mtp_cat + (h * 4) as u64,
                1,
                this.stream,
            )?;
            this.launch_dense(this.d_mtp_cat, mtp.fc, this.d_mtp_h, 1, h_u32, 2 * h_u32)?;
            this.spec.norm.forward_gpu(&this.nv, this.d_mtp_h, mtp.layer.input_layernorm, this.d_mtp_xn, 1, this.stream)?;
            let st = LayerState::Full(FullLayerState { d_k_cache: kv.d_k_cache, d_v_cache: kv.d_v_cache });
            this.run_layer(
                0,
                &mtp.layer,
                &st,
                mtp.final_norm,
                this.d_mtp_xn,
                0,
                this.d_mtp_h,
                this.d_mtp_xn,
                1,
                false,
                (false, false),
            )?;
            // Copy post-layer normalized state back to d_mtp_h for multi-step chaining (MTP=2..3)
            this.nv.drv.copy_dtod_async(this.d_mtp_h, this.d_mtp_xn, h * 4, this.stream)?;
            this.launch_dense(this.d_mtp_xn, this.lm_head_draft, this.d_logits, 1, this.cfg.vocab_size as u32, h_u32)?;
            this.nv.launch_q4_argmax_part64(this.d_logits, this.d_am_vals, this.d_am_idxs, 1, this.cfg.vocab_size as u32, this.stream)?;
            Ok(())
        };

        if self.use_graphs {
            if self.mtp_draft_graph.is_none() {
                self.nv.drv.sync_stream(self.stream)?;
                self.nv.drv.begin_capture(self.stream)?;
                let cap_res = launch_body(self, mtp, kv);
                let graph = self.nv.drv.end_capture(self.stream)?;
                cap_res?;
                let exec = self.nv.drv.instantiate_graph(graph)?;
                self.nv.drv.destroy_graph(graph);
                self.mtp_draft_graph = Some(exec);
            }
            self.nv.drv.launch_graph(self.mtp_draft_graph.unwrap(), self.stream)?;
        } else {
            launch_body(self, mtp, kv)?;
        }
        Ok(self.download_argmax(1)?[0])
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

    /// Independent reference-fidelity evaluation: resets state, runs exact chunked prefill
    /// on `prompt_tokens`, and returns the full-vocabulary `f32` next-token logits vector.
    pub fn eval_next_token_logits(&mut self, prompt_tokens: &[u32]) -> Result<Vec<f32>, BackendError> {
        if prompt_tokens.is_empty() {
            return Err(BackendError::Shape("empty prompt".into()));
        }
        if prompt_tokens.len() + 8 >= self.max_seq {
            return Err(BackendError::Shape(format!(
                "prompt ({}) exceeds max_seq ({})",
                prompt_tokens.len(),
                self.max_seq
            )));
        }
        self.reset_state()?;
        self.nv.set_exec_phase(cocoon_nv::ExecPhase::Prefill);
        let mut offset = 0usize;
        let mut out_logits: Option<Vec<f32>> = None;
        while offset < prompt_tokens.len() {
            let take = self.prefill_chunk.min(prompt_tokens.len() - offset);
            let is_last = offset + take == prompt_tokens.len();
            let chunk = &prompt_tokens[offset..offset + take];
            let (_, raw, _) = self.forward_tokens_ex(chunk, false, is_last, true, is_last, None)?;
            if is_last {
                out_logits = raw;
            }
            offset += take;
        }
        out_logits.ok_or_else(|| BackendError::Device("missing logits on final prefill chunk".into()))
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
        if prompt_tokens.is_empty() {
            return Err(BackendError::Shape("empty prompt".into()));
        }
        // Single-stream B=1 fast path: delegate to single-slot Paged Batch pool (BF16 GDN + captured B=1 CUDA Graph,
        // 0-ULP identical to batched B=1 and ~16% faster than the legacy non-paged path).
        if self.mtp_steps == 0 {
            return self.generate_sampled_paged_single(prompt_tokens, params, on_token);
        }
        let max_new = params.max_new_tokens.min(self.max_seq.saturating_sub(prompt_tokens.len() + 8));
        let sample_spec = params.sample_spec();
        let needs_lse = sample_spec.needs_lse();

        // Prefix KV/GDN cache check
        let reuse = self.cached_tokens.len() <= prompt_tokens.len()
            && self.cached_tokens == prompt_tokens[..self.cached_tokens.len()];
        if !reuse {
            self.reset_state()?;
        }
        let common = self.cached_tokens.len();
        let new_prompt = &prompt_tokens[common..];

        // V7 Chunked Tensor Core Prefill (M = prefill_chunk!) + batched gapless MTP KV population!
        let t_prefill = Instant::now();
        self.nv.set_exec_phase(cocoon_nv::ExecPhase::Prefill);
        let h_bytes = self.cfg.hidden_size * 4;
        let mut last_st = SampledToken::greedy_only(0);
        let mut offset = 0usize;
        let mut prev_h_valid = common > 0;
        let d_prev_h = self.d_mtp_h;
        let use_mtp = !needs_lse && self.mtp_steps > 0 && self.mtp.is_some();
        while offset < new_prompt.len() {
            let take = self.prefill_chunk.min(new_prompt.len() - offset);
            let is_last = offset + take == new_prompt.len();
            let chunk = &new_prompt[offset..offset + take];
            let pos = self.cur_pos;
            let (toks, _, sampled_opt) = self.forward_tokens_ex(
                chunk,
                false,
                is_last,
                true,
                false,
                if is_last && needs_lse {
                    Some((sample_spec, 0))
                } else {
                    None
                },
            )?;
            if use_mtp {
                if prev_h_valid && pos > 0 {
                    self.mtp_advance_kv(chunk[0], pos - 1, d_prev_h)?;
                }
                if take > 1 {
                    self.mtp_advance_kv_chunk(&chunk[1..], pos, self.d_xn)?;
                }
                let last_h = self.d_xn + ((take - 1) * h_bytes) as u64;
                self.nv.drv.copy_dtod_async(d_prev_h, last_h, h_bytes, self.stream)?;
                prev_h_valid = true;
            }
            if is_last {
                last_st = if let Some(st) = sampled_opt {
                    st
                } else {
                    SampledToken::greedy_only(toks[0])
                };
            }
            offset += take;
        }
        self.cached_tokens.clear();
        self.cached_tokens.extend_from_slice(prompt_tokens);
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let make_stats = |gen_count: usize, decode_ms: f64, acc: u64, drf: u64| -> GenStats {
            let new_p = new_prompt.len();
            GenStats {
                prompt_tokens: prompt_tokens.len(),
                prefix_cached_tokens: common,
                generated_tokens: gen_count,
                prefill_ms,
                decode_ms,
                prefill_tok_s: if prefill_ms > 0.0 {
                    (new_p as f64) * 1000.0 / prefill_ms
                } else {
                    0.0
                },
                decode_tok_s: if decode_ms > 0.0 && gen_count > 0 {
                    (gen_count as f64) * 1000.0 / decode_ms
                } else {
                    0.0
                },
                pcie_mib_total: 0.0,
                vram_hot_hits: 1,
                vram_cold_misses: 0,
                ram_hits: 0,
                nvme_misses: 0,
                spec_accepted: acc,
                spec_drafted: drf,
                ..GenStats::default()
            }
        };

        // Decode loop with optional MTP=1..3 + native Horizon thinking budget
        self.nv.set_exec_phase(cocoon_nv::ExecPhase::Decode);
        let t_gen = Instant::now();
        let mut gen_count = 0usize;
        let mut draft_total = 0u64;
        let mut draft_acc = 0u64;
        let mut in_think = prompt_tokens.iter().rev().take(2).any(|&t| t == 248068);
        let mut think_cnt = 0usize;
        let think_budget = params.think_budget.or(self.think_budget);

        let is_stop = |tok: u32, eos: u32, pad_eos: u32| {
            tok == eos || tok == pad_eos || params.stop_token_ids.contains(&tok)
        };
        let apply_horizon = |tok: u32, in_th: &mut bool, th_cnt: &mut usize| -> u32 {
            if tok == 248068 {
                *in_th = true;
                *th_cnt = 0;
            } else if tok == 248069 {
                *in_th = false;
            } else if *in_th {
                *th_cnt += 1;
                if let Some(cap) = think_budget {
                    if *th_cnt >= cap {
                        *in_th = false;
                        return 248069;
                    }
                }
            }
            tok
        };

        if max_new == 0 {
            return Ok(make_stats(0, 0.0, 0, 0));
        }

        let mut cur_tok = apply_horizon(last_st.token_id, &mut in_think, &mut think_cnt);
        last_st.token_id = cur_tok;
        if is_stop(cur_tok, self.cfg.eos_token_id, self.cfg.pad_eos_token_id) {
            return Ok(make_stats(0, t_gen.elapsed().as_secs_f64() * 1000.0, 0, 0));
        }
        gen_count += 1;
        if !on_token(last_st) {
            return Ok(make_stats(gen_count, t_gen.elapsed().as_secs_f64() * 1000.0, 0, 0));
        }

        while gen_count < max_new {
            if !use_mtp {
                let (next_ids, _, sampled_opt) = self.forward_tokens_ex(
                    &[cur_tok],
                    false,
                    true,
                    true,
                    false,
                    if needs_lse {
                        Some((sample_spec, gen_count as u64))
                    } else {
                        None
                    },
                )?;
                self.cached_tokens.push(cur_tok);
                let mut st = if let Some(st) = sampled_opt {
                    st
                } else {
                    SampledToken::greedy_only(next_ids[0])
                };
                cur_tok = apply_horizon(st.token_id, &mut in_think, &mut think_cnt);
                st.token_id = cur_tok;
                if is_stop(cur_tok, self.cfg.eos_token_id, self.cfg.pad_eos_token_id) {
                    break;
                }
                gen_count += 1;
                if !on_token(st) {
                    break;
                }
                continue;
            }

            let k_draft = self.mtp_steps.min(max_new - gen_count);
            let base_pos = self.cur_pos;

            // Draft k_draft candidate tokens via 1-layer MTP head at gapless slots (base_pos - 1 + s)!
            let mut batch = Vec::with_capacity(1 + k_draft);
            batch.push(cur_tok);
            let mut dt_tok = cur_tok;
            for step in 0..k_draft {
                dt_tok = self.mtp_draft_step(dt_tok, base_pos - 1 + step)?;
                batch.push(dt_tok);
            }

            // Snapshot recurrent states before batched verification
            self.snapshot_recurrent_states()?;
            let verified = self.forward_tokens(&batch, true, true, false)?;

            // Exact lossless verification (stopping early if Horizon intervenes!)
            let mut n_acc = 0usize;
            let mut forced_tok: Option<u32> = None;
            let mut stopped = false;
            for s in 0..k_draft {
                draft_total += 1;
                if verified[s] == batch[s + 1] {
                    draft_acc += 1;
                    let raw_t = batch[s + 1];
                    let t = apply_horizon(raw_t, &mut in_think, &mut think_cnt);
                    if t != raw_t {
                        forced_tok = Some(t);
                        break;
                    }
                    n_acc += 1;
                    if is_stop(t, self.cfg.eos_token_id, self.cfg.pad_eos_token_id) {
                        stopped = true;
                        break;
                    }
                    gen_count += 1;
                    if !on_token(SampledToken::greedy_only(t)) || gen_count >= max_new {
                        stopped = true;
                        break;
                    }
                } else {
                    break;
                }
            }
            let n_commit = 1 + n_acc;

            // Rollback recurrent states if fewer than 1+k_draft committed
            if n_commit < batch.len() {
                self.cur_pos = base_pos + n_commit;
                self.rollback_and_replay_recurrent(n_commit)?;
            }

            // Re-anchor MTP KV cache for accepted tokens [1..n_commit] at slots (base_pos + s)
            // and copy last committed main post-norm hidden state `d_xn[n_acc]` into `d_mtp_h`!
            for s in 0..n_acc {
                let src_h = self.d_xn + (s * h_bytes) as u64;
                self.mtp_advance_kv(batch[s + 1], base_pos + s, src_h)?;
            }
            let last_h = self.d_xn + (n_acc * h_bytes) as u64;
            self.nv.drv.copy_dtod_async(self.d_mtp_h, last_h, h_bytes, self.stream)?;
            self.cached_tokens.extend_from_slice(&batch[..n_commit]);

            if stopped {
                break;
            }

            cur_tok = if let Some(ft) = forced_tok {
                ft
            } else {
                apply_horizon(verified[n_acc], &mut in_think, &mut think_cnt)
            };
            if is_stop(cur_tok, self.cfg.eos_token_id, self.cfg.pad_eos_token_id) {
                break;
            }
            gen_count += 1;
            if !on_token(SampledToken::greedy_only(cur_tok)) {
                break;
            }
        }

        let decode_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
        Ok(make_stats(gen_count, decode_ms, draft_acc, draft_total))
    }

    /// Single-slot paged execution for single-stream `B=1` serving: reuses the exact Block-Library
    /// Paged Batch Pool (`batch_prepare_with_cap(1)` -> `batch_prefill_chunk_sampled` ->
    /// `batch_step_sampled`) with BF16 GDN state and captured `B=1` CUDA Graph, achieving
    /// 0-ULP single-stream == batched parity and full Hopper TMA decode speed.
    fn generate_sampled_paged_single<F>(
        &mut self,
        prompt_tokens: &[u32],
        params: &GenParams,
        mut on_token: F,
    ) -> Result<GenStats, BackendError>
    where
        F: FnMut(SampledToken) -> bool,
    {
        let max_new = params
            .max_new_tokens
            .min(self.max_seq.saturating_sub(prompt_tokens.len() + 8));
        let sample_spec = params.sample_spec();
        self.batch_prepare_with_cap(1)?;
        self.batch_reset_slot(0)?;

        let t_prefill = Instant::now();
        let mut last_st = SampledToken::greedy_only(0);
        let mut offset = 0usize;
        while offset < prompt_tokens.len() {
            let take = self.prefill_chunk.min(prompt_tokens.len() - offset);
            let is_last = offset + take == prompt_tokens.len();
            let rem_after = prompt_tokens.len().saturating_sub(offset + take);
            let df_win = self.dflash2.as_ref().map(|d| d.sliding_window()).unwrap_or(2048);
            self.dflash2_prefill_skip_mask = if rem_after >= df_win { 1u64 } else { 0u64 };
            let chunk = &prompt_tokens[offset..offset + take];
            if let Some(st) = self.batch_prefill_chunk_sampled(0, chunk, is_last, sample_spec, 0)? {
                last_st = st;
            }
            offset += take;
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let make_stats = |gen_count: usize,
                          decode_ms: f64,
                          acc: u64,
                          drf: u64,
                          steps: u64|
         -> GenStats {
            GenStats {
                prompt_tokens: prompt_tokens.len(),
                prefix_cached_tokens: 0,
                generated_tokens: gen_count,
                prefill_ms,
                decode_ms,
                prefill_tok_s: if prefill_ms > 0.0 {
                    (prompt_tokens.len() as f64) * 1000.0 / prefill_ms
                } else {
                    0.0
                },
                decode_tok_s: if decode_ms > 0.0 && gen_count > 0 {
                    (gen_count as f64) * 1000.0 / decode_ms
                } else {
                    0.0
                },
                pcie_mib_total: 0.0,
                vram_hot_hits: 1,
                vram_cold_misses: 0,
                ram_hits: 0,
                nvme_misses: 0,
                spec_accepted: acc,
                spec_drafted: drf,
                spec_steps: steps,
                ..GenStats::default()
            }
        };

        if max_new == 0 {
            self.batch_free_slot(0);
            return Ok(make_stats(0, 0.0, 0, 0, 0));
        }

        let t_gen = Instant::now();
        let mut gen_count = 0usize;
        let mut total_drafted = 0u64;
        let mut total_accepted = 0u64;
        let mut spec_steps = 0u64;
        let mut in_think = prompt_tokens.iter().rev().take(2).any(|&t| t == 248068);
        let mut think_cnt = 0usize;
        let think_budget = params.think_budget.or(self.think_budget);
        let is_stop = |tok: u32, eos: u32, pad_eos: u32| {
            tok == eos || tok == pad_eos || params.stop_token_ids.contains(&tok)
        };
        let apply_horizon = |tok: u32, in_th: &mut bool, th_cnt: &mut usize| -> u32 {
            if tok == 248068 {
                *in_th = true;
                *th_cnt = 0;
            } else if tok == 248069 {
                *in_th = false;
            } else if *in_th {
                *th_cnt += 1;
                if let Some(cap) = think_budget {
                    if *th_cnt >= cap {
                        *in_th = false;
                        return 248069;
                    }
                }
            }
            tok
        };

        let mut cur_tok = apply_horizon(last_st.token_id, &mut in_think, &mut think_cnt);
        last_st.token_id = cur_tok;
        if is_stop(cur_tok, self.cfg.eos_token_id, self.cfg.pad_eos_token_id) {
            self.batch_free_slot(0);
            return Ok(make_stats(0, t_gen.elapsed().as_secs_f64() * 1000.0, 0, 0, 0));
        }
        gen_count += 1;
        if !on_token(last_st) {
            self.batch_free_slot(0);
            return Ok(make_stats(gen_count, t_gen.elapsed().as_secs_f64() * 1000.0, 0, 0, 0));
        }

        while gen_count < max_new {
            let mut rem = max_new - gen_count;
            if let Some(cap) = think_budget {
                if in_think {
                    rem = rem.min(cap.saturating_sub(think_cnt).max(1));
                }
            }
            let (mut step_vecs, drf, acc) = self.batch_step_sampled_mtp(
                &[0],
                &[cur_tok],
                &[sample_spec],
                &[gen_count as u64],
                &[rem],
            )?;
            if drf > 0 {
                spec_steps += 1;
                total_drafted += drf;
                total_accepted += acc;
            }
            let emitted = step_vecs.pop().unwrap_or_default();
            if emitted.is_empty() {
                break;
            }
            let mut done = false;
            for mut st in emitted {
                cur_tok = apply_horizon(st.token_id, &mut in_think, &mut think_cnt);
                st.token_id = cur_tok;
                if is_stop(cur_tok, self.cfg.eos_token_id, self.cfg.pad_eos_token_id) {
                    done = true;
                    break;
                }
                gen_count += 1;
                if !on_token(st) || gen_count >= max_new {
                    done = true;
                    break;
                }
            }
            if done {
                break;
            }
        }
        let decode_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
        self.batch_free_slot(0);
        Ok(make_stats(gen_count, decode_ms, total_accepted, total_drafted, spec_steps))
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub fn max_batch(&self) -> usize {
        self.batch_graph_table
            .as_ref()
            .map(|t| t.max_batch)
            .unwrap_or(self.logits_max_batch)
    }

    pub fn batch_slot_pos(&self, sid: usize) -> usize {
        self.batch_graph_table
            .as_ref()
            .and_then(|t| t.slot_pos.get(sid).copied())
            .unwrap_or(0)
    }

    pub fn batch_slot_blocks_held(&self, sid: usize) -> usize {
        self.paged_kv
            .as_ref()
            .map(|p| p.slot_blocks_held(sid))
            .unwrap_or(0)
    }

    /// Snapshot slot `sid`'s exact GPU state (Paged KV blocks + GDN/Conv1D states) into CPU RAM
    /// so preemption frees VRAM blocks and resume restores bit-identical state.
    pub fn batch_save_slot_to_ram(
        &self,
        sid: usize,
    ) -> Result<Option<crate::blocks::paged_batch::PreemptedSlotRamState>, BackendError> {
        if self.pp_tail.is_some() || self.tp_pool.is_some() {
            return Ok(None);
        }
        let Some(ref bt) = self.batch_graph_table else {
            return Ok(None);
        };
        let Some(ref pkv) = self.paged_kv else {
            return Ok(None);
        };
        let pos = bt.slot_pos.get(sid).copied().unwrap_or(0);
        if pos == 0 {
            return Ok(None);
        }
        self.nv.drv.sync_stream(self.stream)?;
        let conv_dim = self.cfg.linear_num_key_heads * self.cfg.linear_key_head_dim * 2
            + self.cfg.linear_num_value_heads * self.cfg.linear_value_head_dim;
        let conv_stride = 3 * conv_dim * 4;
        let gdn_stride = self.cfg.linear_num_value_heads * 128 * 128 * if self.gdn_state_bf16 { 2 } else { 4 };
        let mut linear_layers = Vec::new();
        for pool in &self.batch_layer_pools {
            if let BatchLayerPool::Linear { d_conv_base, d_gdn_base } = pool {
                let mut cb = vec![0u8; conv_stride];
                let mut gb = vec![0u8; gdn_stride];
                self.nv.drv.download(*d_conv_base + (sid * conv_stride) as u64, &mut cb)?;
                self.nv.drv.download(*d_gdn_base + (sid * gdn_stride) as u64, &mut gb)?;
                linear_layers.push((cb, gb));
            }
        }
        let full_layers = pkv.save_slot_blocks_to_ram(&self.nv, sid, self.stream)?;
        Ok(Some(crate::blocks::paged_batch::PreemptedSlotRamState {
            pos,
            has_decoded: true,
            ple_tok_hist: [0, 0],
            ple_conv_bytes: Vec::new(),
            linear_layers,
            full_layers,
            mtp_h_bytes: Vec::new(),
            mtp_kv_layer: None,
            gdn_parity: None,
        }))
    }

    /// Restore a previously preempted slot's exact KV + GDN + Conv1D state from CPU RAM.
    pub fn batch_restore_slot_from_ram(
        &mut self,
        sid: usize,
        state: &crate::blocks::paged_batch::PreemptedSlotRamState,
    ) -> Result<bool, BackendError> {
        if self.pp_tail.is_some() || self.tp_pool.is_some() {
            return Ok(false);
        }
        if self.batch_graph_table.is_none() || self.paged_kv.is_none() {
            return Ok(false);
        }
        self.batch_free_slot(sid);
        let conv_dim = self.cfg.linear_num_key_heads * self.cfg.linear_key_head_dim * 2
            + self.cfg.linear_num_value_heads * self.cfg.linear_value_head_dim;
        let conv_stride = 3 * conv_dim * 4;
        let gdn_stride = self.cfg.linear_num_value_heads * 128 * 128 * if self.gdn_state_bf16 { 2 } else { 4 };
        if let Some(ref mut pkv) = self.paged_kv {
            pkv.restore_slot_blocks_from_ram(&self.nv, sid, state.pos, &state.full_layers, self.stream)?;
        }
        let mut lin_i = 0usize;
        for pool in &self.batch_layer_pools {
            if let BatchLayerPool::Linear { d_conv_base, d_gdn_base } = pool {
                if let Some((cb, gb)) = state.linear_layers.get(lin_i) {
                    self.nv.drv.upload_into_stream(*d_conv_base + (sid * conv_stride) as u64, cb, self.stream)?;
                    self.nv.drv.upload_into_stream(*d_gdn_base + (sid * gdn_stride) as u64, gb, self.stream)?;
                }
                lin_i += 1;
            }
        }
        self.nv.drv.sync_stream(self.stream)?;
        if let Some(ref mut bt) = self.batch_graph_table {
            if sid < bt.slot_pos.len() {
                bt.slot_pos[sid] = state.pos;
            }
        }
        Ok(true)
    }

    pub fn batch_free_slot(&mut self, sid: usize) {
        let _ = self.wait_aux_all();
        self.sam_pool.reset_slot(sid);
        if let Some(ref mut df) = self.dflash2 {
            df.reset_stream(sid);
        }
        if sid < self.solospec_carry.len() {
            self.solospec_carry[sid].reset();
        }
        if let Some(ref mut pkv) = self.paged_kv {
            pkv.free_slot(sid);
        }
        if let Some(ref mut bt) = self.batch_graph_table {
            if sid < bt.slot_pos.len() {
                bt.slot_pos[sid] = 0;
            }
        }
        if let Some(ref tail) = self.pp_tail {
            let _ = tail.roundtrip(Q38PpCmd::BatchFreeSlot { sid });
        }
        if let Some(ref pool) = self.tp_pool {
            let _ = pool.broadcast_async(|| Q38TpCmd::BatchFreeSlot { sid });
            let _ = pool.wait_acks();
        }
    }

    pub fn kv_pool_stats(&self) -> (usize, usize, usize, usize) {
        if let Some(ref pkv) = self.paged_kv {
            let (total, free) = pkv.stats();
            (total, free, 0, 0)
        } else {
            (0, 0, 0, 0)
        }
    }

    /// Lazily allocate `B = 1..=64` continuous-batching state pools (`BatchGraphTable` + `PagedKvPool`)
    /// for Dense `Qwen3.8 / Sparkle-1.x`, with 0-ULP batch invariance and per-`B` CUDA Graphs.
    pub fn batch_prepare(&mut self) -> Result<(), BackendError> {
        self.batch_prepare_with_cap(self.logits_max_batch).map(|_| ())
    }

    pub fn batch_prepare_with_cap(&mut self, req_max_batch: usize) -> Result<usize, BackendError> {
        if let Some(ref bt) = self.batch_graph_table {
            return Ok(bt.max_batch);
        }
        let local_layers = self.layers.len();
        let conv_stride = 3 * self.cfg.conv_dim() * 4;
        let gdn_elem_bytes = if self.gdn_state_bf16 { 2 } else { 4 };
        let gdn_stride = self.cfg.linear_num_value_heads * 128 * 128 * gdn_elem_bytes;
        let n_lin = (self.layer_start..self.layer_end)
            .filter(|&l| self.cfg.layer_types[l])
            .count();
        let n_full = local_layers - n_lin;
        let lin_per_slot = n_lin * (conv_stride + gdn_stride);
        let (free_vram, _) = self.nv.drv.mem_get_info().unwrap_or((0, 0));
        let req = if req_max_batch == 0 { self.logits_max_batch } else { req_max_batch };
        let mut eff_batch = req.clamp(1, self.logits_max_batch);
        if free_vram > 0 && lin_per_slot > 0 {
            let max_by_lin = (free_vram / 2) / lin_per_slot;
            if max_by_lin >= 1 {
                eff_batch = eff_batch.min(max_by_lin);
            } else {
                eff_batch = 1;
            }
        }

        let mut pools = Vec::with_capacity(local_layers);
        let mut lin_bytes = 0usize;
        for (local_l, l) in (self.layer_start..self.layer_end).enumerate() {
            if self.cfg.layer_types[l] {
                let d_conv_base = self.nv.drv.alloc(eff_batch * conv_stride)?;
                let d_gdn_base = self.nv.drv.alloc(eff_batch * gdn_stride)?;
                self.nv
                    .drv
                    .memset_zero_async(d_conv_base, eff_batch * conv_stride, self.stream)?;
                self.nv
                    .drv
                    .memset_zero_async(d_gdn_base, eff_batch * gdn_stride, self.stream)?;
                self.owned_ptrs.push(d_conv_base);
                self.owned_ptrs.push(d_gdn_base);
                lin_bytes += eff_batch * (conv_stride + gdn_stride);
                pools.push(BatchLayerPool::Linear { d_conv_base, d_gdn_base });
            } else {
                pools.push(BatchLayerPool::PagedFull {
                    full_idx: self.full_layer_idx[local_l],
                });
            }
        }
        self.vram_allocated_bytes += lin_bytes;

        // Allocate DFlash2 batched verification snapshot ring (if DFlash2 loaded on single-GPU stage).
        // cycle3-r71: On non-Hopper GPUs with frozen fast14 `s0` verify kernels, use a 1-snapshot ring
        // (`snap_steps=1`) + compact saved `(qkv,a,b)` replay buffers -> 7x less VRAM (unlocks B=8 DFlash2
        // on 24..32 GB cards), eliminates 864 MiB/step HBM snapshot writes at B=1, and unlocks SAM k=15!
        let mut ver_bytes = 0usize;
        if self.dflash2.is_some() || self.solospec.is_some() {
            if self.tp_pool.is_none() && self.pp_tail.is_none() {
                let (free_for_ver, _) = self.nv.drv.mem_get_info().unwrap_or((0, 0));
                let use_s0 = self.nv.has_sm120_fast14_verify_s0()
                    && self.cfg.linear_num_value_heads % 4 == 0
                    && self.cfg.conv_dim() % 4 == 0
                    && std::env::var("COCOON_Q38_S0_RING").ok().as_deref() != Some("0");
                let snap_steps = if use_s0 { 1usize } else { 7usize };
                let save_row_bytes = (self.cfg.conv_dim() + 2 * self.cfg.linear_num_value_heads) * 4;
                let snap_per_b = n_lin * (snap_steps * (conv_stride + gdn_stride) + if use_s0 { 6 * save_row_bytes } else { 0 });
                let spec_max_b = self.dflash2.as_ref().map(|d| d.max_b()).unwrap_or(1);
                let max_b_cap = (self.logits_max_batch / 8).clamp(1, 8).min(eff_batch).min(spec_max_b);
                let by_mem = if free_for_ver > 0 && snap_per_b > 0 {
                    (free_for_ver / 3) / snap_per_b
                } else {
                    1
                };
                let vmax_b = by_mem.clamp(1, max_b_cap);
                let ss_k = self.solospec.as_ref().map(|s| s.cfg.width.saturating_sub(1)).unwrap_or(0);
                let max_k_ver = if use_s0 { 15usize.max(ss_k) } else { 7usize };
                let max_m = (vmax_b * 8).max(1 + max_k_ver);
                let d_ver_sids = self.nv.drv.alloc(max_m * 4)?;
                let d_ver_pos = self.nv.drv.alloc(max_m * 4)?;
                let d_solospec_pos_bidir = if self.solospec.is_some() {
                    let p = self.nv.drv.alloc(max_m * 4)?;
                    self.owned_ptrs.push(p);
                    ver_bytes += max_m * 4;
                    p
                } else {
                    0
                };
                let d_ver_slot_sids = self.nv.drv.alloc(vmax_b * 4)?;
                let d_ver_n_match = self.nv.drv.alloc(vmax_b * 4)?;
                let d_ver_rej_mask = self.nv.drv.alloc(vmax_b * 4)?;
                let rb_const_h: Vec<u32> = (0u32..(max_k_ver.max(16) as u32)).collect();
                let d_ver_rb_const = self.nv.drv.upload(&rb_const_h)?;
                let sub_cap = (max_k_ver * vmax_b).max(16);
                let d_ver_sub_sids = self.nv.drv.alloc(sub_cap * 4)?;
                let d_ver_sub_src = self.nv.drv.alloc(sub_cap * 4)?;
                let po_bytes = max_m * self.cfg.num_attention_heads * (PAGED_KV_NUM_SPLITS as usize) * self.cfg.head_dim * 4;
                let pml_bytes = max_m * self.cfg.num_attention_heads * (PAGED_KV_NUM_SPLITS as usize) * 2 * 4;
                let d_ver_part_o = self.nv.drv.alloc(po_bytes)?;
                let d_ver_part_ml = self.nv.drv.alloc(pml_bytes)?;
                for p in [
                    d_ver_sids, d_ver_pos, d_ver_slot_sids, d_ver_n_match, d_ver_rej_mask,
                    d_ver_rb_const, d_ver_sub_sids, d_ver_sub_src, d_ver_part_o, d_ver_part_ml,
                ] {
                    self.owned_ptrs.push(p);
                }
                ver_bytes += max_m * 8 + vmax_b * 12 + 64 + sub_cap * 8 + po_bytes + pml_bytes;
                let mut conv_snaps = vec![0u64; local_layers];
                let mut gdn_snaps = vec![0u64; local_layers];
                let mut save_qkv = vec![0u64; local_layers];
                let mut save_a = vec![0u64; local_layers];
                let mut save_b = vec![0u64; local_layers];
                let save_rows = if use_s0 { (6 * vmax_b).max(max_k_ver.saturating_sub(1)) } else { 0 };
                for (local_l, l) in (self.layer_start..self.layer_end).enumerate() {
                    if self.cfg.layer_types[l] {
                        let cb = snap_steps * vmax_b * conv_stride;
                        let gb = snap_steps * vmax_b * gdn_stride;
                        let dc = self.nv.drv.alloc(cb)?;
                        let dg = self.nv.drv.alloc(gb)?;
                        self.owned_ptrs.push(dc);
                        self.owned_ptrs.push(dg);
                        conv_snaps[local_l] = dc;
                        gdn_snaps[local_l] = dg;
                        ver_bytes += cb + gb;
                        if use_s0 {
                            let qb = save_rows * self.cfg.conv_dim() * 4;
                            let ab = save_rows * self.cfg.linear_num_value_heads * 4;
                            let dq = self.nv.drv.alloc(qb)?;
                            let da = self.nv.drv.alloc(ab)?;
                            let db = self.nv.drv.alloc(ab)?;
                            self.owned_ptrs.push(dq);
                            self.owned_ptrs.push(da);
                            self.owned_ptrs.push(db);
                            save_qkv[local_l] = dq;
                            save_a[local_l] = da;
                            save_b[local_l] = db;
                            ver_bytes += qb + 2 * ab;
                        }
                    }
                }
                self.dflash2_verify_max_b = vmax_b;
                self.dflash2_verify_use_s0 = use_s0;
                if let Some(ref mut df) = self.dflash2 {
                    let cur_max_b = df.governor().max_batch();
                    df.governor_mut().set_max_batch(cur_max_b.min(vmax_b));
                }
                self.d_ver_sids = d_ver_sids;
                self.d_ver_pos = d_ver_pos;
                self.d_solospec_pos_bidir = d_solospec_pos_bidir;
                if let Some(ref ss) = self.solospec {
                    self.solospec_carry = (0..eff_batch)
                        .map(|_| crate::blocks::solospec::SoloSpecCarryState::new(ss.cfg.width, ss.cfg.mask_token_id))
                        .collect();
                    self.solospec_embed_scratch = vec![0.0f32; ss.cfg.width * self.cfg.hidden_size];
                    self.solospec_draft_graphs = vec![None; ss.cfg.width + 1];
                }
                self.d_ver_slot_sids = d_ver_slot_sids;
                self.d_ver_n_match = d_ver_n_match;
                self.d_ver_rej_mask = d_ver_rej_mask;
                self.d_ver_rb_const = d_ver_rb_const;
                self.d_ver_sub_sids = d_ver_sub_sids;
                self.d_ver_sub_src = d_ver_sub_src;
                self.d_ver_part_o = d_ver_part_o;
                self.d_ver_part_ml = d_ver_part_ml;
                self.d_ver_conv_snaps = conv_snaps;
                self.d_ver_gdn_snaps = gdn_snaps;
                self.d_ver_save_qkv = save_qkv;
                self.d_ver_save_a = save_a;
                self.d_ver_save_b = save_b;
                self.verify_graphs = vec![vec![None; vmax_b + 1]; max_k_ver];
                self.rollback_graphs = vec![vec![None; vmax_b + 1]; 7];
                self.b1_s0_rollback_graphs = vec![None; max_k_ver];
                self.s0_restore_graphs = vec![None; vmax_b + 1];
                self.s0_replay_step_graphs = vec![vec![None; vmax_b + 1]; max_k_ver];
                self.vram_allocated_bytes += ver_bytes;
            }
        }

        // cycle3-r99: In long-context paged server mode (`max_seq >= 16384`, no built-in MTP),
        // release the unused single-stream legacy FullLayerState KV caches BEFORE sizing PagedKvPool
        // (+4.25 GiB at max_seq=69632 -> doubles KV token capacity on 32 GB RTX 5090 for B=8 L1!).
        if self.max_seq >= 16384
            && self.mtp.is_none()
            && std::env::var("COCOON_RELEASE_LEGACY_KV").ok().as_deref() != Some("0")
        {
            let kv_each = self.max_seq * self.cfg.kv_dim() * 2;
            let mut freed_bytes = 0usize;
            let mut freed_ptrs = Vec::new();
            for st in &mut self.layer_states {
                if let LayerState::Full(fs) = st {
                    if fs.d_k_cache != 0 {
                        self.nv.drv.free(fs.d_k_cache);
                        freed_ptrs.push(fs.d_k_cache);
                        fs.d_k_cache = 0;
                        freed_bytes += kv_each;
                    }
                    if fs.d_v_cache != 0 {
                        self.nv.drv.free(fs.d_v_cache);
                        freed_ptrs.push(fs.d_v_cache);
                        fs.d_v_cache = 0;
                        freed_bytes += kv_each;
                    }
                }
            }
            if !freed_ptrs.is_empty() {
                self.owned_ptrs.retain(|p| !freed_ptrs.contains(p));
                self.vram_allocated_bytes = self.vram_allocated_bytes.saturating_sub(freed_bytes);
                eprintln!(
                    "[cocoon-qwen38] Released unused legacy full-attn KV ({:.2} GiB) for PagedKvPool",
                    freed_bytes as f64 / 1073741824.0
                );
            }
        }

        let (free_after_lin, _) = self.nv.drv.mem_get_info().unwrap_or((0, 0));
        let headroom = if free_after_lin > 16 * 1024 * 1024 * 1024 {
            4 * 1024 * 1024 * 1024
        } else if free_after_lin > 6 * 1024 * 1024 * 1024 {
            1536 * 1024 * 1024
        } else {
            1024 * 1024 * 1024
        };
        let target_kv_bytes = free_after_lin
            .saturating_sub(headroom)
            .max(n_full.max(1) * 64 * self.cfg.kv_dim() * 4 * 16);
        let (paged_kv, pkv_bytes) = PagedKvPool::alloc(
            &self.nv,
            eff_batch,
            self.max_seq,
            n_full.max(1),
            self.cfg.num_attention_heads,
            self.cfg.num_key_value_heads,
            self.cfg.head_dim,
            target_kv_bytes,
            self.stream,
        )?;
        let (bt, bt_bytes) = BatchGraphTable::alloc(&self.nv, eff_batch, self.stream)?;
        self.vram_allocated_bytes += pkv_bytes + bt_bytes;
        self.nv.drv.sync_stream(self.stream)?;
        eprintln!(
            "[cocoon-qwen38] Block-library Paged Batch Pool ready (stage layers {}..{}, B=1..={}, max_seq={}, gdn_state={}, phys_blocks={}, cap_toks={}): +{:.2} GiB VRAM (total {:.2} GiB)",
            self.layer_start,
            self.layer_end,
            eff_batch,
            self.max_seq,
            if self.gdn_state_bf16 { "bf16" } else { "f32" },
            paged_kv.num_phys_blocks,
            paged_kv.num_phys_blocks * crate::blocks::KV_BLOCK_TOKENS,
            (lin_bytes + pkv_bytes + bt_bytes) as f64 / 1073741824.0,
            self.vram_allocated_bytes as f64 / 1073741824.0,
        );

        self.batch_layer_pools = pools;
        self.paged_kv = Some(paged_kv);
        self.batch_graph_table = Some(bt);
        self.sam_pool = crate::blocks::SamLookupPool::new(eff_batch, self.max_seq);
        if let Some(ref tail) = self.pp_tail {
            match tail.roundtrip(Q38PpCmd::BatchPrepare { req_max_batch: eff_batch })? {
                Q38PpResp::BatchPrepared(wcap) => {
                    eff_batch = eff_batch.min(wcap);
                    if let Some(ref mut bt) = self.batch_graph_table {
                        bt.max_batch = eff_batch;
                    }
                }
                _ => return Err(BackendError::Device("unexpected PP response to BatchPrepare".into())),
            }
        }
        if let Some(ref pool) = self.tp_pool {
            pool.broadcast_async(|| Q38TpCmd::BatchPrepare { req_max_batch: eff_batch })?;
            eff_batch = pool.wait_batch_prepared(eff_batch)?;
            if let Some(ref mut bt) = self.batch_graph_table {
                bt.max_batch = eff_batch;
            }
        }
        Ok(eff_batch)
    }

    pub fn batch_reset_slot(&mut self, sid: usize) -> Result<(), BackendError> {
        self.wait_aux_all()?;
        self.sam_pool.reset_slot(sid);
        if let Some(ref mut df) = self.dflash2 {
            df.reset_stream(sid);
        }
        if sid < self.solospec_carry.len() {
            self.solospec_carry[sid].reset();
        }
        if let Some(ref mut pkv) = self.paged_kv {
            pkv.free_slot(sid);
        }
        if let Some(ref mut bt) = self.batch_graph_table {
            if sid < bt.slot_pos.len() {
                bt.slot_pos[sid] = 0;
            }
        }
        let conv_stride = 3 * self.cfg.conv_dim() * 4;
        let gdn_elem_bytes = if self.gdn_state_bf16 { 2 } else { 4 };
        let gdn_stride = self.cfg.linear_num_value_heads * 128 * 128 * gdn_elem_bytes;
        for pool in &self.batch_layer_pools {
            if let BatchLayerPool::Linear { d_conv_base, d_gdn_base } = pool {
                self.nv.drv.memset_zero_async(
                    d_conv_base + (sid * conv_stride) as u64,
                    conv_stride,
                    self.stream,
                )?;
                self.nv.drv.memset_zero_async(
                    d_gdn_base + (sid * gdn_stride) as u64,
                    gdn_stride,
                    self.stream,
                )?;
            }
        }
        if let Some(ref tail) = self.pp_tail {
            let _ = tail.roundtrip(Q38PpCmd::BatchResetSlot { sid })?;
        }
        if let Some(ref pool) = self.tp_pool {
            pool.broadcast_async(|| Q38TpCmd::BatchResetSlot { sid })?;
            pool.wait_acks()?;
        }
        Ok(())
    }

    fn run_batch_body_full(
        &self,
        b: usize,
        compute_logits: bool,
        local_argmax_only: bool,
        in_preq: (bool, bool),
    ) -> Result<(bool, bool), BackendError> {
        self.nv.set_exec_phase(cocoon_nv::ExecPhase::Decode);
        let m_u32 = b as u32;
        let h_u32 = self.cfg.hidden_size as u32;
        let i_u32 = self.cfg.intermediate_size as u32;
        let eps = self.cfg.rms_norm_eps;
        let n_layers = self.layers.len();
        let bt = self
            .batch_graph_table
            .as_ref()
            .ok_or_else(|| BackendError::Shape("batch_prepare not called".into()))?;
        let pkv = self
            .paged_kv
            .as_ref()
            .ok_or_else(|| BackendError::Shape("paged_kv not initialized".into()))?;
        let d_slot_ids = bt.d_slot_ids();
        let d_pos_arr = bt.d_pos_arr();
        let max_blocks = pkv.max_blocks_per_slot as u32;
        let conv_dim = self.cfg.conv_dim() as u32;
        let v_dim = self.cfg.gdn_v_dim() as u32;
        let nk = self.cfg.linear_num_key_heads as u32;
        let nv_h = self.cfg.linear_num_value_heads as u32;
        let nq = self.cfg.num_attention_heads as u32;
        let nkv = self.cfg.num_key_value_heads as u32;
        let q_dim = self.cfg.q_dim() as u32;
        let kv_dim = self.cfg.kv_dim() as u32;
        let conv_stride = (3 * self.cfg.conv_dim() * 4) as u64;
        let gdn_stride = (self.cfg.linear_num_value_heads * 128 * 128 * if self.gdn_state_bf16 { 2 } else { 4 }) as u64;

        let mut preq = if self.is_first_stage {
            if self.d_embed_bf16 != 0 {
                self.nv.launch_q4_embed_gather_bf16_to_hc(
                    self.d_embed_bf16,
                    self.d_tok_ids,
                    self.d_h,
                    m_u32,
                    h_u32,
                    1,
                    self.cfg.vocab_size as u32,
                    self.stream,
                )?;
            }
            let (first_xn, first_xb) = self.layer_attn_x_targets(0, m_u32);
            self.launch_res_norm_preq(
                self.d_h,
                0,
                self.layers[0].input_layernorm,
                first_xn,
                first_xb,
                self.d_xn,
                m_u32,
                h_u32,
                eps,
                self.layer_attn_is_nvfp4(0),
            )?
        } else {
            in_preq
        };

        for l in 0..n_layers {
            if let Some(ref df) = self.dflash2 {
                df.capture_target_tap(&self.nv, self.layer_start + l, self.d_h, false, b, self.stream)?;
            }
            let next_norm = if l + 1 < n_layers {
                self.layers[l + 1].input_layernorm
            } else {
                self.final_norm
            };
            match (&self.layers[l].attn, &self.batch_layer_pools[l]) {
                (AttnWeights::Linear(lw), BatchLayerPool::Linear { d_conv_base, d_gdn_base }) => {
                    let ab_forked = self.ab_overlap_enabled(m_u32);
                    if ab_forked {
                        self.nv.drv.record_event_on_stream(self.ev_aux_fork, self.stream)?;
                        self.nv.drv.stream_wait_event(self.stream_aux, self.ev_aux_fork)?;
                        self.launch_smalln_ab_on_stream(
                            self.d_xn,
                            preq.1,
                            lw.in_proj_a,
                            self.d_a,
                            lw.in_proj_b,
                            self.d_b,
                            m_u32,
                            nv_h,
                            h_u32,
                            self.stream_aux,
                        )?;
                        self.nv.drv.record_event_on_stream(self.ev_aux_join, self.stream_aux)?;
                    }
                    DenseLinearBlock::forward_multi3_gpu_preq_ktree(
                        &self.nv,
                        self.d_xn,
                        lw.in_proj_qkv,
                        self.d_qkv,
                        conv_dim,
                        lw.in_proj_z,
                        self.d_z,
                        v_dim,
                        None,
                        m_u32,
                        h_u32,
                        preq.0,
                        self.ktree_h_chunks(),
                        self.d_tp_chunk_out,
                        self.tp_chunk_out_bytes,
                        self.stream,
                    )?;
                    if !ab_forked {
                        self.launch_smalln_ab(
                            self.d_xn,
                            preq.1,
                            lw.in_proj_a,
                            self.d_a,
                            lw.in_proj_b,
                            self.d_b,
                            m_u32,
                            nv_h,
                            h_u32,
                        )?;
                    }
                    self.nv.launch_q4_conv1d_silu_batched(
                        self.d_qkv,
                        *d_conv_base,
                        lw.conv1d_w,
                        self.d_qkv_conv,
                        d_slot_ids,
                        m_u32,
                        conv_dim,
                        conv_stride,
                        self.stream,
                    )?;
                    if ab_forked {
                        self.nv.drv.stream_wait_event(self.stream, self.ev_aux_join)?;
                    }
                    self.nv.launch_q38_gdn_step_batched_ex(
                        self.d_qkv_conv,
                        self.d_a,
                        self.d_b,
                        lw.a_log,
                        lw.dt_bias,
                        *d_gdn_base,
                        self.d_attn_tmp,
                        d_slot_ids,
                        m_u32,
                        nk,
                        nv_h,
                        gdn_stride,
                        self.gdn_state_bf16,
                        self.stream,
                    )?;
                    self.launch_gdn_norm_out(
                        self.d_attn_tmp,
                        self.d_z,
                        lw.norm_w,
                        lw.out_proj,
                        self.d_blk_out,
                        m_u32,
                        h_u32,
                        nv_h,
                        v_dim,
                        eps,
                    )?;
                }
                (AttnWeights::Full(fw), BatchLayerPool::PagedFull { full_idx }) => {
                    let d_k_pool = pkv.d_k_pools[*full_idx];
                    let d_v_pool = pkv.d_v_pools[*full_idx];
                    DenseLinearBlock::forward_multi3_gpu_preq_ktree(
                        &self.nv,
                        self.d_xn,
                        fw.q_proj,
                        self.d_qproj,
                        2 * q_dim,
                        fw.k_proj,
                        self.d_k_in,
                        kv_dim,
                        Some((fw.v_proj, self.d_v_in, kv_dim)),
                        m_u32,
                        h_u32,
                        preq.0,
                        self.ktree_h_chunks(),
                        self.d_tp_chunk_out,
                        self.tp_chunk_out_bytes,
                        self.stream,
                    )?;
                    self.nv.launch_q38_full_attn_prep_paged(
                        self.d_qproj,
                        self.d_k_in,
                        self.d_v_in,
                        fw.q_norm,
                        fw.k_norm,
                        self.d_rope_cos,
                        self.d_rope_sin,
                        self.d_q_split,
                        self.d_q_gate,
                        d_k_pool,
                        d_v_pool,
                        pkv.d_block_tables,
                        d_slot_ids,
                        d_pos_arr,
                        max_blocks,
                        m_u32,
                        nq,
                        nkv,
                        true,
                        eps,
                        self.stream,
                    )?;
                    self.nv.launch_blocks_gqa_paged_decode_splitk_tc(
                        self.d_q_split,
                        d_k_pool,
                        d_v_pool,
                        pkv.d_block_tables,
                        d_slot_ids,
                        d_pos_arr,
                        pkv.d_part_o,
                        pkv.d_part_ml,
                        max_blocks,
                        m_u32,
                        nq,
                        nkv,
                        PAGED_KV_NUM_SPLITS,
                        true,
                        self.stream,
                    )?;
                    let fused_o = if let DenseWeight::Fp8 { d_w, d_s } = fw.o_proj {
                        if self.nv.launch_q38_gqa_paged_reduce_quant(
                            pkv.d_part_o,
                            pkv.d_part_ml,
                            self.d_q_gate,
                            m_u32,
                            nq,
                            PAGED_KV_NUM_SPLITS,
                            self.stream,
                        )? {
                            self.nv.launch_q4_fp8_gemm_m8_accum_preq(
                                self.d_attn_out,
                                d_w,
                                d_s,
                                self.d_blk_out,
                                0,
                                m_u32,
                                h_u32,
                                q_dim,
                                true,
                                self.stream,
                            )?;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !fused_o {
                        self.nv.launch_q38_gqa_paged_reduce(
                            pkv.d_part_o,
                            pkv.d_part_ml,
                            self.d_q_gate,
                            self.d_attn_out,
                            m_u32,
                            nq,
                            PAGED_KV_NUM_SPLITS,
                            self.stream,
                        )?;
                        self.launch_dense_ktree(self.d_attn_out, fw.o_proj, self.d_blk_out, m_u32, h_u32, q_dim, self.ktree_row_chunks(q_dim))?;
                    }
                }
                _ => unreachable!("qwen38 batch pool layer type mismatch"),
            }
            self.tp_allreduce_blk(b, 2 * l)?;
            let mlp_nv4 = self.layer_mlp_is_nvfp4(l);
            let mlp_xn_opt = if self.layer_mlp_all_fp8(l) || (mlp_nv4 && self.nvfp4_fused_norm_active(m_u32)) {
                0
            } else {
                self.d_xn
            };
            let mlp_preq = self.launch_res_norm_preq(
                self.d_h,
                self.d_blk_out,
                self.layers[l].post_attention_layernorm,
                mlp_xn_opt,
                0,
                self.d_xn,
                m_u32,
                h_u32,
                eps,
                mlp_nv4,
            )?;
            self.launch_mlp_block_preq(
                self.d_xn,
                self.layers[l].gate_proj,
                self.layers[l].up_proj,
                self.layers[l].down_proj,
                self.d_blk_out,
                m_u32,
                i_u32,
                h_u32,
                mlp_preq.0,
            )?;
            self.tp_allreduce_blk(b, 2 * l + 1)?;
            let (next_xn, next_xb) = self.layer_attn_x_targets(l + 1, m_u32);
            preq = self.launch_res_norm_preq(
                self.d_h,
                self.d_blk_out,
                next_norm,
                next_xn,
                next_xb,
                self.d_xn,
                m_u32,
                h_u32,
                eps,
                self.layer_attn_is_nvfp4(l + 1),
            )?;
        }

        if compute_logits && self.is_last_stage {
            if local_argmax_only {
                self.launch_lm_head_and_local_argmax_preq(self.d_xn, m_u32, preq.0)?;
            } else {
                self.launch_lm_head_and_argmax_preq(self.d_xn, m_u32, 2 * n_layers, preq.0)?;
            }
        }
        Ok(preq)
    }

    pub fn batch_step(
        &mut self,
        sids: &[usize],
        tokens: &[u32],
        compute_logits: bool,
    ) -> Result<Vec<u32>, BackendError> {
        if self.pp_tail.is_some() {
            let sched = PpMicroBatchSchedule::plan(sids.len(), self.pp_topo.gpu_count());
            let n_mb = sched.micro_ranges.len();
            for (mi, &(s, e)) in sched.micro_ranges.iter().enumerate() {
                let out_preq = self.batch_step_exec_local(&sids[s..e], Some(&tokens[s..e]), false, (false, false))?;
                let bnd = self.download_boundary(e - s, out_preq)?;
                self.pp_tail
                    .as_ref()
                    .unwrap()
                    .tx_in
                    .send(Q38PpCmd::BatchStepMicro {
                        micro_idx: mi,
                        sids: sids[s..e].to_vec(),
                        compute_logits,
                        specs: Vec::new(),
                        step_idxs: Vec::new(),
                        want_sampled: false,
                        bnd,
                    })
                    .map_err(|_| BackendError::Device("qwen38 PP channel closed in batch_step".into()))?;
            }
            let mut parts: Vec<(usize, Vec<u32>)> = Vec::with_capacity(n_mb);
            for _ in 0..n_mb {
                let resp = self
                    .pp_tail
                    .as_ref()
                    .unwrap()
                    .rx_out
                    .recv()
                    .map_err(|_| BackendError::Device("qwen38 PP rx closed in batch_step".into()))??;
                match resp {
                    Q38PpResp::BatchStepMicroOut { micro_idx, greedy_ids, .. } => parts.push((micro_idx, greedy_ids)),
                    _ => return Err(BackendError::Device("unexpected PP response in batch_step".into())),
                }
            }
            if !compute_logits {
                return Ok(Vec::new());
            }
            parts.sort_by_key(|p| p.0);
            let mut out = Vec::with_capacity(sids.len());
            for (_, v) in parts {
                out.extend_from_slice(&v);
            }
            return Ok(out);
        }
        self.batch_step_exec(sids, tokens, compute_logits)?;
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
        self.wait_aux_all()?;
        if self.pp_tail.is_some() {
            let sched = PpMicroBatchSchedule::plan(sids.len(), self.pp_topo.gpu_count());
            let n_mb = sched.micro_ranges.len();
            for (mi, &(s, e)) in sched.micro_ranges.iter().enumerate() {
                let out_preq = self.batch_step_exec_local(&sids[s..e], Some(&tokens[s..e]), false, (false, false))?;
                let bnd = self.download_boundary(e - s, out_preq)?;
                self.pp_tail
                    .as_ref()
                    .unwrap()
                    .tx_in
                    .send(Q38PpCmd::BatchStepMicro {
                        micro_idx: mi,
                        sids: sids[s..e].to_vec(),
                        compute_logits: true,
                        specs: specs[s..e].to_vec(),
                        step_idxs: step_idxs[s..e].to_vec(),
                        want_sampled: true,
                        bnd,
                    })
                    .map_err(|_| BackendError::Device("qwen38 PP channel closed in batch_step_sampled".into()))?;
            }
            let mut parts: Vec<(usize, Vec<SampledToken>)> = Vec::with_capacity(n_mb);
            for _ in 0..n_mb {
                let resp = self
                    .pp_tail
                    .as_ref()
                    .unwrap()
                    .rx_out
                    .recv()
                    .map_err(|_| BackendError::Device("qwen38 PP rx closed in batch_step_sampled".into()))??;
                match resp {
                    Q38PpResp::BatchStepMicroOut { micro_idx, sampled, .. } => parts.push((micro_idx, sampled)),
                    _ => return Err(BackendError::Device("unexpected PP response in batch_step_sampled".into())),
                }
            }
            parts.sort_by_key(|p| p.0);
            let mut out = Vec::with_capacity(sids.len());
            for (_, v) in parts {
                out.extend(v);
            }
            return Ok(out);
        }
        if self.tp_pool.is_some() && !specs.iter().any(|s| s.needs_lse()) {
            {
                let pool = self.tp_pool.as_ref().unwrap();
                pool.arena.advance_epoch();
                pool.broadcast_async(|| Q38TpCmd::BatchStepExecGreedy {
                    sids: sids.to_vec(),
                    tokens: tokens.to_vec(),
                })?;
            }
            let _ = self.batch_step_exec_local_ex(sids, Some(tokens), true, true, (false, false))?;
            let mut best = self.download_argmax_val_idx(sids.len())?;
            let pool = self.tp_pool.as_ref().unwrap();
            for rx in &pool.rxs {
                match rx
                    .recv()
                    .map_err(|_| BackendError::Device("qwen38 TP worker greedy channel closed".into()))??
                {
                    Q38TpResp::LocalArgmax(rv) => {
                        for (bi, &(v, gid)) in rv.iter().enumerate() {
                            if v > best[bi].0 {
                                best[bi] = (v, gid);
                            }
                        }
                    }
                    _ => return Err(BackendError::Device("unexpected TP response to BatchStepExecGreedy".into())),
                }
            }
            return Ok(best.into_iter().map(|(_, id)| SampledToken::greedy_only(id)).collect());
        }
        self.batch_step_exec(sids, tokens, true)?;
        let out = self
            .sampler
            .as_mut()
            .ok_or_else(|| BackendError::Device("sampler missing on final stage".into()))?
            .sample_batch(
                &self.nv,
                self.stream,
                self.d_logits,
                self.d_am_vals,
                self.d_am_idxs,
                self.cfg.vocab_size,
                specs,
                step_idxs,
            )?;
        for (bi, tok) in out.iter().enumerate() {
            self.sam_pool.push_token(sids[bi], tok.token_id);
            if let Some(ref mut df) = self.dflash2 {
                df.record_context_token(sids[bi], tok.token_id);
            }
        }
        Ok(out)
    }

    pub fn batch_download_raw_logits(&self, rows: usize) -> Result<Vec<f32>, BackendError> {
        if rows == 0 {
            return Ok(Vec::new());
        }
        self.nv.drv.sync_stream(self.stream)?;
        let n = rows * self.cfg.vocab_size;
        let mut out = vec![0.0f32; n];
        self.nv.drv.download(self.d_logits, &mut out)?;
        Ok(out)
    }

    fn batch_step_exec(
        &mut self,
        sids: &[usize],
        tokens: &[u32],
        compute_logits: bool,
    ) -> Result<(), BackendError> {
        if let Some(ref pool) = self.tp_pool {
            pool.arena.advance_epoch();
            pool.broadcast_async(|| Q38TpCmd::BatchStepExec {
                sids: sids.to_vec(),
                tokens: tokens.to_vec(),
                compute_logits,
            })?;
        }
        let _ = self.batch_step_exec_local(sids, Some(tokens), compute_logits, (false, false))?;
        if let Some(ref pool) = self.tp_pool {
            if !compute_logits {
                self.nv.drv.sync_stream(self.stream)?;
            }
            pool.wait_acks()?;
        }
        Ok(())
    }

    fn batch_step_exec_local(
        &mut self,
        sids: &[usize],
        tokens_opt: Option<&[u32]>,
        compute_logits: bool,
        in_preq: (bool, bool),
    ) -> Result<(bool, bool), BackendError> {
        self.batch_step_exec_local_ex(sids, tokens_opt, compute_logits, false, in_preq)
    }

    fn batch_step_exec_local_ex(
        &mut self,
        sids: &[usize],
        tokens_opt: Option<&[u32]>,
        compute_logits: bool,
        local_argmax_only: bool,
        in_preq: (bool, bool),
    ) -> Result<(bool, bool), BackendError> {
        let b = sids.len();
        let cap = self.max_batch();
        if b == 0 || b > cap {
            return Err(BackendError::Shape(format!("qwen38 batch_step B={b} outside 1..={cap}")));
        }
        if let Some(tokens) = tokens_opt {
            if self.d_embed_bf16 != 0 {
                if let Some(ref mut hb) = self.h_ver_pinned {
                    let b_bytes = tokens.len() * 4;
                    if b_bytes <= 512 && hb.len() >= 512 {
                        let ptr = hb.as_mut_ptr();
                        unsafe {
                            std::ptr::copy_nonoverlapping(tokens.as_ptr(), ptr as *mut u32, tokens.len());
                            self.nv.drv.upload_async_raw(self.d_tok_ids, ptr as *const std::ffi::c_void, b_bytes, self.stream)?;
                        }
                    } else {
                        self.nv.drv.upload_into_stream(self.d_tok_ids, tokens, self.stream)?;
                    }
                } else {
                    self.nv.drv.upload_into_stream(self.d_tok_ids, tokens, self.stream)?;
                }
            } else {
                let h = self.cfg.hidden_size;
                let mut h_emb = vec![0.0f32; b * h];
                for (bi, &tok) in tokens.iter().enumerate() {
                    let base = (tok as usize).min(self.cfg.vocab_size - 1) * h;
                    let dst = &mut h_emb[bi * h..(bi + 1) * h];
                    for j in 0..h {
                        dst[j] = f32::from_bits((self.embed_tokens_bf16[base + j] as u32) << 16);
                    }
                }
                self.nv.drv.upload_into_stream(self.d_h, &h_emb, self.stream)?;
            }
        }

        // Ensure physical KV blocks exist for each active slot's next token before graph execution
        {
            let bt = self.batch_graph_table.as_mut().unwrap();
            let pkv = self.paged_kv.as_mut().unwrap();
            for &sid in sids {
                pkv.ensure_tokens(&self.nv, sid, bt.slot_pos[sid] + 1, self.stream)?;
            }
            bt.upload_step_meta(&self.nv, sids, self.stream)?;
        }

        let prof_env = {
            static P: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
            P.get_or_init(|| std::env::var("COCOON_DECODE_PROF").ok()).as_deref()
        };
        let run_prof_now = if compute_logits && prof_env == Some("kernels") {
            static SEEN_MASK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let bit = 1u64.wrapping_shl((b.min(64) - 1) as u32);
            (SEEN_MASK.fetch_or(bit, std::sync::atomic::Ordering::Relaxed) & bit) == 0
        } else {
            false
        };
        let graph_ok = self.use_graphs;
        let existing = if graph_ok {
            let bt = self.batch_graph_table.as_ref().unwrap();
            if compute_logits && local_argmax_only {
                bt.tp_greedy_graphs[b]
            } else if compute_logits {
                bt.decode_graphs[b]
            } else {
                bt.prefill_graphs[b]
            }
        } else {
            None
        };
        let out_preq = if run_prof_now {
            self.nv.drv.sync_stream(self.stream)?;
            self.nv.drv.trace_begin();
            let res = self.run_batch_body_full(b, compute_logits, local_argmax_only, in_preq);
            self.nv.drv.trace_end_and_report(self.stream, &format!("q38_decode_b{b}"))?;
            res?
        } else if let Some(exec) = existing {
            self.nv.drv.launch_graph(exec, self.stream)?;
            self.expected_boundary_preq(b as u32)
        } else if graph_ok {
            self.nv.drv.sync_stream(self.stream)?;
            self.nv.drv.begin_capture(self.stream)?;
            let cap_res = self.run_batch_body_full(b, compute_logits, local_argmax_only, in_preq);
            let graph = self.nv.drv.end_capture(self.stream)?;
            let preq = cap_res?;
            let exec = self.nv.drv.instantiate_graph(graph)?;
            self.nv.drv.destroy_graph(graph);
            let bt = self.batch_graph_table.as_mut().unwrap();
            if compute_logits && local_argmax_only {
                bt.tp_greedy_graphs[b] = Some(exec);
            } else if compute_logits {
                bt.decode_graphs[b] = Some(exec);
            } else {
                bt.prefill_graphs[b] = Some(exec);
            }
            self.nv.drv.launch_graph(exec, self.stream)?;
            preq
        } else {
            self.run_batch_body_full(b, compute_logits, local_argmax_only, in_preq)?
        };

        let old_pos: Vec<u32> = {
            let bt = self.batch_graph_table.as_mut().unwrap();
            let op: Vec<u32> = sids.iter().map(|&sid| bt.slot_pos[sid] as u32).collect();
            for &sid in sids {
                bt.slot_pos[sid] += 1;
            }
            op
        };
        if let Some(ref mut df) = self.dflash2 {
            if b <= df.max_b()
                && sids.iter().all(|&s| s < df.max_streams())
                && !(self.dflash2_governor_enabled && b > df.governor().max_batch())
            {
                let sids_u32: Vec<u32> = sids.iter().map(|&s| s as u32).collect();
                df.ingest_staged_taps(&self.nv, &sids_u32, &old_pos, None, self.stream)?;
            }
        }
        Ok(out_preq)
    }

    #[inline]
    pub fn batch_mtp_active(&self) -> bool {
        (self.dflash2.is_some() || self.solospec.is_some())
            && self.dflash2_verify_max_b > 0
            && self.tp_pool.is_none()
            && self.pp_tail.is_none()
    }

    #[inline]
    pub fn batch_spec_max_b(&self, _any_lse: bool) -> usize {
        if let Some(ref d) = self.dflash2 {
            d.max_b().min(self.dflash2_verify_max_b)
        } else if self.solospec.is_some() && self.dflash2_verify_max_b > 0 {
            1
        } else {
            0
        }
    }

    #[inline]
    pub fn batch_spec_max_k(&self) -> usize {
        if let Some(ref d) = self.dflash2 {
            d.block_size().saturating_sub(1)
        } else if let Some(ref ss) = self.solospec {
            ss.cfg.width.saturating_sub(1)
        } else {
            0
        }
    }

    pub fn spec_telemetry_json(&self) -> String {
        self.spec_telemetry.to_json(self.dflash2.as_ref(), self.mtp_steps)
    }

    pub fn reset_spec_telemetry(&mut self) {
        self.spec_telemetry.reset();
    }

    /// Time-major batched DFlash2 verify body (`M = b * (1 + k)`) for `Qwen3.8 / Sparkle-1.x`:
    /// 100% CUDA-Graph capturable per `(k, b)` with exact step-ring snapshots for linear layers
    /// (`dflash2_conv1d_silu_verify_k_f32` + `dflash2_gdn_verify_k_{f32,bf16s}`) and causal
    /// paged GQA (`launch_q38_full_attn_prep_paged` + `launch_blocks_gqa_paged_decode_splitk_tc`).
    fn run_batch_verify_body(&self, b: usize, k: usize) -> Result<(), BackendError> {
        self.nv.set_exec_phase(cocoon_nv::ExecPhase::Decode);
        let m = b * (1 + k);
        let m_u32 = m as u32;
        let h_u32 = self.cfg.hidden_size as u32;
        let i_u32 = self.cfg.intermediate_size as u32;
        let eps = self.cfg.rms_norm_eps;
        let n_layers = self.layers.len();
        let pkv = self
            .paged_kv
            .as_ref()
            .ok_or_else(|| BackendError::Shape("paged_kv not initialized".into()))?;
        let max_blocks = pkv.max_blocks_per_slot as u32;
        let conv_dim = self.cfg.conv_dim() as u32;
        let v_dim = self.cfg.gdn_v_dim() as u32;
        let nk = self.cfg.linear_num_key_heads as u32;
        let nv_h = self.cfg.linear_num_value_heads as u32;
        let nq = self.cfg.num_attention_heads as u32;
        let nkv = self.cfg.num_key_value_heads as u32;
        let q_dim = self.cfg.q_dim() as u32;
        let kv_dim = self.cfg.kv_dim() as u32;
        let conv_stride = (3 * self.cfg.conv_dim() * 4) as u64;
        let gdn_stride = (self.cfg.linear_num_value_heads * 128 * 128 * if self.gdn_state_bf16 { 2 } else { 4 }) as u64;

        if self.d_embed_bf16 != 0 {
            self.nv.launch_q4_embed_gather_bf16_to_hc(
                self.d_embed_bf16,
                self.d_tok_ids,
                self.d_h,
                m_u32,
                h_u32,
                1,
                self.cfg.vocab_size as u32,
                self.stream,
            )?;
        }
        let (first_xn, first_xb) = self.layer_attn_x_targets(0, m_u32);
        let mut preq = self.launch_res_norm_preq(
            self.d_h,
            0,
            self.layers[0].input_layernorm,
            first_xn,
            first_xb,
            self.d_xn,
            m_u32,
            h_u32,
            eps,
            self.layer_attn_is_nvfp4(0),
        )?;

        for l in 0..n_layers {
            if let Some(ref df) = self.dflash2 {
                let cap_keep = m.min(df.max_tap_rows()).min(df.sliding_window());
                let cap_drop = m - cap_keep;
                let src = self.d_h + ((cap_drop * self.cfg.hidden_size * 4) as u64);
                df.capture_target_tap(&self.nv, self.layer_start + l, src, false, cap_keep, self.stream)?;
            }
            let next_norm = if l + 1 < n_layers {
                self.layers[l + 1].input_layernorm
            } else {
                self.final_norm
            };
            match (&self.layers[l].attn, &self.batch_layer_pools[l]) {
                (AttnWeights::Linear(lw), BatchLayerPool::Linear { d_conv_base, d_gdn_base }) => {
                    let ab_forked = self.ab_overlap_enabled(m_u32);
                    if ab_forked {
                        self.nv.drv.record_event_on_stream(self.ev_aux_fork, self.stream)?;
                        self.nv.drv.stream_wait_event(self.stream_aux, self.ev_aux_fork)?;
                        self.launch_smalln_ab_on_stream(
                            self.d_xn,
                            preq.1,
                            lw.in_proj_a,
                            self.d_a,
                            lw.in_proj_b,
                            self.d_b,
                            m_u32,
                            nv_h,
                            h_u32,
                            self.stream_aux,
                        )?;
                        self.nv.drv.record_event_on_stream(self.ev_aux_join, self.stream_aux)?;
                    }
                    DenseLinearBlock::forward_multi3_gpu_preq_ktree(
                        &self.nv,
                        self.d_xn,
                        lw.in_proj_qkv,
                        self.d_qkv,
                        conv_dim,
                        lw.in_proj_z,
                        self.d_z,
                        v_dim,
                        None,
                        m_u32,
                        h_u32,
                        preq.0,
                        self.ktree_h_chunks(),
                        self.d_tp_chunk_out,
                        self.tp_chunk_out_bytes,
                        self.stream,
                    )?;
                    if !ab_forked {
                        self.launch_smalln_ab(
                            self.d_xn,
                            preq.1,
                            lw.in_proj_a,
                            self.d_a,
                            lw.in_proj_b,
                            self.d_b,
                            m_u32,
                            nv_h,
                            h_u32,
                        )?;
                    }
                    if self.dflash2_verify_use_s0 {
                        if k > 1 {
                            let save_rows = (k - 1) * b;
                            let cd_usize = self.cfg.conv_dim();
                            self.nv.drv.copy_dtod_async(
                                self.d_ver_save_qkv[l],
                                self.d_qkv + (b * cd_usize * 4) as u64,
                                save_rows * cd_usize * 4,
                                self.stream,
                            )?;
                        }
                        self.nv.launch_sm120_dflash2_conv1d_silu_verify_k_s0_f32(
                            self.d_qkv,
                            *d_conv_base,
                            self.d_ver_conv_snaps[l],
                            lw.conv1d_w,
                            self.d_qkv_conv,
                            self.d_ver_slot_sids,
                            conv_dim,
                            b as u32,
                            self.dflash2_verify_max_b as u32,
                            k as u32,
                            conv_stride,
                            self.stream,
                        )?;
                        if ab_forked {
                            self.nv.drv.stream_wait_event(self.stream, self.ev_aux_join)?;
                        }
                        if k > 1 {
                            let save_rows = (k - 1) * b;
                            let nv_usize = self.cfg.linear_num_value_heads;
                            self.nv.drv.copy_dtod_async(
                                self.d_ver_save_a[l],
                                self.d_a + (b * nv_usize * 4) as u64,
                                save_rows * nv_usize * 4,
                                self.stream,
                            )?;
                            self.nv.drv.copy_dtod_async(
                                self.d_ver_save_b[l],
                                self.d_b + (b * nv_usize * 4) as u64,
                                save_rows * nv_usize * 4,
                                self.stream,
                            )?;
                        }
                        self.nv.launch_sm120_dflash2_gdn_verify_k_s0(
                            self.d_qkv_conv,
                            self.d_a,
                            self.d_b,
                            lw.a_log,
                            lw.dt_bias,
                            *d_gdn_base,
                            self.d_ver_gdn_snaps[l],
                            self.d_attn_tmp,
                            self.d_ver_slot_sids,
                            nk,
                            nv_h,
                            gdn_stride,
                            b as u32,
                            self.dflash2_verify_max_b as u32,
                            k as u32,
                            self.gdn_state_bf16,
                            self.stream,
                        )?;
                    } else {
                        self.nv.launch_dflash2_conv1d_silu_verify_k_f32(
                            self.d_qkv,
                            *d_conv_base,
                            self.d_ver_conv_snaps[l],
                            lw.conv1d_w,
                            self.d_qkv_conv,
                            self.d_ver_slot_sids,
                            conv_dim,
                            b as u32,
                            self.dflash2_verify_max_b as u32,
                            k as u32,
                            conv_stride,
                            self.stream,
                        )?;
                        if ab_forked {
                            self.nv.drv.stream_wait_event(self.stream, self.ev_aux_join)?;
                        }
                        if self.gdn_state_bf16 {
                            self.nv.launch_dflash2_gdn_verify_k_bf16s(
                                self.d_qkv_conv,
                                self.d_a,
                                self.d_b,
                                lw.a_log,
                                lw.dt_bias,
                                *d_gdn_base,
                                self.d_ver_gdn_snaps[l],
                                self.d_attn_tmp,
                                self.d_ver_slot_sids,
                                nk,
                                nv_h,
                                gdn_stride,
                                b as u32,
                                self.dflash2_verify_max_b as u32,
                                k as u32,
                                self.stream,
                            )?;
                        } else {
                            self.nv.launch_dflash2_gdn_verify_k_f32(
                                self.d_qkv_conv,
                                self.d_a,
                                self.d_b,
                                lw.a_log,
                                lw.dt_bias,
                                *d_gdn_base,
                                self.d_ver_gdn_snaps[l],
                                self.d_attn_tmp,
                                self.d_ver_slot_sids,
                                nk,
                                nv_h,
                                gdn_stride,
                                b as u32,
                                self.dflash2_verify_max_b as u32,
                                k as u32,
                                self.stream,
                            )?;
                        }
                    }
                    self.launch_gdn_norm_out(
                        self.d_attn_tmp,
                        self.d_z,
                        lw.norm_w,
                        lw.out_proj,
                        self.d_blk_out,
                        m_u32,
                        h_u32,
                        nv_h,
                        v_dim,
                        eps,
                    )?;
                }
                (AttnWeights::Full(fw), BatchLayerPool::PagedFull { full_idx }) => {
                    let d_k_pool = pkv.d_k_pools[*full_idx];
                    let d_v_pool = pkv.d_v_pools[*full_idx];
                    DenseLinearBlock::forward_multi3_gpu_preq_ktree(
                        &self.nv,
                        self.d_xn,
                        fw.q_proj,
                        self.d_qproj,
                        2 * q_dim,
                        fw.k_proj,
                        self.d_k_in,
                        kv_dim,
                        Some((fw.v_proj, self.d_v_in, kv_dim)),
                        m_u32,
                        h_u32,
                        preq.0,
                        self.ktree_h_chunks(),
                        self.d_tp_chunk_out,
                        self.tp_chunk_out_bytes,
                        self.stream,
                    )?;
                    self.nv.launch_q38_full_attn_prep_paged(
                        self.d_qproj,
                        self.d_k_in,
                        self.d_v_in,
                        fw.q_norm,
                        fw.k_norm,
                        self.d_rope_cos,
                        self.d_rope_sin,
                        self.d_q_split,
                        self.d_q_gate,
                        d_k_pool,
                        d_v_pool,
                        pkv.d_block_tables,
                        self.d_ver_sids,
                        self.d_ver_pos,
                        max_blocks,
                        m_u32,
                        nq,
                        nkv,
                        true,
                        eps,
                        self.stream,
                    )?;
                    self.nv.launch_blocks_gqa_paged_decode_splitk_tc(
                        self.d_q_split,
                        d_k_pool,
                        d_v_pool,
                        pkv.d_block_tables,
                        self.d_ver_sids,
                        self.d_ver_pos,
                        self.d_ver_part_o,
                        self.d_ver_part_ml,
                        max_blocks,
                        m_u32,
                        nq,
                        nkv,
                        PAGED_KV_NUM_SPLITS,
                        true,
                        self.stream,
                    )?;
                    let fused_o = if let DenseWeight::Fp8 { d_w, d_s } = fw.o_proj {
                        if self.nv.launch_q38_gqa_paged_reduce_quant(
                            self.d_ver_part_o,
                            self.d_ver_part_ml,
                            self.d_q_gate,
                            m_u32,
                            nq,
                            PAGED_KV_NUM_SPLITS,
                            self.stream,
                        )? {
                            self.nv.launch_q4_fp8_gemm_m8_accum_preq(
                                self.d_attn_out,
                                d_w,
                                d_s,
                                self.d_blk_out,
                                0,
                                m_u32,
                                h_u32,
                                q_dim,
                                true,
                                self.stream,
                            )?;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !fused_o {
                        self.nv.launch_q38_gqa_paged_reduce(
                            self.d_ver_part_o,
                            self.d_ver_part_ml,
                            self.d_q_gate,
                            self.d_attn_out,
                            m_u32,
                            nq,
                            PAGED_KV_NUM_SPLITS,
                            self.stream,
                        )?;
                        self.launch_dense_ktree(self.d_attn_out, fw.o_proj, self.d_blk_out, m_u32, h_u32, q_dim, self.ktree_row_chunks(q_dim))?;
                    }
                }
                _ => unreachable!("qwen38 batch pool layer type mismatch"),
            }
            let mlp_nv4 = self.layer_mlp_is_nvfp4(l);
            let mlp_xn_opt = if self.layer_mlp_all_fp8(l) || (mlp_nv4 && self.nvfp4_fused_norm_active(m_u32)) {
                0
            } else {
                self.d_xn
            };
            let mlp_preq = self.launch_res_norm_preq(
                self.d_h,
                self.d_blk_out,
                self.layers[l].post_attention_layernorm,
                mlp_xn_opt,
                0,
                self.d_xn,
                m_u32,
                h_u32,
                eps,
                mlp_nv4,
            )?;
            self.launch_mlp_block_preq(
                self.d_xn,
                self.layers[l].gate_proj,
                self.layers[l].up_proj,
                self.layers[l].down_proj,
                self.d_blk_out,
                m_u32,
                i_u32,
                h_u32,
                mlp_preq.0,
            )?;
            let (next_xn, next_xb) = self.layer_attn_x_targets(l + 1, m_u32);
            preq = self.launch_res_norm_preq(
                self.d_h,
                self.d_blk_out,
                next_norm,
                next_xn,
                next_xb,
                self.d_xn,
                m_u32,
                h_u32,
                eps,
                self.layer_attn_is_nvfp4(l + 1),
            )?;
        }
        self.launch_lm_head_and_argmax_preq(self.d_xn, m_u32, 2 * n_layers, preq.0)?;
        Ok(())
    }

    /// Amendment 10 SS-2: SoloSpec two-pass bidirectional draft body (`b = 1`, `m = width`).
    /// Runs frozen target weights with rank-128 LoRA deltas ON (`o_proj` + `out_proj`), causal-to-prefix +
    /// bidirectional-within-block Full Attention (via `d_solospec_pos_bidir`), and `s0` GDN/conv snapshot
    /// so the caller restores `s0` cleanly before causal verification with LoRA OFF (0-ULP bit-exact!).
    fn run_solospec_draft_body(&self, width: usize, gather_from_tok_ids: bool) -> Result<(), BackendError> {
        let ss = self.solospec.as_ref().ok_or_else(|| BackendError::Unavailable("solospec not loaded".into()))?;
        let m_u32 = width as u32;
        let k_ver = (width - 1) as u32;
        let h_u32 = self.cfg.hidden_size as u32;
        let i_u32 = self.cfg.intermediate_size as u32;
        let eps = self.cfg.rms_norm_eps;
        let n_layers = self.layers.len();
        let pkv = self.paged_kv.as_ref().ok_or_else(|| BackendError::Device("paged_kv not initialized".into()))?;
        let max_blocks = pkv.max_blocks_per_slot as u32;
        let conv_dim = self.cfg.conv_dim() as u32;
        let v_dim = self.cfg.gdn_v_dim() as u32;
        let nk = self.cfg.linear_num_key_heads as u32;
        let nv_h = self.cfg.linear_num_value_heads as u32;
        let nq = self.cfg.num_attention_heads as u32;
        let nkv = self.cfg.num_key_value_heads as u32;
        let q_dim = self.cfg.q_dim() as u32;
        let kv_dim = self.cfg.kv_dim() as u32;
        let conv_stride = (3 * self.cfg.conv_dim() * 4) as u64;
        let gdn_stride = (self.cfg.linear_num_value_heads * 128 * 128 * if self.gdn_state_bf16 { 2 } else { 4 }) as u64;

        if gather_from_tok_ids && self.d_embed_bf16 != 0 {
            self.nv.launch_q4_embed_gather_bf16_to_hc(
                self.d_embed_bf16,
                self.d_tok_ids,
                self.d_h,
                m_u32,
                h_u32,
                1,
                self.cfg.vocab_size as u32,
                self.stream,
            )?;
        }
        let (first_xn, first_xb) = self.layer_attn_x_targets(0, m_u32);
        let mut preq = self.launch_res_norm_preq(
            self.d_h,
            0,
            self.layers[0].input_layernorm,
            first_xn,
            first_xb,
            self.d_xn,
            m_u32,
            h_u32,
            eps,
            self.layer_attn_is_nvfp4(0),
        )?;
        for l in 0..n_layers {
            let next_norm = if l + 1 < n_layers {
                self.layers[l + 1].input_layernorm
            } else {
                self.final_norm
            };
            match (&self.layers[l].attn, &self.batch_layer_pools[l]) {
                (AttnWeights::Linear(lw), BatchLayerPool::Linear { d_conv_base, d_gdn_base }) => {
                    let ab_forked = self.ab_overlap_enabled(m_u32);
                    if ab_forked {
                        self.nv.drv.record_event_on_stream(self.ev_aux_fork, self.stream)?;
                        self.nv.drv.stream_wait_event(self.stream_aux, self.ev_aux_fork)?;
                        self.launch_smalln_ab_on_stream(
                            self.d_xn,
                            preq.1,
                            lw.in_proj_a,
                            self.d_a,
                            lw.in_proj_b,
                            self.d_b,
                            m_u32,
                            nv_h,
                            h_u32,
                            self.stream_aux,
                        )?;
                        self.nv.drv.record_event_on_stream(self.ev_aux_join, self.stream_aux)?;
                    }
                    DenseLinearBlock::forward_multi3_gpu_preq_ktree(
                        &self.nv,
                        self.d_xn,
                        lw.in_proj_qkv,
                        self.d_qkv,
                        conv_dim,
                        lw.in_proj_z,
                        self.d_z,
                        v_dim,
                        None,
                        m_u32,
                        h_u32,
                        preq.0,
                        self.ktree_h_chunks(),
                        self.d_tp_chunk_out,
                        self.tp_chunk_out_bytes,
                        self.stream,
                    )?;
                    if !ab_forked {
                        self.launch_smalln_ab(
                            self.d_xn,
                            preq.1,
                            lw.in_proj_a,
                            self.d_a,
                            lw.in_proj_b,
                            self.d_b,
                            m_u32,
                            nv_h,
                            h_u32,
                        )?;
                    }
                    self.nv.launch_sm120_dflash2_conv1d_silu_verify_k_s0_f32(
                        self.d_qkv,
                        *d_conv_base,
                        self.d_ver_conv_snaps[l],
                        lw.conv1d_w,
                        self.d_qkv_conv,
                        self.d_ver_slot_sids,
                        conv_dim,
                        1,
                        self.dflash2_verify_max_b as u32,
                        k_ver,
                        conv_stride,
                        self.stream,
                    )?;
                    if ab_forked {
                        self.nv.drv.stream_wait_event(self.stream, self.ev_aux_join)?;
                    }
                    self.nv.launch_sm120_dflash2_gdn_verify_k_s0(
                        self.d_qkv_conv,
                        self.d_a,
                        self.d_b,
                        lw.a_log,
                        lw.dt_bias,
                        *d_gdn_base,
                        self.d_ver_gdn_snaps[l],
                        self.d_attn_tmp,
                        self.d_ver_slot_sids,
                        nk,
                        nv_h,
                        gdn_stride,
                        1,
                        self.dflash2_verify_max_b as u32,
                        k_ver,
                        self.gdn_state_bf16,
                        self.stream,
                    )?;
                    self.nv.launch_q38_rmsnorm_gated_silu(
                        self.d_attn_tmp,
                        self.d_z,
                        lw.norm_w,
                        self.d_attn_out,
                        m_u32 * nv_h,
                        eps,
                        self.stream,
                    )?;
                    self.launch_dense_ktree(self.d_attn_out, lw.out_proj, self.d_blk_out, m_u32, h_u32, v_dim, self.ktree_row_chunks(v_dim))?;
                    ss.apply_layer_lora_delta(&self.nv, self.layer_start + l, self.d_attn_out, self.d_blk_out, m_u32, self.stream)?;
                }
                (AttnWeights::Full(fw), BatchLayerPool::PagedFull { full_idx }) => {
                    let d_k_pool = pkv.d_k_pools[*full_idx];
                    let d_v_pool = pkv.d_v_pools[*full_idx];
                    DenseLinearBlock::forward_multi3_gpu_preq_ktree(
                        &self.nv,
                        self.d_xn,
                        fw.q_proj,
                        self.d_qproj,
                        2 * q_dim,
                        fw.k_proj,
                        self.d_k_in,
                        kv_dim,
                        Some((fw.v_proj, self.d_v_in, kv_dim)),
                        m_u32,
                        h_u32,
                        preq.0,
                        self.ktree_h_chunks(),
                        self.d_tp_chunk_out,
                        self.tp_chunk_out_bytes,
                        self.stream,
                    )?;
                    self.nv.launch_q38_full_attn_prep_paged(
                        self.d_qproj,
                        self.d_k_in,
                        self.d_v_in,
                        fw.q_norm,
                        fw.k_norm,
                        self.d_rope_cos,
                        self.d_rope_sin,
                        self.d_q_split,
                        self.d_q_gate,
                        d_k_pool,
                        d_v_pool,
                        pkv.d_block_tables,
                        self.d_ver_sids,
                        self.d_ver_pos,
                        max_blocks,
                        m_u32,
                        nq,
                        nkv,
                        true,
                        eps,
                        self.stream,
                    )?;
                    // Causal to prefix [0..base_pos), bidirectional across block [base_pos..base_pos+width)
                    self.nv.launch_blocks_gqa_paged_decode_splitk_tc(
                        self.d_q_split,
                        d_k_pool,
                        d_v_pool,
                        pkv.d_block_tables,
                        self.d_ver_sids,
                        self.d_solospec_pos_bidir,
                        self.d_ver_part_o,
                        self.d_ver_part_ml,
                        max_blocks,
                        m_u32,
                        nq,
                        nkv,
                        PAGED_KV_NUM_SPLITS,
                        true,
                        self.stream,
                    )?;
                    self.nv.launch_q38_gqa_paged_reduce(
                        self.d_ver_part_o,
                        self.d_ver_part_ml,
                        self.d_q_gate,
                        self.d_attn_out,
                        m_u32,
                        nq,
                        PAGED_KV_NUM_SPLITS,
                        self.stream,
                    )?;
                    self.launch_dense_ktree(self.d_attn_out, fw.o_proj, self.d_blk_out, m_u32, h_u32, q_dim, self.ktree_row_chunks(q_dim))?;
                    ss.apply_layer_lora_delta(&self.nv, self.layer_start + l, self.d_attn_out, self.d_blk_out, m_u32, self.stream)?;
                }
                _ => unreachable!("qwen38 batch pool layer type mismatch"),
            }
            let mlp_nv4 = self.layer_mlp_is_nvfp4(l);
            let mlp_xn_opt = if self.layer_mlp_all_fp8(l) || (mlp_nv4 && self.nvfp4_fused_norm_active(m_u32)) {
                0
            } else {
                self.d_xn
            };
            let mlp_preq = self.launch_res_norm_preq(
                self.d_h,
                self.d_blk_out,
                self.layers[l].post_attention_layernorm,
                mlp_xn_opt,
                0,
                self.d_xn,
                m_u32,
                h_u32,
                eps,
                mlp_nv4,
            )?;
            self.launch_mlp_block_preq(
                self.d_xn,
                self.layers[l].gate_proj,
                self.layers[l].up_proj,
                self.layers[l].down_proj,
                self.d_blk_out,
                m_u32,
                i_u32,
                h_u32,
                mlp_preq.0,
            )?;
            let (next_xn, next_xb) = self.layer_attn_x_targets(l + 1, m_u32);
            preq = self.launch_res_norm_preq(
                self.d_h,
                self.d_blk_out,
                next_norm,
                next_xn,
                next_xb,
                self.d_xn,
                m_u32,
                h_u32,
                eps,
                self.layer_attn_is_nvfp4(l + 1),
            )?;
        }
        self.launch_lm_head_and_argmax_preq(self.d_xn, m_u32, 2 * n_layers, preq.0)?;
        Ok(())
    }

    fn batch_step_sampled_solospec(
        &mut self,
        sid: usize,
        anchor_tok: u32,
        spec: SampleSpec,
        step_idx: u64,
        rem_budget: usize,
    ) -> Result<(Vec<Vec<SampledToken>>, u64, u64), BackendError> {
        self.wait_rb_done()?;
        let base_pos = self.batch_graph_table.as_ref().unwrap().slot_pos[sid];
        let row_cap = self.logits_max_batch.min(self.prefill_chunk);
        let cfg_width = self.solospec.as_ref().unwrap().cfg.width;
        let mask_tok = self.solospec.as_ref().unwrap().cfg.mask_token_id;
        let eff_width = if base_pos >= 65_536 {
            cfg_width.min(16)
        } else {
            cfg_width
        }
        .min(row_cap)
        .min(self.verify_graphs.len() + 1);
        if eff_width < 2 || !self.dflash2_verify_use_s0 {
            let one = self.batch_step_sampled(&[sid], &[anchor_tok], &[spec], &[step_idx])?;
            return Ok((one.into_iter().map(|t| vec![t]).collect(), 0, 0));
        }
        let k = eff_width - 1;
        self.nv.set_exec_phase(cocoon_nv::ExecPhase::Decode);
        self.paged_kv
            .as_mut()
            .unwrap()
            .ensure_tokens(&self.nv, sid, base_pos + eff_width, self.stream)?;

        let use_carry = std::env::var("COCOON_SOLOSPEC_CARRY").ok().as_deref() == Some("1")
            && sid < self.solospec_carry.len()
            && !self.embed_tokens_bf16.is_empty();
        let all_sids = vec![sid as u32; eff_width];
        let all_pos: Vec<u32> = (0..eff_width).map(|s| (base_pos + s) as u32).collect();
        let bidir_pos = vec![(base_pos + eff_width - 1) as u32; eff_width];
        self.nv.drv.upload_into_stream(self.d_ver_sids, &all_sids, self.stream)?;
        self.nv.drv.upload_into_stream(self.d_ver_pos, &all_pos, self.stream)?;
        self.nv.drv.upload_into_stream(self.d_solospec_pos_bidir, &bidir_pos, self.stream)?;
        self.nv.drv.upload_into_stream(self.d_ver_slot_sids, &[sid as u32], self.stream)?;

        let t_draft0 = Instant::now();
        let gather_gpu = !use_carry && self.d_embed_bf16 != 0;
        if use_carry {
            self.solospec_carry[sid].ids[0][0] = anchor_tok;
            self.solospec_carry[sid].wts[0] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            let h = self.cfg.hidden_size;
            self.solospec_carry[sid].build_mixed_embeddings_f32(
                &self.embed_tokens_bf16,
                h,
                &mut self.solospec_embed_scratch,
            );
            self.nv.drv.upload_into_stream(self.d_h, &self.solospec_embed_scratch[..eff_width * h], self.stream)?;
        } else {
            let mut draft_in = vec![mask_tok; eff_width];
            draft_in[0] = anchor_tok;
            if gather_gpu {
                self.nv.drv.upload_into_stream(self.d_tok_ids, &draft_in, self.stream)?;
            } else {
                self.upload_embeddings_to_h(&draft_in)?;
            }
        }
        if self.use_graphs && !use_carry && eff_width < self.solospec_draft_graphs.len() {
            if self.solospec_draft_graphs[eff_width].is_none() {
                self.nv.drv.sync_stream(self.stream)?;
                self.nv.drv.begin_capture(self.stream)?;
                let cap_res = self.run_solospec_draft_body(eff_width, gather_gpu);
                let graph = self.nv.drv.end_capture(self.stream)?;
                cap_res?;
                let exec = self.nv.drv.instantiate_graph(graph)?;
                self.nv.drv.destroy_graph(graph);
                self.solospec_draft_graphs[eff_width] = Some(exec);
            }
            self.nv.drv.launch_graph(self.solospec_draft_graphs[eff_width].unwrap(), self.stream)?;
        } else {
            self.run_solospec_draft_body(eff_width, gather_gpu)?;
        }
        self.nv.drv.sync_stream(self.stream)?;
        let mut draft_am = vec![0u32; eff_width];
        self.nv.drv.download(self.d_am_idxs, &mut draft_am)?;
        self.spec_telemetry.host_syncs_total += 1;
        self.spec_telemetry.draft_ms_total += t_draft0.elapsed().as_secs_f64() * 1000.0;

        // Restore GDN/conv s0 snapshot before exact causal verify (LoRA OFF -> 0-ULP bit-identical!)
        self.rollback_linear_verify_state(&[sid], &[0], k)?;

        let draft_matrix: Vec<Vec<u32>> = (0..k).map(|s| vec![draft_am[s]]).collect();
        let mut verify_toks = Vec::with_capacity(eff_width);
        verify_toks.push(anchor_tok);
        for s in 0..k {
            verify_toks.push(draft_am[s]);
        }
        let all_specs = vec![spec; eff_width];
        let all_steps: Vec<u64> = (0..eff_width).map(|s| step_idx + (s as u64)).collect();
        if self.d_embed_bf16 != 0 {
            self.nv.drv.upload_into_stream(self.d_tok_ids, &verify_toks, self.stream)?;
        } else {
            self.upload_embeddings_to_h(&verify_toks)?;
        }

        let t_verify0 = Instant::now();
        if self.use_graphs && k >= 1 && k <= self.verify_graphs.len() && 1 < self.verify_graphs[k - 1].len() {
            if self.verify_graphs[k - 1][1].is_none() {
                self.nv.drv.sync_stream(self.stream)?;
                self.nv.drv.begin_capture(self.stream)?;
                let cap_res = self.run_batch_verify_body(1, k);
                let graph = self.nv.drv.end_capture(self.stream)?;
                cap_res?;
                let exec = self.nv.drv.instantiate_graph(graph)?;
                self.nv.drv.destroy_graph(graph);
                self.verify_graphs[k - 1][1] = Some(exec);
            }
            self.nv.drv.launch_graph(self.verify_graphs[k - 1][1].unwrap(), self.stream)?;
        } else {
            self.run_batch_verify_body(1, k)?;
        }

        let eos = self.cfg.eos_token_id;
        let pad_eos = self.cfg.pad_eos_token_id;
        let verified = self
            .sampler
            .as_mut()
            .ok_or_else(|| BackendError::Device("sampler missing on final stage".into()))?
            .sample_batch_verify(
                &self.nv,
                self.stream,
                self.d_logits,
                self.d_am_vals,
                self.d_am_idxs,
                self.cfg.vocab_size,
                &all_specs,
                &all_steps,
                1,
                k,
                &draft_matrix,
                &[rem_budget],
                eos,
                pad_eos,
            )?;
        self.spec_telemetry.host_syncs_total += 1;
        let verify_ms = t_verify0.elapsed().as_secs_f64() * 1000.0;
        self.spec_telemetry.verify_gpu_ms_total += verify_ms;

        let bud = rem_budget.max(1);
        let mut nm = 0usize;
        let mut toks_out: Vec<SampledToken> = Vec::with_capacity(eff_width);
        let mut stopped = false;
        for s in 0..k {
            let vtok = verified[s].clone();
            if vtok.token_id == draft_am[s] {
                let tid = vtok.token_id;
                toks_out.push(vtok);
                nm += 1;
                if tid == eos || tid == pad_eos || toks_out.len() >= bud {
                    stopped = true;
                    break;
                }
            } else {
                toks_out.push(vtok);
                stopped = true;
                break;
            }
        }
        if !stopped && nm == k && toks_out.len() < bud {
            toks_out.push(verified[k].clone());
        }
        let commit_s = nm.min(k);
        if let Some(ref mut bt) = self.batch_graph_table {
            bt.slot_pos[sid] = base_pos + 1 + commit_s;
        }
        for tok in &toks_out {
            self.sam_pool.push_token(sid, tok.token_id);
        }
        if commit_s < k {
            let t_rb0 = Instant::now();
            self.rollback_linear_verify_state(&[sid], &[commit_s], k)?;
            self.spec_telemetry.rollback_replay_ms_total += t_rb0.elapsed().as_secs_f64() * 1000.0;
        }
        if use_carry {
            if let Some(last_tok) = toks_out.last() {
                if commit_s + 2 < eff_width {
                    let v = self.cfg.vocab_size;
                    let mut host_logits = vec![0.0f32; eff_width * v];
                    self.nv.drv.download(self.d_logits, &mut host_logits)?;
                    self.solospec_carry[sid].update_from_verifier_tail(last_tok.token_id, commit_s, &host_logits, v);
                } else {
                    self.solospec_carry[sid].reset();
                }
            }
        }
        self.spec_telemetry.spec_cycles_total += 1;
        self.spec_telemetry.spec_steps_total += 1;
        self.spec_telemetry.drafted_total += k as u64;
        self.spec_telemetry.accepted_total += nm as u64;
        self.spec_telemetry.emitted_spec_tokens += toks_out.len() as u64;
        Ok((vec![toks_out], k as u64, nm as u64))
    }

    /// Lossless batched DFlash2 speculative decode for `Qwen3.8 / Sparkle-1.x` (Amendment 2 B2/B3).
    /// Returns `(per_slot_tokens, total_drafted, total_accepted)`.
    pub fn batch_step_sampled_mtp(
        &mut self,
        sids: &[usize],
        tokens: &[u32],
        specs: &[SampleSpec],
        step_idxs: &[u64],
        rem_budgets: &[usize],
    ) -> Result<(Vec<Vec<SampledToken>>, u64, u64), BackendError> {
        self.wait_df_ingest()?;
        let b = sids.len();
        if b == 0 {
            return Ok((Vec::new(), 0, 0));
        }
        self.spec_telemetry.steps_total += 1;
        if b == 1 && self.solospec.is_some() && self.dflash2.is_none() && self.dflash2_verify_max_b >= 1 {
            let bud = rem_budgets.first().copied().unwrap_or(32).max(1);
            return self.batch_step_sampled_solospec(sids[0], tokens[0], specs[0], step_idxs[0], bud);
        }
        let t_gov0 = Instant::now();
        let row_cap = self.logits_max_batch.min(self.prefill_chunk);
        let max_k_cap = (row_cap / b).saturating_sub(1);
        let df_max_s = self.dflash2.as_ref().map(|d| d.max_streams()).unwrap_or(0);
        let eligible = self.dflash2.is_some()
            && self.tp_pool.is_none()
            && self.pp_tail.is_none()
            && b <= self.dflash2_verify_max_b
            && max_k_cap >= 1
            && sids.iter().all(|&sid| sid < df_max_s && self.batch_slot_pos(sid) >= 1);
        let df_max_b = self.dflash2.as_ref().map(|d| d.governor().max_batch()).unwrap_or(0);
        let max_sam_k = if self.dflash2_verify_use_s0 { 15usize } else { 7usize };
        let mut sam_hit_dm: Option<Vec<Vec<u32>>> = if eligible && (!self.dflash2_governor_enabled || b <= df_max_b) {
            let df_block_k = self.dflash2.as_ref().unwrap().block_size().saturating_sub(1);
            let sam_k = if b == 1 {
                max_sam_k.min(max_k_cap)
            } else {
                df_block_k.min(max_k_cap)
            };
            if sam_k >= 1 {
                if b <= 2 {
                    self.sam_pool.try_propose_batch(sids, sam_k)
                } else {
                    self.sam_pool.try_propose_batch_quorum(sids, tokens, sam_k)
                }
            } else {
                None
            }
        } else {
            None
        };
        let draft_mode = if !eligible {
            crate::blocks::dflash2::DraftMode::Off
        } else if sam_hit_dm.is_some() {
            crate::blocks::dflash2::DraftMode::Block8
        } else if self.dflash2_governor_enabled {
            let max_ctx_len = sids.iter().map(|&sid| self.batch_slot_pos(sid)).max().unwrap_or(0);
            let any_seeded = specs.iter().any(|sp| sp.needs_lse());
            let df = self.dflash2.as_mut().unwrap();
            let (gm, _st) = df.governor_mut().decide_batch_mode(sids, any_seeded, max_ctx_len, false);
            match gm {
                crate::blocks::dflash2::DraftMode::Block8 if df.block_size().saturating_sub(1).min(max_k_cap) >= 1 => {
                    crate::blocks::dflash2::DraftMode::Block8
                }
                _ => crate::blocks::dflash2::DraftMode::Off,
            }
        } else {
            crate::blocks::dflash2::DraftMode::Block8
        };
        self.spec_telemetry.governor_ms_total += t_gov0.elapsed().as_secs_f64() * 1000.0;
        let mut k = match draft_mode {
            crate::blocks::dflash2::DraftMode::Block8 => {
                let df = self.dflash2.as_ref().unwrap();
                let df_max_k = df.block_size().saturating_sub(1).min(max_k_cap);
                // cycle3-r70/r71/r82: Qwen3.8-27B is a dense model: verifying M=8..16 reads the exact same
                // 15.2 GB dense weight footprint as M=2..3 at B=1. Preserve full SAM k<=15 and full
                // DFlash2 native block_size=16 (k<=15) at B=1, capping B=2 to k<=7 to stay inside
                // `max_m = max(vmax_b*8, 1+max_k_ver)` and `save_rows`!
                if let Some(ref sam_dm) = sam_hit_dm {
                    let lim = if b == 1 { max_k_cap } else { max_k_cap.min(7) };
                    sam_dm.len().min(lim)
                } else if !self.dflash2_governor_enabled || b == 1 {
                    let lim = if b == 1 { df_max_k } else { df_max_k.min(7) };
                    lim
                } else if b == 2 {
                    df_max_k.min(7)
                } else {
                    let b_cap: usize = std::env::var("COCOON_Q38_B8_MAX_K")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(if b >= 4 { 3 } else { df_max_k.min(7) });
                    let has_bm32_ver = (self.nv.mxf4_decode_active()
                        && self.nv.fn_sm120_mxf4_coal_dec_bm32_bn16_sk4.is_some())
                        || (self.nv.fn_sm120_nvfp4_smem_zstc_dec_bm32_bn16_sk4.is_some()
                            && cocoon_nv::CocoonNvBackend::sm120_fast20_enabled());
                    if b >= 4 && has_bm32_ver {
                        // With fast21 MXF4 BM=32 (or fast20 BM=32), M = 8 * (1 + 3) = 32 reads all dense weights ONCE;
                        // shrinking k=3 -> k=2 saves zero weight DRAM while losing accepted tokens.
                        df_max_k.min(b_cap)
                    } else {
                        df.governor().adaptive_verify_k(sids, df_max_k.min(b_cap))
                    }
                }
            }
            _ => 0,
        };
        match draft_mode {
            crate::blocks::dflash2::DraftMode::Block8 => self.spec_telemetry.mode_steps_dflash2 += 1,
            _ => self.spec_telemetry.mode_steps_off += 1,
        }
        if k == 0 {
            self.wait_rb_done()?;
            let one = self.batch_step_sampled(sids, tokens, specs, step_idxs)?;
            return Ok((one.into_iter().map(|t| vec![t]).collect(), 0, 0));
        }

        // 0. Ensure KV blocks up to pos + 1 + k for every active slot
        self.nv.set_exec_phase(cocoon_nv::ExecPhase::Decode);
        let mut base_pos = Vec::with_capacity(b);
        {
            let bt = self.batch_graph_table.as_ref().unwrap();
            let pkv = self.paged_kv.as_mut().unwrap();
            for &sid in sids {
                let p = bt.slot_pos[sid];
                base_pos.push(p);
                pkv.ensure_tokens(&self.nv, sid, p + 1 + k, self.stream)?;
            }
        }

        // 1. Batched SAM zero-VRAM lookup or DFlash2 parallel draft generation
        let draft_lm_head = match self.lm_head_draft {
            DenseWeight::Bf16(ptr) => crate::blocks::dflash2::DraftLmHead::Bf16(ptr),
            DenseWeight::Fp8 { d_w, d_s } => crate::blocks::dflash2::DraftLmHead::Fp8 { d_w, d_s },
            DenseWeight::NvFp4 { d_w, d_s, scale2 } => {
                crate::blocks::dflash2::DraftLmHead::NvFp4 { d_w, d_s, scale2 }
            }
            DenseWeight::Gguf { d_w, ty } => crate::blocks::dflash2::DraftLmHead::Gguf { d_w, ty },
        };
        let t_draft0 = Instant::now();
        let used_sam = sam_hit_dm.is_some();
        let draft_matrix: Vec<Vec<u32>> = if let Some(sam_dm) = sam_hit_dm.take() {
            sam_dm
        } else {
            let df = self.dflash2.as_mut().unwrap();
            if self.d_embed_bf16 == 0 {
                df.upload_host_query_embeds(&self.nv, tokens, &self.embed_tokens_bf16, self.stream)?;
            }
            let mxf4_dec = self.nv.mxf4_decode_active();
            static CONF_ADAPT: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
            let conf_adapt_env = *CONF_ADAPT.get_or_init(|| {
                match std::env::var("COCOON_Q38_CONF_ADAPTIVE").ok().as_deref() {
                    Some("0") => Some(false),
                    Some("1") => Some(true),
                    _ => None,
                }
            });
            static DUAL_BS: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
            let sm_maj_q38 = cocoon_core::CocoonBackend::capabilities(&self.nv).compute_capability.0;
            let _ = sm_maj_q38;
            let dual_bs = (*DUAL_BS.get_or_init(|| {
                match std::env::var("COCOON_Q38_DUAL_BS").ok().as_deref() {
                    Some("0") => Some(false),
                    Some("1") => Some(true),
                    _ => None,
                }
            }))
            .unwrap_or(true);
            let conf_adapt = conf_adapt_env.unwrap_or(!mxf4_dec);
            let mut dm = if conf_adapt && b == 1 && k > 7 && df.block_size() > 8 {
                static TAU15: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
                static TAU7: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
                let tau15 = *TAU15.get_or_init(|| {
                    std::env::var("COCOON_Q38_CONF_TAU15")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(if mxf4_dec { 0.03f32 } else { 0.10f32 })
                });
                let tau7 = *TAU7.get_or_init(|| {
                    std::env::var("COCOON_Q38_CONF_TAU7")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0.08f32)
                });
                let (dm_raw, confs) = df.propose_batch_gpu_with_conf(
                    &self.nv,
                    sids,
                    tokens,
                    self.d_embed_bf16,
                    draft_lm_head,
                    self.use_graphs,
                    self.stream,
                )?;
                let c0 = &confs[0];
                let mut p4 = 1.0f32;
                for s in 0..4.min(c0.len()) {
                    p4 *= c0[s];
                }
                let mut p7 = p4;
                for s in 4..7.min(c0.len()) {
                    p7 *= c0[s];
                }
                let min_k = if mxf4_dec { 7usize } else { 4usize };
                k = if k >= 15 && p7 >= tau15 {
                    15
                } else if p4 >= tau7 {
                    7.min(k)
                } else {
                    min_k.min(k)
                };
                dm_raw
            } else if dual_bs && mxf4_dec && b == 1 && k > 7 && df.block_size() > 8 && self.d_embed_bf16 != 0 {
                // cycle3-r98: Dual-width drafting for Qwen3.8-27B-DFlash2 (trained at block_size=8):
                // run native bs=8 (K=7, 13.23 ms/cycle, +14% prose / +6% code) by default and promote
                // to bs=16 (K=15, 441+ tok/s structured) whenever governor sees saturation or high EMA AL.
                let eff_bs = if df.governor().want_wide_block(sids[0]) {
                    df.block_size()
                } else {
                    8
                };
                k = (eff_bs - 1).min(k);
                df.propose_batch_gpu_bs(
                    &self.nv,
                    sids,
                    tokens,
                    eff_bs,
                    self.d_embed_bf16,
                    draft_lm_head,
                    self.use_graphs,
                    self.stream,
                )?
            } else {
                df.propose_batch_gpu(
                    &self.nv,
                    sids,
                    tokens,
                    self.d_embed_bf16,
                    draft_lm_head,
                    self.use_graphs,
                    self.stream,
                )?
            };
            dm.truncate(k);
            self.spec_telemetry.host_syncs_total += 1;
            dm
        };
        self.spec_telemetry.draft_ms_total += t_draft0.elapsed().as_secs_f64() * 1000.0;
        // Wave 2 (w2-r22 R22.3): Join previous cycle's async rollback on `stream_aux` AFTER `dflash2_draft`
        // (zero shared buffers!) and BEFORE writing `d_ver_slot_sids` / launching `verify`.
        self.wait_rb_done()?;

        // 2. Pack time-major verify inputs [1 + k, b] -> M = b * (1 + k)
        let t_pack0 = Instant::now();
        let m = b * (1 + k);
        let mut verify_toks = Vec::with_capacity(m);
        let mut all_sids = Vec::with_capacity(m);
        let mut all_pos = Vec::with_capacity(m);
        let mut all_specs = Vec::with_capacity(m);
        let mut all_steps = Vec::with_capacity(m);
        let sids_u32: Vec<u32> = sids.iter().map(|&s| s as u32).collect();
        for s in 0..=k {
            for bi in 0..b {
                verify_toks.push(if s == 0 { tokens[bi] } else { draft_matrix[s - 1][bi] });
                all_sids.push(sids[bi] as u32);
                all_pos.push((base_pos[bi] + s) as u32);
                all_specs.push(specs[bi]);
                all_steps.push(step_idxs[bi] + (s as u64));
            }
        }
        let use_ver_pin = self.h_ver_pinned.as_ref().is_some_and(|hb| m <= 128 && b <= 64 && hb.len() >= 1792);
        if use_ver_pin {
            let base = self.h_ver_pinned.as_mut().unwrap().as_mut_ptr() as *mut u8;
            let m_bytes = m * 4;
            let b_bytes = b * 4;
            if self.d_embed_bf16 != 0 {
                unsafe {
                    std::ptr::copy_nonoverlapping(verify_toks.as_ptr(), base as *mut u32, m);
                    self.nv.drv.upload_async_raw(self.d_tok_ids, base as *const std::ffi::c_void, m_bytes, self.stream)?;
                }
            } else {
                self.upload_embeddings_to_h(&verify_toks)?;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(all_sids.as_ptr(), base.add(512) as *mut u32, m);
                std::ptr::copy_nonoverlapping(all_pos.as_ptr(), base.add(1024) as *mut u32, m);
                std::ptr::copy_nonoverlapping(sids_u32.as_ptr(), base.add(1536) as *mut u32, b);
                self.nv.drv.upload_async_raw(self.d_ver_sids, base.add(512) as *const std::ffi::c_void, m_bytes, self.stream)?;
                self.nv.drv.upload_async_raw(self.d_ver_pos, base.add(1024) as *const std::ffi::c_void, m_bytes, self.stream)?;
                self.nv.drv.upload_async_raw(self.d_ver_slot_sids, base.add(1536) as *const std::ffi::c_void, b_bytes, self.stream)?;
            }
        } else {
            if self.d_embed_bf16 != 0 {
                self.nv.drv.upload_into_stream(self.d_tok_ids, &verify_toks, self.stream)?;
            } else {
                self.upload_embeddings_to_h(&verify_toks)?;
            }
            self.nv.drv.upload_into_stream(self.d_ver_sids, &all_sids, self.stream)?;
            self.nv.drv.upload_into_stream(self.d_ver_pos, &all_pos, self.stream)?;
            self.nv.drv.upload_into_stream(self.d_ver_slot_sids, &sids_u32, self.stream)?;
        }
        self.spec_telemetry.host_pack_ms_total += t_pack0.elapsed().as_secs_f64() * 1000.0;

        // 3. Execute CUDA-Graphed time-major verify pass
        let t_verify0 = Instant::now();
        let trace_ver = {
            static PROF: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
            static SEEN_VER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if PROF.get_or_init(|| std::env::var("COCOON_PROFILE").ok()).as_deref() == Some("kernels") {
                let bit = 1u64.wrapping_shl((m.min(64) - 1) as u32);
                (SEEN_VER.fetch_or(bit, std::sync::atomic::Ordering::Relaxed) & bit) == 0
            } else {
                false
            }
        };
        if trace_ver {
            self.nv.drv.sync_stream(self.stream)?;
            self.nv.drv.trace_begin();
            self.run_batch_verify_body(b, k)?;
            self.nv.drv.trace_end_and_report(self.stream, &format!("q38_verify_b{b}_k{k}_m{m}"))?;
        } else if self.use_graphs {
            if self.verify_graphs[k - 1][b].is_none() {
                self.nv.drv.sync_stream(self.stream)?;
                self.nv.drv.begin_capture(self.stream)?;
                let cap_res = self.run_batch_verify_body(b, k);
                let graph = self.nv.drv.end_capture(self.stream)?;
                cap_res?;
                let exec = self.nv.drv.instantiate_graph(graph)?;
                self.nv.drv.destroy_graph(graph);
                self.verify_graphs[k - 1][b] = Some(exec);
            }
            let exec = self.verify_graphs[k - 1][b].unwrap();
            self.nv.drv.launch_graph(exec, self.stream)?;
        } else {
            self.run_batch_verify_body(b, k)?;
        }

        // 4. Exact lossless verification sampling
        let eos = self.cfg.eos_token_id;
        let pad_eos = self.cfg.pad_eos_token_id;
        let verified = self
            .sampler
            .as_mut()
            .ok_or_else(|| BackendError::Device("sampler missing on final stage".into()))?
            .sample_batch_verify(
                &self.nv,
                self.stream,
                self.d_logits,
                self.d_am_vals,
                self.d_am_idxs,
                self.cfg.vocab_size,
                &all_specs,
                &all_steps,
                b,
                k,
                &draft_matrix,
                rem_budgets,
                eos,
                pad_eos,
            )?;
        self.spec_telemetry.host_syncs_total += 1;

        // 5. Prefix acceptance & slot position update
        let mut out_per_slot: Vec<Vec<SampledToken>> = Vec::with_capacity(b);
        let mut n_matches: Vec<usize> = Vec::with_capacity(b);
        let mut any_rejected = false;
        let mut tot_drafted = 0u64;
        let mut tot_accepted = 0u64;
        for bi in 0..b {
            let sid = sids[bi];
            let bud = rem_budgets.get(bi).copied().unwrap_or(1 + k).max(1);
            let mut nm = 0usize;
            let mut toks_out: Vec<SampledToken> = Vec::with_capacity(1 + k);
            let mut stopped = false;
            tot_drafted += k as u64;
            for s in 0..k {
                let vtok = verified[s * b + bi].clone();
                if vtok.token_id == draft_matrix[s][bi] {
                    tot_accepted += 1;
                    let tid = vtok.token_id;
                    toks_out.push(vtok);
                    nm += 1;
                    if tid == eos || tid == pad_eos || toks_out.len() >= bud {
                        stopped = true;
                        break;
                    }
                } else {
                    toks_out.push(vtok);
                    stopped = true;
                    break;
                }
            }
            if !stopped && nm == k && toks_out.len() < bud {
                toks_out.push(verified[k * b + bi].clone());
            }
            let commit_s = nm.min(k);
            n_matches.push(commit_s);
            if commit_s < k {
                any_rejected = true;
            }
            if let Some(ref mut bt) = self.batch_graph_table {
                bt.slot_pos[sid] = base_pos[bi] + 1 + commit_s;
            }
            if used_sam {
                self.sam_pool.observe_outcome(sid, commit_s);
            } else {
                self.sam_pool.tick_cooldown(sid);
            }
            for tok in &toks_out {
                self.sam_pool.push_token(sid, tok.token_id);
                if let Some(ref mut df) = self.dflash2 {
                    df.record_context_token(sid, tok.token_id);
                }
            }
            out_per_slot.push(toks_out);
        }

        let verify_ms = t_verify0.elapsed().as_secs_f64() * 1000.0;
        let width_idx = (1 + k).min(8);
        self.spec_telemetry.spec_cycles_total += 1;
        self.spec_telemetry.spec_steps_total += b as u64;
        self.spec_telemetry.drafted_total += tot_drafted;
        self.spec_telemetry.accepted_total += tot_accepted;
        self.spec_telemetry.verify_gpu_ms_total += verify_ms;
        self.spec_telemetry.verify_ms_by_width[width_idx] += verify_ms;
        self.spec_telemetry.verify_cnt_by_width[width_idx] += 1;
        for bi in 0..b {
            let nm = n_matches[bi];
            self.spec_telemetry.emitted_spec_tokens += out_per_slot[bi].len() as u64;
            if nm < self.spec_telemetry.accept_hist.len() {
                self.spec_telemetry.accept_hist[nm] += 1;
            }
            for s in 0..k.min(7) {
                self.spec_telemetry.pos_tried[s] += 1;
                if s < nm {
                    self.spec_telemetry.pos_accepted[s] += 1;
                }
            }
        }

        // 6 & 7. Ingest accepted target taps into DFlash2 ring KV + rollback linear recurrent state.
        // Wave 2 (w2-r22 R22.3): When `any_rejected` and all rollback graphs are already captured on Blackwell
        // (`cc >= 12`, kill-switch `COCOON_Q38_ASYNC_RB=0`), launch rollback asynchronously on `self.stream_aux`
        // so it overlaps both `df.ingest_staged_taps` AND next cycle's `dflash2_draft` on `self.stream`
        // (100% disjoint GPU buffers, 0-ULP bit-identical!).
        let rb_graphs_ready_all = if !any_rejected {
            false
        } else if !self.dflash2_verify_use_s0 {
            self.use_graphs
                && k >= 1
                && k <= self.rollback_graphs.len()
                && b < self.rollback_graphs[k - 1].len()
                && self.rollback_graphs[k - 1][b].is_some()
        } else if b == 1 {
            self.use_graphs
                && n_matches[0] < self.b1_s0_rollback_graphs.len()
                && self.b1_s0_rollback_graphs[n_matches[0]].is_some()
        } else if self.use_graphs
            && b < self.s0_restore_graphs.len()
            && self.s0_restore_graphs[b].is_some()
        {
            let max_nm_rej = (0..b)
                .filter(|&bi| n_matches[bi] < k)
                .map(|bi| n_matches[bi])
                .max()
                .unwrap_or(0);
            let mut all_ok = true;
            for r in 1..=max_nm_rej {
                let cnt = (0..b).filter(|&bi| n_matches[bi] < k && n_matches[bi] >= r).count();
                if cnt > 0 {
                    let ri = r - 1;
                    if ri >= self.s0_replay_step_graphs.len()
                        || cnt >= self.s0_replay_step_graphs[ri].len()
                        || self.s0_replay_step_graphs[ri][cnt].is_none()
                    {
                        all_ok = false;
                        break;
                    }
                }
            }
            all_ok
        } else {
            false
        };
        let sm_maj_ing = cocoon_core::CocoonBackend::capabilities(&self.nv).compute_capability.0;
        let async_rb_on = sm_maj_ing >= 12
            && self.is_last_stage
            && !self.nv.use_hopper_wgmma
            && self.pp_tail.is_none()
            && any_rejected
            && rb_graphs_ready_all
            && {
                static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *ON.get_or_init(|| std::env::var("COCOON_Q38_ASYNC_RB").ok().as_deref() != Some("0"))
            };
        if async_rb_on {
            let t_rb0 = Instant::now();
            self.nv.drv.record_event_on_stream(self.ev_aux_fork, self.stream)?;
            self.nv.drv.stream_wait_event(self.stream_aux, self.ev_aux_fork)?;
            self.rollback_linear_verify_state_on_stream(sids, &n_matches, k, self.stream_aux)?;
            self.nv.drv.record_event_on_stream(self.ev_rb_done, self.stream_aux)?;
            self.rb_pending = true;
            self.spec_telemetry.rollback_replay_ms_total += t_rb0.elapsed().as_secs_f64() * 1000.0;
        }
        let t_ing0 = Instant::now();
        if let Some(ref mut df) = self.dflash2 {
            let mut adv_sids = Vec::new();
            let mut adv_pos = Vec::new();
            let mut adv_rows = Vec::new();
            for s in 0..=k {
                for bi in 0..b {
                    if s <= n_matches[bi] {
                        adv_sids.push(sids[bi] as u32);
                        adv_pos.push((base_pos[bi] + s) as u32);
                        adv_rows.push(s * b + bi);
                    }
                }
            }
            let rb_graph_ready = if !any_rejected {
                true
            } else if !self.dflash2_verify_use_s0 {
                !self.use_graphs
                    || (k >= 1
                        && k <= self.rollback_graphs.len()
                        && b < self.rollback_graphs[k - 1].len()
                        && self.rollback_graphs[k - 1][b].is_some())
            } else if b == 1 && self.use_graphs && n_matches[0] < self.b1_s0_rollback_graphs.len() {
                self.b1_s0_rollback_graphs[n_matches[0]].is_some()
            } else {
                true
            };
            let async_ver_ingest = !async_rb_on
                && sm_maj_ing >= 12
                && self.is_last_stage
                && !self.nv.use_hopper_wgmma
                && self.pp_tail.is_none()
                && rb_graph_ready
                && df.has_ingest_graph(adv_sids.len())
                && {
                    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    *ON.get_or_init(|| std::env::var("COCOON_Q38_ASYNC_DF_INGEST").ok().as_deref() != Some("0"))
                };
            if async_ver_ingest {
                self.nv.drv.record_event_on_stream(self.ev_aux_fork, self.stream)?;
                self.nv.drv.stream_wait_event(self.stream_aux, self.ev_aux_fork)?;
                df.ingest_staged_taps(&self.nv, &adv_sids, &adv_pos, Some(&adv_rows), self.stream_aux)?;
                self.nv.drv.record_event_on_stream(self.ev_df_ingest, self.stream_aux)?;
                self.df_ingest_pending = true;
            } else {
                df.ingest_staged_taps(&self.nv, &adv_sids, &adv_pos, Some(&adv_rows), self.stream)?;
            }
            if self.dflash2_governor_enabled {
                let emitted_counts: Vec<usize> = out_per_slot.iter().map(|v| v.len().max(1)).collect();
                df.governor_mut().observe_batch_mode_k(sids, &emitted_counts, draft_mode, k, false);
            }
        }
        self.spec_telemetry.ingest_kv_reanchor_ms_total += t_ing0.elapsed().as_secs_f64() * 1000.0;

        if any_rejected && !async_rb_on {
            let t_rb0 = Instant::now();
            self.rollback_linear_verify_state(sids, &n_matches, k)?;
            self.spec_telemetry.rollback_replay_ms_total += t_rb0.elapsed().as_secs_f64() * 1000.0;
        }
        {
            static SPEC_PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *SPEC_PROF.get_or_init(|| {
                std::env::var("COCOON_SPEC_PROF").ok().as_deref() == Some("1")
                    || std::env::var("COCOON_HYBRID_PROFILE").ok().as_deref() == Some("1")
            }) {
                let cyc = self.spec_telemetry.spec_cycles_total;
                if cyc <= 4 || cyc % 8 == 0 {
                    let c = cyc.max(1) as f64;
                    eprintln!(
                        "[q38-spec-prof cyc={cyc} k={k} nm={} rej={any_rejected}] avg: draft={:.2}ms pack={:.2}ms verify={:.2}ms ingest={:.2}ms rb={:.2}ms",
                        n_matches[0],
                        self.spec_telemetry.draft_ms_total / c,
                        self.spec_telemetry.host_pack_ms_total / c,
                        self.spec_telemetry.verify_gpu_ms_total / c,
                        self.spec_telemetry.ingest_kv_reanchor_ms_total / c,
                        self.spec_telemetry.rollback_replay_ms_total / c,
                    );
                }
            }
        }
        Ok((out_per_slot, tot_drafted, tot_accepted))
    }

    /// Shared 0-ULP linear-state rollback for both 7-slot step-ring (Hopper) and 1-snapshot `s0`
    /// restore + replay (non-Hopper fast14). Used by both `batch_step_sampled_mtp` and forced S2 exactness.
    fn rollback_linear_verify_state(
        &mut self,
        sids: &[usize],
        n_matches: &[usize],
        k: usize,
    ) -> Result<(), BackendError> {
        self.rollback_linear_verify_state_on_stream(sids, n_matches, k, self.stream)
    }

    fn rollback_linear_verify_state_on_stream(
        &mut self,
        sids: &[usize],
        n_matches: &[usize],
        k: usize,
        rb_stream: CuStream,
    ) -> Result<(), BackendError> {
        let b = sids.len();
        let conv_dim = self.cfg.conv_dim() as u32;
        let conv_u32 = 3 * conv_dim;
        let conv_stride = (3 * self.cfg.conv_dim() * 4) as u64;
        let nk = self.cfg.linear_num_key_heads as u32;
        let nv_h = self.cfg.linear_num_value_heads as u32;
        let gdn_u32 = (self.cfg.linear_num_value_heads * 128 * 128 / if self.gdn_state_bf16 { 2 } else { 1 }) as u32;
        let gdn_stride = (self.cfg.linear_num_value_heads * 128 * 128 * if self.gdn_state_bf16 { 2 } else { 4 }) as u64;

        if !self.dflash2_verify_use_s0 {
            if let Some(ref mut hb) = self.h_ver_pinned {
                if b <= 64 && hb.len() >= 2816 {
                    let ptr = unsafe { hb.as_mut_ptr().add(2560) };
                    unsafe {
                        let dst = std::slice::from_raw_parts_mut(ptr as *mut u32, b);
                        for bi in 0..b {
                            dst[bi] = n_matches[bi] as u32;
                        }
                        self.nv.drv.upload_async_raw(self.d_ver_n_match, ptr as *const std::ffi::c_void, b * 4, rb_stream)?;
                    }
                } else {
                    let nm_u32: Vec<u32> = n_matches.iter().map(|&n| n as u32).collect();
                    self.nv.drv.upload_into_stream(self.d_ver_n_match, &nm_u32, rb_stream)?;
                }
            } else {
                let nm_u32: Vec<u32> = n_matches.iter().map(|&n| n as u32).collect();
                self.nv.drv.upload_into_stream(self.d_ver_n_match, &nm_u32, rb_stream)?;
            }
            let run_rb = |this: &Self, st: CuStream| -> Result<(), BackendError> {
                for (l, pool) in this.batch_layer_pools.iter().enumerate() {
                    if let BatchLayerPool::Linear { d_conv_base, d_gdn_base } = pool {
                        this.nv.launch_dflash2_restore_step_state_u32(
                            this.d_ver_conv_snaps[l],
                            *d_conv_base,
                            this.d_ver_slot_sids,
                            this.d_ver_n_match,
                            this.dflash2_verify_max_b as u32,
                            k as u32,
                            conv_u32,
                            b as u32,
                            st,
                        )?;
                        this.nv.launch_dflash2_restore_step_state_u32(
                            this.d_ver_gdn_snaps[l],
                            *d_gdn_base,
                            this.d_ver_slot_sids,
                            this.d_ver_n_match,
                            this.dflash2_verify_max_b as u32,
                            k as u32,
                            gdn_u32,
                            b as u32,
                            st,
                        )?;
                    }
                }
                Ok(())
            };
            if self.use_graphs && k >= 1 && k <= self.rollback_graphs.len() && b < self.rollback_graphs[k - 1].len() {
                if self.rollback_graphs[k - 1][b].is_none() {
                    self.nv.drv.sync_stream(rb_stream)?;
                    self.nv.drv.begin_capture(rb_stream)?;
                    let cap_res = run_rb(self, rb_stream);
                    let graph = self.nv.drv.end_capture(rb_stream)?;
                    cap_res?;
                    let exec = self.nv.drv.instantiate_graph(graph)?;
                    self.nv.drv.destroy_graph(graph);
                    self.rollback_graphs[k - 1][b] = Some(exec);
                }
                let exec = self.rollback_graphs[k - 1][b].unwrap();
                self.nv.drv.launch_graph(exec, rb_stream)?;
            } else {
                run_rb(self, rb_stream)?;
            }
            return Ok(());
        }

        if let Some(ref mut hb) = self.h_ver_pinned {
            if b <= 64 && hb.len() >= 3072 {
                let ptr = unsafe { hb.as_mut_ptr().add(2816) };
                unsafe {
                    let dst = std::slice::from_raw_parts_mut(ptr as *mut u32, b);
                    for bi in 0..b {
                        dst[bi] = if n_matches[bi] < k { 1 } else { 0 };
                    }
                    self.nv.drv.upload_async_raw(self.d_ver_rej_mask, ptr as *const std::ffi::c_void, b * 4, rb_stream)?;
                }
            } else {
                let rej_mask: Vec<u32> = n_matches.iter().map(|&n| if n < k { 1 } else { 0 }).collect();
                self.nv.drv.upload_into_stream(self.d_ver_rej_mask, &rej_mask, rb_stream)?;
            }
        } else {
            let rej_mask: Vec<u32> = n_matches.iter().map(|&n| if n < k { 1 } else { 0 }).collect();
            self.nv.drv.upload_into_stream(self.d_ver_rej_mask, &rej_mask, rb_stream)?;
        }

        if b == 1 && self.use_graphs && n_matches[0] < self.b1_s0_rollback_graphs.len() {
            let nm0 = n_matches[0];
            if self.b1_s0_rollback_graphs[nm0].is_none() {
                // Pre-capture all B=1 rollback graphs (0..len) once during warmup so
                // measured block_size=16 decode requests incur zero mid-request cuGraphInstantiate stalls!
                let pre_end = (nm0 + 1).max(self.b1_s0_rollback_graphs.len());
                for target_nm in 0..pre_end {
                    if self.b1_s0_rollback_graphs[target_nm].is_some() {
                        continue;
                    }
                    self.nv.drv.sync_stream(rb_stream)?;
                    self.nv.drv.begin_capture(rb_stream)?;
                    let cap_res: Result<(), BackendError> = (|| {
                        for (l, pool) in self.batch_layer_pools.iter().enumerate() {
                            if let BatchLayerPool::Linear { d_conv_base, d_gdn_base } = pool {
                                self.nv.launch_q4_batch_copy_indexed(
                                    self.d_ver_conv_snaps[l],
                                    *d_conv_base,
                                    0,
                                    self.d_ver_slot_sids,
                                    self.d_ver_rej_mask,
                                    conv_u32,
                                    1,
                                    rb_stream,
                                )?;
                                self.nv.launch_q4_batch_copy_indexed(
                                    self.d_ver_gdn_snaps[l],
                                    *d_gdn_base,
                                    0,
                                    self.d_ver_slot_sids,
                                    self.d_ver_rej_mask,
                                    gdn_u32,
                                    1,
                                    rb_stream,
                                )?;
                            }
                        }
                        if target_nm >= 1 {
                            let replay_k = (target_nm - 1) as u32;
                            for (l, (layer, pool)) in self.layers.iter().zip(self.batch_layer_pools.iter()).enumerate() {
                                if let (AttnWeights::Linear(lw), BatchLayerPool::Linear { d_conv_base, d_gdn_base }) =
                                    (&layer.attn, pool)
                                {
                                    self.nv.launch_sm120_dflash2_conv1d_silu_verify_k_s0_f32(
                                        self.d_ver_save_qkv[l],
                                        *d_conv_base,
                                        0,
                                        lw.conv1d_w,
                                        self.d_qkv_conv,
                                        self.d_ver_slot_sids,
                                        conv_dim,
                                        1,
                                        self.dflash2_verify_max_b as u32,
                                        replay_k,
                                        conv_stride,
                                        rb_stream,
                                    )?;
                                    self.nv.launch_sm120_dflash2_gdn_verify_k_s0(
                                        self.d_qkv_conv,
                                        self.d_ver_save_a[l],
                                        self.d_ver_save_b[l],
                                        lw.a_log,
                                        lw.dt_bias,
                                        *d_gdn_base,
                                        0,
                                        self.d_attn_tmp,
                                        self.d_ver_slot_sids,
                                        nk,
                                        nv_h,
                                        gdn_stride,
                                        1,
                                        self.dflash2_verify_max_b as u32,
                                        replay_k,
                                        self.gdn_state_bf16,
                                        rb_stream,
                                    )?;
                                }
                            }
                        }
                        Ok(())
                    })();
                    let graph = self.nv.drv.end_capture(rb_stream)?;
                    cap_res?;
                    let exec = self.nv.drv.instantiate_graph(graph)?;
                    self.nv.drv.destroy_graph(graph);
                    self.b1_s0_rollback_graphs[target_nm] = Some(exec);
                }
            }
            let exec = self.b1_s0_rollback_graphs[nm0].unwrap();
            self.nv.drv.launch_graph(exec, rb_stream)?;
            return Ok(());
        }

        // General batched `s0` restore + CUDA-graphed per-step replay (collapses 1,536 launches -> ~4 graph launches at B=8!)
        let run_s0_restore = |this: &Self, st: CuStream| -> Result<(), BackendError> {
            for (l, pool) in this.batch_layer_pools.iter().enumerate() {
                if let BatchLayerPool::Linear { d_conv_base, d_gdn_base } = pool {
                    this.nv.launch_q4_batch_copy_indexed(
                        this.d_ver_conv_snaps[l],
                        *d_conv_base,
                        0,
                        this.d_ver_slot_sids,
                        this.d_ver_rej_mask,
                        conv_u32,
                        b as u32,
                        st,
                    )?;
                    this.nv.launch_q4_batch_copy_indexed(
                        this.d_ver_gdn_snaps[l],
                        *d_gdn_base,
                        0,
                        this.d_ver_slot_sids,
                        this.d_ver_rej_mask,
                        gdn_u32,
                        b as u32,
                        st,
                    )?;
                }
            }
            Ok(())
        };
        if self.use_graphs && b < self.s0_restore_graphs.len() {
            if self.s0_restore_graphs[b].is_none() {
                self.nv.drv.sync_stream(rb_stream)?;
                self.nv.drv.begin_capture(rb_stream)?;
                let cap_res = run_s0_restore(self, rb_stream);
                let graph = self.nv.drv.end_capture(rb_stream)?;
                cap_res?;
                let exec = self.nv.drv.instantiate_graph(graph)?;
                self.nv.drv.destroy_graph(graph);
                self.s0_restore_graphs[b] = Some(exec);
            }
            self.nv.drv.launch_graph(self.s0_restore_graphs[b].unwrap(), rb_stream)?;
        } else {
            run_s0_restore(self, rb_stream)?;
        }
        let max_nm_rej = (0..b)
            .filter(|&bi| n_matches[bi] < k)
            .map(|bi| n_matches[bi])
            .max()
            .unwrap_or(0);
        if max_nm_rej == 0 {
            return Ok(());
        }
        let vmax_b = self.dflash2_verify_max_b.max(b);
        let mut flat_sids: Vec<u32> = vec![0u32; max_nm_rej * vmax_b];
        let mut flat_src: Vec<u32> = vec![0u32; max_nm_rej * vmax_b];
        let mut step_cnts: Vec<usize> = Vec::with_capacity(max_nm_rej);
        let mut any_step = false;
        for r in 1..=max_nm_rej {
            let base = (r - 1) * vmax_b;
            let mut cnt = 0usize;
            for bi in 0..b {
                if n_matches[bi] < k && n_matches[bi] >= r {
                    flat_sids[base + cnt] = sids[bi] as u32;
                    flat_src[base + cnt] = ((r - 1) * b + bi) as u32;
                    cnt += 1;
                }
            }
            if cnt > 0 {
                any_step = true;
            }
            step_cnts.push(cnt);
        }
        if !any_step {
            return Ok(());
        }
        if let Some(ref mut hb) = self.h_ver_pinned {
            let n_sub = flat_sids.len();
            if n_sub <= 256 && flat_src.len() == n_sub && hb.len() >= 5120 {
                let base = hb.as_mut_ptr() as *mut u8;
                let sub_bytes = n_sub * 4;
                unsafe {
                    std::ptr::copy_nonoverlapping(flat_sids.as_ptr(), base.add(3072) as *mut u32, n_sub);
                    std::ptr::copy_nonoverlapping(flat_src.as_ptr(), base.add(4096) as *mut u32, n_sub);
                    self.nv.drv.upload_async_raw(self.d_ver_sub_sids, base.add(3072) as *const std::ffi::c_void, sub_bytes, rb_stream)?;
                    self.nv.drv.upload_async_raw(self.d_ver_sub_src, base.add(4096) as *const std::ffi::c_void, sub_bytes, rb_stream)?;
                }
            } else {
                self.nv.drv.upload_into_stream(self.d_ver_sub_sids, &flat_sids, rb_stream)?;
                self.nv.drv.upload_into_stream(self.d_ver_sub_src, &flat_src, rb_stream)?;
            }
        } else {
            self.nv.drv.upload_into_stream(self.d_ver_sub_sids, &flat_sids, rb_stream)?;
            self.nv.drv.upload_into_stream(self.d_ver_sub_src, &flat_src, rb_stream)?;
        }
        for (ri, cnt) in step_cnts.into_iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let off = ri * vmax_b;
            let d_sids_r = self.d_ver_sub_sids + (off * 4) as u64;
            let d_src_r = self.d_ver_sub_src + (off * 4) as u64;
            let cnt_u32 = cnt as u32;
            let run_step = |this: &Self, st: CuStream| -> Result<(), BackendError> {
                for (l, (layer, pool)) in this.layers.iter().zip(this.batch_layer_pools.iter()).enumerate() {
                    if let (AttnWeights::Linear(lw), BatchLayerPool::Linear { d_conv_base, d_gdn_base }) =
                        (&layer.attn, pool)
                    {
                        this.nv.launch_q4_batch_copy_indexed(
                            this.d_ver_save_qkv[l], this.d_qkv, d_src_r, 0, 0, conv_dim, cnt_u32, st,
                        )?;
                        this.nv.launch_q4_batch_copy_indexed(
                            this.d_ver_save_a[l], this.d_a, d_src_r, 0, 0, nv_h, cnt_u32, st,
                        )?;
                        this.nv.launch_q4_batch_copy_indexed(
                            this.d_ver_save_b[l], this.d_b, d_src_r, 0, 0, nv_h, cnt_u32, st,
                        )?;
                        this.nv.launch_q4_conv1d_silu_batched(
                            this.d_qkv,
                            *d_conv_base,
                            lw.conv1d_w,
                            this.d_qkv_conv,
                            d_sids_r,
                            cnt_u32,
                            conv_dim,
                            conv_stride,
                            st,
                        )?;
                        this.nv.launch_q38_gdn_step_batched_ex(
                            this.d_qkv_conv,
                            this.d_a,
                            this.d_b,
                            lw.a_log,
                            lw.dt_bias,
                            *d_gdn_base,
                            this.d_attn_tmp,
                            d_sids_r,
                            cnt_u32,
                            nk,
                            nv_h,
                            gdn_stride,
                            this.gdn_state_bf16,
                            st,
                        )?;
                    }
                }
                Ok(())
            };
            if self.use_graphs
                && ri < self.s0_replay_step_graphs.len()
                && cnt < self.s0_replay_step_graphs[ri].len()
            {
                if self.s0_replay_step_graphs[ri][cnt].is_none() {
                    self.nv.drv.sync_stream(rb_stream)?;
                    self.nv.drv.begin_capture(rb_stream)?;
                    let cap_res = run_step(self, rb_stream);
                    let graph = self.nv.drv.end_capture(rb_stream)?;
                    cap_res?;
                    let exec = self.nv.drv.instantiate_graph(graph)?;
                    self.nv.drv.destroy_graph(graph);
                    self.s0_replay_step_graphs[ri][cnt] = Some(exec);
                }
                self.nv.drv.launch_graph(self.s0_replay_step_graphs[ri][cnt].unwrap(), rb_stream)?;
            } else {
                run_step(self, rb_stream)?;
            }
        }
        Ok(())
    }

    /// S1 tap-parity diagnostic for `Qwen3.8`: prefill `prompt_tokens` into slot 0 and download staged
    /// BF16 target taps `[prompt_tokens.len(), 5 * H]` as F32.
    pub fn eval_dflash2_dump_prefill_taps(&mut self, prompt_tokens: &[u32]) -> Result<Vec<f32>, BackendError> {
        let df_ptr = self
            .dflash2
            .as_ref()
            .ok_or_else(|| BackendError::Shape("DFlash2 not loaded".into()))?
            .d_taps_bf16_ptr();
        let max_rows = self.dflash2.as_ref().unwrap().max_tap_rows();
        if prompt_tokens.len() > max_rows {
            return Err(BackendError::Shape("prompt exceeds dflash2 max_tap_rows".into()));
        }
        if self.paged_kv.is_none() {
            let _ = self.batch_prepare_with_cap(8)?;
        }
        self.batch_reset_slot(0)?;
        let spec = SampleSpec::default();
        let _ = self.batch_prefill_chunk_sampled(0, prompt_tokens, true, spec, 0)?;
        self.nv.drv.sync_stream(self.stream)?;
        let n_elems = prompt_tokens.len() * 5 * self.cfg.hidden_size;
        let mut raw_u16 = vec![0u16; n_elems];
        self.nv.drv.download(df_ptr, &mut raw_u16)?;
        Ok(raw_u16.into_iter().map(|b| f32::from_bits((b as u32) << 16)).collect())
    }

    /// Amendment 10 C0 / S2 exactness primitive for `Qwen3.8 / Sparkle-1.x`:
    /// Execute one single-slot (`B=1`, width `1+k`) verify pass using caller-supplied `forced_drafts`
    /// (`1 <= k <= 7`), returning `(emitted_tokens, per_emitted_raw_f32_logits, n_matches)`.
    pub fn batch_verify_forced_single_raw_logits(
        &mut self,
        sid: usize,
        anchor_tok: u32,
        forced_drafts: &[u32],
        spec: SampleSpec,
        step_idx: u64,
        rem_budget: usize,
    ) -> Result<(Vec<SampledToken>, Vec<Vec<f32>>, usize), BackendError> {
        let k = forced_drafts.len();
        self.wait_aux_all()?;
        let max_k_ok = self.verify_graphs.len().max(7);
        if k == 0 || k > max_k_ok {
            return Err(BackendError::Shape(format!("forced_drafts k={k} outside 1..={max_k_ok}")));
        }
        self.nv.set_exec_phase(cocoon_nv::ExecPhase::Decode);
        let base_p = {
            let bt = self.batch_graph_table.as_ref().unwrap();
            let pkv = self.paged_kv.as_mut().unwrap();
            let p = bt.slot_pos[sid];
            pkv.ensure_tokens(&self.nv, sid, p + 1 + k, self.stream)?;
            p
        };
        let m = 1 + k;
        let mut verify_toks = Vec::with_capacity(m);
        let mut all_sids = Vec::with_capacity(m);
        let mut all_pos = Vec::with_capacity(m);
        let mut all_specs = Vec::with_capacity(m);
        let mut all_steps = Vec::with_capacity(m);
        for s in 0..=k {
            verify_toks.push(if s == 0 { anchor_tok } else { forced_drafts[s - 1] });
            all_sids.push(sid as u32);
            all_pos.push((base_p + s) as u32);
            all_specs.push(spec);
            all_steps.push(step_idx + s as u64);
        }
        if self.d_embed_bf16 != 0 {
            self.nv.drv.upload_into_stream(self.d_tok_ids, &verify_toks, self.stream)?;
        } else {
            self.upload_embeddings_to_h(&verify_toks)?;
        }
        self.nv.drv.upload_into_stream(self.d_ver_sids, &all_sids, self.stream)?;
        self.nv.drv.upload_into_stream(self.d_ver_pos, &all_pos, self.stream)?;
        self.nv.drv.upload_into_stream(self.d_ver_slot_sids, &[sid as u32], self.stream)?;

        if self.use_graphs {
            if self.verify_graphs[k - 1][1].is_none() {
                self.nv.drv.sync_stream(self.stream)?;
                self.nv.drv.begin_capture(self.stream)?;
                let cap_res = self.run_batch_verify_body(1, k);
                let graph = self.nv.drv.end_capture(self.stream)?;
                cap_res?;
                let exec = self.nv.drv.instantiate_graph(graph)?;
                self.nv.drv.destroy_graph(graph);
                self.verify_graphs[k - 1][1] = Some(exec);
            }
            let exec = self.verify_graphs[k - 1][1].unwrap();
            self.nv.drv.launch_graph(exec, self.stream)?;
        } else {
            self.run_batch_verify_body(1, k)?;
        }

        let verified = self
            .sampler
            .as_mut()
            .ok_or_else(|| BackendError::Device("sampler missing on final stage".into()))?
            .sample_batch(
                &self.nv,
                self.stream,
                self.d_logits,
                self.d_am_vals,
                self.d_am_idxs,
                self.cfg.vocab_size,
                &all_specs,
                &all_steps,
            )?;
        let raw_all = self.batch_download_raw_logits(m)?;
        let vocab = self.cfg.vocab_size;
        let bud = rem_budget.max(1);
        let eos = self.cfg.eos_token_id;
        let pad_eos = self.cfg.pad_eos_token_id;
        let mut nm = 0usize;
        let mut toks_out = Vec::with_capacity(m);
        let mut logits_out = Vec::with_capacity(m);
        let mut stopped = false;
        for s in 0..k {
            let vtok = verified[s].clone();
            logits_out.push(raw_all[s * vocab..(s + 1) * vocab].to_vec());
            if vtok.token_id == forced_drafts[s] {
                let tid = vtok.token_id;
                toks_out.push(vtok);
                nm += 1;
                if tid == eos || tid == pad_eos || toks_out.len() >= bud {
                    stopped = true;
                    break;
                }
            } else {
                toks_out.push(vtok);
                stopped = true;
                break;
            }
        }
        if !stopped && nm == k && toks_out.len() < bud {
            logits_out.push(raw_all[k * vocab..(k + 1) * vocab].to_vec());
            toks_out.push(verified[k].clone());
        }
        if let Some(ref mut bt) = self.batch_graph_table {
            bt.slot_pos[sid] = base_p + 1 + nm;
        }
        for tok in &toks_out {
            self.sam_pool.push_token(sid, tok.token_id);
        }
        if let Some(ref mut df) = self.dflash2 {
            for tok in &toks_out {
                df.record_context_token(sid, tok.token_id);
            }
            let adv_sids = vec![sid as u32; nm + 1];
            let adv_pos: Vec<u32> = (0..=nm).map(|s| (base_p + s) as u32).collect();
            let adv_rows: Vec<usize> = (0..=nm).collect();
            df.ingest_staged_taps(&self.nv, &adv_sids, &adv_pos, Some(&adv_rows), self.stream)?;
        }
        if nm < k {
            self.rollback_linear_verify_state(&[sid], &[nm], k)?;
        }
        Ok((toks_out, logits_out, nm))
    }

    /// Block-library Chunked Tensor Core Prefill for Continuous Batching Slot `sid` (`Qwen3.8 / Sparkle-1.x`):
    /// uses generalized Chunk-64 WY Tensor Core GDN + Paged Hopper WGMMA FlashAttention-3 (`B = 1..=64`).
    pub fn batch_prefill_chunk(
        &mut self,
        sid: usize,
        tokens: &[u32],
        compute_logits: bool,
    ) -> Result<Option<u32>, BackendError> {
        if self.pp_tail.is_some() {
            let m = tokens.len();
            let out_preq = self.batch_prefill_chunk_stage(sid, Some(tokens), m, false, (false, false))?;
            let bnd = self.download_boundary(m, out_preq)?;
            return match self.pp_tail.as_ref().unwrap().roundtrip(Q38PpCmd::BatchPrefillChunk {
                sid,
                m,
                compute_logits,
                spec: SampleSpec::default(),
                step_idx: 0,
                want_sampled: false,
                bnd,
            })? {
                Q38PpResp::BatchPrefillChunkOut { greedy, .. } => Ok(greedy),
                _ => Err(BackendError::Device("unexpected PP response to BatchPrefillChunk".into())),
            };
        }
        let m = tokens.len();
        if let Some(ref pool) = self.tp_pool {
            pool.arena.advance_epoch();
            pool.broadcast_async(|| Q38TpCmd::BatchPrefillChunk {
                sid,
                tokens: tokens.to_vec(),
                compute_logits,
            })?;
        }
        let _ = self.batch_prefill_chunk_stage(sid, Some(tokens), m, compute_logits, (false, false))?;
        if let Some(ref pool) = self.tp_pool {
            if !compute_logits {
                self.nv.drv.sync_stream(self.stream)?;
            }
            pool.wait_acks()?;
        }
        if compute_logits {
            Ok(Some(self.download_argmax(1)?[0]))
        } else {
            Ok(None)
        }
    }

    /// Amendment 8 A3.3: Teacher-forced step-by-step decode trajectory fidelity evaluator.
    /// Runs `items = [(prompt_tokens, teacher_tokens)]` in batched waves (`wave_batch`) through
    /// the exact live serving paged prefill + 1-token CUDA-graph decode path (`batch_step_exec`),
    /// recording exact full-vocab `log_softmax` top-20 and `probe_ids` probabilities at step `0`
    /// and every `stride` decode positions (`256, 512, ...`).
    pub fn eval_decode_trajectory_batch(
        &mut self,
        items: &[(&[u32], &[u32])],
        stride: usize,
        probe_ids: &[u32],
        wave_batch: usize,
    ) -> Result<Vec<Vec<crate::sampling::TrajectoryProbePoint>>, BackendError> {
        let stride = stride.max(1);
        let wb = wave_batch.clamp(1, self.logits_max_batch);
        let cap = self.batch_prepare_with_cap(wb)?;
        let wb = wb.min(cap).max(1);
        let vocab = self.cfg.vocab_size;
        let mut all_out: Vec<Vec<crate::sampling::TrajectoryProbePoint>> = vec![Vec::new(); items.len()];
        let mut row_buf = vec![0.0f32; wb * vocab];

        let mut base = 0usize;
        while base < items.len() {
            let end = (base + wb).min(items.len());
            let wave = &items[base..end];
            let nw = wave.len();
            let t0 = std::time::Instant::now();

            // 1. Reset slots and prefill prompts in canonical `prefill_chunk` slices, capturing step 0
            for (sid, &(prompt_toks, _)) in wave.iter().enumerate() {
                self.batch_reset_slot(sid)?;
                let mut off = 0usize;
                while off < prompt_toks.len() {
                    let take = (prompt_toks.len() - off).min(self.prefill_chunk);
                    let is_last = off + take == prompt_toks.len();
                    let _ = self.batch_prefill_chunk(sid, &prompt_toks[off..off + take], is_last)?;
                    off += take;
                }
                self.nv.drv.sync_stream(self.stream)?;
                self.nv.drv.download(self.d_logits, &mut row_buf[..vocab])?;
                all_out[base + sid].push(crate::sampling::summarize_logits_probe(
                    &row_buf[..vocab],
                    0,
                    probe_ids,
                ));
            }

            // 2. Step all active trajectories together through the exact 1-token decode path!
            let max_tlen = wave.iter().map(|&(_, tt)| tt.len()).max().unwrap_or(0);
            let mut active_sids: Vec<usize> = Vec::with_capacity(nw);
            let mut active_toks: Vec<u32> = Vec::with_capacity(nw);
            for step in 0..max_tlen.saturating_sub(1) {
                let next_pos = step + 1;
                active_sids.clear();
                active_toks.clear();
                for (sid, &(_, teacher)) in wave.iter().enumerate() {
                    if next_pos < teacher.len() {
                        active_sids.push(sid);
                        active_toks.push(teacher[step]);
                    }
                }
                if active_sids.is_empty() {
                    break;
                }
                let want_probe = next_pos % stride == 0;
                self.batch_step_exec(&active_sids, &active_toks, want_probe)?;
                if want_probe {
                    let b = active_sids.len();
                    self.nv.drv.sync_stream(self.stream)?;
                    self.nv.drv.download(self.d_logits, &mut row_buf[..b * vocab])?;
                    for (bi, &sid) in active_sids.iter().enumerate() {
                        let sl = &row_buf[bi * vocab..(bi + 1) * vocab];
                        all_out[base + sid].push(crate::sampling::summarize_logits_probe(
                            sl,
                            next_pos,
                            probe_ids,
                        ));
                    }
                    if next_pos % 2048 == 0 {
                        eprintln!(
                            "[eval-trajectory] wave {base}..{end}/{}: pos={next_pos}/{max_tlen} active={b} gdn_bf16={} ({:.1}s)",
                            items.len(),
                            self.gdn_state_bf16,
                            t0.elapsed().as_secs_f64()
                        );
                    }
                }
            }

            for sid in 0..nw {
                self.batch_reset_slot(sid)?;
            }
            eprintln!(
                "[eval-trajectory] finished wave {base}..{end}/{} (max_tlen={max_tlen}, gdn_bf16={}) in {:.1}s",
                items.len(),
                self.gdn_state_bf16,
                t0.elapsed().as_secs_f64()
            );
            base = end;
        }
        Ok(all_out)
    }

    /// Controller Note (2026-12-14, Item 3): Autoregressive generation over `items = [(prompt, max_new, spec, stop_ids)]`
    /// hashing the exact raw `f32` full-vocab logits at every generated position (`T=0` or seeded `T>0`).
    pub fn eval_generate_logits_sha_batch(
        &mut self,
        items: &[(&[u32], usize, SampleSpec, &[u32])],
        wave_batch: usize,
    ) -> Result<Vec<crate::sampling::GenLogitsShaResult>, BackendError> {
        let wb = wave_batch.clamp(1, self.logits_max_batch);
        let cap = self.batch_prepare_with_cap(wb)?;
        let wb = wb.min(cap).max(1);
        let vocab = self.cfg.vocab_size;
        let eos = self.cfg.eos_token_id;
        let pad_eos = self.cfg.pad_eos_token_id;
        let mut all_out: Vec<crate::sampling::GenLogitsShaResult> = (0..items.len())
            .map(|_| crate::sampling::GenLogitsShaResult {
                token_ids: Vec::new(),
                positions_hashed: 0,
                logits_sha256: String::new(),
                pos_logits_sha256: Vec::new(),
            })
            .collect();
        let mut row_buf = vec![0.0f32; wb * vocab];

        let mut base = 0usize;
        while base < items.len() {
            let end = (base + wb).min(items.len());
            let wave = &items[base..end];
            let nw = wave.len();
            let t0 = std::time::Instant::now();
            let mut cur_toks = vec![0u32; nw];
            let mut done = vec![false; nw];
            let mut hashers: Vec<cocoon_format::crypto::Sha256> =
                (0..nw).map(|_| cocoon_format::crypto::Sha256::new()).collect();

            // 1. Prefill each prompt in canonical chunks and hash/sample position 0
            for (sid, &(prompt_toks, max_new, spec, stop_ids)) in wave.iter().enumerate() {
                self.batch_reset_slot(sid)?;
                if max_new == 0 {
                    done[sid] = true;
                    continue;
                }
                let mut off = 0usize;
                let mut st0 = SampledToken::greedy_only(0);
                while off < prompt_toks.len() {
                    let take = (prompt_toks.len() - off).min(self.prefill_chunk);
                    let is_last = off + take == prompt_toks.len();
                    if let Some(st) = self.batch_prefill_chunk_sampled(sid, &prompt_toks[off..off + take], is_last, spec, 0)? {
                        st0 = st;
                    }
                    off += take;
                }
                self.nv.drv.sync_stream(self.stream)?;
                self.nv.drv.download(self.d_logits, &mut row_buf[..vocab])?;
                let d0 = crate::sampling::sha256_f32_logits(&row_buf[..vocab]);
                hashers[sid].update(&d0);
                let out_item = &mut all_out[base + sid];
                out_item.pos_logits_sha256.push(cocoon_format::crypto::hex_encode(&d0));
                out_item.positions_hashed += 1;
                let tok = st0.token_id;
                if tok == eos || tok == pad_eos || stop_ids.contains(&tok) {
                    done[sid] = true;
                } else {
                    out_item.token_ids.push(tok);
                    cur_toks[sid] = tok;
                    if out_item.token_ids.len() >= max_new {
                        done[sid] = true;
                    }
                }
            }

            // 2. Autoregressive batched decode steps hashing every active slot's raw F32 logits
            let mut active_sids: Vec<usize> = Vec::with_capacity(nw);
            let mut active_toks: Vec<u32> = Vec::with_capacity(nw);
            let mut active_specs: Vec<SampleSpec> = Vec::with_capacity(nw);
            let mut active_steps: Vec<u64> = Vec::with_capacity(nw);
            loop {
                active_sids.clear();
                active_toks.clear();
                active_specs.clear();
                active_steps.clear();
                for sid in 0..nw {
                    if !done[sid] {
                        active_sids.push(sid);
                        active_toks.push(cur_toks[sid]);
                        active_specs.push(wave[sid].2);
                        active_steps.push(all_out[base + sid].token_ids.len() as u64);
                    }
                }
                if active_sids.is_empty() {
                    break;
                }
                // Full logits required for SHA-256 hashing across every vocab position (bypass TP local-argmax).
                self.batch_step_exec(&active_sids, &active_toks, true)?;
                let sampled = self
                    .sampler
                    .as_mut()
                    .ok_or_else(|| BackendError::Device("sampler missing on final stage".into()))?
                    .sample_batch(
                        &self.nv,
                        self.stream,
                        self.d_logits,
                        self.d_am_vals,
                        self.d_am_idxs,
                        self.cfg.vocab_size,
                        &active_specs,
                        &active_steps,
                    )?;
                let b = active_sids.len();
                self.nv.drv.sync_stream(self.stream)?;
                self.nv.drv.download(self.d_logits, &mut row_buf[..b * vocab])?;
                for (bi, &sid) in active_sids.iter().enumerate() {
                    let sl = &row_buf[bi * vocab..(bi + 1) * vocab];
                    let dig = crate::sampling::sha256_f32_logits(sl);
                    hashers[sid].update(&dig);
                    let out_item = &mut all_out[base + sid];
                    out_item.pos_logits_sha256.push(cocoon_format::crypto::hex_encode(&dig));
                    out_item.positions_hashed += 1;
                    let tok = sampled[bi].token_id;
                    let (_, max_new, _, stop_ids) = wave[sid];
                    if tok == eos || tok == pad_eos || stop_ids.contains(&tok) {
                        done[sid] = true;
                    } else {
                        out_item.token_ids.push(tok);
                        cur_toks[sid] = tok;
                        if out_item.token_ids.len() >= max_new {
                            done[sid] = true;
                        }
                    }
                }
            }

            for (sid, h) in hashers.into_iter().enumerate() {
                all_out[base + sid].logits_sha256 = h.finalize_hex();
                self.batch_reset_slot(sid)?;
            }
            eprintln!(
                "[eval-gen-logits-sha/qwen38] wave {base}..{end}/{} done in {:.1}s",
                items.len(),
                t0.elapsed().as_secs_f64()
            );
            base = end;
        }
        Ok(all_out)
    }

    fn batch_prefill_chunk_stage(
        &mut self,
        sid: usize,
        tokens_opt: Option<&[u32]>,
        m: usize,
        compute_logits: bool,
        in_preq: (bool, bool),
    ) -> Result<(bool, bool), BackendError> {
        debug_assert!((1..=self.prefill_chunk).contains(&m));
        self.wait_aux_all()?;
        self.nv.set_exec_phase(cocoon_nv::ExecPhase::Prefill);
        let m_u32 = m as u32;
        let h = self.cfg.hidden_size;
        let h_u32 = h as u32;
        let i_u32 = self.cfg.intermediate_size as u32;
        let eps = self.cfg.rms_norm_eps;
        let n_layers = self.layers.len();
        let conv_dim = self.cfg.conv_dim() as u32;
        let v_dim = self.cfg.gdn_v_dim() as u32;
        let nk = self.cfg.linear_num_key_heads as u32;
        let nv_h = self.cfg.linear_num_value_heads as u32;
        let nq = self.cfg.num_attention_heads as u32;
        let nkv = self.cfg.num_key_value_heads as u32;
        let q_dim = self.cfg.q_dim() as u32;
        let kv_dim = self.cfg.kv_dim() as u32;
        let conv_stride = (3 * self.cfg.conv_dim() * 4) as u64;
        let gdn_stride = (self.cfg.linear_num_value_heads * 128 * 128 * if self.gdn_state_bf16 { 2 } else { 4 }) as u64;
        let sid_u64 = sid as u64;

        let pos = self.batch_slot_pos(sid);
        {
            let pkv = self
                .paged_kv
                .as_mut()
                .ok_or_else(|| BackendError::Shape("paged_kv not initialized".into()))?;
            pkv.ensure_tokens(&self.nv, sid, pos + m, self.stream)?;
        }

        if let Some(tokens) = tokens_opt {
            self.upload_embeddings_to_h(tokens)?;
        }
        let pos_u32 = pos as u32;
        self.nv.drv.upload_into_stream(self.d_pos, &[pos_u32], self.stream)?;
        self.nv.drv.upload_into_stream(self.d_single_sid, &[sid as u32], self.stream)?;

        let prof = self.pp_tail.is_none()
            && m >= 256
            && std::env::var("COCOON_Q38_PROF").ok().as_deref() == Some("1")
            && self.profile_once;
        if prof {
            self.profile_once = false;
        }
        let mut p_gdn_qkvz = 0.0f64;
        let mut p_gdn_ab = 0.0f64;
        let mut p_gdn_conv = 0.0f64;
        let mut p_gdn_wy = 0.0f64;
        let mut p_gdn_out = 0.0f64;
        let mut p_full_qkv = 0.0f64;
        let mut p_full_prep = 0.0f64;
        let mut p_full_wfa = 0.0f64;
        let mut p_full_o = 0.0f64;
        let mut p_norm = 0.0f64;
        let mut p_mlp = 0.0f64;
        let mark_t = |en: bool| -> Option<std::time::Instant> {
            if en {
                let _ = self.nv.drv.sync_stream(self.stream);
                Some(std::time::Instant::now())
            } else {
                None
            }
        };
        let add_t = |t0: Option<std::time::Instant>, acc: &mut f64| {
            if let Some(t) = t0 {
                let _ = self.nv.drv.sync_stream(self.stream);
                *acc += t.elapsed().as_secs_f64() * 1000.0;
            }
        };
        let t_all = mark_t(prof);

        let mut preq = if self.is_first_stage {
            let (first_xn, first_xb) = self.layer_attn_x_targets(0, m_u32);
            let t0 = mark_t(prof);
            let p = self.launch_res_norm_preq(
                self.d_h,
                0,
                self.layers[0].input_layernorm,
                first_xn,
                first_xb,
                self.d_xn,
                m_u32,
                h_u32,
                eps,
                self.layer_attn_is_nvfp4(0),
            )?;
            add_t(t0, &mut p_norm);
            p
        } else {
            in_preq
        };

        let pkv = self.paged_kv.as_ref().unwrap();
        let max_blocks = pkv.max_blocks_per_slot as u32;
        let slot_bt = pkv.slot_block_table_ptr(sid);
        let gdn_blk = GdnRecurrentBlock::new(nv_h, 128, 128);

        for l in 0..n_layers {
            if let Some(ref df) = self.dflash2 {
                if ((self.dflash2_prefill_skip_mask >> (sid & 63)) & 1) == 0 {
                    let cap_keep = m.min(df.max_tap_rows()).min(df.sliding_window());
                    let cap_drop = m - cap_keep;
                    let src = self.d_h + ((cap_drop * self.cfg.hidden_size * 4) as u64);
                    df.capture_target_tap(&self.nv, self.layer_start + l, src, false, cap_keep, self.stream)?;
                }
            }
            let next_norm = if l + 1 < n_layers {
                self.layers[l + 1].input_layernorm
            } else {
                self.final_norm
            };
            match (&self.layers[l].attn, &self.batch_layer_pools[l]) {
                (AttnWeights::Linear(lw), BatchLayerPool::Linear { d_conv_base, d_gdn_base }) => {
                    let d_conv = *d_conv_base + sid_u64 * conv_stride;
                    let d_gdn = *d_gdn_base + sid_u64 * gdn_stride;
                    let ab_forked = self.ab_overlap_enabled(m_u32);
                    if ab_forked {
                        self.nv.drv.record_event_on_stream(self.ev_aux_fork, self.stream)?;
                        self.nv.drv.stream_wait_event(self.stream_aux, self.ev_aux_fork)?;
                        self.launch_smalln_ab_on_stream(
                            self.d_xn,
                            preq.1,
                            lw.in_proj_a,
                            self.d_a,
                            lw.in_proj_b,
                            self.d_b,
                            m_u32,
                            nv_h,
                            h_u32,
                            self.stream_aux,
                        )?;
                        self.nv.drv.record_event_on_stream(self.ev_aux_join, self.stream_aux)?;
                    }
                    let t0 = mark_t(prof);
                    DenseLinearBlock::forward_multi3_gpu_preq_ktree(
                        &self.nv,
                        self.d_xn,
                        lw.in_proj_qkv,
                        self.d_qkv,
                        conv_dim,
                        lw.in_proj_z,
                        self.d_z,
                        v_dim,
                        None,
                        m_u32,
                        h_u32,
                        preq.0,
                        self.ktree_h_chunks(),
                        self.d_tp_chunk_out,
                        self.tp_chunk_out_bytes,
                        self.stream,
                    )?;
                    add_t(t0, &mut p_gdn_qkvz);
                    let t0 = mark_t(prof);
                    if !ab_forked {
                        self.launch_smalln_ab(
                            self.d_xn,
                            preq.1,
                            lw.in_proj_a,
                            self.d_a,
                            lw.in_proj_b,
                            self.d_b,
                            m_u32,
                            nv_h,
                            h_u32,
                        )?;
                    }
                    add_t(t0, &mut p_gdn_ab);
                    let t0 = mark_t(prof);
                    self.nv.launch_q4_conv1d_silu(self.d_qkv, d_conv, lw.conv1d_w, self.d_qkv_conv, m_u32, conv_dim, self.stream)?;
                    if ab_forked {
                        self.nv.drv.stream_wait_event(self.stream, self.ev_aux_join)?;
                    }
                    add_t(t0, &mut p_gdn_conv);
                    let t0 = mark_t(prof);
                    gdn_blk.forward_gpu_ex(
                        &self.nv,
                        self.d_qkv_conv,
                        self.d_a,
                        self.d_b,
                        lw.a_log,
                        lw.dt_bias,
                        d_gdn,
                        self.d_attn_tmp,
                        self.d_wy_scratch,
                        self.d_wy_decay,
                        m_u32,
                        nk,
                        self.gdn_state_bf16,
                        self.stream,
                    )?;
                    add_t(t0, &mut p_gdn_wy);
                    let t0 = mark_t(prof);
                    self.launch_gdn_norm_out(
                        self.d_attn_tmp,
                        self.d_z,
                        lw.norm_w,
                        lw.out_proj,
                        self.d_blk_out,
                        m_u32,
                        h_u32,
                        nv_h,
                        v_dim,
                        eps,
                    )?;
                    add_t(t0, &mut p_gdn_out);
                }
                (AttnWeights::Full(fw), BatchLayerPool::PagedFull { full_idx }) => {
                    let d_k_pool = pkv.d_k_pools[*full_idx];
                    let d_v_pool = pkv.d_v_pools[*full_idx];
                    let t0 = mark_t(prof);
                    DenseLinearBlock::forward_multi3_gpu_preq_ktree(
                        &self.nv,
                        self.d_xn,
                        fw.q_proj,
                        self.d_qproj,
                        2 * q_dim,
                        fw.k_proj,
                        self.d_k_in,
                        kv_dim,
                        Some((fw.v_proj, self.d_v_in, kv_dim)),
                        m_u32,
                        h_u32,
                        preq.0,
                        self.ktree_h_chunks(),
                        self.d_tp_chunk_out,
                        self.tp_chunk_out_bytes,
                        self.stream,
                    )?;
                    add_t(t0, &mut p_full_qkv);
                    let t0 = mark_t(prof);
                    self.nv.launch_q38_full_attn_prep_paged(
                        self.d_qproj,
                        self.d_k_in,
                        self.d_v_in,
                        fw.q_norm,
                        fw.k_norm,
                        self.d_rope_cos,
                        self.d_rope_sin,
                        self.d_q_split,
                        self.d_q_gate,
                        d_k_pool,
                        d_v_pool,
                        pkv.d_block_tables,
                        self.d_single_sid,
                        self.d_pos,
                        max_blocks,
                        m_u32,
                        nq,
                        nkv,
                        false,
                        eps,
                        self.stream,
                    )?;
                    add_t(t0, &mut p_full_prep);
                    let kv_rows = (pkv.num_phys_blocks * 64) as u32;
                    let t0 = mark_t(prof);
                    let fused_fp8_o = if let DenseWeight::Fp8 { d_w, d_s } = fw.o_proj {
                        if self.nv.launch_blocks_gqa_flash_prefill_paged_d256_quant_fp8(
                            self.d_q_split,
                            self.d_q_gate,
                            d_k_pool,
                            d_v_pool,
                            self.d_pos,
                            slot_bt,
                            0,
                            m_u32,
                            m_u32,
                            nq,
                            nkv,
                            kv_rows,
                            self.stream,
                        )? {
                            add_t(t0, &mut p_full_wfa);
                            let t1 = mark_t(prof);
                            self.nv.launch_q4_fp8_gemm_m8_accum_preq(
                                self.d_attn_out,
                                d_w,
                                d_s,
                                self.d_blk_out,
                                0,
                                m_u32,
                                h_u32,
                                q_dim,
                                true,
                                self.stream,
                            )?;
                            add_t(t1, &mut p_full_o);
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !fused_fp8_o {
                        self.nv.launch_blocks_gqa_flash_prefill_paged_d256_ex(
                            self.d_q_split,
                            self.d_q_gate,
                            d_k_pool,
                            d_v_pool,
                            self.d_attn_out,
                            self.d_pos,
                            slot_bt,
                            m_u32,
                            nq,
                            nkv,
                            kv_rows,
                            self.stream,
                        )?;
                        add_t(t0, &mut p_full_wfa);
                        let t1 = mark_t(prof);
                        self.launch_dense_ktree(self.d_attn_out, fw.o_proj, self.d_blk_out, m_u32, h_u32, q_dim, self.ktree_row_chunks(q_dim))?;
                        add_t(t1, &mut p_full_o);
                    }
                }
                _ => unreachable!("qwen38 batch pool layer type mismatch"),
            }
            self.tp_allreduce_blk(m, 2 * l)?;
            let mlp_nv4 = self.layer_mlp_is_nvfp4(l);
            let mlp_xn_opt = if self.layer_mlp_all_fp8(l) || (mlp_nv4 && self.nvfp4_fused_norm_active(m_u32)) {
                0
            } else {
                self.d_xn
            };
            let t0 = mark_t(prof);
            let mlp_preq = self.launch_res_norm_preq(
                self.d_h,
                self.d_blk_out,
                self.layers[l].post_attention_layernorm,
                mlp_xn_opt,
                0,
                self.d_xn,
                m_u32,
                h_u32,
                eps,
                mlp_nv4,
            )?;
            add_t(t0, &mut p_norm);
            let t0 = mark_t(prof);
            self.launch_mlp_block_preq(
                self.d_xn,
                self.layers[l].gate_proj,
                self.layers[l].up_proj,
                self.layers[l].down_proj,
                self.d_blk_out,
                m_u32,
                i_u32,
                h_u32,
                mlp_preq.0,
            )?;
            add_t(t0, &mut p_mlp);
            self.tp_allreduce_blk(m, 2 * l + 1)?;
            let (next_xn, next_xb) = self.layer_attn_x_targets(l + 1, m_u32);
            let t0 = mark_t(prof);
            preq = self.launch_res_norm_preq(
                self.d_h,
                self.d_blk_out,
                next_norm,
                next_xn,
                next_xb,
                self.d_xn,
                m_u32,
                h_u32,
                eps,
                self.layer_attn_is_nvfp4(l + 1),
            )?;
            add_t(t0, &mut p_norm);
        }
        if let Some(t) = t_all {
            let _ = self.nv.drv.sync_stream(self.stream);
            let tot = t.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[Q38 BATCH PREFILL M={m}] total={tot:.2}ms | norm={p_norm:.2} gdn(qkvz={p_gdn_qkvz:.2} ab={p_gdn_ab:.2} conv={p_gdn_conv:.2} wy={p_gdn_wy:.2} out={p_gdn_out:.2}) full(qkv={p_full_qkv:.2} prep={p_full_prep:.2} wfa={p_full_wfa:.2} o={p_full_o:.2}) mlp={p_mlp:.2}"
            );
        }

        if let Some(ref mut bt) = self.batch_graph_table {
            bt.slot_pos[sid] += m;
        }
        if compute_logits && self.is_last_stage {
            self.nv.set_exec_phase(cocoon_nv::ExecPhase::Decode);
            let last_ptr = self.d_xn + ((m - 1) * h * 4) as u64;
            self.launch_lm_head_and_argmax(last_ptr, 1, 2 * n_layers)?;
        }

        let skip_df = ((self.dflash2_prefill_skip_mask >> (sid & 63)) & 1) != 0;
        self.dflash2_prefill_skip_mask = 0;
        if let Some(ref mut df) = self.dflash2 {
            if !skip_df && sid < df.max_streams() {
                let cap_keep = m.min(df.max_tap_rows()).min(df.sliding_window());
                let cap_drop = m - cap_keep;
                let sids_m = vec![sid as u32; cap_keep];
                let pos_m: Vec<u32> = (0..cap_keep).map(|i| (pos + cap_drop + i) as u32).collect();
                let async_ingest = compute_logits
                    && cap_keep > 32
                    && self.is_last_stage
                    && !self.nv.use_hopper_wgmma
                    && self.pp_tail.is_none()
                    && {
                        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                        *ON.get_or_init(|| std::env::var("COCOON_Q38_ASYNC_DF_INGEST").ok().as_deref() != Some("0"))
                    };
                if async_ingest {
                    self.nv.drv.record_event_on_stream(self.ev_aux_fork, self.stream)?;
                    self.nv.drv.stream_wait_event(self.stream_aux, self.ev_aux_fork)?;
                    df.ingest_staged_taps(&self.nv, &sids_m, &pos_m, None, self.stream_aux)?;
                    self.nv.drv.record_event_on_stream(self.ev_df_ingest, self.stream_aux)?;
                    self.df_ingest_pending = true;
                } else {
                    df.ingest_staged_taps(&self.nv, &sids_m, &pos_m, None, self.stream)?;
                }
            }
        }
        Ok(preq)
    }

    pub fn batch_prefill_chunk_sampled(
        &mut self,
        sid: usize,
        tokens: &[u32],
        compute_logits: bool,
        spec: SampleSpec,
        step_idx: u64,
    ) -> Result<Option<SampledToken>, BackendError> {
        if self.pp_tail.is_some() {
            let m = tokens.len();
            let out_preq = self.batch_prefill_chunk_stage(sid, Some(tokens), m, false, (false, false))?;
            let bnd = self.download_boundary(m, out_preq)?;
            return match self.pp_tail.as_ref().unwrap().roundtrip(Q38PpCmd::BatchPrefillChunk {
                sid,
                m,
                compute_logits,
                spec,
                step_idx,
                want_sampled: true,
                bnd,
            })? {
                Q38PpResp::BatchPrefillChunkOut { sampled, .. } => Ok(sampled),
                _ => Err(BackendError::Device("unexpected PP response to BatchPrefillChunk".into())),
            };
        }
        let greedy = self.batch_prefill_chunk(sid, tokens, compute_logits)?;
        self.sam_pool.push_tokens(sid, tokens);
        if let Some(ref mut df) = self.dflash2 {
            df.record_context_tokens(sid, tokens);
        }
        if !compute_logits {
            return Ok(None);
        }
        if !spec.needs_lse() {
            if let Some(tid) = greedy {
                self.sam_pool.push_token(sid, tid);
                if let Some(ref mut df) = self.dflash2 {
                    df.record_context_token(sid, tid);
                }
            }
            return Ok(greedy.map(SampledToken::greedy_only));
        }
        let mut sampled = self
            .sampler
            .as_mut()
            .ok_or_else(|| BackendError::Device("sampler missing on final stage".into()))?
            .sample_batch(
                &self.nv,
                self.stream,
                self.d_logits,
                self.d_am_vals,
                self.d_am_idxs,
                self.cfg.vocab_size,
                &[spec],
                &[step_idx],
            )?;
        let out = sampled.pop();
        if let Some(ref st) = out {
            self.sam_pool.push_token(sid, st.token_id);
            if let Some(ref mut df) = self.dflash2 {
                df.record_context_token(sid, st.token_id);
            }
        }
        Ok(out)
    }

    /// Block-library Multi-Slot Packed Prefill for `Qwen3.8 / Sparkle-1.x`:
    /// Packs `items` (`sum(tokens.len()) <= self.prefill_chunk`) through every shared dense/MLP
    /// GEMM once while executing per-slot Conv1d/GDN/GQA slices identically -> 0-ULP bit-identical
    /// to per-slot `batch_prefill_chunk_sampled` with up to 64x fewer weight reads in bursts.
    pub fn batch_prefill_packed_sampled(
        &mut self,
        items: &[(usize, &[u32], bool, SampleSpec, u64)],
    ) -> Result<Vec<Option<SampledToken>>, BackendError> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        self.wait_aux_all()?;
        let m_tot: usize = items.iter().map(|it| it.1.len()).sum();
        if items.len() == 1 || items.len() > MAX_BATCH || m_tot == 0 || m_tot > self.prefill_chunk || self.dflash2.is_some() {
            let mut out = Vec::with_capacity(items.len());
            for &(sid, toks, cl, spec, step_idx) in items {
                out.push(self.batch_prefill_chunk_sampled(sid, toks, cl, spec, step_idx)?);
            }
            return Ok(out);
        }
        let mut seg_meta: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(items.len());
        let mut packed_toks: Vec<u32> = Vec::with_capacity(m_tot);
        let mut logit_flags: Vec<(bool, SampleSpec, u64)> = Vec::with_capacity(items.len());
        let mut row_off = 0usize;
        for &(sid, toks, cl, spec, step_idx) in items {
            let pos = self.batch_slot_pos(sid);
            seg_meta.push((sid, pos, row_off, toks.len()));
            logit_flags.push((cl, spec, step_idx));
            packed_toks.extend_from_slice(toks);
            row_off += toks.len();
        }
        if self.pp_tail.is_some() {
            let (out_preq, _) = self.batch_prefill_packed_stage(
                &seg_meta,
                Some(&packed_toks),
                &logit_flags,
                false,
                (false, false),
            )?;
            let bnd = self.download_boundary(m_tot, out_preq)?;
            return match self.pp_tail.as_ref().unwrap().roundtrip(Q38PpCmd::BatchPrefillPacked {
                seg_meta,
                logit_flags,
                bnd,
            })? {
                Q38PpResp::BatchPrefillPackedOut(out) => Ok(out),
                _ => Err(BackendError::Device("unexpected PP response to BatchPrefillPacked".into())),
            };
        }
        if let Some(ref pool) = self.tp_pool {
            let bool_flags: Vec<bool> = logit_flags.iter().map(|f| f.0).collect();
            pool.arena.advance_epoch();
            pool.broadcast_async(|| Q38TpCmd::BatchPrefillPacked {
                seg_meta: seg_meta.clone(),
                packed_toks: packed_toks.clone(),
                logit_flags: bool_flags.clone(),
            })?;
        }
        let (_, out) = self.batch_prefill_packed_stage(
            &seg_meta,
            Some(&packed_toks),
            &logit_flags,
            true,
            (false, false),
        )?;
        if let Some(ref pool) = self.tp_pool {
            if !logit_flags.iter().any(|f| f.0) {
                self.nv.drv.sync_stream(self.stream)?;
            }
            pool.wait_acks()?;
        }
        Ok(out)
    }

    fn batch_prefill_packed_stage(
        &mut self,
        seg_meta: &[(usize, usize, usize, usize)],
        packed_toks_opt: Option<&[u32]>,
        logit_flags: &[(bool, SampleSpec, u64)],
        run_logits: bool,
        in_preq: (bool, bool),
    ) -> Result<((bool, bool), Vec<Option<SampledToken>>), BackendError> {
        let m_tot: usize = seg_meta.iter().map(|s| s.3).sum();
        self.nv.set_exec_phase(cocoon_nv::ExecPhase::Prefill);
        let m_u32 = m_tot as u32;
        let h = self.cfg.hidden_size;
        let h_u32 = h as u32;
        let i_u32 = self.cfg.intermediate_size as u32;
        let eps = self.cfg.rms_norm_eps;
        let n_layers = self.layers.len();
        let conv_dim = self.cfg.conv_dim() as u32;
        let v_dim = self.cfg.gdn_v_dim() as u32;
        let nk = self.cfg.linear_num_key_heads as u32;
        let nv_h = self.cfg.linear_num_value_heads as u32;
        let nq = self.cfg.num_attention_heads as u32;
        let nkv = self.cfg.num_key_value_heads as u32;
        let q_dim = self.cfg.q_dim() as u32;
        let kv_dim = self.cfg.kv_dim() as u32;
        let conv_stride = (3 * self.cfg.conv_dim() * 4) as u64;
        let gdn_stride = (self.cfg.linear_num_value_heads * 128 * 128 * if self.gdn_state_bf16 { 2 } else { 4 }) as u64;

        let mut h_pos: Vec<u32> = Vec::with_capacity(seg_meta.len());
        let mut h_sids: Vec<u32> = Vec::with_capacity(seg_meta.len());
        for &(sid, pos, _ro, len) in seg_meta {
            {
                let pkv = self
                    .paged_kv
                    .as_mut()
                    .ok_or_else(|| BackendError::Shape("paged_kv not initialized".into()))?;
                pkv.ensure_tokens(&self.nv, sid, pos + len, self.stream)?;
            }
            h_pos.push(pos as u32);
            h_sids.push(sid as u32);
        }
        let mut h_wy_meta: Vec<u32> = Vec::with_capacity(seg_meta.len() * 4);
        let mut h_conv_meta: Vec<u32> = Vec::with_capacity(seg_meta.len() * 4);
        let mut wy_chunk_cursor = 0usize;
        let mut wy_max_chunks = 0usize;
        let mut conv_max_len = 0u32;
        let mut conv_all_ge3 = !seg_meta.is_empty();
        for &(sid, _pos, ro, len) in seg_meta {
            let nc = len.div_ceil(64);
            h_wy_meta.push(ro as u32);
            h_wy_meta.push(len as u32);
            h_wy_meta.push(wy_chunk_cursor as u32);
            h_wy_meta.push(sid as u32);
            h_conv_meta.push(sid as u32);
            h_conv_meta.push(ro as u32);
            h_conv_meta.push(len as u32);
            h_conv_meta.push(0u32);
            if len < 3 {
                conv_all_ge3 = false;
            }
            if (len as u32) > conv_max_len {
                conv_max_len = len as u32;
            }
            wy_chunk_cursor += nc;
            if nc > wy_max_chunks {
                wy_max_chunks = nc;
            }
        }
        let use_packed_wy = wy_chunk_cursor <= self.wy_chunks_cap && seg_meta.len() <= MAX_BATCH && wy_max_chunks > 0;
        let use_packed_conv = seg_meta.len() > 1 && seg_meta.len() <= MAX_BATCH && conv_all_ge3 && conv_max_len > 0;
        if let Some(packed_toks) = packed_toks_opt {
            self.upload_embeddings_to_h(packed_toks)?;
        }
        self.nv.drv.upload_into_stream(self.d_pack_pos, &h_pos, self.stream)?;
        self.nv.drv.upload_into_stream(self.d_pack_sids, &h_sids, self.stream)?;
        if seg_meta.len() <= MAX_BATCH && !h_wy_meta.is_empty() {
            self.nv.drv.upload_into_stream(self.d_wy_meta, &h_wy_meta, self.stream)?;
        }
        if use_packed_conv {
            self.nv.drv.upload_into_stream(self.d_conv_meta, &h_conv_meta, self.stream)?;
        }

        let mut preq = if self.is_first_stage {
            let (first_xn, first_xb) = self.layer_attn_x_targets(0, m_u32);
            self.launch_res_norm_preq(
                self.d_h,
                0,
                self.layers[0].input_layernorm,
                first_xn,
                first_xb,
                self.d_xn,
                m_u32,
                h_u32,
                eps,
                self.layer_attn_is_nvfp4(0),
            )?
        } else {
            in_preq
        };

        let pkv = self.paged_kv.as_ref().unwrap();
        let max_blocks = pkv.max_blocks_per_slot as u32;
        let gdn_blk = GdnRecurrentBlock::new(nv_h, 128, 128);

        for l in 0..n_layers {
            if let Some(ref df) = self.dflash2 {
                let any_df = seg_meta.iter().any(|&(s, _, _, _)| ((self.dflash2_prefill_skip_mask >> (s & 63)) & 1) == 0);
                if any_df {
                    if m_tot <= df.max_tap_rows() {
                        df.capture_target_tap(&self.nv, self.layer_start + l, self.d_h, false, m_tot, self.stream)?;
                    } else if seg_meta.len() == 1 {
                        let cap_keep = m_tot.min(df.max_tap_rows()).min(df.sliding_window());
                        let cap_drop = m_tot - cap_keep;
                        let src = self.d_h + ((cap_drop * h * 4) as u64);
                        df.capture_target_tap(&self.nv, self.layer_start + l, src, false, cap_keep, self.stream)?;
                    }
                }
            }
            let next_norm = if l + 1 < n_layers {
                self.layers[l + 1].input_layernorm
            } else {
                self.final_norm
            };
            match (&self.layers[l].attn, &self.batch_layer_pools[l]) {
                (AttnWeights::Linear(lw), BatchLayerPool::Linear { d_conv_base, d_gdn_base }) => {
                    let ab_forked = self.ab_overlap_enabled(m_u32);
                    if ab_forked {
                        self.nv.drv.record_event_on_stream(self.ev_aux_fork, self.stream)?;
                        self.nv.drv.stream_wait_event(self.stream_aux, self.ev_aux_fork)?;
                        self.launch_smalln_ab_on_stream(
                            self.d_xn,
                            preq.1,
                            lw.in_proj_a,
                            self.d_a,
                            lw.in_proj_b,
                            self.d_b,
                            m_u32,
                            nv_h,
                            h_u32,
                            self.stream_aux,
                        )?;
                        self.nv.drv.record_event_on_stream(self.ev_aux_join, self.stream_aux)?;
                    }
                    DenseLinearBlock::forward_multi3_gpu_preq_ktree(
                        &self.nv,
                        self.d_xn,
                        lw.in_proj_qkv,
                        self.d_qkv,
                        conv_dim,
                        lw.in_proj_z,
                        self.d_z,
                        v_dim,
                        None,
                        m_u32,
                        h_u32,
                        preq.0,
                        self.ktree_h_chunks(),
                        self.d_tp_chunk_out,
                        self.tp_chunk_out_bytes,
                        self.stream,
                    )?;
                    if !ab_forked {
                        self.launch_smalln_ab(
                            self.d_xn,
                            preq.1,
                            lw.in_proj_a,
                            self.d_a,
                            lw.in_proj_b,
                            self.d_b,
                            m_u32,
                            nv_h,
                            h_u32,
                        )?;
                    }
                    let conv_packed_ok = if use_packed_conv {
                        self.nv.launch_q4_conv1d_silu_packed_preloaded(
                            self.d_qkv,
                            *d_conv_base,
                            lw.conv1d_w,
                            self.d_qkv_conv,
                            self.d_conv_meta,
                            seg_meta.len() as u32,
                            conv_max_len,
                            conv_dim,
                            self.stream,
                        )?
                    } else {
                        false
                    };
                    if !conv_packed_ok {
                        for &(sid, _pos, ro, len) in seg_meta {
                            let d_conv = *d_conv_base + (sid as u64) * conv_stride;
                            let qkv_off = (ro * (conv_dim as usize) * 4) as u64;
                            let lu = len as u32;
                            self.nv.launch_q4_conv1d_silu(
                                self.d_qkv + qkv_off,
                                d_conv,
                                lw.conv1d_w,
                                self.d_qkv_conv + qkv_off,
                                lu,
                                conv_dim,
                                self.stream,
                            )?;
                        }
                    }
                    if ab_forked {
                        self.nv.drv.stream_wait_event(self.stream, self.ev_aux_join)?;
                    }
                    let packed_ok = if use_packed_wy {
                        gdn_blk.forward_packed_gpu_ex(
                            &self.nv,
                            self.d_qkv_conv,
                            self.d_a,
                            self.d_b,
                            lw.a_log,
                            lw.dt_bias,
                            *d_gdn_base,
                            self.d_attn_tmp,
                            self.d_wy_scratch,
                            self.d_wy_decay,
                            self.d_wy_meta,
                            seg_meta.len() as u32,
                            wy_max_chunks as u32,
                            nk,
                            self.gdn_state_bf16,
                            gdn_stride,
                            self.stream,
                        )?
                    } else {
                        false
                    };
                    if !packed_ok {
                        for &(sid, _pos, ro, len) in seg_meta {
                            let d_gdn = *d_gdn_base + (sid as u64) * gdn_stride;
                            let qkv_off = (ro * (conv_dim as usize) * 4) as u64;
                            let ab_off = (ro * (nv_h as usize) * 4) as u64;
                            let out_off = (ro * (v_dim as usize) * 4) as u64;
                            gdn_blk.forward_gpu_ex(
                                &self.nv,
                                self.d_qkv_conv + qkv_off,
                                self.d_a + ab_off,
                                self.d_b + ab_off,
                                lw.a_log,
                                lw.dt_bias,
                                d_gdn,
                                self.d_attn_tmp + out_off,
                                self.d_wy_scratch,
                                self.d_wy_decay,
                                len as u32,
                                nk,
                                self.gdn_state_bf16,
                                self.stream,
                            )?;
                        }
                    }
                    self.launch_gdn_norm_out(
                        self.d_attn_tmp,
                        self.d_z,
                        lw.norm_w,
                        lw.out_proj,
                        self.d_blk_out,
                        m_u32,
                        h_u32,
                        nv_h,
                        v_dim,
                        eps,
                    )?;
                }
                (AttnWeights::Full(fw), BatchLayerPool::PagedFull { full_idx }) => {
                    let d_k_pool = pkv.d_k_pools[*full_idx];
                    let d_v_pool = pkv.d_v_pools[*full_idx];
                    DenseLinearBlock::forward_multi3_gpu_preq_ktree(
                        &self.nv,
                        self.d_xn,
                        fw.q_proj,
                        self.d_qproj,
                        2 * q_dim,
                        fw.k_proj,
                        self.d_k_in,
                        kv_dim,
                        Some((fw.v_proj, self.d_v_in, kv_dim)),
                        m_u32,
                        h_u32,
                        preq.0,
                        self.ktree_h_chunks(),
                        self.d_tp_chunk_out,
                        self.tp_chunk_out_bytes,
                        self.stream,
                    )?;
                    let kv_rows = (pkv.num_phys_blocks * 64) as u32;
                    let use_fused_fp8_o = matches!(fw.o_proj, DenseWeight::Fp8 { .. })
                        && self.nv.can_blocks_gqa_flash_prefill_quant_fp8(m_u32, nq, nkv, kv_rows);
                    let mut max_seg_len = 0u32;
                    for (idx, &(sid, _pos, ro, len)) in seg_meta.iter().enumerate() {
                        let lu = len as u32;
                        if lu > max_seg_len {
                            max_seg_len = lu;
                        }
                        let qp_off = (ro * (2 * q_dim as usize) * 4) as u64;
                        let kv_off = (ro * (kv_dim as usize) * 4) as u64;
                        let q_off = (ro * (q_dim as usize) * 4) as u64;
                        let d_p = self.d_pack_pos + (idx * 4) as u64;
                        let d_s = self.d_pack_sids + (idx * 4) as u64;
                        self.nv.launch_q38_full_attn_prep_paged(
                            self.d_qproj + qp_off,
                            self.d_k_in + kv_off,
                            self.d_v_in + kv_off,
                            fw.q_norm,
                            fw.k_norm,
                            self.d_rope_cos,
                            self.d_rope_sin,
                            self.d_q_split + q_off,
                            self.d_q_gate + q_off,
                            d_k_pool,
                            d_v_pool,
                            pkv.d_block_tables,
                            d_s,
                            d_p,
                            max_blocks,
                            lu,
                            nq,
                            nkv,
                            false,
                            eps,
                            self.stream,
                        )?;
                        let _ = sid;
                    }
                    let packed_fa_ok = if seg_meta.len() > 1 && seg_meta.len() <= MAX_BATCH && max_seg_len > 0 {
                        self.nv.launch_blocks_gqa_flash_prefill_paged_d256_packed(
                            self.d_q_split,
                            self.d_q_gate,
                            d_k_pool,
                            d_v_pool,
                            self.d_attn_out,
                            self.d_pack_pos,
                            pkv.d_block_tables,
                            self.d_wy_meta,
                            seg_meta.len() as u32,
                            max_seg_len,
                            m_u32,
                            max_blocks,
                            nq,
                            nkv,
                            kv_rows,
                            use_fused_fp8_o,
                            self.stream,
                        )?
                    } else {
                        false
                    };
                    if !packed_fa_ok {
                        for (idx, &(sid, _pos, ro, len)) in seg_meta.iter().enumerate() {
                            let lu = len as u32;
                            let q_off = (ro * (q_dim as usize) * 4) as u64;
                            let d_p = self.d_pack_pos + (idx * 4) as u64;
                            let slot_bt = pkv.slot_block_table_ptr(sid);
                            if use_fused_fp8_o {
                                let ok = self.nv.launch_blocks_gqa_flash_prefill_paged_d256_quant_fp8(
                                    self.d_q_split + q_off,
                                    self.d_q_gate + q_off,
                                    d_k_pool,
                                    d_v_pool,
                                    d_p,
                                    slot_bt,
                                    ro,
                                    lu,
                                    m_u32,
                                    nq,
                                    nkv,
                                    kv_rows,
                                    self.stream,
                                )?;
                                debug_assert!(ok);
                            } else {
                                self.nv.launch_blocks_gqa_flash_prefill_paged_d256_ex(
                                    self.d_q_split + q_off,
                                    self.d_q_gate + q_off,
                                    d_k_pool,
                                    d_v_pool,
                                    self.d_attn_out + q_off,
                                    d_p,
                                    slot_bt,
                                    lu,
                                    nq,
                                    nkv,
                                    kv_rows,
                                    self.stream,
                                )?;
                            }
                        }
                    }
                    if use_fused_fp8_o {
                        if let DenseWeight::Fp8 { d_w, d_s } = fw.o_proj {
                            self.nv.launch_q4_fp8_gemm_m8_accum_preq(
                                self.d_attn_out,
                                d_w,
                                d_s,
                                self.d_blk_out,
                                0,
                                m_u32,
                                h_u32,
                                q_dim,
                                true,
                                self.stream,
                            )?;
                        }
                    } else {
                        self.launch_dense_ktree(self.d_attn_out, fw.o_proj, self.d_blk_out, m_u32, h_u32, q_dim, self.ktree_row_chunks(q_dim))?;
                    }
                }
                _ => unreachable!("qwen38 batch pool layer type mismatch"),
            }
            self.tp_allreduce_blk(m_tot, 2 * l)?;
            let mlp_nv4 = self.layer_mlp_is_nvfp4(l);
            let mlp_xn_opt = if self.layer_mlp_all_fp8(l) || (mlp_nv4 && self.nvfp4_fused_norm_active(m_u32)) {
                0
            } else {
                self.d_xn
            };
            let mlp_preq = self.launch_res_norm_preq(
                self.d_h,
                self.d_blk_out,
                self.layers[l].post_attention_layernorm,
                mlp_xn_opt,
                0,
                self.d_xn,
                m_u32,
                h_u32,
                eps,
                mlp_nv4,
            )?;
            self.launch_mlp_block_preq(
                self.d_xn,
                self.layers[l].gate_proj,
                self.layers[l].up_proj,
                self.layers[l].down_proj,
                self.d_blk_out,
                m_u32,
                i_u32,
                h_u32,
                mlp_preq.0,
            )?;
            self.tp_allreduce_blk(m_tot, 2 * l + 1)?;
            let (next_xn, next_xb) = self.layer_attn_x_targets(l + 1, m_u32);
            preq = self.launch_res_norm_preq(
                self.d_h,
                self.d_blk_out,
                next_norm,
                next_xn,
                next_xb,
                self.d_xn,
                m_u32,
                h_u32,
                eps,
                self.layer_attn_is_nvfp4(l + 1),
            )?;
        }

        if let Some(ref mut bt) = self.batch_graph_table {
            for &(sid, _pos, _ro, len) in seg_meta {
                bt.slot_pos[sid] += len;
            }
        }
        let mut out: Vec<Option<SampledToken>> = vec![None; logit_flags.len()];
        if run_logits && self.is_last_stage {
            let mut logit_indices: Vec<usize> = Vec::new();
            let mut specs: Vec<SampleSpec> = Vec::new();
            let mut step_idxs: Vec<u64> = Vec::new();
            let row_bytes = h * 4;
            for (idx, &(cl, spec, step_idx)) in logit_flags.iter().enumerate() {
                if cl {
                    let (_s, _p, ro, len) = seg_meta[idx];
                    let dst = self.d_blk_out + (logit_indices.len() * row_bytes) as u64;
                    let src = self.d_xn + ((ro + len - 1) * row_bytes) as u64;
                    self.nv.drv.copy_dtod_async(dst, src, row_bytes, self.stream)?;
                    logit_indices.push(idx);
                    specs.push(spec);
                    step_idxs.push(step_idx);
                }
            }

            if !logit_indices.is_empty() {
                self.nv.set_exec_phase(cocoon_nv::ExecPhase::Decode);
                let nl = logit_indices.len();
                self.launch_lm_head_and_argmax(self.d_blk_out, nl as u32, 2 * n_layers)?;
                if !self.tp_rank.as_ref().map_or(false, |tr| tr.rank != 0) {
                    let sampled = if specs.iter().any(|s| s.needs_lse()) {
                        self.sampler
                            .as_mut()
                            .ok_or_else(|| BackendError::Device("sampler missing on final stage".into()))?
                            .sample_batch(
                                &self.nv,
                                self.stream,
                                self.d_logits,
                                self.d_am_vals,
                                self.d_am_idxs,
                                self.cfg.vocab_size,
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
            }
        }

        let skip_mask = self.dflash2_prefill_skip_mask;
        self.dflash2_prefill_skip_mask = 0;
        if let Some(ref mut df) = self.dflash2 {
            let sw = df.sliding_window();
            let max_s = df.max_streams();
            let async_ok = run_logits
                && self.is_last_stage
                && !self.nv.use_hopper_wgmma
                && self.pp_tail.is_none()
                && self.tp_rank.is_none()
                && {
                    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    *ON.get_or_init(|| std::env::var("COCOON_Q38_ASYNC_DF_INGEST").ok().as_deref() != Some("0"))
                };
            if m_tot <= df.max_tap_rows() {
                let mut sids_v = Vec::new();
                let mut pos_v = Vec::new();
                let mut rows_v = Vec::new();
                for &(sid, start_pos, ro, len) in seg_meta {
                    if sid >= max_s || ((skip_mask >> (sid & 63)) & 1) != 0 {
                        continue;
                    }
                    let keep = len.min(sw);
                    let drop_n = len - keep;
                    for j in 0..keep {
                        sids_v.push(sid as u32);
                        pos_v.push((start_pos + drop_n + j) as u32);
                        rows_v.push(ro + drop_n + j);
                    }
                }
                if !sids_v.is_empty() {
                    if async_ok && sids_v.len() > 32 {
                        self.nv.drv.record_event_on_stream(self.ev_aux_fork, self.stream)?;
                        self.nv.drv.stream_wait_event(self.stream_aux, self.ev_aux_fork)?;
                        df.ingest_staged_taps(&self.nv, &sids_v, &pos_v, Some(&rows_v), self.stream_aux)?;
                        self.nv.drv.record_event_on_stream(self.ev_df_ingest, self.stream_aux)?;
                        self.df_ingest_pending = true;
                    } else {
                        df.ingest_staged_taps(&self.nv, &sids_v, &pos_v, Some(&rows_v), self.stream)?;
                    }
                }
            } else if seg_meta.len() == 1 {
                let (sid, start_pos, _ro, len) = seg_meta[0];
                if sid < max_s && ((skip_mask >> (sid & 63)) & 1) == 0 {
                    let cap_keep = len.min(df.max_tap_rows()).min(sw);
                    let cap_drop = len - cap_keep;
                    let sids_v = vec![sid as u32; cap_keep];
                    let pos_v: Vec<u32> = (0..cap_keep).map(|j| (start_pos + cap_drop + j) as u32).collect();
                    if async_ok && cap_keep > 32 {
                        self.nv.drv.record_event_on_stream(self.ev_aux_fork, self.stream)?;
                        self.nv.drv.stream_wait_event(self.stream_aux, self.ev_aux_fork)?;
                        df.ingest_staged_taps(&self.nv, &sids_v, &pos_v, None, self.stream_aux)?;
                        self.nv.drv.record_event_on_stream(self.ev_df_ingest, self.stream_aux)?;
                        self.df_ingest_pending = true;
                    } else {
                        df.ingest_staged_taps(&self.nv, &sids_v, &pos_v, None, self.stream)?;
                    }
                }
            }
        }
        Ok((preq, out))
    }

    /// Dedicated OS worker thread event loop for Tensor Parallel ranks `1..G-1`.
    fn tp_worker_loop(
        eng: &mut Qwen38Engine,
        rx_cmd: Receiver<Q38TpCmd>,
        tx_resp: Sender<Result<Q38TpResp, BackendError>>,
    ) {
        while let Ok(cmd) = rx_cmd.recv() {
            match cmd {
                Q38TpCmd::Shutdown => break,
                Q38TpCmd::ResetState => {
                    let r = eng.reset_state().map(|_| Q38TpResp::Ack);
                    let _ = tx_resp.send(r);
                }
                Q38TpCmd::BatchPrepare { req_max_batch } => {
                    let r = eng.batch_prepare_with_cap(req_max_batch).map(Q38TpResp::BatchPrepared);
                    let _ = tx_resp.send(r);
                }
                Q38TpCmd::BatchResetSlot { sid } => {
                    let r = eng
                        .batch_reset_slot(sid)
                        .and_then(|_| eng.nv.drv.sync_stream(eng.stream))
                        .map(|_| Q38TpResp::Ack);
                    let _ = tx_resp.send(r);
                }
                Q38TpCmd::BatchFreeSlot { sid } => {
                    eng.batch_free_slot(sid);
                    let _ = tx_resp.send(Ok(Q38TpResp::Ack));
                }
                Q38TpCmd::SingleForward {
                    tokens,
                    pos,
                    is_prefill,
                    save_recurrent,
                    compute_logits,
                    last_only_logits,
                } => {
                    let r = (|| -> Result<Q38TpResp, BackendError> {
                        let m = tokens.len();
                        eng.nv.set_exec_phase(if is_prefill {
                            cocoon_nv::ExecPhase::Prefill
                        } else {
                            cocoon_nv::ExecPhase::Decode
                        });
                        eng.cur_pos = pos;
                        eng.upload_embeddings_to_h(&tokens)?;
                        eng.nv.drv.upload_into_stream(eng.d_pos, &[pos as u32], eng.stream)?;
                        let can_graph = eng.use_graphs
                            && compute_logits
                            && (1..=4).contains(&m)
                            && ((m == 1 && !save_recurrent) || (m > 1 && save_recurrent && !last_only_logits));
                        if can_graph {
                            let slot = m - 1;
                            if eng.main_graphs[slot].is_none() {
                                eng.nv.drv.sync_stream(eng.stream)?;
                                eng.nv.drv.begin_capture(eng.stream)?;
                                let cap_res = eng.launch_main_forward_body(m, save_recurrent, true, m == 1);
                                let graph = eng.nv.drv.end_capture(eng.stream)?;
                                cap_res?;
                                let exec = eng.nv.drv.instantiate_graph(graph)?;
                                eng.nv.drv.destroy_graph(graph);
                                eng.main_graphs[slot] = Some(exec);
                            }
                            eng.nv.drv.launch_graph(eng.main_graphs[slot].unwrap(), eng.stream)?;
                        } else {
                            eng.launch_main_forward_body(m, save_recurrent, compute_logits, last_only_logits)?;
                        }
                        eng.cur_pos += m;
                        eng.nv.drv.sync_stream(eng.stream)?;
                        Ok(Q38TpResp::Ack)
                    })();
                    let _ = tx_resp.send(r);
                }
                Q38TpCmd::BatchStepExec {
                    sids,
                    tokens,
                    compute_logits,
                } => {
                    let r = eng
                        .batch_step_exec_local(&sids, Some(&tokens), compute_logits, (false, false))
                        .and_then(|_| eng.nv.drv.sync_stream(eng.stream))
                        .map(|_| Q38TpResp::Ack);
                    let _ = tx_resp.send(r);
                }
                Q38TpCmd::BatchStepExecGreedy { sids, tokens } => {
                    let r = eng
                        .batch_step_exec_local_ex(&sids, Some(&tokens), true, true, (false, false))
                        .and_then(|_| eng.download_argmax_val_idx(sids.len()))
                        .map(Q38TpResp::LocalArgmax);
                    let _ = tx_resp.send(r);
                }
                Q38TpCmd::BatchPrefillChunk {
                    sid,
                    tokens,
                    compute_logits,
                } => {
                    let m = tokens.len();
                    let r = eng
                        .batch_prefill_chunk_stage(sid, Some(&tokens), m, compute_logits, (false, false))
                        .and_then(|_| eng.nv.drv.sync_stream(eng.stream))
                        .map(|_| Q38TpResp::Ack);
                    let _ = tx_resp.send(r);
                }
                Q38TpCmd::BatchPrefillPacked {
                    seg_meta,
                    packed_toks,
                    logit_flags,
                } => {
                    let flags: Vec<(bool, SampleSpec, u64)> =
                        logit_flags.into_iter().map(|b| (b, SampleSpec::default(), 0)).collect();
                    let r = eng
                        .batch_prefill_packed_stage(&seg_meta, Some(&packed_toks), &flags, true, (false, false))
                        .and_then(|_| eng.nv.drv.sync_stream(eng.stream))
                        .map(|_| Q38TpResp::Ack);
                    let _ = tx_resp.send(r);
                }
            }
        }
    }

    /// Dedicated OS worker thread event loop for pipeline stages `1..G-1`.
    fn pp_worker_loop(
        stage: &mut Qwen38Engine,
        rx_me: Receiver<Q38PpCmd>,
        next_tx: Option<Sender<Q38PpCmd>>,
        tx_done: Sender<Result<Q38PpResp, BackendError>>,
    ) {
        let is_last = stage.is_last_stage;
        while let Ok(cmd) = rx_me.recv() {
            match cmd {
                Q38PpCmd::Shutdown => {
                    if let Some(ref ntx) = next_tx {
                        let _ = ntx.send(Q38PpCmd::Shutdown);
                    }
                    break;
                }
                Q38PpCmd::ResetState => {
                    if let Err(e) = stage.reset_state() {
                        let _ = tx_done.send(Err(e));
                        continue;
                    }
                    if let Some(ref ntx) = next_tx {
                        let _ = ntx.send(Q38PpCmd::ResetState);
                    } else {
                        let _ = tx_done.send(Ok(Q38PpResp::Ack));
                    }
                }
                Q38PpCmd::BatchPrepare { req_max_batch } => {
                    match stage.batch_prepare_with_cap(req_max_batch) {
                        Ok(cap) => {
                            let next_cap = req_max_batch.min(cap);
                            if let Some(ref ntx) = next_tx {
                                let _ = ntx.send(Q38PpCmd::BatchPrepare { req_max_batch: next_cap });
                            } else {
                                let _ = tx_done.send(Ok(Q38PpResp::BatchPrepared(next_cap)));
                            }
                        }
                        Err(e) => {
                            let _ = tx_done.send(Err(e));
                        }
                    }
                }
                Q38PpCmd::BatchResetSlot { sid } => {
                    if let Err(e) = stage.batch_reset_slot(sid) {
                        let _ = tx_done.send(Err(e));
                        continue;
                    }
                    if let Some(ref ntx) = next_tx {
                        let _ = ntx.send(Q38PpCmd::BatchResetSlot { sid });
                    } else {
                        let _ = tx_done.send(Ok(Q38PpResp::Ack));
                    }
                }
                Q38PpCmd::BatchFreeSlot { sid } => {
                    stage.batch_free_slot(sid);
                    if let Some(ref ntx) = next_tx {
                        let _ = ntx.send(Q38PpCmd::BatchFreeSlot { sid });
                    } else {
                        let _ = tx_done.send(Ok(Q38PpResp::Ack));
                    }
                }
                Q38PpCmd::SingleForward {
                    m,
                    pos,
                    is_prefill,
                    save_recurrent,
                    compute_logits,
                    last_only_logits,
                    want_raw_logits,
                    sample_spec,
                    bnd,
                } => {
                    let res = (|| -> Result<Option<(Q38BoundaryData, Q38PpResp)>, BackendError> {
                        stage.nv.set_exec_phase(if is_prefill {
                            cocoon_nv::ExecPhase::Prefill
                        } else {
                            cocoon_nv::ExecPhase::Decode
                        });
                        let in_preq = stage.upload_boundary(&bnd)?;
                        stage.nv.drv.upload_into_stream(stage.d_pos, &[pos as u32], stage.stream)?;
                        let out_preq = stage.launch_main_forward_body_ex(
                            m,
                            save_recurrent,
                            is_last && compute_logits,
                            last_only_logits,
                            in_preq,
                        )?;
                        stage.cur_pos = pos + m;
                        if !is_last {
                            let next_bnd = stage.download_boundary(m, out_preq)?;
                            Ok(Some((next_bnd, Q38PpResp::Ack)))
                        } else {
                            let greedy_ids = if compute_logits && !want_raw_logits && sample_spec.is_none() {
                                let n_out = if last_only_logits { 1 } else { m };
                                stage.download_argmax(n_out)?
                            } else {
                                Vec::new()
                            };
                            let raw_logits = if compute_logits && want_raw_logits {
                                stage.nv.drv.sync_stream(stage.stream)?;
                                let mut logits = vec![0.0f32; stage.cfg.vocab_size];
                                stage.nv.drv.download(stage.d_logits, &mut logits)?;
                                Some(logits)
                            } else {
                                None
                            };
                            let sampled = if compute_logits {
                                if let Some((spec, step_idx)) = sample_spec {
                                    if spec.needs_lse() {
                                        stage
                                            .sampler
                                            .as_mut()
                                            .ok_or_else(|| BackendError::Device("sampler missing".into()))?
                                            .sample_batch(
                                                &stage.nv,
                                                stage.stream,
                                                stage.d_logits,
                                                stage.d_am_vals,
                                                stage.d_am_idxs,
                                                stage.cfg.vocab_size,
                                                &[spec],
                                                &[step_idx],
                                            )?
                                            .pop()
                                    } else {
                                        Some(SampledToken::greedy_only(stage.download_argmax(1)?[0]))
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            Ok(Some((
                                Q38BoundaryData {
                                    h_f32: Vec::new(),
                                    xn_f32: Vec::new(),
                                    preq: (false, false),
                                    xq_u8: Vec::new(),
                                    xs_f32: Vec::new(),
                                    xb_u16: Vec::new(),
                                },
                                Q38PpResp::SingleOut {
                                    greedy_ids,
                                    raw_logits,
                                    sampled,
                                },
                            )))
                        }
                    })();
                    match res {
                        Ok(Some((next_bnd, resp))) => {
                            if let Some(ref ntx) = next_tx {
                                let _ = ntx.send(Q38PpCmd::SingleForward {
                                    m,
                                    pos,
                                    is_prefill,
                                    save_recurrent,
                                    compute_logits,
                                    last_only_logits,
                                    want_raw_logits,
                                    sample_spec,
                                    bnd: next_bnd,
                                });
                            } else {
                                let _ = tx_done.send(Ok(resp));
                            }
                        }
                        Ok(None) => {}
                        Err(e) => {
                            let _ = tx_done.send(Err(e));
                        }
                    }
                }
                Q38PpCmd::BatchStepMicro {
                    micro_idx,
                    sids,
                    compute_logits,
                    specs,
                    step_idxs,
                    want_sampled,
                    bnd,
                } => {
                    let res = (|| -> Result<(Option<Q38BoundaryData>, Option<Q38PpResp>), BackendError> {
                        let in_preq = stage.upload_boundary(&bnd)?;
                        let out_preq = stage.batch_step_exec_local(
                            &sids,
                            None,
                            is_last && compute_logits,
                            in_preq,
                        )?;
                        if !is_last {
                            let next_bnd = stage.download_boundary(sids.len(), out_preq)?;
                            Ok((Some(next_bnd), None))
                        } else if want_sampled {
                            let sampled = stage
                                .sampler
                                .as_mut()
                                .ok_or_else(|| BackendError::Device("sampler missing".into()))?
                                .sample_batch(
                                    &stage.nv,
                                    stage.stream,
                                    stage.d_logits,
                                    stage.d_am_vals,
                                    stage.d_am_idxs,
                                    stage.cfg.vocab_size,
                                    &specs,
                                    &step_idxs,
                                )?;
                            Ok((
                                None,
                                Some(Q38PpResp::BatchStepMicroOut {
                                    micro_idx,
                                    greedy_ids: Vec::new(),
                                    sampled,
                                }),
                            ))
                        } else {
                            let greedy_ids = if compute_logits {
                                stage.download_argmax(sids.len())?
                            } else {
                                Vec::new()
                            };
                            Ok((
                                None,
                                Some(Q38PpResp::BatchStepMicroOut {
                                    micro_idx,
                                    greedy_ids,
                                    sampled: Vec::new(),
                                }),
                            ))
                        }
                    })();
                    match res {
                        Ok((Some(next_bnd), _)) => {
                            if let Some(ref ntx) = next_tx {
                                let _ = ntx.send(Q38PpCmd::BatchStepMicro {
                                    micro_idx,
                                    sids,
                                    compute_logits,
                                    specs,
                                    step_idxs,
                                    want_sampled,
                                    bnd: next_bnd,
                                });
                            }
                        }
                        Ok((_, Some(resp))) => {
                            let _ = tx_done.send(Ok(resp));
                        }
                        Ok((None, None)) => {}
                        Err(e) => {
                            let _ = tx_done.send(Err(e));
                        }
                    }
                }
                Q38PpCmd::BatchPrefillChunk {
                    sid,
                    m,
                    compute_logits,
                    spec,
                    step_idx,
                    want_sampled,
                    bnd,
                } => {
                    let res = (|| -> Result<(Option<Q38BoundaryData>, Option<Q38PpResp>), BackendError> {
                        let in_preq = stage.upload_boundary(&bnd)?;
                        let out_preq = stage.batch_prefill_chunk_stage(
                            sid,
                            None,
                            m,
                            is_last && compute_logits,
                            in_preq,
                        )?;
                        if !is_last {
                            let next_bnd = stage.download_boundary(m, out_preq)?;
                            Ok((Some(next_bnd), None))
                        } else if !compute_logits {
                            Ok((
                                None,
                                Some(Q38PpResp::BatchPrefillChunkOut {
                                    greedy: None,
                                    sampled: None,
                                }),
                            ))
                        } else if want_sampled && spec.needs_lse() {
                            let sampled = stage
                                .sampler
                                .as_mut()
                                .ok_or_else(|| BackendError::Device("sampler missing".into()))?
                                .sample_batch(
                                    &stage.nv,
                                    stage.stream,
                                    stage.d_logits,
                                    stage.d_am_vals,
                                    stage.d_am_idxs,
                                    stage.cfg.vocab_size,
                                    &[spec],
                                    &[step_idx],
                                )?
                                .pop();
                            Ok((
                                None,
                                Some(Q38PpResp::BatchPrefillChunkOut {
                                    greedy: sampled.as_ref().map(|s| s.token_id),
                                    sampled,
                                }),
                            ))
                        } else {
                            let tok = stage.download_argmax(1)?[0];
                            Ok((
                                None,
                                Some(Q38PpResp::BatchPrefillChunkOut {
                                    greedy: Some(tok),
                                    sampled: Some(SampledToken::greedy_only(tok)),
                                }),
                            ))
                        }
                    })();
                    match res {
                        Ok((Some(next_bnd), _)) => {
                            if let Some(ref ntx) = next_tx {
                                let _ = ntx.send(Q38PpCmd::BatchPrefillChunk {
                                    sid,
                                    m,
                                    compute_logits,
                                    spec,
                                    step_idx,
                                    want_sampled,
                                    bnd: next_bnd,
                                });
                            }
                        }
                        Ok((_, Some(resp))) => {
                            let _ = tx_done.send(Ok(resp));
                        }
                        Ok((None, None)) => {}
                        Err(e) => {
                            let _ = tx_done.send(Err(e));
                        }
                    }
                }
                Q38PpCmd::BatchPrefillPacked {
                    seg_meta,
                    logit_flags,
                    bnd,
                } => {
                    let res = (|| -> Result<(Option<Q38BoundaryData>, Option<Q38PpResp>), BackendError> {
                        let m_tot: usize = seg_meta.iter().map(|s| s.3).sum();
                        let in_preq = stage.upload_boundary(&bnd)?;
                        let (out_preq, out) = stage.batch_prefill_packed_stage(
                            &seg_meta,
                            None,
                            &logit_flags,
                            is_last,
                            in_preq,
                        )?;
                        if !is_last {
                            let next_bnd = stage.download_boundary(m_tot, out_preq)?;
                            Ok((Some(next_bnd), None))
                        } else {
                            Ok((None, Some(Q38PpResp::BatchPrefillPackedOut(out))))
                        }
                    })();
                    match res {
                        Ok((Some(next_bnd), _)) => {
                            if let Some(ref ntx) = next_tx {
                                let _ = ntx.send(Q38PpCmd::BatchPrefillPacked {
                                    seg_meta,
                                    logit_flags,
                                    bnd: next_bnd,
                                });
                            }
                        }
                        Ok((_, Some(resp))) => {
                            let _ = tx_done.send(Ok(resp));
                        }
                        Ok((None, None)) => {}
                        Err(e) => {
                            let _ = tx_done.send(Err(e));
                        }
                    }
                }
            }
        }
    }

    /// Continuous Batch-Invariant Multi-Request Generation (`B = 1..=64`) for Dense `Qwen3.8 / Sparkle-1.x`.
    pub fn generate_batch(
        &mut self,
        reqs: &[(&[u32], usize, &[u32])],
    ) -> Result<(Vec<BatchGenResult>, f64), BackendError> {
        let n_req = reqs.len();
        if n_req == 0 || n_req > MAX_BATCH {
            return Err(BackendError::Shape(format!("batch size {n_req} must be in 1..={MAX_BATCH}")));
        }
        let cap = self.batch_prepare_with_cap(n_req)?;
        if n_req > cap {
            return Err(BackendError::Shape(format!("batch size {n_req} exceeds allocated cap {cap}")));
        }
        for sid in 0..n_req {
            if reqs[sid].0.is_empty() {
                return Err(BackendError::Shape("empty prompt in batch".into()));
            }
            if reqs[sid].0.len() + reqs[sid].1 + 4 >= self.max_seq {
                return Err(BackendError::Shape("batch prompt + max_new exceeds max_seq".into()));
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
        let mut in_think: Vec<bool> = reqs.iter().map(|r| r.0.last() == Some(&248068)).collect();
        let mut think_cnt = vec![0usize; n_req];
        let mut done = vec![false; n_req];
        let think_budget = self.think_budget;
        let eos = self.cfg.eos_token_id;
        let pad_eos = self.cfg.pad_eos_token_id;

        let apply_horizon = |tok: u32, in_th: &mut bool, th_cnt: &mut usize| -> u32 {
            if tok == 248068 { *in_th = true; *th_cnt = 0; }
            else if tok == 248069 { *in_th = false; }
            else if *in_th {
                *th_cnt += 1;
                if let Some(cap) = think_budget {
                    if *th_cnt >= cap {
                        *in_th = false;
                        return 248069;
                    }
                }
            }
            tok
        };

        // 1. Chunked Tensor Core Prefill per slot (canonical chunks, 0-ULP batch invariant)
        let pc = self.prefill_chunk;
        for sid in 0..n_req {
            let prompt = reqs[sid].0;
            let mut off = 0usize;
            let mut first_pred = 0u32;
            while off < prompt.len() {
                let take = pc.min(prompt.len() - off);
                let is_last = off + take == prompt.len();
                if let Some(tok) = self.batch_prefill_chunk(sid, &prompt[off..off + take], is_last)? {
                    first_pred = tok;
                }
                off += take;
            }
            results[sid].prefill_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
            let max_new = reqs[sid].1;
            if max_new == 0 {
                done[sid] = true;
                continue;
            }
            let t = apply_horizon(first_pred, &mut in_think[sid], &mut think_cnt[sid]);
            if t == eos || t == pad_eos || reqs[sid].2.contains(&t) {
                done[sid] = true;
            } else {
                results[sid].token_ids.push(t);
                cur_toks[sid] = t;
                if results[sid].token_ids.len() >= max_new {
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
                let t = apply_horizon(preds[bi], &mut in_think[sid], &mut think_cnt[sid]);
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
    fn test_modelopt_per_tensor_fp8_broadcast_dequant() {
        let (n, k) = (128usize, 128usize);
        // 0x38 in E4M3FN = 1.0, 0xB8 = -1.0
        let w_fp8: Vec<u8> = (0..n * k).map(|i| if i % 2 == 0 { 0x38 } else { 0xB8 }).collect();
        let scale = 0.0025f32;
        let scales = vec![scale; (n / 128) * (k / 128)];
        let bf16 = dequant_fp8_b128_to_bf16(&w_fp8, &scales, n, k);
        assert_eq!(bf16.len(), n * k * 2);
        let f0 = f32::from_bits((u16::from_le_bytes([bf16[0], bf16[1]]) as u32) << 16);
        let f1 = f32::from_bits((u16::from_le_bytes([bf16[2], bf16[3]]) as u32) << 16);
        assert!((f0 - scale).abs() < 1e-4, "f0={f0}");
        assert!((f1 + scale).abs() < 1e-4, "f1={f1}");
    }
}
