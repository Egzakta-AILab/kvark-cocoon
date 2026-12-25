//! Configuration, shard reader, PLE table, and weight/state types for locks::qwen4_exp.

use cocoon_core::BackendError;
use cocoon_format::json::parse_json;
use cocoon_format::safetensors::{read_exact_at_file, SafeDtype, SafeTensorEntry, SafeTensorsShard};
use cocoon_nv::driver::CuDevicePtr;
use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

/// Parsed configuration for a generalized `qwen4_exp_text` model (`Qwen3.8-Flash-Next`, etc.).
#[derive(Debug, Clone)]
pub struct Qwen4ExpConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub mrope_interleaved: bool,
    pub eos_token_id: u32,
    pub pad_eos_token_id: u32,
    pub norm_topk_prob: bool,
    pub layer_types: Vec<bool>, // true = linear_attention, false = full_attention
    pub ple_layer_idx: Option<usize>,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ple_embed_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub indexer_head_dim: usize,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
}

impl Qwen4ExpConfig {
    /// Detect generalized `qwen4_exp` models other than the legacy `Qwen4-35B-A3B` (`H=2048, E=256`).
    pub fn is_qwen4_exp_next_dir(dir: &Path) -> bool {
        let p = dir.join("config.json");
        let Ok(txt) = fs::read_to_string(p) else {
            return false;
        };
        if !txt.contains("\"qwen4_exp\"") {
            return false;
        }
        let Ok(root) = parse_json(&txt) else {
            return false;
        };
        let tc = root.get("text_config").unwrap_or(&root);
        let h = tc.get("hidden_size").and_then(|v| v.as_u64()).unwrap_or(2048);
        let ne = tc.get("num_experts").and_then(|v| v.as_u64()).unwrap_or(256);
        h != 2048 || ne != 256
    }

    pub fn from_dir(dir: &Path) -> Result<Self, BackendError> {
        let cfg_txt = fs::read_to_string(dir.join("config.json"))
            .map_err(|e| BackendError::Device(format!("read config.json: {e}")))?;
        Self::from_json_str(&cfg_txt)
    }

    pub fn from_json_str(cfg_txt: &str) -> Result<Self, BackendError> {
        let root = parse_json(cfg_txt)
            .map_err(|e| BackendError::Shape(format!("parse config.json: {e}")))?;
        let tc = root.get("text_config").unwrap_or(&root);

        let get_u = |k: &str, def: usize| -> usize {
            tc.get(k).and_then(|v| v.as_u64()).map(|x| x as usize).unwrap_or(def)
        };
        let get_f = |k: &str, def: f64| -> f64 {
            tc.get(k).and_then(|v| v.as_f64()).unwrap_or(def)
        };

        let hidden_size = get_u("hidden_size", 2560);
        let num_hidden_layers = get_u("num_hidden_layers", 48);
        let hc_count = get_u("hc_count", 4);
        let hc_lowrank = get_u("hc_lowrank", 320);
        let num_attention_heads = get_u("num_attention_heads", 24);
        let num_key_value_heads = get_u("num_key_value_heads", 2);
        let head_dim = get_u("head_dim", 256);
        let linear_num_key_heads = get_u("linear_num_key_heads", 16);
        let linear_num_value_heads = get_u("linear_num_value_heads", 48);
        let linear_key_head_dim = get_u("linear_key_head_dim", 128);
        let linear_value_head_dim = get_u("linear_value_head_dim", 128);
        let linear_conv_kernel_dim = get_u("linear_conv_kernel_dim", 4);
        let num_experts = get_u("num_experts", 512);
        let num_experts_per_tok = get_u("num_experts_per_tok", 10);
        let moe_intermediate_size = get_u("moe_intermediate_size", 640);
        let shared_expert_intermediate_size = get_u("shared_expert_intermediate_size", 640);
        let vocab_size = get_u("vocab_size", 248320);
        let rms_norm_eps = get_f("rms_norm_eps", 1e-6) as f32;

        let rp = tc.get("rope_parameters");
        let rope_theta = rp
            .and_then(|r| r.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .unwrap_or_else(|| get_f("rope_theta", 10_000_000.0));
        let partial_rotary_factor = rp
            .and_then(|r| r.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
            .unwrap_or_else(|| get_f("partial_rotary_factor", 0.25));
        let mrope_interleaved = rp
            .and_then(|r| r.get("mrope_interleaved"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let eos_token_id = tc
            .get("eos_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(248044) as u32;
        let pad_eos_token_id = 248046u32; // `<|im_end|>`
        let norm_topk_prob = tc
            .get("norm_topk_prob")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let full_interval = get_u("full_attention_interval", 4).max(1);
        let mut layer_types = Vec::with_capacity(num_hidden_layers);
        if let Some(arr) = tc.get("layer_types").and_then(|v| v.as_arr()) {
            for item in arr {
                layer_types.push(item.as_str() != Some("full_attention"));
            }
        }
        while layer_types.len() < num_hidden_layers {
            let l = layer_types.len();
            layer_types.push((l + 1) % full_interval != 0);
        }

        let ple_layer_idx = tc
            .get("ple_layer_ids")
            .and_then(|v| v.as_arr())
            .and_then(|arr| arr.first())
            .and_then(|v| v.as_u64())
            .and_then(|id| (id as usize).checked_sub(1));

        let ngram_size = get_u("ngram_size", 3);
        let heads_per_ngram = get_u("heads_per_ngram", 8);
        let ple_embed_dim = get_u("ple_embed_dim", hidden_size);
        let indexer_budget = get_u("indexer_budget", 2048);
        let indexer_compress_ratio = get_u("indexer_compress_ratio", 4);
        let indexer_head_dim = get_u("indexer_head_dim", 128);
        let indexer_n_heads = get_u("indexer_n_heads", 4);
        let indexer_kv_heads = get_u("indexer_kv_heads", 1);

        Ok(Self {
            hidden_size,
            num_hidden_layers,
            hc_count,
            hc_lowrank,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            vocab_size,
            rms_norm_eps,
            rope_theta,
            partial_rotary_factor,
            mrope_interleaved,
            eos_token_id,
            pad_eos_token_id,
            norm_topk_prob,
            layer_types,
            ple_layer_idx,
            ngram_size,
            heads_per_ngram,
            ple_embed_dim,
            indexer_budget,
            indexer_compress_ratio,
            indexer_head_dim,
            indexer_n_heads,
            indexer_kv_heads,
        })
    }

    #[inline]
    pub fn hc_dim(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    #[inline]
    pub fn qkv_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim * 2
            + self.linear_num_value_heads * self.linear_value_head_dim
    }

    #[inline]
    pub fn gdn_v_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    #[inline]
    pub fn full_q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    #[inline]
    pub fn full_kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    #[inline]
    pub fn total_ple_heads(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }
}

pub(super) fn e4m3_byte_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let mant = (b & 0x07) as i32;
    if exp == 0x0F && mant == 0x07 {
        return 0.0;
    }
    if exp == 0 {
        sign * (mant as f32) * 2.0f32.powi(-9)
    } else {
        sign * (1.0 + (mant as f32) / 8.0) * 2.0f32.powi(exp - 7)
    }
}

pub(super) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// SafeTensors multi-shard repository for `blocks::qwen4_exp`.
pub(super) struct BlockShardRepo {
    pub(super) paths: Vec<PathBuf>,
    pub(super) shards: Vec<SafeTensorsShard>,
    pub(super) files: Vec<File>,
    pub(super) index: HashMap<String, (usize, SafeTensorEntry)>,
}

impl BlockShardRepo {
    pub(super) fn open(dir: &Path) -> Result<Self, BackendError> {
        let mut paths: Vec<PathBuf> = fs::read_dir(dir)
            .map_err(|e| BackendError::Device(format!("read_dir {}: {e}", dir.display())))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            return Err(BackendError::Device(format!(
                "No .safetensors files in {}",
                dir.display()
            )));
        }
        let mut shards = Vec::with_capacity(paths.len());
        let mut files = Vec::with_capacity(paths.len());
        let mut index = HashMap::new();
        for (i, p) in paths.iter().enumerate() {
            let sh = SafeTensorsShard::open_header(p)
                .map_err(|e| BackendError::Device(format!("open {}: {e}", p.display())))?;
            let f = File::open(p)
                .map_err(|e| BackendError::Device(format!("open file {}: {e}", p.display())))?;
            for (k, v) in &sh.tensors {
                index.insert(k.clone(), (i, v.clone()));
            }
            shards.push(sh);
            files.push(f);
        }
        Ok(Self { paths, shards, files, index })
    }

    pub(super) fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub(super) fn entry(&self, name: &str) -> Result<(usize, &SafeTensorEntry), BackendError> {
        self.index
            .get(name)
            .map(|(i, e)| (*i, e))
            .ok_or_else(|| BackendError::Shape(format!("Missing tensor '{name}'")))
    }

    pub(super) fn read_bytes(&self, name: &str) -> Result<(Vec<u8>, SafeTensorEntry), BackendError> {
        let (i, e) = self.entry(name)?;
        let e = e.clone();
        let bytes = self.shards[i]
            .read_raw_from_file(&self.files[i], &e)
            .map_err(|err| BackendError::Device(format!("read '{name}': {err}")))?;
        Ok((bytes, e))
    }

    pub(super) fn read_f32_scalar(&self, name: &str) -> Result<f32, BackendError> {
        let (bytes, e) = self.read_bytes(name)?;
        match e.dtype {
            SafeDtype::F32 => {
                if bytes.len() < 4 {
                    return Err(BackendError::Shape(format!("'{name}' F32 scalar too short")));
                }
                Ok(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            }
            SafeDtype::BF16 => {
                if bytes.len() < 2 {
                    return Err(BackendError::Shape(format!("'{name}' BF16 scalar too short")));
                }
                Ok(bf16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])))
            }
            _ => Err(BackendError::Shape(format!(
                "'{name}' unsupported scalar dtype {:?}",
                e.dtype
            ))),
        }
    }

    pub(super) fn read_i64_vec(&self, name: &str) -> Result<Vec<i64>, BackendError> {
        let (bytes, _) = self.read_bytes(name)?;
        Ok(bytes
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }
}

/// Zero-VRAM dynamic-shape PLE N-Gram embedding table (reads directly from OS page-cached safetensors).
pub(super) struct DynamicPleTable {
    pub(super) multipliers: [i64; 3],
    pub(super) head_offsets: Vec<i64>,
    pub(super) head_vocab_sizes: Vec<i64>,
    pub(super) weight_scale: f32,
    pub(super) shard_rows: usize,
    pub(super) head_dim: usize,
    pub(super) ple_dim: usize,
    pub(super) shard_files: Vec<File>,
    pub(super) shard_locs: Vec<(usize, u64)>, // (file_idx, byte_offset)
    pub(super) e4m3_lut: [f32; 256],
}

impl DynamicPleTable {
    pub(super) fn open(repo: &BlockShardRepo, ple_layer_idx: usize, ple_embed_dim: usize) -> Result<Self, BackendError> {
        let pfx = format!("model.language_model.layers.{ple_layer_idx}.ple.ple_embedding");
        let mults = repo.read_i64_vec(&format!("{pfx}.layer_multipliers"))?;
        let head_offsets = repo.read_i64_vec(&format!("{pfx}.ngram_heads_offsets"))?;
        let head_vocab_sizes = repo.read_i64_vec(&format!("{pfx}.ngram_heads_vocab_sizes"))?;
        let weight_scale = repo.read_f32_scalar(&format!("{pfx}.ngram_embedding.weight_scale"))?;
        if mults.len() < 3 || head_offsets.len() != head_vocab_sizes.len() || head_offsets.is_empty() {
            return Err(BackendError::Shape("Invalid PLE n-gram metadata".into()));
        }
        let (_, e0) = repo.entry(&format!("{pfx}.ngram_embedding.shard_0.weight"))?;
        if e0.shape.len() != 2 {
            return Err(BackendError::Shape(format!("Unexpected PLE shard_0 shape {:?}", e0.shape)));
        }
        let shard_rows = e0.shape[0];
        let head_dim = e0.shape[1];
        if head_offsets.len() * head_dim != ple_embed_dim {
            return Err(BackendError::Shape(format!(
                "PLE head count {} * head_dim {} != ple_embed_dim {}",
                head_offsets.len(),
                head_dim,
                ple_embed_dim
            )));
        }

        let mut shard_files = Vec::with_capacity(repo.paths.len());
        for p in &repo.paths {
            shard_files.push(
                File::open(p)
                    .map_err(|e| BackendError::Device(format!("open PLE shard {}: {e}", p.display())))?,
            );
        }
        let mut shard_locs = Vec::with_capacity(128);
        for s in 0..128 {
            let key = format!("{pfx}.ngram_embedding.shard_{s}.weight");
            if !repo.contains(&key) {
                break;
            }
            let (fidx, entry) = repo.entry(&key)?;
            let abs_off = repo.shards[fidx].data_base + entry.start as u64;
            shard_locs.push((fidx, abs_off));
        }
        if shard_locs.is_empty() {
            return Err(BackendError::Shape("No PLE ngram_embedding shards found".into()));
        }
        let mut e4m3_lut = [0.0f32; 256];
        for i in 0..256 {
            e4m3_lut[i] = e4m3_byte_to_f32(i as u8);
        }
        Ok(Self {
            multipliers: [mults[0], mults[1], mults[2]],
            head_offsets,
            head_vocab_sizes,
            weight_scale,
            shard_rows,
            head_dim,
            ple_dim: ple_embed_dim,
            shard_files,
            shard_locs,
            e4m3_lut,
        })
    }

    /// Compute global n-gram row IDs for `tokens` given rolling 2-token history (pure CPU helper).
    pub(super) fn compute_row_ids(
        multipliers: [i64; 3],
        head_offsets: &[i64],
        head_vocab_sizes: &[i64],
        history: &mut [u32; 2],
        tokens: &[u32],
        eos: u32,
    ) -> Vec<usize> {
        let m = tokens.len();
        let n_heads = head_offsets.len();
        let half_heads = n_heads / 2;
        let mut hist = Vec::with_capacity(2 + m);
        hist.push(history[0]);
        hist.push(history[1]);
        hist.extend_from_slice(tokens);
        let total = hist.len();
        history[0] = hist[total - 2];
        history[1] = hist[total - 1];

        let mut shifted = [
            vec![eos as i64; total],
            vec![eos as i64; total],
            vec![eos as i64; total],
        ];
        let mut seg_start = 0usize;
        for pos in 0..total {
            let tok = hist[pos];
            let pos_in_seg = pos - seg_start;
            shifted[0][pos] = tok as i64;
            if pos_in_seg >= 1 && pos >= 1 {
                shifted[1][pos] = hist[pos - 1] as i64;
            }
            if pos_in_seg >= 2 && pos >= 2 {
                shifted[2][pos] = hist[pos - 2] as i64;
            }
            if tok == eos {
                seg_start = pos + 1;
            }
        }

        let mut row_ids = vec![0usize; m * n_heads];
        for ti in 0..m {
            let p = 2 + ti;
            let s0 = shifted[0][p];
            let s1 = shifted[1][p];
            let s2 = shifted[2][p];
            let m2 = s0.wrapping_mul(multipliers[0]) ^ s1.wrapping_mul(multipliers[1]);
            let m3 = m2 ^ s2.wrapping_mul(multipliers[2]);
            let dst = &mut row_ids[ti * n_heads..(ti + 1) * n_heads];
            for h in 0..n_heads {
                let mixed = if h < half_heads { m2 } else { m3 };
                let vsz = head_vocab_sizes[h];
                let rem = mixed.rem_euclid(vsz);
                dst[h] = (rem + head_offsets[h]) as usize;
            }
        }
        row_ids
    }

    pub(super) fn lookup_tokens(
        &self,
        history: &mut [u32; 2],
        tokens: &[u32],
        eos: u32,
    ) -> Result<Vec<f32>, BackendError> {
        let m = tokens.len();
        let n_heads = self.head_offsets.len();
        let row_ids = Self::compute_row_ids(
            self.multipliers,
            &self.head_offsets,
            &self.head_vocab_sizes,
            history,
            tokens,
            eos,
        );
        let mut out = vec![0.0f32; m * self.ple_dim];
        let mut row_buf = vec![0u8; self.head_dim];
        let scale = self.weight_scale;
        for ti in 0..m {
            let tok_dst = &mut out[ti * self.ple_dim..(ti + 1) * self.ple_dim];
            for h in 0..n_heads {
                let global_row = row_ids[ti * n_heads + h];
                let shard_idx = global_row / self.shard_rows;
                let local_row = global_row % self.shard_rows;
                let (fidx, base_off) = self.shard_locs[shard_idx];
                let off = base_off + (local_row as u64) * (self.head_dim as u64);
                read_exact_at_file(&self.shard_files[fidx], off, &mut row_buf).map_err(|e| {
                    BackendError::Device(format!("PLE pread shard {shard_idx}: {e}"))
                })?;
                let dst = &mut tok_dst[h * self.head_dim..(h + 1) * self.head_dim];
                for j in 0..self.head_dim {
                    dst[j] = self.e4m3_lut[row_buf[j] as usize] * scale;
                }
            }
        }
        Ok(out)
    }
}

pub(super) struct HcWeights {
    pub(super) hc_norm: CuDevicePtr,
    pub(super) down: CuDevicePtr,
    pub(super) up: CuDevicePtr,
    pub(super) inject: Option<CuDevicePtr>,
}

pub(super) struct PleGpuWeights {
    pub(super) key_proj: CuDevicePtr,
    pub(super) value_proj: CuDevicePtr,
    pub(super) conv1d_w: CuDevicePtr,
    pub(super) norm_key: CuDevicePtr,
    pub(super) norm_query: CuDevicePtr,
    pub(super) norm_conv: CuDevicePtr,
}

pub(super) struct LinearAttnWeights {
    pub(super) in_proj_qkv: CuDevicePtr,
    pub(super) in_proj_z: CuDevicePtr,
    pub(super) in_proj_a: CuDevicePtr,
    pub(super) in_proj_b: CuDevicePtr,
    pub(super) conv1d_w: CuDevicePtr,
    pub(super) a_log: CuDevicePtr,
    pub(super) dt_bias: CuDevicePtr,
    pub(super) norm_w: CuDevicePtr,
    pub(super) out_proj: CuDevicePtr,
}

pub(super) struct FullAttnWeights {
    pub(super) q_proj: CuDevicePtr,
    pub(super) k_proj: CuDevicePtr,
    pub(super) v_proj: CuDevicePtr,
    pub(super) o_proj: CuDevicePtr,
    pub(super) q_norm: CuDevicePtr,
    pub(super) k_norm: CuDevicePtr,
}

pub(super) enum MixerWeights {
    Linear(LinearAttnWeights),
    Full(FullAttnWeights),
}

pub(super) struct MoeLayerWeights {
    pub(super) router_gate: CuDevicePtr,
    pub(super) d_slab: CuDevicePtr,
    pub(super) d_scale2: CuDevicePtr,
    pub(super) shared_gate: CuDevicePtr,
    pub(super) shared_up: CuDevicePtr,
    pub(super) shared_down: CuDevicePtr,
    pub(super) shared_scalar: CuDevicePtr,
}

pub(super) struct LayerWeights {
    pub(super) attn_hc: HcWeights,
    pub(super) mlp_hc: HcWeights,
    pub(super) mixer: MixerWeights,
    pub(super) moe: MoeLayerWeights,
}

#[derive(Clone, Copy)]
pub(super) struct Nvfp4SlabLayout {
    pub(super) off_gw: u32,
    pub(super) off_gs: u32,
    pub(super) off_uw: u32,
    pub(super) off_us: u32,
    pub(super) off_dw: u32,
    pub(super) off_ds: u32,
    pub(super) exp_stride: u64,
}

impl Nvfp4SlabLayout {
    pub(super) fn new(h: usize, i_dim: usize) -> Self {
        let gw_b = i_dim * (h / 2);
        let gs_b = i_dim * (h / 16);
        let uw_b = gw_b;
        let us_b = gs_b;
        let dw_b = h * (i_dim / 2);
        let ds_b = h * (i_dim / 16);
        let off_gw = 0u32;
        let off_gs = gw_b as u32;
        let off_uw = off_gs + gs_b as u32;
        let off_us = off_uw + uw_b as u32;
        let off_dw = off_us + us_b as u32;
        let off_ds = off_dw + dw_b as u32;
        let exp_stride = (off_ds as u64) + (ds_b as u64);
        Self { off_gw, off_gs, off_uw, off_us, off_dw, off_ds, exp_stride }
    }
}

pub(super) struct BatchStatePool {
    pub(super) max_batch: usize,
    // Per linear layer (indexed by linear_idx): contiguous [max_batch, state_bytes]
    pub(super) conv_states: Vec<CuDevicePtr>,
    pub(super) conv_stride: u64,
    pub(super) gdn_states: Vec<CuDevicePtr>,
    pub(super) gdn_stride: u64,
    // Per full-attn layer (indexed by full_idx): contiguous [max_batch, max_seq * nkv * hd * 2]
    pub(super) k_caches: Vec<CuDevicePtr>,
    pub(super) v_caches: Vec<CuDevicePtr>,
    pub(super) kv_stride: u64,
    // PLE dilated conv states: [max_batch, 9 * hc_dim * 4]
    pub(super) ple_conv_states: CuDevicePtr,
    pub(super) ple_conv_stride: u64,
    // Per-slot metadata
    pub(super) slot_used: Vec<bool>,
    pub(super) slot_pos: Vec<usize>,
    pub(super) slot_ple_hist: Vec<[u32; 2]>,
    // Small device arrays for batched launch metadata
    pub(super) d_slot_ids: CuDevicePtr,
    pub(super) d_pos_arr: CuDevicePtr,
}

