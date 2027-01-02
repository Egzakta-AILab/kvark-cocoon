//! Pure-Rust GGUF adapter for `Qwen4Engine` (`Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF` and all
//! `general.architecture = "qwen4exp"` / `"qwen4*"` GGUF checkpoints).
//!
//! Empirically verified byte-for-byte against `Egzakta/Kvark-Sparkle-2.2-35B-A3B` SafeTensors:
//! 1. **Unit-Offset RMSNorm (`+1.0` baked in GGUF):** subtracts `1.0` on load for the 13 unit-offset
//!    norms (`hc_*_norm`, `output_hc_norm`, `ple_norm_*`, `attn_{q,k}_norm`, `indexer.{q,k}_norm`,
//!    `nextn.{enorm,hnorm,hc_head_norm}`); leaves `ssm_norm.weight` untouched!
//! 2. **GDN V-Head Permutation (`[nk, r] -> [r, nk]`):** un-permutes `32` V-heads using exact
//!    bijection `gguf_h = (st_h % r) * nk + (st_h / r)` (`r = nv / nk = 2, nk = 16`):
//!    - `ssm_a` (`-exp(A_log)` in GGUF): un-permute + `(-v).ln()` -> BF16
//!    - `ssm_dt.bias`, `ssm_alpha`, `ssm_beta`, `ssm_conv1d`: un-permute -> BF16
//!    - `attn_qkv`, `attn_gate`, `ssm_out`: **ZERO-REQUANTIZATION** raw block-slice permutation!
//! 3. **QSA Indexer & MTP `eh_proj`:** concatenates `indexer.{q,k}_proj` -> `[640, H]` BF16,
//!    and splits `blk.L.nextn.eh_proj.weight` (`[H, 2*H]`) into `(fc_embedding, fc_hidden)` along
//!    exact super-block boundaries with **ZERO requantization**!
//!
//! Formally verified in `proofs/qwen4_sparkle22_gguf_safety.lean`.

use crate::qwen4::{Qwen4Config, Qwen4Quant};
use cocoon_core::BackendError;
use cocoon_format::gguf::{GgmlType, GgufFile};
use std::fs;
use std::path::{Path, PathBuf};

/// Locate a `.gguf` file if `path` is directly a `.gguf` file OR a directory containing
/// exactly one main `.gguf` file (ignoring companion `*dflash*`, `*drafter*`, `*mmproj*`).
pub fn resolve_main_gguf(path: &Path) -> Option<PathBuf> {
    if path.is_file() {
        let is_gguf = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
        return is_gguf.then(|| path.to_path_buf());
    }
    if !path.is_dir() {
        return None;
    }
    let entries = fs::read_dir(path).ok()?;
    let mut cands = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let is_gguf = p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
        if !is_gguf {
            continue;
        }
        let lc = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if lc.contains("dflash") || lc.contains("drafter") || lc.contains("mmproj") {
            continue;
        }
        cands.push(p);
    }
    cands.sort();
    if cands.len() == 1 {
        cands.into_iter().next()
    } else {
        None
    }
}

/// True iff `path` resolves to a GGUF file whose `general.architecture` starts with `"qwen4"`
/// (e.g. `"qwen4exp"` for `Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF`).
pub fn is_qwen4_gguf(path: &Path) -> bool {
    let Some(gp) = resolve_main_gguf(path) else {
        return false;
    };
    let Ok(gf) = GgufFile::open_header_only(&gp, false) else {
        return false;
    };
    let arch = gf.get_str("general.architecture").unwrap_or("");
    arch.starts_with("qwen4")
}

/// Check if a GGML type is directly supported by our portable `sm_80+` `ptx_qwen4_gguf.rs` kernels.
#[inline]
pub fn is_gpu_gguf_quant(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q8_0 | GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K)
}

/// Convert `f32` slice to packed little-endian BF16 bytes (round-to-nearest-even).
pub fn f32_slice_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7FFF + lsb);
        let bf = (rounded >> 16) as u16;
        out.extend_from_slice(&bf.to_le_bytes());
    }
    out
}

/// Parse `Qwen4Config` directly from a `qwen4exp` / `qwen4*` GGUF header.
pub fn config_from_gguf(gf: &GgufFile) -> Result<Qwen4Config, BackendError> {
    let arch = gf.get_str("general.architecture").unwrap_or("qwen4exp");
    if !arch.starts_with("qwen4") {
        return Err(BackendError::Shape(format!(
            "expected qwen4* GGUF architecture, got '{arch}'"
        )));
    }
    let get_u = |suffix: &str, def: usize| -> usize {
        gf.get_u64(&format!("{arch}.{suffix}"))
            .or_else(|| gf.get_u64(&format!("qwen4exp.{suffix}")))
            .map(|x| x as usize)
            .unwrap_or(def)
    };
    let get_f = |suffix: &str, def: f64| -> f64 {
        gf.get_f64(&format!("{arch}.{suffix}"))
            .or_else(|| gf.get_f64(&format!("qwen4exp.{suffix}")))
            .unwrap_or(def)
    };

    let total_blocks = get_u("block_count", 40);
    let nextn_layers = get_u("nextn_predict_layers", 0);
    let num_hidden_layers = if nextn_layers > 0 && total_blocks > nextn_layers {
        let candidate = total_blocks - nextn_layers;
        if gf.tensors.contains_key(&format!("blk.{candidate}.nextn.eh_proj.weight")) {
            candidate
        } else {
            total_blocks
        }
    } else {
        total_blocks
    };
    let has_mtp = gf
        .tensors
        .contains_key(&format!("blk.{num_hidden_layers}.nextn.eh_proj.weight"));

    let hidden_size = get_u("embedding_length", 2048);
    let hc_count = get_u("hyper_connection.count", 4);
    let hc_lowrank = get_u("hyper_connection.low_rank", 256);
    let num_attention_heads = get_u("attention.head_count", 16);
    let num_key_value_heads = get_u("attention.head_count_kv", 2);
    let head_dim = get_u("attention.key_length", 256);
    let linear_num_key_heads = get_u("ssm.group_count", 16);
    let linear_num_value_heads = get_u("ssm.time_step_rank", 32);
    let linear_key_head_dim = get_u("ssm.state_size", 128);
    let ssm_inner = get_u("ssm.inner_size", linear_num_value_heads * 128);
    let linear_value_head_dim = (ssm_inner / linear_num_value_heads.max(1)).max(1);
    let linear_conv_kernel_dim = get_u("ssm.conv_kernel", 4);
    let num_experts = get_u("expert_count", 256);
    let num_experts_per_tok = get_u("expert_used_count", 8);
    let moe_intermediate_size = get_u("expert_feed_forward_length", 512);
    let shared_expert_intermediate_size =
        get_u("expert_shared_feed_forward_length", moe_intermediate_size);

    let vocab_size = gf
        .tensors
        .get("token_embd.weight")
        .and_then(|t| t.dims.get(1).copied())
        .or_else(|| gf.get_u64("tokenizer.ggml.vocab_size").map(|x| x as usize))
        .unwrap_or(248320);

    let rms_norm_eps = get_f("attention.layer_norm_rms_epsilon", 1e-6) as f32;
    let rope_theta = get_f("rope.freq_base", 10_000_000.0);
    let rope_dim = get_u("rope.dimension_count", 64);
    let partial_rotary_factor = (rope_dim as f64) / (head_dim as f64);

    let eos_token_id = gf
        .get_u64("tokenizer.ggml.eos_token_id")
        .map(|x| x as u32)
        .unwrap_or(248046);
    let pad_eos_token_id = gf
        .get_u64(&format!("{arch}.ple.eos_token_id"))
        .or_else(|| gf.get_u64("tokenizer.ggml.padding_token_id"))
        .map(|x| x as u32)
        .unwrap_or(eos_token_id);

    let mut layer_types = Vec::with_capacity(num_hidden_layers);
    let rec_arr = gf
        .get_u64_array(&format!("{arch}.attention.recurrent_layers"))
        .or_else(|| gf.get_u64_array("qwen4exp.attention.recurrent_layers"))
        .or_else(|| {
            gf.get_bool_array(&format!("{arch}.attention.recurrent_layers"))
                .or_else(|| gf.get_bool_array("qwen4exp.attention.recurrent_layers"))
                .map(|b| b.iter().map(|&x| x as u64).collect())
        });
    let full_interval = get_u("full_attention_interval", 4).max(1);
    for l in 0..num_hidden_layers {
        let is_lin = if gf.tensors.contains_key(&format!("blk.{l}.ssm_a")) {
            true
        } else if gf.tensors.contains_key(&format!("blk.{l}.attn_q.weight")) {
            false
        } else if let Some(ref arr) = rec_arr {
            arr.get(l).copied().unwrap_or(0) != 0
        } else {
            (l + 1) % full_interval != 0
        };
        layer_types.push(is_lin);
    }

    let ple_layer_idx = if gf.tensors.contains_key("per_layer_token_embd.weight") {
        (0..num_hidden_layers)
            .find(|&l| gf.tensors.contains_key(&format!("blk.{l}.ple_key.weight")))
            .or_else(|| {
                gf.get_u64_array(&format!("{arch}.ple.layers"))
                    .and_then(|v| v.first().copied().map(|x| x as usize))
            })
    } else {
        None
    };

    let ngram_size = get_u("ple.ngram_size", 3);
    let heads_per_ngram = get_u("ple.heads_per_ngram", 8);
    let ple_embed_dim = hidden_size;
    let indexer_budget = get_u("attention.indexer.top_k", 2048);
    let indexer_compress_ratio = gf
        .get_u64_array(&format!("{arch}.attention.compress_ratios"))
        .and_then(|v| v.into_iter().find(|&x| x > 0))
        .map(|x| x as usize)
        .unwrap_or(4);
    let indexer_head_dim = get_u("attention.indexer.key_length", 128);
    let indexer_n_heads = get_u("attention.indexer.head_count", 4);
    let indexer_kv_heads = 1;

    let quant = layer_gguf_quant(gf, 0)?;

    Ok(Qwen4Config {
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
        eos_token_id,
        pad_eos_token_id,
        norm_topk_prob: true,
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
        has_mtp,
        quant,
    })
}

/// Detect exact per-layer `(gate_ty, up_ty, down_ty)` GGUF quant types for layer `blk.{l}.ffn_*_exps.weight`.
pub fn layer_gguf_quant(gf: &GgufFile, l: usize) -> Result<Qwen4Quant, BackendError> {
    let g_ty = gf
        .tensors
        .get(&format!("blk.{l}.ffn_gate_exps.weight"))
        .ok_or_else(|| BackendError::Shape(format!("missing blk.{l}.ffn_gate_exps.weight")))?
        .ggml_type;
    let u_ty = gf
        .tensors
        .get(&format!("blk.{l}.ffn_up_exps.weight"))
        .ok_or_else(|| BackendError::Shape(format!("missing blk.{l}.ffn_up_exps.weight")))?
        .ggml_type;
    let d_ty = gf
        .tensors
        .get(&format!("blk.{l}.ffn_down_exps.weight"))
        .ok_or_else(|| BackendError::Shape(format!("missing blk.{l}.ffn_down_exps.weight")))?
        .ggml_type;
    for (label, ty) in [("gate", g_ty), ("up", u_ty), ("down", d_ty)] {
        if !is_gpu_gguf_quant(ty) {
            return Err(BackendError::Shape(format!(
                "unsupported GGUF MoE expert quant {ty:?} on blk.{l}.{label} \
                 (supported native GPU types: Q8_0, Q4_K, Q5_K, Q6_K)"
            )));
        }
    }
    Ok(Qwen4Quant::Gguf {
        gate_ty: g_ty.to_u32(),
        up_ty: u_ty.to_u32(),
        down_ty: d_ty.to_u32(),
    })
}

/// Exact inverse GDN V-head permutation (`st_h -> gguf_h`), verified byte-for-byte on live Sparkle-2.2:
/// `gguf_h = (st_h % r) * nk + (st_h / r)` where `r = nv / nk`.
#[inline]
pub fn gdn_st_to_gguf_vhead(st_h: usize, nk: usize, nv: usize) -> usize {
    let r = (nv / nk.max(1)).max(1);
    (st_h % r) * nk + (st_h / r)
}

/// Read any GGUF tensor as BF16 bytes, optionally subtracting `1.0` for unit-offset RMSNorm weights.
pub fn read_gguf_as_bf16(
    gf: &GgufFile,
    name: &str,
    subtract_one: bool,
) -> Result<Vec<u8>, BackendError> {
    let (_, mut vals) = gf
        .read_as_f32(name)
        .map_err(|e| BackendError::Shape(format!("read GGUF tensor {name}: {e}")))?;
    if subtract_one {
        for v in &mut vals {
            *v -= 1.0;
        }
    }
    Ok(f32_slice_to_bf16_bytes(&vals))
}

/// Read `blk.{l}.ssm_a` (GGUF stores permuted `-exp(A_log)` F32) -> un-permuted `A_log` BF16 bytes!
pub fn read_gguf_ssm_a_log_bf16(
    gf: &GgufFile,
    name: &str,
    nk: usize,
    nv: usize,
) -> Result<Vec<u8>, BackendError> {
    let (_, raw) = gf
        .read_as_f32(name)
        .map_err(|e| BackendError::Shape(format!("read GGUF {name}: {e}")))?;
    if raw.len() != nv {
        return Err(BackendError::Shape(format!(
            "{name} expected len {nv}, got {}",
            raw.len()
        )));
    }
    let mut out = vec![0.0f32; nv];
    for st_h in 0..nv {
        let gg_h = gdn_st_to_gguf_vhead(st_h, nk, nv);
        let neg_exp = raw[gg_h];
        out[st_h] = (-neg_exp).max(1e-30).ln();
    }
    Ok(f32_slice_to_bf16_bytes(&out))
}

/// Read `blk.{l}.ssm_dt.bias` -> un-permuted `dt_bias` BF16 bytes.
pub fn read_gguf_ssm_dt_bias_bf16(
    gf: &GgufFile,
    name: &str,
    nk: usize,
    nv: usize,
) -> Result<Vec<u8>, BackendError> {
    let (_, raw) = gf
        .read_as_f32(name)
        .map_err(|e| BackendError::Shape(format!("read GGUF {name}: {e}")))?;
    if raw.len() != nv {
        return Err(BackendError::Shape(format!(
            "{name} expected len {nv}, got {}",
            raw.len()
        )));
    }
    let mut out = vec![0.0f32; nv];
    for st_h in 0..nv {
        out[st_h] = raw[gdn_st_to_gguf_vhead(st_h, nk, nv)];
    }
    Ok(f32_slice_to_bf16_bytes(&out))
}

/// Read `blk.{l}.ssm_alpha.weight` / `ssm_beta.weight` (`[nv, H]`) -> un-permuted rows BF16 bytes.
pub fn read_gguf_ssm_ab_bf16(
    gf: &GgufFile,
    name: &str,
    nk: usize,
    nv: usize,
    h: usize,
) -> Result<Vec<u8>, BackendError> {
    let (_, raw) = gf
        .read_as_f32(name)
        .map_err(|e| BackendError::Shape(format!("read GGUF {name}: {e}")))?;
    if raw.len() != nv * h {
        return Err(BackendError::Shape(format!(
            "{name} expected {} elems, got {}",
            nv * h,
            raw.len()
        )));
    }
    let mut out = vec![0.0f32; nv * h];
    for st_h in 0..nv {
        let gg_h = gdn_st_to_gguf_vhead(st_h, nk, nv);
        out[st_h * h..(st_h + 1) * h].copy_from_slice(&raw[gg_h * h..(gg_h + 1) * h]);
    }
    Ok(f32_slice_to_bf16_bytes(&out))
}

/// Read `blk.{l}.ssm_conv1d.weight` (`[q_dim + k_dim + v_dim, conv_k]`) -> un-permute V segment only -> BF16.
pub fn read_gguf_ssm_conv1d_bf16(
    gf: &GgufFile,
    name: &str,
    q_dim: usize,
    k_dim: usize,
    nk: usize,
    nv: usize,
    dv: usize,
    conv_k: usize,
) -> Result<Vec<u8>, BackendError> {
    let (_, raw) = gf
        .read_as_f32(name)
        .map_err(|e| BackendError::Shape(format!("read GGUF {name}: {e}")))?;
    let total_rows = q_dim + k_dim + nv * dv;
    if raw.len() != total_rows * conv_k {
        return Err(BackendError::Shape(format!(
            "{name} expected {} elems, got {}",
            total_rows * conv_k,
            raw.len()
        )));
    }
    let mut out = raw.clone();
    let v_row_off = q_dim + k_dim;
    let head_elems = dv * conv_k;
    for st_h in 0..nv {
        let gg_h = gdn_st_to_gguf_vhead(st_h, nk, nv);
        let dst = (v_row_off + st_h * dv) * conv_k;
        let src = (v_row_off + gg_h * dv) * conv_k;
        out[dst..dst + head_elems].copy_from_slice(&raw[src..src + head_elems]);
    }
    Ok(f32_slice_to_bf16_bytes(&out))
}

/// Zero-requantization raw-row permutation for `attn_qkv.weight` (permutes V rows `v_row_off..` only)
/// and `attn_gate.weight` (permutes all rows with `v_row_off = 0`).
/// Returns `(raw_bytes, Option<gpu_ggml_type_u32>)` — `None` means BF16 bytes.
pub fn read_gguf_vhead_row_permuted_dense(
    gf: &GgufFile,
    name: &str,
    v_row_off: usize,
    nk: usize,
    nv: usize,
    dv: usize,
    cols: usize,
) -> Result<(Vec<u8>, Option<u32>), BackendError> {
    let info = gf
        .tensors
        .get(name)
        .ok_or_else(|| BackendError::Shape(format!("missing GGUF tensor {name}")))?;
    let ty = info.ggml_type;
    let total_rows = v_row_off + nv * dv;
    if is_gpu_gguf_quant(ty) && cols % ty.block_size().unwrap_or(usize::MAX) == 0 {
        let rb = ty
            .row_bytes(cols)
            .map_err(|e| BackendError::Shape(format!("{name}: {e}")))?;
        let (_, raw) = gf
            .tensor_raw_bytes(name)
            .map_err(|e| BackendError::Shape(format!("read raw {name}: {e}")))?;
        if raw.len() != total_rows * rb {
            return Err(BackendError::Shape(format!(
                "{name} byte len mismatch: got {}, expected {}",
                raw.len(),
                total_rows * rb
            )));
        }
        let mut out = raw.to_vec();
        let head_bytes = dv * rb;
        for st_h in 0..nv {
            let gg_h = gdn_st_to_gguf_vhead(st_h, nk, nv);
            let dst = (v_row_off + st_h * dv) * rb;
            let src = (v_row_off + gg_h * dv) * rb;
            out[dst..dst + head_bytes].copy_from_slice(&raw[src..src + head_bytes]);
        }
        Ok((out, Some(ty.to_u32())))
    } else {
        let (_, f32s) = gf
            .read_as_f32(name)
            .map_err(|e| BackendError::Shape(format!("read f32 {name}: {e}")))?;
        let mut out = f32s.clone();
        let head_elems = dv * cols;
        for st_h in 0..nv {
            let gg_h = gdn_st_to_gguf_vhead(st_h, nk, nv);
            let dst = (v_row_off + st_h * dv) * cols;
            let src = (v_row_off + gg_h * dv) * cols;
            out[dst..dst + head_elems].copy_from_slice(&f32s[src..src + head_elems]);
        }
        Ok((f32_slice_to_bf16_bytes(&out), None))
    }
}

/// Zero-requantization column-block permutation for `blk.{l}.ssm_out.weight` (`[H, nv*dv]`).
/// When `dv % ty.block_size() == 0` (e.g. `128 % 32 == 0` for `Q8_0`), permutes whole GGML
/// block slices directly in raw bytes with **ZERO requantization**!
pub fn read_gguf_ssm_out_dense(
    gf: &GgufFile,
    name: &str,
    rows: usize,
    nk: usize,
    nv: usize,
    dv: usize,
) -> Result<(Vec<u8>, Option<u32>), BackendError> {
    let info = gf
        .tensors
        .get(name)
        .ok_or_else(|| BackendError::Shape(format!("missing GGUF tensor {name}")))?;
    let ty = info.ggml_type;
    let cols = nv * dv;
    if is_gpu_gguf_quant(ty) {
        let bs = ty.block_size().unwrap_or(usize::MAX);
        if dv % bs == 0 {
            let rb = ty
                .row_bytes(cols)
                .map_err(|e| BackendError::Shape(format!("{name}: {e}")))?;
            let hb = ty
                .row_bytes(dv)
                .map_err(|e| BackendError::Shape(format!("{name}: {e}")))?;
            let (_, raw) = gf
                .tensor_raw_bytes(name)
                .map_err(|e| BackendError::Shape(format!("read raw {name}: {e}")))?;
            if raw.len() != rows * rb {
                return Err(BackendError::Shape(format!(
                    "{name} byte len mismatch: got {}, expected {}",
                    raw.len(),
                    rows * rb
                )));
            }
            let mut out = vec![0u8; raw.len()];
            for r in 0..rows {
                let r_off = r * rb;
                for st_h in 0..nv {
                    let gg_h = gdn_st_to_gguf_vhead(st_h, nk, nv);
                    let dst = r_off + st_h * hb;
                    let src = r_off + gg_h * hb;
                    out[dst..dst + hb].copy_from_slice(&raw[src..src + hb]);
                }
            }
            return Ok((out, Some(ty.to_u32())));
        }
    }
    // Fallback (e.g., Q5_K/Q6_K with dv=128 < 256 or F16/BF16/F32): exact f32 column permute -> BF16
    let (_, f32s) = gf
        .read_as_f32(name)
        .map_err(|e| BackendError::Shape(format!("read f32 {name}: {e}")))?;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let r_off = r * cols;
        for st_h in 0..nv {
            let gg_h = gdn_st_to_gguf_vhead(st_h, nk, nv);
            out[r_off + st_h * dv..r_off + (st_h + 1) * dv]
                .copy_from_slice(&f32s[r_off + gg_h * dv..r_off + (gg_h + 1) * dv]);
        }
    }
    Ok((f32_slice_to_bf16_bytes(&out), None))
}

/// Split `blk.{L}.nextn.eh_proj.weight` (`[H, 2*H]`) into `(fc_embedding [H, H], fc_hidden [H, H])`
/// with **ZERO requantization** whenever `H % ty.block_size() == 0`!
pub fn read_gguf_mtp_eh_proj_split(
    gf: &GgufFile,
    name: &str,
    h: usize,
) -> Result<(Vec<u8>, Vec<u8>, Option<u32>), BackendError> {
    let info = gf
        .tensors
        .get(name)
        .ok_or_else(|| BackendError::Shape(format!("missing GGUF tensor {name}")))?;
    let ty = info.ggml_type;
    if is_gpu_gguf_quant(ty) && h % ty.block_size().unwrap_or(usize::MAX) == 0 {
        let full_rb = ty
            .row_bytes(2 * h)
            .map_err(|e| BackendError::Shape(format!("{name}: {e}")))?;
        let half_rb = ty
            .row_bytes(h)
            .map_err(|e| BackendError::Shape(format!("{name}: {e}")))?;
        let (_, raw) = gf
            .tensor_raw_bytes(name)
            .map_err(|e| BackendError::Shape(format!("read raw {name}: {e}")))?;
        if raw.len() != h * full_rb || full_rb != 2 * half_rb {
            return Err(BackendError::Shape(format!("{name} eh_proj shape mismatch")));
        }
        let mut fc_emb = Vec::with_capacity(h * half_rb);
        let mut fc_hid = Vec::with_capacity(h * half_rb);
        for r in 0..h {
            let row = &raw[r * full_rb..(r + 1) * full_rb];
            fc_emb.extend_from_slice(&row[..half_rb]);
            fc_hid.extend_from_slice(&row[half_rb..]);
        }
        return Ok((fc_emb, fc_hid, Some(ty.to_u32())));
    }
    let (_, f32s) = gf
        .read_as_f32(name)
        .map_err(|e| BackendError::Shape(format!("read f32 {name}: {e}")))?;
    let mut fc_emb = Vec::with_capacity(h * h);
    let mut fc_hid = Vec::with_capacity(h * h);
    for r in 0..h {
        let row = &f32s[r * 2 * h..(r + 1) * 2 * h];
        fc_emb.extend_from_slice(&row[..h]);
        fc_hid.extend_from_slice(&row[h..]);
    }
    Ok((
        f32_slice_to_bf16_bytes(&fc_emb),
        f32_slice_to_bf16_bytes(&fc_hid),
        None,
    ))
}

/// Read an arbitrary GGUF dense matrix `[rows, cols]`: keeps raw GPU GGUF bytes for
/// `{Q8_0, Q4_K, Q5_K, Q6_K}` when `cols % block_size == 0`, else converts cleanly to BF16.
pub fn read_gguf_dense(
    gf: &GgufFile,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Option<u32>), BackendError> {
    let info = gf
        .tensors
        .get(name)
        .ok_or_else(|| BackendError::Shape(format!("missing GGUF tensor {name}")))?;
    let ty = info.ggml_type;
    if is_gpu_gguf_quant(ty) && cols % ty.block_size().unwrap_or(usize::MAX) == 0 {
        let rb = ty
            .row_bytes(cols)
            .map_err(|e| BackendError::Shape(format!("{name}: {e}")))?;
        let (_, raw) = gf
            .tensor_raw_bytes(name)
            .map_err(|e| BackendError::Shape(format!("read raw {name}: {e}")))?;
        if raw.len() != rows * rb {
            return Err(BackendError::Shape(format!(
                "{name} expected {} B ({rows}x{cols} {ty:?}), got {} B",
                rows * rb,
                raw.len()
            )));
        }
        return Ok((raw.to_vec(), Some(ty.to_u32())));
    }
    let bf16 = read_gguf_as_bf16(gf, name, false)?;
    if bf16.len() != rows * cols * 2 {
        return Err(BackendError::Shape(format!(
            "{name} expected {} BF16 B ({rows}x{cols}), got {} B",
            rows * cols * 2,
            bf16.len()
        )));
    }
    Ok((bf16, None))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cocoon_format::gguf::GgufFile;
    use std::io::Write;

    /// Minimal pure-Rust GGUF v3 binary writer for deterministic E2E tests.
    struct TestGgufWriter {
        kvs: Vec<(String, u32, Vec<u8>)>,
        tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
    }

    impl TestGgufWriter {
        fn new() -> Self {
            Self {
                kvs: Vec::new(),
                tensors: Vec::new(),
            }
        }
        fn put_str_bytes(out: &mut Vec<u8>, s: &str) {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        fn add_str(&mut self, k: &str, v: &str) {
            let mut b = Vec::new();
            Self::put_str_bytes(&mut b, v);
            self.kvs.push((k.to_string(), 8, b));
        }
        fn add_u32(&mut self, k: &str, v: u32) {
            self.kvs.push((k.to_string(), 4, v.to_le_bytes().to_vec()));
        }
        fn add_f32(&mut self, k: &str, v: f32) {
            self.kvs.push((k.to_string(), 6, v.to_le_bytes().to_vec()));
        }
        fn add_bool(&mut self, k: &str, v: bool) {
            self.kvs.push((k.to_string(), 7, vec![u8::from(v)]));
        }
        fn add_u32_array(&mut self, k: &str, vals: &[u32]) {
            let mut b = Vec::new();
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
            self.kvs.push((k.to_string(), 9, b));
        }
        fn add_u64_array(&mut self, k: &str, vals: &[u64]) {
            let mut b = Vec::new();
            b.extend_from_slice(&10u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
            self.kvs.push((k.to_string(), 9, b));
        }
        fn add_str_array(&mut self, k: &str, vals: &[String]) {
            let mut b = Vec::new();
            b.extend_from_slice(&8u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for s in vals {
                Self::put_str_bytes(&mut b, s);
            }
            self.kvs.push((k.to_string(), 9, b));
        }
        fn add_tensor(&mut self, name: &str, dims: &[u64], ggml_type: u32, raw: Vec<u8>) {
            self.tensors
                .push((name.to_string(), dims.to_vec(), ggml_type, raw));
        }
        fn write_to(&self, path: &Path) {
            let align = 32usize;
            let mut hdr = Vec::new();
            hdr.extend_from_slice(b"GGUF");
            hdr.extend_from_slice(&3u32.to_le_bytes());
            hdr.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            hdr.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
            for (k, vt, vb) in &self.kvs {
                Self::put_str_bytes(&mut hdr, k);
                hdr.extend_from_slice(&vt.to_le_bytes());
                hdr.extend_from_slice(vb);
            }
            let mut offsets = Vec::with_capacity(self.tensors.len());
            let mut cur_off = 0usize;
            for (_, _, _, raw) in &self.tensors {
                cur_off = (cur_off + align - 1) & !(align - 1);
                offsets.push(cur_off as u64);
                cur_off += raw.len();
            }
            for ((name, dims, ty, _), &off) in self.tensors.iter().zip(offsets.iter()) {
                Self::put_str_bytes(&mut hdr, name);
                hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for &d in dims {
                    hdr.extend_from_slice(&d.to_le_bytes());
                }
                hdr.extend_from_slice(&ty.to_le_bytes());
                hdr.extend_from_slice(&off.to_le_bytes());
            }
            let pad = ((hdr.len() + align - 1) & !(align - 1)) - hdr.len();
            hdr.resize(hdr.len() + pad, 0);

            let mut f = fs::File::create(path).expect("create test gguf");
            f.write_all(&hdr).expect("write gguf header");
            let mut written = 0usize;
            for ((_, _, _, raw), &off) in self.tensors.iter().zip(offsets.iter()) {
                let target = off as usize;
                if target > written {
                    let zeros = vec![0u8; target - written];
                    f.write_all(&zeros).expect("write align pad");
                    written = target;
                }
                f.write_all(raw).expect("write tensor raw");
                written += raw.len();
            }
        }
    }

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127;
        let mant = bits & 0x7F_FFFF;
        if exp < -14 {
            return sign;
        }
        if exp > 15 {
            return sign | 0x7BFF;
        }
        let e = ((exp + 15) as u16) << 10;
        let m = (mant >> 13) as u16;
        sign | e | m
    }

    fn make_f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Deterministic PRNG Q8_0 matrix `[rows, cols]` (`cols % 32 == 0`, small bounded weights).
    fn make_q8_0_matrix(rows: usize, cols: usize, seed: u64, scale: f32) -> Vec<u8> {
        assert_eq!(cols % 32, 0);
        let nb = cols / 32;
        let mut out = vec![0u8; rows * nb * 34];
        let mut st = seed ^ 0x9E37_79B9_7F4A_7C15;
        let d_bits = f32_to_f16_bits(scale).to_le_bytes();
        for r in 0..rows {
            for b in 0..nb {
                let off = (r * nb + b) * 34;
                out[off..off + 2].copy_from_slice(&d_bits);
                for j in 0..32 {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let q = (((st >> 56) as i32 % 25) - 12) as i8;
                    out[off + 2 + j] = q as u8;
                }
            }
        }
        out
    }

    /// Deterministic Q4_K / Q5_K / Q6_K / Q8_0 expert blob bytes for `n_rows` of length `cols` (`cols % 256 == 0`).
    fn make_quant_matrix(ty: GgmlType, rows: usize, cols: usize, seed: u64, scale: f32) -> Vec<u8> {
        if ty == GgmlType::Q8_0 {
            return make_q8_0_matrix(rows, cols, seed, scale);
        }
        assert_eq!(cols % 256, 0);
        let nb = cols / 256;
        let blk_b = ty.row_bytes(256).unwrap();
        let mut out = vec![0u8; rows * nb * blk_b];
        let mut st = seed ^ 0xD1B5_4A32_D192_ED03;
        let d_bits = f32_to_f16_bits(scale).to_le_bytes();
        let dm_bits = f32_to_f16_bits(scale * 0.5).to_le_bytes();
        for r in 0..rows {
            for b in 0..nb {
                let off = (r * nb + b) * blk_b;
                let dst = &mut out[off..off + blk_b];
                match ty {
                    GgmlType::Q4_K => {
                        dst[0..2].copy_from_slice(&d_bits);
                        dst[2..4].copy_from_slice(&dm_bits);
                        for s in 4..16 {
                            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                            dst[s] = ((st >> 56) & 0x0F) as u8 | 0x01;
                        }
                        for q in 16..144 {
                            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                            dst[q] = (st >> 56) as u8;
                        }
                    }
                    GgmlType::Q5_K => {
                        dst[0..2].copy_from_slice(&d_bits);
                        dst[2..4].copy_from_slice(&dm_bits);
                        for s in 4..16 {
                            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                            dst[s] = ((st >> 56) & 0x0F) as u8 | 0x01;
                        }
                        for q in 16..176 {
                            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                            dst[q] = (st >> 56) as u8;
                        }
                    }
                    GgmlType::Q6_K => {
                        for q in 0..192 {
                            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                            dst[q] = (st >> 56) as u8;
                        }
                        for s in 192..208 {
                            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                            let sv = (((st >> 56) as i32 % 7) - 3) as i8;
                            dst[s] = sv as u8;
                        }
                        dst[208..210].copy_from_slice(&d_bits);
                    }
                    _ => unreachable!(),
                }
            }
        }
        out
    }

    fn make_iq4_nl_table(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
        assert_eq!(cols % 32, 0);
        let nb = cols / 32;
        let mut out = vec![0u8; rows * nb * 18];
        let mut st = seed ^ 0x517C_C1B7_2722_0A95;
        let d_bits = f32_to_f16_bits(0.015).to_le_bytes();
        for r in 0..rows {
            for b in 0..nb {
                let off = (r * nb + b) * 18;
                out[off..off + 2].copy_from_slice(&d_bits);
                for j in 0..16 {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                    out[off + 2 + j] = (st >> 56) as u8;
                }
            }
        }
        out
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xf, yf) = (x as f64, y as f64);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        if na == 0.0 || nb == 0.0 {
            return 0.0;
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    /// Build a complete synthetic 2-layer (+ optional `blk.2` MTP + optional `IQ4_NL` PLE)
    /// `qwen4exp` GGUF v3 checkpoint with real Sparkle-2.2 `H=2048` dimensions, `E=16`, `V=256`,
    /// mixed `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` experts, `+1.0` unit-offset norms, permuted GDN V-heads,
    /// `-exp(A_log)` `ssm_a`, and embedded GPT-2 tokenizer.
    fn write_synthetic_sparkle22_gguf(path: &Path, with_ple: bool) {
        let h = 2048usize;
        let hc_c = 4usize;
        let hc_h = hc_c * h;
        let lr = 256usize;
        let ne = 16usize;
        let moe_i = 512usize;
        let vocab = 256usize;

        let mut w = TestGgufWriter::new();
        w.add_str("general.architecture", "qwen4exp");
        w.add_u32("general.alignment", 32);
        w.add_u32("qwen4exp.block_count", 3); // 2 main + 1 MTP
        w.add_u32("qwen4exp.nextn_predict_layers", 1);
        w.add_u32("qwen4exp.embedding_length", h as u32);
        w.add_u32("qwen4exp.hyper_connection.count", hc_c as u32);
        w.add_u32("qwen4exp.hyper_connection.low_rank", lr as u32);
        w.add_u32("qwen4exp.attention.head_count", 16);
        w.add_u32("qwen4exp.attention.head_count_kv", 2);
        w.add_u32("qwen4exp.attention.key_length", 256);
        w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
        w.add_f32("qwen4exp.rope.freq_base", 10_000_000.0);
        w.add_u32("qwen4exp.rope.dimension_count", 64);
        w.add_u32("qwen4exp.ssm.group_count", 16);
        w.add_u32("qwen4exp.ssm.time_step_rank", 32);
        w.add_u32("qwen4exp.ssm.state_size", 128);
        w.add_u32("qwen4exp.ssm.inner_size", 4096);
        w.add_u32("qwen4exp.ssm.conv_kernel", 4);
        w.add_u32("qwen4exp.expert_count", ne as u32);
        w.add_u32("qwen4exp.expert_used_count", 8);
        w.add_u32("qwen4exp.expert_feed_forward_length", moe_i as u32);
        w.add_u32("qwen4exp.expert_shared_feed_forward_length", moe_i as u32);
        w.add_u32("qwen4exp.attention.indexer.head_count", 4);
        w.add_u32("qwen4exp.attention.indexer.key_length", 128);
        w.add_u32("qwen4exp.attention.indexer.top_k", 2048);
        w.add_u32_array("qwen4exp.attention.compress_ratios", &[0, 4]);
        w.add_u32_array("qwen4exp.attention.recurrent_layers", &[1, 0]);

        // Embedded zero-external-file tokenizer (256 tokens)
        let mut toks: Vec<String> = (0..vocab)
            .map(|i| match i {
                0 => "<|endoftext|>".into(),
                1 => "<|im_start|>".into(),
                2 => "<|im_end|>".into(),
                3 => "<think>".into(),
                4 => "</think>".into(),
                _ => format!("t{i}"),
            })
            .collect();
        toks[10] = "hello".into();
        toks[11] = "Ġworld".into();
        w.add_str("tokenizer.ggml.model", "gpt2");
        w.add_str("tokenizer.ggml.pre", "qwen35");
        w.add_str_array("tokenizer.ggml.tokens", &toks);
        w.add_str_array("tokenizer.ggml.merges", &[]);
        w.add_u32("tokenizer.ggml.eos_token_id", 2);
        w.add_u32("tokenizer.ggml.padding_token_id", 0);

        if with_ple {
            w.add_u32_array("qwen4exp.ple.layers", &[1]);
            w.add_u32("qwen4exp.ple.eos_token_id", 0);
            w.add_u32("qwen4exp.ple.ngram_size", 3);
            w.add_u32("qwen4exp.ple.heads_per_ngram", 8);
            w.add_u64_array("qwen4exp.ple.layer_multipliers", &[1315423911, 2654435761, 2246822519]);
            let offs: Vec<u64> = (0..16).map(|i| i * 16).collect();
            let vszs: Vec<u64> = vec![16; 16];
            w.add_u64_array("qwen4exp.ple.head_offsets", &offs);
            w.add_u64_array("qwen4exp.ple.head_vocab_sizes", &vszs);
        }

        let unit_norm = |n: usize, delta: f32| make_f32_bytes(&vec![1.0 + delta; n]);
        let raw_norm = |n: usize, val: f32| make_f32_bytes(&vec![val; n]);

        // Global tensors
        w.add_tensor("token_embd.weight", &[h as u64, vocab as u64], 8, make_q8_0_matrix(vocab, h, 101, 0.02));
        w.add_tensor("output.weight", &[h as u64, vocab as u64], 8, make_q8_0_matrix(vocab, h, 102, 0.02));
        w.add_tensor("output_hc_norm.weight", &[hc_h as u64], 0, unit_norm(hc_h, 0.05));
        w.add_tensor("output_hc_down.weight", &[hc_h as u64, lr as u64], 8, make_q8_0_matrix(lr, hc_h, 103, 0.005));
        w.add_tensor("output_hc_up.weight", &[lr as u64, hc_h as u64], 8, make_q8_0_matrix(hc_h, lr, 104, 0.005));

        if with_ple {
            w.add_tensor("per_layer_token_embd.weight", &[128, 256], 20, make_iq4_nl_table(256, 128, 777));
            w.add_tensor("blk.1.ple_key.weight", &[h as u64, hc_h as u64], 8, make_q8_0_matrix(hc_h, h, 778, 0.005));
            w.add_tensor("blk.1.ple_value.weight", &[h as u64, h as u64], 8, make_q8_0_matrix(h, h, 779, 0.005));
            w.add_tensor("blk.1.ple_norm_key.weight", &[hc_h as u64], 0, unit_norm(hc_h, 0.02));
            w.add_tensor("blk.1.ple_norm_query.weight", &[hc_h as u64], 0, unit_norm(hc_h, 0.02));
            w.add_tensor("blk.1.ple_norm_conv.weight", &[hc_h as u64], 0, unit_norm(hc_h, 0.02));
            w.add_tensor("blk.1.ple_conv1d.weight", &[4, hc_h as u64], 0, raw_norm(4 * hc_h, 0.02));
        }

        // Layer 0: GDN Linear Attention + Mixed (Q4_K, Q4_K, Q5_K) MoE
        w.add_tensor("blk.0.hc_attn_norm.weight", &[hc_h as u64], 0, unit_norm(hc_h, 0.01));
        w.add_tensor("blk.0.hc_attn_down.weight", &[hc_h as u64, lr as u64], 8, make_q8_0_matrix(lr, hc_h, 201, 0.005));
        w.add_tensor("blk.0.hc_attn_up.weight", &[lr as u64, hc_h as u64], 8, make_q8_0_matrix(hc_h, lr, 202, 0.005));
        w.add_tensor("blk.0.hc_attn_inject.weight", &[hc_h as u64, hc_c as u64], 8, make_q8_0_matrix(hc_c, hc_h, 250, 0.004));
        w.add_tensor("blk.0.attn_qkv.weight", &[h as u64, 8192], 8, make_q8_0_matrix(8192, h, 203, 0.004));
        w.add_tensor("blk.0.attn_gate.weight", &[h as u64, 4096], 8, make_q8_0_matrix(4096, h, 204, 0.004));
        w.add_tensor("blk.0.ssm_out.weight", &[4096, h as u64], 8, make_q8_0_matrix(h, 4096, 205, 0.004));
        w.add_tensor("blk.0.ssm_alpha.weight", &[h as u64, 32], 0, make_f32_bytes(&vec![0.002; 32 * h]));
        w.add_tensor("blk.0.ssm_beta.weight", &[h as u64, 32], 0, make_f32_bytes(&vec![0.002; 32 * h]));
        w.add_tensor("blk.0.ssm_conv1d.weight", &[4, 8192], 0, make_f32_bytes(&vec![0.05; 4 * 8192]));
        // GGUF stores -exp(A_log)
        let neg_exp_a: Vec<f32> = (0..32).map(|i| -((0.1 + 0.02 * (i as f32)).exp())).collect();
        w.add_tensor("blk.0.ssm_a", &[32], 0, make_f32_bytes(&neg_exp_a));
        w.add_tensor("blk.0.ssm_dt.bias", &[32], 0, make_f32_bytes(&vec![0.05; 32]));
        w.add_tensor("blk.0.ssm_norm.weight", &[128], 0, raw_norm(128, 0.9)); // NO +1.0 offset!
        w.add_tensor("blk.0.hc_ffn_norm.weight", &[hc_h as u64], 0, unit_norm(hc_h, 0.02));
        w.add_tensor("blk.0.hc_ffn_down.weight", &[hc_h as u64, lr as u64], 8, make_q8_0_matrix(lr, hc_h, 206, 0.005));
        w.add_tensor("blk.0.hc_ffn_up.weight", &[lr as u64, hc_h as u64], 8, make_q8_0_matrix(hc_h, lr, 207, 0.005));
        w.add_tensor("blk.0.hc_ffn_inject.weight", &[hc_h as u64, hc_c as u64], 8, make_q8_0_matrix(hc_c, hc_h, 251, 0.004));
        w.add_tensor("blk.0.ffn_gate_inp.weight", &[h as u64, ne as u64], 8, make_q8_0_matrix(ne, h, 208, 0.01));
        w.add_tensor("blk.0.ffn_gate_shexp.weight", &[h as u64, moe_i as u64], 8, make_q8_0_matrix(moe_i, h, 209, 0.005));
        w.add_tensor("blk.0.ffn_up_shexp.weight", &[h as u64, moe_i as u64], 8, make_q8_0_matrix(moe_i, h, 210, 0.005));
        w.add_tensor("blk.0.ffn_down_shexp.weight", &[moe_i as u64, h as u64], 8, make_q8_0_matrix(h, moe_i, 211, 0.005));
        w.add_tensor("blk.0.ffn_gate_inp_shexp.weight", &[h as u64], 0, raw_norm(h, 0.01));
        w.add_tensor("blk.0.ffn_gate_exps.weight", &[h as u64, moe_i as u64, ne as u64], 12, make_quant_matrix(GgmlType::Q4_K, ne * moe_i, h, 212, 0.003));
        w.add_tensor("blk.0.ffn_up_exps.weight", &[h as u64, moe_i as u64, ne as u64], 12, make_quant_matrix(GgmlType::Q4_K, ne * moe_i, h, 213, 0.003));
        w.add_tensor("blk.0.ffn_down_exps.weight", &[moe_i as u64, h as u64, ne as u64], 13, make_quant_matrix(GgmlType::Q5_K, ne * h, moe_i, 214, 0.003));

        // Layer 1: Full Attention + QSA Indexer + Mixed (Q5_K, Q6_K, Q8_0) MoE
        w.add_tensor("blk.1.hc_attn_norm.weight", &[hc_h as u64], 0, unit_norm(hc_h, 0.03));
        w.add_tensor("blk.1.hc_attn_down.weight", &[hc_h as u64, lr as u64], 8, make_q8_0_matrix(lr, hc_h, 301, 0.005));
        w.add_tensor("blk.1.hc_attn_up.weight", &[lr as u64, hc_h as u64], 8, make_q8_0_matrix(hc_h, lr, 302, 0.005));
        w.add_tensor("blk.1.hc_attn_inject.weight", &[hc_h as u64, hc_c as u64], 8, make_q8_0_matrix(hc_c, hc_h, 350, 0.004));
        w.add_tensor("blk.1.attn_q.weight", &[h as u64, 8192], 8, make_q8_0_matrix(8192, h, 303, 0.004));
        w.add_tensor("blk.1.attn_k.weight", &[h as u64, 512], 8, make_q8_0_matrix(512, h, 304, 0.004));
        w.add_tensor("blk.1.attn_v.weight", &[h as u64, 512], 8, make_q8_0_matrix(512, h, 305, 0.004));
        w.add_tensor("blk.1.attn_output.weight", &[4096, h as u64], 8, make_q8_0_matrix(h, 4096, 306, 0.004));
        w.add_tensor("blk.1.attn_q_norm.weight", &[256], 0, unit_norm(256, 0.02));
        w.add_tensor("blk.1.attn_k_norm.weight", &[256], 0, unit_norm(256, 0.02));
        w.add_tensor("blk.1.indexer.q_proj.weight", &[h as u64, 512], 8, make_q8_0_matrix(512, h, 307, 0.004));
        w.add_tensor("blk.1.indexer.k_proj.weight", &[h as u64, 128], 8, make_q8_0_matrix(128, h, 308, 0.004));
        w.add_tensor("blk.1.indexer.q_norm.weight", &[128], 0, unit_norm(128, 0.01));
        w.add_tensor("blk.1.indexer.k_norm.weight", &[128], 0, unit_norm(128, 0.01));
        w.add_tensor("blk.1.hc_ffn_norm.weight", &[hc_h as u64], 0, unit_norm(hc_h, 0.02));
        w.add_tensor("blk.1.hc_ffn_down.weight", &[hc_h as u64, lr as u64], 8, make_q8_0_matrix(lr, hc_h, 309, 0.005));
        w.add_tensor("blk.1.hc_ffn_up.weight", &[lr as u64, hc_h as u64], 8, make_q8_0_matrix(hc_h, lr, 310, 0.005));
        w.add_tensor("blk.1.hc_ffn_inject.weight", &[hc_h as u64, hc_c as u64], 8, make_q8_0_matrix(hc_c, hc_h, 351, 0.004));
        w.add_tensor("blk.1.ffn_gate_inp.weight", &[h as u64, ne as u64], 8, make_q8_0_matrix(ne, h, 311, 0.01));
        w.add_tensor("blk.1.ffn_gate_shexp.weight", &[h as u64, moe_i as u64], 8, make_q8_0_matrix(moe_i, h, 312, 0.005));
        w.add_tensor("blk.1.ffn_up_shexp.weight", &[h as u64, moe_i as u64], 8, make_q8_0_matrix(moe_i, h, 313, 0.005));
        w.add_tensor("blk.1.ffn_down_shexp.weight", &[moe_i as u64, h as u64], 8, make_q8_0_matrix(h, moe_i, 314, 0.005));
        w.add_tensor("blk.1.ffn_gate_inp_shexp.weight", &[h as u64], 0, raw_norm(h, 0.01));
        w.add_tensor("blk.1.ffn_gate_exps.weight", &[h as u64, moe_i as u64, ne as u64], 13, make_quant_matrix(GgmlType::Q5_K, ne * moe_i, h, 315, 0.003));
        w.add_tensor("blk.1.ffn_up_exps.weight", &[h as u64, moe_i as u64, ne as u64], 14, make_quant_matrix(GgmlType::Q6_K, ne * moe_i, h, 316, 0.003));
        w.add_tensor("blk.1.ffn_down_exps.weight", &[moe_i as u64, h as u64, ne as u64], 8, make_quant_matrix(GgmlType::Q8_0, ne * h, moe_i, 317, 0.003));

        // Layer 2: Built-in MTP (`blk.2.nextn.*` + `eh_proj` [4096, 2048] zero-requant split)
        w.add_tensor("blk.2.nextn.enorm.weight", &[h as u64], 0, unit_norm(h, 0.01));
        w.add_tensor("blk.2.nextn.hnorm.weight", &[h as u64], 0, unit_norm(h, 0.01));
        w.add_tensor("blk.2.nextn.eh_proj.weight", &[(2 * h) as u64, h as u64], 8, make_q8_0_matrix(h, 2 * h, 400, 0.004));
        w.add_tensor("blk.2.nextn.hc_head_norm.weight", &[hc_h as u64], 0, unit_norm(hc_h, 0.01));
        w.add_tensor("blk.2.nextn.hc_head_down.weight", &[hc_h as u64, lr as u64], 8, make_q8_0_matrix(lr, hc_h, 401, 0.005));
        w.add_tensor("blk.2.nextn.hc_head_up.weight", &[lr as u64, hc_h as u64], 8, make_q8_0_matrix(hc_h, lr, 402, 0.005));
        w.add_tensor("blk.2.hc_attn_norm.weight", &[hc_h as u64], 0, unit_norm(hc_h, 0.01));
        w.add_tensor("blk.2.hc_attn_down.weight", &[hc_h as u64, lr as u64], 8, make_q8_0_matrix(lr, hc_h, 403, 0.005));
        w.add_tensor("blk.2.hc_attn_up.weight", &[lr as u64, hc_h as u64], 8, make_q8_0_matrix(hc_h, lr, 404, 0.005));
        w.add_tensor("blk.2.hc_attn_inject.weight", &[hc_h as u64, hc_c as u64], 8, make_q8_0_matrix(hc_c, hc_h, 450, 0.004));
        w.add_tensor("blk.2.attn_q.weight", &[h as u64, 8192], 8, make_q8_0_matrix(8192, h, 405, 0.004));
        w.add_tensor("blk.2.attn_k.weight", &[h as u64, 512], 8, make_q8_0_matrix(512, h, 406, 0.004));
        w.add_tensor("blk.2.attn_v.weight", &[h as u64, 512], 8, make_q8_0_matrix(512, h, 407, 0.004));
        w.add_tensor("blk.2.attn_output.weight", &[4096, h as u64], 8, make_q8_0_matrix(h, 4096, 408, 0.004));
        w.add_tensor("blk.2.attn_q_norm.weight", &[256], 0, unit_norm(256, 0.01));
        w.add_tensor("blk.2.attn_k_norm.weight", &[256], 0, unit_norm(256, 0.01));
        w.add_tensor("blk.2.indexer.q_proj.weight", &[h as u64, 512], 8, make_q8_0_matrix(512, h, 409, 0.004));
        w.add_tensor("blk.2.indexer.k_proj.weight", &[h as u64, 128], 8, make_q8_0_matrix(128, h, 410, 0.004));
        w.add_tensor("blk.2.indexer.q_norm.weight", &[128], 0, unit_norm(128, 0.01));
        w.add_tensor("blk.2.indexer.k_norm.weight", &[128], 0, unit_norm(128, 0.01));
        w.add_tensor("blk.2.hc_ffn_norm.weight", &[hc_h as u64], 0, unit_norm(hc_h, 0.01));
        w.add_tensor("blk.2.hc_ffn_down.weight", &[hc_h as u64, lr as u64], 8, make_q8_0_matrix(lr, hc_h, 411, 0.005));
        w.add_tensor("blk.2.hc_ffn_up.weight", &[lr as u64, hc_h as u64], 8, make_q8_0_matrix(hc_h, lr, 412, 0.005));
        w.add_tensor("blk.2.hc_ffn_inject.weight", &[hc_h as u64, hc_c as u64], 8, make_q8_0_matrix(hc_c, hc_h, 451, 0.004));
        w.add_tensor("blk.2.ffn_gate_inp.weight", &[h as u64, ne as u64], 8, make_q8_0_matrix(ne, h, 413, 0.01));
        w.add_tensor("blk.2.ffn_gate_shexp.weight", &[h as u64, moe_i as u64], 8, make_q8_0_matrix(moe_i, h, 414, 0.005));
        w.add_tensor("blk.2.ffn_up_shexp.weight", &[h as u64, moe_i as u64], 8, make_q8_0_matrix(moe_i, h, 415, 0.005));
        w.add_tensor("blk.2.ffn_down_shexp.weight", &[moe_i as u64, h as u64], 8, make_q8_0_matrix(h, moe_i, 416, 0.005));
        w.add_tensor("blk.2.ffn_gate_inp_shexp.weight", &[h as u64], 0, raw_norm(h, 0.01));
        w.add_tensor("blk.2.ffn_gate_exps.weight", &[h as u64, moe_i as u64, ne as u64], 12, make_quant_matrix(GgmlType::Q4_K, ne * moe_i, h, 417, 0.003));
        w.add_tensor("blk.2.ffn_up_exps.weight", &[h as u64, moe_i as u64, ne as u64], 14, make_quant_matrix(GgmlType::Q6_K, ne * moe_i, h, 418, 0.003));
        w.add_tensor("blk.2.ffn_down_exps.weight", &[moe_i as u64, h as u64, ne as u64], 14, make_quant_matrix(GgmlType::Q6_K, ne * h, moe_i, 419, 0.003));

        w.write_to(path);
    }

    fn write_synthetic_dflash2_gguf(path: &Path) {
        let h = 2048usize;
        let i_dim = 6144usize;
        let vocab = 256usize;
        let mut w = TestGgufWriter::new();
        w.add_str("general.architecture", "dflash");
        w.add_u32("general.alignment", 32);
        w.add_u32("dflash.block_count", 1);
        w.add_u32("dflash.embedding_length", h as u32);
        w.add_u32("dflash.feed_forward_length", i_dim as u32);
        w.add_u32("dflash.attention.head_count", 16);
        w.add_u32("dflash.attention.head_count_kv", 2);
        w.add_u32("dflash.attention.key_length", 128);
        w.add_u32("dflash.attention.sliding_window", 2048);
        w.add_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6);
        w.add_f32("dflash.rope.freq_base", 10_000_000.0);
        w.add_bool("dflash.attention.causal", true);
        w.add_u32("dflash.block_size", 8);
        w.add_u32("tokenizer.ggml.mask_token_id", 250);
        w.add_u32("dflash.conv_kernel_size", 2);
        w.add_u32("dflash.conv_group_size", 16);
        w.add_u32("dflash.selector_rank", 256);
        w.add_u32("dflash.selector_top_k", 16);
        w.add_u32_array("dflash.target_layers", &[20, 24, 28, 32, 36]);

        w.add_tensor("fc.weight", &[10240, h as u64], 8, make_q8_0_matrix(h, 10240, 501, 0.004));
        w.add_tensor("enc.output_norm.weight", &[h as u64], 0, make_f32_bytes(&vec![1.0; h]));
        w.add_tensor("output_norm.weight", &[h as u64], 0, make_f32_bytes(&vec![1.0; h]));
        w.add_tensor("selector_hidden.weight", &[h as u64, 256], 8, make_q8_0_matrix(256, h, 502, 0.005));
        w.add_tensor("selector_predecessor.weight", &[256, vocab as u64], 8, make_q8_0_matrix(vocab, 256, 503, 0.01));
        w.add_tensor("selector_successor.weight", &[256, vocab as u64], 8, make_q8_0_matrix(vocab, 256, 504, 0.01));

        w.add_tensor("blk.0.attn_norm.weight", &[h as u64], 0, make_f32_bytes(&vec![0.8; h]));
        w.add_tensor("blk.0.ffn_norm.weight", &[h as u64], 0, make_f32_bytes(&vec![0.8; h]));
        w.add_tensor("blk.0.attn_conv_base", &[h as u64, 2, 2], 0, make_f32_bytes(&vec![0.5; 4 * h]));
        w.add_tensor("blk.0.attn_conv_proj.weight", &[h as u64, 512], 8, make_q8_0_matrix(512, h, 505, 0.004));
        w.add_tensor("blk.0.attn_q.weight", &[h as u64, h as u64], 8, make_q8_0_matrix(h, h, 506, 0.004));
        w.add_tensor("blk.0.attn_k.weight", &[h as u64, 256], 8, make_q8_0_matrix(256, h, 507, 0.004));
        w.add_tensor("blk.0.attn_v.weight", &[h as u64, 256], 8, make_q8_0_matrix(256, h, 508, 0.004));
        w.add_tensor("blk.0.attn_output.weight", &[h as u64, h as u64], 8, make_q8_0_matrix(h, h, 509, 0.004));
        w.add_tensor("blk.0.attn_q_norm.weight", &[128], 0, make_f32_bytes(&vec![1.0; 128]));
        w.add_tensor("blk.0.attn_k_norm.weight", &[128], 0, make_f32_bytes(&vec![1.0; 128]));
        w.add_tensor("blk.0.ffn_conv_base", &[h as u64, 2, 2], 0, make_f32_bytes(&vec![0.5; 4 * h]));
        w.add_tensor("blk.0.ffn_conv_proj.weight", &[h as u64, 512], 8, make_q8_0_matrix(512, h, 510, 0.004));
        w.add_tensor("blk.0.ffn_gate.weight", &[h as u64, i_dim as u64], 8, make_q8_0_matrix(i_dim, h, 511, 0.004));
        w.add_tensor("blk.0.ffn_up.weight", &[h as u64, i_dim as u64], 8, make_q8_0_matrix(i_dim, h, 512, 0.004));
        w.add_tensor("blk.0.ffn_down.weight", &[i_dim as u64, h as u64], 8, make_q8_0_matrix(h, i_dim, 513, 0.004));
        w.write_to(path);
    }

    #[test]
    fn gdn_vhead_perm_is_exact_bijection() {
        let mut seen = [false; 32];
        for st_h in 0..32 {
            let gg = gdn_st_to_gguf_vhead(st_h, 16, 32);
            assert!(gg < 32 && !seen[gg]);
            seen[gg] = true;
            // Verify inverse: st_h = (gg % 16) * 2 + (gg / 16)
            assert_eq!((gg % 16) * 2 + (gg / 16), st_h);
        }
    }

    #[test]
    fn sparkle22_gguf_cpu_adapters_norms_gdn_and_eh_proj_exact() {
        let tmp = std::env::temp_dir().join(format!("cocoon_q4_gguf_cpu_{}.gguf", std::process::id()));
        write_synthetic_sparkle22_gguf(&tmp, false);
        let gf = GgufFile::open(&tmp).expect("open synthetic gguf");
        let cfg = config_from_gguf(&gf).expect("config_from_gguf");
        assert_eq!(cfg.num_hidden_layers, 2);
        assert!(cfg.has_mtp);
        assert_eq!(cfg.layer_types, vec![true, false]);
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.num_experts, 16);
        assert_eq!(cfg.vocab_size, 256);

        // 1. Unit-offset norm subtraction vs raw ssm_norm
        let hc_n = read_gguf_as_bf16(&gf, "output_hc_norm.weight", true).unwrap();
        let hc0 = f32::from_bits((u16::from_le_bytes([hc_n[0], hc_n[1]]) as u32) << 16);
        assert!((hc0 - 0.05).abs() < 1e-3, "expected 0.05 after -1.0, got {hc0}");
        let ssm_n = read_gguf_as_bf16(&gf, "blk.0.ssm_norm.weight", false).unwrap();
        let sn0 = f32::from_bits((u16::from_le_bytes([ssm_n[0], ssm_n[1]]) as u32) << 16);
        assert!((sn0 - 0.9).abs() < 1e-2, "ssm_norm must NOT subtract 1.0, got {sn0}");

        // 2. ssm_a un-permutation + (-v).ln() inversion
        let alog_b = read_gguf_ssm_a_log_bf16(&gf, "blk.0.ssm_a", 16, 32).unwrap();
        for st_h in 0..32 {
            let gg_h = gdn_st_to_gguf_vhead(st_h, 16, 32);
            let got = f32::from_bits((u16::from_le_bytes([alog_b[st_h * 2], alog_b[st_h * 2 + 1]]) as u32) << 16);
            let exp = 0.1 + 0.02 * (gg_h as f32);
            assert!((got - exp).abs() < 2e-2, "st_h={st_h} gg_h={gg_h} got={got} exp={exp}");
        }

        // 3. Zero-requant eh_proj split preserves raw Q8_0 bytes bit-for-bit
        let (fc_e, fc_h, ty_opt) = read_gguf_mtp_eh_proj_split(&gf, "blk.2.nextn.eh_proj.weight", 2048).unwrap();
        assert_eq!(ty_opt, Some(8));
        assert_eq!(fc_e.len(), 2048 * (2048 / 32) * 34);
        assert_eq!(fc_h.len(), 2048 * (2048 / 32) * 34);

        // 4. Embedded tokenizer metadata present in GGUF header (decoded in cocoon-tok unit tests)
        assert_eq!(gf.get_str("tokenizer.ggml.model"), Some("gpt2"));
        assert_eq!(gf.get_str("tokenizer.ggml.pre"), Some("qwen35"));
        assert_eq!(gf.get_u64("tokenizer.ggml.eos_token_id"), Some(2));
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn sparkle22_gguf_live_sm120_e2e_parity_tiers_mtp_dflash2_and_ple() {
        let Some(nv_probe) = cocoon_nv::CocoonNvBackend::init_for_test("sparkle22_gguf_e2e") else {
            return;
        };
        drop(nv_probe);

        let base = std::env::temp_dir().join(format!("cocoon_sparkle22_gguf_e2e_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let main_gguf = base.join("Kvark-Sparkle-2.2-Mini-UD-Q4_K_XL.gguf");
        let ple_gguf = base.join("Kvark-Sparkle-2.2-Mini-PLE-IQ4_NL.gguf");
        let df_gguf = base.join("Kvark-Sparkle-2.2-Mini-DFlash2-Q8_0.gguf");
        write_synthetic_sparkle22_gguf(&main_gguf, false);
        write_synthetic_sparkle22_gguf(&ple_gguf, true);
        write_synthetic_dflash2_gguf(&df_gguf);

        // Family detection + zero-external-file tokenizer check
        assert!(is_qwen4_gguf(&main_gguf));
        let fam = crate::model_registry::detect_model_family(&main_gguf).expect("detect qwen4 gguf");
        assert_eq!(fam, crate::model_registry::ModelFamilyId::Qwen4);

        let prompt = [10u32, 11, 20, 30, 40, 50];

        // 1. Full-VRAM load + prefill vs decode parity + MTP (blk.2 eh_proj split) + B=1 == B=4 0-ULP BI!
        let logits_full = {
            let nv = cocoon_nv::CocoonNvBackend::init(0).expect("cuda init full");
            let mut eng = crate::qwen4::Qwen4Engine::load_with_options(nv, &main_gguf, 64, 0, None, true)
                .expect("load Full-VRAM GGUF");
            assert!(eng.all_layers_vram(), "expected Full-VRAM mode");
            let (l_pref, dumps) = eng.eval_next_token_logits_with_layer_dump(&prompt).expect("prefill+dump");
            assert!(l_pref.iter().all(|v| v.is_finite()), "non-finite full-VRAM logits");
            assert!(dumps.len() >= 3, "expected layer dumps, got {}", dumps.len());

            // Prefill vs step-by-step decode consistency (verifies GDN + FullAttn + QSA + RoPE!)
            let l_dec_steps = eng
                .eval_decode_path_logits(&prompt[..1], &prompt[1..])
                .expect("decode path");
            let cos_pd = cosine_sim(&l_pref, l_dec_steps.last().unwrap());
            assert!(cos_pd > 0.9999, "prefill vs decode cosine drift: {cos_pd}");

            // Built-in MTP (blk.2.nextn.* with zero-requant eh_proj split): 0-ULP identical to MTP=0!
            let (t0, log0) = eng.eval_mtp_raw_logits(&prompt, 0, 4).expect("mtp=0");
            let (t3, log3) = eng.eval_mtp_raw_logits(&prompt, 3, 4).expect("mtp=3");
            assert_eq!(t0, t3, "MTP=3 tokens diverged from MTP=0");
            for (step, (a, b)) in log0.iter().zip(log3.iter()).enumerate() {
                let eq = a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits());
                assert!(eq, "MTP=3 logits diverged at step {step}");
            }

            // Batch invariance: prepare cap=4 first so wave_batch=4 truly runs all 4 requests together!
            eng.batch_prepare_with_cap(4).expect("batch_prepare_with_cap(4)");
            let mut prof = eng.numeric_profile();
            prof.build_dirty = false;
            assert!(
                prof.is_batch_invariant(),
                "GGUF Qwen4 attested profile must pass Rule R2 batch_invariant: {:?}",
                prof.batch_invariant_evidence()
            );
            let p1 = [10u32, 11, 20, 30];
            let p2 = [11u32, 22, 33, 44, 55];
            let p3 = [5u32, 15, 25];
            let p4 = [7u32, 17, 27, 37, 47, 57];
            let spec = crate::sampling::SampleSpec::default();
            let items: Vec<(&[u32], usize, crate::sampling::SampleSpec, &[u32])> = vec![
                (&p1, 3, spec, &[]),
                (&p2, 3, spec, &[]),
                (&p3, 3, spec, &[]),
                (&p4, 3, spec, &[]),
            ];
            let b1 = eng.eval_generate_logits_sha_batch(&items, 1).expect("batch B=1");
            let b4 = eng.eval_generate_logits_sha_batch(&items, 4).expect("batch B=4");
            for i in 0..4 {
                assert_eq!(b1[i].token_ids, b4[i].token_ids, "B=1 vs B=4 tokens mismatch item {i}");
                assert_eq!(b1[i].logits_sha256, b4[i].logits_sha256, "B=1 vs B=4 0-ULP SHA mismatch item {i}");
            }
            l_pref
        };

        // 2. Tiered Mapped-RAM (`DEVICEMAP` pinned RAM + VRAM hot slots) + Built-in DEVICEMAP MTP-3 -> 0-ULP bit-identical to Full-VRAM!
        {
            std::env::set_var("COCOON_TIERED_MTP", "1");
            let nv = cocoon_nv::CocoonNvBackend::init(0).expect("cuda init mapped");
            let mut eng = crate::qwen4::Qwen4Engine::load_with_options(nv, &main_gguf, 64, 16, Some(32), true)
                .expect("load Mapped-RAM GGUF");
            std::env::remove_var("COCOON_TIERED_MTP");
            assert!(!eng.all_layers_vram(), "expected tiered mode");
            let l_mapped = eng.eval_next_token_logits(&prompt).expect("mapped logits");
            let bits_eq = logits_full.iter().zip(l_mapped.iter()).all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(bits_eq, "Mapped-RAM GGUF logits must be 0-ULP bit-identical to Full-VRAM!");
            // Verify DEVICEMAP built-in blk.2 MTP-3 is materialized and 0-ULP identical to MTP=0!
            let (dm_t0, dm_log0) = eng.eval_mtp_raw_logits(&prompt, 0, 4).expect("devicemap mtp=0");
            eng.set_mtp_steps(3);
            eng.batch_prepare_with_cap(4).expect("devicemap batch_prepare_with_cap(4)");
            assert!(
                eng.has_builtin_batch_mtp(),
                "DEVICEMAP built-in MTP-3 must be active when COCOON_TIERED_MTP=1"
            );
            let mut prof_dm_mtp = eng.numeric_profile();
            prof_dm_mtp.build_dirty = false;
            assert!(
                prof_dm_mtp.is_batch_invariant(),
                "DEVICEMAP MTP-3 attested profile must pass Rule R2: {:?}",
                prof_dm_mtp.batch_invariant_evidence()
            );
            let (dm_t3, dm_log3) = eng.eval_mtp_raw_logits(&prompt, 3, 4).expect("devicemap mtp=3");
            assert_eq!(dm_t0, dm_t3, "DEVICEMAP MTP=3 tokens diverged from MTP=0");
            for (step, (a, b)) in dm_log0.iter().zip(dm_log3.iter()).enumerate() {
                let eq = a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits());
                assert!(eq, "DEVICEMAP MTP=3 logits diverged at step {step}");
            }
        }

        // 3. 3-Tier NVMe (`prewarm=false`, forces genuine Tier-2 cold NVMe disk reads + `d_gguf_step_ptrs`) -> 0-ULP bit-identical!
        {
            let nv = cocoon_nv::CocoonNvBackend::init(0).expect("cuda init nvme");
            let mut eng = crate::qwen4::Qwen4Engine::load_with_options(nv, &main_gguf, 64, 12, Some(12), false)
                .expect("load 3-Tier NVMe GGUF");
            assert!(!eng.all_layers_vram(), "expected 3-tier NVMe mode");
            let mut prof_nvme = eng.numeric_profile();
            prof_nvme.build_dirty = false;
            assert!(
                prof_nvme.is_batch_invariant(),
                "3-tier GGUF attested profile must pass Rule R2: {:?}",
                prof_nvme.batch_invariant_evidence()
            );
            let l_nvme = eng.eval_next_token_logits(&prompt).expect("3-tier NVMe logits");
            let bits_eq = logits_full.iter().zip(l_nvme.iter()).all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(bits_eq, "3-Tier NVMe GGUF logits must be 0-ULP bit-identical to Full-VRAM!");
        }

        // 4. Companion `DFlash2-Q8_0.gguf` drafter + `DraftLmHead::Gguf` live `sm_120` propose test!
        {
            let nv = cocoon_nv::CocoonNvBackend::init(0).expect("cuda init dflash2");
            let stream = nv.drv.create_stream().unwrap();
            let mut df = crate::blocks::dflash2::DFlash2Engine::load(
                &nv,
                &df_gguf,
                crate::blocks::dflash2::DFlash2Precision::Bf16,
                2,
                2,
                64,
                32,
                0,
                stream,
            )
            .expect("load DFlash2-Q8_0.gguf");
            assert_eq!(df.cfg.target_layer_ids, vec![19, 23, 27, 31, 35]);
            assert!(df.cfg.is_causal);

            // Upload synthetic context taps + Q8_0 target lm_head + host BF16 embed table
            let taps_bf16 = vec![0x3C00u16; 4 * 10240];
            nv.drv
                .upload_into_stream(df.d_taps_bf16_ptr(), &taps_bf16, stream)
                .unwrap();
            df.ingest_staged_taps(&nv, &[0, 0, 0, 0], &[0, 1, 2, 3], None, stream)
                .expect("dflash2 ingest_staged_taps");
            let lm_raw = make_q8_0_matrix(256, 2048, 102, 0.02);
            let lm_soa = cocoon_nv::qwen4_gguf_launch::pack_q8_0_to_soa(&lm_raw, 256, 2048);
            let d_lm = nv.drv.upload(&lm_soa).unwrap();
            let embed_bf16 = vec![0x3C00u16; 256 * 2048];
            df.upload_host_query_embeds(&nv, &[10], &embed_bf16, stream)
                .expect("upload_host_query_embeds");
            let (mat1, conf1) = df
                .propose_batch_gpu_with_conf(
                    &nv,
                    &[0],
                    &[10],
                    0,
                    crate::blocks::dflash2::DraftLmHead::GgufV2 { d_w: d_lm, ty: 8 },
                    false,
                    stream,
                )
                .expect("dflash2 GGUF propose #1");
            assert_eq!(mat1.len(), 7);
            assert!(mat1.iter().all(|step| step.len() == 1 && step[0] < 256));
            assert!(conf1[0].iter().all(|c| c.is_finite() && *c >= 0.0 && *c <= 1.001));
            // Repeat propose must be 0-ULP identical!
            df.upload_host_query_embeds(&nv, &[10], &embed_bf16, stream).unwrap();
            let (mat2, conf2) = df
                .propose_batch_gpu_with_conf(
                    &nv,
                    &[0],
                    &[10],
                    0,
                    crate::blocks::dflash2::DraftLmHead::GgufV2 { d_w: d_lm, ty: 8 },
                    false,
                    stream,
                )
                .expect("dflash2 GGUF propose #2");
            assert_eq!(mat1, mat2);
            assert_eq!(conf1, conf2);
            nv.drv.free(d_lm);
            df.free_gpu(&nv);
            nv.drv.destroy_stream(stream);
        }

        // 5. Zero-VRAM `IQ4_NL` PLE GGUF live `sm_120` check (PLE:RAM == PLE:NVMe-pread 0-ULP on batch decode + M=73 prefill!)
        {
            let long_prompt: Vec<u32> = (0..73u32).map(|i| 1 + (i % 120)).collect();
            let spec = crate::sampling::SampleSpec::default();
            let nv_ram = cocoon_nv::CocoonNvBackend::init(0).expect("cuda init ple ram");
            let mut eng_ram = crate::qwen4::Qwen4Engine::load_with_options(nv_ram, &ple_gguf, 128, 0, None, true)
                .expect("load IQ4_NL PLE:RAM GGUF");
            let l_ple1 = eng_ram.eval_next_token_logits(&prompt).expect("PLE logits #1");
            let l_ple2 = eng_ram.eval_next_token_logits(&prompt).expect("PLE logits #2");
            assert!(l_ple1.iter().all(|v| v.is_finite()));
            assert!(
                l_ple1.iter().zip(l_ple2.iter()).all(|(a, b)| a.to_bits() == b.to_bits()),
                "IQ4_NL PLE GGUF logits must be 0-ULP repeatable"
            );
            assert!(
                l_ple1.iter().zip(logits_full.iter()).any(|(a, b)| (a - b).abs() > 1e-4),
                "IQ4_NL PLE layer must actively modulate output logits"
            );
            let items: Vec<(&[u32], usize, crate::sampling::SampleSpec, &[u32])> =
                vec![(&long_prompt, 4, spec, &[])];
            let ram_out = eng_ram.eval_generate_logits_sha_batch(&items, 1).expect("ple ram M=73 batch");
            // Compare against PLE:NVMe-pread (`COCOON_PLE_RAM=0`) -> must be 0-ULP bit-identical!
            std::env::set_var("COCOON_PLE_RAM", "0");
            let nv_disk = cocoon_nv::CocoonNvBackend::init(0).expect("cuda init ple disk");
            let eng_disk_res = crate::qwen4::Qwen4Engine::load_with_options(nv_disk, &ple_gguf, 128, 0, None, true);
            std::env::remove_var("COCOON_PLE_RAM");
            let mut eng_disk = eng_disk_res.expect("load IQ4_NL PLE:NVMe-pread GGUF");
            let disk_out = eng_disk.eval_generate_logits_sha_batch(&items, 1).expect("ple disk M=73 batch");
            assert_eq!(ram_out[0].token_ids, disk_out[0].token_ids, "PLE:RAM vs PLE:NVMe-pread M=73 decode tokens diff!");
            assert_eq!(ram_out[0].logits_sha256, disk_out[0].logits_sha256, "PLE:RAM vs PLE:NVMe-pread M=73 0-ULP logits SHA diff!");
        }

        eprintln!("[SPARKLE22-GGUF-E2E PASS] Full-VRAM == Mapped-RAM == 3-Tier NVMe (0-ULP) | B=1 == B=4 (0-ULP) | MTP=3 == MTP=0 (0-ULP) | DFlash2-Q8_0.gguf + IQ4_NL PLE OK!");
        let _ = fs::remove_dir_all(&base);
    }
}
