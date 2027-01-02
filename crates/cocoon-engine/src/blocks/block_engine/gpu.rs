//! GPU `BlockEngine` runtime executing arbitrary `ModelSpec` graphs via reusable `blocks::*`.
//!
//! Supports Dense GQA, Sliding-Window GQA, Sparse Indexed GQA (`index_topk <= 2048`),
//! Standard/NoPE Latent MLA + optional Decoupled DSA (DeepSeek-V3 / GLM-5 / Kimi-K2 / Kimi-Linear),
//! Chunkwise WY-64 + batched-decode GDN linear attention, Gated DeltaProduct (GDP,
//! `1 <= H <= 4` Householder reflections), Kimi Delta Attention (KDA channel-wise decay),
//! MiniMax Lightning Attention (ALiBi head-interleaved SiLU recurrence), Wide Residual
//! (`W <= 8`) + Parallel Shortcut MoE, PostNorm scaled residuals (`alpha/beta`), per-layer
//! QK-Norm, dense SwiGLU / GeGLU / ClampedReLU2 FFNs, and general GPU Routed MoE
//! (Softmax + Grouped Sigmoid+Bias + `block_sparse_moe` `w1/w2/w3` + optional shared expert +
//! `first_k_dense_replace`) across BF16, FP8-b128, NVFP4-g16, OCP MXFP4, and OCP MXFP8 weights,
//! with streaming, continuous batching, 64-token Paged KV / Latent KV (`PagedKvPool`) +
//! zero-copy prefix cache, lazy per-`B` CUDA Graph capture/replay (`BatchGraphTable`),
//! `default`/`linear`/`yarn`/`llama3`/`proportional` RoPE scaling, `UnitOffset` RMSNorm,
//! and bit-exact preemption save/restore (`PreemptedSlotRamState`).
//!
//! Fails closed explicitly on unsupported multimodal 3D `mrope`, unknown `rope_type`,
//! unsupported GDN head dims (`!= 128`), or MLA/DSA/MoE/GDP/KDA/Lightning/WideRes/MXFP shapes
//! exceeding Lean-4-proved kernel bounds (`proofs/block_engine_b1_safety.lean`,
//! `proofs/block_engine_b2_mla_dsa_safety.lean`, `proofs/block_engine_b3_gemma4_safety.lean`,
//! `proofs/block_engine_b4_nemochonk_safety.lean`,
//! `proofs/block_engine_b5_kda_lightning_safety.lean`).

use super::b6_ergo;
use super::b6_kimi;
use super::b6_loop_glm;
use super::b6_mamba2;
use super::config::{
    BlockExecutionPlan, BlockFfnActivation, BlockLayerRoute, BlockModelConfig, BlockMoeScoring,
};
use crate::blocks::paged_batch::{
    BatchGraphTable, PagedKvPool, PreemptedSlotRamState, BLOCK_MAX_BATCH, KV_BLOCK_TOKENS,
    PAGED_KV_NUM_SPLITS,
};
use crate::blocks::{
    DenseLinearBlock, GdnRecurrentBlock, LmHeadBlock, RmsNormBlock, RmsNormKind,
    TokenEmbeddingBlock,
};
use crate::model_spec::{LayerFfnKind, LayerMixerKind, ModelSpec, QuantScheme};
use crate::olmoe::{GenParams, GenStats};
use crate::qwen4::{BatchGenResult, DenseWeight};
use crate::sampling::{GpuLogitsSampler, SampleSpec, SampledToken};
use cocoon_core::{BackendError, CocoonBackend};
use cocoon_format::profile::{NumericProfile, ProfileMode};
use cocoon_format::safetensors::{read_exact_at_file, SafeDtype, SafeTensorEntry, SafeTensorsShard};
use cocoon_nv::driver::{CuDevicePtr, CuStream};
use cocoon_nv::{CocoonNvBackend, ExecPhase};
use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::Instant;

const DEFAULT_PREFILL_CHUNK: usize = 512;

pub(super) struct ShardStore {
    shards: Vec<SafeTensorsShard>,
    files: Vec<File>,
    index: HashMap<String, usize>,
}

impl ShardStore {
    fn open(dir: &Path) -> Result<Self, BackendError> {
        let mut paths: Vec<PathBuf> = Vec::new();
        for ent in fs::read_dir(dir)
            .map_err(|e| BackendError::Device(format!("BlockEngine read_dir {}: {e}", dir.display())))?
        {
            let p = ent.map_err(|e| BackendError::Device(e.to_string()))?.path();
            if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                paths.push(p);
            }
        }
        paths.sort();
        if paths.is_empty() {
            return Err(BackendError::Device(format!(
                "BlockEngine found no .safetensors shards in {}",
                dir.display()
            )));
        }
        let mut shards = Vec::with_capacity(paths.len());
        let mut files = Vec::with_capacity(paths.len());
        let mut index = HashMap::new();
        for (i, p) in paths.iter().enumerate() {
            let sh = SafeTensorsShard::open_header(p)
                .map_err(|e| BackendError::Device(format!("open shard {}: {e}", p.display())))?;
            for name in sh.tensors.keys() {
                index.insert(name.clone(), i);
            }
            let f = File::open(p)
                .map_err(|e| BackendError::Device(format!("open file {}: {e}", p.display())))?;
            shards.push(sh);
            files.push(f);
        }
        Ok(Self { shards, files, index })
    }

    pub(super) fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub(super) fn read_raw(&self, name: &str) -> Result<(SafeTensorEntry, Vec<u8>), BackendError> {
        let &si = self
            .index
            .get(name)
            .ok_or_else(|| BackendError::Shape(format!("BlockEngine missing tensor '{name}'")))?;
        let ent = self.shards[si].tensors[name].clone();
        let nbytes = ent.end - ent.start;
        let mut buf = vec![0u8; nbytes];
        read_exact_at_file(&self.files[si], self.shards[si].data_base + ent.start as u64, &mut buf)
            .map_err(|e| BackendError::Device(format!("pread '{name}': {e}")))?;
        Ok((ent, buf))
    }

    pub(super) fn upload_bf16(
        &self,
        nv: &CocoonNvBackend,
        name: &str,
        owned: &mut Vec<CuDevicePtr>,
        vram: &mut usize,
    ) -> Result<CuDevicePtr, BackendError> {
        let (ent, raw) = self.read_raw(name)?;
        let bf16_bytes: Vec<u8> = match ent.dtype {
            SafeDtype::BF16 => raw,
            SafeDtype::F32 => {
                let mut out = Vec::with_capacity(raw.len() / 2);
                for ch in raw.chunks_exact(4) {
                    let bits = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    let b16 = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) as u16;
                    out.extend_from_slice(&b16.to_le_bytes());
                }
                out
            }
            other => {
                return Err(BackendError::Shape(format!(
                    "BlockEngine tensor '{name}' expected BF16/F32, got {other:?}"
                )));
            }
        };
        let ptr = nv.drv.upload(&bf16_bytes)?;
        owned.push(ptr);
        *vram += bf16_bytes.len();
        Ok(ptr)
    }

    pub(super) fn read_bf16_bytes(&self, name: &str) -> Result<(SafeTensorEntry, Vec<u8>), BackendError> {
        let (ent, raw) = self.read_raw(name)?;
        let bf16_bytes: Vec<u8> = match ent.dtype {
            SafeDtype::BF16 => raw,
            SafeDtype::F32 => {
                let mut out = Vec::with_capacity(raw.len() / 2);
                for ch in raw.chunks_exact(4) {
                    let bits = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    let b16 = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) as u16;
                    out.extend_from_slice(&b16.to_le_bytes());
                }
                out
            }
            other => {
                return Err(BackendError::Shape(format!(
                    "BlockEngine tensor '{name}' expected BF16/F32, got {other:?}"
                )));
            }
        };
        Ok((ent, bf16_bytes))
    }

    pub(super) fn read_f32_scalar(&self, name: &str) -> Result<f32, BackendError> {
        let (ent, raw) = self.read_raw(name)?;
        Ok(match ent.dtype {
            SafeDtype::F32 if raw.len() >= 4 => {
                f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])
            }
            SafeDtype::BF16 if raw.len() >= 2 => {
                let b = u16::from_le_bytes([raw[0], raw[1]]);
                f32::from_bits((b as u32) << 16)
            }
            _ => 1.0,
        })
    }

    fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>, BackendError> {
        let (ent, raw) = self.read_raw(name)?;
        match ent.dtype {
            SafeDtype::F32 => Ok(raw
                .chunks_exact(4)
                .map(|ch| f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
                .collect()),
            SafeDtype::BF16 => Ok(raw
                .chunks_exact(2)
                .map(|ch| {
                    let b = u16::from_le_bytes([ch[0], ch[1]]);
                    f32::from_bits((b as u32) << 16)
                })
                .collect()),
            other => Err(BackendError::Shape(format!(
                "BlockEngine tensor '{name}' expected F32/BF16, got {other:?}"
            ))),
        }
    }

    pub(super) fn upload_f32(
        &self,
        nv: &CocoonNvBackend,
        name: &str,
        owned: &mut Vec<CuDevicePtr>,
        vram: &mut usize,
    ) -> Result<CuDevicePtr, BackendError> {
        let f32_vals = self.read_f32_vec(name)?;
        let ptr = nv.drv.upload(&f32_vals)?;
        owned.push(ptr);
        *vram += f32_vals.len() * 4;
        Ok(ptr)
    }

    fn upload_wide_res_logit_vec(
        &self,
        nv: &CocoonNvBackend,
        name: &str,
        kind: &str,
        max_forget: f32,
        owned: &mut Vec<CuDevicePtr>,
        vram: &mut usize,
    ) -> Result<CuDevicePtr, BackendError> {
        let raw = self.read_f32_vec(name)?;
        let vals: Vec<f32> = raw
            .into_iter()
            .map(|x| match kind {
                "read" => 1.0f32 / (1.0f32 + (-x).exp()),
                "write" => 2.0f32 / (1.0f32 + (-x).exp()),
                "retain" => 1.0f32 - max_forget / (1.0f32 + x.exp()),
                _ => x,
            })
            .collect();
        let ptr = nv.drv.upload(&vals)?;
        owned.push(ptr);
        *vram += vals.len() * 4;
        Ok(ptr)
    }

    fn tensor_shape(&self, name: &str) -> Result<Vec<usize>, BackendError> {
        let &si = self
            .index
            .get(name)
            .ok_or_else(|| BackendError::Shape(format!("BlockEngine missing tensor '{name}'")))?;
        Ok(self.shards[si].tensors[name].shape.clone())
    }

    fn decode_matrix_f32(
        &self,
        base_name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, BackendError> {
        let w_name = format!("{base_name}.weight");
        let s2_name = format!("{base_name}.weight_scale_2");
        let sc_name = format!("{base_name}.weight_scale");
        let sinv_name = format!("{base_name}.weight_scale_inv");
        let qsc_name = format!("{base_name}.qscale_weight");

        let e4m3_to_f32 = |byte: u8| -> f32 {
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
        };

        if self.has(&s2_name) && self.has(&sc_name) {
            if !cols.is_multiple_of(16) {
                return Err(BackendError::Shape(format!(
                    "BlockEngine NVFP4 '{base_name}' requires cols%16==0, got cols={cols}"
                )));
            }
            let (_, w_raw) = self.read_raw(&w_name)?;
            let (_, s_raw) = self.read_raw(&sc_name)?;
            let s2 = self.read_f32_scalar(&s2_name)?;
            if w_raw.len() != rows * (cols / 2) || s_raw.len() != rows * (cols / 16) {
                return Err(BackendError::Shape(format!(
                    "BlockEngine NVFP4 '{base_name}' byte mismatch"
                )));
            }
            const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
            let mut out = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    let b = w_raw[r * (cols / 2) + (c / 2)];
                    let nib = if c % 2 == 0 { b & 0xF } else { b >> 4 };
                    let mag = E2M1[(nib & 0x7) as usize];
                    let v = if (nib & 0x8) != 0 { -mag } else { mag };
                    let sc = e4m3_to_f32(s_raw[r * (cols / 16) + (c / 16)]) * s2;
                    out[r * cols + c] = v * sc;
                }
            }
            return Ok(out);
        }

        if self.has(&sinv_name) {
            let (w_ent, w_raw) = self.read_raw(&w_name)?;
            let (s_ent, s_raw) = self.read_raw(&sinv_name)?;
            if matches!(s_ent.dtype, SafeDtype::U8 | SafeDtype::F8E8M0)
                && matches!(w_ent.dtype, SafeDtype::F8E4M3 | SafeDtype::U8)
                && cols.is_multiple_of(32)
                && w_raw.len() == rows * cols
                && s_raw.len() == rows * (cols / 32)
            {
                let ue8m0_to_f32 = |e: u8| -> f32 {
                    if e == 0 {
                        f32::from_bits(0x0040_0000)
                    } else if e == 255 {
                        0.0
                    } else {
                        f32::from_bits((e as u32) << 23)
                    }
                };
                let mut out = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    for c in 0..cols {
                        let sc = ue8m0_to_f32(s_raw[r * (cols / 32) + (c / 32)]);
                        out[r * cols + c] = e4m3_to_f32(w_raw[r * cols + c]) * sc;
                    }
                }
                return Ok(out);
            }
            let sc_cols = cols.div_ceil(128);
            let sc_rows = rows.div_ceil(128);
            if w_raw.len() != rows * cols || s_raw.len() != sc_rows * sc_cols * 4 {
                return Err(BackendError::Shape(format!(
                    "BlockEngine FP8-b128 '{base_name}' byte mismatch"
                )));
            }
            let scales: Vec<f32> = s_raw
                .chunks_exact(4)
                .map(|ch| f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
                .collect();
            let mut out = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let sr = r / 128;
                for c in 0..cols {
                    let sc = scales[sr * sc_cols + (c / 128)];
                    out[r * cols + c] = e4m3_to_f32(w_raw[r * cols + c]) * sc;
                }
            }
            return Ok(out);
        }

        let mx_sc_name = if self.has(&sc_name) {
            Some(sc_name.as_str())
        } else if self.has(&qsc_name) {
            Some(qsc_name.as_str())
        } else {
            None
        };
        if let Some(mx_sc) = mx_sc_name {
            if !cols.is_multiple_of(32) {
                return Err(BackendError::Shape(format!(
                    "BlockEngine OCP MXFP '{base_name}' requires cols%32==0, got cols={cols}"
                )));
            }
            let (w_ent, w_raw) = self.read_raw(&w_name)?;
            let (s_ent, s_raw) = self.read_raw(mx_sc)?;
            if w_ent.dtype == SafeDtype::BF16
                && s_ent.dtype == SafeDtype::F32
                && w_raw.len() == rows * cols * 2
                && s_raw.len() == rows * (cols / 32) * 4
            {
                // Real Mistral 5 BF16 + F32 power-of-2 qscale_weight -> MXFP8 E4M3FN dequant
                let scales: Vec<f32> = s_raw
                    .chunks_exact(4)
                    .map(|ch| f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
                    .collect();
                let mut out = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    for g in 0..(cols / 32) {
                        let sc = scales[r * (cols / 32) + g];
                        let inv_sc = if sc > 0.0 && sc.is_finite() { 1.0 / sc } else { 0.0 };
                        for j in 0..32 {
                            let idx = r * cols + g * 32 + j;
                            let b = u16::from_le_bytes([w_raw[idx * 2], w_raw[idx * 2 + 1]]);
                            let wf = f32::from_bits((b as u32) << 16);
                            let q = f32_to_e4m3fn_byte((wf * inv_sc).clamp(-448.0, 448.0));
                            out[idx] = e4m3_to_f32(q) * sc;
                        }
                    }
                }
                return Ok(out);
            }
            if s_raw.len() != rows * (cols / 32) {
                return Err(BackendError::Shape(format!(
                    "BlockEngine OCP MXFP '{base_name}' scale byte mismatch"
                )));
            }
            let ue8m0_to_f32 = |e: u8| -> f32 {
                if e == 0 {
                    f32::from_bits(0x0040_0000)
                } else if e == 255 {
                    0.0
                } else {
                    f32::from_bits((e as u32) << 23)
                }
            };
            if w_ent.dtype == SafeDtype::U8 && w_raw.len() == rows * (cols / 2) {
                const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
                let mut out = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    for c in 0..cols {
                        let b = w_raw[r * (cols / 2) + (c / 2)];
                        let nib = if c % 2 == 0 { b & 0xF } else { b >> 4 };
                        let mag = E2M1[(nib & 0x7) as usize];
                        let v = if (nib & 0x8) != 0 { -mag } else { mag };
                        let sc = ue8m0_to_f32(s_raw[r * (cols / 32) + (c / 32)]);
                        out[r * cols + c] = v * sc;
                    }
                }
                return Ok(out);
            }
            if matches!(w_ent.dtype, SafeDtype::F8E4M3 | SafeDtype::U8) && w_raw.len() == rows * cols {
                let mut out = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    for c in 0..cols {
                        let sc = ue8m0_to_f32(s_raw[r * (cols / 32) + (c / 32)]);
                        out[r * cols + c] = e4m3_to_f32(w_raw[r * cols + c]) * sc;
                    }
                }
                return Ok(out);
            }
        }

        let (ent, raw) = self.read_raw(&w_name)?;
        let out: Vec<f32> = match ent.dtype {
            SafeDtype::BF16 => raw
                .chunks_exact(2)
                .map(|ch| f32::from_bits((u16::from_le_bytes([ch[0], ch[1]]) as u32) << 16))
                .collect(),
            SafeDtype::F32 => raw
                .chunks_exact(4)
                .map(|ch| f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
                .collect(),
            other => {
                return Err(BackendError::Shape(format!(
                    "BlockEngine '{w_name}' expected BF16/F32/FP8/NVFP4, got {other:?}"
                )));
            }
        };
        if out.len() != rows * cols {
            return Err(BackendError::Shape(format!(
                "BlockEngine '{w_name}' shape mismatch: got {} elems, expected {rows}*{cols}",
                out.len()
            )));
        }
        Ok(out)
    }

    /// Split MLA `kv_b_proj [N_h * (d_nope + d_v), r_kv]` into absorbed BF16 tensors:
    /// - `w_uk_t [N_h, r_kv, d_nope]` (transposed for coalesced query absorption)
    /// - `w_uv   [N_h, d_v, r_kv]`    (for coalesced output un-absorption)
    #[allow(clippy::too_many_arguments)]
    fn upload_mla_kv_b_split(
        &self,
        nv: &CocoonNvBackend,
        base_name: &str,
        nq: usize,
        d_nope: usize,
        d_v: usize,
        r_kv: usize,
        owned: &mut Vec<CuDevicePtr>,
        vram: &mut usize,
    ) -> Result<(CuDevicePtr, CuDevicePtr), BackendError> {
        let rows = nq * (d_nope + d_v);
        let mat = self.decode_matrix_f32(base_name, rows, r_kv)?;
        let f32_to_bf16 = |v: f32| -> u16 {
            let bits = v.to_bits();
            ((bits.wrapping_add(0x7FFF).wrapping_add((bits >> 16) & 1)) >> 16) as u16
        };
        let mut w_uk_t = vec![0u16; nq * r_kv * d_nope];
        let mut w_uv = vec![0u16; nq * d_v * r_kv];
        for h in 0..nq {
            let head_row0 = h * (d_nope + d_v);
            for d in 0..d_nope {
                let src_row = (head_row0 + d) * r_kv;
                for r in 0..r_kv {
                    w_uk_t[(h * r_kv + r) * d_nope + d] = f32_to_bf16(mat[src_row + r]);
                }
            }
            for v in 0..d_v {
                let src_row = (head_row0 + d_nope + v) * r_kv;
                let dst_row = (h * d_v + v) * r_kv;
                for r in 0..r_kv {
                    w_uv[dst_row + r] = f32_to_bf16(mat[src_row + r]);
                }
            }
        }
        let d_w_uk_t = nv.drv.upload(&w_uk_t)?;
        let d_w_uv = nv.drv.upload(&w_uv)?;
        owned.extend_from_slice(&[d_w_uk_t, d_w_uv]);
        *vram += (w_uk_t.len() + w_uv.len()) * 2;
        Ok((d_w_uk_t, d_w_uv))
    }

    fn upload_moe_ffn(
        &self,
        nv: &CocoonNvBackend,
        lp: &str,
        cfg: &BlockModelConfig,
        owned: &mut Vec<CuDevicePtr>,
        vram: &mut usize,
    ) -> Result<GpuMoeFfnWeights, BackendError> {
        let router_w_name = if self.has(&format!("{lp}.mixer.gate.weight")) {
            format!("{lp}.mixer.gate.weight")
        } else if self.has(&format!("{lp}.gate.weight")) {
            format!("{lp}.gate.weight")
        } else if self.has(&format!("{lp}.router.proj.weight")) {
            format!("{lp}.router.proj.weight")
        } else if self.has(&format!("{lp}.block_sparse_moe.gate.weight")) {
            format!("{lp}.block_sparse_moe.gate.weight")
        } else {
            format!("{lp}.mlp.gate.weight")
        };
        let router_w_bf16 = self.upload_bf16(nv, &router_w_name, owned, vram)?;
        let router_scale_name = format!("{lp}.router.scale");
        let router_scale_bf16 = if self.has(&router_scale_name) {
            self.upload_bf16(nv, &router_scale_name, owned, vram)?
        } else {
            0
        };
        let per_exp_name = format!("{lp}.router.per_expert_scale");
        let per_expert_scale_f32 = if self.has(&per_exp_name) {
            self.upload_f32(nv, &per_exp_name, owned, vram)?
        } else {
            0
        };
        let router_bias_f32 = if self.has(&format!("{lp}.mixer.gate.e_score_correction_bias")) {
            self.upload_f32(nv, &format!("{lp}.mixer.gate.e_score_correction_bias"), owned, vram)?
        } else if self.has(&format!("{lp}.router_biases")) {
            self.upload_f32(nv, &format!("{lp}.router_biases"), owned, vram)?
        } else if self.has(&format!("{lp}.block_sparse_moe.gate.e_score_correction_bias")) {
            self.upload_f32(nv, &format!("{lp}.block_sparse_moe.gate.e_score_correction_bias"), owned, vram)?
        } else if self.has(&format!("{lp}.block_sparse_moe.e_score_correction_bias")) {
            self.upload_f32(nv, &format!("{lp}.block_sparse_moe.e_score_correction_bias"), owned, vram)?
        } else if self.has(&format!("{lp}.mlp.gate.e_score_correction_bias")) {
            self.upload_f32(nv, &format!("{lp}.mlp.gate.e_score_correction_bias"), owned, vram)?
        } else {
            0
        };
        let ne = cfg.num_experts;
        let h = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let (latent_down, latent_norm, latent_up, latent_dim) = if cfg.moe_latent_size > 0
            && self.has(&format!("{lp}.routed_expert_down_proj.weight"))
        {
            let ld = self.upload_block_weight(nv, &format!("{lp}.routed_expert_down_proj"), owned, vram)?;
            let ln_name = format!("{lp}.routed_expert_norm.weight");
            let ln = if self.has(&ln_name) {
                self.upload_bf16(nv, &ln_name, owned, vram)?
            } else {
                0
            };
            let lu = self.upload_block_weight(nv, &format!("{lp}.routed_expert_up_proj"), owned, vram)?;
            (Some(ld), ln, Some(lu), cfg.moe_latent_size)
        } else if cfg.moe_latent_size > 0
            && self.has(&format!("{lp}.block_sparse_moe.routed_expert_down_proj.weight"))
        {
            let ld = self.upload_block_weight(nv, &format!("{lp}.block_sparse_moe.routed_expert_down_proj"), owned, vram)?;
            let ln_name = format!("{lp}.block_sparse_moe.routed_expert_norm.weight");
            let ln = if self.has(&ln_name) {
                self.upload_bf16(nv, &ln_name, owned, vram)?
            } else {
                0
            };
            let lu = self.upload_block_weight(nv, &format!("{lp}.block_sparse_moe.routed_expert_up_proj"), owned, vram)?;
            (Some(ld), ln, Some(lu), cfg.moe_latent_size)
        } else if cfg.moe_latent_size > 0
            && self.has(&format!("{lp}.mixer.fc1_latent_proj.weight"))
        {
            let ld = self.upload_block_weight(nv, &format!("{lp}.mixer.fc1_latent_proj"), owned, vram)?;
            let lu = self.upload_block_weight(nv, &format!("{lp}.mixer.fc2_latent_proj"), owned, vram)?;
            (Some(ld), 0, Some(lu), cfg.moe_latent_size)
        } else {
            (None, 0, None, 0)
        };
        let exp_in_dim = if latent_dim > 0 { latent_dim } else { h };
        let align16 = |x: usize| (x + 15) & !15;

        let exp_root = if self.has(&format!("{lp}.mixer.experts.0.up_proj.weight")) {
            format!("{lp}.mixer.experts")
        } else if self.has(&format!("{lp}.experts.0.w1.weight"))
            || self.has(&format!("{lp}.experts.0.w1.weight_packed"))
            || self.has(&format!("{lp}.experts.0.gate_proj.weight"))
            || self.has(&format!("{lp}.experts.gate_up_proj"))
            || self.has(&format!("{lp}.experts.gate_up_proj.weight"))
        {
            format!("{lp}.experts")
        } else if self.has(&format!("{lp}.block_sparse_moe.experts.0.w1.weight"))
            || self.has(&format!("{lp}.block_sparse_moe.experts.0.w1.weight_packed"))
            || self.has(&format!("{lp}.block_sparse_moe.experts.0.gate_proj.weight"))
        {
            format!("{lp}.block_sparse_moe.experts")
        } else {
            format!("{lp}.mlp.experts")
        };
        let is_packed_w123 = self.has(&format!("{exp_root}.0.w1.weight_packed"))
            && self.has(&format!("{exp_root}.0.w3.weight_packed"));
        let is_w123_3mat = is_packed_w123 || self.has(&format!("{exp_root}.0.w3.weight"));
        let w_sfx = if is_packed_w123 { "weight_packed" } else { "weight" };
        let (g_proj, u_proj, d_proj) = if is_w123_3mat {
            ("w1", "w3", "w2")
        } else {
            ("gate_proj", "up_proj", "down_proj")
        };
        let e0_w1_w = format!("{exp_root}.0.w1.weight");
        let e0_w1_sc = format!("{exp_root}.0.w1.weight_scale");
        let e0_gate_w = format!("{exp_root}.0.{g_proj}.{w_sfx}");
        let e0_gate_s2 = format!("{exp_root}.0.{g_proj}.weight_scale_2");
        let e0_gate_sinv = format!("{exp_root}.0.{g_proj}.weight_scale_inv");
        let e0_gate_mx_sc = if self.has(&format!("{exp_root}.0.{g_proj}.weight_scale")) {
            Some("weight_scale")
        } else if self.has(&format!("{exp_root}.0.{g_proj}.qscale_weight")) {
            Some("qscale_weight")
        } else {
            None
        };

        let fused_gu_name = [
            format!("{exp_root}.gate_up_proj"),
            format!("{exp_root}.gate_up_proj.weight"),
        ]
        .into_iter()
        .find(|n| self.has(n));
        let fused_dn_name = [
            format!("{exp_root}.down_proj"),
            format!("{exp_root}.down_proj.weight"),
        ]
        .into_iter()
        .find(|n| self.has(n));

        let (d_slab, exp_stride, format) = if !is_w123_3mat
            && !self.has(&e0_gate_w)
            && self.has(&format!("{exp_root}.0.up_proj.weight"))
            && self.has(&format!("{exp_root}.0.down_proj.weight"))
        {
            let is_nvfp4 = self.has(&format!("{exp_root}.0.up_proj.weight_scale_2"));
            if is_nvfp4 {
                if !exp_in_dim.is_multiple_of(16) || !inter.is_multiple_of(16) {
                    return Err(BackendError::Shape(format!(
                        "BlockEngine NVFP4 ReLU^2 MoE requires D%16==0 and I%16==0, got D={exp_in_dim} I={inter}"
                    )));
                }
                let uw_b = inter * (exp_in_dim / 2);
                let us_b = inter * (exp_in_dim / 16);
                let dw_b = inter * (exp_in_dim / 2);
                let ds_b = (inter / 16) * exp_in_dim;
                let off_uw = 0usize;
                let off_us = align16(off_uw + uw_b);
                let off_dw_t = align16(off_us + us_b);
                let off_ds_t = align16(off_dw_t + dw_b);
                let stride = align16(off_ds_t + ds_b);
                let mut host_slab = vec![0u8; ne * stride];
                let mut host_s2 = vec![1.0f32; ne * 2];
                for e in 0..ne {
                    let base = e * stride;
                    let p = format!("{exp_root}.{e}");
                    let (_, uw) = self.read_raw(&format!("{p}.up_proj.weight"))?;
                    let (_, us) = self.read_raw(&format!("{p}.up_proj.weight_scale"))?;
                    let (_, dw_rm) = self.read_raw(&format!("{p}.down_proj.weight"))?;
                    let (_, ds_rm) = self.read_raw(&format!("{p}.down_proj.weight_scale"))?;
                    let (dw_t, ds_t) = b6_mamba2::transpose_nvfp4_down_proj_zero_requant(&dw_rm, &ds_rm, exp_in_dim, inter)?;
                    host_slab[base + off_uw..base + off_uw + uw_b].copy_from_slice(&uw);
                    host_slab[base + off_us..base + off_us + us_b].copy_from_slice(&us);
                    host_slab[base + off_dw_t..base + off_dw_t + dw_b].copy_from_slice(&dw_t);
                    host_slab[base + off_ds_t..base + off_ds_t + ds_b].copy_from_slice(&ds_t);
                    host_s2[e * 2] = self.read_f32_scalar(&format!("{p}.up_proj.weight_scale_2"))?;
                    host_s2[e * 2 + 1] = self.read_f32_scalar(&format!("{p}.down_proj.weight_scale_2"))?;
                }
                let d_slab = nv.drv.upload(&host_slab)?;
                let d_scale2 = nv.drv.upload(&host_s2)?;
                owned.extend_from_slice(&[d_slab, d_scale2]);
                *vram += host_slab.len() + host_s2.len() * 4;
                (
                    d_slab,
                    stride as u64,
                    GpuMoeSlabFormat::NvFp4Relu2ZeroSkip {
                        d_scale2,
                        off_uw: off_uw as u32,
                        off_us: off_us as u32,
                        off_dw_t: off_dw_t as u32,
                        off_ds_t: off_ds_t as u32,
                    },
                )
            } else {
                let uw_b = inter * exp_in_dim * 2;
                let dw_b = inter * exp_in_dim * 2;
                let off_up = 0usize;
                let off_down_t = align16(off_up + uw_b);
                let stride = align16(off_down_t + dw_b);
                let mut host_slab = vec![0u8; ne * stride];
                for e in 0..ne {
                    let base = e * stride;
                    let p = format!("{exp_root}.{e}");
                    let (_, uw) = self.read_raw(&format!("{p}.up_proj.weight"))?;
                    let (_, dw_rm) = self.read_raw(&format!("{p}.down_proj.weight"))?;
                    let dw_t = b6_mamba2::transpose_bf16_down_proj(&dw_rm, exp_in_dim, inter)?;
                    host_slab[base + off_up..base + off_up + uw_b].copy_from_slice(&uw);
                    host_slab[base + off_down_t..base + off_down_t + dw_b].copy_from_slice(&dw_t);
                }
                let d_slab = nv.drv.upload(&host_slab)?;
                owned.push(d_slab);
                *vram += host_slab.len();
                (
                    d_slab,
                    stride as u64,
                    GpuMoeSlabFormat::Bf16Relu2ZeroSkip {
                        off_up: off_up as u32,
                        off_down_t: off_down_t as u32,
                    },
                )
            }
        } else if !is_w123_3mat && self.has(&e0_w1_w) && self.has(&e0_w1_sc) {
            // B4.1 Real Mistral 5 2-matrix MXFP4 ClampedReLU2 Latent MoE (`w1 [I, L/2]`, `w2 [L, I/2]`)
            if !exp_in_dim.is_multiple_of(32) || !inter.is_multiple_of(32) {
                return Err(BackendError::Shape(format!(
                    "BlockEngine MXFP4 Latent MoE requires L%32==0 and I%32==0, got L={exp_in_dim} I={inter}"
                )));
            }
            let w1_b = inter * (exp_in_dim / 2);
            let w1s_b = inter * (exp_in_dim / 32);
            let w2_b = exp_in_dim * (inter / 2);
            let w2s_b = exp_in_dim * (inter / 32);
            let off_w1 = 0usize;
            let off_w1s = align16(off_w1 + w1_b);
            let off_w2 = align16(off_w1s + w1s_b);
            let off_w2s = align16(off_w2 + w2_b);
            let stride = align16(off_w2s + w2s_b);
            let mut host_slab = vec![0u8; ne * stride];
            for e in 0..ne {
                let base = e * stride;
                let p = format!("{exp_root}.{e}");
                let (_, w1) = self.read_raw(&format!("{p}.w1.weight"))?;
                let (_, w1s) = self.read_raw(&format!("{p}.w1.weight_scale"))?;
                let (_, w2) = self.read_raw(&format!("{p}.w2.weight"))?;
                let (_, w2s) = self.read_raw(&format!("{p}.w2.weight_scale"))?;
                if w1.len() != w1_b || w1s.len() != w1s_b || w2.len() != w2_b || w2s.len() != w2s_b {
                    return Err(BackendError::Shape(format!(
                        "BlockEngine MXFP4 Latent MoE expert {e} byte-size mismatch: got ({},{},{},{}) expected ({w1_b},{w1s_b},{w2_b},{w2s_b})",
                        w1.len(), w1s.len(), w2.len(), w2s.len()
                    )));
                }
                host_slab[base + off_w1..base + off_w1 + w1_b].copy_from_slice(&w1);
                host_slab[base + off_w1s..base + off_w1s + w1s_b].copy_from_slice(&w1s);
                host_slab[base + off_w2..base + off_w2 + w2_b].copy_from_slice(&w2);
                host_slab[base + off_w2s..base + off_w2s + w2s_b].copy_from_slice(&w2s);
            }
            let d_slab = nv.drv.upload(&host_slab)?;
            owned.push(d_slab);
            *vram += host_slab.len();
            (
                d_slab,
                stride as u64,
                GpuMoeSlabFormat::MxFp4Relu2 {
                    off_w1: off_w1 as u32,
                    off_w1s: off_w1s as u32,
                    off_w2: off_w2 as u32,
                    off_w2s: off_w2s as u32,
                },
            )
        } else if self.has(&e0_gate_s2) {
            if h % 16 != 0 || inter % 16 != 0 {
                return Err(BackendError::Shape(format!(
                    "BlockEngine NVFP4 MoE requires H%16==0 and I%16==0, got H={h} I={inter}"
                )));
            }
            let gw_b = inter * (h / 2);
            let gs_b = inter * (h / 16);
            let dw_b = h * (inter / 2);
            let ds_b = h * (inter / 16);
            let off_gw = 0usize;
            let off_gs = align16(off_gw + gw_b);
            let off_uw = align16(off_gs + gs_b);
            let off_us = align16(off_uw + gw_b);
            let off_dw = align16(off_us + gs_b);
            let off_ds = align16(off_dw + dw_b);
            let stride = align16(off_ds + ds_b);
            let mut host_slab = vec![0u8; ne * stride];
            let mut host_s2 = vec![1.0f32; ne * 3];
            for e in 0..ne {
                let base = e * stride;
                let p = format!("{exp_root}.{e}");
                let (_, gw) = self.read_raw(&format!("{p}.{g_proj}.weight"))?;
                let (_, gs) = self.read_raw(&format!("{p}.{g_proj}.weight_scale"))?;
                let (_, uw) = self.read_raw(&format!("{p}.{u_proj}.weight"))?;
                let (_, us) = self.read_raw(&format!("{p}.{u_proj}.weight_scale"))?;
                let (_, dw) = self.read_raw(&format!("{p}.{d_proj}.weight"))?;
                let (_, ds) = self.read_raw(&format!("{p}.{d_proj}.weight_scale"))?;
                if gw.len() != gw_b || gs.len() != gs_b || uw.len() != gw_b || us.len() != gs_b || dw.len() != dw_b || ds.len() != ds_b {
                    return Err(BackendError::Shape(format!(
                        "BlockEngine NVFP4 MoE expert {e} tensor byte-size mismatch"
                    )));
                }
                host_slab[base + off_gw..base + off_gw + gw_b].copy_from_slice(&gw);
                host_slab[base + off_gs..base + off_gs + gs_b].copy_from_slice(&gs);
                host_slab[base + off_uw..base + off_uw + gw_b].copy_from_slice(&uw);
                host_slab[base + off_us..base + off_us + gs_b].copy_from_slice(&us);
                host_slab[base + off_dw..base + off_dw + dw_b].copy_from_slice(&dw);
                host_slab[base + off_ds..base + off_ds + ds_b].copy_from_slice(&ds);
                host_s2[e * 3] = self.read_f32_scalar(&format!("{p}.{g_proj}.weight_scale_2"))?;
                host_s2[e * 3 + 1] = self.read_f32_scalar(&format!("{p}.{u_proj}.weight_scale_2"))?;
                host_s2[e * 3 + 2] = self.read_f32_scalar(&format!("{p}.{d_proj}.weight_scale_2"))?;
            }
            let d_slab = nv.drv.upload(&host_slab)?;
            let d_scale2 = nv.drv.upload(&host_s2)?;
            owned.extend_from_slice(&[d_slab, d_scale2]);
            *vram += host_slab.len() + host_s2.len() * 4;
            (
                d_slab,
                stride as u64,
                GpuMoeSlabFormat::NvFp4 {
                    d_scale2,
                    off_gw: off_gw as u32,
                    off_gs: off_gs as u32,
                    off_uw: off_uw as u32,
                    off_us: off_us as u32,
                    off_dw: off_dw as u32,
                    off_ds: off_ds as u32,
                },
            )
        } else if self.has(&e0_gate_sinv) {
            let (s0_ent, _) = self.read_raw(&e0_gate_sinv)?;
            if matches!(s0_ent.dtype, SafeDtype::U8 | SafeDtype::F8E8M0)
                && h.is_multiple_of(32)
                && inter.is_multiple_of(32)
                && s0_ent.shape == [inter, h / 32]
            {
                // Exact lossless OCP MXFP8 (E4M3FN * 2^UE8M0 -> BF16) MoE slab (`zai-org/GLM-5.4-MXFP8`)
                let f32_to_bf16_bytes = |vals: &[f32]| -> Vec<u8> {
                    let mut out = Vec::with_capacity(vals.len() * 2);
                    for &v in vals {
                        let bits = v.to_bits();
                        let b16 = ((bits.wrapping_add(0x7FFF).wrapping_add((bits >> 16) & 1)) >> 16) as u16;
                        out.extend_from_slice(&b16.to_le_bytes());
                    }
                    out
                };
                let gw_b = inter * h * 2;
                let dw_b = h * inter * 2;
                let off_gw = 0usize;
                let off_uw = align16(off_gw + gw_b);
                let off_dw = align16(off_uw + gw_b);
                let stride = align16(off_dw + dw_b);
                let mut host_slab = vec![0u8; ne * stride];
                for e in 0..ne {
                    let base = e * stride;
                    let p = format!("{exp_root}.{e}");
                    let gw = f32_to_bf16_bytes(&self.decode_matrix_f32(&format!("{p}.{g_proj}"), inter, h)?);
                    let uw = f32_to_bf16_bytes(&self.decode_matrix_f32(&format!("{p}.{u_proj}"), inter, h)?);
                    let dw = f32_to_bf16_bytes(&self.decode_matrix_f32(&format!("{p}.{d_proj}"), h, inter)?);
                    host_slab[base + off_gw..base + off_gw + gw_b].copy_from_slice(&gw);
                    host_slab[base + off_uw..base + off_uw + gw_b].copy_from_slice(&uw);
                    host_slab[base + off_dw..base + off_dw + dw_b].copy_from_slice(&dw);
                }
                let d_slab = nv.drv.upload(&host_slab)?;
                owned.push(d_slab);
                *vram += host_slab.len();
                (
                    d_slab,
                    stride as u64,
                    GpuMoeSlabFormat::Bf16 {
                        off_gw: off_gw as u32,
                        off_uw: off_uw as u32,
                        off_dw: off_dw as u32,
                    },
                )
            } else {
            let gw_b = inter * h;
            let gs_b = inter.div_ceil(128) * h.div_ceil(128) * 4;
            let dw_b = h * inter;
            let ds_b = h.div_ceil(128) * inter.div_ceil(128) * 4;
            let off_gw = 0usize;
            let off_gs = align16(off_gw + gw_b);
            let off_uw = align16(off_gs + gs_b);
            let off_us = align16(off_uw + gw_b);
            let off_dw = align16(off_us + gs_b);
            let off_ds = align16(off_dw + dw_b);
            let stride = align16(off_ds + ds_b);
            let mut host_slab = vec![0u8; ne * stride];
            for e in 0..ne {
                let base = e * stride;
                let p = format!("{exp_root}.{e}");
                let (_, gw) = self.read_raw(&format!("{p}.{g_proj}.weight"))?;
                let (_, gs) = self.read_raw(&format!("{p}.{g_proj}.weight_scale_inv"))?;
                let (_, uw) = self.read_raw(&format!("{p}.{u_proj}.weight"))?;
                let (_, us) = self.read_raw(&format!("{p}.{u_proj}.weight_scale_inv"))?;
                let (_, dw) = self.read_raw(&format!("{p}.{d_proj}.weight"))?;
                let (_, ds) = self.read_raw(&format!("{p}.{d_proj}.weight_scale_inv"))?;
                if gw.len() != gw_b || gs.len() != gs_b || uw.len() != gw_b || us.len() != gs_b || dw.len() != dw_b || ds.len() != ds_b {
                    return Err(BackendError::Shape(format!(
                        "BlockEngine FP8-b128 MoE expert {e} tensor byte-size mismatch"
                    )));
                }
                host_slab[base + off_gw..base + off_gw + gw_b].copy_from_slice(&gw);
                host_slab[base + off_gs..base + off_gs + gs_b].copy_from_slice(&gs);
                host_slab[base + off_uw..base + off_uw + gw_b].copy_from_slice(&uw);
                host_slab[base + off_us..base + off_us + gs_b].copy_from_slice(&us);
                host_slab[base + off_dw..base + off_dw + dw_b].copy_from_slice(&dw);
                host_slab[base + off_ds..base + off_ds + ds_b].copy_from_slice(&ds);
            }
            let d_slab = nv.drv.upload(&host_slab)?;
            owned.push(d_slab);
            *vram += host_slab.len();
            (
                d_slab,
                stride as u64,
                GpuMoeSlabFormat::Fp8B128 {
                    off_gw: off_gw as u32,
                    off_gs: off_gs as u32,
                    off_uw: off_uw as u32,
                    off_us: off_us as u32,
                    off_dw: off_dw as u32,
                    off_ds: off_ds as u32,
                },
            )
            }
        } else if let Some(sc_sfx) = e0_gate_mx_sc {
            if !exp_in_dim.is_multiple_of(32) || !inter.is_multiple_of(32) {
                return Err(BackendError::Shape(format!(
                    "BlockEngine OCP MXFP MoE requires D%32==0 and I%32==0, got D={exp_in_dim} I={inter}"
                )));
            }
            let (e0_ent, _) = self.read_raw(&e0_gate_w)?;
            if e0_ent.dtype == SafeDtype::U8 && e0_ent.shape == [inter, exp_in_dim / 2] {
                let gw_b = inter * (exp_in_dim / 2);
                let gs_b = inter * (exp_in_dim / 32);
                let dw_b = exp_in_dim * (inter / 2);
                let ds_b = exp_in_dim * (inter / 32);
                let off_gw = 0usize;
                let off_gs = align16(off_gw + gw_b);
                let off_uw = align16(off_gs + gs_b);
                let off_us = align16(off_uw + gw_b);
                let off_dw = align16(off_us + gs_b);
                let off_ds = align16(off_dw + dw_b);
                let stride = align16(off_ds + ds_b);
                let mut host_slab = vec![0u8; ne * stride];
                for e in 0..ne {
                    let base = e * stride;
                    let p = format!("{exp_root}.{e}");
                    let (_, gw) = self.read_raw(&format!("{p}.{g_proj}.{w_sfx}"))?;
                    let (_, gs) = self.read_raw(&format!("{p}.{g_proj}.{sc_sfx}"))?;
                    let (_, uw) = self.read_raw(&format!("{p}.{u_proj}.{w_sfx}"))?;
                    let (_, us) = self.read_raw(&format!("{p}.{u_proj}.{sc_sfx}"))?;
                    let (_, dw) = self.read_raw(&format!("{p}.{d_proj}.{w_sfx}"))?;
                    let (_, ds) = self.read_raw(&format!("{p}.{d_proj}.{sc_sfx}"))?;
                    if gw.len() != gw_b
                        || gs.len() != gs_b
                        || uw.len() != gw_b
                        || us.len() != gs_b
                        || dw.len() != dw_b
                        || ds.len() != ds_b
                    {
                        return Err(BackendError::Shape(format!(
                            "BlockEngine OCP MXFP4 MoE expert {e} tensor byte-size mismatch"
                        )));
                    }
                    host_slab[base + off_gw..base + off_gw + gw_b].copy_from_slice(&gw);
                    host_slab[base + off_gs..base + off_gs + gs_b].copy_from_slice(&gs);
                    host_slab[base + off_uw..base + off_uw + gw_b].copy_from_slice(&uw);
                    host_slab[base + off_us..base + off_us + gs_b].copy_from_slice(&us);
                    host_slab[base + off_dw..base + off_dw + dw_b].copy_from_slice(&dw);
                    host_slab[base + off_ds..base + off_ds + ds_b].copy_from_slice(&ds);
                }
                let d_slab = nv.drv.upload(&host_slab)?;
                owned.push(d_slab);
                *vram += host_slab.len();
                let fmt = if matches!(cfg.ffn_activation, BlockFfnActivation::SiTuGlu) {
                    GpuMoeSlabFormat::MxFp4SiTu {
                        off_gw: off_gw as u32,
                        off_gs: off_gs as u32,
                        off_uw: off_uw as u32,
                        off_us: off_us as u32,
                        off_dw: off_dw as u32,
                        off_ds: off_ds as u32,
                    }
                } else {
                    GpuMoeSlabFormat::MxFp4 {
                        off_gw: off_gw as u32,
                        off_gs: off_gs as u32,
                        off_uw: off_uw as u32,
                        off_us: off_us as u32,
                        off_dw: off_dw as u32,
                        off_ds: off_ds as u32,
                    }
                };
                (d_slab, stride as u64, fmt)
            } else if matches!(e0_ent.dtype, SafeDtype::F8E4M3 | SafeDtype::U8) && e0_ent.shape == [inter, h] {
                // Exact lossless OCP MXFP8 (E4M3FN 3-bit mantissa * 2^UE8M0 -> BF16 7-bit mantissa) MoE slab
                let f32_to_bf16_bytes = |vals: &[f32]| -> Vec<u8> {
                    let mut out = Vec::with_capacity(vals.len() * 2);
                    for &v in vals {
                        let bits = v.to_bits();
                        let b16 = ((bits.wrapping_add(0x7FFF).wrapping_add((bits >> 16) & 1)) >> 16) as u16;
                        out.extend_from_slice(&b16.to_le_bytes());
                    }
                    out
                };
                let gw_b = inter * h * 2;
                let dw_b = h * inter * 2;
                let off_gw = 0usize;
                let off_uw = align16(off_gw + gw_b);
                let off_dw = align16(off_uw + gw_b);
                let stride = align16(off_dw + dw_b);
                let mut host_slab = vec![0u8; ne * stride];
                for e in 0..ne {
                    let base = e * stride;
                    let p = format!("{exp_root}.{e}");
                    let gw = f32_to_bf16_bytes(&self.decode_matrix_f32(&format!("{p}.{g_proj}"), inter, h)?);
                    let uw = f32_to_bf16_bytes(&self.decode_matrix_f32(&format!("{p}.{u_proj}"), inter, h)?);
                    let dw = f32_to_bf16_bytes(&self.decode_matrix_f32(&format!("{p}.{d_proj}"), h, inter)?);
                    host_slab[base + off_gw..base + off_gw + gw_b].copy_from_slice(&gw);
                    host_slab[base + off_uw..base + off_uw + gw_b].copy_from_slice(&uw);
                    host_slab[base + off_dw..base + off_dw + dw_b].copy_from_slice(&dw);
                }
                let d_slab = nv.drv.upload(&host_slab)?;
                owned.push(d_slab);
                *vram += host_slab.len();
                (
                    d_slab,
                    stride as u64,
                    GpuMoeSlabFormat::Bf16 {
                        off_gw: off_gw as u32,
                        off_uw: off_uw as u32,
                        off_dw: off_dw as u32,
                    },
                )
            } else {
                return Err(BackendError::Shape(format!(
                    "BlockEngine OCP MXFP MoE expects U8 [{inter}, {}] (MXFP4) or F8E4M3 [{inter}, {h}] (MXFP8), got {:?} {:?}",
                    h / 2,
                    e0_ent.dtype,
                    e0_ent.shape
                )));
            }
        } else if self.has(&e0_gate_w) {
            let gw_b = inter * h * 2;
            let dw_b = h * inter * 2;
            let off_gw = 0usize;
            let off_uw = align16(off_gw + gw_b);
            let off_dw = align16(off_uw + gw_b);
            let stride = align16(off_dw + dw_b);
            let mut host_slab = vec![0u8; ne * stride];
            for e in 0..ne {
                let base = e * stride;
                let p = format!("{exp_root}.{e}");
                let (_, gw) = self.read_bf16_bytes(&format!("{p}.{g_proj}.weight"))?;
                let (_, uw) = self.read_bf16_bytes(&format!("{p}.{u_proj}.weight"))?;
                let (_, dw) = self.read_bf16_bytes(&format!("{p}.{d_proj}.weight"))?;
                if gw.len() != gw_b || uw.len() != gw_b || dw.len() != dw_b {
                    return Err(BackendError::Shape(format!(
                        "BlockEngine BF16 MoE expert {e} tensor byte-size mismatch"
                    )));
                }
                host_slab[base + off_gw..base + off_gw + gw_b].copy_from_slice(&gw);
                host_slab[base + off_uw..base + off_uw + gw_b].copy_from_slice(&uw);
                host_slab[base + off_dw..base + off_dw + dw_b].copy_from_slice(&dw);
            }
            let d_slab = nv.drv.upload(&host_slab)?;
            owned.push(d_slab);
            *vram += host_slab.len();
            (
                d_slab,
                stride as u64,
                GpuMoeSlabFormat::Bf16 {
                    off_gw: off_gw as u32,
                    off_uw: off_uw as u32,
                    off_dw: off_dw as u32,
                },
            )
        } else if let (Some(gu_name), Some(dn_name)) = (fused_gu_name, fused_dn_name) {
            let (gu_ent, gu_bytes) = self.read_bf16_bytes(&gu_name)?;
            let (dn_ent, dn_bytes) = self.read_bf16_bytes(&dn_name)?;
            let expected_gu = [ne, 2 * inter, h];
            let expected_dn = [ne, h, inter];
            if gu_ent.shape != expected_gu || dn_ent.shape != expected_dn {
                return Err(BackendError::Shape(format!(
                    "BlockEngine fused 3D MoE expects gate_up={expected_gu:?} down={expected_dn:?}, got gate_up={:?} down={:?}",
                    gu_ent.shape, dn_ent.shape
                )));
            }
            let gw_b = inter * h * 2;
            let dw_b = h * inter * 2;
            let off_gw = 0usize;
            let off_uw = align16(off_gw + gw_b);
            let off_dw = align16(off_uw + gw_b);
            let stride = align16(off_dw + dw_b);
            let mut host_slab = vec![0u8; ne * stride];
            for e in 0..ne {
                let base = e * stride;
                let gu_off = e * 2 * gw_b;
                let dn_off = e * dw_b;
                host_slab[base + off_gw..base + off_gw + gw_b]
                    .copy_from_slice(&gu_bytes[gu_off..gu_off + gw_b]);
                host_slab[base + off_uw..base + off_uw + gw_b]
                    .copy_from_slice(&gu_bytes[gu_off + gw_b..gu_off + 2 * gw_b]);
                host_slab[base + off_dw..base + off_dw + dw_b]
                    .copy_from_slice(&dn_bytes[dn_off..dn_off + dw_b]);
            }
            let d_slab = nv.drv.upload(&host_slab)?;
            owned.push(d_slab);
            *vram += host_slab.len();
            (
                d_slab,
                stride as u64,
                GpuMoeSlabFormat::Bf16 {
                    off_gw: off_gw as u32,
                    off_uw: off_uw as u32,
                    off_dw: off_dw as u32,
                },
            )
        } else {
            return Err(BackendError::Shape(format!(
                "BlockEngine MoE missing expert weights under '{lp}.mlp.experts.*'"
            )));
        };

        let sh_pfx_2mat = [
            format!("{lp}.shared_experts"),
            format!("{lp}.mlp.shared_experts"),
        ]
        .into_iter()
        .find(|p| self.has(&format!("{p}.w1.weight")));
        let sh_pfx_2mat_up = [
            format!("{lp}.mixer.shared_experts"),
            format!("{lp}.mlp.shared_experts"),
        ]
        .into_iter()
        .find(|p| self.has(&format!("{p}.up_proj.weight")) && !self.has(&format!("{p}.gate_proj.weight")));
        let sh_pfx = [
            format!("{lp}.block_sparse_moe.shared_experts"),
            format!("{lp}.mlp.shared_expert"),
            format!("{lp}.mlp.shared_experts"),
        ]
        .into_iter()
        .find(|p| self.has(&format!("{p}.gate_proj.weight")));
        let shared = if cfg.shared_expert_intermediate_size > 0 {
            if let Some(p) = sh_pfx_2mat {
                let gate_proj = self.upload_block_weight(nv, &format!("{p}.w1"), owned, vram)?;
                let down_proj = self.upload_block_weight(nv, &format!("{p}.w2"), owned, vram)?;
                Some(GpuSharedExpertWeights {
                    gate_proj,
                    up_proj: None,
                    down_proj,
                    scalar_gate: 0,
                })
            } else if let Some(p) = sh_pfx_2mat_up {
                let gate_proj = self.upload_block_weight(nv, &format!("{p}.up_proj"), owned, vram)?;
                let down_proj = self.upload_block_weight(nv, &format!("{p}.down_proj"), owned, vram)?;
                Some(GpuSharedExpertWeights {
                    gate_proj,
                    up_proj: None,
                    down_proj,
                    scalar_gate: 0,
                })
            } else if let Some(p) = sh_pfx {
                let gate_proj = self.upload_block_weight(nv, &format!("{p}.gate_proj"), owned, vram)?;
                let up_proj = self.upload_block_weight(nv, &format!("{p}.up_proj"), owned, vram)?;
                let down_proj = self.upload_block_weight(nv, &format!("{p}.down_proj"), owned, vram)?;
                let sg_name = format!("{lp}.mlp.shared_expert_gate.weight");
                let scalar_gate = if self.has(&sg_name) {
                    self.upload_bf16(nv, &sg_name, owned, vram)?
                } else {
                    0
                };
                Some(GpuSharedExpertWeights {
                    gate_proj,
                    up_proj: Some(up_proj),
                    down_proj,
                    scalar_gate,
                })
            } else {
                None
            }
        } else {
            None
        };

        let parallel_dense = if cfg.enable_moe_block
            && self.has(&format!("{lp}.mlp.gate_proj.weight"))
        {
            let gate_proj = self.upload_block_weight(nv, &format!("{lp}.mlp.gate_proj"), owned, vram)?;
            let up_proj = self.upload_block_weight(nv, &format!("{lp}.mlp.up_proj"), owned, vram)?;
            let down_proj = self.upload_block_weight(nv, &format!("{lp}.mlp.down_proj"), owned, vram)?;
            let post_ffn_norm_1 = if self.has(&format!("{lp}.post_feedforward_layernorm_1.weight")) {
                self.upload_bf16(nv, &format!("{lp}.post_feedforward_layernorm_1.weight"), owned, vram)?
            } else {
                0
            };
            let pre_ffn_norm_2 = if self.has(&format!("{lp}.pre_feedforward_layernorm_2.weight")) {
                self.upload_bf16(nv, &format!("{lp}.pre_feedforward_layernorm_2.weight"), owned, vram)?
            } else {
                0
            };
            let post_ffn_norm_2 = if self.has(&format!("{lp}.post_feedforward_layernorm_2.weight")) {
                self.upload_bf16(nv, &format!("{lp}.post_feedforward_layernorm_2.weight"), owned, vram)?
            } else {
                0
            };
            Some(GpuParallelDenseWeights {
                gate_proj,
                up_proj,
                down_proj,
                post_ffn_norm_1,
                pre_ffn_norm_2,
                post_ffn_norm_2,
            })
        } else {
            None
        };

        Ok(GpuMoeFfnWeights {
            router_w_bf16,
            router_scale_bf16,
            per_expert_scale_f32,
            router_bias_f32,
            latent_down,
            latent_norm,
            latent_up,
            latent_dim,
            d_slab,
            exp_stride,
            format,
            shared,
            parallel_dense,
        })
    }

    fn upload_dense_weight(
        &self,
        nv: &CocoonNvBackend,
        base_name: &str,
        owned: &mut Vec<CuDevicePtr>,
        vram: &mut usize,
    ) -> Result<DenseWeight, BackendError> {
        let w_name = format!("{base_name}.weight");
        let s2_name = format!("{base_name}.weight_scale_2");
        let sc_name = format!("{base_name}.weight_scale");
        let sinv_name = format!("{base_name}.weight_scale_inv");

        if self.has(&s2_name) && self.has(&sc_name) {
            let (_, w_raw) = self.read_raw(&w_name)?;
            let (_, s_raw) = self.read_raw(&sc_name)?;
            let (s2_ent, s2_raw) = self.read_raw(&s2_name)?;
            let scale2 = match s2_ent.dtype {
                SafeDtype::F32 if s2_raw.len() >= 4 => {
                    f32::from_le_bytes([s2_raw[0], s2_raw[1], s2_raw[2], s2_raw[3]])
                }
                SafeDtype::BF16 if s2_raw.len() >= 2 => {
                    let b = u16::from_le_bytes([s2_raw[0], s2_raw[1]]);
                    f32::from_bits((b as u32) << 16)
                }
                _ => 1.0,
            };
            let d_w = nv.drv.upload(&w_raw)?;
            let d_s = nv.drv.upload(&s_raw)?;
            owned.extend_from_slice(&[d_w, d_s]);
            *vram += w_raw.len() + s_raw.len();
            return Ok(DenseWeight::NvFp4 { d_w, d_s, scale2 });
        }

        if self.has(&sinv_name) {
            let (_, w_raw) = self.read_raw(&w_name)?;
            let (_, s_raw) = self.read_raw(&sinv_name)?;
            let d_w = nv.drv.upload(&w_raw)?;
            let d_s = nv.drv.upload(&s_raw)?;
            owned.extend_from_slice(&[d_w, d_s]);
            *vram += w_raw.len() + s_raw.len();
            return Ok(DenseWeight::Fp8 { d_w, d_s });
        }

        let ptr = self.upload_bf16(nv, &w_name, owned, vram)?;
        Ok(DenseWeight::Bf16(ptr))
    }

    pub(super) fn upload_block_weight(
        &self,
        nv: &CocoonNvBackend,
        base_name: &str,
        owned: &mut Vec<CuDevicePtr>,
        vram: &mut usize,
    ) -> Result<BlockWeight, BackendError> {
        let w_name = format!("{base_name}.weight");
        let s2_name = format!("{base_name}.weight_scale_2");
        let sc_name = format!("{base_name}.weight_scale");
        let qsc_name = format!("{base_name}.qscale_weight");
        let sinv_name = format!("{base_name}.weight_scale_inv");

        if self.has(&s2_name) && self.has(&sc_name) {
            return Ok(BlockWeight::Dense(
                self.upload_dense_weight(nv, base_name, owned, vram)?,
            ));
        }
        if self.has(&sinv_name) {
            let (w_ent, w_raw) = self.read_raw(&w_name)?;
            let (s_ent, s_raw) = self.read_raw(&sinv_name)?;
            if matches!(s_ent.dtype, SafeDtype::U8 | SafeDtype::F8E8M0)
                && matches!(w_ent.dtype, SafeDtype::F8E4M3 | SafeDtype::U8)
                && w_ent.shape.len() == 2
                && s_ent.shape.len() == 2
                && w_ent.shape[0] == s_ent.shape[0]
                && s_ent.shape[1] * 32 == w_ent.shape[1]
            {
                let d_w = nv.drv.upload(&w_raw)?;
                let d_s = nv.drv.upload(&s_raw)?;
                owned.extend_from_slice(&[d_w, d_s]);
                *vram += w_raw.len() + s_raw.len();
                return Ok(BlockWeight::MxFp8 { d_w, d_s });
            }
            return Ok(BlockWeight::Dense(
                self.upload_dense_weight(nv, base_name, owned, vram)?,
            ));
        }
        let mx_sc = if self.has(&sc_name) {
            Some(sc_name.as_str())
        } else if self.has(&qsc_name) {
            Some(qsc_name.as_str())
        } else {
            None
        };
        if let Some(sc_tensor) = mx_sc {
            let (w_ent, w_raw) = self.read_raw(&w_name)?;
            let (s_ent, s_raw) = self.read_raw(sc_tensor)?;
            if w_ent.shape.len() == 2
                && (s_ent.shape.is_empty() || s_ent.shape == [1])
                && matches!(w_ent.dtype, SafeDtype::F8E4M3)
            {
                let sc = self.read_f32_scalar(sc_tensor)?;
                let dw = b6_mamba2::upload_per_tensor_fp8_as_block128(
                    nv, &w_raw, w_ent.shape[0], w_ent.shape[1], sc, owned, vram,
                )?;
                return Ok(BlockWeight::Dense(dw));
            }
            if w_ent.shape.len() == 2 && s_ent.shape.len() == 2 && w_ent.shape[0] == s_ent.shape[0] {
                // Real Mistral 5 BF16 weight + F32 power-of-2 qscale_weight -> on-the-fly MXFP8 + UE8M0
                if w_ent.dtype == SafeDtype::BF16
                    && s_ent.dtype == SafeDtype::F32
                    && s_ent.shape[1] * 32 == w_ent.shape[1]
                {
                    let rows = w_ent.shape[0];
                    let cols = w_ent.shape[1];
                    let groups = s_ent.shape[1];
                    let mut q_bytes = vec![0u8; rows * cols];
                    let mut sc_bytes = vec![0u8; rows * groups];
                    for r in 0..rows {
                        for g in 0..groups {
                            let s_idx = (r * groups + g) * 4;
                            let sf = f32::from_le_bytes([
                                s_raw[s_idx],
                                s_raw[s_idx + 1],
                                s_raw[s_idx + 2],
                                s_raw[s_idx + 3],
                            ]);
                            let bits = sf.to_bits();
                            let exp = ((bits >> 23) & 0xFF) as u8;
                            sc_bytes[r * groups + g] = exp;
                            let inv_sc = if sf > 0.0 && sf.is_finite() { 1.0f32 / sf } else { 0.0f32 };
                            for j in 0..32 {
                                let idx = r * cols + g * 32 + j;
                                let b = u16::from_le_bytes([w_raw[idx * 2], w_raw[idx * 2 + 1]]);
                                let wf = f32::from_bits((b as u32) << 16);
                                q_bytes[idx] = f32_to_e4m3fn_byte((wf * inv_sc).clamp(-448.0, 448.0));
                            }
                        }
                    }
                    let d_w = nv.drv.upload(&q_bytes)?;
                    let d_s = nv.drv.upload(&sc_bytes)?;
                    owned.extend_from_slice(&[d_w, d_s]);
                    *vram += q_bytes.len() + sc_bytes.len();
                    return Ok(BlockWeight::MxFp8 { d_w, d_s });
                }
                let d_w = nv.drv.upload(&w_raw)?;
                let d_s = nv.drv.upload(&s_raw)?;
                owned.extend_from_slice(&[d_w, d_s]);
                *vram += w_raw.len() + s_raw.len();
                if w_ent.dtype == SafeDtype::U8 && s_ent.shape[1] * 16 == w_ent.shape[1] {
                    return Ok(BlockWeight::MxFp4 { d_w, d_s });
                }
                if matches!(w_ent.dtype, SafeDtype::F8E4M3 | SafeDtype::U8)
                    && s_ent.shape[1] * 32 == w_ent.shape[1]
                {
                    return Ok(BlockWeight::MxFp8 { d_w, d_s });
                }
                return Err(BackendError::Shape(format!(
                    "BlockEngine OCP MXFP '{base_name}' shape/dtype mismatch: weight={:?} {:?}, scale={:?} {:?}",
                    w_ent.dtype, w_ent.shape, s_ent.dtype, s_ent.shape
                )));
            }
            return Err(BackendError::Shape(format!(
                "BlockEngine OCP MXFP '{base_name}' expects 2D weight+scale, got weight={:?} scale={:?}",
                w_ent.shape, s_ent.shape
            )));
        }
        Ok(BlockWeight::Dense(
            self.upload_dense_weight(nv, base_name, owned, vram)?,
        ))
    }
}

#[derive(Clone, Copy)]
pub(super) enum BlockWeight {
    Dense(DenseWeight),
    MxFp4 { d_w: CuDevicePtr, d_s: CuDevicePtr },
    MxFp8 { d_w: CuDevicePtr, d_s: CuDevicePtr },
}

struct GpuAttnWeights {
    q_proj: BlockWeight,
    k_proj: Option<BlockWeight>,
    v_proj: Option<BlockWeight>,
    o_proj: BlockWeight,
    gate_proj: Option<BlockWeight>,
    q_norm: CuDevicePtr,
    k_norm: CuDevicePtr,
    dsa: Option<GpuDsaIndexerWeights>,
}

struct GpuPleLayerWeights {
    input_gate: BlockWeight,
    projection: BlockWeight,
    post_norm: CuDevicePtr,
}

struct GpuParallelDenseWeights {
    gate_proj: BlockWeight,
    up_proj: BlockWeight,
    down_proj: BlockWeight,
    post_ffn_norm_1: CuDevicePtr,
    pre_ffn_norm_2: CuDevicePtr,
    post_ffn_norm_2: CuDevicePtr,
}

struct GpuGdnWeights {
    in_proj_qkv: BlockWeight,
    in_proj_z: BlockWeight,
    in_proj_a: BlockWeight,
    in_proj_b: BlockWeight,
    conv1d_w: CuDevicePtr,
    a_log: CuDevicePtr,
    dt_bias: CuDevicePtr,
    norm_w: CuDevicePtr,
    out_proj: BlockWeight,
}

enum GpuGdpQkv {
    Fused {
        in_proj_qkv: BlockWeight,
        conv1d_w: CuDevicePtr,
    },
    Split {
        wq: BlockWeight,
        wk: BlockWeight,
        wv: BlockWeight,
        q_conv_w: CuDevicePtr,
        k_conv_w: CuDevicePtr,
        v_conv_w: CuDevicePtr,
    },
}

struct GpuGdpWeights {
    qkv: GpuGdpQkv,
    in_proj_z: BlockWeight,
    in_proj_a: BlockWeight,
    in_proj_b: BlockWeight,
    a_log: CuDevicePtr,
    dt_bias: CuDevicePtr,
    norm_w: CuDevicePtr,
    out_proj: BlockWeight,
    use_mamba2_norm: bool,
}

struct GpuWideResWeights {
    mixer_read: CuDevicePtr,
    mixer_retain: CuDevicePtr,
    mixer_write: CuDevicePtr,
    ffn_read: CuDevicePtr,
    ffn_retain: CuDevicePtr,
    ffn_write: CuDevicePtr,
    shortcut_read: CuDevicePtr,
}

struct GpuDsaIndexerWeights {
    q_input_norm_w: CuDevicePtr,
    q_input_norm_b: CuDevicePtr,
    wq_b: BlockWeight,
    wq_uses_qa: bool,
    wk: BlockWeight,
    k_norm_w: CuDevicePtr,
    k_norm_b: CuDevicePtr,
    weights_proj: BlockWeight,
}

struct GpuMlaWeights {
    q_a_proj: Option<BlockWeight>,
    q_a_norm: CuDevicePtr,
    q_b_or_proj: BlockWeight,
    kv_a_proj_with_mqa: BlockWeight,
    kv_a_norm: CuDevicePtr,
    w_uk_t_bf16: CuDevicePtr,
    w_uv_bf16: CuDevicePtr,
    g_proj: Option<BlockWeight>,
    o_proj: BlockWeight,
    dsa: Option<GpuDsaIndexerWeights>,
}

enum GpuKdaGate {
    LowRank {
        g_a_proj: BlockWeight,
        g_b_proj: BlockWeight,
    },
    FullRank {
        g_proj: BlockWeight,
    },
}

struct GpuKdaWeights {
    q_proj: BlockWeight,
    k_proj: BlockWeight,
    v_proj: BlockWeight,
    q_conv_w: CuDevicePtr,
    k_conv_w: CuDevicePtr,
    v_conv_w: CuDevicePtr,
    f_a_proj: BlockWeight,
    f_b_proj: BlockWeight,
    b_proj: BlockWeight,
    gate: GpuKdaGate,
    a_log: CuDevicePtr,
    dt_bias: CuDevicePtr,
    o_norm: CuDevicePtr,
    o_proj: BlockWeight,
}

struct GpuLightningWeights {
    qkv_proj: BlockWeight,
    output_gate: BlockWeight,
    norm_w: CuDevicePtr,
    out_proj: BlockWeight,
    d_ratio_f32: CuDevicePtr,
}

enum GpuMixerWeights {
    None,
    Attn(GpuAttnWeights),
    Mla(GpuMlaWeights),
    Gdn(GpuGdnWeights),
    Gdp(GpuGdpWeights),
    Kda(GpuKdaWeights),
    Lightning(GpuLightningWeights),
    Mamba2(b6_mamba2::GpuMamba2Weights<BlockWeight>),
}

struct GpuDenseFfnWeights {
    gate_proj: BlockWeight,
    up_proj: Option<BlockWeight>,
    down_proj: BlockWeight,
}

struct GpuSharedExpertWeights {
    gate_proj: BlockWeight,
    up_proj: Option<BlockWeight>,
    down_proj: BlockWeight,
    scalar_gate: CuDevicePtr,
}

enum GpuMoeSlabFormat {
    Bf16 {
        off_gw: u32,
        off_uw: u32,
        off_dw: u32,
    },
    Fp8B128 {
        off_gw: u32,
        off_gs: u32,
        off_uw: u32,
        off_us: u32,
        off_dw: u32,
        off_ds: u32,
    },
    NvFp4 {
        d_scale2: CuDevicePtr,
        off_gw: u32,
        off_gs: u32,
        off_uw: u32,
        off_us: u32,
        off_dw: u32,
        off_ds: u32,
    },
    MxFp4 {
        off_gw: u32,
        off_gs: u32,
        off_uw: u32,
        off_us: u32,
        off_dw: u32,
        off_ds: u32,
    },
    MxFp4SiTu {
        off_gw: u32,
        off_gs: u32,
        off_uw: u32,
        off_us: u32,
        off_dw: u32,
        off_ds: u32,
    },
    MxFp4Relu2 {
        off_w1: u32,
        off_w1s: u32,
        off_w2: u32,
        off_w2s: u32,
    },
    Bf16Relu2ZeroSkip {
        off_up: u32,
        off_down_t: u32,
    },
    NvFp4Relu2ZeroSkip {
        d_scale2: CuDevicePtr,
        off_uw: u32,
        off_us: u32,
        off_dw_t: u32,
        off_ds_t: u32,
    },
}

struct GpuMoeFfnWeights {
    router_w_bf16: CuDevicePtr,
    router_scale_bf16: CuDevicePtr,
    per_expert_scale_f32: CuDevicePtr,
    router_bias_f32: CuDevicePtr,
    latent_down: Option<BlockWeight>,
    latent_norm: CuDevicePtr,
    latent_up: Option<BlockWeight>,
    latent_dim: usize,
    d_slab: CuDevicePtr,
    exp_stride: u64,
    format: GpuMoeSlabFormat,
    shared: Option<GpuSharedExpertWeights>,
    parallel_dense: Option<GpuParallelDenseWeights>,
}

enum GpuFfnWeights {
    None,
    Dense(GpuDenseFfnWeights),
    Moe(GpuMoeFfnWeights),
}

struct GpuLayerWeights {
    attn_norm: CuDevicePtr,
    post_attn_norm: CuDevicePtr,
    mlp_norm: CuDevicePtr,
    post_ffn_norm: CuDevicePtr,
    shortcut_norm: CuDevicePtr,
    mixer: GpuMixerWeights,
    ffn: GpuFfnWeights,
    ple: Option<GpuPleLayerWeights>,
    wide_res: Option<GpuWideResWeights>,
    ergo: Option<b6_ergo::GpuErgoLayerWeights>,
    layer_scalar: f32,
}

/// Generic `ModelSpec`-driven GPU engine (`Factory F3`).
pub struct BlockEngine {
    pub nv: CocoonNvBackend,
    pub cfg: BlockModelConfig,
    pub spec: ModelSpec,
    pub plan: BlockExecutionPlan,
    pub prefill_chunk: usize,
    pub vram_allocated_bytes: usize,
    max_seq: usize,
    pub(super) stream: CuStream,
    owned_ptrs: Vec<CuDevicePtr>,

    // Weights
    d_embed_bf16: CuDevicePtr,
    d_ones_bf16: CuDevicePtr,
    d_final_wide_read: CuDevicePtr,
    d_final_norm: CuDevicePtr,
    d_final_norm_f32: CuDevicePtr,
    d_lm_head_bf16: CuDevicePtr,
    lm_head_quant: Option<BlockWeight>,
    d_ple_embed_bf16: CuDevicePtr,
    ple_model_proj: Option<BlockWeight>,
    d_ple_proj_norm: CuDevicePtr,
    layers: Vec<GpuLayerWeights>,
    loop_glm: Option<b6_loop_glm::GpuGlmLoopState>,
    attn_res: Option<b6_kimi::GpuAttnResState>,

    // RoPE tables
    pub(super) d_rope_cos: CuDevicePtr,
    pub(super) d_rope_sin: CuDevicePtr,
    rope_local_half: u32,
    d_rope_cos_global: CuDevicePtr,
    d_rope_sin_global: CuDevicePtr,
    rope_global_half: u32,
    d_idx_rope_cos: CuDevicePtr,
    d_idx_rope_sin: CuDevicePtr,
    idx_rope_dim: u32,
    mla_softmax_scale: f32,

    // Scratch buffers
    pub(super) d_h: CuDevicePtr,
    d_h_wide: CuDevicePtr,
    d_h_pre_shortcut: CuDevicePtr,
    pub(super) d_xn: CuDevicePtr,
    d_x_bf16: CuDevicePtr,
    x_bf16_max_elems: usize,
    pub(super) d_blk_out: CuDevicePtr,
    d_g4_dense_out: CuDevicePtr,
    d_ple_tok: CuDevicePtr,
    d_ple_proj: CuDevicePtr,
    d_ple_in: CuDevicePtr,
    d_ple_gate: CuDevicePtr,
    d_ple_mid: CuDevicePtr,
    d_q_in: CuDevicePtr,
    d_k_in: CuDevicePtr,
    d_v_in: CuDevicePtr,
    pub(super) d_q_out: CuDevicePtr,
    pub(super) d_attn_out: CuDevicePtr,
    d_attn_gate: CuDevicePtr,
    pub(super) d_gqa_part_ml: CuDevicePtr,
    pub(super) d_gqa_part_o: CuDevicePtr,
    pub(super) d_ergo_qkv: CuDevicePtr,
    pub(super) d_ergo_mid: CuDevicePtr,
    pub(super) d_ergo_exp_out: CuDevicePtr,
    // B2 MLA + Decoupled DSA scratch buffers (0 when non-MLA / non-DSA)
    d_mla_qa: CuDevicePtr,
    d_mla_qa_norm: CuDevicePtr,
    d_mla_q_full: CuDevicePtr,
    d_mla_kv_a: CuDevicePtr,
    d_mla_q_lat: CuDevicePtr,
    d_mla_part_ml: CuDevicePtr,
    d_mla_part_o: CuDevicePtr,
    d_mla_o_lat: CuDevicePtr,
    d_dsa_q: CuDevicePtr,
    d_dsa_k: CuDevicePtr,
    d_dsa_w: CuDevicePtr,
    d_dsa_scores: CuDevicePtr,
    d_dsa_idx: CuDevicePtr,
    d_idx_qin: CuDevicePtr,
    d_gdn_qkv: CuDevicePtr,
    d_gdn_conv: CuDevicePtr,
    d_gdn_z: CuDevicePtr,
    d_gdn_a: CuDevicePtr,
    d_gdn_b: CuDevicePtr,
    d_gdn_tmp: CuDevicePtr,
    d_kda_fa: CuDevicePtr,
    d_kda_fb: CuDevicePtr,
    d_wy_scratch: CuDevicePtr,
    d_wy_decay: CuDevicePtr,
    pub(super) d_mlp_gate: CuDevicePtr,
    d_mlp_up: CuDevicePtr,
    pub(super) d_mlp_mid: CuDevicePtr,
    pub(super) d_moe_logits: CuDevicePtr,
    pub(super) d_moe_eids: CuDevicePtr,
    pub(super) d_moe_ewts: CuDevicePtr,
    d_moe_pairs: CuDevicePtr,
    d_moe_bwts: CuDevicePtr,
    d_moe_cnt: CuDevicePtr,
    d_moe_act: CuDevicePtr,
    d_moe_tmp: CuDevicePtr,
    d_moe_lat_in: CuDevicePtr,
    d_moe_lat_out: CuDevicePtr,
    d_moe_lat_norm: CuDevicePtr,
    pub(super) d_shared_out: CuDevicePtr,
    d_shared_gate: CuDevicePtr,
    d_logits: CuDevicePtr,
    d_am_vals: CuDevicePtr,
    d_am_idxs: CuDevicePtr,

    // Reusable batching, Paged KV & recurrent state pools
    pub(super) batch_table: BatchGraphTable,
    pub(super) paged_kv: Option<PagedKvPool>,
    idx_k_pools: Vec<CuDevicePtr>,
    idx_k_blk_bytes: usize,
    conv_states: Vec<CuDevicePtr>,
    gdn_states: Vec<CuDevicePtr>,
    slot_used: Vec<bool>,
    slot_tokens: Vec<Vec<u32>>,
    sampler: GpuLogitsSampler,
    use_graphs: bool,
}

impl Drop for BlockEngine {
    fn drop(&mut self) {
        let _ = self.nv.drv.sync_stream(self.stream);
        self.batch_table.destroy(&self.nv);
        if let Some(ref mut kv) = self.paged_kv {
            kv.destroy(&self.nv);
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

impl BlockEngine {
    /// Fail-closed check that GPU `BlockEngine` implements every block required by `(cfg, spec)`
    /// within Lean-4-proved kernel bounds (`proofs/block_engine_b1_safety.lean`).
    pub fn validate_gpu_support(cfg: &BlockModelConfig, spec: &ModelSpec) -> Result<(), BackendError> {
        cfg.validate_gpu_rope()?;
        if cfg.num_experts > 0
            || spec
                .layers
                .iter()
                .any(|n| matches!(n.ffn, LayerFfnKind::RoutedMoe { .. }))
        {
            if cfg.num_experts == 0 || cfg.num_experts > 1024 {
                return Err(BackendError::Shape(format!(
                    "BlockEngine GPU RoutedMoe requires 1 <= num_experts <= 1024, got {}",
                    cfg.num_experts
                )));
            }
            let max_top_k = if cfg.moe_scoring == BlockMoeScoring::Sigmoid
                && cfg.moe_n_group <= 1
                && (cfg.nemotron_naming || cfg.megatron_naming)
            {
                32
            } else {
                16
            };
            if cfg.num_experts_per_tok == 0
                || cfg.num_experts_per_tok > max_top_k
                || cfg.num_experts_per_tok > cfg.num_experts
            {
                return Err(BackendError::Shape(format!(
                    "BlockEngine GPU RoutedMoe requires 1 <= top_k <= min({max_top_k}, num_experts), got top_k={} E={}",
                    cfg.num_experts_per_tok, cfg.num_experts
                )));
            }
            if cfg.quant == QuantScheme::NvFp4Group16
                && (cfg.hidden_size % 16 != 0 || cfg.moe_intermediate_size % 16 != 0)
            {
                return Err(BackendError::Shape(format!(
                    "BlockEngine GPU NVFP4 RoutedMoe requires H%16==0 and I%16==0, got H={} I={}",
                    cfg.hidden_size, cfg.moe_intermediate_size
                )));
            }
            if matches!(cfg.quant, QuantScheme::MxFp4 | QuantScheme::MxFp8)
                && (!cfg.hidden_size.is_multiple_of(32)
                    || !cfg.moe_intermediate_size.is_multiple_of(32)
                    || (cfg.moe_latent_size > 0 && !cfg.moe_latent_size.is_multiple_of(32)))
            {
                return Err(BackendError::Shape(format!(
                    "BlockEngine GPU OCP MXFP RoutedMoe requires H%32==0, I%32==0, and L%32==0, got H={} I={} L={}",
                    cfg.hidden_size, cfg.moe_intermediate_size, cfg.moe_latent_size
                )));
            }
            if cfg.moe_scoring == BlockMoeScoring::Sigmoid {
                if cfg.moe_n_group == 0
                    || cfg.moe_n_group > 32
                    || !cfg.num_experts.is_multiple_of(cfg.moe_n_group)
                    || cfg.moe_topk_group == 0
                    || cfg.moe_topk_group > cfg.moe_n_group
                    || cfg.num_experts_per_tok
                        > cfg.moe_topk_group * (cfg.num_experts / cfg.moe_n_group)
                {
                    return Err(BackendError::Shape(format!(
                        "BlockEngine GPU Grouped Sigmoid MoE out of Lean-4-proved bounds: E={} K={} n_group={} topk_group={}",
                        cfg.num_experts, cfg.num_experts_per_tok, cfg.moe_n_group, cfg.moe_topk_group
                    )));
                }
            }
        }
        if cfg.has_mla()
            || spec
                .layers
                .iter()
                .any(|node| matches!(node.mixer, crate::model_spec::LayerMixerKind::LatentMla { .. }))
        {
            if cfg.kv_lora_rank == 0 || cfg.kv_lora_rank > 1024 {
                return Err(BackendError::Shape(format!(
                    "BlockEngine GPU MLA requires 1 <= kv_lora_rank <= 1024, got {}",
                    cfg.kv_lora_rank
                )));
            }
            if cfg.qk_nope_head_dim == 0
                || cfg.qk_rope_head_dim == 0
                || cfg.qk_rope_head_dim > 256
                || !cfg.qk_rope_head_dim.is_multiple_of(2)
                || cfg.v_head_dim == 0
            {
                return Err(BackendError::Shape(format!(
                    "BlockEngine GPU MLA head dims out of Lean-4-proved bounds: d_nope={} d_rope={} d_v={}",
                    cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim
                )));
            }
            if cfg.has_dsa() {
                if cfg.index_head_dim == 0
                    || cfg.index_head_dim > 256
                    || cfg.qk_rope_head_dim > cfg.index_head_dim
                    || cfg.index_topk == 0
                    || cfg.index_topk > 2048
                {
                    return Err(BackendError::Shape(format!(
                        "BlockEngine GPU Decoupled DSA out of Lean-4-proved bounds: H_I={} d_idx={} d_rope={} topk={}",
                        cfg.index_n_heads, cfg.index_head_dim, cfg.qk_rope_head_dim, cfg.index_topk
                    )));
                }
            }
        }
        if cfg.max_head_dim() > 512 || !cfg.head_dim.is_multiple_of(2) || !cfg.global_head_dim.is_multiple_of(2) {
            return Err(BackendError::Shape(format!(
                "BlockEngine GPU GQA requires even head_dim/global_head_dim <= 512, got local={} global={}",
                cfg.head_dim, cfg.global_head_dim
            )));
        }
        if cfg.has_ple() && cfg.hidden_size_per_layer_input > 1024 {
            return Err(BackendError::Shape(format!(
                "BlockEngine GPU PLE requires hidden_size_per_layer_input <= 1024, got {}",
                cfg.hidden_size_per_layer_input
            )));
        }
        if cfg.num_kv_shared_layers >= cfg.num_hidden_layers {
            return Err(BackendError::Shape(format!(
                "BlockEngine GPU KV-sharing requires num_kv_shared_layers < num_hidden_layers, got {} >= {}",
                cfg.num_kv_shared_layers, cfg.num_hidden_layers
            )));
        }
        if spec
            .layers
            .iter()
            .any(|node| matches!(node.mixer, LayerMixerKind::GatedDeltaNet))
        {
            Self::validate_gdn_layer_dims(
                cfg.linear_num_key_heads,
                cfg.linear_num_value_heads,
                cfg.linear_key_head_dim,
                cfg.linear_value_head_dim,
            )?;
        }
        // B4 Mistral 5 NemoChonk fail-closed bounds (proofs/block_engine_b4_nemochonk_safety.lean)
        if cfg.num_residuals == 0 || cfg.num_residuals > 8 {
            return Err(BackendError::Shape(format!(
                "BlockEngine GPU Wide Residual requires 1 <= num_residuals <= 8, got {}",
                cfg.num_residuals
            )));
        }
        if matches!(cfg.quant, QuantScheme::MxFp4 | QuantScheme::MxFp8) {
            if !cfg.hidden_size.is_multiple_of(32) {
                return Err(BackendError::Shape(format!(
                    "BlockEngine GPU OCP MXFP requires hidden_size % 32 == 0, got {}",
                    cfg.hidden_size
                )));
            }
            if spec.layers.iter().any(|n| {
                matches!(
                    n.ffn,
                    LayerFfnKind::DenseSwiGlu { .. }
                        | LayerFfnKind::DenseGeGlu { .. }
                        | LayerFfnKind::DenseSiTuGlu { .. }
                        | LayerFfnKind::DenseClampedRelu2 { .. }
                )
            }) && !cfg.intermediate_size.is_multiple_of(32)
            {
                return Err(BackendError::Shape(format!(
                    "BlockEngine GPU OCP MXFP dense FFN requires intermediate_size % 32 == 0, got {}",
                    cfg.intermediate_size
                )));
            }
        }
        if let Some(h_steps) = spec.layers.iter().find_map(|n| match n.mixer {
            LayerMixerKind::GatedDeltaProduct { num_householder } => Some(num_householder as usize),
            _ => None,
        }) {
            if h_steps == 0 || h_steps > 4 {
                return Err(BackendError::Shape(format!(
                    "BlockEngine GPU GatedDeltaProduct requires 1 <= num_householder <= 4, got {h_steps}"
                )));
            }
            if cfg.linear_num_value_heads == 0
                || cfg.linear_key_head_dim == 0
                || cfg.linear_key_head_dim > 128
                || cfg.linear_value_head_dim == 0
                || cfg.linear_value_head_dim > 128
            {
                return Err(BackendError::Shape(format!(
                    "BlockEngine GPU GatedDeltaProduct out of Lean-4 bounds (nv>0, 1<=dk,dv<=128): nv={} dk={} dv={}",
                    cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
                )));
            }
            if cfg.linear_conv_kernel_dim != 4 {
                return Err(BackendError::Shape(format!(
                    "BlockEngine GPU GatedDeltaProduct requires linear_conv_kernel_dim == 4, got {}",
                    cfg.linear_conv_kernel_dim
                )));
            }
        }
        if cfg.has_sparse_gqa() {
            if cfg.index_n_heads == 0
                || cfg.index_head_dim == 0
                || cfg.index_head_dim > 256
                || !cfg.index_head_dim.is_multiple_of(2)
                || cfg.index_topk == 0
                || cfg.index_topk > 2048
            {
                return Err(BackendError::Shape(format!(
                    "BlockEngine GPU SparseIndexedGqa out of Lean-4 bounds: H_I={} d_idx={} topk={}",
                    cfg.index_n_heads, cfg.index_head_dim, cfg.index_topk
                )));
            }
        }
        // B5 Kimi Delta Attention (KDA) & MiniMax Lightning Attention fail-closed bounds
        // (`proofs/block_engine_b5_kda_lightning_safety.lean`)
        if cfg.has_kda()
            || spec
                .layers
                .iter()
                .any(|n| matches!(n.mixer, LayerMixerKind::KimiDeltaAttention))
        {
            if cfg.linear_num_value_heads == 0
                || cfg.linear_num_key_heads != cfg.linear_num_value_heads
                || cfg.linear_key_head_dim == 0
                || cfg.linear_key_head_dim > 128
                || cfg.linear_value_head_dim == 0
                || cfg.linear_value_head_dim > 128
            {
                return Err(BackendError::Shape(format!(
                    "BlockEngine GPU KDA out of Lean-4 bounds (nk==nv>0, 1<=dk,dv<=128): nk={} nv={} dk={} dv={}",
                    cfg.linear_num_key_heads,
                    cfg.linear_num_value_heads,
                    cfg.linear_key_head_dim,
                    cfg.linear_value_head_dim
                )));
            }
            if cfg.linear_conv_kernel_dim != 4 {
                return Err(BackendError::Shape(format!(
                    "BlockEngine GPU KDA requires linear_conv_kernel_dim == 4, got {}",
                    cfg.linear_conv_kernel_dim
                )));
            }
        }
        if cfg.has_lightning()
            || spec
                .layers
                .iter()
                .any(|n| matches!(n.mixer, LayerMixerKind::LightningAttention))
        {
            if cfg.linear_num_value_heads == 0
                || cfg.linear_key_head_dim == 0
                || cfg.linear_key_head_dim > 128
                || cfg.linear_key_head_dim != cfg.linear_value_head_dim
            {
                return Err(BackendError::Shape(format!(
                    "BlockEngine GPU Lightning Attention out of Lean-4 bounds (H>0, 1<=dk==dv<=128): H={} dk={} dv={}",
                    cfg.linear_num_value_heads,
                    cfg.linear_key_head_dim,
                    cfg.linear_value_head_dim
                )));
            }
        }
        if cfg.has_mamba2()
            || spec
                .layers
                .iter()
                .any(|n| matches!(n.mixer, LayerMixerKind::Mamba2 { .. }))
        {
            if cfg.mamba_num_heads == 0
                || cfg.mamba_head_dim == 0
                || cfg.ssm_state_size == 0
                || cfg.ssm_state_size > 128
                || cfg.mamba_n_groups == 0
                || !cfg.mamba_num_heads.is_multiple_of(cfg.mamba_n_groups)
                || cfg.mamba_conv_kernel != 4
            {
                return Err(BackendError::Shape(format!(
                    "BlockEngine GPU Mamba-2 out of Lean-4 bounds: H={} D={} N={} G={} K={}",
                    cfg.mamba_num_heads, cfg.mamba_head_dim, cfg.ssm_state_size, cfg.mamba_n_groups, cfg.mamba_conv_kernel
                )));
            }
        }
        if cfg.is_glm_loop {
            let p = cfg.loop_prelude_layers;
            let l_cnt = cfg.loop_layers;
            let k = cfg.loop_cycles;
            let c = cfg.loop_coda_layers;
            if l_cnt == 0
                || k < 2
                || p + l_cnt + c != cfg.num_hidden_layers
                || cfg.loop_swa_window == 0
                || !cfg.has_mla()
            {
                return Err(BackendError::Shape(format!(
                    "BlockEngine GPU GLM-Loop out of Lean-4 bounds: P={p} L={l_cnt} K={k} C={c} phys={} swa={} mla={}",
                    cfg.num_hidden_layers, cfg.loop_swa_window, cfg.has_mla()
                )));
            }
        }
        Ok(())
    }

    /// Build RoPE cos/sin tables `[max_seq, half_rot]` supporting `default`, `linear`, `yarn`,
    /// `llama3`, and `proportional`, failing closed on unsupported `mrope` or unknown `rope_type`.
    pub fn build_rope_cos_sin_tables(
        cfg: &BlockModelConfig,
        max_seq: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), BackendError> {
        let (inv_freq, attn_scale) = cfg.compute_rope_inv_freq_and_scale()?;
        let half_rot = inv_freq.len().max(1);
        let mut h_cos = vec![0.0f32; max_seq * half_rot];
        let mut h_sin = vec![0.0f32; max_seq * half_rot];
        for p in 0..max_seq {
            for (i, &freq) in inv_freq.iter().enumerate() {
                let ang = (p as f64) * freq;
                h_cos[p * half_rot + i] = (ang.cos() * attn_scale) as f32;
                h_sin[p * half_rot + i] = (ang.sin() * attn_scale) as f32;
            }
        }
        Ok((h_cos, h_sin))
    }

    /// Validate GDN layer dimensions for Chunkwise WY-64 prefill (`d=128`) and batched decode.
    pub fn validate_gdn_layer_dims(
        nk: usize,
        nv: usize,
        dk: usize,
        dv: usize,
    ) -> Result<(), BackendError> {
        if nk == 0 || nv == 0 || nv % nk != 0 {
            return Err(BackendError::Shape(format!(
                "BlockEngine GPU GDN requires nv % nk == 0 with nk>0, nv>0; got nk={nk} nv={nv}"
            )));
        }
        if dk != 128 || dv != 128 {
            return Err(BackendError::Shape(format!(
                "BlockEngine GPU GDN Chunkwise WY-64 requires key_head_dim == val_head_dim == 128; got dk={dk} dv={dv}"
            )));
        }
        Ok(())
    }

    /// Validate GDN dispatch count (`m >= 1`; supports both batched decode and Chunkwise WY-64 prefill `m >= 1`).
    pub fn validate_gdn_step_dispatch(m: u32, _is_batched: bool) -> Result<(), BackendError> {
        if m == 0 {
            return Err(BackendError::Shape(
                "BlockEngine GPU GDN dispatch requires m >= 1".into(),
            ));
        }
        Ok(())
    }

    pub fn load(nv: CocoonNvBackend, model_dir: &Path, max_seq: usize) -> Result<Self, BackendError> {
        let mut cfg = BlockModelConfig::from_dir(model_dir)?;
        let spec = cfg.to_model_spec();
        let plan = BlockExecutionPlan::from_spec(&spec, &cfg)?;
        Self::validate_gpu_support(&cfg, &spec)?;
        let shards = ShardStore::open(model_dir)?;
        let stream = nv.drv.create_stream()?;
        let mut owned = Vec::new();
        let mut vram = 0usize;

        let d_embed_bf16 = shards.upload_bf16(&nv, &spec.tensors.embed_tokens, &mut owned, &mut vram)?;
        let root_pfx = spec
            .tensors
            .embed_tokens
            .strip_suffix(".embed_tokens.weight")
            .unwrap_or("model");
        let (d_ple_embed_bf16, ple_model_proj, d_ple_proj_norm) = if cfg.has_ple() {
            let pe = shards.upload_bf16(&nv, &format!("{root_pfx}.embed_tokens_per_layer.weight"), &mut owned, &mut vram)?;
            let mp = shards.upload_block_weight(&nv, &format!("{root_pfx}.per_layer_model_projection"), &mut owned, &mut vram)?;
            let pn_name = format!("{root_pfx}.per_layer_projection_norm.weight");
            let pn = if shards.has(&pn_name) {
                shards.upload_bf16(&nv, &pn_name, &mut owned, &mut vram)?
            } else {
                0
            };
            (pe, Some(mp), pn)
        } else {
            (0, None, 0)
        };
        let d_final_wide_read = if cfg.has_wide_residual() {
            if shards.has("wide_residual_readout.read_logit") {
                shards.upload_wide_res_logit_vec(
                    &nv,
                    "wide_residual_readout.read_logit",
                    "read",
                    cfg.wide_residual_max_forget,
                    &mut owned,
                    &mut vram,
                )?
            } else {
                let fwr_name = format!("{root_pfx}.final_wide_read");
                if shards.has(&fwr_name) {
                    shards.upload_f32(&nv, &fwr_name, &mut owned, &mut vram)?
                } else {
                    let mut def = vec![0.0f32; cfg.num_residuals];
                    def[0] = 1.0;
                    let p = nv.drv.upload(&def)?;
                    owned.push(p);
                    vram += def.len() * 4;
                    p
                }
            }
        } else {
            0
        };
        let d_ones_bf16 = if cfg.embed_norm || cfg.qk_norm_weightless {
            let ones_len = cfg.hidden_size.max(cfg.head_dim);
            let ones = vec![0x3f80u16; ones_len];
            let p = nv.drv.upload(&ones)?;
            owned.push(p);
            vram += ones_len * 2;
            p
        } else {
            0
        };
        let d_final_norm_f32 = if cfg.ergo_naming {
            shards.upload_f32(&nv, &spec.tensors.final_norm, &mut owned, &mut vram)?
        } else {
            0
        };
        let d_final_norm = shards.upload_bf16(&nv, &spec.tensors.final_norm, &mut owned, &mut vram)?;
        let lm_base = spec.tensors.lm_head.strip_suffix(".weight").unwrap_or(&spec.tensors.lm_head);
        let lm_is_quant = !cfg.tie_word_embeddings
            && (shards.has(&format!("{lm_base}.weight_scale_2"))
                || shards.has(&format!("{lm_base}.weight_scale_inv"))
                || shards.has(&format!("{lm_base}.weight_scale")));
        let (d_lm_head_bf16, lm_head_quant) = if lm_is_quant {
            cfg.padded_vocab_size = cfg.vocab_size;
            let bw = shards.upload_block_weight(&nv, lm_base, &mut owned, &mut vram)?;
            (0u64, Some(bw))
        } else if cfg.tie_word_embeddings && cfg.padded_vocab_size == cfg.vocab_size {
            (d_embed_bf16, None)
        } else if cfg.padded_vocab_size > cfg.vocab_size {
            let lm_name = if cfg.tie_word_embeddings {
                &spec.tensors.embed_tokens
            } else {
                &spec.tensors.lm_head
            };
            let (ent, raw) = shards.read_raw(lm_name)?;
            let mut bf16_bytes: Vec<u8> = match ent.dtype {
                SafeDtype::BF16 => raw,
                SafeDtype::F32 => {
                    let mut out = Vec::with_capacity(raw.len() / 2);
                    for ch in raw.chunks_exact(4) {
                        let bits = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                        let b16 = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) as u16;
                        out.extend_from_slice(&b16.to_le_bytes());
                    }
                    out
                }
                other => {
                    return Err(BackendError::Shape(format!(
                        "BlockEngine lm_head '{lm_name}' expected BF16/F32, got {other:?}"
                    )));
                }
            };
            let target_bytes = cfg.padded_vocab_size * cfg.hidden_size * 2;
            if bf16_bytes.len() < target_bytes {
                bf16_bytes.resize(target_bytes, 0u8);
            }
            let p = nv.drv.upload(&bf16_bytes)?;
            owned.push(p);
            vram += bf16_bytes.len();
            (p, None)
        } else {
            (shards.upload_bf16(&nv, &spec.tensors.lm_head, &mut owned, &mut vram)?, None)
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut any_attn_gate = false;
        for (l, node) in spec.layers.iter().enumerate() {
            if cfg.ergo_naming {
                let ergo_w = b6_ergo::upload_ergo_layer(
                    &shards,
                    &nv,
                    &cfg,
                    l,
                    node.ffn,
                    plan.routes[l],
                    &mut owned,
                    &mut vram,
                )?;
                layers.push(GpuLayerWeights {
                    attn_norm: 0,
                    post_attn_norm: 0,
                    mlp_norm: 0,
                    post_ffn_norm: 0,
                    shortcut_norm: 0,
                    mixer: GpuMixerWeights::None,
                    ffn: GpuFfnWeights::None,
                    ple: None,
                    wide_res: None,
                    ergo: Some(ergo_w),
                    layer_scalar: 1.0f32,
                });
                continue;
            }
            let s_attn = cfg.block_attn_sublayer.get(l).copied().unwrap_or(l);
            let lp = spec.tensors.layer_prefix_fmt.replace("{layer}", &s_attn.to_string());
            let lp_ffn = if let Some(Some(s_ffn)) = cfg.block_ffn_sublayer.get(l).copied() {
                let cand = spec.tensors.layer_prefix_fmt.replace("{layer}", &s_ffn.to_string());
                if shards.has(&format!("{cand}.{}", spec.tensors.mlp_norm))
                    || shards.has(&format!("{cand}.ffn.ffn.w1.weight"))
                    || shards.has(&format!("{cand}.gate.weight"))
                    || shards.has(&format!("{cand}.mlp.gate_proj.weight"))
                    || shards.has(&format!("{cand}.mlp.gate.weight"))
                {
                    cand
                } else {
                    lp.clone()
                }
            } else {
                lp.clone()
            };
            let has_mixer_l = !matches!(plan.routes[l], BlockLayerRoute::None);
            let has_ffn_l = !matches!(node.ffn, LayerFfnKind::None);
            let attn_norm_name = format!("{lp}.{}", spec.tensors.attn_norm);
            let attn_norm = if has_mixer_l || shards.has(&attn_norm_name) {
                shards.upload_bf16(&nv, &attn_norm_name, &mut owned, &mut vram)?
            } else {
                0
            };
            let (post_attn_norm, mlp_norm, post_ffn_norm) = if cfg.sandwich_norms {
                let pa = if has_mixer_l {
                    shards.upload_bf16(&nv, &format!("{lp}.post_attention_layernorm.weight"), &mut owned, &mut vram)?
                } else {
                    0
                };
                let pf = if has_ffn_l {
                    shards.upload_bf16(&nv, &format!("{lp_ffn}.pre_feedforward_layernorm.weight"), &mut owned, &mut vram)?
                } else {
                    0
                };
                let pof = if has_ffn_l {
                    shards.upload_bf16(&nv, &format!("{lp_ffn}.post_feedforward_layernorm.weight"), &mut owned, &mut vram)?
                } else {
                    0
                };
                (pa, pf, pof)
            } else {
                let mn_name = format!("{lp_ffn}.{}", spec.tensors.mlp_norm);
                let mn = if has_ffn_l || shards.has(&mn_name) {
                    shards.upload_bf16(&nv, &mn_name, &mut owned, &mut vram)?
                } else {
                    0
                };
                (0, mn, 0)
            };
            let shortcut_norm = if has_ffn_l && shards.has(&format!("{lp_ffn}.shortcut_moe_pre_norm.weight")) {
                shards.upload_bf16(&nv, &format!("{lp_ffn}.shortcut_moe_pre_norm.weight"), &mut owned, &mut vram)?
            } else {
                0
            };
            let mixer = match plan.routes[l] {
                BlockLayerRoute::None => GpuMixerWeights::None,
                BlockLayerRoute::Attention {
                    is_full,
                    kv_shared,
                    has_sparse_idx,
                    ..
                } => {
                    let is_meg_attn = shards.has(&format!("{lp}.attention.wq.weight"));
                    let is_nem_attn = shards.has(&format!("{lp}.mixer.q_proj.weight"));
                    let (q_base, k_base, v_base, o_base, idx_pfx) = if is_meg_attn {
                        (
                            format!("{lp}.attention.wq"),
                            format!("{lp}.attention.wk"),
                            format!("{lp}.attention.wv"),
                            format!("{lp}.attention.wo"),
                            format!("{lp}.attention.indexer"),
                        )
                    } else if is_nem_attn {
                        (
                            format!("{lp}.mixer.q_proj"),
                            format!("{lp}.mixer.k_proj"),
                            format!("{lp}.mixer.v_proj"),
                            format!("{lp}.mixer.o_proj"),
                            format!("{lp}.mixer.indexer"),
                        )
                    } else {
                        (
                            format!("{lp}.self_attn.q_proj"),
                            format!("{lp}.self_attn.k_proj"),
                            format!("{lp}.self_attn.v_proj"),
                            format!("{lp}.self_attn.o_proj"),
                            format!("{lp}.self_attn.indexer"),
                        )
                    };
                    let q_proj = shards.upload_block_weight(&nv, &q_base, &mut owned, &mut vram)?;
                    let k_proj = if kv_shared {
                        None
                    } else {
                        Some(shards.upload_block_weight(&nv, &k_base, &mut owned, &mut vram)?)
                    };
                    let v_proj = if kv_shared || (is_full && cfg.attention_k_eq_v && !shards.has(&format!("{v_base}.weight"))) {
                        None
                    } else {
                        Some(shards.upload_block_weight(&nv, &v_base, &mut owned, &mut vram)?)
                    };
                    let o_proj = shards.upload_block_weight(&nv, &o_base, &mut owned, &mut vram)?;
                    let gate_proj = if shards.has(&format!("{lp}.self_attn.gate_proj.weight")) {
                        any_attn_gate = true;
                        Some(shards.upload_block_weight(&nv, &format!("{lp}.self_attn.gate_proj"), &mut owned, &mut vram)?)
                    } else {
                        None
                    };
                    let q_norm = if shards.has(&format!("{lp}.self_attn.q_norm.weight")) {
                        shards.upload_bf16(&nv, &format!("{lp}.self_attn.q_norm.weight"), &mut owned, &mut vram)?
                    } else {
                        0
                    };
                    let k_norm = if !kv_shared && shards.has(&format!("{lp}.self_attn.k_norm.weight")) {
                        shards.upload_bf16(&nv, &format!("{lp}.self_attn.k_norm.weight"), &mut owned, &mut vram)?
                    } else {
                        0
                    };
                    let dsa = if has_sparse_idx {
                        let qinw_name = format!("{idx_pfx}.q_input_norm.weight");
                        let qinb_name = format!("{idx_pfx}.q_input_norm.bias");
                        let q_input_norm_w = if shards.has(&qinw_name) {
                            shards.upload_bf16(&nv, &qinw_name, &mut owned, &mut vram)?
                        } else {
                            0
                        };
                        let q_input_norm_b = if shards.has(&qinb_name) {
                            shards.upload_bf16(&nv, &qinb_name, &mut owned, &mut vram)?
                        } else {
                            0
                        };
                        let wq_base = if shards.has(&format!("{idx_pfx}.wq_b.weight")) {
                            format!("{idx_pfx}.wq_b")
                        } else {
                            format!("{idx_pfx}.wq")
                        };
                        let wq_b = shards.upload_block_weight(&nv, &wq_base, &mut owned, &mut vram)?;
                        let wk = shards.upload_block_weight(&nv, &format!("{idx_pfx}.wk"), &mut owned, &mut vram)?;
                        let knw_name = format!("{idx_pfx}.k_norm.weight");
                        let knb_name = format!("{idx_pfx}.k_norm.bias");
                        let k_norm_w = if shards.has(&knw_name) {
                            shards.upload_bf16(&nv, &knw_name, &mut owned, &mut vram)?
                        } else {
                            0
                        };
                        let k_norm_b = if shards.has(&knb_name) {
                            shards.upload_bf16(&nv, &knb_name, &mut owned, &mut vram)?
                        } else {
                            0
                        };
                        let weights_proj = shards.upload_block_weight(
                            &nv,
                            &format!("{idx_pfx}.weights_proj"),
                            &mut owned,
                            &mut vram,
                        )?;
                        Some(GpuDsaIndexerWeights {
                            q_input_norm_w,
                            q_input_norm_b,
                            wq_b,
                            wq_uses_qa: false,
                            wk,
                            k_norm_w,
                            k_norm_b,
                            weights_proj,
                        })
                    } else {
                        None
                    };
                    GpuMixerWeights::Attn(GpuAttnWeights {
                        q_proj,
                        k_proj,
                        v_proj,
                        o_proj,
                        gate_proj,
                        q_norm,
                        k_norm,
                        dsa,
                    })
                }
                BlockLayerRoute::LatentMla { has_dsa, .. } => {
                    let (q_a_proj, q_a_norm, q_b_or_proj) = if cfg.q_lora_rank > 0 {
                        let qa = shards.upload_block_weight(&nv, &format!("{lp}.self_attn.q_a_proj"), &mut owned, &mut vram)?;
                        let qan_name = [
                            format!("{lp}.self_attn.q_a_layernorm.weight"),
                            format!("{lp}.self_attn.q_a_norm.weight"),
                        ]
                        .into_iter()
                        .find(|n| shards.has(n));
                        let qan = if let Some(n) = qan_name {
                            shards.upload_bf16(&nv, &n, &mut owned, &mut vram)?
                        } else {
                            0
                        };
                        let qb = shards.upload_block_weight(&nv, &format!("{lp}.self_attn.q_b_proj"), &mut owned, &mut vram)?;
                        (Some(qa), qan, qb)
                    } else {
                        let qp = shards.upload_block_weight(&nv, &format!("{lp}.self_attn.q_proj"), &mut owned, &mut vram)?;
                        (None, 0, qp)
                    };
                    let kv_a_proj_with_mqa = shards.upload_block_weight(
                        &nv,
                        &format!("{lp}.self_attn.kv_a_proj_with_mqa"),
                        &mut owned,
                        &mut vram,
                    )?;
                    let kvan_name = [
                        format!("{lp}.self_attn.kv_a_layernorm.weight"),
                        format!("{lp}.self_attn.kv_a_norm.weight"),
                    ]
                    .into_iter()
                    .find(|n| shards.has(n))
                    .ok_or_else(|| {
                        BackendError::Shape(format!(
                            "BlockEngine MLA missing '{lp}.self_attn.kv_a_layernorm.weight'"
                        ))
                    })?;
                    let kv_a_norm = shards.upload_bf16(&nv, &kvan_name, &mut owned, &mut vram)?;
                    let (w_uk_t_bf16, w_uv_bf16) = shards.upload_mla_kv_b_split(
                        &nv,
                        &format!("{lp}.self_attn.kv_b_proj"),
                        cfg.num_attention_heads,
                        cfg.qk_nope_head_dim,
                        cfg.v_head_dim,
                        cfg.kv_lora_rank,
                        &mut owned,
                        &mut vram,
                    )?;
                    let g_proj_name = format!("{lp}.self_attn.g_proj.weight");
                    let g_proj = if cfg.mla_use_output_gate || shards.has(&g_proj_name) {
                        Some(shards.upload_block_weight(&nv, &format!("{lp}.self_attn.g_proj"), &mut owned, &mut vram)?)
                    } else {
                        None
                    };
                    let o_proj = shards.upload_block_weight(&nv, &format!("{lp}.self_attn.o_proj"), &mut owned, &mut vram)?;
                    let dsa = if has_dsa {
                        let wq_base = if shards.has(&format!("{lp}.self_attn.indexer.wq_b.weight")) {
                            format!("{lp}.self_attn.indexer.wq_b")
                        } else {
                            format!("{lp}.self_attn.indexer.wq")
                        };
                        let wq_shape = shards.tensor_shape(&format!("{wq_base}.weight"))?;
                        let wq_in_dim = if wq_shape.len() == 2 {
                            let is_4bit = shards.has(&format!("{wq_base}.weight_scale_2"))
                                || (shards.has(&format!("{wq_base}.weight_scale"))
                                    && shards
                                        .tensor_shape(&format!("{wq_base}.weight_scale"))
                                        .map(|s| s.len() == 2 && s[1] * 16 == wq_shape[1])
                                        .unwrap_or(false));
                            if is_4bit { wq_shape[1] * 2 } else { wq_shape[1] }
                        } else {
                            0
                        };
                        let wq_uses_qa = if cfg.q_lora_rank > 0 && wq_in_dim == cfg.q_lora_rank {
                            true
                        } else if wq_in_dim == cfg.hidden_size {
                            false
                        } else {
                            return Err(BackendError::Shape(format!(
                                "BlockEngine DSA '{wq_base}.weight' in_dim={wq_in_dim} matches neither q_lora_rank={} nor hidden_size={}",
                                cfg.q_lora_rank, cfg.hidden_size
                            )));
                        };
                        let wq_b = shards.upload_block_weight(&nv, &wq_base, &mut owned, &mut vram)?;
                        let wk = shards.upload_block_weight(&nv, &format!("{lp}.self_attn.indexer.wk"), &mut owned, &mut vram)?;
                        let knw_name = format!("{lp}.self_attn.indexer.k_norm.weight");
                        let knb_name = format!("{lp}.self_attn.indexer.k_norm.bias");
                        let k_norm_w = if shards.has(&knw_name) {
                            shards.upload_bf16(&nv, &knw_name, &mut owned, &mut vram)?
                        } else {
                            0
                        };
                        let k_norm_b = if shards.has(&knb_name) {
                            shards.upload_bf16(&nv, &knb_name, &mut owned, &mut vram)?
                        } else {
                            0
                        };
                        let weights_proj = shards.upload_block_weight(
                            &nv,
                            &format!("{lp}.self_attn.indexer.weights_proj"),
                            &mut owned,
                            &mut vram,
                        )?;
                        Some(GpuDsaIndexerWeights {
                            q_input_norm_w: 0,
                            q_input_norm_b: 0,
                            wq_b,
                            wq_uses_qa,
                            wk,
                            k_norm_w,
                            k_norm_b,
                            weights_proj,
                        })
                    } else {
                        None
                    };
                    GpuMixerWeights::Mla(GpuMlaWeights {
                        q_a_proj,
                        q_a_norm,
                        q_b_or_proj,
                        kv_a_proj_with_mqa,
                        kv_a_norm,
                        w_uk_t_bf16,
                        w_uv_bf16,
                        g_proj,
                        o_proj,
                        dsa,
                    })
                }
                BlockLayerRoute::Linear { .. } => {
                    let in_proj_qkv = shards.upload_block_weight(&nv, &format!("{lp}.linear_attn.in_proj_qkv"), &mut owned, &mut vram)?;
                    let in_proj_z = shards.upload_block_weight(&nv, &format!("{lp}.linear_attn.in_proj_z"), &mut owned, &mut vram)?;
                    let in_proj_a = shards.upload_block_weight(&nv, &format!("{lp}.linear_attn.in_proj_a"), &mut owned, &mut vram)?;
                    let in_proj_b = shards.upload_block_weight(&nv, &format!("{lp}.linear_attn.in_proj_b"), &mut owned, &mut vram)?;
                    let conv1d_w = shards.upload_bf16(&nv, &format!("{lp}.linear_attn.conv1d.weight"), &mut owned, &mut vram)?;
                    let a_log = shards.upload_bf16(&nv, &format!("{lp}.linear_attn.A_log"), &mut owned, &mut vram)?;
                    let dt_bias = shards.upload_bf16(&nv, &format!("{lp}.linear_attn.dt_bias"), &mut owned, &mut vram)?;
                    let norm_w = shards.upload_bf16(&nv, &format!("{lp}.linear_attn.norm.weight"), &mut owned, &mut vram)?;
                    let out_proj = shards.upload_block_weight(&nv, &format!("{lp}.linear_attn.out_proj"), &mut owned, &mut vram)?;
                    GpuMixerWeights::Gdn(GpuGdnWeights {
                        in_proj_qkv,
                        in_proj_z,
                        in_proj_a,
                        in_proj_b,
                        conv1d_w,
                        a_log,
                        dt_bias,
                        norm_w,
                        out_proj,
                    })
                }
                BlockLayerRoute::GatedDeltaProduct { .. } => {
                    if shards.has(&format!("{lp}.attention.wq.weight")) {
                        // B4.1 Real Mistral 5 Megatron split-QKV GDP layout
                        let wq = shards.upload_block_weight(&nv, &format!("{lp}.attention.wq"), &mut owned, &mut vram)?;
                        let wk = shards.upload_block_weight(&nv, &format!("{lp}.attention.wk"), &mut owned, &mut vram)?;
                        let wv = shards.upload_block_weight(&nv, &format!("{lp}.attention.wv"), &mut owned, &mut vram)?;
                        let q_conv_w = shards.upload_bf16(&nv, &format!("{lp}.attention.q_conv1d.weight"), &mut owned, &mut vram)?;
                        let k_conv_w = shards.upload_bf16(&nv, &format!("{lp}.attention.k_conv1d.weight"), &mut owned, &mut vram)?;
                        let v_conv_w = shards.upload_bf16(&nv, &format!("{lp}.attention.v_conv1d.weight"), &mut owned, &mut vram)?;
                        let in_proj_z = shards.upload_block_weight(&nv, &format!("{lp}.attention.wo_gate"), &mut owned, &mut vram)?;
                        let in_proj_a = shards.upload_block_weight(&nv, &format!("{lp}.attention.w_decay"), &mut owned, &mut vram)?;
                        let in_proj_b = shards.upload_block_weight(&nv, &format!("{lp}.attention.w_beta"), &mut owned, &mut vram)?;
                        let a_log = shards.upload_bf16(&nv, &format!("{lp}.attention.decay.A_log"), &mut owned, &mut vram)?;
                        let dt_bias = shards.upload_bf16(&nv, &format!("{lp}.attention.decay.dt_bias"), &mut owned, &mut vram)?;
                        let norm_w = shards.upload_bf16(&nv, &format!("{lp}.attention.o_norm.weight"), &mut owned, &mut vram)?;
                        let out_proj = shards.upload_block_weight(&nv, &format!("{lp}.attention.wo"), &mut owned, &mut vram)?;
                        GpuMixerWeights::Gdp(GpuGdpWeights {
                            qkv: GpuGdpQkv::Split {
                                wq,
                                wk,
                                wv,
                                q_conv_w,
                                k_conv_w,
                                v_conv_w,
                            },
                            in_proj_z,
                            in_proj_a,
                            in_proj_b,
                            a_log,
                            dt_bias,
                            norm_w,
                            out_proj,
                            use_mamba2_norm: true,
                        })
                    } else {
                        let in_proj_qkv = shards.upload_block_weight(&nv, &format!("{lp}.linear_attn.in_proj_qkv"), &mut owned, &mut vram)?;
                        let in_proj_z = shards.upload_block_weight(&nv, &format!("{lp}.linear_attn.in_proj_z"), &mut owned, &mut vram)?;
                        let in_proj_a = shards.upload_block_weight(&nv, &format!("{lp}.linear_attn.in_proj_a"), &mut owned, &mut vram)?;
                        let in_proj_b = shards.upload_block_weight(&nv, &format!("{lp}.linear_attn.in_proj_b"), &mut owned, &mut vram)?;
                        let conv1d_w = shards.upload_bf16(&nv, &format!("{lp}.linear_attn.conv1d.weight"), &mut owned, &mut vram)?;
                        let a_log = shards.upload_bf16(&nv, &format!("{lp}.linear_attn.A_log"), &mut owned, &mut vram)?;
                        let dt_bias = shards.upload_bf16(&nv, &format!("{lp}.linear_attn.dt_bias"), &mut owned, &mut vram)?;
                        let norm_w = shards.upload_bf16(&nv, &format!("{lp}.linear_attn.norm.weight"), &mut owned, &mut vram)?;
                        let out_proj = shards.upload_block_weight(&nv, &format!("{lp}.linear_attn.out_proj"), &mut owned, &mut vram)?;
                        GpuMixerWeights::Gdp(GpuGdpWeights {
                            qkv: GpuGdpQkv::Fused { in_proj_qkv, conv1d_w },
                            in_proj_z,
                            in_proj_a,
                            in_proj_b,
                            a_log,
                            dt_bias,
                            norm_w,
                            out_proj,
                            use_mamba2_norm: cfg.gdp_mamba2_norm,
                        })
                    }
                }
                BlockLayerRoute::KimiDeltaAttention { .. } => {
                    let pfx = if shards.has(&format!("{lp}.self_attn.f_a_proj.weight")) {
                        format!("{lp}.self_attn")
                    } else {
                        format!("{lp}.linear_attn")
                    };
                    let q_proj = shards.upload_block_weight(&nv, &format!("{pfx}.q_proj"), &mut owned, &mut vram)?;
                    let k_proj = shards.upload_block_weight(&nv, &format!("{pfx}.k_proj"), &mut owned, &mut vram)?;
                    let v_proj = shards.upload_block_weight(&nv, &format!("{pfx}.v_proj"), &mut owned, &mut vram)?;
                    let q_conv_w = shards.upload_bf16(&nv, &format!("{pfx}.q_conv1d.weight"), &mut owned, &mut vram)?;
                    let k_conv_w = shards.upload_bf16(&nv, &format!("{pfx}.k_conv1d.weight"), &mut owned, &mut vram)?;
                    let v_conv_w = shards.upload_bf16(&nv, &format!("{pfx}.v_conv1d.weight"), &mut owned, &mut vram)?;
                    let f_a_proj = shards.upload_block_weight(&nv, &format!("{pfx}.f_a_proj"), &mut owned, &mut vram)?;
                    let f_b_proj = shards.upload_block_weight(&nv, &format!("{pfx}.f_b_proj"), &mut owned, &mut vram)?;
                    let b_proj = shards.upload_block_weight(&nv, &format!("{pfx}.b_proj"), &mut owned, &mut vram)?;
                    let gate = if cfg.kda_use_full_rank_gate || shards.has(&format!("{pfx}.g_proj.weight")) {
                        let g_proj = shards.upload_block_weight(&nv, &format!("{pfx}.g_proj"), &mut owned, &mut vram)?;
                        GpuKdaGate::FullRank { g_proj }
                    } else {
                        let g_a_proj = shards.upload_block_weight(&nv, &format!("{pfx}.g_a_proj"), &mut owned, &mut vram)?;
                        let g_b_proj = shards.upload_block_weight(&nv, &format!("{pfx}.g_b_proj"), &mut owned, &mut vram)?;
                        GpuKdaGate::LowRank { g_a_proj, g_b_proj }
                    };
                    let a_log = shards.upload_f32(&nv, &format!("{pfx}.A_log"), &mut owned, &mut vram)?;
                    let dt_bias = if shards.has(&format!("{pfx}.dt_bias")) {
                        shards.upload_f32(&nv, &format!("{pfx}.dt_bias"), &mut owned, &mut vram)?
                    } else {
                        0
                    };
                    let o_norm = shards.upload_bf16(&nv, &format!("{pfx}.o_norm.weight"), &mut owned, &mut vram)?;
                    let o_proj = shards.upload_block_weight(&nv, &format!("{pfx}.o_proj"), &mut owned, &mut vram)?;
                    GpuMixerWeights::Kda(GpuKdaWeights {
                        q_proj,
                        k_proj,
                        v_proj,
                        q_conv_w,
                        k_conv_w,
                        v_conv_w,
                        f_a_proj,
                        f_b_proj,
                        b_proj,
                        gate,
                        a_log,
                        dt_bias,
                        o_norm,
                        o_proj,
                    })
                }
                BlockLayerRoute::LightningAttention { .. } => {
                    let pfx = format!("{lp}.self_attn");
                    let qkv_proj = shards.upload_block_weight(&nv, &format!("{pfx}.qkv_proj"), &mut owned, &mut vram)?;
                    let output_gate = shards.upload_block_weight(&nv, &format!("{pfx}.output_gate"), &mut owned, &mut vram)?;
                    let norm_w = shards.upload_bf16(&nv, &format!("{pfx}.norm.weight"), &mut owned, &mut vram)?;
                    let out_proj = shards.upload_block_weight(&nv, &format!("{pfx}.out_proj"), &mut owned, &mut vram)?;
                    let ratios = cfg.minimax_alibi_ratios(l);
                    let d_ratio_f32 = nv.drv.upload(&ratios)?;
                    owned.push(d_ratio_f32);
                    vram += ratios.len() * 4;
                    GpuMixerWeights::Lightning(GpuLightningWeights {
                        qkv_proj,
                        output_gate,
                        norm_w,
                        out_proj,
                        d_ratio_f32,
                    })
                }
                BlockLayerRoute::Mamba2 { .. } => {
                    let pfx = if shards.has(&format!("{lp}.mixer.in_proj.weight")) {
                        format!("{lp}.mixer")
                    } else {
                        format!("{lp}.mamba")
                    };
                    let in_proj = shards.upload_block_weight(&nv, &format!("{pfx}.in_proj"), &mut owned, &mut vram)?;
                    let conv_w_f32 = shards.upload_f32(&nv, &format!("{pfx}.conv1d.weight"), &mut owned, &mut vram)?;
                    let conv_b_f32 = if shards.has(&format!("{pfx}.conv1d.bias")) {
                        shards.upload_f32(&nv, &format!("{pfx}.conv1d.bias"), &mut owned, &mut vram)?
                    } else {
                        0
                    };
                    let a_log_f32 = shards.upload_f32(&nv, &format!("{pfx}.A_log"), &mut owned, &mut vram)?;
                    let dt_bias_f32 = shards.upload_f32(&nv, &format!("{pfx}.dt_bias"), &mut owned, &mut vram)?;
                    let d_skip_f32 = shards.upload_f32(&nv, &format!("{pfx}.D"), &mut owned, &mut vram)?;
                    let norm_w_f32 = shards.upload_f32(&nv, &format!("{pfx}.norm.weight"), &mut owned, &mut vram)?;
                    let out_proj = shards.upload_block_weight(&nv, &format!("{pfx}.out_proj"), &mut owned, &mut vram)?;
                    GpuMixerWeights::Mamba2(b6_mamba2::GpuMamba2Weights {
                        in_proj,
                        conv_w_f32,
                        conv_b_f32,
                        a_log_f32,
                        dt_bias_f32,
                        d_skip_f32,
                        norm_w_f32,
                        out_proj,
                    })
                }
            };
            let ffn = match node.ffn {
                LayerFfnKind::None => GpuFfnWeights::None,
                LayerFfnKind::DenseSwiGlu { .. }
                | LayerFfnKind::DenseGeGlu { .. }
                | LayerFfnKind::DenseSiTuGlu { .. } => {
                    let gate_proj = shards.upload_block_weight(&nv, &format!("{lp_ffn}.mlp.gate_proj"), &mut owned, &mut vram)?;
                    let up_proj = shards.upload_block_weight(&nv, &format!("{lp_ffn}.mlp.up_proj"), &mut owned, &mut vram)?;
                    let down_proj = shards.upload_block_weight(&nv, &format!("{lp_ffn}.mlp.down_proj"), &mut owned, &mut vram)?;
                    GpuFfnWeights::Dense(GpuDenseFfnWeights {
                        gate_proj,
                        up_proj: Some(up_proj),
                        down_proj,
                    })
                }
                LayerFfnKind::DenseClampedRelu2 { .. } => {
                    let ffn_pfx = [
                        format!("{lp_ffn}.ffn.ffn"),
                        format!("{lp_ffn}.feed_forward"),
                        format!("{lp_ffn}.mlp"),
                    ]
                    .into_iter()
                    .find(|p| shards.has(&format!("{p}.w1.weight")))
                    .ok_or_else(|| {
                        BackendError::Shape(format!(
                            "BlockEngine DenseClampedRelu2 missing w1.weight under '{lp_ffn}'"
                        ))
                    })?;
                    let w1 = shards.upload_block_weight(&nv, &format!("{ffn_pfx}.w1"), &mut owned, &mut vram)?;
                    let w2 = shards.upload_block_weight(&nv, &format!("{ffn_pfx}.w2"), &mut owned, &mut vram)?;
                    GpuFfnWeights::Dense(GpuDenseFfnWeights {
                        gate_proj: w1,
                        up_proj: None,
                        down_proj: w2,
                    })
                }
                LayerFfnKind::DenseRelu2 { .. } => {
                    let ffn_pfx = [
                        format!("{lp_ffn}.mixer"),
                        format!("{lp_ffn}.mlp"),
                        format!("{lp_ffn}.feed_forward"),
                    ]
                    .into_iter()
                    .find(|p| shards.has(&format!("{p}.up_proj.weight")))
                    .ok_or_else(|| {
                        BackendError::Shape(format!(
                            "BlockEngine DenseRelu2 missing up_proj.weight under '{lp_ffn}'"
                        ))
                    })?;
                    let up = shards.upload_block_weight(&nv, &format!("{ffn_pfx}.up_proj"), &mut owned, &mut vram)?;
                    let down = shards.upload_block_weight(&nv, &format!("{ffn_pfx}.down_proj"), &mut owned, &mut vram)?;
                    GpuFfnWeights::Dense(GpuDenseFfnWeights {
                        gate_proj: up,
                        up_proj: None,
                        down_proj: down,
                    })
                }
                LayerFfnKind::RoutedMoe { .. } => {
                    let moe_w = shards.upload_moe_ffn(&nv, &lp_ffn, &cfg, &mut owned, &mut vram)?;
                    GpuFfnWeights::Moe(moe_w)
                }
            };
            let ple = if cfg.has_ple() {
                let input_gate = shards.upload_block_weight(&nv, &format!("{lp}.per_layer_input_gate"), &mut owned, &mut vram)?;
                let projection = shards.upload_block_weight(&nv, &format!("{lp}.per_layer_projection"), &mut owned, &mut vram)?;
                let pn_name = format!("{lp}.post_per_layer_input_norm.weight");
                let post_norm = if shards.has(&pn_name) {
                    shards.upload_bf16(&nv, &pn_name, &mut owned, &mut vram)?
                } else {
                    0
                };
                Some(GpuPleLayerWeights {
                    input_gate,
                    projection,
                    post_norm,
                })
            } else {
                None
            };
            let wide_res = if cfg.has_wide_residual() {
                let mf = cfg.wide_residual_max_forget;
                let upload_wr = |meg_name: String,
                                 leg_name: String,
                                 kind: &str,
                                 def_val: f32,
                                 owned: &mut Vec<CuDevicePtr>,
                                 vram: &mut usize|
                 -> Result<CuDevicePtr, BackendError> {
                    if shards.has(&meg_name) {
                        shards.upload_wide_res_logit_vec(&nv, &meg_name, kind, mf, owned, vram)
                    } else if shards.has(&leg_name) {
                        shards.upload_f32(&nv, &leg_name, owned, vram)
                    } else {
                        let mut v = vec![0.0f32; cfg.num_residuals];
                        v[0] = def_val;
                        let p = nv.drv.upload(&v)?;
                        owned.push(p);
                        *vram += v.len() * 4;
                        Ok(p)
                    }
                };
                let mixer_read = upload_wr(
                    format!("{lp}.attention_connection.reader.read_logit"),
                    format!("{lp}.wide_res.mixer_read"),
                    "read",
                    1.0,
                    &mut owned,
                    &mut vram,
                )?;
                let mixer_retain = upload_wr(
                    format!("{lp}.attention_connection.writer.discount.retention_logit"),
                    format!("{lp}.wide_res.mixer_retain"),
                    "retain",
                    1.0,
                    &mut owned,
                    &mut vram,
                )?;
                let mixer_write = upload_wr(
                    format!("{lp}.attention_connection.writer.write_logit"),
                    format!("{lp}.wide_res.mixer_write"),
                    "write",
                    1.0,
                    &mut owned,
                    &mut vram,
                )?;
                let ffn_read = upload_wr(
                    format!("{lp_ffn}.ffn_connection.reader.read_logit"),
                    format!("{lp_ffn}.wide_res.ffn_read"),
                    "read",
                    1.0,
                    &mut owned,
                    &mut vram,
                )?;
                let ffn_retain = upload_wr(
                    format!("{lp_ffn}.ffn_connection.writer.discount.retention_logit"),
                    format!("{lp_ffn}.wide_res.ffn_retain"),
                    "retain",
                    1.0,
                    &mut owned,
                    &mut vram,
                )?;
                let ffn_write = upload_wr(
                    format!("{lp_ffn}.ffn_connection.writer.write_logit"),
                    format!("{lp_ffn}.wide_res.ffn_write"),
                    "write",
                    1.0,
                    &mut owned,
                    &mut vram,
                )?;
                let sc_name = format!("{lp_ffn}.shortcut_moe_reader.read_logit");
                let shortcut_read = if shards.has(&sc_name) {
                    shards.upload_wide_res_logit_vec(&nv, &sc_name, "read", mf, &mut owned, &mut vram)?
                } else {
                    0
                };
                Some(GpuWideResWeights {
                    mixer_read,
                    mixer_retain,
                    mixer_write,
                    ffn_read,
                    ffn_retain,
                    ffn_write,
                    shortcut_read,
                })
            } else {
                None
            };
            let ls_name = format!("{lp}.layer_scalar");
            let layer_scalar = if shards.has(&ls_name) {
                shards.read_f32_scalar(&ls_name)?
            } else {
                1.0f32
            };
            layers.push(GpuLayerWeights {
                attn_norm,
                post_attn_norm,
                mlp_norm,
                post_ffn_norm,
                shortcut_norm,
                mixer,
                ffn,
                ple,
                wide_res,
                ergo: None,
                layer_scalar,
            });
        }

        // RoPE cos/sin tables [max_seq, half_rot] (+ separate global table for B3 dual local/global RoPE)
        let (h_cos, h_sin, rope_local_half, mla_softmax_scale) = if plan.num_mla_layers > 0 {
            let (mut c, mut s, sc) = cfg.compute_mla_rope_cos_sin_and_scale(max_seq)?;
            if cfg.mla_use_nope {
                c.fill(1.0);
                s.fill(0.0);
            }
            (c, s, (cfg.qk_rope_head_dim / 2).max(1) as u32, sc)
        } else {
            let (c, s, hr) = cfg.compute_layer_rope_tables(false, max_seq)?;
            (c, s, hr as u32, 0.0f32)
        };
        let d_rope_cos = nv.drv.upload(&h_cos)?;
        let d_rope_sin = nv.drv.upload(&h_sin)?;
        owned.extend_from_slice(&[d_rope_cos, d_rope_sin]);
        vram += (h_cos.len() + h_sin.len()) * 4;
        let (d_rope_cos_global, d_rope_sin_global, rope_global_half) =
            if plan.num_mla_layers == 0 && cfg.has_dual_rope() {
                let (gc, gs, ghr) = cfg.compute_layer_rope_tables(true, max_seq)?;
                let dgc = nv.drv.upload(&gc)?;
                let dgs = nv.drv.upload(&gs)?;
                owned.extend_from_slice(&[dgc, dgs]);
                vram += (gc.len() + gs.len()) * 4;
                (dgc, dgs, ghr as u32)
            } else {
                (d_rope_cos, d_rope_sin, rope_local_half)
            };
        let (d_idx_rope_cos, d_idx_rope_sin, idx_rope_dim) = if plan.has_sparse_gqa {
            let hd_g = cfg.global_head_dim;
            let d_rope_idx = cfg.index_head_dim.min(hd_g);
            let rot_full = ((((hd_g as f64) * cfg.partial_rotary_factor) as usize) & !1)
                .max(2)
                .min(hd_g);
            let (inv_freq, cos_sin_scale) =
                cfg.compute_rope_inv_freq_for_dim_ex(rot_full, hd_g, cfg.rope_theta, &cfg.rope_type)?;
            let idx_half = (d_rope_idx / 2).min(inv_freq.len()).max(1);
            let mut hc = vec![0.0f32; max_seq * idx_half];
            let mut hs = vec![0.0f32; max_seq * idx_half];
            for p in 0..max_seq {
                for i in 0..idx_half {
                    let ang = (p as f64) * inv_freq[i];
                    hc[p * idx_half + i] = (ang.cos() * cos_sin_scale) as f32;
                    hs[p * idx_half + i] = (ang.sin() * cos_sin_scale) as f32;
                }
            }
            let dic = nv.drv.upload(&hc)?;
            let dis = nv.drv.upload(&hs)?;
            owned.extend_from_slice(&[dic, dis]);
            vram += (hc.len() + hs.len()) * 4;
            (dic, dis, (idx_half * 2) as u32)
        } else {
            (0, 0, 0)
        };

        let mut alloc_f32 = |n: usize| -> Result<CuDevicePtr, BackendError> {
            let bytes = n.max(1) * 4;
            let p = nv.drv.alloc(bytes)?;
            owned.push(p);
            vram += bytes;
            Ok(p)
        };
        let chunk = if plan.num_mla_layers > 0 {
            let bytes_per_tok = cfg.num_attention_heads * 16 * cfg.kv_lora_rank * 4;
            let capped = ((256 * 1024 * 1024) / bytes_per_tok.max(1)) & !63;
            capped.clamp(64, DEFAULT_PREFILL_CHUNK)
        } else if cfg.uses_b3_gqa() {
            let bytes_per_tok = cfg.num_attention_heads * 16 * cfg.max_head_dim() * 4;
            let capped = ((256 * 1024 * 1024) / bytes_per_tok.max(1)) & !63;
            capped.clamp(64, DEFAULT_PREFILL_CHUNK)
        } else {
            DEFAULT_PREFILL_CHUNK
        };
        let h = cfg.hidden_size;
        let q_dim = cfg.max_q_dim();
        let kv_dim = cfg.max_kv_dim();
        let mla_v_dim = cfg.num_attention_heads * cfg.v_head_dim;
        let max_dense_inter = if cfg.use_double_wide_mlp && cfg.num_kv_shared_layers > 0 {
            cfg.intermediate_size * 2
        } else {
            cfg.intermediate_size
        };
        let inter = max_dense_inter
            .max(cfg.moe_intermediate_size)
            .max(cfg.shared_expert_intermediate_size);

        let d_h = alloc_f32(chunk * h)?;
        let d_h_wide = if cfg.has_wide_residual() {
            alloc_f32(chunk * cfg.num_residuals * h)?
        } else {
            0
        };
        let d_h_pre_shortcut = if cfg.shortcut_moe_pos1 {
            alloc_f32(chunk * h)?
        } else {
            0
        };
        let d_xn = alloc_f32(chunk * h)?;
        let d_blk_out = alloc_f32(chunk * h)?;
        let d_g4_dense_out = alloc_f32(if cfg.enable_moe_block { chunk * h } else { 1 })?;
        let (d_ple_tok, d_ple_proj, d_ple_in, d_ple_gate, d_ple_mid) = if cfg.has_ple() {
            let tot_ple = cfg.num_hidden_layers * cfg.hidden_size_per_layer_input;
            (
                alloc_f32(chunk * tot_ple)?,
                alloc_f32(chunk * tot_ple)?,
                alloc_f32(chunk * tot_ple)?,
                alloc_f32(chunk * cfg.hidden_size_per_layer_input)?,
                alloc_f32(chunk * cfg.hidden_size_per_layer_input)?,
            )
        } else {
            (0, 0, 0, 0, 0)
        };
        let is_gqa = plan.num_attn_layers > 0 && plan.num_mla_layers == 0;
        let d_q_in = alloc_f32(if is_gqa { chunk * q_dim } else { 1 })?;
        let d_k_in = alloc_f32(if is_gqa { chunk * kv_dim } else { 1 })?;
        let d_v_in = alloc_f32(if is_gqa { chunk * kv_dim } else { 1 })?;
        let d_q_out = alloc_f32(if is_gqa { chunk * q_dim } else { 1 })?;
        let d_attn_out = alloc_f32(chunk * q_dim.max(cfg.gdn_v_dim()).max(cfg.mamba2_d_inner()).max(mla_v_dim))?;
        let d_attn_gate = alloc_f32(if any_attn_gate { chunk * q_dim } else { 1 })?;
        let use_b3_gqa = is_gqa && cfg.uses_b3_gqa();
        let use_splitkv128 = is_gqa && !use_b3_gqa && cfg.head_dim == 128;
        let part_hd = if use_b3_gqa {
            cfg.max_head_dim()
        } else if use_splitkv128 {
            128
        } else {
            0
        };
        let d_gqa_part_ml = alloc_f32(if part_hd > 0 { chunk * cfg.num_attention_heads * 16 * 2 } else { 1 })?;
        let d_gqa_part_o = alloc_f32(if part_hd > 0 { chunk * cfg.num_attention_heads * 16 * part_hd } else { 1 })?;
        let (d_ergo_qkv, d_ergo_mid, d_ergo_exp_out) = if cfg.ergo_naming {
            let tk = cfg.num_experts_per_tok.max(1);
            let m_inter = cfg.moe_intermediate_size.max(1);
            (
                alloc_f32(chunk * (q_dim + 2 * kv_dim))?,
                alloc_f32(chunk * tk * m_inter)?,
                alloc_f32(chunk * tk * h)?,
            )
        } else {
            (0, 0, 0)
        };
        let (
            d_mla_qa,
            d_mla_qa_norm,
            d_mla_q_full,
            d_mla_kv_a,
            d_mla_q_lat,
            d_mla_part_ml,
            d_mla_part_o,
            d_mla_o_lat,
        ) = if plan.num_mla_layers > 0 {
            let nq = cfg.num_attention_heads;
            let q_hd = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
            let lat_d = cfg.mla_latent_dim();
            let qa = if cfg.q_lora_rank > 0 { alloc_f32(chunk * cfg.q_lora_rank)? } else { 0 };
            let qan = if cfg.q_lora_rank > 0 { alloc_f32(chunk * cfg.q_lora_rank)? } else { 0 };
            let qf = alloc_f32(chunk * nq * q_hd)?;
            let kva = alloc_f32(chunk * lat_d)?;
            let ql = alloc_f32(chunk * nq * lat_d)?;
            let pml = alloc_f32(chunk * nq * 16 * 2)?;
            let po = alloc_f32(chunk * nq * 16 * cfg.kv_lora_rank)?;
            let ol = alloc_f32(chunk * nq * cfg.kv_lora_rank)?;
            (qa, qan, qf, kva, ql, pml, po, ol)
        } else {
            (0, 0, 0, 0, 0, 0, 0, 0)
        };
        let (d_dsa_q, d_dsa_k, d_dsa_w, d_dsa_scores, d_dsa_idx, d_idx_qin) =
            if plan.has_dsa || plan.has_sparse_gqa {
                let iq = if plan.has_sparse_gqa { alloc_f32(chunk * h)? } else { 0 };
                (
                    alloc_f32(chunk * cfg.index_n_heads * cfg.index_head_dim)?,
                    alloc_f32(chunk * cfg.index_head_dim)?,
                    alloc_f32(chunk * cfg.index_n_heads)?,
                    alloc_f32(chunk * max_seq)?,
                    alloc_f32(chunk * cfg.index_topk)?,
                    iq,
                )
            } else {
                (0, 0, 0, 0, 0, 0)
            };
        let d_gdn_qkv = alloc_f32(chunk * cfg.linear_qkv_dim().max(cfg.mamba2_proj_size()).max(1))?;
        let d_gdn_conv = alloc_f32(chunk * cfg.linear_qkv_dim().max(cfg.mamba2_conv_dim()).max(1))?;
        let d_gdn_z = alloc_f32(chunk * cfg.gdn_v_dim().max(mla_v_dim).max(1))?;
        let d_gdn_a = alloc_f32(chunk * cfg.linear_num_value_heads.max(1))?;
        let d_gdn_b = alloc_f32(chunk * (cfg.linear_num_value_heads * cfg.gdp_num_householder().max(1)).max(1))?;
        let d_gdn_tmp = alloc_f32(chunk * cfg.gdn_v_dim().max(cfg.mamba2_d_inner()).max(1))?;
        let (d_kda_fa, d_kda_fb) = if plan.num_kda_layers > 0 {
            let fa_d = cfg.linear_key_head_dim.max(cfg.linear_value_head_dim).max(1);
            let fb_d = (cfg.linear_num_value_heads * cfg.linear_key_head_dim).max(1);
            (alloc_f32(chunk * fa_d)?, alloc_f32(chunk * fb_d)?)
        } else {
            (0, 0)
        };
        let num_plain_gdn = plan
            .num_linear_layers
            .saturating_sub(plan.num_gdp_layers + plan.num_kda_layers + plan.num_lightning_layers + plan.num_mamba2_layers);
        let (d_wy_scratch, d_wy_decay) = if num_plain_gdn > 0 {
            let wy_chunks = chunk.div_ceil(64).max(1);
            let p_sc = alloc_f32(wy_chunks * cfg.linear_num_value_heads.max(1) * (73728 / 4))?;
            let p_dc = alloc_f32(wy_chunks * cfg.linear_num_value_heads.max(1))?;
            (p_sc, p_dc)
        } else {
            (0, 0)
        };
        let d_mlp_gate = alloc_f32(chunk * inter)?;
        let d_mlp_up = alloc_f32(chunk * inter)?;
        let d_mlp_mid = alloc_f32(chunk * inter)?;
        let (
            d_moe_logits,
            d_moe_eids,
            d_moe_ewts,
            d_moe_pairs,
            d_moe_bwts,
            d_moe_cnt,
            d_moe_act,
            d_moe_tmp,
            d_moe_lat_in,
            d_moe_lat_out,
            d_moe_lat_norm,
            d_shared_out,
            d_shared_gate,
        ) = if cfg.num_experts > 0 {
            let ne = cfg.num_experts;
            let tk = cfg.num_experts_per_tok.max(1);
            let m_inter = cfg.moe_intermediate_size.max(1);
            let ml = alloc_f32(chunk * ne)?;
            let me = alloc_f32(chunk * tk)?;
            let mw = alloc_f32(chunk * tk)?;
            let mp = alloc_f32(ne * chunk)?;
            let mb = alloc_f32(ne * chunk)?;
            let mc = alloc_f32(2 * ne)?;
            let ma = alloc_f32(chunk * tk * m_inter)?;
            let mt = alloc_f32(chunk * tk * h.max(cfg.moe_latent_size))?;
            let (li, lo, ln) = if cfg.moe_latent_size > 0 {
                (
                    alloc_f32(chunk * cfg.moe_latent_size)?,
                    alloc_f32(chunk * cfg.moe_latent_size)?,
                    alloc_f32(chunk * cfg.moe_latent_size)?,
                )
            } else {
                (0, 0, 0)
            };
            let (so, sg) = if cfg.shared_expert_intermediate_size > 0 {
                (alloc_f32(chunk * h)?, alloc_f32(chunk)?)
            } else {
                (0, 0)
            };
            (ml, me, mw, mp, mb, mc, ma, mt, li, lo, ln, so, sg)
        } else {
            (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        };
        let d_logits = alloc_f32(BLOCK_MAX_BATCH * cfg.padded_vocab_size)?;
        let d_am_vals = alloc_f32(BLOCK_MAX_BATCH * 64)?;
        let d_am_idxs = alloc_f32(BLOCK_MAX_BATCH * 64)?;
        let x_bf16_max_elems = chunk * inter.max(h).max(q_dim).max(mla_v_dim).max(cfg.q_lora_rank);
        let d_x_bf16 = nv.drv.alloc(x_bf16_max_elems.max(1) * 2)?;
        owned.push(d_x_bf16);
        vram += x_bf16_max_elems.max(1) * 2;

        let init_b = std::env::var("HIVE_BLOCK_MAX_BATCH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(8)
            .clamp(1, BLOCK_MAX_BATCH);
        let (batch_table, bt_bytes) = BatchGraphTable::alloc(&nv, init_b, stream)?;
        vram += bt_bytes;
        let paged_kv = if plan.num_attn_layers > 0 {
            let (free_vram, _) = nv.drv.mem_get_info().unwrap_or((4 * 1024 * 1024 * 1024, 0));
            let kv_frac = std::env::var("HIVE_KV_BUDGET_FRAC")
                .ok()
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(if free_vram >= 16 * 1024 * 1024 * 1024 { 0.72 } else { 0.50 })
                .clamp(0.10, 0.85);
            let target_kv = (((free_vram as f64) * kv_frac) as usize).max(64 * 1024 * 1024);
            let (pool, kv_bytes) = if plan.num_mla_layers > 0 {
                PagedKvPool::alloc_latent(
                    &nv,
                    init_b,
                    max_seq,
                    plan.num_mla_layers,
                    cfg.num_attention_heads,
                    cfg.mla_latent_dim(),
                    if plan.has_dsa { cfg.index_head_dim } else { 0 },
                    target_kv,
                    stream,
                )?
            } else if plan.has_hetero_kv {
                PagedKvPool::alloc_hetero(
                    &nv,
                    init_b,
                    max_seq,
                    cfg.num_attention_heads,
                    &plan.kv_pool_specs,
                    target_kv,
                    stream,
                )?
            } else {
                PagedKvPool::alloc(
                    &nv,
                    init_b,
                    max_seq,
                    plan.num_attn_layers,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    target_kv,
                    stream,
                )?
            };
            vram += kv_bytes;
            Some(pool)
        } else {
            None
        };
        let (idx_k_pools, idx_k_blk_bytes) = if plan.has_sparse_gqa {
            if let Some(ref kv) = paged_kv {
                let blk_b = KV_BLOCK_TOKENS * cfg.index_head_dim * 2;
                let pool_b = kv.num_phys_blocks * blk_b;
                let mut pools = Vec::with_capacity(plan.num_attn_layers);
                for _ in 0..plan.num_attn_layers {
                    let p = nv.drv.alloc(pool_b)?;
                    nv.drv.memset_zero_async(p, pool_b, stream)?;
                    owned.push(p);
                    vram += pool_b;
                    pools.push(p);
                }
                (pools, blk_b)
            } else {
                (Vec::new(), 0)
            }
        } else {
            (Vec::new(), 0)
        };
        let mut conv_states = Vec::with_capacity(plan.num_linear_layers);
        let mut gdn_states = Vec::with_capacity(plan.num_linear_layers);
        for _ in 0..plan.num_linear_layers {
            let cs = if plan.conv_state_bytes_per_layer > 0 {
                let p = nv.drv.alloc(init_b * plan.conv_state_bytes_per_layer)?;
                nv.drv.memset_zero_async(p, init_b * plan.conv_state_bytes_per_layer, stream)?;
                owned.push(p);
                vram += init_b * plan.conv_state_bytes_per_layer;
                p
            } else {
                0
            };
            let gs = nv.drv.alloc(init_b * plan.gdn_state_bytes_per_layer)?;
            nv.drv.memset_zero_async(gs, init_b * plan.gdn_state_bytes_per_layer, stream)?;
            owned.push(gs);
            vram += init_b * plan.gdn_state_bytes_per_layer;
            conv_states.push(cs);
            gdn_states.push(gs);
        }

        let loop_glm = if cfg.is_glm_loop {
            Some(b6_loop_glm::GpuGlmLoopState::load(
                &shards, &nv, &cfg, root_pfx, chunk, &mut owned, &mut vram,
            )?)
        } else {
            None
        };
        let attn_res = if cfg.attn_res_block_size > 0 {
            Some(b6_kimi::GpuAttnResState::load(
                &shards,
                &nv,
                &cfg,
                &spec.tensors.layer_prefix_fmt,
                root_pfx,
                chunk,
                &mut owned,
                &mut vram,
            )?)
        } else {
            None
        };

        let sampler = GpuLogitsSampler::alloc(&nv, BLOCK_MAX_BATCH)?;
        let use_graphs = std::env::var("COCOON_NO_CUDA_GRAPHS").ok().as_deref() != Some("1")
            && std::env::var("COCOON_NO_GRAPH").ok().as_deref() != Some("1");
        nv.drv.sync_stream(stream)?;

        Ok(Self {
            nv,
            cfg,
            spec,
            plan,
            prefill_chunk: chunk,
            vram_allocated_bytes: vram,
            max_seq,
            stream,
            owned_ptrs: owned,
            d_embed_bf16,
            d_ones_bf16,
            d_final_wide_read,
            d_final_norm,
            d_final_norm_f32,
            d_lm_head_bf16,
            lm_head_quant,
            d_ple_embed_bf16,
            ple_model_proj,
            d_ple_proj_norm,
            layers,
            loop_glm,
            attn_res,
            d_rope_cos,
            d_rope_sin,
            rope_local_half,
            d_rope_cos_global,
            d_rope_sin_global,
            rope_global_half,
            d_idx_rope_cos,
            d_idx_rope_sin,
            idx_rope_dim,
            mla_softmax_scale,
            d_h,
            d_h_wide,
            d_h_pre_shortcut,
            d_xn,
            d_x_bf16,
            x_bf16_max_elems,
            d_blk_out,
            d_g4_dense_out,
            d_ple_tok,
            d_ple_proj,
            d_ple_in,
            d_ple_gate,
            d_ple_mid,
            d_q_in,
            d_k_in,
            d_v_in,
            d_q_out,
            d_attn_out,
            d_attn_gate,
            d_gqa_part_ml,
            d_gqa_part_o,
            d_ergo_qkv,
            d_ergo_mid,
            d_ergo_exp_out,
            d_mla_qa,
            d_mla_qa_norm,
            d_mla_q_full,
            d_mla_kv_a,
            d_mla_q_lat,
            d_mla_part_ml,
            d_mla_part_o,
            d_mla_o_lat,
            d_dsa_q,
            d_dsa_k,
            d_dsa_w,
            d_dsa_scores,
            d_dsa_idx,
            d_idx_qin,
            d_gdn_qkv,
            d_gdn_conv,
            d_gdn_z,
            d_gdn_a,
            d_gdn_b,
            d_gdn_tmp,
            d_kda_fa,
            d_kda_fb,
            d_wy_scratch,
            d_wy_decay,
            d_mlp_gate,
            d_mlp_up,
            d_mlp_mid,
            d_moe_logits,
            d_moe_eids,
            d_moe_ewts,
            d_moe_pairs,
            d_moe_bwts,
            d_moe_cnt,
            d_moe_act,
            d_moe_tmp,
            d_moe_lat_in,
            d_moe_lat_out,
            d_moe_lat_norm,
            d_shared_out,
            d_shared_gate,
            d_logits,
            d_am_vals,
            d_am_idxs,
            batch_table,
            paged_kv,
            idx_k_pools,
            idx_k_blk_bytes,
            conv_states,
            gdn_states,
            slot_used: vec![false; init_b],
            slot_tokens: vec![Vec::new(); init_b],
            sampler,
            use_graphs,
        })
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub fn max_batch(&self) -> usize {
        self.batch_table.max_batch
    }

    pub fn numeric_profile(&self) -> NumericProfile {
        let caps = self.nv.capabilities();
        let (maj, min) = caps.compute_capability;
        let attested = self.nv.profile_mode == ProfileMode::Attested;
        let qtag = match self.plan.quant {
            QuantScheme::Bf16 => "bf16",
            QuantScheme::Fp8Block128 => "fp8_b128",
            QuantScheme::NvFp4Group16 => "nvfp4_g16",
            QuantScheme::MxFp4 => "mxfp4",
            QuantScheme::MxFp8 => "mxfp8",
            _ => "block",
        };
        NumericProfile {
            profile_name: self.nv.profile_mode.as_str().into(),
            architecture: format!("block_engine_{}", self.cfg.model_type),
            kernel_family_dense: format!("blocks_dense_{qtag}"),
            kernel_family_moe: if self.cfg.num_experts > 0 {
                if self.cfg.enable_moe_block {
                    format!("blocks_gemma4_parallel_moe_{qtag}")
                } else if self.cfg.moe_is_two_matrix_relu2 {
                    format!("blocks_moe_relu2_zero_skip_{qtag}")
                } else if self.cfg.moe_scoring == BlockMoeScoring::Sigmoid {
                    format!("blocks_moe_grouped_sigmoid_{qtag}")
                } else {
                    format!("blocks_moe_{qtag}")
                }
            } else {
                "none".into()
            },
            kernel_family_attn: if self.plan.num_mla_layers > 0 {
                if self.plan.has_dsa {
                    "block_mla_dsa_paged_bf16".into()
                } else {
                    "block_mla_paged_bf16".into()
                }
            } else if self.plan.num_attn_layers > 0 {
                if self.plan.has_sparse_gqa {
                    "block_gqa_sparse_hd512_paged_bf16".into()
                } else if self.cfg.uses_b3_gqa() {
                    "block_gqa_hd512_paged_bf16".into()
                } else {
                    "block_gqa_paged_bf16".into()
                }
            } else {
                "none".into()
            },
            kernel_family_gdn: if self.plan.num_mamba2_layers > 0 {
                "mamba2_ssm_f32".into()
            } else if self.plan.num_kda_layers > 0 {
                "kda_channel_decay_f32".into()
            } else if self.plan.num_lightning_layers > 0 {
                "lightning_alibi_f32".into()
            } else if self.plan.num_gdp_layers > 0 {
                "gdp_householder_f32".into()
            } else if self.plan.num_linear_layers > 0 {
                "gdn_chunk64_wy".into()
            } else {
                "none".into()
            },
            kernel_selection: if attested { "phase" } else { "m_threshold" }.into(),
            dense_dtype: qtag.into(),
            drafter_id: "none".into(),
            drafter_weights_sha256: String::new(),
            drafter_max_block: 0,
            activation_precision: format!("BlockEngine/{qtag}/ModelSpec"),
            gdn_algorithm: if self.plan.num_mamba2_layers > 0 {
                "mamba2_ssm_f32".into()
            } else if self.plan.num_kda_layers > 0 {
                "kda_recurrent_f32".into()
            } else if self.plan.num_lightning_layers > 0 {
                "lightning_recurrent_f32".into()
            } else if self.plan.num_gdp_layers > 0 {
                format!("gdp_h{}_fixed", self.cfg.gdp_num_householder().max(1))
            } else if self.plan.num_linear_layers > 0 {
                "wy64_fixed".into()
            } else {
                "none".into()
            },
            gdn_chunk_size: if self.plan.num_mamba2_layers > 0
                || self.plan.num_gdp_layers > 0
                || self.plan.num_kda_layers > 0
                || self.plan.num_lightning_layers > 0
            {
                1
            } else if self.plan.num_linear_layers > 0 {
                64
            } else {
                0
            },
            gdn_state_dtype: if self.plan.num_linear_layers > 0 {
                "f32".into()
            } else {
                "none".into()
            },
            split_k_rule: "fixed".into(),
            kv_splits: if self.plan.num_mla_layers > 0 || self.cfg.uses_b3_gqa() {
                16
            } else {
                PAGED_KV_NUM_SPLITS
            },
            prefill_chunk: self.prefill_chunk,
            prefill_segmentation: "canonical_64".into(),
            runtime_m_branching: !attested,
            mtp_depth: 0,
            sampler_variant: "gpu_lse_splitmix64_exact".into(),
            kv_dtype: if self.plan.num_mla_layers > 0 {
                "bf16_latent_paged_64".into()
            } else {
                "bf16_paged_64".into()
            },
            indexer_dtype: if self.plan.has_dsa || self.plan.has_sparse_gqa {
                "dsa_bf16_topk".into()
            } else {
                "none".into()
            },
            pdl_enabled: self.nv.drv.pdl_enabled(),
            gpu_name: caps.name.clone(),
            gpu_arch: format!("sm_{maj}{min}"),
            cuda_driver_api: caps.cuda_driver_api.clone(),
            nvidia_driver_version: caps.driver_version.clone(),
            ptx_module_hashes: self.nv.ptx_module_hashes.clone(),
            active_env_overrides: std::collections::BTreeMap::new(),
            build_dirty: false,
            manifest_verified: false,
            manifest_sha256: String::new(),
        }
    }

    pub fn batch_prepare_with_cap(&mut self, req_max_batch: usize) -> Result<usize, BackendError> {
        let cap = if req_max_batch == 0 {
            self.batch_table.max_batch
        } else {
            self.batch_table.max_batch.min(req_max_batch)
        };
        Ok(cap.max(1))
    }

    pub fn batch_alloc_slot(&mut self) -> Option<usize> {
        for (i, u) in self.slot_used.iter_mut().enumerate() {
            if !*u {
                *u = true;
                return Some(i);
            }
        }
        None
    }

    pub fn batch_free_slot(&mut self, sid: usize) {
        if sid < self.slot_used.len() {
            self.slot_used[sid] = false;
            let _ = self.batch_reset_slot(sid);
        }
    }

    pub fn batch_reset_slot(&mut self, sid: usize) -> Result<(), BackendError> {
        if sid >= self.batch_table.max_batch {
            return Err(BackendError::Shape(format!("BlockEngine invalid slot {sid}")));
        }
        self.batch_table.slot_pos[sid] = 0;
        self.slot_tokens[sid].clear();
        if let Some(ref mut kv) = self.paged_kv {
            kv.free_slot(sid);
        }
        let s = sid as u64;
        let cs = self.plan.conv_state_bytes_per_layer;
        let gs = self.plan.gdn_state_bytes_per_layer;
        if cs > 0 {
            for &p in &self.conv_states {
                if p != 0 {
                    self.nv.drv.memset_zero_async(p + s * cs as u64, cs, self.stream)?;
                }
            }
        }
        for &p in &self.gdn_states {
            self.nv.drv.memset_zero_async(p + s * gs as u64, gs, self.stream)?;
        }
        Ok(())
    }

    pub fn reset_state(&mut self) -> Result<(), BackendError> {
        self.batch_reset_slot(0)?;
        self.nv.drv.sync_stream(self.stream)
    }

    pub fn kv_pool_stats(&self) -> (usize, usize, usize, usize) {
        if let Some(ref kv) = self.paged_kv {
            kv.stats_full()
        } else {
            (0, 0, 0, 0)
        }
    }

    pub fn supports_prefix_cache(&self) -> bool {
        self.plan.num_linear_layers == 0 && self.paged_kv.is_some()
    }

    pub fn batch_try_restore_prefix(
        &mut self,
        sid: usize,
        prompt_tokens: &[u32],
    ) -> Result<usize, BackendError> {
        if !self.supports_prefix_cache() || sid >= self.batch_table.max_batch {
            return Ok(0);
        }
        self.slot_tokens[sid].clear();
        self.batch_table.slot_pos[sid] = 0;
        let matched = if let Some(ref mut kv) = self.paged_kv {
            kv.try_restore_prefix(&self.nv, sid, prompt_tokens, self.stream)?
        } else {
            0
        };
        if matched > 0 {
            self.slot_tokens[sid].extend_from_slice(&prompt_tokens[..matched]);
            self.batch_table.slot_pos[sid] = matched;
        }
        Ok(matched)
    }

    pub fn batch_snapshot_prefix(
        &mut self,
        sid: usize,
        prefix_tokens: &[u32],
    ) -> Result<bool, BackendError> {
        if !self.supports_prefix_cache() || sid >= self.batch_table.max_batch {
            return Ok(false);
        }
        if let Some(ref mut kv) = self.paged_kv {
            let added = kv.register_prefix_blocks(sid, prefix_tokens);
            return Ok(added > 0);
        }
        Ok(false)
    }

    pub fn reset_prefix_cache(&mut self) -> (usize, usize) {
        if let Some(ref mut kv) = self.paged_kv {
            kv.reset_prefix_cache()
        } else {
            (0, 0)
        }
    }

    pub fn batch_slot_pos(&self, sid: usize) -> usize {
        self.batch_table.slot_pos.get(sid).copied().unwrap_or(0)
    }

    pub fn batch_slot_blocks_held(&self, sid: usize) -> usize {
        self.paged_kv
            .as_ref()
            .map(|kv| kv.slot_blocks_held(sid))
            .unwrap_or(0)
    }

    /// Bit-exact preemption save of paged KV blocks + GDN/Conv1D recurrent state to CPU RAM.
    pub fn batch_save_slot_to_ram(
        &self,
        sid: usize,
    ) -> Result<Option<PreemptedSlotRamState>, BackendError> {
        if sid >= self.batch_table.max_batch {
            return Err(BackendError::Shape(format!("BlockEngine invalid slot {sid}")));
        }
        self.nv.drv.sync_stream(self.stream)?;
        let pos = self.batch_table.slot_pos[sid];
        let mut full_layers = if let Some(ref kv) = self.paged_kv {
            kv.save_slot_blocks_to_ram(&self.nv, sid, self.stream)?
        } else {
            Vec::new()
        };
        if self.idx_k_blk_bytes > 0 && !self.idx_k_pools.is_empty() {
            if let Some(ref kv) = self.paged_kv {
                let blks = kv.host_tables.get(sid).map(|v| v.as_slice()).unwrap_or(&[]);
                for (l, lram) in full_layers.iter_mut().enumerate() {
                    if l < self.idx_k_pools.len() && self.idx_k_pools[l] != 0 {
                        let mut ib = Vec::with_capacity(blks.len());
                        for &pb in blks {
                            let off = (pb as usize * self.idx_k_blk_bytes) as u64;
                            let mut buf = vec![0u8; self.idx_k_blk_bytes];
                            self.nv.drv.download(self.idx_k_pools[l] + off, &mut buf)?;
                            ib.push(buf);
                        }
                        lram.qsa_k_blocks = ib;
                    }
                }
            }
        }
        let cs = self.plan.conv_state_bytes_per_layer;
        let gs = self.plan.gdn_state_bytes_per_layer;
        let mut linear_layers = Vec::with_capacity(self.plan.num_linear_layers);
        for li in 0..self.plan.num_linear_layers {
            let mut cb = vec![0u8; cs];
            let mut gb = vec![0u8; gs];
            if cs > 0 && self.conv_states[li] != 0 {
                self.nv.drv.download(self.conv_states[li] + (sid * cs) as u64, &mut cb)?;
            }
            self.nv.drv.download(self.gdn_states[li] + (sid * gs) as u64, &mut gb)?;
            linear_layers.push((cb, gb));
        }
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

    /// Bit-exact preemption restore of paged KV blocks + GDN/Conv1D recurrent state from CPU RAM.
    pub fn batch_restore_slot_from_ram(
        &mut self,
        sid: usize,
        state: &PreemptedSlotRamState,
    ) -> Result<bool, BackendError> {
        if sid >= self.batch_table.max_batch {
            return Err(BackendError::Shape(format!("BlockEngine invalid slot {sid}")));
        }
        if state.linear_layers.len() != self.plan.num_linear_layers {
            return Err(BackendError::Shape("BlockEngine restore linear_layers mismatch".into()));
        }
        if let Some(ref mut kv) = self.paged_kv {
            if state.pos > 0 {
                kv.restore_slot_blocks_from_ram(&self.nv, sid, state.pos, &state.full_layers, self.stream)?;
                if self.idx_k_blk_bytes > 0 && !self.idx_k_pools.is_empty() {
                    let blks = &kv.host_tables[sid];
                    for (l, lram) in state.full_layers.iter().enumerate() {
                        if l < self.idx_k_pools.len()
                            && self.idx_k_pools[l] != 0
                            && lram.qsa_k_blocks.len() == blks.len()
                        {
                            for (bi, &pb) in blks.iter().enumerate() {
                                let off = (pb as usize * self.idx_k_blk_bytes) as u64;
                                self.nv.drv.upload_into_stream(
                                    self.idx_k_pools[l] + off,
                                    &lram.qsa_k_blocks[bi],
                                    self.stream,
                                )?;
                            }
                        }
                    }
                }
            } else {
                kv.free_slot(sid);
            }
        }
        let cs = self.plan.conv_state_bytes_per_layer;
        let gs = self.plan.gdn_state_bytes_per_layer;
        for (li, (cb, gb)) in state.linear_layers.iter().enumerate() {
            if cs > 0 && !cb.is_empty() && self.conv_states[li] != 0 {
                self.nv.drv.upload_into_stream(self.conv_states[li] + (sid * cs) as u64, cb, self.stream)?;
            }
            self.nv.drv.upload_into_stream(self.gdn_states[li] + (sid * gs) as u64, gb, self.stream)?;
        }
        self.batch_table.slot_pos[sid] = state.pos;
        Ok(true)
    }

    fn gather_embeddings_gpu(&self, tokens: &[u32]) -> Result<(), BackendError> {
        let emb = TokenEmbeddingBlock::new(self.cfg.vocab_size, self.cfg.hidden_size, self.cfg.embed_scale);
        if self.cfg.embed_norm {
            // Non-overlapping gather into d_xn then weight-less RMSNorm into d_h (MuseGlimmerTextNormedEmbedding).
            emb.gather_gpu_bf16(&self.nv, self.d_embed_bf16, tokens, self.d_xn, self.stream)?;
            let emb_norm = RmsNormBlock::new(
                self.cfg.hidden_size as u32,
                self.cfg.rms_norm_eps,
                RmsNormKind::Standard,
            );
            emb_norm.forward_gpu(&self.nv, self.d_xn, self.d_ones_bf16, self.d_h, tokens.len() as u32, self.stream)?;
        } else {
            emb.gather_gpu_bf16(&self.nv, self.d_embed_bf16, tokens, self.d_h, self.stream)?;
        }
        if self.cfg.has_ple() {
            if let Some(proj_w) = self.ple_model_proj {
                let m = tokens.len() as u32;
                let d_ple = self.cfg.hidden_size_per_layer_input;
                let tot_ple = self.cfg.num_hidden_layers * d_ple;
                let ple_vocab = self.cfg.vocab_size_per_layer_input;
                let clamped_toks: Vec<u32> = tokens
                    .iter()
                    .map(|&t| if (t as usize) < ple_vocab { t } else { 0 })
                    .collect();
                let ple_emb = TokenEmbeddingBlock::new(ple_vocab, tot_ple, (d_ple as f32).sqrt());
                ple_emb.gather_gpu_bf16(&self.nv, self.d_ple_embed_bf16, &clamped_toks, self.d_ple_tok, self.stream)?;
                self.forward_block_weight(
                    self.d_h,
                    proj_w,
                    self.d_ple_proj,
                    m,
                    self.cfg.hidden_size as u32,
                    tot_ple as u32,
                )?;
                let inv_sqrt_h = 1.0f32 / (self.cfg.hidden_size as f32).sqrt();
                let inv_sqrt_2 = std::f32::consts::FRAC_1_SQRT_2;
                let ok = self.nv.launch_blocks_ple_blend(
                    self.d_ple_proj,
                    self.d_ple_tok,
                    self.d_ple_proj_norm,
                    self.d_ple_in,
                    m,
                    self.cfg.num_hidden_layers as u32,
                    d_ple as u32,
                    inv_sqrt_h,
                    inv_sqrt_2,
                    self.cfg.rms_norm_eps,
                    self.stream,
                )?;
                if !ok {
                    return Err(BackendError::Device("blocks_ple_blend unavailable".into()));
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_block_weight(
        &self,
        d_x: CuDevicePtr,
        w: BlockWeight,
        d_out: CuDevicePtr,
        m: u32,
        k: u32,
        n: u32,
    ) -> Result<(), BackendError> {
        match w {
            BlockWeight::Dense(dw) => {
                DenseLinearBlock::new(k, n).forward_gpu(&self.nv, d_x, dw, d_out, m, false, self.stream)
            }
            BlockWeight::MxFp4 { d_w, d_s } => {
                let ok = self
                    .nv
                    .launch_blocks_gemm_mxfp4(d_x, d_w, d_s, d_out, m, n, k, self.stream)?;
                if !ok {
                    return Err(BackendError::Device(format!(
                        "BlockEngine B4 MXFP4 GEMM unavailable or invalid K={k} (requires K%32==0)"
                    )));
                }
                Ok(())
            }
            BlockWeight::MxFp8 { d_w, d_s } => {
                let ok = self
                    .nv
                    .launch_blocks_gemm_mxfp8(d_x, d_w, d_s, d_out, m, n, k, self.stream)?;
                if !ok {
                    return Err(BackendError::Device(format!(
                        "BlockEngine B4 MXFP8 GEMM unavailable or invalid K={k} (requires K%32==0)"
                    )));
                }
                Ok(())
            }
        }
    }

    /// H3-P3: Hopper 2D-TMA / 4-stage / 2-WG fused multi-matrix (2 or 3) BF16 GEMM.
    /// Regime selection is strictly static (`ExecPhase` + `max_batch <= 8`, never dynamic `m`),
    /// preserving 0-ULP BI across `B=1..=max_batch` and 0-ULP Warm == Cold PrefixCache.
    #[allow(clippy::too_many_arguments)]
    fn forward_bf16_multi3_fast(
        &self,
        d_x: CuDevicePtr,
        w0: BlockWeight,
        d_o0: CuDevicePtr,
        n0: u32,
        w1: BlockWeight,
        d_o1: CuDevicePtr,
        n1: u32,
        w2: Option<(BlockWeight, CuDevicePtr, u32)>,
        m: u32,
        k: u32,
    ) -> Result<bool, BackendError> {
        let (BlockWeight::Dense(DenseWeight::Bf16(dw0)), BlockWeight::Dense(DenseWeight::Bf16(dw1))) =
            (w0, w1)
        else {
            return Ok(false);
        };
        let (dw2, do2, n2) = match w2 {
            Some((BlockWeight::Dense(DenseWeight::Bf16(dw)), do_ptr, n)) => (dw, do_ptr, n),
            Some(_) => return Ok(false),
            None => (0u64, 0u64, 0u32),
        };
        if !self.nv.use_hopper_wgmma
            || self.nv.fn_q4_f32_to_bf16_vec.is_none()
            || m == 0
            || k % 64 != 0
        {
            return Ok(false);
        }
        let elems = (m as usize).saturating_mul(k as usize);
        if self.nv.exec_phase() == ExecPhase::Prefill {
            if self.d_x_bf16 != 0
                && elems <= self.x_bf16_max_elems
                && n0 % 128 == 0
                && n1 % 128 == 0
                && n2 % 128 == 0
            {
                self.nv.launch_q4_f32_to_bf16_vec(d_x, self.d_x_bf16, elems as u32, self.stream)?;
                if self.nv.launch_q4_bf16_multi4_prefill_xbf16(
                    self.d_x_bf16, dw0, d_o0, n0, dw1, d_o1, n1, dw2, do2, n2, 0, 0, 0, m, k, self.stream,
                )? {
                    return Ok(true);
                }
            }
            return Ok(false);
        }
        if self.batch_table.max_batch <= 8 && m <= 8 {
            if self.d_x_bf16 != 0
                && elems <= self.x_bf16_max_elems
                && n0 % 64 == 0
                && n1 % 64 == 0
                && n2 % 64 == 0
                && (k / 64) >= 3
            {
                self.nv.launch_q4_f32_to_bf16_vec(d_x, self.d_x_bf16, elems as u32, self.stream)?;
                if self.nv.launch_g4_bf16_multi_xbf16(
                    self.d_x_bf16, dw0, d_o0, n0, dw1, d_o1, n1, dw2, do2, n2, m, k, self.stream,
                )? {
                    return Ok(true);
                }
            }
            return Ok(false);
        }
        if self.batch_table.max_batch > 8 && m <= 64 {
            if self.nv.d_bf16_blk != 0
                && elems <= self.nv.bf16_scratch_max_m.saturating_mul(2048)
                && n0 % 64 == 0
                && n1 % 64 == 0
                && n2 % 64 == 0
            {
                self.nv.launch_q4_f32_to_bf16_vec(d_x, self.nv.d_bf16_blk, elems as u32, self.stream)?;
                if self.nv.launch_q4_wgmma_bf16_multi_decode_4s_bn(
                    d_x, dw0, d_o0, n0, dw1, d_o1, n1, dw2, do2, n2, 0, 0, 0, m, k, Some(64), self.stream,
                )? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// H3-P3: Hopper 2D-TMA / 4-stage / 2-WG single-matrix BF16 GEMM (`o_proj`, `down_proj`, `lm_head`).
    #[allow(clippy::too_many_arguments)]
    fn forward_bf16_single_fast(
        &self,
        d_x: CuDevicePtr,
        d_w: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<bool, BackendError> {
        if !self.nv.use_hopper_wgmma
            || self.nv.fn_q4_f32_to_bf16_vec.is_none()
            || m == 0
            || k % 64 != 0
            || n % 64 != 0
        {
            return Ok(false);
        }
        let elems = (m as usize).saturating_mul(k as usize);
        if self.nv.exec_phase() == ExecPhase::Prefill {
            if self.d_x_bf16 != 0 && elems <= self.x_bf16_max_elems && n % 128 == 0 {
                self.nv.launch_q4_f32_to_bf16_vec(d_x, self.d_x_bf16, elems as u32, self.stream)?;
                if self.nv.launch_q4_bf16_gemm_prefill_xbf16(
                    self.d_x_bf16, d_w, d_out, 0, m, n, k, self.stream,
                )? {
                    return Ok(true);
                }
            }
            return Ok(false);
        }
        if self.batch_table.max_batch <= 8 && m <= 8 {
            if self.d_x_bf16 != 0 && elems <= self.x_bf16_max_elems && (k / 64) >= 4 {
                self.nv.launch_q4_f32_to_bf16_vec(d_x, self.d_x_bf16, elems as u32, self.stream)?;
                if self.nv.launch_g4_bf16_gemm_xbf16(
                    self.d_x_bf16, d_w, d_out, m, n, k, self.stream,
                )? {
                    return Ok(true);
                }
            }
            return Ok(false);
        }
        if self.batch_table.max_batch > 8 && m <= 64 && n >= 131_072 && n % 128 == 0 {
            if self.nv.d_bf16_blk != 0
                && elems <= self.nv.bf16_scratch_max_m.saturating_mul(2048)
            {
                self.nv.launch_q4_f32_to_bf16_vec(d_x, self.nv.d_bf16_blk, elems as u32, self.stream)?;
                if self.nv.launch_q4_wgmma_bf16_multi_decode_4s_bn(
                    d_x, d_w, d_out, n, 0, 0, 0, 0, 0, 0, 0, 0, 0, m, k, Some(128), self.stream,
                )? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    fn run_layer_stack_impl(
        &self,
        m: u32,
        is_batched: bool,
        compute_logits: bool,
        prefill_sid: usize,
        mut layer_dumps: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<(), BackendError> {
        let h = self.cfg.hidden_size as u32;
        let norm_blk = RmsNormBlock::new(h, self.cfg.rms_norm_eps, self.cfg.norm_kind);
        let post_norm_blk = RmsNormBlock::new(h, self.cfg.post_norm_eps, self.cfg.norm_kind);
        let final_norm_blk = RmsNormBlock::new(h, self.cfg.rms_norm_eps, self.cfg.final_norm_kind);
        let q_dim = (self.cfg.num_attention_heads * self.cfg.head_dim) as u32;
        let kv_dim = (self.cfg.num_key_value_heads * self.cfg.head_dim) as u32;
        let nq = self.cfg.num_attention_heads as u32;
        let nkv = self.cfg.num_key_value_heads as u32;
        let hd = self.cfg.head_dim as u32;
        let unit_off = matches!(self.cfg.norm_kind, RmsNormKind::UnitOffset);
        let qk_unit_off = if self.cfg.qk_norm_weightless { false } else { unit_off };
        let attn_scale = self.cfg.qk_scale_factor / (self.cfg.head_dim as f32).sqrt();
        let nk_lin = self.cfg.linear_num_key_heads as u32;
        let w_streams = self.cfg.num_residuals as u32;

        // B4 Wide Residual stream initialization:
        // Real Mistral 5 (`wide_residual_repeat_embed=true`): `hidden_states.repeat(1, W)`
        // Legacy synthetic B4 (`wide_residual_repeat_embed=false`): stream 0 = embed, streams 1..W-1 = 0
        if self.d_h_wide != 0 {
            let h_usize = self.cfg.hidden_size;
            let w_usize = self.cfg.num_residuals;
            if self.cfg.wide_residual_repeat_embed {
                for t in 0..(m as usize) {
                    let src = self.d_h + (t * h_usize * 4) as u64;
                    for s in 0..w_usize {
                        let dst = self.d_h_wide + ((t * w_usize + s) * h_usize * 4) as u64;
                        self.nv.drv.copy_dtod_async(dst, src, h_usize * 4, self.stream)?;
                    }
                }
            } else {
                self.nv.drv.memset_zero_async(
                    self.d_h_wide,
                    (m as usize) * w_usize * h_usize * 4,
                    self.stream,
                )?;
                for t in 0..(m as usize) {
                    let src = self.d_h + (t * h_usize * 4) as u64;
                    let dst = self.d_h_wide + (t * w_usize * h_usize * 4) as u64;
                    self.nv.drv.copy_dtod_async(dst, src, h_usize * 4, self.stream)?;
                }
            }
        }

        let total_slots = self
            .loop_glm
            .as_ref()
            .map(|lg| lg.schedule.effective_layers)
            .unwrap_or(self.layers.len());
        let mut has_ar_delta = false;
        if let Some(ref ar) = self.attn_res {
            self.nv.drv.copy_dtod_async(
                ar.d_prefix,
                self.d_h,
                (m as usize) * (h as usize) * 4,
                self.stream,
            )?;
        }
        for slot in 0..total_slots {
            let l = self
                .loop_glm
                .as_ref()
                .map(|lg| lg.schedule.effective_to_physical[slot])
                .unwrap_or(slot);
            let lw = &self.layers[l];
            if let Some(ref lg) = self.loop_glm {
                if lg.schedule.slot_commit_before[slot] {
                    let ok_cb = self.nv.launch_blocks_glm_loop_commit_blend(
                        lg.d_cyc_in,
                        self.d_h,
                        lg.d_beta,
                        self.d_h,
                        m,
                        h,
                        self.stream,
                    )?;
                    if !ok_cb {
                        return Err(BackendError::Device("blocks_glm_loop_commit_blend unavailable".into()));
                    }
                }
                if let Some(cyc) = lg.schedule.slot_enter_cycle[slot] {
                    self.nv.drv.copy_dtod_async(
                        lg.d_cyc_in,
                        self.d_h,
                        (m as usize) * (h as usize) * 4,
                        self.stream,
                    )?;
                    let (d_gw, g_bias) = lg.damp_gates[cyc];
                    let ok_db = self.nv.launch_blocks_glm_loop_damp_beta(
                        lg.d_cyc_in,
                        d_gw,
                        g_bias,
                        lg.d_beta,
                        m,
                        h,
                        self.stream,
                    )?;
                    if !ok_db {
                        return Err(BackendError::Device("blocks_glm_loop_damp_beta unavailable".into()));
                    }
                }
            }
            if let Some(ref ergo) = lw.ergo {
                self.forward_ergo_layer(l, ergo, m, is_batched)?;
                if let Some(ref mut dumps) = layer_dumps {
                    self.nv.drv.sync_stream(self.stream)?;
                    let mut hbuf = vec![0.0f32; (m as usize) * (h as usize)];
                    self.nv.drv.download(self.d_h, &mut hbuf)?;
                    dumps.push(hbuf);
                }
                continue;
            }
            let has_mixer = !matches!(lw.mixer, GpuMixerWeights::None);
            let has_ffn = !matches!(lw.ffn, GpuFfnWeights::None);
            if self.cfg.shortcut_moe_pos1 && has_mixer && has_ffn {
                if lw.shortcut_norm != 0 {
                    // Real Mistral 5 Shortcut MoE: read `shortcut_moe_reader` BEFORE mixer + RMSNorm(`shortcut_moe_pre_norm`)
                    if let Some(ref wr) = lw.wide_res {
                        let sc_r = if wr.shortcut_read != 0 { wr.shortcut_read } else { wr.ffn_read };
                        let ok = self.nv.launch_blocks_wide_residual_read(
                            self.d_h_wide,
                            sc_r,
                            self.d_xn,
                            m,
                            w_streams,
                            h,
                            self.stream,
                        )?;
                        if !ok {
                            return Err(BackendError::Device("blocks_wide_residual_read (shortcut) unavailable".into()));
                        }
                        norm_blk.forward_gpu(&self.nv, self.d_xn, lw.shortcut_norm, self.d_h_pre_shortcut, m, self.stream)?;
                    } else {
                        norm_blk.forward_gpu(&self.nv, self.d_h, lw.shortcut_norm, self.d_h_pre_shortcut, m, self.stream)?;
                    }
                } else if let Some(ref wr) = lw.wide_res {
                    let ok = self.nv.launch_blocks_wide_residual_read(
                        self.d_h_wide,
                        wr.ffn_read,
                        self.d_h_pre_shortcut,
                        m,
                        w_streams,
                        h,
                        self.stream,
                    )?;
                    if !ok {
                        return Err(BackendError::Device("blocks_wide_residual_read unavailable".into()));
                    }
                } else {
                    self.nv.drv.copy_dtod_async(
                        self.d_h_pre_shortcut,
                        self.d_h,
                        (m as usize) * (h as usize) * 4,
                        self.stream,
                    )?;
                }
            }
            let mut ar_post_attn_delta: CuDevicePtr = 0;
            if has_mixer {
            if let Some(ref ar) = self.attn_res {
                let ar_l = &ar.layers[l];
                let delta_ptr = if has_ar_delta { ar.d_pending_delta } else { 0 };
                let ok_ar = self.nv.launch_blocks_attn_res(
                    ar.d_prefix,
                    delta_ptr,
                    ar.d_blocks,
                    ar_l.attn_res_norm,
                    ar_l.attn_res_proj,
                    lw.attn_norm,
                    self.d_xn,
                    m,
                    h,
                    ar.max_blocks as u32,
                    ar.prev_valid(l),
                    ar.write_idx(l),
                    self.cfg.rms_norm_eps,
                    self.stream,
                )?;
                if !ok_ar {
                    return Err(BackendError::Device("blocks_attn_res (pre-attn) unavailable".into()));
                }
            } else {
                if let Some(ref wr) = lw.wide_res {
                    let ok = self.nv.launch_blocks_wide_residual_read(
                        self.d_h_wide,
                        wr.mixer_read,
                        self.d_h,
                        m,
                        w_streams,
                        h,
                        self.stream,
                    )?;
                    if !ok {
                        return Err(BackendError::Device("blocks_wide_residual_read unavailable".into()));
                    }
                }
                norm_blk.forward_gpu(&self.nv, self.d_h, lw.attn_norm, self.d_xn, m, self.stream)?;
                if self.cfg.postnorm && lw.wide_res.is_none() {
                    self.nv.drv.copy_dtod_async(
                        self.d_h,
                        self.d_xn,
                        (m as usize) * (h as usize) * 4,
                        self.stream,
                    )?;
                }
            }
            match (&lw.mixer, self.plan.routes[l]) {
                (GpuMixerWeights::None, BlockLayerRoute::None) => unreachable!(),
                (
                    GpuMixerWeights::Attn(aw),
                    BlockLayerRoute::Attention {
                        attn_idx,
                        window,
                        is_full,
                        head_dim: layer_hd_usize,
                        nkv: layer_nkv_usize,
                        kv_shared,
                        has_sparse_idx,
                    },
                ) => {
                    let l_hd = layer_hd_usize as u32;
                    let l_nkv = layer_nkv_usize as u32;
                    let l_q_dim = nq * l_hd;
                    let l_kv_dim = l_nkv * l_hd;
                    let (d_cos_l, d_sin_l, l_rot_half) = if is_full && self.cfg.has_dual_rope() {
                        (self.d_rope_cos_global, self.d_rope_sin_global, self.rope_global_half)
                    } else {
                        let layer_theta = self.cfg.layer_rope_theta.get(l).copied().unwrap_or(self.cfg.rope_theta);
                        let rh = if layer_theta == 0.0 { 0u32 } else { self.rope_local_half };
                        (self.d_rope_cos, self.d_rope_sin, rh)
                    };
                    let l_attn_scale = if self.cfg.attn_scale_one {
                        1.0f32
                    } else {
                        self.cfg.qk_scale_factor / (l_hd as f32).sqrt()
                    };

                    if let (Some(kp), Some(vp)) = (aw.k_proj, aw.v_proj) {
                        if !self.forward_bf16_multi3_fast(
                            self.d_xn, aw.q_proj, self.d_q_in, l_q_dim,
                            kp, self.d_k_in, l_kv_dim,
                            Some((vp, self.d_v_in, l_kv_dim)),
                            m, h,
                        )? {
                            self.forward_block_weight(self.d_xn, aw.q_proj, self.d_q_in, m, h, l_q_dim)?;
                            self.forward_block_weight(self.d_xn, kp, self.d_k_in, m, h, l_kv_dim)?;
                            self.forward_block_weight(self.d_xn, vp, self.d_v_in, m, h, l_kv_dim)?;
                        }
                    } else {
                        self.forward_block_weight(self.d_xn, aw.q_proj, self.d_q_in, m, h, l_q_dim)?;
                        if let Some(kp) = aw.k_proj {
                            self.forward_block_weight(self.d_xn, kp, self.d_k_in, m, h, l_kv_dim)?;
                        }
                        if let Some(vp) = aw.v_proj {
                            self.forward_block_weight(self.d_xn, vp, self.d_v_in, m, h, l_kv_dim)?;
                        }
                    }
                    let d_v_src = if aw.v_proj.is_some() { self.d_v_in } else { self.d_k_in };
                    let (d_q_prep_in, d_k_prep_in, q_norm_ptr, k_norm_ptr) =
                        if self.cfg.qk_norm_per_layer && aw.q_norm != 0 {
                            // MiniMax-M2.5 per-layer QK-Norm: full-width RMSNorm over [nq*hd] and [nkv*hd]
                            // using strictly non-overlapping scratch (d_q_in -> d_attn_out; d_k_in -> d_q_in).
                            RmsNormBlock::new(l_q_dim, self.cfg.rms_norm_eps, self.cfg.norm_kind)
                                .forward_gpu(&self.nv, self.d_q_in, aw.q_norm, self.d_attn_out, m, self.stream)?;
                            let d_k_ready = if !kv_shared && aw.k_norm != 0 {
                                RmsNormBlock::new(l_kv_dim, self.cfg.rms_norm_eps, self.cfg.norm_kind)
                                    .forward_gpu(&self.nv, self.d_k_in, aw.k_norm, self.d_q_in, m, self.stream)?;
                                self.d_q_in
                            } else {
                                self.d_k_in
                            };
                            (self.d_attn_out, d_k_ready, 0u64, 0u64)
                        } else {
                            let qnp = if aw.q_norm != 0 {
                                aw.q_norm
                            } else if self.cfg.qk_norm_weightless {
                                self.d_ones_bf16
                            } else {
                                0
                            };
                            let knp = if aw.k_norm != 0 {
                                aw.k_norm
                            } else if self.cfg.qk_norm_weightless {
                                self.d_ones_bf16
                            } else {
                                0
                            };
                            (self.d_q_in, self.d_k_in, qnp, knp)
                        };
                    // Standard HF contiguous-prefix partial RoPE (`rotary_dim < head_dim`, non-proportional,
                    // e.g. MiniMax-M1 / MiniMax-M2.5 `rotary_dim=64, head_dim=128`): pair `i` with `i + rot_half`
                    // (leaving `[2*rot_half .. head_dim)` unrotated) and pass `prep_rot_half = 0` to GQA prep.
                    let layer_rope_type = if is_full && self.cfg.has_dual_rope() {
                        self.cfg.global_rope_type.as_str()
                    } else {
                        self.cfg.rope_type.as_str()
                    };
                    let use_prefix_partial_rope = !self.cfg.use_nope
                        && !layer_rope_type.eq_ignore_ascii_case("proportional")
                        && l_rot_half > 0
                        && l_rot_half < l_hd / 2
                        && q_norm_ptr == 0
                        && k_norm_ptr == 0;
                    let prep_rot_half = if use_prefix_partial_rope {
                        let ok_rq = self.nv.launch_blocks_partial_rope(
                            d_q_prep_in,
                            d_cos_l,
                            d_sin_l,
                            self.batch_table.d_pos_arr(),
                            m,
                            nq,
                            l_hd,
                            l_rot_half,
                            is_batched,
                            self.stream,
                        )?;
                        let ok_rk = if !kv_shared {
                            self.nv.launch_blocks_partial_rope(
                                d_k_prep_in,
                                d_cos_l,
                                d_sin_l,
                                self.batch_table.d_pos_arr(),
                                m,
                                l_nkv,
                                l_hd,
                                l_rot_half,
                                is_batched,
                                self.stream,
                            )?
                        } else {
                            true
                        };
                        if !(ok_rq && ok_rk) {
                            return Err(BackendError::Device(
                                "BlockEngine B5 partial RoPE PTX kernel unavailable".into(),
                            ));
                        }
                        0u32
                    } else {
                        l_rot_half
                    };
                    let kv = self.paged_kv.as_ref().ok_or_else(|| BackendError::Shape("missing PagedKvPool".into()))?;
                    if self.cfg.uses_b3_gqa() {
                        let ok_p = if self.cfg.use_nope {
                            self.nv.launch_blocks_nope_mqa_prep_paged(
                                d_q_prep_in,
                                d_k_prep_in,
                                d_v_src,
                                self.d_q_out,
                                kv.d_k_pools[attn_idx],
                                kv.d_v_pools[attn_idx],
                                kv.d_block_tables,
                                self.batch_table.d_slot_ids(),
                                self.batch_table.d_pos_arr(),
                                kv.max_blocks_per_slot as u32,
                                m,
                                nq,
                                l_nkv,
                                l_hd,
                                is_batched,
                                self.stream,
                            )?
                        } else {
                            self.nv.launch_blocks_gqa_prep_hd512_paged(
                                d_q_prep_in,
                                d_k_prep_in,
                                d_v_src,
                                q_norm_ptr,
                                k_norm_ptr,
                                d_cos_l,
                                d_sin_l,
                                self.d_q_out,
                                kv.d_k_pools[attn_idx],
                                kv.d_v_pools[attn_idx],
                                kv.d_block_tables,
                                self.batch_table.d_slot_ids(),
                                self.batch_table.d_pos_arr(),
                                kv.max_blocks_per_slot as u32,
                                m,
                                nq,
                                l_nkv,
                                l_hd,
                                prep_rot_half,
                                self.cfg.rms_norm_eps,
                                qk_unit_off,
                                self.cfg.use_v_norm,
                                kv_shared,
                                is_batched,
                                self.stream,
                            )?
                        };
                        let ok_a = if has_sparse_idx {
                            let dsa = aw.dsa.as_ref().ok_or_else(|| {
                                BackendError::Shape("SparseIndexedGqa missing indexer weights".into())
                            })?;
                            let h_idx = self.cfg.index_n_heads as u32;
                            let d_idx = self.cfg.index_head_dim as u32;
                            let topk = self.cfg.index_topk as u32;
                            let q_src = if dsa.q_input_norm_w != 0 {
                                let ok_ln = self.nv.launch_blocks_layernorm(
                                    self.d_xn,
                                    dsa.q_input_norm_w,
                                    dsa.q_input_norm_b,
                                    self.d_idx_qin,
                                    m,
                                    h,
                                    self.cfg.indexer_norm_eps,
                                    self.stream,
                                )?;
                                if !ok_ln {
                                    return Err(BackendError::Device("blocks_layernorm unavailable".into()));
                                }
                                self.d_idx_qin
                            } else {
                                self.d_xn
                            };
                            self.forward_block_weight(q_src, dsa.wq_b, self.d_dsa_q, m, h, h_idx * d_idx)?;
                            self.forward_block_weight(self.d_xn, dsa.wk, self.d_dsa_k, m, h, d_idx)?;
                            self.forward_block_weight(self.d_xn, dsa.weights_proj, self.d_dsa_w, m, h, h_idx)?;
                            let (ok_dk, ok_dq) = if self.cfg.use_nope {
                                let w_scale = ((d_idx as f32).sqrt() * (h_idx as f32).sqrt()).recip();
                                let ok_sc = self.nv.launch_blocks_vec_scale_inplace(
                                    self.d_dsa_w,
                                    m * h_idx,
                                    w_scale,
                                    self.stream,
                                )?;
                                let ok_k = self.nv.launch_blocks_nope_indexer_k_prep_paged(
                                    self.d_dsa_k,
                                    dsa.k_norm_w,
                                    dsa.k_norm_b,
                                    self.idx_k_pools[attn_idx],
                                    kv.d_block_tables,
                                    self.batch_table.d_slot_ids(),
                                    self.batch_table.d_pos_arr(),
                                    m,
                                    kv.max_blocks_per_slot as u32,
                                    d_idx,
                                    self.cfg.indexer_norm_eps,
                                    is_batched,
                                    self.stream,
                                )?;
                                (ok_k && ok_sc, true)
                            } else {
                                let ok_k = self.nv.launch_blocks_dsa_k_prep_paged(
                                    self.d_dsa_k,
                                    dsa.k_norm_w,
                                    dsa.k_norm_b,
                                    self.d_idx_rope_cos,
                                    self.d_idx_rope_sin,
                                    self.idx_k_pools[attn_idx],
                                    kv.d_block_tables,
                                    self.batch_table.d_slot_ids(),
                                    self.batch_table.d_pos_arr(),
                                    m,
                                    kv.max_blocks_per_slot as u32,
                                    d_idx,
                                    self.idx_rope_dim,
                                    self.cfg.rms_norm_eps,
                                    false,
                                    is_batched,
                                    self.stream,
                                )?;
                                let ok_q = self.nv.launch_blocks_dsa_q_rope(
                                    self.d_dsa_q,
                                    self.d_idx_rope_cos,
                                    self.d_idx_rope_sin,
                                    self.batch_table.d_pos_arr(),
                                    m,
                                    h_idx,
                                    d_idx,
                                    self.idx_rope_dim,
                                    false,
                                    is_batched,
                                    self.stream,
                                )?;
                                (ok_k, ok_q)
                            };
                            let ok_ds = self.nv.launch_blocks_dsa_score_and_topk(
                                self.d_dsa_q,
                                self.d_dsa_w,
                                self.idx_k_pools[attn_idx],
                                kv.d_block_tables,
                                self.batch_table.d_slot_ids(),
                                self.batch_table.d_pos_arr(),
                                self.d_dsa_scores,
                                self.d_dsa_idx,
                                m,
                                kv.max_blocks_per_slot as u32,
                                h_idx,
                                d_idx,
                                topk,
                                self.max_seq as u32,
                                is_batched,
                                self.stream,
                            )?;
                            let ok_sp = self.nv.launch_blocks_gqa_paged_attn_hd512_sparse(
                                self.d_q_out,
                                kv.d_k_pools[attn_idx],
                                kv.d_v_pools[attn_idx],
                                kv.d_block_tables,
                                self.batch_table.d_slot_ids(),
                                self.batch_table.d_pos_arr(),
                                self.d_dsa_idx,
                                self.d_gqa_part_ml,
                                self.d_gqa_part_o,
                                self.d_attn_out,
                                kv.max_blocks_per_slot as u32,
                                m,
                                nq,
                                l_nkv,
                                l_hd,
                                window as u32,
                                topk,
                                l_attn_scale,
                                self.cfg.attn_logit_softcap,
                                is_batched,
                                self.stream,
                            )?;
                            ok_dk && ok_dq && ok_ds && ok_sp
                        } else {
                            self.nv.launch_blocks_gqa_paged_attn_hd512(
                                self.d_q_out,
                                kv.d_k_pools[attn_idx],
                                kv.d_v_pools[attn_idx],
                                kv.d_block_tables,
                                self.batch_table.d_slot_ids(),
                                self.batch_table.d_pos_arr(),
                                self.d_gqa_part_ml,
                                self.d_gqa_part_o,
                                self.d_attn_out,
                                kv.max_blocks_per_slot as u32,
                                m,
                                nq,
                                l_nkv,
                                l_hd,
                                window as u32,
                                l_attn_scale,
                                self.cfg.attn_logit_softcap,
                                is_batched,
                                self.stream,
                            )?
                        };
                        if !(ok_p && ok_a) {
                            return Err(BackendError::Device("BlockEngine B3/B4 GQA hd<=512 PTX unavailable".into()));
                        }
                    } else {
                        self.nv.launch_block_gqa_prep_paged(
                            d_q_prep_in,
                            d_k_prep_in,
                            d_v_src,
                            q_norm_ptr,
                            k_norm_ptr,
                            d_cos_l,
                            d_sin_l,
                            self.d_q_out,
                            kv.d_k_pools[attn_idx],
                            kv.d_v_pools[attn_idx],
                            kv.d_block_tables,
                            self.batch_table.d_slot_ids(),
                            self.batch_table.d_pos_arr(),
                            kv.max_blocks_per_slot as u32,
                            m,
                            nq,
                            l_nkv,
                            l_hd,
                            prep_rot_half,
                            self.cfg.rms_norm_eps,
                            qk_unit_off,
                            is_batched,
                            self.stream,
                        )?;
                        if l_hd == 128 && self.nv.fn_block_gqa_paged_attn_splitkv_hd128.is_some() {
                            self.nv.launch_block_gqa_paged_attn_splitkv_hd128(
                                self.d_q_out,
                                kv.d_k_pools[attn_idx],
                                kv.d_v_pools[attn_idx],
                                kv.d_block_tables,
                                self.batch_table.d_slot_ids(),
                                self.batch_table.d_pos_arr(),
                                self.d_gqa_part_ml,
                                self.d_gqa_part_o,
                                self.d_attn_out,
                                kv.max_blocks_per_slot as u32,
                                m,
                                nq,
                                l_nkv,
                                window as u32,
                                l_attn_scale,
                                is_batched,
                                self.stream,
                            )?;
                        } else {
                            self.nv.launch_block_gqa_paged_attn(
                                self.d_q_out,
                                kv.d_k_pools[attn_idx],
                                kv.d_v_pools[attn_idx],
                                kv.d_block_tables,
                                self.batch_table.d_slot_ids(),
                                self.batch_table.d_pos_arr(),
                                self.d_attn_out,
                                kv.max_blocks_per_slot as u32,
                                m,
                                nq,
                                l_nkv,
                                l_hd,
                                window as u32,
                                l_attn_scale,
                                is_batched,
                                self.stream,
                            )?;
                        }
                    }
                    if let Some(gp) = aw.gate_proj {
                        self.forward_block_weight(self.d_xn, gp, self.d_attn_gate, m, h, l_q_dim)?;
                        self.nv.launch_block_mul_sigmoid(self.d_attn_out, self.d_attn_gate, m * l_q_dim, self.stream)?;
                    }
                    let o_done = match aw.o_proj {
                        BlockWeight::Dense(DenseWeight::Bf16(dw)) => self.forward_bf16_single_fast(self.d_attn_out, dw, self.d_blk_out, m, h, l_q_dim)?,
                        _ => false,
                    };
                    if !o_done {
                        self.forward_block_weight(self.d_attn_out, aw.o_proj, self.d_blk_out, m, l_q_dim, h)?;
                    }
                    let _ = (q_dim, kv_dim, nkv, hd, attn_scale);
                }
                (GpuMixerWeights::Mla(mw), BlockLayerRoute::LatentMla { attn_idx, .. }) => {
                    let kv_pool_idx = if self.loop_glm.is_some() { slot } else { attn_idx };
                    let r_kv = self.cfg.kv_lora_rank as u32;
                    let d_nope = self.cfg.qk_nope_head_dim as u32;
                    let d_rope = self.cfg.qk_rope_head_dim as u32;
                    let d_v = self.cfg.v_head_dim as u32;
                    let lat_d = r_kv + d_rope;
                    let q_full_dim = nq * (d_nope + d_rope);
                    let mla_v_dim = nq * d_v;

                    let d_qa_ready = if let Some(qa_w) = mw.q_a_proj {
                        let q_rank = self.cfg.q_lora_rank as u32;
                        self.forward_block_weight(self.d_xn, qa_w, self.d_mla_qa, m, h, q_rank)?;
                        let qa_src = if mw.q_a_norm != 0 {
                            RmsNormBlock::new(q_rank, self.cfg.rms_norm_eps, self.cfg.norm_kind)
                                .forward_gpu(&self.nv, self.d_mla_qa, mw.q_a_norm, self.d_mla_qa_norm, m, self.stream)?;
                            self.d_mla_qa_norm
                        } else {
                            self.d_mla_qa
                        };
                        self.forward_block_weight(qa_src, mw.q_b_or_proj, self.d_mla_q_full, m, q_rank, q_full_dim)?;
                        qa_src
                    } else {
                        self.forward_block_weight(self.d_xn, mw.q_b_or_proj, self.d_mla_q_full, m, h, q_full_dim)?;
                        self.d_xn
                    };

                    self.forward_block_weight(self.d_xn, mw.kv_a_proj_with_mqa, self.d_mla_kv_a, m, h, lat_d)?;
                    let kv = self
                        .paged_kv
                        .as_ref()
                        .ok_or_else(|| BackendError::Shape("missing PagedKvPool for MLA".into()))?;
                    let ok_kp = self.nv.launch_blocks_mla_kv_prep_paged(
                        self.d_mla_kv_a,
                        mw.kv_a_norm,
                        self.d_rope_cos,
                        self.d_rope_sin,
                        kv.d_k_pools[kv_pool_idx],
                        kv.d_block_tables,
                        self.batch_table.d_slot_ids(),
                        self.batch_table.d_pos_arr(),
                        m,
                        kv.max_blocks_per_slot as u32,
                        r_kv,
                        d_rope,
                        self.cfg.rms_norm_eps,
                        unit_off,
                        self.cfg.mla_rope_interleaved,
                        is_batched,
                        self.stream,
                    )?;
                    let ok_qa = self.nv.launch_blocks_mla_q_absorb(
                        self.d_mla_q_full,
                        mw.w_uk_t_bf16,
                        self.d_mla_q_lat,
                        m,
                        nq,
                        d_nope,
                        d_rope,
                        r_kv,
                        self.stream,
                    )?;
                    let ok_qr = self.nv.launch_blocks_mla_q_rope_copy(
                        self.d_mla_q_full,
                        self.d_rope_cos,
                        self.d_rope_sin,
                        self.d_mla_q_lat,
                        self.batch_table.d_pos_arr(),
                        m,
                        nq,
                        d_nope,
                        d_rope,
                        r_kv,
                        self.cfg.mla_rope_interleaved,
                        is_batched,
                        self.stream,
                    )?;
                    if !(ok_kp && ok_qa && ok_qr) {
                        return Err(BackendError::Device(
                            "BlockEngine B2 MLA PTX kernels unavailable".into(),
                        ));
                    }

                    let glm_run_full_idx = self
                        .loop_glm
                        .as_ref()
                        .map(|lg| lg.schedule.slot_is_full_indexer[slot])
                        .unwrap_or(true);
                    let (d_dsa_idx_arg, idx_topk_arg) = if glm_run_full_idx {
                        if let Some(ref dsa) = mw.dsa {
                            let h_idx = self.cfg.index_n_heads as u32;
                            let d_idx = self.cfg.index_head_dim as u32;
                            let topk = self.cfg.index_topk as u32;
                            let (wq_src, wq_in) = if dsa.wq_uses_qa {
                                (d_qa_ready, self.cfg.q_lora_rank as u32)
                            } else {
                                (self.d_xn, h)
                            };
                            self.forward_block_weight(wq_src, dsa.wq_b, self.d_dsa_q, m, wq_in, h_idx * d_idx)?;
                            self.forward_block_weight(self.d_xn, dsa.wk, self.d_dsa_k, m, h, d_idx)?;
                            self.forward_block_weight(self.d_xn, dsa.weights_proj, self.d_dsa_w, m, h, h_idx)?;
                            let (ok_dk, ok_dq) = if self.cfg.index_rope_dim == 0 || self.cfg.index_k_norm_layernorm {
                                let w_scale = (h_idx as f32).sqrt().recip();
                                let ok_sc = self.nv.launch_blocks_vec_scale_inplace(
                                    self.d_dsa_w,
                                    m * h_idx,
                                    w_scale,
                                    self.stream,
                                )?;
                                let ok_k = self.nv.launch_blocks_nope_indexer_k_prep_paged(
                                    self.d_dsa_k,
                                    dsa.k_norm_w,
                                    dsa.k_norm_b,
                                    kv.d_v_pools[kv_pool_idx],
                                    kv.d_block_tables,
                                    self.batch_table.d_slot_ids(),
                                    self.batch_table.d_pos_arr(),
                                    m,
                                    kv.max_blocks_per_slot as u32,
                                    d_idx,
                                    self.cfg.rms_norm_eps,
                                    is_batched,
                                    self.stream,
                                )?;
                                (ok_k && ok_sc, true)
                            } else {
                                let ok_k = self.nv.launch_blocks_dsa_k_prep_paged(
                                    self.d_dsa_k,
                                    dsa.k_norm_w,
                                    dsa.k_norm_b,
                                    self.d_rope_cos,
                                    self.d_rope_sin,
                                    kv.d_v_pools[kv_pool_idx],
                                    kv.d_block_tables,
                                    self.batch_table.d_slot_ids(),
                                    self.batch_table.d_pos_arr(),
                                    m,
                                    kv.max_blocks_per_slot as u32,
                                    d_idx,
                                    d_rope,
                                    self.cfg.rms_norm_eps,
                                    self.cfg.mla_rope_interleaved,
                                    is_batched,
                                    self.stream,
                                )?;
                                let ok_q = self.nv.launch_blocks_dsa_q_rope(
                                    self.d_dsa_q,
                                    self.d_rope_cos,
                                    self.d_rope_sin,
                                    self.batch_table.d_pos_arr(),
                                    m,
                                    h_idx,
                                    d_idx,
                                    d_rope,
                                    self.cfg.mla_rope_interleaved,
                                    is_batched,
                                    self.stream,
                                )?;
                                (ok_k, ok_q)
                            };
                            let ok_ds = self.nv.launch_blocks_dsa_score_and_topk(
                                self.d_dsa_q,
                                self.d_dsa_w,
                                kv.d_v_pools[kv_pool_idx],
                                kv.d_block_tables,
                                self.batch_table.d_slot_ids(),
                                self.batch_table.d_pos_arr(),
                                self.d_dsa_scores,
                                self.d_dsa_idx,
                                m,
                                kv.max_blocks_per_slot as u32,
                                h_idx,
                                d_idx,
                                topk,
                                self.max_seq as u32,
                                is_batched,
                                self.stream,
                            )?;
                            if !(ok_dk && ok_dq && ok_ds) {
                                return Err(BackendError::Device(
                                    "BlockEngine B2 Decoupled DSA PTX kernels unavailable".into(),
                                ));
                            }
                            if let Some(ref lg) = self.loop_glm {
                                if let Some(bi) = lg.schedule.slot_save_buf[slot] {
                                    self.nv.drv.copy_dtod_async(
                                        lg.d_anchor_dsa_idx[bi],
                                        self.d_dsa_idx,
                                        (m as usize) * self.cfg.index_topk * 4,
                                        self.stream,
                                    )?;
                                }
                            }
                            (self.d_dsa_idx, topk)
                        } else {
                            (0, 0)
                        }
                    } else if let Some(ref lg) = self.loop_glm {
                        if self.cfg.has_dsa() {
                            let d_idx_ptr = if let Some(bi) = lg.schedule.slot_read_buf[slot] {
                                lg.d_anchor_dsa_idx[bi]
                            } else {
                                self.d_dsa_idx
                            };
                            (d_idx_ptr, self.cfg.index_topk as u32)
                        } else {
                            (0, 0)
                        }
                    } else {
                        (0, 0)
                    };

                    let ok_attn = if let Some(src_slot) = self
                        .loop_glm
                        .as_ref()
                        .and_then(|lg| lg.schedule.slot_src_kv_pool[slot])
                    {
                        let swa_w = self.loop_glm.as_ref().unwrap().schedule.swa_window as u32;
                        self.nv.launch_blocks_glm_mla_dual_bank_attn(
                            self.d_mla_q_lat,
                            kv.d_k_pools[src_slot],
                            kv.d_k_pools[kv_pool_idx],
                            kv.d_block_tables,
                            self.batch_table.d_slot_ids(),
                            self.batch_table.d_pos_arr(),
                            d_dsa_idx_arg,
                            self.d_mla_part_ml,
                            self.d_mla_part_o,
                            self.d_mla_o_lat,
                            m,
                            kv.max_blocks_per_slot as u32,
                            nq,
                            r_kv,
                            d_rope,
                            idx_topk_arg,
                            swa_w,
                            self.mla_softmax_scale,
                            is_batched,
                            self.stream,
                        )?
                    } else {
                        self.nv.launch_blocks_mla_paged_attn(
                            self.d_mla_q_lat,
                            kv.d_k_pools[kv_pool_idx],
                            kv.d_block_tables,
                            self.batch_table.d_slot_ids(),
                            self.batch_table.d_pos_arr(),
                            d_dsa_idx_arg,
                            self.d_mla_part_ml,
                            self.d_mla_part_o,
                            self.d_mla_o_lat,
                            m,
                            kv.max_blocks_per_slot as u32,
                            nq,
                            r_kv,
                            d_rope,
                            idx_topk_arg,
                            self.mla_softmax_scale,
                            is_batched,
                            self.stream,
                        )?
                    };
                    let ok_ou = self.nv.launch_blocks_mla_o_unabsorb(
                        self.d_mla_o_lat,
                        mw.w_uv_bf16,
                        self.d_attn_out,
                        m,
                        nq,
                        r_kv,
                        d_v,
                        self.stream,
                    )?;
                    if !(ok_attn && ok_ou) {
                        return Err(BackendError::Device(
                            "BlockEngine B2 MLA attention/unabsorb PTX kernels unavailable".into(),
                        ));
                    }
                    if let Some(gp) = mw.g_proj {
                        self.forward_block_weight(self.d_xn, gp, self.d_gdn_z, m, h, mla_v_dim)?;
                        let ok_mg = self.nv.launch_blocks_sigmoid_mul(
                            self.d_attn_out,
                            self.d_gdn_z,
                            self.d_attn_out,
                            m * mla_v_dim,
                            self.stream,
                        )?;
                        if !ok_mg {
                            return Err(BackendError::Device(
                                "blocks_sigmoid_mul (MLA output gate) unavailable".into(),
                            ));
                        }
                    }
                    let o_done = match mw.o_proj {
                        BlockWeight::Dense(DenseWeight::Bf16(dw)) => {
                            self.forward_bf16_single_fast(self.d_attn_out, dw, self.d_blk_out, m, h, mla_v_dim)?
                        }
                        _ => false,
                    };
                    if !o_done {
                        self.forward_block_weight(self.d_attn_out, mw.o_proj, self.d_blk_out, m, mla_v_dim, h)?;
                    }
                }
                (GpuMixerWeights::Gdn(gw), BlockLayerRoute::Linear { linear_idx }) => {
                    Self::validate_gdn_step_dispatch(m, is_batched)?;
                    let qkv_d = self.cfg.gdn_qkv_dim() as u32;
                    let v_d = self.cfg.gdn_v_dim() as u32;
                    let nv_h = self.cfg.linear_num_value_heads as u32;
                    self.forward_block_weight(self.d_xn, gw.in_proj_qkv, self.d_gdn_qkv, m, h, qkv_d)?;
                    self.forward_block_weight(self.d_xn, gw.in_proj_z, self.d_gdn_z, m, h, v_d)?;
                    self.forward_block_weight(self.d_xn, gw.in_proj_a, self.d_gdn_a, m, h, nv_h)?;
                    self.forward_block_weight(self.d_xn, gw.in_proj_b, self.d_gdn_b, m, h, nv_h)?;
                    if is_batched {
                        self.nv.launch_q4_conv1d_silu_batched(
                            self.d_gdn_qkv,
                            self.conv_states[linear_idx],
                            gw.conv1d_w,
                            self.d_gdn_conv,
                            self.batch_table.d_slot_ids(),
                            m,
                            qkv_d,
                            self.plan.conv_state_bytes_per_layer as u64,
                            self.stream,
                        )?;
                        self.nv.launch_q38_gdn_step_batched(
                            self.d_gdn_conv,
                            self.d_gdn_a,
                            self.d_gdn_b,
                            gw.a_log,
                            gw.dt_bias,
                            self.gdn_states[linear_idx],
                            self.d_gdn_tmp,
                            self.batch_table.d_slot_ids(),
                            m,
                            nk_lin,
                            nv_h,
                            self.plan.gdn_state_bytes_per_layer as u64,
                            self.stream,
                        )?;
                    } else {
                        let d_conv_slot = self.conv_states[linear_idx]
                            + (prefill_sid * self.plan.conv_state_bytes_per_layer) as u64;
                        let d_gdn_slot = self.gdn_states[linear_idx]
                            + (prefill_sid * self.plan.gdn_state_bytes_per_layer) as u64;
                        self.nv.launch_q4_conv1d_silu(
                            self.d_gdn_qkv,
                            d_conv_slot,
                            gw.conv1d_w,
                            self.d_gdn_conv,
                            m,
                            qkv_d,
                            self.stream,
                        )?;
                        GdnRecurrentBlock::new(
                            nv_h,
                            self.cfg.linear_key_head_dim as u32,
                            self.cfg.linear_value_head_dim as u32,
                        )
                        .forward_gpu_ex(
                            &self.nv,
                            self.d_gdn_conv,
                            self.d_gdn_a,
                            self.d_gdn_b,
                            gw.a_log,
                            gw.dt_bias,
                            d_gdn_slot,
                            self.d_gdn_tmp,
                            self.d_wy_scratch,
                            self.d_wy_decay,
                            m,
                            nk_lin,
                            false,
                            self.stream,
                        )?;
                    }
                    self.nv.launch_q4_rmsnorm_gated_sigmoid(
                        self.d_gdn_tmp,
                        self.d_gdn_z,
                        gw.norm_w,
                        self.d_attn_out,
                        m * nv_h,
                        self.cfg.rms_norm_eps,
                        self.stream,
                    )?;
                    self.forward_block_weight(self.d_attn_out, gw.out_proj, self.d_blk_out, m, v_d, h)?;
                }
                (
                    GpuMixerWeights::Gdp(gw),
                    BlockLayerRoute::GatedDeltaProduct {
                        linear_idx,
                        num_householder,
                    },
                ) => {
                    let qkv_d = self.cfg.gdp_qkv_dim() as u32;
                    let v_d = self.cfg.gdn_v_dim() as u32;
                    let nv_h = self.cfg.linear_num_value_heads as u32;
                    let dk = self.cfg.linear_key_head_dim as u32;
                    let dv = self.cfg.linear_value_head_dim as u32;
                    let h_steps = num_householder as u32;
                    self.forward_block_weight(self.d_xn, gw.in_proj_z, self.d_gdn_z, m, h, v_d)?;
                    self.forward_block_weight(self.d_xn, gw.in_proj_a, self.d_gdn_a, m, h, nv_h)?;
                    self.forward_block_weight(self.d_xn, gw.in_proj_b, self.d_gdn_b, m, h, nv_h * h_steps)?;
                    let ok_gdp = match gw.qkv {
                        GpuGdpQkv::Fused { in_proj_qkv, conv1d_w } => {
                            self.forward_block_weight(self.d_xn, in_proj_qkv, self.d_gdn_qkv, m, h, qkv_d)?;
                            if is_batched {
                                self.nv.launch_q4_conv1d_silu_batched(
                                    self.d_gdn_qkv,
                                    self.conv_states[linear_idx],
                                    conv1d_w,
                                    self.d_gdn_conv,
                                    self.batch_table.d_slot_ids(),
                                    m,
                                    qkv_d,
                                    self.plan.conv_state_bytes_per_layer as u64,
                                    self.stream,
                                )?;
                            } else {
                                let d_conv_slot = self.conv_states[linear_idx]
                                    + (prefill_sid * self.plan.conv_state_bytes_per_layer) as u64;
                                self.nv.launch_q4_conv1d_silu(
                                    self.d_gdn_qkv,
                                    d_conv_slot,
                                    conv1d_w,
                                    self.d_gdn_conv,
                                    m,
                                    qkv_d,
                                    self.stream,
                                )?;
                            }
                            self.nv.launch_blocks_gdp_step(
                                self.d_gdn_conv,
                                self.d_gdn_a,
                                self.d_gdn_b,
                                gw.a_log,
                                gw.dt_bias,
                                self.gdn_states[linear_idx],
                                self.d_gdn_tmp,
                                self.batch_table.d_slot_ids(),
                                m,
                                nv_h,
                                dk,
                                dv,
                                h_steps,
                                self.plan.gdn_state_bytes_per_layer as u64,
                                self.cfg.gdp_allow_neg_eigval,
                                is_batched,
                                self.stream,
                            )?
                        }
                        GpuGdpQkv::Split {
                            wq,
                            wk,
                            wv,
                            q_conv_w,
                            k_conv_w,
                            v_conv_w,
                        } => {
                            let q_dim_l = nv_h * dk;
                            let k_dim_l = nv_h * h_steps * dk;
                            let v_dim_l = nv_h * h_steps * dv;
                            let d_q_raw = self.d_gdn_qkv;
                            let d_k_raw = self.d_gdn_qkv + ((m as usize) * (q_dim_l as usize) * 4) as u64;
                            let d_v_raw = d_k_raw + ((m as usize) * (k_dim_l as usize) * 4) as u64;
                            let d_q_conv = self.d_gdn_conv;
                            let d_k_conv = self.d_gdn_conv + ((m as usize) * (q_dim_l as usize) * 4) as u64;
                            let d_v_conv = d_k_conv + ((m as usize) * (k_dim_l as usize) * 4) as u64;
                            self.forward_block_weight(self.d_xn, wq, d_q_raw, m, h, q_dim_l)?;
                            self.forward_block_weight(self.d_xn, wk, d_k_raw, m, h, k_dim_l)?;
                            self.forward_block_weight(self.d_xn, wv, d_v_raw, m, h, v_dim_l)?;
                            let hist = self.cfg.linear_conv_kernel_dim.saturating_sub(1).max(1);
                            let off_k = (hist * (q_dim_l as usize) * 4) as u64;
                            let off_v = (hist * ((q_dim_l + k_dim_l) as usize) * 4) as u64;
                            let slot_stride = self.plan.conv_state_bytes_per_layer as u64;
                            if is_batched {
                                self.nv.launch_q4_conv1d_silu_batched(
                                    d_q_raw, self.conv_states[linear_idx], q_conv_w, d_q_conv,
                                    self.batch_table.d_slot_ids(), m, q_dim_l, slot_stride, self.stream,
                                )?;
                                self.nv.launch_q4_conv1d_silu_batched(
                                    d_k_raw, self.conv_states[linear_idx] + off_k, k_conv_w, d_k_conv,
                                    self.batch_table.d_slot_ids(), m, k_dim_l, slot_stride, self.stream,
                                )?;
                                self.nv.launch_q4_conv1d_silu_batched(
                                    d_v_raw, self.conv_states[linear_idx] + off_v, v_conv_w, d_v_conv,
                                    self.batch_table.d_slot_ids(), m, v_dim_l, slot_stride, self.stream,
                                )?;
                            } else {
                                let d_cs = self.conv_states[linear_idx] + (prefill_sid as u64) * slot_stride;
                                self.nv.launch_q4_conv1d_silu(d_q_raw, d_cs, q_conv_w, d_q_conv, m, q_dim_l, self.stream)?;
                                self.nv.launch_q4_conv1d_silu(d_k_raw, d_cs + off_k, k_conv_w, d_k_conv, m, k_dim_l, self.stream)?;
                                self.nv.launch_q4_conv1d_silu(d_v_raw, d_cs + off_v, v_conv_w, d_v_conv, m, v_dim_l, self.stream)?;
                            }
                            self.nv.launch_blocks_gdp_step_v2(
                                d_q_conv,
                                d_k_conv,
                                d_v_conv,
                                self.d_gdn_a,
                                self.d_gdn_b,
                                gw.a_log,
                                gw.dt_bias,
                                self.gdn_states[linear_idx],
                                self.d_gdn_tmp,
                                self.batch_table.d_slot_ids(),
                                m,
                                nv_h,
                                dk,
                                dv,
                                h_steps,
                                self.plan.gdn_state_bytes_per_layer as u64,
                                self.cfg.gdp_decay_lower_bound,
                                self.cfg.gdp_allow_neg_eigval,
                                is_batched,
                                self.stream,
                            )?
                        }
                    };
                    let ok_gn = if gw.use_mamba2_norm {
                        self.nv.launch_blocks_gdp_rmsnorm_gated_mamba2(
                            self.d_gdn_tmp,
                            self.d_gdn_z,
                            gw.norm_w,
                            self.d_attn_out,
                            m,
                            nv_h,
                            dv,
                            self.cfg.rms_norm_eps,
                            self.stream,
                        )?
                    } else {
                        self.nv.launch_blocks_gdp_rmsnorm_gated(
                            self.d_gdn_tmp,
                            self.d_gdn_z,
                            gw.norm_w,
                            self.d_attn_out,
                            m * nv_h,
                            dv,
                            self.cfg.rms_norm_eps,
                            self.cfg.gdp_use_sigmoid_gate,
                            self.stream,
                        )?
                    };
                    if !(ok_gdp && ok_gn) {
                        return Err(BackendError::Device(
                            "BlockEngine B4 GDP PTX kernels unavailable".into(),
                        ));
                    }
                    self.forward_block_weight(self.d_attn_out, gw.out_proj, self.d_blk_out, m, v_d, h)?;
                }
                (GpuMixerWeights::Kda(kw), BlockLayerRoute::KimiDeltaAttention { linear_idx }) => {
                    let nv_h = self.cfg.linear_num_value_heads as u32;
                    let dk = self.cfg.linear_key_head_dim as u32;
                    let dv = self.cfg.linear_value_head_dim as u32;
                    let q_d = nv_h * dk;
                    let k_d = nv_h * dk;
                    let v_d = nv_h * dv;
                    let d_q_raw = self.d_gdn_qkv;
                    let d_k_raw = self.d_gdn_qkv + ((m as usize) * (q_d as usize) * 4) as u64;
                    let d_v_raw = d_k_raw + ((m as usize) * (k_d as usize) * 4) as u64;
                    let d_q_conv = self.d_gdn_conv;
                    let d_k_conv = self.d_gdn_conv + ((m as usize) * (q_d as usize) * 4) as u64;
                    let d_v_conv = d_k_conv + ((m as usize) * (k_d as usize) * 4) as u64;

                    self.forward_block_weight(self.d_xn, kw.q_proj, d_q_raw, m, h, q_d)?;
                    self.forward_block_weight(self.d_xn, kw.k_proj, d_k_raw, m, h, k_d)?;
                    self.forward_block_weight(self.d_xn, kw.v_proj, d_v_raw, m, h, v_d)?;

                    let hist = self.cfg.linear_conv_kernel_dim.saturating_sub(1).max(1);
                    let off_k = (hist * (q_d as usize) * 4) as u64;
                    let off_v = (hist * ((q_d + k_d) as usize) * 4) as u64;
                    let slot_stride = self.plan.conv_state_bytes_per_layer as u64;
                    if is_batched {
                        self.nv.launch_q4_conv1d_silu_batched(
                            d_q_raw, self.conv_states[linear_idx], kw.q_conv_w, d_q_conv,
                            self.batch_table.d_slot_ids(), m, q_d, slot_stride, self.stream,
                        )?;
                        self.nv.launch_q4_conv1d_silu_batched(
                            d_k_raw, self.conv_states[linear_idx] + off_k, kw.k_conv_w, d_k_conv,
                            self.batch_table.d_slot_ids(), m, k_d, slot_stride, self.stream,
                        )?;
                        self.nv.launch_q4_conv1d_silu_batched(
                            d_v_raw, self.conv_states[linear_idx] + off_v, kw.v_conv_w, d_v_conv,
                            self.batch_table.d_slot_ids(), m, v_d, slot_stride, self.stream,
                        )?;
                    } else {
                        let d_cs = self.conv_states[linear_idx] + (prefill_sid as u64) * slot_stride;
                        self.nv.launch_q4_conv1d_silu(d_q_raw, d_cs, kw.q_conv_w, d_q_conv, m, q_d, self.stream)?;
                        self.nv.launch_q4_conv1d_silu(d_k_raw, d_cs + off_k, kw.k_conv_w, d_k_conv, m, k_d, self.stream)?;
                        self.nv.launch_q4_conv1d_silu(d_v_raw, d_cs + off_v, kw.v_conv_w, d_v_conv, m, v_d, self.stream)?;
                    }

                    // Channel-wise decay g = f_b_proj(f_a_proj(x)), beta = b_proj(x)
                    self.forward_block_weight(self.d_xn, kw.f_a_proj, self.d_kda_fa, m, h, dk)?;
                    self.forward_block_weight(self.d_kda_fa, kw.f_b_proj, self.d_kda_fb, m, dk, q_d)?;
                    self.forward_block_weight(self.d_xn, kw.b_proj, self.d_gdn_b, m, h, nv_h)?;

                    let ok_kda = self.nv.launch_blocks_kda_step(
                        d_q_conv,
                        d_k_conv,
                        d_v_conv,
                        self.d_kda_fb,
                        self.d_gdn_b,
                        kw.a_log,
                        kw.dt_bias,
                        self.gdn_states[linear_idx],
                        self.d_gdn_tmp,
                        self.batch_table.d_slot_ids(),
                        m,
                        nv_h,
                        dk,
                        dv,
                        self.plan.gdn_state_bytes_per_layer as u64,
                        self.cfg.kda_gate_lower_bound,
                        is_batched,
                        self.stream,
                    )?;
                    // Output gate z = g_proj(x) (full-rank Kimi-K3.1) or g_b_proj(g_a_proj(x)) (Kimi-Linear)
                    match kw.gate {
                        GpuKdaGate::FullRank { g_proj } => {
                            self.forward_block_weight(self.d_xn, g_proj, self.d_gdn_z, m, h, v_d)?;
                        }
                        GpuKdaGate::LowRank { g_a_proj, g_b_proj } => {
                            self.forward_block_weight(self.d_xn, g_a_proj, self.d_kda_fa, m, h, dv)?;
                            self.forward_block_weight(self.d_kda_fa, g_b_proj, self.d_gdn_z, m, dv, v_d)?;
                        }
                    }
                    let ok_gn = self.nv.launch_blocks_gdp_rmsnorm_gated(
                        self.d_gdn_tmp,
                        self.d_gdn_z,
                        kw.o_norm,
                        self.d_attn_out,
                        m * nv_h,
                        dv,
                        self.cfg.rms_norm_eps,
                        true,
                        self.stream,
                    )?;
                    if !(ok_kda && ok_gn) {
                        return Err(BackendError::Device(
                            "BlockEngine B5 KDA PTX kernels unavailable".into(),
                        ));
                    }
                    self.forward_block_weight(self.d_attn_out, kw.o_proj, self.d_blk_out, m, v_d, h)?;
                }
                (GpuMixerWeights::Lightning(lw_l), BlockLayerRoute::LightningAttention { linear_idx }) => {
                    let nv_h = self.cfg.linear_num_value_heads as u32;
                    let d = self.cfg.linear_value_head_dim as u32;
                    let v_d = nv_h * d;
                    self.forward_block_weight(self.d_xn, lw_l.qkv_proj, self.d_gdn_qkv, m, h, 3 * v_d)?;
                    let ok_ltn = self.nv.launch_blocks_lightning_step(
                        self.d_gdn_qkv,
                        lw_l.d_ratio_f32,
                        self.gdn_states[linear_idx],
                        self.d_gdn_tmp,
                        self.batch_table.d_slot_ids(),
                        m,
                        nv_h,
                        d,
                        self.plan.gdn_state_bytes_per_layer as u64,
                        is_batched,
                        self.stream,
                    )?;
                    // MiniMaxM1LightningAttention.norm: full-width [H*D] RMSNorm with eps=1e-6
                    RmsNormBlock::new(v_d, 1e-6, RmsNormKind::Standard)
                        .forward_gpu(&self.nv, self.d_gdn_tmp, lw_l.norm_w, self.d_attn_out, m, self.stream)?;
                    self.forward_block_weight(self.d_xn, lw_l.output_gate, self.d_gdn_z, m, h, v_d)?;
                    let ok_sg = self.nv.launch_blocks_sigmoid_mul(
                        self.d_attn_out,
                        self.d_gdn_z,
                        self.d_gdn_tmp,
                        m * v_d,
                        self.stream,
                    )?;
                    if !(ok_ltn && ok_sg) {
                        return Err(BackendError::Device(
                            "BlockEngine B5 Lightning Attention PTX kernels unavailable".into(),
                        ));
                    }
                    self.forward_block_weight(self.d_gdn_tmp, lw_l.out_proj, self.d_blk_out, m, v_d, h)?;
                }
                (GpuMixerWeights::Mamba2(mw), BlockLayerRoute::Mamba2 { linear_idx }) => {
                    let proj_sz = self.cfg.mamba2_proj_size() as u32;
                    let d_inner = self.cfg.mamba2_d_inner() as u32;
                    self.forward_block_weight(self.d_xn, mw.in_proj, self.d_gdn_qkv, m, h, proj_sz)?;
                    b6_mamba2::launch_mamba2_core_gpu(
                        &self.nv,
                        self.d_gdn_qkv,
                        mw.conv_w_f32,
                        mw.conv_b_f32,
                        mw.a_log_f32,
                        mw.dt_bias_f32,
                        mw.d_skip_f32,
                        mw.norm_w_f32,
                        self.conv_states[linear_idx],
                        self.gdn_states[linear_idx],
                        self.d_gdn_conv,
                        self.d_gdn_tmp,
                        self.d_attn_out,
                        self.batch_table.d_slot_ids(),
                        m,
                        self.cfg.mamba_num_heads as u32,
                        self.cfg.mamba_head_dim as u32,
                        self.cfg.ssm_state_size as u32,
                        self.cfg.mamba_n_groups as u32,
                        self.plan.gdn_state_bytes_per_layer as u64,
                        self.cfg.mamba_dt_min,
                        self.cfg.mamba_dt_max,
                        self.cfg.rms_norm_eps,
                        is_batched,
                        self.stream,
                    )?;
                    self.forward_block_weight(self.d_attn_out, mw.out_proj, self.d_blk_out, m, d_inner, h)?;
                }
                _ => unreachable!("BlockEngine mixer/route mismatch"),
            }
            let mixer_delta = if lw.post_attn_norm != 0 {
                post_norm_blk.forward_gpu(&self.nv, self.d_blk_out, lw.post_attn_norm, self.d_xn, m, self.stream)?;
                self.d_xn
            } else {
                self.d_blk_out
            };
            if let Some(ref ar) = self.attn_res {
                if ar.is_write_layer(l) {
                    self.nv.drv.copy_dtod_async(
                        ar.d_prefix,
                        mixer_delta,
                        (m as usize) * (h as usize) * 4,
                        self.stream,
                    )?;
                    ar_post_attn_delta = 0;
                } else {
                    ar_post_attn_delta = mixer_delta;
                }
            } else if let Some(ref wr) = lw.wide_res {
                let ok = self.nv.launch_blocks_wide_residual_write(
                    self.d_h_wide,
                    mixer_delta,
                    wr.mixer_retain,
                    wr.mixer_write,
                    m,
                    w_streams,
                    h,
                    self.stream,
                )?;
                if !ok {
                    return Err(BackendError::Device("blocks_wide_residual_write unavailable".into()));
                }
            } else {
                let (alpha_a, beta_a) = match self.plan.routes[l] {
                    BlockLayerRoute::LightningAttention { .. } => (
                        self.cfg.layernorm_linear_attention_alpha,
                        self.cfg.layernorm_linear_attention_beta,
                    ),
                    _ => (
                        self.cfg.layernorm_full_attention_alpha,
                        self.cfg.layernorm_full_attention_beta,
                    ),
                };
                if alpha_a != 1.0 || beta_a != 1.0 {
                    let ok_sr = self.nv.launch_blocks_scaled_residual_add(
                        self.d_h,
                        mixer_delta,
                        self.d_h,
                        alpha_a,
                        beta_a,
                        m * h,
                        self.stream,
                    )?;
                    if !ok_sr {
                        return Err(BackendError::Device("blocks_scaled_residual_add unavailable".into()));
                    }
                } else {
                    norm_blk.residual_add_gpu(&self.nv, self.d_h, mixer_delta, self.d_h, m, self.stream)?;
                }
            }
            }
            if has_ffn {
            if let Some(ref ar) = self.attn_res {
                let ar_l = &ar.layers[l];
                let ok_ar = self.nv.launch_blocks_attn_res(
                    ar.d_prefix,
                    ar_post_attn_delta,
                    ar.d_blocks,
                    ar_l.mlp_res_norm,
                    ar_l.mlp_res_proj,
                    lw.mlp_norm,
                    self.d_xn,
                    m,
                    h,
                    ar.max_blocks as u32,
                    ar.mlp_valid(l),
                    u32::MAX,
                    self.cfg.rms_norm_eps,
                    self.stream,
                )?;
                if !ok_ar {
                    return Err(BackendError::Device("blocks_attn_res (pre-mlp) unavailable".into()));
                }
            } else {
                // For real Mistral 5 Shortcut MoE (`lw.shortcut_norm != 0`), `d_h_pre_shortcut` already holds
                // the pre-mixer `shortcut` (for router + routed_expert_down_proj), while `d_xn` holds the
                // post-mixer `ffn_in = RMSNorm(wide_read(ffn_read), ffn_norm)` (for shared_experts).
                let d_ffn_in = if self.cfg.shortcut_moe_pos1 && has_mixer && lw.shortcut_norm == 0 {
                    self.d_h_pre_shortcut
                } else if let Some(ref wr) = lw.wide_res {
                    let ok = self.nv.launch_blocks_wide_residual_read(
                        self.d_h_wide,
                        wr.ffn_read,
                        self.d_h,
                        m,
                        w_streams,
                        h,
                        self.stream,
                    )?;
                    if !ok {
                        return Err(BackendError::Device("blocks_wide_residual_read unavailable".into()));
                    }
                    self.d_h
                } else {
                    self.d_h
                };
                norm_blk.forward_gpu(&self.nv, d_ffn_in, lw.mlp_norm, self.d_xn, m, self.stream)?;
                if self.cfg.postnorm && lw.wide_res.is_none() {
                    self.nv.drv.copy_dtod_async(
                        self.d_h,
                        self.d_xn,
                        (m as usize) * (h as usize) * 4,
                        self.stream,
                    )?;
                }
            }
            match (&lw.ffn, self.spec.layers[l].ffn) {
                (GpuFfnWeights::None, LayerFfnKind::None) => unreachable!(),
                (GpuFfnWeights::Dense(ffn), LayerFfnKind::DenseSwiGlu { intermediate_size }) => {
                    let up_p = ffn.up_proj.ok_or_else(|| BackendError::Shape("DenseSwiGlu missing up_proj".into()))?;
                    if !self.forward_bf16_multi3_fast(
                        self.d_xn, ffn.gate_proj, self.d_mlp_gate, intermediate_size,
                        up_p, self.d_mlp_up, intermediate_size,
                        None, m, h,
                    )? {
                        self.forward_block_weight(self.d_xn, ffn.gate_proj, self.d_mlp_gate, m, h, intermediate_size)?;
                        self.forward_block_weight(self.d_xn, up_p, self.d_mlp_up, m, h, intermediate_size)?;
                    }
                    self.nv.launch_swiglu(self.d_mlp_gate, self.d_mlp_up, self.d_mlp_mid, m * intermediate_size, self.stream)?;
                    let down_done = match ffn.down_proj {
                        BlockWeight::Dense(DenseWeight::Bf16(dw)) => self.forward_bf16_single_fast(self.d_mlp_mid, dw, self.d_blk_out, m, h, intermediate_size)?,
                        _ => false,
                    };
                    if !down_done {
                        self.forward_block_weight(self.d_mlp_mid, ffn.down_proj, self.d_blk_out, m, intermediate_size, h)?;
                    }
                }
                (GpuFfnWeights::Dense(ffn), LayerFfnKind::DenseGeGlu { intermediate_size }) => {
                    let up_p = ffn.up_proj.ok_or_else(|| BackendError::Shape("DenseGeGlu missing up_proj".into()))?;
                    if !self.forward_bf16_multi3_fast(
                        self.d_xn, ffn.gate_proj, self.d_mlp_gate, intermediate_size,
                        up_p, self.d_mlp_up, intermediate_size,
                        None, m, h,
                    )? {
                        self.forward_block_weight(self.d_xn, ffn.gate_proj, self.d_mlp_gate, m, h, intermediate_size)?;
                        self.forward_block_weight(self.d_xn, up_p, self.d_mlp_up, m, h, intermediate_size)?;
                    }
                    self.nv.launch_g4_geglu(self.d_mlp_gate, self.d_mlp_up, self.d_mlp_mid, m * intermediate_size, self.stream)?;
                    let down_done = match ffn.down_proj {
                        BlockWeight::Dense(DenseWeight::Bf16(dw)) => self.forward_bf16_single_fast(self.d_mlp_mid, dw, self.d_blk_out, m, h, intermediate_size)?,
                        _ => false,
                    };
                    if !down_done {
                        self.forward_block_weight(self.d_mlp_mid, ffn.down_proj, self.d_blk_out, m, intermediate_size, h)?;
                    }
                }
                (GpuFfnWeights::Dense(ffn), LayerFfnKind::DenseSiTuGlu { intermediate_size }) => {
                    let up_p = ffn.up_proj.ok_or_else(|| BackendError::Shape("DenseSiTuGlu missing up_proj".into()))?;
                    if !self.forward_bf16_multi3_fast(
                        self.d_xn, ffn.gate_proj, self.d_mlp_gate, intermediate_size,
                        up_p, self.d_mlp_up, intermediate_size,
                        None, m, h,
                    )? {
                        self.forward_block_weight(self.d_xn, ffn.gate_proj, self.d_mlp_gate, m, h, intermediate_size)?;
                        self.forward_block_weight(self.d_xn, up_p, self.d_mlp_up, m, h, intermediate_size)?;
                    }
                    let ok_st = self.nv.launch_blocks_situ_glu(
                        self.d_mlp_gate,
                        self.d_mlp_up,
                        self.d_mlp_mid,
                        m * intermediate_size,
                        self.cfg.situ_beta,
                        self.cfg.situ_linear_beta,
                        self.stream,
                    )?;
                    if !ok_st {
                        return Err(BackendError::Device("blocks_situ_glu unavailable".into()));
                    }
                    let down_done = match ffn.down_proj {
                        BlockWeight::Dense(DenseWeight::Bf16(dw)) => self.forward_bf16_single_fast(self.d_mlp_mid, dw, self.d_blk_out, m, h, intermediate_size)?,
                        _ => false,
                    };
                    if !down_done {
                        self.forward_block_weight(self.d_mlp_mid, ffn.down_proj, self.d_blk_out, m, intermediate_size, h)?;
                    }
                }
                (GpuFfnWeights::Dense(ffn), LayerFfnKind::DenseClampedRelu2 { intermediate_size }) => {
                    self.forward_block_weight(self.d_xn, ffn.gate_proj, self.d_mlp_gate, m, h, intermediate_size)?;
                    let ok_act = self.nv.launch_blocks_clamped_relu2(
                        self.d_mlp_gate,
                        self.d_mlp_mid,
                        m * intermediate_size,
                        self.cfg.ffn_clamp_scale,
                        self.stream,
                    )?;
                    if !ok_act {
                        return Err(BackendError::Device("blocks_clamped_relu2 unavailable".into()));
                    }
                    let down_done = match ffn.down_proj {
                        BlockWeight::Dense(DenseWeight::Bf16(dw)) => self.forward_bf16_single_fast(self.d_mlp_mid, dw, self.d_blk_out, m, h, intermediate_size)?,
                        _ => false,
                    };
                    if !down_done {
                        self.forward_block_weight(self.d_mlp_mid, ffn.down_proj, self.d_blk_out, m, intermediate_size, h)?;
                    }
                }
                (GpuFfnWeights::Dense(ffn), LayerFfnKind::DenseRelu2 { intermediate_size }) => {
                    self.forward_block_weight(self.d_xn, ffn.gate_proj, self.d_mlp_gate, m, h, intermediate_size)?;
                    if !self.nv.launch_blocks_relu2(self.d_mlp_gate, self.d_mlp_mid, m * intermediate_size, self.stream)? {
                        return Err(BackendError::Device("blocks_relu2 unavailable".into()));
                    }
                    self.forward_block_weight(self.d_mlp_mid, ffn.down_proj, self.d_blk_out, m, intermediate_size, h)?;
                }
                (
                    GpuFfnWeights::Moe(moe),
                    LayerFfnKind::RoutedMoe {
                        num_experts,
                        top_k,
                        intermediate_size,
                        ..
                    },
                ) => {
                    let is_geglu = matches!(self.cfg.ffn_activation, BlockFfnActivation::GeGlu);
                    let max_m = self.prefill_chunk as u32;
                    if let Some(ref pd) = moe.parallel_dense {
                        // B3 Gemma-4 Parallel Dense GeGLU Branch:
                        // d_xn already holds RMSNorm(d_h, pre_feedforward_layernorm).
                        let d_inter = self.cfg.layer_dense_intermediate(l) as u32;
                        self.forward_block_weight(self.d_xn, pd.gate_proj, self.d_mlp_gate, m, h, d_inter)?;
                        self.forward_block_weight(self.d_xn, pd.up_proj, self.d_mlp_up, m, h, d_inter)?;
                        if is_geglu {
                            self.nv.launch_g4_geglu(self.d_mlp_gate, self.d_mlp_up, self.d_mlp_mid, m * d_inter, self.stream)?;
                        } else {
                            self.nv.launch_swiglu(self.d_mlp_gate, self.d_mlp_up, self.d_mlp_mid, m * d_inter, self.stream)?;
                        }
                        self.forward_block_weight(self.d_mlp_mid, pd.down_proj, self.d_blk_out, m, d_inter, h)?;
                        if pd.post_ffn_norm_1 != 0 {
                            post_norm_blk.forward_gpu(&self.nv, self.d_blk_out, pd.post_ffn_norm_1, self.d_g4_dense_out, m, self.stream)?;
                        } else {
                            self.nv.drv.copy_dtod_async(self.d_g4_dense_out, self.d_blk_out, (m as usize) * (h as usize) * 4, self.stream)?;
                        }
                        // B3 Gemma4TextRouter: parameter-free RMSNorm(d_h) * H^-0.5 * router.scale -> router.proj
                        let root_size = 1.0f32 / (h as f32).sqrt();
                        let ok_rp = self.nv.launch_blocks_gemma4_router_prep(
                            self.d_h,
                            moe.router_scale_bf16,
                            self.d_xn,
                            m,
                            h,
                            self.cfg.rms_norm_eps,
                            root_size,
                            self.stream,
                        )?;
                        if !ok_rp {
                            return Err(BackendError::Device("blocks_gemma4_router_prep unavailable".into()));
                        }
                        DenseLinearBlock::new(h, num_experts).forward_gpu(
                            &self.nv,
                            self.d_xn,
                            DenseWeight::Bf16(moe.router_w_bf16),
                            self.d_moe_logits,
                            m,
                            false,
                            self.stream,
                        )?;
                        let ok_r = self.nv.launch_blocks_moe_router_softmax_topk_scaled(
                            self.d_moe_logits,
                            moe.per_expert_scale_f32,
                            self.d_moe_eids,
                            self.d_moe_ewts,
                            m,
                            num_experts,
                            top_k,
                            self.cfg.norm_topk_prob,
                            self.stream,
                        )?;
                        if !ok_r {
                            return Err(BackendError::Device("blocks_moe_router_softmax_topk_scaled unavailable".into()));
                        }
                        // Expert input: RMSNorm(d_h, pre_feedforward_layernorm_2)
                        let exp_in_norm = if pd.pre_ffn_norm_2 != 0 { pd.pre_ffn_norm_2 } else { lw.mlp_norm };
                        norm_blk.forward_gpu(&self.nv, self.d_h, exp_in_norm, self.d_xn, m, self.stream)?;
                    } else {
                        let d_routed_src = if lw.shortcut_norm != 0 {
                            self.d_h_pre_shortcut
                        } else {
                            self.d_xn
                        };
                        DenseLinearBlock::new(h, num_experts).forward_gpu(
                            &self.nv,
                            d_routed_src,
                            DenseWeight::Bf16(moe.router_w_bf16),
                            self.d_moe_logits,
                            m,
                            false,
                            self.stream,
                        )?;
                        let ok_r = match self.cfg.moe_scoring {
                            BlockMoeScoring::Softmax => {
                                if moe.per_expert_scale_f32 != 0 {
                                    self.nv.launch_blocks_moe_router_softmax_topk_scaled(
                                        self.d_moe_logits,
                                        moe.per_expert_scale_f32,
                                        self.d_moe_eids,
                                        self.d_moe_ewts,
                                        m,
                                        num_experts,
                                        top_k,
                                        self.cfg.norm_topk_prob,
                                        self.stream,
                                    )?
                                } else {
                                    self.nv.launch_blocks_moe_router_softmax_topk(
                                        self.d_moe_logits,
                                        self.d_moe_eids,
                                        self.d_moe_ewts,
                                        m,
                                        num_experts,
                                        top_k,
                                        self.cfg.norm_topk_prob,
                                        self.stream,
                                    )?
                                }
                            }
                            BlockMoeScoring::Sigmoid => {
                                if self.cfg.moe_n_group <= 1
                                    && (self.cfg.moe_router_bias_on_logits
                                        || self.cfg.megatron_naming
                                        || (self.cfg.nemotron_naming && self.cfg.norm_topk_prob))
                                {
                                    self.nv.launch_blocks_moe_router_sigmoid_bias_topk(
                                        self.d_moe_logits,
                                        moe.router_bias_f32,
                                        self.d_moe_eids,
                                        self.d_moe_ewts,
                                        m,
                                        num_experts,
                                        top_k,
                                        self.cfg.moe_routed_scaling_factor,
                                        self.cfg.moe_router_bias_on_logits,
                                        self.stream,
                                    )?
                                } else {
                                    self.nv.launch_blocks_moe_router_grouped_sigmoid_topk(
                                        self.d_moe_logits,
                                        moe.router_bias_f32,
                                        self.d_moe_eids,
                                        self.d_moe_ewts,
                                        m,
                                        num_experts,
                                        top_k,
                                        self.cfg.moe_n_group as u32,
                                        self.cfg.moe_topk_group as u32,
                                        self.cfg.norm_topk_prob,
                                        self.cfg.moe_routed_scaling_factor,
                                        self.stream,
                                    )?
                                }
                            }
                        };
                        if !ok_r {
                            return Err(BackendError::Device(
                                "BlockEngine GPU MoE router kernel unavailable".into(),
                            ));
                        }
                    }
                    let d_routed_in_full = if lw.shortcut_norm != 0 {
                        self.d_h_pre_shortcut
                    } else {
                        self.d_xn
                    };
                    let (d_exp_in, d_exp_out, exp_dim_u32) = if let Some(lat_down) = moe.latent_down {
                        let l_dim = moe.latent_dim as u32;
                        self.forward_block_weight(d_routed_in_full, lat_down, self.d_moe_lat_in, m, h, l_dim)?;
                        (self.d_moe_lat_in, self.d_moe_lat_out, l_dim)
                    } else {
                        (d_routed_in_full, self.d_blk_out, h)
                    };
                    let ok_m = match moe.format {
                        GpuMoeSlabFormat::Bf16 { off_gw, off_uw, off_dw } => {
                            self.nv.launch_blocks_moe_bf16_grouped(
                                d_exp_in,
                                moe.d_slab,
                                self.d_moe_eids,
                                self.d_moe_ewts,
                                self.d_moe_pairs,
                                self.d_moe_bwts,
                                self.d_moe_cnt,
                                self.d_moe_act,
                                self.d_moe_tmp,
                                d_exp_out,
                                moe.exp_stride,
                                off_gw,
                                off_uw,
                                off_dw,
                                m,
                                max_m,
                                num_experts,
                                top_k,
                                exp_dim_u32,
                                intermediate_size,
                                is_geglu,
                                self.stream,
                            )?
                        }
                        GpuMoeSlabFormat::Fp8B128 {
                            off_gw,
                            off_gs,
                            off_uw,
                            off_us,
                            off_dw,
                            off_ds,
                        } => self.nv.launch_blocks_moe_fp8_b128_grouped(
                            d_exp_in,
                            moe.d_slab,
                            self.d_moe_eids,
                            self.d_moe_ewts,
                            self.d_moe_pairs,
                            self.d_moe_bwts,
                            self.d_moe_cnt,
                            self.d_moe_act,
                            self.d_moe_tmp,
                            d_exp_out,
                            moe.exp_stride,
                            off_gw,
                            off_gs,
                            off_uw,
                            off_us,
                            off_dw,
                            off_ds,
                            m,
                            max_m,
                            num_experts,
                            top_k,
                            exp_dim_u32,
                            intermediate_size,
                            is_geglu,
                            self.stream,
                        )?,
                        GpuMoeSlabFormat::NvFp4 {
                            d_scale2,
                            off_gw,
                            off_gs,
                            off_uw,
                            off_us,
                            off_dw,
                            off_ds,
                        } => self.nv.launch_blocks_moe_nvfp4_compact_grouped(
                            d_exp_in,
                            moe.d_slab,
                            d_scale2,
                            self.d_moe_eids,
                            self.d_moe_ewts,
                            self.d_moe_pairs,
                            self.d_moe_bwts,
                            self.d_moe_cnt,
                            self.d_moe_act,
                            self.d_moe_tmp,
                            d_exp_out,
                            moe.exp_stride,
                            off_gw,
                            off_gs,
                            off_uw,
                            off_us,
                            off_dw,
                            off_ds,
                            m,
                            max_m,
                            num_experts,
                            top_k,
                            exp_dim_u32,
                            intermediate_size,
                            self.stream,
                        )?,
                        GpuMoeSlabFormat::MxFp4 {
                            off_gw,
                            off_gs,
                            off_uw,
                            off_us,
                            off_dw,
                            off_ds,
                        } => self.nv.launch_blocks_moe_mxfp4_grouped(
                            d_exp_in,
                            moe.d_slab,
                            self.d_moe_eids,
                            self.d_moe_ewts,
                            self.d_moe_pairs,
                            self.d_moe_bwts,
                            self.d_moe_cnt,
                            self.d_moe_act,
                            self.d_moe_tmp,
                            d_exp_out,
                            moe.exp_stride,
                            off_gw,
                            off_gs,
                            off_uw,
                            off_us,
                            off_dw,
                            off_ds,
                            m,
                            max_m,
                            num_experts,
                            top_k,
                            exp_dim_u32,
                            intermediate_size,
                            is_geglu,
                            self.stream,
                        )?,
                        GpuMoeSlabFormat::MxFp4SiTu {
                            off_gw,
                            off_gs,
                            off_uw,
                            off_us,
                            off_dw,
                            off_ds,
                        } => self.nv.launch_blocks_moe_mxfp4_situ_glu(
                            d_exp_in,
                            moe.d_slab,
                            self.d_moe_eids,
                            self.d_moe_ewts,
                            self.d_moe_act,
                            d_exp_out,
                            moe.exp_stride,
                            off_gw,
                            off_gs,
                            off_uw,
                            off_us,
                            off_dw,
                            off_ds,
                            m,
                            exp_dim_u32,
                            intermediate_size,
                            top_k,
                            self.cfg.situ_beta,
                            self.cfg.situ_linear_beta,
                            self.stream,
                        )?,
                        GpuMoeSlabFormat::MxFp4Relu2 {
                            off_w1,
                            off_w1s,
                            off_w2,
                            off_w2s,
                        } => self.nv.launch_blocks_moe_mxfp4_relu2_grouped(
                            d_exp_in,
                            moe.d_slab,
                            self.d_moe_eids,
                            self.d_moe_ewts,
                            self.d_moe_pairs,
                            self.d_moe_bwts,
                            self.d_moe_cnt,
                            self.d_moe_act,
                            self.d_moe_tmp,
                            d_exp_out,
                            moe.exp_stride,
                            off_w1,
                            off_w1s,
                            off_w2,
                            off_w2s,
                            m,
                            max_m,
                            num_experts,
                            top_k,
                            exp_dim_u32,
                            intermediate_size,
                            self.cfg.ffn_clamp_scale,
                            self.stream,
                        )?,
                        GpuMoeSlabFormat::Bf16Relu2ZeroSkip { off_up, off_down_t } => {
                            self.nv.launch_blocks_moe_bf16_relu2_zero_skip(
                                d_exp_in,
                                moe.d_slab,
                                self.d_moe_eids,
                                self.d_moe_ewts,
                                self.d_moe_act,
                                d_exp_out,
                                moe.exp_stride,
                                off_up,
                                off_down_t,
                                m,
                                exp_dim_u32,
                                intermediate_size,
                                top_k,
                                self.stream,
                            )?
                        }
                        GpuMoeSlabFormat::NvFp4Relu2ZeroSkip {
                            d_scale2,
                            off_uw,
                            off_us,
                            off_dw_t,
                            off_ds_t,
                        } => self.nv.launch_blocks_moe_nvfp4_relu2_zero_skip(
                            d_exp_in,
                            moe.d_slab,
                            d_scale2,
                            self.d_moe_eids,
                            self.d_moe_ewts,
                            self.d_moe_act,
                            d_exp_out,
                            moe.exp_stride,
                            off_uw,
                            off_us,
                            off_dw_t,
                            off_ds_t,
                            m,
                            exp_dim_u32,
                            intermediate_size,
                            top_k,
                            self.stream,
                        )?,
                    };
                    if !ok_m {
                        return Err(BackendError::Device(
                            "BlockEngine GPU MoE expert kernel unavailable".into(),
                        ));
                    }
                    if let Some(lat_up) = moe.latent_up {
                        let l_dim = moe.latent_dim as u32;
                        let d_lat_src = if moe.latent_norm != 0 {
                            let lat_norm_blk = RmsNormBlock::new(l_dim, self.cfg.rms_norm_eps, self.cfg.norm_kind);
                            lat_norm_blk.forward_gpu(&self.nv, self.d_moe_lat_out, moe.latent_norm, self.d_moe_lat_norm, m, self.stream)?;
                            self.d_moe_lat_norm
                        } else {
                            self.d_moe_lat_out
                        };
                        self.forward_block_weight(d_lat_src, lat_up, self.d_blk_out, m, l_dim, h)?;
                    }
                    if let Some(ref pd) = moe.parallel_dense {
                        if pd.post_ffn_norm_2 != 0 {
                            post_norm_blk.forward_gpu(&self.nv, self.d_blk_out, pd.post_ffn_norm_2, self.d_xn, m, self.stream)?;
                            norm_blk.residual_add_gpu(&self.nv, self.d_g4_dense_out, self.d_xn, self.d_blk_out, m, self.stream)?;
                        } else {
                            norm_blk.residual_add_gpu(&self.nv, self.d_g4_dense_out, self.d_blk_out, self.d_blk_out, m, self.stream)?;
                        }
                    } else if let Some(ref sh) = moe.shared {
                        let sh_inter = self.cfg.shared_expert_intermediate_size as u32;
                        if let Some(sh_up) = sh.up_proj {
                            self.forward_block_weight(self.d_xn, sh.gate_proj, self.d_mlp_gate, m, h, sh_inter)?;
                            self.forward_block_weight(self.d_xn, sh_up, self.d_mlp_up, m, h, sh_inter)?;
                            if matches!(self.cfg.ffn_activation, BlockFfnActivation::SiTuGlu) {
                                if !self.nv.launch_blocks_situ_glu(
                                    self.d_mlp_gate,
                                    self.d_mlp_up,
                                    self.d_mlp_mid,
                                    m * sh_inter,
                                    self.cfg.situ_beta,
                                    self.cfg.situ_linear_beta,
                                    self.stream,
                                )? {
                                    return Err(BackendError::Device("blocks_situ_glu (shared) unavailable".into()));
                                }
                            } else if is_geglu {
                                self.nv.launch_g4_geglu(self.d_mlp_gate, self.d_mlp_up, self.d_mlp_mid, m * sh_inter, self.stream)?;
                            } else {
                                self.nv.launch_swiglu(self.d_mlp_gate, self.d_mlp_up, self.d_mlp_mid, m * sh_inter, self.stream)?;
                            }
                        } else {
                            self.forward_block_weight(self.d_xn, sh.gate_proj, self.d_mlp_gate, m, h, sh_inter)?;
                            let ok_sa = if matches!(self.cfg.ffn_activation, BlockFfnActivation::Relu2) {
                                self.nv.launch_blocks_relu2(self.d_mlp_gate, self.d_mlp_mid, m * sh_inter, self.stream)?
                            } else {
                                self.nv.launch_blocks_clamped_relu2(
                                    self.d_mlp_gate,
                                    self.d_mlp_mid,
                                    m * sh_inter,
                                    self.cfg.ffn_clamp_scale,
                                    self.stream,
                                )?
                            };
                            if !ok_sa {
                                return Err(BackendError::Device("blocks_relu2 (shared) unavailable".into()));
                            }
                        }
                        self.forward_block_weight(self.d_mlp_mid, sh.down_proj, self.d_shared_out, m, sh_inter, h)?;
                        if sh.scalar_gate != 0 {
                            DenseLinearBlock::new(h, 1).forward_gpu(&self.nv, self.d_xn, DenseWeight::Bf16(sh.scalar_gate), self.d_shared_gate, m, false, self.stream)?;
                            let ok_s = self.nv.launch_blocks_moe_sigmoid_scale_add(
                                self.d_shared_out,
                                self.d_shared_gate,
                                self.d_blk_out,
                                m,
                                h,
                                self.stream,
                            )?;
                            if !ok_s {
                                return Err(BackendError::Device("blocks_moe_sigmoid_scale_add unavailable".into()));
                            }
                        } else {
                            norm_blk.residual_add_gpu(&self.nv, self.d_blk_out, self.d_shared_out, self.d_blk_out, m, self.stream)?;
                        }
                    }
                }
                _ => unreachable!("BlockEngine FFN/spec mismatch"),
            }
            let ffn_delta = if lw.post_ffn_norm != 0 {
                post_norm_blk.forward_gpu(&self.nv, self.d_blk_out, lw.post_ffn_norm, self.d_xn, m, self.stream)?;
                self.d_xn
            } else {
                self.d_blk_out
            };
            if let Some(ref ar) = self.attn_res {
                self.nv.drv.copy_dtod_async(
                    ar.d_pending_delta,
                    ffn_delta,
                    (m as usize) * (h as usize) * 4,
                    self.stream,
                )?;
                has_ar_delta = true;
            } else if let Some(ref wr) = lw.wide_res {
                let ok = self.nv.launch_blocks_wide_residual_write(
                    self.d_h_wide,
                    ffn_delta,
                    wr.ffn_retain,
                    wr.ffn_write,
                    m,
                    w_streams,
                    h,
                    self.stream,
                )?;
                if !ok {
                    return Err(BackendError::Device("blocks_wide_residual_write unavailable".into()));
                }
            } else if self.cfg.layernorm_mlp_alpha != 1.0 || self.cfg.layernorm_mlp_beta != 1.0 {
                let ok_sr = self.nv.launch_blocks_scaled_residual_add(
                    self.d_h,
                    ffn_delta,
                    self.d_h,
                    self.cfg.layernorm_mlp_alpha,
                    self.cfg.layernorm_mlp_beta,
                    m * h,
                    self.stream,
                )?;
                if !ok_sr {
                    return Err(BackendError::Device("blocks_scaled_residual_add (mlp) unavailable".into()));
                }
            } else {
                norm_blk.residual_add_gpu(&self.nv, self.d_h, ffn_delta, self.d_h, m, self.stream)?;
            }
            }
            // B3 Gemma-4 Per-Layer Embedding (PLE) residual injection
            if let Some(ref ple) = lw.ple {
                let d_ple = self.cfg.hidden_size_per_layer_input as u32;
                self.forward_block_weight(self.d_h, ple.input_gate, self.d_ple_gate, m, h, d_ple)?;
                let ok_pg = self.nv.launch_blocks_ple_gelu_mul(
                    self.d_ple_gate,
                    self.d_ple_in,
                    self.d_ple_mid,
                    m,
                    self.cfg.num_hidden_layers as u32,
                    l as u32,
                    d_ple,
                    self.stream,
                )?;
                if !ok_pg {
                    return Err(BackendError::Device("blocks_ple_gelu_mul unavailable".into()));
                }
                self.forward_block_weight(self.d_ple_mid, ple.projection, self.d_blk_out, m, d_ple, h)?;
                if ple.post_norm != 0 {
                    post_norm_blk.forward_gpu(&self.nv, self.d_blk_out, ple.post_norm, self.d_xn, m, self.stream)?;
                    norm_blk.residual_add_gpu(&self.nv, self.d_h, self.d_xn, self.d_h, m, self.stream)?;
                } else {
                    norm_blk.residual_add_gpu(&self.nv, self.d_h, self.d_blk_out, self.d_h, m, self.stream)?;
                }
            }
            // B3 Gemma-4 per-layer residual scalar
            if lw.layer_scalar != 1.0 {
                let ok_ls = self.nv.launch_blocks_vec_scale_inplace(self.d_h, m * h, lw.layer_scalar, self.stream)?;
                if !ok_ls {
                    return Err(BackendError::Device("blocks_vec_scale_inplace unavailable".into()));
                }
            }
            if let Some(ref mut dumps) = layer_dumps {
                self.nv.drv.sync_stream(self.stream)?;
                let mut hbuf = vec![0.0f32; (m as usize) * (h as usize)];
                let d_dump = self.attn_res.as_ref().map(|ar| ar.d_pending_delta).unwrap_or(self.d_h);
                self.nv.drv.download(d_dump, &mut hbuf)?;
                dumps.push(hbuf);
            }
        }

        if let Some(ref ar) = self.attn_res {
            let delta_ptr = if has_ar_delta { ar.d_pending_delta } else { 0 };
            let ok_ar = self.nv.launch_blocks_attn_res(
                ar.d_prefix,
                delta_ptr,
                ar.d_blocks,
                ar.output_norm,
                ar.output_proj,
                0,
                self.d_h,
                m,
                h,
                ar.max_blocks as u32,
                ar.max_blocks as u32,
                u32::MAX,
                self.cfg.rms_norm_eps,
                self.stream,
            )?;
            if !ok_ar {
                return Err(BackendError::Device("blocks_attn_res (output) unavailable".into()));
            }
        }

        if let Some(ref lg) = self.loop_glm {
            if lg.schedule.coda == 0 {
                let ok_cb = self.nv.launch_blocks_glm_loop_commit_blend(
                    lg.d_cyc_in,
                    self.d_h,
                    lg.d_beta,
                    self.d_h,
                    m,
                    h,
                    self.stream,
                )?;
                if !ok_cb {
                    return Err(BackendError::Device("blocks_glm_loop_commit_blend (coda=0) unavailable".into()));
                }
            }
        }

        if self.d_final_wide_read != 0 && self.d_h_wide != 0 {
            let ok = self.nv.launch_blocks_wide_residual_read(
                self.d_h_wide,
                self.d_final_wide_read,
                self.d_h,
                m,
                w_streams,
                h,
                self.stream,
            )?;
            if !ok {
                return Err(BackendError::Device("blocks_wide_residual_read (final) unavailable".into()));
            }
        }

        if compute_logits {
            // Prefill computes logits strictly on the final token row (lm_m = 1 <= BLOCK_MAX_BATCH),
            // keeping d_logits, d_am_vals, and d_am_idxs strictly in-bounds for any prefill chunk.
            let (lm_src, lm_m) = if !is_batched && m > 1 {
                (self.d_h + (((m as usize - 1) * (h as usize) * 4) as u64), 1u32)
            } else {
                (self.d_h, m)
            };
            if self.d_final_norm_f32 != 0 {
                if !self.nv.launch_blocks_ergo_rmsnorm_f32(
                    lm_src,
                    self.d_final_norm_f32,
                    self.d_xn,
                    lm_m,
                    h,
                    self.cfg.rms_norm_eps,
                    self.stream,
                )? {
                    return Err(BackendError::Device("blocks_ergo_rmsnorm_f32 (final) unavailable".into()));
                }
            } else {
                final_norm_blk.forward_gpu(&self.nv, lm_src, self.d_final_norm, self.d_xn, lm_m, self.stream)?;
            }
            let pad_v = self.cfg.padded_vocab_size as u32;
            let real_v = self.cfg.vocab_size as u32;
            let needs_fused_post = self.cfg.output_multiplier != 1.0
                || pad_v > real_v
                || self.cfg.final_logit_softcap > 0.0;
            if let Some(lm_q) = self.lm_head_quant {
                self.forward_block_weight(self.d_xn, lm_q, self.d_logits, lm_m, h, real_v)?;
            } else if !self.forward_bf16_single_fast(self.d_xn, self.d_lm_head_bf16, self.d_logits, lm_m, pad_v, h)? {
                let lm_blk = LmHeadBlock::new(real_v, h, 0.0);
                lm_blk.forward_bf16_padded_gpu(&self.nv, self.d_xn, self.d_lm_head_bf16, self.d_logits, lm_m, pad_v, self.stream)?;
            }
            if needs_fused_post {
                self.nv.launch_block_softcap_scale_mask(
                    self.d_logits,
                    self.cfg.output_multiplier,
                    self.cfg.final_logit_softcap,
                    real_v,
                    pad_v,
                    lm_m,
                    self.stream,
                )?;
            }
            self.nv.launch_q4_argmax_part64(
                self.d_logits,
                self.d_am_vals,
                self.d_am_idxs,
                lm_m,
                pad_v,
                self.stream,
            )?;
        }
        Ok(())
    }

    fn run_layer_stack(
        &self,
        m: u32,
        is_batched: bool,
        compute_logits: bool,
        prefill_sid: usize,
    ) -> Result<(), BackendError> {
        self.run_layer_stack_impl(m, is_batched, compute_logits, prefill_sid, None)
    }

    /// Run a single-chunk prefill on slot 0 and return `(embed_hidden, per_layer_hidden, final_logits)`
    /// for Factory F2 `scripts/layer_diff.py` layer-by-layer parity verification against PyTorch.
    pub fn eval_layer_dumps(
        &mut self,
        prompt_tokens: &[u32],
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>, Vec<f32>), BackendError> {
        if prompt_tokens.is_empty() || prompt_tokens.len() > self.prefill_chunk {
            return Err(BackendError::Shape(format!(
                "eval_layer_dumps requires 1..={} tokens, got {}",
                self.prefill_chunk,
                prompt_tokens.len()
            )));
        }
        let m = prompt_tokens.len();
        self.batch_reset_slot(0)?;
        if let Some(ref mut kv) = self.paged_kv {
            kv.ensure_tokens(&self.nv, 0, m, self.stream)?;
        }
        self.nv.set_exec_phase(ExecPhase::Prefill);
        self.gather_embeddings_gpu(prompt_tokens)?;
        self.nv.drv.sync_stream(self.stream)?;
        let mut embed_out = vec![0.0f32; m * self.cfg.hidden_size];
        self.nv.drv.download(self.d_h, &mut embed_out)?;
        self.batch_table.upload_step_meta(&self.nv, &[0], self.stream)?;
        let mut layer_outs = Vec::with_capacity(self.layers.len());
        self.run_layer_stack_impl(m as u32, false, true, 0, Some(&mut layer_outs))?;
        self.batch_table.slot_pos[0] = m;
        self.nv.drv.sync_stream(self.stream)?;
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        self.nv.drv.download(self.d_logits, &mut logits)?;
        Ok((embed_out, layer_outs, logits))
    }

    /// Multi-chunk last-token layer dump compatible with `cocoon-serve --eval-dump-layers` and `scripts/layer_diff.py`
    /// at arbitrary prompt lengths (including SWA boundaries 2047/2048/2049 and 8K+).
    #[allow(clippy::type_complexity)]
    pub fn eval_next_token_logits_with_layer_dump(
        &mut self,
        prompt_tokens: &[u32],
    ) -> Result<(Vec<f32>, Vec<(String, Vec<f32>)>), BackendError> {
        if prompt_tokens.is_empty() {
            return Err(BackendError::Shape("Empty prompt".into()));
        }
        self.batch_reset_slot(0)?;
        let h = self.cfg.hidden_size;
        let mut off = 0usize;
        let mut dumps: Vec<(String, Vec<f32>)> = Vec::with_capacity(self.layers.len() + 3);
        while off < prompt_tokens.len() {
            let take = self.prefill_chunk.min(prompt_tokens.len() - off);
            let is_last = off + take == prompt_tokens.len();
            let pos = self.batch_table.slot_pos[0];
            if let Some(ref mut kv) = self.paged_kv {
                kv.ensure_tokens(&self.nv, 0, pos + take, self.stream)?;
            }
            self.nv.set_exec_phase(ExecPhase::Prefill);
            self.gather_embeddings_gpu(&prompt_tokens[off..off + take])?;
            self.batch_table.upload_step_meta(&self.nv, &[0], self.stream)?;
            if is_last {
                self.nv.drv.sync_stream(self.stream)?;
                let mut emb_last = vec![0.0f32; h];
                let last_off = ((take - 1) * h * 4) as u64;
                self.nv.drv.download(self.d_h + last_off, &mut emb_last)?;
                dumps.push(("embed".to_string(), emb_last));
                let mut layer_outs = Vec::with_capacity(self.layers.len());
                self.run_layer_stack_impl(take as u32, false, true, 0, Some(&mut layer_outs))?;
                for (li, full_row) in layer_outs.into_iter().enumerate() {
                    let start = (take - 1) * h;
                    dumps.push((format!("layer_{li}"), full_row[start..start + h].to_vec()));
                }
                self.nv.drv.sync_stream(self.stream)?;
                let mut fn_out = vec![0.0f32; h];
                self.nv.drv.download(self.d_xn, &mut fn_out)?;
                dumps.push(("final_norm".to_string(), fn_out));
            } else {
                self.run_layer_stack(take as u32, false, false, 0)?;
            }
            self.batch_table.slot_pos[0] = pos + take;
            off += take;
        }
        self.nv.drv.sync_stream(self.stream)?;
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        self.nv.drv.download(self.d_logits, &mut logits)?;
        dumps.push(("logits".to_string(), logits.clone()));
        Ok((logits, dumps))
    }

    pub fn batch_prefill_chunk_sampled(
        &mut self,
        sid: usize,
        tokens: &[u32],
        compute_logits: bool,
        spec: SampleSpec,
        step_idx: u64,
    ) -> Result<Option<SampledToken>, BackendError> {
        if tokens.is_empty() {
            return Ok(None);
        }
        let m = tokens.len();
        let pos = self.batch_table.slot_pos[sid];
        if let Some(ref mut kv) = self.paged_kv {
            kv.ensure_tokens(&self.nv, sid, pos + m, self.stream)?;
        }
        self.nv.set_exec_phase(ExecPhase::Prefill);
        self.gather_embeddings_gpu(tokens)?;
        self.batch_table.upload_step_meta(&self.nv, &[sid], self.stream)?;
        self.run_layer_stack(m as u32, false, compute_logits, sid)?;
        self.batch_table.slot_pos[sid] = pos + m;
        if self.plan.num_linear_layers == 0 && sid < self.slot_tokens.len() {
            if self.slot_tokens[sid].len() == pos {
                self.slot_tokens[sid].extend_from_slice(tokens);
                if let Some(ref mut kv) = self.paged_kv {
                    let _ = kv.register_prefix_blocks(sid, &self.slot_tokens[sid]);
                }
            }
        }
        if !compute_logits {
            return Ok(None);
        }
        let toks = self.sampler.sample_batch(
            &self.nv,
            self.stream,
            self.d_logits,
            self.d_am_vals,
            self.d_am_idxs,
            self.cfg.padded_vocab_size,
            &[spec],
            &[step_idx],
        )?;
        Ok(toks.into_iter().next())
    }

    pub fn batch_step_sampled(
        &mut self,
        sids: &[usize],
        tokens: &[u32],
        specs: &[SampleSpec],
        step_idxs: &[u64],
    ) -> Result<Vec<SampledToken>, BackendError> {
        let b = sids.len();
        if b == 0 || b != tokens.len() {
            return Err(BackendError::Shape("BlockEngine invalid batch_step_sampled len".into()));
        }
        for &sid in sids {
            let next_pos = self.batch_table.slot_pos[sid] + 1;
            if let Some(ref mut kv) = self.paged_kv {
                kv.ensure_tokens(&self.nv, sid, next_pos, self.stream)?;
            }
        }
        self.nv.set_exec_phase(ExecPhase::Decode);
        self.gather_embeddings_gpu(tokens)?;
        self.batch_table.upload_step_meta(&self.nv, sids, self.stream)?;
        let use_g = self.use_graphs && b < self.batch_table.decode_graphs.len();
        if use_g {
            if self.batch_table.decode_graphs[b].is_none() {
                self.nv.drv.sync_stream(self.stream)?;
                self.nv.drv.begin_capture(self.stream)?;
                let cap_res = self.run_layer_stack(b as u32, true, true, 0);
                let graph = self.nv.drv.end_capture(self.stream)?;
                cap_res?;
                let exec = self.nv.drv.instantiate_graph(graph)?;
                self.nv.drv.destroy_graph(graph);
                self.batch_table.decode_graphs[b] = Some(exec);
            }
            self.nv
                .drv
                .launch_graph(self.batch_table.decode_graphs[b].unwrap(), self.stream)?;
        } else {
            self.run_layer_stack(b as u32, true, true, 0)?;
        }
        for &sid in sids {
            self.batch_table.slot_pos[sid] += 1;
        }
        self.sampler.sample_batch(
            &self.nv,
            self.stream,
            self.d_logits,
            self.d_am_vals,
            self.d_am_idxs,
            self.cfg.padded_vocab_size,
            specs,
            step_idxs,
        )
    }

    pub fn eval_next_token_logits(&mut self, prompt_tokens: &[u32]) -> Result<Vec<f32>, BackendError> {
        if prompt_tokens.is_empty() {
            return Err(BackendError::Shape("Empty prompt".into()));
        }
        self.batch_reset_slot(0)?;
        let mut off = 0usize;
        while off < prompt_tokens.len() {
            let take = self.prefill_chunk.min(prompt_tokens.len() - off);
            let is_last = off + take == prompt_tokens.len();
            let _ = self.batch_prefill_chunk_sampled(0, &prompt_tokens[off..off + take], is_last, SampleSpec::default(), 0)?;
            off += take;
        }
        self.nv.drv.sync_stream(self.stream)?;
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        self.nv.drv.download(self.d_logits, &mut logits)?;
        Ok(logits)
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
            return Err(BackendError::Shape("Empty prompt".into()));
        }
        let t_prefill = Instant::now();
        self.batch_reset_slot(0)?;
        let spec = params.sample_spec();
        let mut first_tok: Option<SampledToken> = None;
        let mut off = 0usize;
        while off < prompt_tokens.len() {
            let take = self.prefill_chunk.min(prompt_tokens.len() - off);
            let is_last = off + take == prompt_tokens.len();
            first_tok = self.batch_prefill_chunk_sampled(0, &prompt_tokens[off..off + take], is_last, spec, 0)?;
            off += take;
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let mut stats = GenStats {
            prompt_tokens: prompt_tokens.len(),
            prefill_ms,
            prefill_tok_s: if prefill_ms > 0.0 {
                (prompt_tokens.len() as f64) / (prefill_ms / 1000.0)
            } else {
                0.0
            },
            ..GenStats::default()
        };
        let t_dec = Instant::now();
        let mut cur = match first_tok {
            Some(t) => t,
            None => return Ok(stats),
        };
        for step in 0..params.max_new_tokens {
            stats.generated_tokens += 1;
            let stop = cur.token_id == self.cfg.eos_token_id
                || cur.token_id == self.cfg.pad_eos_token_id
                || self.cfg.extra_eos_token_id == Some(cur.token_id)
                || params.stop_token_ids.contains(&cur.token_id);
            if stop || !on_token(cur.clone()) || step + 1 >= params.max_new_tokens {
                break;
            }
            let next = self.batch_step_sampled(&[0], &[cur.token_id], &[spec], &[(step + 1) as u64])?;
            cur = next.into_iter().next().unwrap();
        }
        stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        stats.decode_tok_s = if stats.decode_ms > 0.0 {
            (stats.generated_tokens as f64) / (stats.decode_ms / 1000.0)
        } else {
            0.0
        };
        Ok(stats)
    }

    pub fn generate_batch(
        &mut self,
        reqs: &[(&[u32], usize, &[u32])],
    ) -> Result<(Vec<BatchGenResult>, f64), BackendError> {
        let t0 = Instant::now();
        let mut results = Vec::with_capacity(reqs.len());
        for &(prompt, max_toks, stops) in reqs {
            let mut out_toks = Vec::with_capacity(max_toks);
            let mut params = GenParams::default();
            params.max_new_tokens = max_toks;
            params.stop_token_ids = stops.to_vec();
            let st = self.generate(prompt, &params, |tid| {
                out_toks.push(tid);
                true
            })?;
            results.push(BatchGenResult {
                token_ids: out_toks,
                prefill_ms: st.prefill_ms,
                decode_ms: st.decode_ms,
            });
        }
        Ok((results, t0.elapsed().as_secs_f64() * 1000.0))
    }
}

/// O(1) IEEE FP8 E4M3FN round-to-nearest-even encoder matching vLLM `quantize_weight_to_mxfp8`.
#[inline]
fn f32_to_e4m3fn_byte(v: f32) -> u8 {
    if !v.is_finite() {
        return 0x7F;
    }
    let sign = ((v.to_bits() >> 24) & 0x80) as u8;
    let av = v.abs().min(448.0);
    if av == 0.0 {
        return sign;
    }
    let bits = av.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x7F_FFFF;
    if exp < -9 {
        return if av > 2.0f32.powi(-10) { sign | 1 } else { sign };
    }
    if exp < -6 {
        let m = (av * 512.0f32).round_ties_even() as u32;
        return if m >= 8 { sign | (1 << 3) } else { sign | (m as u8) };
    }
    let round_bit = 1u32 << 19;
    let lsb = (mant >> 20) & 1;
    let rem = mant & ((1u32 << 20) - 1);
    let mut m3 = (mant >> 20) + u32::from(rem > round_bit || (rem == round_bit && lsb != 0));
    let mut eb = (exp + 7) as u32;
    if m3 >= 8 {
        m3 = 0;
        eb += 1;
    }
    if eb >= 15 && m3 >= 7 {
        return sign | 0x7E;
    }
    sign | (((eb as u8) << 3) | (m3 as u8))
}
