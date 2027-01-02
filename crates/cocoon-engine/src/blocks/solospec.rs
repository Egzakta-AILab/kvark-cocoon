//! Native W1 Block-Library `SoloSpec` Self-Speculation Engine (`blocks::solospec`, Amendment 10 SS-1/SS-2).
//!
//! Implements NVIDIA Research's two-pass `SoloSpec` (`nvidia/Qwen3.8-27B-SoloSpec`) as a reusable
//! block-library citizen with ZERO separate drafter KV cache (~176 MiB BF16 LoRA across all 64 layers):
//! - Rank-128 LoRA adapters (`lora_alpha = 256`, scale `2.0`) attached exclusively to `o_proj`
//!   (full attention layers) and `out_proj` (Gated DeltaNet linear attention layers).
//! - Soft top-K embedding carry from the unverified verifier tail into the next draft block
//!   (`width = 32`, `mask_token_id` for `<|fim_pad|>`).
//! - Draft pass activates the LoRA delta with bidirectional intra-block attention while leaving
//!   committed target KV and GDN recurrent states untouched.
//! - Verify pass runs with the LoRA adapter strictly OFF using the exact same target weights and
//!   kernels as speculation-off, guaranteeing 0-ULP bit-exact outputs (`Amendment 10 B2/B3`).
//! - Never copies third-party code; built from the published paper, `adapter_config.json`, and
//!   `litetree/config.json` specifications.

use crate::qwen4::ShardRepo;
use cocoon_core::BackendError;
use cocoon_format::crypto::sha256_hex;
use cocoon_format::json::parse_json;
use cocoon_format::safetensors::SafeDtype;
use cocoon_nv::driver::{CuDevicePtr, CuStream};
use cocoon_nv::CocoonNvBackend;
use std::fs;
use std::path::Path;

/// Default SoloSpec block width (`1` pending token + `31` masked/carried positions).
pub const SOLOSPEC_DEFAULT_WIDTH: usize = 32;
/// Default soft carry top-K embedding mix from unverified verifier tail.
pub const SOLOSPEC_CARRY_TOPK: usize = 8;

/// Parsed `adapter_config.json` + optional `litetree/config.json` metadata for a SoloSpec checkpoint.
#[derive(Debug, Clone)]
pub struct SoloSpecConfig {
    pub rank: usize,
    pub lora_alpha: f32,
    pub scale: f32,
    pub width: usize,
    pub mask_token_id: u32,
    pub num_layers: usize,
    pub in_features: usize,
    pub out_features: usize,
    pub has_litetree: bool,
    pub litetree_k: usize,
    pub litetree_depth: usize,
    pub litetree_r: usize,
    pub adapter_sha256: String,
    pub head_sha256: Option<String>,
}

/// Device-resident BF16 LoRA pair for one transformer layer (`o_proj` or `out_proj`).
#[derive(Debug, Clone, Copy)]
pub struct SoloSpecLayerLora {
    /// `lora_A`: BF16 `[rank, in_features]` (`[128, 6144]` on Qwen3.8-27B -> 1.50 MiB).
    pub d_lora_a: CuDevicePtr,
    /// `lora_B`: BF16 `[out_features, rank]` (`[5120, 128]` on Qwen3.8-27B -> 1.25 MiB).
    pub d_lora_b: CuDevicePtr,
    pub in_features: u32,
    pub out_features: u32,
}

/// Per-stream soft top-K carry buffer between verification and the next SoloSpec draft block.
#[derive(Debug, Clone)]
pub struct SoloSpecCarryState {
    pub width: usize,
    pub mask_token_id: u32,
    /// `carry_ids[pos][k]` for `pos in 0..width`, `k in 0..SOLOSPEC_CARRY_TOPK`.
    pub ids: Vec<[u32; SOLOSPEC_CARRY_TOPK]>,
    /// `carry_wts[pos][k]` (sums to `1.0` per position).
    pub wts: Vec<[f32; SOLOSPEC_CARRY_TOPK]>,
}

impl SoloSpecCarryState {
    pub fn new(width: usize, mask_token_id: u32) -> Self {
        let mut st = Self {
            width,
            mask_token_id,
            ids: vec![[mask_token_id; SOLOSPEC_CARRY_TOPK]; width],
            wts: vec![[0.0f32; SOLOSPEC_CARRY_TOPK]; width],
        };
        st.reset();
        st
    }

    pub fn reset(&mut self) {
        for p in 0..self.width {
            self.ids[p] = [self.mask_token_id; SOLOSPEC_CARRY_TOPK];
            self.wts[p] = [0.0f32; SOLOSPEC_CARRY_TOPK];
            self.wts[p][0] = 1.0;
        }
    }

    /// Shift unverified verifier tail logits `[count .. width - 1]` into positions `1 .. 1 + carry_len`
    /// using top-K softmax weights (with `mask_token_id` masked to `-inf`). Position `0` is set to `pending`.
    pub fn update_from_verifier_tail(
        &mut self,
        pending: u32,
        accepted: usize,
        verifier_logits_f32: &[f32],
        vocab_size: usize,
    ) {
        self.reset();
        self.ids[0][0] = pending;
        let count = 1 + accepted;
        if self.width <= count + 1 || vocab_size == 0 {
            return;
        }
        let carry_len = self.width - count - 1;
        for c in 0..carry_len {
            let src_row = count + c;
            let row_off = src_row * vocab_size;
            if row_off + vocab_size > verifier_logits_f32.len() {
                break;
            }
            let row = &verifier_logits_f32[row_off..row_off + vocab_size];
            let (top_ids, top_probs) = topk_softmax_mask(row, self.mask_token_id);
            self.ids[1 + c] = top_ids;
            self.wts[1 + c] = top_probs;
        }
    }

    /// Compute the weighted BF16->F32 mixed input embeddings `[width, hidden_size]` on CPU from
    /// the target model's BF16 embedding table (`[vocab_size, hidden_size]`).
    pub fn build_mixed_embeddings_f32(
        &self,
        embed_bf16: &[u16],
        hidden_size: usize,
        out_f32: &mut [f32],
    ) {
        debug_assert!(out_f32.len() >= self.width * hidden_size);
        let vocab_rows = embed_bf16.len() / hidden_size.max(1);
        for p in 0..self.width {
            let dst = &mut out_f32[p * hidden_size..(p + 1) * hidden_size];
            dst.fill(0.0);
            for k in 0..SOLOSPEC_CARRY_TOPK {
                let w = self.wts[p][k];
                if w == 0.0 {
                    continue;
                }
                let tid = (self.ids[p][k] as usize).min(vocab_rows.saturating_sub(1));
                let src = &embed_bf16[tid * hidden_size..(tid + 1) * hidden_size];
                if k == 0 && w == 1.0 {
                    for d in 0..hidden_size {
                        dst[d] = f32::from_bits((src[d] as u32) << 16);
                    }
                    break;
                }
                for d in 0..hidden_size {
                    let v = f32::from_bits((src[d] as u32) << 16);
                    dst[d] += v * w;
                }
            }
        }
    }
}

/// Deterministic top-8 softmax over one F32 logit row, excluding `mask_token_id`.
pub fn topk_softmax_mask(logits: &[f32], mask_token_id: u32) -> ([u32; SOLOSPEC_CARRY_TOPK], [f32; SOLOSPEC_CARRY_TOPK]) {
    let mut best_val = [f32::NEG_INFINITY; SOLOSPEC_CARRY_TOPK];
    let mut best_id = [0u32; SOLOSPEC_CARRY_TOPK];
    for (idx, &v) in logits.iter().enumerate() {
        if idx as u32 == mask_token_id || v.is_nan() {
            continue;
        }
        if v <= best_val[SOLOSPEC_CARRY_TOPK - 1] {
            continue;
        }
        let mut pos = SOLOSPEC_CARRY_TOPK - 1;
        while pos > 0 && v > best_val[pos - 1] {
            best_val[pos] = best_val[pos - 1];
            best_id[pos] = best_id[pos - 1];
            pos -= 1;
        }
        best_val[pos] = v;
        best_id[pos] = idx as u32;
    }
    let max_v = best_val[0];
    let mut exps = [0.0f32; SOLOSPEC_CARRY_TOPK];
    let mut sum = 0.0f32;
    for k in 0..SOLOSPEC_CARRY_TOPK {
        if best_val[k].is_finite() {
            let e = (best_val[k] - max_v).exp();
            exps[k] = e;
            sum += e;
        }
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for e in &mut exps {
        *e *= inv;
    }
    (best_id, exps)
}

/// Device-resident SoloSpec two-pass LoRA engine (one instance per loaded target model).
pub struct SoloSpecEngine {
    pub cfg: SoloSpecConfig,
    pub layers: Vec<Option<SoloSpecLayerLora>>,
    /// Scratch buffer `[max_width, rank]` F32 for intermediate `x @ lora_A^T`.
    d_lora_mid: CuDevicePtr,
    /// Constant per-row scale vector `[max_width]` F32 filled with `cfg.scale` (`lora_alpha / r`).
    d_scale_vec: CuDevicePtr,
    owned_ptrs: Vec<CuDevicePtr>,
    pub vram_bytes: usize,
}

fn f32_bytes_to_bf16_bytes(raw: &[u8]) -> Vec<u8> {
    let n = raw.len() / 4;
    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        let bits = u32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
        // IEEE round-to-nearest-even F32 -> BF16
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7FFF + lsb);
        let bf = (rounded >> 16) as u16;
        out.extend_from_slice(&bf.to_le_bytes());
    }
    out
}

impl SoloSpecEngine {
    pub fn drafter_id_label(&self) -> String {
        if self.cfg.has_litetree {
            format!("solospec_r{}_litetree", self.cfg.rank)
        } else {
            format!("solospec_r{}", self.cfg.rank)
        }
    }

    pub fn weights_sha256_str(&self) -> &str {
        &self.cfg.adapter_sha256
    }

    pub fn block_size(&self) -> usize {
        self.cfg.width
    }

    /// Load a SoloSpec PEFT adapter directory (`adapter_config.json`, `adapter_model.safetensors`,
    /// optional `litetree/config.json`) onto GPU in BF16 (~176 MiB for Qwen3.8-27B).
    pub fn load(
        nv: &CocoonNvBackend,
        dir: &Path,
        num_layers: usize,
        layer_is_linear: &[bool],
        mask_token_id: u32,
        width: usize,
    ) -> Result<Self, BackendError> {
        let cfg_path = dir.join("adapter_config.json");
        let cfg_raw = fs::read_to_string(&cfg_path)
            .map_err(|e| BackendError::Shape(format!("read {}: {e}", cfg_path.display())))?;
        let j = parse_json(&cfg_raw)
            .map_err(|e| BackendError::Shape(format!("parse {}: {e}", cfg_path.display())))?;
        let rank = j.get("r").and_then(|v| v.as_u64()).unwrap_or(128) as usize;
        let lora_alpha = j.get("lora_alpha").and_then(|v| v.as_f64()).unwrap_or(256.0) as f32;
        let scale = lora_alpha / (rank.max(1) as f32);

        let adapter_path = dir.join("adapter_model.safetensors");
        let adapter_bytes = fs::read(&adapter_path)
            .map_err(|e| BackendError::Shape(format!("read {}: {e}", adapter_path.display())))?;
        let adapter_sha256 = sha256_hex(&adapter_bytes);
        drop(adapter_bytes);

        let lt_cfg_path = dir.join("litetree").join("config.json");
        let lt_head_path = dir.join("litetree").join("head.safetensors");
        let (has_litetree, litetree_k, litetree_depth, litetree_r, head_sha256) =
            if lt_cfg_path.is_file() && lt_head_path.is_file() {
                let lt_raw = fs::read_to_string(&lt_cfg_path)
                    .map_err(|e| BackendError::Shape(format!("read {}: {e}", lt_cfg_path.display())))?;
                let lj = parse_json(&lt_raw)
                    .map_err(|e| BackendError::Shape(format!("parse {}: {e}", lt_cfg_path.display())))?;
                let k = lj.get("K").and_then(|v| v.as_u64()).unwrap_or(20) as usize;
                let depth = lj.get("depth").and_then(|v| v.as_u64()).unwrap_or(31) as usize;
                let r = lj.get("r").and_then(|v| v.as_u64()).unwrap_or(512) as usize;
                let hb = fs::read(&lt_head_path)
                    .map_err(|e| BackendError::Shape(format!("read {}: {e}", lt_head_path.display())))?;
                (true, k, depth, r, Some(sha256_hex(&hb)))
            } else {
                (false, 0, 0, 0, None)
            };

        let repo = ShardRepo::open(dir)?;
        let mut layers = vec![None; num_layers];
        let mut owned_ptrs = Vec::with_capacity(num_layers * 2 + 2);
        let mut vram_bytes = 0usize;
        let mut detected_in = 0usize;
        let mut detected_out = 0usize;

        for l in 0..num_layers {
            let is_lin = layer_is_linear.get(l).copied().unwrap_or(false);
            let sub = if is_lin { "linear_attn.out_proj" } else { "self_attn.o_proj" };
            let ka_candidates = [
                format!("base_model.model.model.layers.{l}.{sub}.lora_A.weight"),
                format!("base_model.model.model.language_model.layers.{l}.{sub}.lora_A.weight"),
                format!("model.layers.{l}.{sub}.lora_A.weight"),
            ];
            let kb_candidates = [
                format!("base_model.model.model.layers.{l}.{sub}.lora_B.weight"),
                format!("base_model.model.model.language_model.layers.{l}.{sub}.lora_B.weight"),
                format!("model.layers.{l}.{sub}.lora_B.weight"),
            ];
            let ka = ka_candidates.iter().find(|k| repo.map.contains_key(*k));
            let kb = kb_candidates.iter().find(|k| repo.map.contains_key(*k));
            let (Some(ka), Some(kb)) = (ka, kb) else {
                continue;
            };
            let (dta, sha, rawa) = repo.read_bytes(ka)?;
            let (dtb, shb, rawb) = repo.read_bytes(kb)?;
            if sha.len() != 2 || shb.len() != 2 || sha[0] != rank || shb[1] != rank {
                return Err(BackendError::Shape(format!(
                    "SoloSpec layer {l} LoRA shape mismatch: A={sha:?} B={shb:?} rank={rank}"
                )));
            }
            let in_f = sha[1];
            let out_f = shb[0];
            detected_in = in_f;
            detected_out = out_f;
            let bf16_a = match dta {
                SafeDtype::BF16 => rawa,
                SafeDtype::F32 => f32_bytes_to_bf16_bytes(&rawa),
                other => return Err(BackendError::Shape(format!("unsupported SoloSpec lora_A dtype {other:?}"))),
            };
            let bf16_b = match dtb {
                SafeDtype::BF16 => rawb,
                SafeDtype::F32 => f32_bytes_to_bf16_bytes(&rawb),
                other => return Err(BackendError::Shape(format!("unsupported SoloSpec lora_B dtype {other:?}"))),
            };
            let d_a = nv.drv.upload(&bf16_a)?;
            let d_b = nv.drv.upload(&bf16_b)?;
            owned_ptrs.push(d_a);
            owned_ptrs.push(d_b);
            vram_bytes += bf16_a.len() + bf16_b.len();
            layers[l] = Some(SoloSpecLayerLora {
                d_lora_a: d_a,
                d_lora_b: d_b,
                in_features: in_f as u32,
                out_features: out_f as u32,
            });
        }

        let max_w = width.max(SOLOSPEC_DEFAULT_WIDTH);
        let mid_bytes = max_w * rank * 4;
        let d_lora_mid = nv.drv.alloc(mid_bytes)?;
        let scale_host = vec![scale; max_w];
        let d_scale_vec = nv.drv.upload(&scale_host)?;
        owned_ptrs.push(d_lora_mid);
        owned_ptrs.push(d_scale_vec);
        vram_bytes += mid_bytes + max_w * 4;

        let loaded_cnt = layers.iter().filter(|x| x.is_some()).count();
        eprintln!(
            "[cocoon-solospec] Loaded SoloSpec LoRA (r={rank}, alpha={lora_alpha}, scale={scale}, layers={loaded_cnt}/{num_layers}, in={detected_in}, out={detected_out}, width={max_w}, litetree={has_litetree}) | VRAM: {:.1} MiB | sha256={}",
            vram_bytes as f64 / (1024.0 * 1024.0),
            &adapter_sha256[..16],
        );

        Ok(Self {
            cfg: SoloSpecConfig {
                rank,
                lora_alpha,
                scale,
                width: max_w,
                mask_token_id,
                num_layers,
                in_features: detected_in,
                out_features: detected_out,
                has_litetree,
                litetree_k,
                litetree_depth,
                litetree_r,
                adapter_sha256,
                head_sha256,
            },
            layers,
            d_lora_mid,
            d_scale_vec,
            owned_ptrs,
            vram_bytes,
        })
    }

    /// Accumulate `d_out += ((d_x @ lora_A^T) @ lora_B^T) * scale` for layer `l` on `stream`.
    /// No-op if layer `l` has no attached LoRA adapter.
    pub fn apply_layer_lora_delta(
        &self,
        nv: &CocoonNvBackend,
        layer: usize,
        d_x: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let Some(ll) = self.layers.get(layer).and_then(|x| *x) else {
            return Ok(());
        };
        let r = self.cfg.rank as u32;
        nv.launch_q4_bf16_gemm_m8(d_x, ll.d_lora_a, self.d_lora_mid, m, r, ll.in_features, stream)?;
        nv.launch_q4_bf16_gemm_m8_accum(
            self.d_lora_mid,
            ll.d_lora_b,
            d_out,
            self.d_scale_vec,
            m,
            ll.out_features,
            r,
            stream,
        )?;
        Ok(())
    }

    pub fn free_gpu(&mut self, nv: &CocoonNvBackend) {
        for p in self.owned_ptrs.drain(..) {
            if p != 0 {
                nv.drv.free(p);
            }
        }
        self.d_lora_mid = 0;
        self.d_scale_vec = 0;
    }
}

/// Exact CPU `f64` reference for SoloSpec LoRA delta: `out[i, o] += scale * sum_r ((sum_k x[i, k] * A[r, k]) * B[o, r])`.
pub fn solospec_lora_delta_cpu_f64(
    x: &[f32],
    a_bf16: &[u16],
    b_bf16: &[u16],
    scale: f32,
    m: usize,
    in_f: usize,
    rank: usize,
    out_f: usize,
    out: &mut [f32],
) {
    let mut mid = vec![0.0f64; m * rank];
    for i in 0..m {
        for r in 0..rank {
            let mut acc = 0.0f64;
            for k in 0..in_f {
                let av = f32::from_bits((a_bf16[r * in_f + k] as u32) << 16) as f64;
                acc += (x[i * in_f + k] as f64) * av;
            }
            mid[i * rank + r] = acc;
        }
    }
    for i in 0..m {
        for o in 0..out_f {
            let mut acc = 0.0f64;
            for r in 0..rank {
                let bv = f32::from_bits((b_bf16[o * rank + r] as u32) << 16) as f64;
                acc += mid[i * rank + r] * bv;
            }
            out[i * out_f + o] = ((out[i * out_f + o] as f64) + (scale as f64) * acc) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_solospec_carry_and_cpu_lora_reference() {
        let mut st = SoloSpecCarryState::new(8, 99);
        // Verifier logits for 8 rows over vocab=16: row 2..7 carry after accepted=1 (count=2 -> carry_len=5)
        let vocab = 16usize;
        let mut logits = vec![-10.0f32; 8 * vocab];
        for r in 0..8 {
            logits[r * vocab + (r % vocab)] = 5.0;
            logits[r * vocab + ((r + 1) % vocab)] = 3.0;
        }
        st.update_from_verifier_tail(7, 1, &logits, vocab);
        assert_eq!(st.ids[0][0], 7);
        assert_eq!(st.wts[0][0], 1.0);
        // Position 1 carries from verifier row 2 (top id = 2, second = 3)
        assert_eq!(st.ids[1][0], 2);
        assert_eq!(st.ids[1][1], 3);
        let wsum: f32 = st.wts[1].iter().sum();
        assert!((wsum - 1.0).abs() < 1e-5, "carry weights must sum to 1, got {wsum}");
        // Tail positions beyond carry_len remain masked
        assert_eq!(st.ids[6][0], 99);
        assert_eq!(st.ids[7][0], 99);

        // Verify CPU f64 LoRA delta math & GPU parity when CUDA is available
        let (m, in_f, rank, out_f) = (4usize, 128usize, 16usize, 64usize);
        let x: Vec<f32> = (0..m * in_f).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
        let a_f32: Vec<f32> = (0..rank * in_f).map(|i| ((i % 13) as f32 - 6.0) * 0.02).collect();
        let b_f32: Vec<f32> = (0..out_f * rank).map(|i| ((i % 11) as f32 - 5.0) * 0.03).collect();
        let to_bf16 = |v: &[f32]| -> Vec<u16> {
            v.iter().map(|&f| {
                let bits = f.to_bits();
                let lsb = (bits >> 16) & 1;
                ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
            }).collect()
        };
        let a_bf = to_bf16(&a_f32);
        let b_bf = to_bf16(&b_f32);
        let mut out_cpu = vec![1.25f32; m * out_f];
        solospec_lora_delta_cpu_f64(&x, &a_bf, &b_bf, 2.0, m, in_f, rank, out_f, &mut out_cpu);
        assert!(out_cpu.iter().all(|v| v.is_finite()));

        if let Some(nv) = CocoonNvBackend::init_for_test("test_solospec_lora_gpu_parity") {
            let stream = nv.drv.create_stream().unwrap();
            let d_x = nv.drv.upload(&x).unwrap();
            let d_a = nv.drv.upload(&a_bf).unwrap();
            let d_b = nv.drv.upload(&b_bf).unwrap();
            let d_mid = nv.drv.alloc(m * rank * 4).unwrap();
            let d_sc = nv.drv.upload(&vec![2.0f32; m]).unwrap();
            let d_out = nv.drv.upload(&vec![1.25f32; m * out_f]).unwrap();
            nv.launch_q4_bf16_gemm_m8(d_x, d_a, d_mid, m as u32, rank as u32, in_f as u32, stream).unwrap();
            nv.launch_q4_bf16_gemm_m8_accum(d_mid, d_b, d_out, d_sc, m as u32, out_f as u32, rank as u32, stream).unwrap();
            nv.drv.sync_stream(stream).unwrap();
            let mut out_gpu = vec![0.0f32; m * out_f];
            nv.drv.download(d_out, &mut out_gpu).unwrap();
            let max_err = out_cpu.iter().zip(&out_gpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "SoloSpec LoRA GPU vs CPU f64 max_err={max_err}");
            for p in [d_x, d_a, d_b, d_mid, d_sc, d_out] { nv.drv.free(p); }
            nv.drv.destroy_stream(stream);
        }
    }
}
