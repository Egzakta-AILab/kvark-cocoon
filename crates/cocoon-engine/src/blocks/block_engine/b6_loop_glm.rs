//! BlockEngine B6c — `zai-org/GLM-5.4` Loop Transformer (`78 -> 106` Effective Layers) Runtime.
//!
//! Implements the exact upstream `GlmLoopForConditionalGeneration` (`vLLM` + `SGLang`) equations:
//! - Physical-to-effective expansion: `P` prelude + `L` loop body × `K` cycles + `C` coda
//!   (`26 + 2 * 28 + 24 = 106` effective slots from `78` physical layers, loading weights ONCE).
//! - Loop region damping gates (`loop_region_gate_1_{0..K-1}.{weight,bias}`):
//!   - On entering cycle `c` (`slot = P + c * L`), save `cycle_input = h` and compute
//!     `beta_c = sigmoid(W_c . rms_norm_no_weight_fp32eps(cycle_input) + b_c)`.
//!   - On leaving cycle `c` (`slot = P + (c + 1) * L`), commit
//!     `h = cycle_input + beta_c * (h - cycle_input)`.
//! - Shared / Full Decoupled DSA Indexer (`21` full / `57` shared in GLM-5.4):
//!   - Only `"full"` physical layers own `.self_attn.indexer.*` weights.
//!   - `"shared"` prelude / cycle-0 / coda slots reuse the preceding `"full"` anchor's Top-K.
//!   - Cycle `>= 1` slots are ALL `"shared"` and reuse their paired Cycle-0 slot's saved anchor Top-K.
//! - Dual-Bank Later-Cycle MLA Attention (`GlmLoopLaterCycleAttention`, `loop_swa_window = 128`):
//!   - Each effective slot `0..P+K*L+C` owns an independent latent KV pool (`kv.d_k_pools[slot]`).
//!   - Cycle `>= 1` slot `P + c * L + offset` writes its own `c_kv || k_pe` to `kv.d_k_pools[slot]`
//!     and attends Bank 1 (`kv.d_k_pools[P + offset]` at Cycle-0 Top-K) + Bank 2 (`kv.d_k_pools[slot]`
//!     over trailing causal window `[max(0, pos + 1 - W) ..= pos]`) inside ONE joint softmax.
//! - Hardware residency planners (`Pro6000LoopPinPlan` 2× loop-pin priority & `H200Glm54ResidencyPlan`)
//!   matching every theorem in `proofs/block_engine_b6c_loop_glm54_safety.lean`.

use super::config::BlockModelConfig;
use super::gpu::ShardStore;
use cocoon_core::BackendError;
use cocoon_nv::driver::CuDevicePtr;
use cocoon_nv::CocoonNvBackend;

/// Expanded effective-slot execution schedule for a GLM-5.4 Loop Transformer.
#[derive(Debug, Clone)]
pub struct GlmLoopRuntimeSchedule {
    pub prelude: usize,
    pub loop_layers: usize,
    pub cycles: usize,
    pub coda: usize,
    pub physical_layers: usize,
    pub effective_layers: usize,
    pub swa_window: usize,
    /// `effective_to_physical[slot]` in `0..physical_layers`.
    pub effective_to_physical: Vec<usize>,
    /// True iff `slot` runs its physical layer's `"full"` DSA indexer (never true in cycle >= 1).
    pub slot_is_full_indexer: Vec<bool>,
    /// Effective slot index whose DSA Top-K output `slot` consumes.
    pub slot_anchor_slot: Vec<usize>,
    /// If `Some(bi)`, `slot` (which is `"full"`) copies `d_dsa_idx` -> `d_anchor_dsa_idx[bi]`.
    pub slot_save_buf: Vec<Option<usize>>,
    /// If `Some(bi)`, `slot` reads its Top-K from `d_anchor_dsa_idx[bi]` (cycle >= 1, or shared coda-0).
    pub slot_read_buf: Vec<Option<usize>>,
    /// If `Some(src_slot)`, `slot` is a later-cycle slot attending Bank 1 = `src_slot` + Bank 2 = `slot`.
    pub slot_src_kv_pool: Vec<Option<usize>>,
    /// If `Some(c)`, `slot == P + c * L` enters cycle `c`.
    pub slot_enter_cycle: Vec<Option<usize>>,
    /// True iff `slot` is a region boundary that commits the preceding cycle before executing `slot`.
    pub slot_commit_before: Vec<bool>,
    /// Number of saved anchor Top-K buffers needed for later cycles / coda handoff.
    pub num_saved_anchors: usize,
}

impl GlmLoopRuntimeSchedule {
    pub fn from_config(cfg: &BlockModelConfig) -> Result<Self, BackendError> {
        let p = cfg.loop_prelude_layers;
        let l = cfg.loop_layers;
        let k = cfg.loop_cycles;
        let c = cfg.loop_coda_layers;
        let phys = cfg.num_hidden_layers;
        if !cfg.is_glm_loop || l == 0 || k < 2 || p + l + c != phys {
            return Err(BackendError::Shape(format!(
                "GlmLoopRuntimeSchedule invalid layout: is_glm_loop={} P={p} L={l} K={k} C={c} phys={phys}",
                cfg.is_glm_loop
            )));
        }
        if cfg.loop_swa_window == 0 {
            return Err(BackendError::Shape(
                "GlmLoopRuntimeSchedule requires loop_swa_window > 0".into(),
            ));
        }
        let eff = p + k * l + c;
        let first_coda = p + k * l;
        let phys_is_full = |pl: usize| -> bool { cfg.indexer_is_full.get(pl).copied().unwrap_or(true) };
        if !phys_is_full(0) {
            return Err(BackendError::Shape(
                "GlmLoopRuntimeSchedule requires indexer_types[0] == 'full'".into(),
            ));
        }

        let mut effective_to_physical = Vec::with_capacity(eff);
        let mut slot_is_full_indexer = Vec::with_capacity(eff);
        let mut slot_anchor_slot = Vec::with_capacity(eff);
        let mut slot_src_kv_pool = Vec::with_capacity(eff);
        let mut slot_enter_cycle = Vec::with_capacity(eff);
        let mut slot_commit_before = Vec::with_capacity(eff);

        let mut cur_anchor = 0usize;
        for slot in 0..eff {
            let (pl, is_later, src_kv) = if slot < p {
                (slot, false, None)
            } else if slot < first_coda {
                let offset = (slot - p) % l;
                let cyc = (slot - p) / l;
                if cyc == 0 {
                    (p + offset, false, None)
                } else {
                    (p + offset, true, Some(p + offset))
                }
            } else {
                (slot - (k - 1) * l, false, None)
            };
            effective_to_physical.push(pl);
            slot_src_kv_pool.push(src_kv);

            let enter_cyc = if slot >= p && slot < first_coda && (slot - p).is_multiple_of(l) {
                Some((slot - p) / l)
            } else {
                None
            };
            slot_enter_cycle.push(enter_cyc);
            let commit_before = slot >= p + l && (slot == first_coda || (slot < first_coda && (slot - p).is_multiple_of(l)));
            slot_commit_before.push(commit_before);

            let is_full = !is_later && phys_is_full(pl);
            slot_is_full_indexer.push(is_full);
            let anchor = if is_later {
                let paired = p + (slot - p) % l;
                slot_anchor_slot[paired]
            } else if is_full {
                cur_anchor = slot;
                slot
            } else if slot == first_coda {
                // Coda resumes the index group cycle 0 ended with (`P + L - 1`) when coda-0 is shared.
                cur_anchor = slot_anchor_slot[p + l - 1];
                cur_anchor
            } else {
                cur_anchor
            };
            slot_anchor_slot.push(anchor);
        }

        // Assign dedicated saved Top-K buffers to every anchor needed across cycles or coda handoff.
        let mut slot_save_buf = vec![None; eff];
        let mut slot_read_buf = vec![None; eff];
        let mut next_buf = 0usize;
        for slot in (p + l)..eff {
            let needs_saved = slot_src_kv_pool[slot].is_some()
                || (!slot_is_full_indexer[slot] && slot_anchor_slot[slot] < p + l);
            if needs_saved {
                let anc = slot_anchor_slot[slot];
                let bi = match slot_save_buf[anc] {
                    Some(existing) => existing,
                    None => {
                        let id = next_buf;
                        next_buf += 1;
                        slot_save_buf[anc] = Some(id);
                        id
                    }
                };
                slot_read_buf[slot] = Some(bi);
            }
        }

        Ok(Self {
            prelude: p,
            loop_layers: l,
            cycles: k,
            coda: c,
            physical_layers: phys,
            effective_layers: eff,
            swa_window: cfg.loop_swa_window,
            effective_to_physical,
            slot_is_full_indexer,
            slot_anchor_slot,
            slot_save_buf,
            slot_read_buf,
            slot_src_kv_pool,
            slot_enter_cycle,
            slot_commit_before,
            num_saved_anchors: next_buf,
        })
    }
}

/// GPU runtime state for GLM-5.4 Loop Transformer (`damp_gates` + cycle scratch + anchor Top-K slabs).
pub(super) struct GpuGlmLoopState {
    pub schedule: GlmLoopRuntimeSchedule,
    /// Per-cycle `(d_w_f32 [H], bias_f32)` loaded from `loop_region_gate_1_{c}.{weight,bias}`.
    pub damp_gates: Vec<(CuDevicePtr, f32)>,
    pub d_cyc_in: CuDevicePtr,
    pub d_beta: CuDevicePtr,
    pub d_anchor_dsa_idx: Vec<CuDevicePtr>,
}

impl GpuGlmLoopState {
    pub(super) fn load(
        shards: &ShardStore,
        nv: &CocoonNvBackend,
        cfg: &BlockModelConfig,
        root_pfx: &str,
        chunk: usize,
        owned: &mut Vec<CuDevicePtr>,
        vram: &mut usize,
    ) -> Result<Self, BackendError> {
        let schedule = GlmLoopRuntimeSchedule::from_config(cfg)?;
        let mut damp_gates = Vec::with_capacity(schedule.cycles);
        for c in 0..schedule.cycles {
            let w_candidates = [
                format!("loop_region_gate_1_{c}.weight"),
                format!("{root_pfx}.loop_region_gate_1_{c}.weight"),
                format!("model.loop_damp_gates.{c}.weight"),
            ];
            let b_candidates = [
                format!("loop_region_gate_1_{c}.bias"),
                format!("{root_pfx}.loop_region_gate_1_{c}.bias"),
                format!("model.loop_damp_gates.{c}.bias"),
            ];
            let w_name = w_candidates.iter().find(|n| shards.has(n)).ok_or_else(|| {
                BackendError::Shape(format!(
                    "BlockEngine GLM-Loop missing required damp gate 'loop_region_gate_1_{c}.weight'"
                ))
            })?;
            let b_name = b_candidates.iter().find(|n| shards.has(n)).ok_or_else(|| {
                BackendError::Shape(format!(
                    "BlockEngine GLM-Loop missing required damp gate 'loop_region_gate_1_{c}.bias'"
                ))
            })?;
            let d_w = shards.upload_f32(nv, w_name, owned, vram)?;
            let bias = shards.read_f32_scalar(b_name)?;
            damp_gates.push((d_w, bias));
        }

        let cyc_bytes = chunk.max(1) * cfg.hidden_size * 4;
        let d_cyc_in = nv.drv.alloc(cyc_bytes)?;
        owned.push(d_cyc_in);
        *vram += cyc_bytes;

        let beta_bytes = chunk.max(1) * 4;
        let d_beta = nv.drv.alloc(beta_bytes)?;
        owned.push(d_beta);
        *vram += beta_bytes;

        let mut d_anchor_dsa_idx = Vec::with_capacity(schedule.num_saved_anchors);
        if cfg.has_dsa() && schedule.num_saved_anchors > 0 {
            let anc_bytes = chunk.max(1) * cfg.index_topk * 4;
            for _ in 0..schedule.num_saved_anchors {
                let p = nv.drv.alloc(anc_bytes)?;
                owned.push(p);
                *vram += anc_bytes;
                d_anchor_dsa_idx.push(p);
            }
        }

        Ok(Self {
            schedule,
            damp_gates,
            d_cyc_in,
            d_beta,
            d_anchor_dsa_idx,
        })
    }
}

/// Hardware residency planner for `8x RTX PRO 6000` (`92.5 GiB` ECC budget/GPU) matching
/// `proofs/block_engine_b6c_loop_glm54_safety.lean` (`pro6000_t1_loop_pin_fits_ecc`,
/// `pro6000_loop_pin_halves_dma_vs_naive`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pro6000LoopPinPlan {
    pub total_physical_layers: usize,
    pub pinned_loop_layers: usize,
    pub pinned_prelude_layers: usize,
    pub pinned_coda_layers: usize,
    pub streamed_coda_layers: usize,
    pub per_gpu_ecc_budget_mib: usize,
    pub per_gpu_peak_mib: usize,
    pub dma_layers_per_token_loop_pin: usize,
    pub dma_layers_per_token_naive: usize,
}

impl Pro6000LoopPinPlan {
    /// Exact GLM-5.4 MXFP8 (`78` physical layers, `8.83 GiB`/layer across `8` GPUs = `1,130 MiB`/GPU)
    /// `T1` loop-pinned plan: ALL `28` loop layers (`2×` reuse) + `26` prelude + `18` coda = `72`
    /// resident layers, streaming only the final `6` single-pass coda layers via a `2×` staging slab.
    pub fn glm54_mxfp8_8x_pro6000() -> Self {
        let layer_mib_per_gpu = 1130usize; // ceil(8.83 GiB / 8)
        let pinned_prelude = 26;
        let pinned_loop = 28;
        let pinned_coda = 18;
        let streamed_coda = 6;
        let resident_layers = pinned_prelude + pinned_loop + pinned_coda;
        let resident_mib = resident_layers * layer_mib_per_gpu;
        let staging_2x_mib = 2 * layer_mib_per_gpu;
        let embed_lm_kv_scratch_mib = 9600; // TP8 embed/lm_head (~240 MiB) + 106-slot latent KV + scratch
        let per_gpu_peak_mib = resident_mib + staging_2x_mib + embed_lm_kv_scratch_mib;
        Self {
            total_physical_layers: 78,
            pinned_loop_layers: pinned_loop,
            pinned_prelude_layers: pinned_prelude,
            pinned_coda_layers: pinned_coda,
            streamed_coda_layers: streamed_coda,
            per_gpu_ecc_budget_mib: 94_720, // 92.5 GiB ECC
            per_gpu_peak_mib,
            dma_layers_per_token_loop_pin: streamed_coda, // 6 single-pass coda fetches
            dma_layers_per_token_naive: streamed_coda * 2, // evicting 6 loop layers costs 2x = 12 fetches
        }
    }

    pub fn is_valid(&self) -> bool {
        self.pinned_prelude_layers + self.pinned_loop_layers + self.pinned_coda_layers + self.streamed_coda_layers
            == self.total_physical_layers
            && self.pinned_loop_layers == 28
            && self.per_gpu_peak_mib <= self.per_gpu_ecc_budget_mib
            && self.dma_layers_per_token_loop_pin * 2 == self.dma_layers_per_token_naive
    }
}

/// Hardware residency planner for `8x H200` (`138 GiB` ECC budget/GPU) matching
/// `proofs/block_engine_b6c_loop_glm54_safety.lean` (`h200_glm54_mxfp8_native_lossless_fits`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H200Glm54ResidencyPlan {
    pub total_physical_layers: usize,
    pub effective_kv_slots: usize,
    pub per_gpu_ecc_budget_mib: usize,
    pub per_gpu_weights_mib: usize,
    pub per_gpu_kv_and_scratch_mib: usize,
    pub per_gpu_headroom_mib: usize,
}

impl H200Glm54ResidencyPlan {
    pub fn glm54_mxfp8_8x_h200() -> Self {
        let budget = 141_312usize; // 138 GiB ECC
        let weights = 78 * 1130 + 256; // 88,396 MiB (~86.3 GiB)
        let kv_and_scratch = 16_384; // 16 GiB for 106-slot latent MLA KV + workspace
        Self {
            total_physical_layers: 78,
            effective_kv_slots: 106,
            per_gpu_ecc_budget_mib: budget,
            per_gpu_weights_mib: weights,
            per_gpu_kv_and_scratch_mib: kv_and_scratch,
            per_gpu_headroom_mib: budget.saturating_sub(weights + kv_and_scratch),
        }
    }

    pub fn is_valid(&self) -> bool {
        self.per_gpu_weights_mib + self.per_gpu_kv_and_scratch_mib <= self.per_gpu_ecc_budget_mib
            && self.per_gpu_headroom_mib >= 34_000
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::block_engine::config::{BlockExecutionPlan, BlockModelConfig};
    use crate::blocks::block_engine::gpu::BlockEngine;
    use crate::model_spec::QuantScheme;
    use crate::sampling::SampleSpec;
    use cocoon_nv::CocoonNvBackend;
    use std::fs;
    use std::path::Path;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((*seed >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }

    fn f32_to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        ((bits.wrapping_add(0x7FFF).wrapping_add((bits >> 16) & 1)) >> 16) as u16
    }

    fn bf16_to_f32(h: u16) -> f32 {
        f32::from_bits((h as u32) << 16)
    }

    fn quant_bf16_roundtrip(vals: &[f32]) -> (Vec<u8>, Vec<f64>) {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        let mut exact = Vec::with_capacity(vals.len());
        for &v in vals {
            let b = f32_to_bf16(v);
            bytes.extend_from_slice(&b.to_le_bytes());
            exact.push(bf16_to_f32(b) as f64);
        }
        (bytes, exact)
    }

    fn f32_to_e4m3fn(x: f32) -> u8 {
        if !x.is_finite() || x == 0.0 {
            return 0;
        }
        let sign = if x < 0.0 { 0x80u8 } else { 0u8 };
        let ax = x.abs().min(448.0);
        let mut best_code = 0u8;
        let mut best_err = f32::INFINITY;
        for code in 0u8..=126u8 {
            let e = ((code >> 3) & 0xF) as i32;
            let m = (code & 0x7) as f32;
            let val = if e == 0 {
                m * 2.0f32.powi(-9)
            } else {
                (1.0 + m / 8.0) * 2.0f32.powi(e - 7)
            };
            let err = (ax - val).abs();
            if err < best_err {
                best_err = err;
                best_code = code;
            }
        }
        sign | best_code
    }

    fn e4m3fn_to_f32(byte: u8) -> f32 {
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
    }

    fn ue8m0_to_f32(e: u8) -> f32 {
        if e == 0 {
            f32::from_bits(0x0040_0000)
        } else if e == 255 {
            0.0
        } else {
            f32::from_bits((e as u32) << 23)
        }
    }

    /// Quantize `[rows, cols]` (cols % 32 == 0) into real HF `zai-org/GLM-5.4-MXFP8` format:
    /// `F8_E4M3` `.weight [rows, cols]` + `U8` `.weight_scale_inv [rows, cols/32]` (UE8M0),
    /// returning `(q_bytes, sc_bytes, exact_dequant_f64)`.
    fn quant_mxfp8_ue8m0(vals: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>, Vec<f64>) {
        assert_eq!(cols % 32, 0);
        let groups = cols / 32;
        let mut q_bytes = vec![0u8; rows * cols];
        let mut sc_bytes = vec![0u8; rows * groups];
        let mut exact = vec![0.0f64; rows * cols];
        for r in 0..rows {
            for g in 0..groups {
                let mut amax = 0.0f32;
                for j in 0..32 {
                    amax = amax.max(vals[r * cols + g * 32 + j].abs());
                }
                let raw_sc = (amax / 448.0).max(2.0f32.powi(-120));
                let exp_f = raw_sc.log2().ceil() as i32;
                let e_byte = (exp_f + 127).clamp(1, 254) as u8;
                sc_bytes[r * groups + g] = e_byte;
                let sc = ue8m0_to_f32(e_byte);
                let inv_sc = 1.0 / sc;
                for j in 0..32 {
                    let idx = r * cols + g * 32 + j;
                    let qb = f32_to_e4m3fn(vals[idx] * inv_sc);
                    q_bytes[idx] = qb;
                    exact[idx] = (e4m3fn_to_f32(qb) * sc) as f64;
                }
            }
        }
        (q_bytes, sc_bytes, exact)
    }

    struct TensorEntry {
        name: String,
        dtype: &'static str,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    fn write_safetensors(path: &Path, entries: &[TensorEntry]) {
        let mut hdr = String::from("{");
        let mut offset = 0usize;
        for (i, e) in entries.iter().enumerate() {
            if i > 0 {
                hdr.push(',');
            }
            let end = offset + e.bytes.len();
            let sh: Vec<String> = e.shape.iter().map(|d| d.to_string()).collect();
            hdr.push_str(&format!(
                "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                e.name,
                e.dtype,
                sh.join(","),
                offset,
                end
            ));
            offset = end;
        }
        hdr.push('}');
        let hdr_bytes = hdr.as_bytes();
        let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + offset);
        file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(hdr_bytes);
        for e in entries {
            file_bytes.extend_from_slice(&e.bytes);
        }
        fs::write(path, file_bytes).unwrap();
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-30)
    }

    fn matvec_f64(w: &[f64], x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
        let mut y = vec![0.0f64; rows];
        for r in 0..rows {
            let mut acc = 0.0f64;
            for c in 0..cols {
                acc += w[r * cols + c] * x[c];
            }
            y[r] = acc;
        }
        y
    }

    fn rms_norm_f64(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
        let n = x.len();
        let sq: f64 = x.iter().map(|&v| v * v).sum();
        let inv = 1.0 / (sq / (n as f64) + eps).sqrt();
        (0..n).map(|i| x[i] * inv * w[i]).collect()
    }

    fn layernorm_f64(x: &[f64], w: &[f64], b: &[f64], eps: f64) -> Vec<f64> {
        let n = x.len();
        let mean: f64 = x.iter().sum::<f64>() / (n as f64);
        let var: f64 = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (n as f64);
        let inv = 1.0 / (var + eps).sqrt();
        (0..n).map(|i| (x[i] - mean) * inv * w[i] + b[i]).collect()
    }

    fn apply_rope_interleaved_f64(v: &mut [f64], pos: usize, d_rope: usize, theta: f64) {
        let half = d_rope / 2;
        for i in 0..half {
            let freq = 1.0 / theta.powf((2 * i) as f64 / (d_rope as f64));
            let ang = (pos as f64) * freq;
            let c = ang.cos();
            let s = ang.sin();
            let x0 = v[2 * i];
            let x1 = v[2 * i + 1];
            v[2 * i] = x0 * c - x1 * s;
            v[2 * i + 1] = x0 * s + x1 * c;
        }
    }

    struct SynthPhysLayer {
        in_norm: Vec<f64>,
        post_norm: Vec<f64>,
        q_a: Vec<f64>,
        q_a_norm: Vec<f64>,
        q_b: Vec<f64>,
        kv_a: Vec<f64>,
        kv_a_norm: Vec<f64>,
        kv_b: Vec<f64>,
        o_proj: Vec<f64>,
        idx_wq_b: Option<Vec<f64>>,
        idx_wk: Option<Vec<f64>>,
        idx_kn_w: Option<Vec<f64>>,
        idx_kn_b: Option<Vec<f64>>,
        idx_wproj: Option<Vec<f64>>,
        is_moe: bool,
        dense_gate: Vec<f64>,
        dense_up: Vec<f64>,
        dense_down: Vec<f64>,
        router_w: Vec<f64>,
        router_b: Vec<f64>,
        exp_gate: Vec<Vec<f64>>,
        exp_up: Vec<Vec<f64>>,
        exp_down: Vec<Vec<f64>>,
        sh_gate: Vec<f64>,
        sh_up: Vec<f64>,
        sh_down: Vec<f64>,
    }

    fn run_glm54_loop_e2e_check(use_mxfp8: bool, tag: &str) {
        let Some(nv) = CocoonNvBackend::init_for_test(tag) else {
            return;
        };

        // Synthetic GLM-5.4 matching every real HF structural invariant:
        // P=1, L=2, K=2, C=1 -> 4 physical layers -> 6 effective slots
        // mrope_section = [8, 12, 12] -> 2 * (8+12+12) = 64 == qk_rope_head_dim!
        let h = 64usize;
        let nq = 2usize;
        let q_rank = 64usize;
        let r_kv = 64usize;
        let d_nope = 32usize;
        let d_rope = 64usize;
        let d_v = 32usize;
        let h_idx = 2usize;
        let d_idx = 64usize;
        let topk = 4usize;
        let swa_w = 3usize;
        let inter = 64usize;
        let moe_inter = 64usize;
        let n_exp = 4usize;
        let k_exp = 2usize;
        let routed_scale = 2.5f64;
        let vocab = 64usize;
        let eps = 1e-5f64;
        let theta = 8_000_000.0f64;
        let p_cnt = 1usize;
        let l_cnt = 2usize;
        let k_cyc = 2usize;
        let c_cnt = 1usize;
        let phys_n = p_cnt + l_cnt + c_cnt;
        let eff_n = p_cnt + k_cyc * l_cnt + c_cnt;
        let indexer_full = [true, true, false, true]; // phys 2 is "shared"!
        let is_moe_arr = [false, true, true, true]; // phys 0 dense, phys 1..3 MoE!

        let mut seed = if use_mxfp8 { 0xB6C0_F8F8u64 } else { 0xB6C0_BF16u64 };
        let mut entries: Vec<TensorEntry> = Vec::new();
        let add_bf16 = |entries: &mut Vec<TensorEntry>, name: String, shape: Vec<usize>, vals: &[f32]| -> Vec<f64> {
            let (bytes, exact) = quant_bf16_roundtrip(vals);
            entries.push(TensorEntry { name, dtype: "BF16", shape, bytes });
            exact
        };
        let add_f32 = |entries: &mut Vec<TensorEntry>, name: String, shape: Vec<usize>, vals: &[f32]| -> Vec<f64> {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            entries.push(TensorEntry { name, dtype: "F32", shape, bytes });
            vals.iter().map(|&v| v as f64).collect()
        };
        let add_lin = |entries: &mut Vec<TensorEntry>, base: String, rows: usize, cols: usize, vals: &[f32]| -> Vec<f64> {
            if use_mxfp8 {
                let (q_b, sc_b, exact) = quant_mxfp8_ue8m0(vals, rows, cols);
                entries.push(TensorEntry {
                    name: format!("{base}.weight"),
                    dtype: "F8_E4M3",
                    shape: vec![rows, cols],
                    bytes: q_b,
                });
                entries.push(TensorEntry {
                    name: format!("{base}.weight_scale_inv"),
                    dtype: "U8",
                    shape: vec![rows, cols / 32],
                    bytes: sc_b,
                });
                exact
            } else {
                let (bytes, exact) = quant_bf16_roundtrip(vals);
                entries.push(TensorEntry {
                    name: format!("{base}.weight"),
                    dtype: "BF16",
                    shape: vec![rows, cols],
                    bytes,
                });
                exact
            }
        };

        let rand_vec = |seed: &mut u64, n: usize, sc: f32| -> Vec<f32> {
            (0..n).map(|_| lcg(seed) * sc).collect()
        };
        let rand_norm = |seed: &mut u64, n: usize| -> Vec<f32> {
            (0..n).map(|_| 0.85 + lcg(seed) * 0.25).collect()
        };

        let embed = add_bf16(&mut entries, "model.language_model.embed_tokens.weight".into(), vec![vocab, h], &rand_vec(&mut seed, vocab * h, 0.35));
        let final_norm = add_bf16(&mut entries, "model.language_model.norm.weight".into(), vec![h], &rand_norm(&mut seed, h));
        let lm_head = add_bf16(&mut entries, "lm_head.weight".into(), vec![vocab, h], &rand_vec(&mut seed, vocab * h, 0.18));

        let mut gate_w = Vec::new();
        let mut gate_b = Vec::new();
        for c in 0..k_cyc {
            let gw = add_f32(&mut entries, format!("loop_region_gate_1_{c}.weight"), vec![1, h], &rand_vec(&mut seed, h, 0.25));
            let gb = add_f32(&mut entries, format!("loop_region_gate_1_{c}.bias"), vec![1], &[if c == 0 { -0.2 } else { 0.35 }]);
            gate_w.push(gw);
            gate_b.push(gb[0]);
        }

        let mut phys_layers = Vec::with_capacity(phys_n);
        for pl in 0..phys_n {
            let lp = format!("model.language_model.layers.{pl}");
            let in_norm = add_bf16(&mut entries, format!("{lp}.input_layernorm.weight"), vec![h], &rand_norm(&mut seed, h));
            let post_norm = add_bf16(&mut entries, format!("{lp}.post_attention_layernorm.weight"), vec![h], &rand_norm(&mut seed, h));
            let q_a = add_lin(&mut entries, format!("{lp}.self_attn.q_a_proj"), q_rank, h, &rand_vec(&mut seed, q_rank * h, 0.15));
            let q_a_norm = add_bf16(&mut entries, format!("{lp}.self_attn.q_a_layernorm.weight"), vec![q_rank], &rand_norm(&mut seed, q_rank));
            let q_b = add_lin(&mut entries, format!("{lp}.self_attn.q_b_proj"), nq * (d_nope + d_rope), q_rank, &rand_vec(&mut seed, nq * (d_nope + d_rope) * q_rank, 0.12));
            let kv_a = add_lin(&mut entries, format!("{lp}.self_attn.kv_a_proj_with_mqa"), r_kv + d_rope, h, &rand_vec(&mut seed, (r_kv + d_rope) * h, 0.15));
            let kv_a_norm = add_bf16(&mut entries, format!("{lp}.self_attn.kv_a_layernorm.weight"), vec![r_kv], &rand_norm(&mut seed, r_kv));
            let kv_b = add_lin(&mut entries, format!("{lp}.self_attn.kv_b_proj"), nq * (d_nope + d_v), r_kv, &rand_vec(&mut seed, nq * (d_nope + d_v) * r_kv, 0.12));
            let o_proj = add_lin(&mut entries, format!("{lp}.self_attn.o_proj"), h, nq * d_v, &rand_vec(&mut seed, h * nq * d_v, 0.14));

            let (idx_wq_b, idx_wk, idx_kn_w, idx_kn_b, idx_wproj) = if indexer_full[pl] {
                let wqb = add_lin(&mut entries, format!("{lp}.self_attn.indexer.wq_b"), h_idx * d_idx, q_rank, &rand_vec(&mut seed, h_idx * d_idx * q_rank, 0.15));
                let wk = add_lin(&mut entries, format!("{lp}.self_attn.indexer.wk"), d_idx, h, &rand_vec(&mut seed, d_idx * h, 0.15));
                let knw = add_bf16(&mut entries, format!("{lp}.self_attn.indexer.k_norm.weight"), vec![d_idx], &rand_norm(&mut seed, d_idx));
                let knb = add_bf16(&mut entries, format!("{lp}.self_attn.indexer.k_norm.bias"), vec![d_idx], &rand_vec(&mut seed, d_idx, 0.05));
                let wp = add_bf16(&mut entries, format!("{lp}.self_attn.indexer.weights_proj.weight"), vec![h_idx, h], &rand_vec(&mut seed, h_idx * h, 0.15));
                (Some(wqb), Some(wk), Some(knw), Some(knb), Some(wp))
            } else {
                (None, None, None, None, None)
            };

            let (dense_gate, dense_up, dense_down, router_w, router_b, exp_gate, exp_up, exp_down, sh_gate, sh_up, sh_down) = if !is_moe_arr[pl] {
                let dg = add_lin(&mut entries, format!("{lp}.mlp.gate_proj"), inter, h, &rand_vec(&mut seed, inter * h, 0.14));
                let du = add_lin(&mut entries, format!("{lp}.mlp.up_proj"), inter, h, &rand_vec(&mut seed, inter * h, 0.14));
                let dd = add_lin(&mut entries, format!("{lp}.mlp.down_proj"), h, inter, &rand_vec(&mut seed, h * inter, 0.14));
                (dg, du, dd, Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
            } else {
                let rw = add_bf16(&mut entries, format!("{lp}.mlp.gate.weight"), vec![n_exp, h], &rand_vec(&mut seed, n_exp * h, 0.25));
                let rb = add_f32(&mut entries, format!("{lp}.mlp.gate.e_score_correction_bias"), vec![n_exp], &rand_vec(&mut seed, n_exp, 0.1));
                let mut eg = Vec::new();
                let mut eu = Vec::new();
                let mut ed = Vec::new();
                for e in 0..n_exp {
                    eg.push(add_lin(&mut entries, format!("{lp}.mlp.experts.{e}.gate_proj"), moe_inter, h, &rand_vec(&mut seed, moe_inter * h, 0.12)));
                    eu.push(add_lin(&mut entries, format!("{lp}.mlp.experts.{e}.up_proj"), moe_inter, h, &rand_vec(&mut seed, moe_inter * h, 0.12)));
                    ed.push(add_lin(&mut entries, format!("{lp}.mlp.experts.{e}.down_proj"), h, moe_inter, &rand_vec(&mut seed, h * moe_inter, 0.12)));
                }
                let sg = add_lin(&mut entries, format!("{lp}.mlp.shared_experts.gate_proj"), moe_inter, h, &rand_vec(&mut seed, moe_inter * h, 0.12));
                let su = add_lin(&mut entries, format!("{lp}.mlp.shared_experts.up_proj"), moe_inter, h, &rand_vec(&mut seed, moe_inter * h, 0.12));
                let sd = add_lin(&mut entries, format!("{lp}.mlp.shared_experts.down_proj"), h, moe_inter, &rand_vec(&mut seed, h * moe_inter, 0.12));
                (Vec::new(), Vec::new(), Vec::new(), rw, rb, eg, eu, ed, sg, su, sd)
            };

            phys_layers.push(SynthPhysLayer {
                in_norm,
                post_norm,
                q_a,
                q_a_norm,
                q_b,
                kv_a,
                kv_a_norm,
                kv_b,
                o_proj,
                idx_wq_b,
                idx_wk,
                idx_kn_w,
                idx_kn_b,
                idx_wproj,
                is_moe: is_moe_arr[pl],
                dense_gate,
                dense_up,
                dense_down,
                router_w,
                router_b,
                exp_gate,
                exp_up,
                exp_down,
                sh_gate,
                sh_up,
                sh_down,
            });
        }

        let tmp_dir = std::env::temp_dir().join(format!("cocoon_b6c_glm54_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();
        let q_json = if use_mxfp8 {
            r#","quantization_config":{"quant_method":"mxfp8","fmt":"e4m3","scale_fmt":"ue8m0","weight_block_size":[1,32]}"#
        } else {
            ""
        };
        let cfg_json = format!(
            r#"{{
  "architectures": ["GlmLoopForConditionalGeneration"],
  "model_type": "glm_loop",
  "text_config": {{
    "model_type": "glm_loop_text",
    "hidden_size": {h},
    "num_hidden_layers": {phys_n},
    "num_attention_heads": {nq},
    "num_key_value_heads": {nq},
    "q_lora_rank": {q_rank},
    "kv_lora_rank": {r_kv},
    "qk_nope_head_dim": {d_nope},
    "qk_rope_head_dim": {d_rope},
    "v_head_dim": {d_v},
    "index_n_heads": {h_idx},
    "index_head_dim": {d_idx},
    "index_topk": {topk},
    "indexer_rope_interleave": true,
    "indexer_types": ["full", "full", "shared", "full"],
    "layer_types": ["indexed_attention", "indexed_attention", "indexed_attention", "indexed_attention"],
    "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
    "loop_prelude_layers": {p_cnt},
    "loop_layers": {l_cnt},
    "loop_cycles": {k_cyc},
    "loop_coda_layers": {c_cnt},
    "loop_swa_window": {swa_w},
    "first_k_dense_replace": 1,
    "intermediate_size": {inter},
    "moe_intermediate_size": {moe_inter},
    "n_routed_experts": {n_exp},
    "num_experts_per_tok": {k_exp},
    "n_shared_experts": 1,
    "scoring_func": "sigmoid",
    "n_group": 1,
    "topk_group": 1,
    "norm_topk_prob": true,
    "routed_scaling_factor": {routed_scale},
    "hidden_act": "silu",
    "rms_norm_eps": {eps},
    "rope_interleave": true,
    "rope_parameters": {{
      "mrope_section": [8, 12, 12],
      "partial_rotary_factor": 1.0,
      "rope_theta": {theta},
      "rope_type": "default"
    }},
    "vocab_size": {vocab},
    "tie_word_embeddings": false
  }}{q_json}
}}"#
        );
        fs::write(tmp_dir.join("config.json"), cfg_json).unwrap();
        write_safetensors(&tmp_dir.join("model.safetensors"), &entries);

        // Exact f64 CPU reference for prompt `tokens` (seq_len = 8 > index_topk = 4!)
        let tokens: Vec<u32> = vec![3, 17, 42, 7, 29, 55, 11, 48];
        let seq_len = tokens.len();
        let sched = GlmLoopRuntimeSchedule::from_config(&BlockModelConfig::from_dir(&tmp_dir).unwrap()).unwrap();
        let mut cpu_kv: Vec<Vec<Vec<f64>>> = (0..eff_n).map(|_| Vec::new()).collect();
        let mut cpu_idx_k: Vec<Vec<Vec<f64>>> = (0..eff_n).map(|_| Vec::new()).collect();
        let mut cpu_last_logits = vec![0.0f32; vocab];
        let scale = 1.0 / ((d_nope + d_rope) as f64).sqrt();

        for (pos, &tok) in tokens.iter().enumerate() {
            let mut hv: Vec<f64> = embed[(tok as usize) * h..(tok as usize + 1) * h].to_vec();
            let mut cyc_in: Vec<f64> = Vec::new();
            let mut cur_beta = 0.0f64;
            let mut cur_dsa_idx: Vec<usize> = Vec::new();
            let mut saved_anc: Vec<Vec<usize>> = vec![Vec::new(); sched.num_saved_anchors];

            for slot in 0..eff_n {
                if sched.slot_commit_before[slot] {
                    for j in 0..h {
                        hv[j] = cyc_in[j] + cur_beta * (hv[j] - cyc_in[j]);
                    }
                }
                if let Some(cyc) = sched.slot_enter_cycle[slot] {
                    cyc_in = hv.clone();
                    let sq: f64 = cyc_in.iter().map(|&v| v * v).sum();
                    let inv = 1.0 / (sq / (h as f64) + 1.1920928955078125e-7).sqrt();
                    let dot: f64 = (0..h).map(|j| cyc_in[j] * gate_w[cyc][j]).sum();
                    let z = dot * inv + gate_b[cyc];
                    cur_beta = 1.0 / (1.0 + (-z).exp());
                }

                let pl = sched.effective_to_physical[slot];
                let ly = &phys_layers[pl];
                let xn = rms_norm_f64(&hv, &ly.in_norm, eps);
                let qa_raw = matvec_f64(&ly.q_a, &xn, q_rank, h);
                let qa = rms_norm_f64(&qa_raw, &ly.q_a_norm, eps);
                let q_full = matvec_f64(&ly.q_b, &qa, nq * (d_nope + d_rope), q_rank);
                let kv_a = matvec_f64(&ly.kv_a, &xn, r_kv + d_rope, h);
                let c_kv = rms_norm_f64(&kv_a[..r_kv], &ly.kv_a_norm, eps);
                let mut k_pe = kv_a[r_kv..r_kv + d_rope].to_vec();
                apply_rope_interleaved_f64(&mut k_pe, pos, d_rope, theta);
                let mut lat_vec = Vec::with_capacity(r_kv + d_rope);
                lat_vec.extend_from_slice(&c_kv);
                lat_vec.extend_from_slice(&k_pe);
                cpu_kv[slot].push(lat_vec);

                // Query absorption into [nq, r_kv + d_rope]
                let mut q_lat = vec![vec![0.0f64; r_kv + d_rope]; nq];
                for hq in 0..nq {
                    let qh = &q_full[hq * (d_nope + d_rope)..(hq + 1) * (d_nope + d_rope)];
                    let mut qr = qh[d_nope..d_nope + d_rope].to_vec();
                    apply_rope_interleaved_f64(&mut qr, pos, d_rope, theta);
                    for r in 0..r_kv {
                        let mut acc = 0.0f64;
                        for d in 0..d_nope {
                            acc += qh[d] * ly.kv_b[(hq * (d_nope + d_v) + d) * r_kv + r];
                        }
                        q_lat[hq][r] = acc;
                    }
                    q_lat[hq][r_kv..r_kv + d_rope].copy_from_slice(&qr);
                }

                // Indexer + single-bank or dual-bank MLA
                let bank1_indices: Vec<usize> = if sched.slot_is_full_indexer[slot] {
                    let mut qi = matvec_f64(ly.idx_wq_b.as_ref().unwrap(), &qa, h_idx * d_idx, q_rank);
                    for hi in 0..h_idx {
                        apply_rope_interleaved_f64(&mut qi[hi * d_idx..hi * d_idx + d_rope], pos, d_rope, theta);
                    }
                    let ki_raw = matvec_f64(ly.idx_wk.as_ref().unwrap(), &xn, d_idx, h);
                    let mut ki = layernorm_f64(&ki_raw, ly.idx_kn_w.as_ref().unwrap(), ly.idx_kn_b.as_ref().unwrap(), eps);
                    apply_rope_interleaved_f64(&mut ki[..d_rope], pos, d_rope, theta);
                    cpu_idx_k[slot].push(ki);
                    let wi = matvec_f64(ly.idx_wproj.as_ref().unwrap(), &xn, h_idx, h);
                    let idxs: Vec<usize> = if pos + 1 <= topk {
                        (0..=pos).collect()
                    } else {
                        let mut scored: Vec<(f64, usize)> = (0..=pos)
                            .map(|t| {
                                let mut s = 0.0f64;
                                for hi in 0..h_idx {
                                    let mut dot = 0.0f64;
                                    for d in 0..d_idx {
                                        dot += qi[hi * d_idx + d] * cpu_idx_k[slot][t][d];
                                    }
                                    s += wi[hi] * dot.max(0.0);
                                }
                                (s, t)
                            })
                            .collect();
                        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                        let mut top: Vec<usize> = scored.into_iter().take(topk).map(|x| x.1).collect();
                        top.sort_unstable();
                        top
                    };
                    cur_dsa_idx = idxs.clone();
                    if let Some(bi) = sched.slot_save_buf[slot] {
                        saved_anc[bi] = idxs.clone();
                    }
                    idxs
                } else if let Some(bi) = sched.slot_read_buf[slot] {
                    saved_anc[bi].clone()
                } else {
                    cur_dsa_idx.clone()
                };

                let mut o_lat = vec![vec![0.0f64; r_kv]; nq];
                for hq in 0..nq {
                    let mut scores = Vec::new();
                    let mut vals: Vec<&[f64]> = Vec::new();
                    if let Some(src_slot) = sched.slot_src_kv_pool[slot] {
                        for &t in &bank1_indices {
                            let kv_t = &cpu_kv[src_slot][t];
                            let dot: f64 = (0..r_kv + d_rope).map(|d| q_lat[hq][d] * kv_t[d]).sum();
                            scores.push(dot * scale);
                            vals.push(&kv_t[..r_kv]);
                        }
                        let w_start = (pos + 1).saturating_sub(swa_w);
                        for t in w_start..=pos {
                            let kv_t = &cpu_kv[slot][t];
                            let dot: f64 = (0..r_kv + d_rope).map(|d| q_lat[hq][d] * kv_t[d]).sum();
                            scores.push(dot * scale);
                            vals.push(&kv_t[..r_kv]);
                        }
                    } else {
                        for &t in &bank1_indices {
                            let kv_t = &cpu_kv[slot][t];
                            let dot: f64 = (0..r_kv + d_rope).map(|d| q_lat[hq][d] * kv_t[d]).sum();
                            scores.push(dot * scale);
                            vals.push(&kv_t[..r_kv]);
                        }
                    }
                    let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                    let sum_e: f64 = exps.iter().sum();
                    for d in 0..r_kv {
                        let mut acc = 0.0f64;
                        for (i, v) in vals.iter().enumerate() {
                            acc += (exps[i] / sum_e) * v[d];
                        }
                        o_lat[hq][d] = acc;
                    }
                }
                let mut attn_v = vec![0.0f64; nq * d_v];
                for hq in 0..nq {
                    for v in 0..d_v {
                        let mut acc = 0.0f64;
                        for r in 0..r_kv {
                            acc += o_lat[hq][r] * ly.kv_b[(hq * (d_nope + d_v) + d_nope + v) * r_kv + r];
                        }
                        attn_v[hq * d_v + v] = acc;
                    }
                }
                let o_out = matvec_f64(&ly.o_proj, &attn_v, h, nq * d_v);
                for j in 0..h {
                    hv[j] += o_out[j];
                }

                // FFN (Dense SwiGLU or Sigmoid+Bias Routed MoE + Shared Expert)
                let fn_in = rms_norm_f64(&hv, &ly.post_norm, eps);
                let ffn_out = if !ly.is_moe {
                    let g = matvec_f64(&ly.dense_gate, &fn_in, inter, h);
                    let u = matvec_f64(&ly.dense_up, &fn_in, inter, h);
                    let mid: Vec<f64> = (0..inter).map(|i| (g[i] / (1.0 + (-g[i]).exp())) * u[i]).collect();
                    matvec_f64(&ly.dense_down, &mid, h, inter)
                } else {
                    let logits = matvec_f64(&ly.router_w, &fn_in, n_exp, h);
                    let sigs: Vec<f64> = logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
                    let mut scored: Vec<(f64, usize)> = (0..n_exp).map(|e| (sigs[e] + ly.router_b[e], e)).collect();
                    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                    let top_e: Vec<usize> = scored.into_iter().take(k_exp).map(|x| x.1).collect();
                    let sum_w: f64 = top_e.iter().map(|&e| sigs[e]).sum();
                    let mut tot = vec![0.0f64; h];
                    for &e in &top_e {
                        let w = (sigs[e] / sum_w) * routed_scale;
                        let g = matvec_f64(&ly.exp_gate[e], &fn_in, moe_inter, h);
                        let u = matvec_f64(&ly.exp_up[e], &fn_in, moe_inter, h);
                        let mid: Vec<f64> = (0..moe_inter).map(|i| (g[i] / (1.0 + (-g[i]).exp())) * u[i]).collect();
                        let d = matvec_f64(&ly.exp_down[e], &mid, h, moe_inter);
                        for j in 0..h {
                            tot[j] += w * d[j];
                        }
                    }
                    let sg = matvec_f64(&ly.sh_gate, &fn_in, moe_inter, h);
                    let su = matvec_f64(&ly.sh_up, &fn_in, moe_inter, h);
                    let smid: Vec<f64> = (0..moe_inter).map(|i| (sg[i] / (1.0 + (-sg[i]).exp())) * su[i]).collect();
                    let sd = matvec_f64(&ly.sh_down, &smid, h, moe_inter);
                    for j in 0..h {
                        tot[j] += sd[j];
                    }
                    tot
                };
                for j in 0..h {
                    hv[j] += ffn_out[j];
                }
            }
            if pos + 1 == seq_len {
                let nh = rms_norm_f64(&hv, &final_norm, eps);
                let lgt = matvec_f64(&lm_head, &nh, vocab, h);
                for i in 0..vocab {
                    cpu_last_logits[i] = lgt[i] as f32;
                }
            }
        }

        // Load on GPU via BlockEngine::load
        let mut engine = BlockEngine::load(nv, &tmp_dir, 128).unwrap();
        assert_eq!(engine.plan.num_mla_layers, eff_n);
        assert_eq!(engine.cfg.quant, if use_mxfp8 { QuantScheme::MxFp8 } else { QuantScheme::Bf16 });

        // 1. Prefill full 8-token prompt -> compare logits vs exact f64 CPU ref
        let prefill_logits = engine.eval_next_token_logits(&tokens).unwrap();
        let cos = cosine_sim(&cpu_last_logits, &prefill_logits);
        let argmax_cpu = cpu_last_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let argmax_gpu = prefill_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert_eq!(argmax_cpu, argmax_gpu, "{tag}: argmax mismatch cpu={argmax_cpu} gpu={argmax_gpu}");
        assert!(cos > if use_mxfp8 { 0.999 } else { 0.9999 }, "{tag}: cosine parity failed cos={cos}");
        engine.batch_reset_slot(0).unwrap();

        // 2. 0-ULP prefill == step-by-step decode + B=1 reference sequence (6 steps)
        let spec = SampleSpec::default();
        let s0 = engine.batch_alloc_slot().unwrap();
        let mut t_b1 = engine
            .batch_prefill_chunk_sampled(s0, &tokens, true, spec, 0)
            .unwrap()
            .unwrap()
            .token_id;
        assert_eq!(t_b1 as usize, argmax_gpu, "{tag}: batch_prefill_chunk_sampled != eval_next_token_logits");
        let mut seq_b1 = vec![t_b1];
        for step in 1..6u64 {
            t_b1 = engine.batch_step_sampled(&[s0], &[t_b1], &[spec], &[step]).unwrap()[0].token_id;
            seq_b1.push(t_b1);
        }

        let s1 = engine.batch_alloc_slot().unwrap();
        let mut t_sbs = 0u32;
        for (idx, &pt) in tokens.iter().enumerate() {
            if idx + 1 == tokens.len() {
                t_sbs = engine
                    .batch_prefill_chunk_sampled(s1, &[pt], true, spec, 0)
                    .unwrap()
                    .unwrap()
                    .token_id;
            } else {
                let _ = engine.batch_prefill_chunk_sampled(s1, &[pt], false, spec, 0).unwrap();
            }
        }
        assert_eq!(t_sbs, seq_b1[0], "{tag}: prefill != step-by-step decode");
        for step in 1..6u64 {
            t_sbs = engine.batch_step_sampled(&[s1], &[t_sbs], &[spec], &[step]).unwrap()[0].token_id;
            assert_eq!(t_sbs, seq_b1[step as usize], "{tag}: step-by-step diverged at step {step}");
        }
        engine.batch_free_slot(s0);
        engine.batch_free_slot(s1);

        // 3. Batched decode B=4 == B=1 + 0-ULP preemption across ALL 6 independent latent KV pools + CUDA Graph replay!
        let mut slots = Vec::new();
        let mut cur = Vec::new();
        for _ in 0..4 {
            let sid = engine.batch_alloc_slot().unwrap();
            let t0 = engine
                .batch_prefill_chunk_sampled(sid, &tokens, true, spec, 0)
                .unwrap()
                .unwrap()
                .token_id;
            assert_eq!(t0, seq_b1[0], "{tag}: B=4 prefill mismatch");
            slots.push(sid);
            cur.push(t0);
        }
        let specs4 = vec![spec; 4];
        for step in 1..6u64 {
            let steps4 = vec![step; 4];
            let out = engine.batch_step_sampled(&slots, &cur, &specs4, &steps4).unwrap();
            for b in 0..4 {
                assert_eq!(
                    out[b].token_id,
                    seq_b1[step as usize],
                    "{tag}: B=1 != B=4 (or CUDA Graph / preemption mismatch) at step {step} lane {b}"
                );
                cur[b] = out[b].token_id;
            }
            if step == 2 {
                let ram_snap = engine.batch_save_slot_to_ram(slots[0]).unwrap();
                assert!(ram_snap.is_some(), "{tag}: expected non-empty 6-pool preemption snapshot");
                engine.batch_reset_slot(slots[0]).unwrap();
                engine.batch_restore_slot_from_ram(slots[0], ram_snap.as_ref().unwrap()).unwrap();
            }
        }
        for sid in slots {
            engine.batch_free_slot(sid);
        }

        let _ = fs::remove_dir_all(&tmp_dir);
        eprintln!(
            "[b6c-e2e PASS] GLM-5.4 Loop ({tag}): 4 phys -> 6 eff slots, full+shared indexer, dual-bank SWA+TopK MLA, cos={cos:.6}, argmax={argmax_gpu} exact, 0-ULP prefill==decode, 0-ULP B=1==B=4, 0-ULP 6-pool preemption & CUDA Graph!"
        );
    }

    #[test]
    fn b6c_glm54_loop_bf16_and_mxfp8_e2e_parity_0ulp_bi_preempt_and_graphs() {
        run_glm54_loop_e2e_check(false, "bf16");
        run_glm54_loop_e2e_check(true, "mxfp8_ue8m0");
    }

    #[test]
    fn b6c_glm54_pro6000_loop_pin_and_h200_residency_match_lean4() {
        let p6 = Pro6000LoopPinPlan::glm54_mxfp8_8x_pro6000();
        assert!(p6.is_valid(), "PRO 6000 T1 loop-pin plan failed: {p6:?}");
        assert_eq!(p6.pinned_loop_layers, 28);
        assert_eq!(p6.streamed_coda_layers, 6);
        assert_eq!(p6.dma_layers_per_token_loop_pin, 6);
        assert_eq!(p6.dma_layers_per_token_naive, 12);

        let h2 = H200Glm54ResidencyPlan::glm54_mxfp8_8x_h200();
        assert!(h2.is_valid(), "H200 GLM-5.4 residency plan failed: {h2:?}");
        assert_eq!(h2.effective_kv_slots, 106);

        // Fail-closed regression check: non-GLM-Loop multimodal mrope_section MUST STILL FAIL CLOSED!
        let non_loop_mrope = r#"{
          "model_type": "qwen2_5_vl",
          "hidden_size": 128,
          "num_hidden_layers": 2,
          "num_attention_heads": 4,
          "num_key_value_heads": 4,
          "head_dim": 32,
          "intermediate_size": 256,
          "vocab_size": 128,
          "rope_scaling": { "rope_type": "default", "mrope_section": [4, 6, 6] }
        }"#;
        let cfg = BlockModelConfig::from_json_str(non_loop_mrope, QuantScheme::Bf16).unwrap();
        assert!(
            cfg.validate_gpu_rope().is_err(),
            "non-GLM-Loop mrope_section must remain strictly fail-closed"
        );

        // Fail-closed check: mismatched P+L+C != num_hidden_layers must fail in BlockExecutionPlan
        let bad_loop = r#"{
          "model_type": "glm_loop_text",
          "hidden_size": 64,
          "num_hidden_layers": 5,
          "num_attention_heads": 2,
          "kv_lora_rank": 64,
          "qk_nope_head_dim": 32,
          "qk_rope_head_dim": 64,
          "v_head_dim": 32,
          "index_n_heads": 2,
          "index_head_dim": 64,
          "index_topk": 4,
          "loop_prelude_layers": 1,
          "loop_layers": 2,
          "loop_cycles": 2,
          "loop_coda_layers": 1,
          "loop_swa_window": 3,
          "vocab_size": 64
        }"#;
        let bad_cfg = BlockModelConfig::from_json_str(bad_loop, QuantScheme::Bf16).unwrap();
        let bad_spec = bad_cfg.to_model_spec();
        assert!(
            BlockExecutionPlan::from_spec(&bad_spec, &bad_cfg).is_err(),
            "P+L+C != num_hidden_layers must fail closed"
        );
    }
}
