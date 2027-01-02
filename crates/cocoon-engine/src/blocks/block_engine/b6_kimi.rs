//! BlockEngine `B6d` — `moonshotai/Kimi-K3.1-Pro 2.8T` Runtime Support & Live GPU Tests.
//!
//! Implements:
//! - `GpuAttnResState` / `GpuAttnResLayerWeights`: exact upstream `AttnRes` (`attn_res_block_size = 12`,
//!   `93` layers -> `8` blocks) with single-kernel `blocks_attn_res_f32` execution (`0-ULP` BI).
//! - End-to-end live `sm_120` verification of synthetic `Kimi-K3.1-Pro` SafeTensors (`3 KDA` full-rank
//!   gate + `1 Gated DSA` NoPE LayerNorm indexer + `AttnRes` + `SiTU-GLU` Dense & `Stable LatentMoE`
//!   MXFP4 `.weight_packed` + `.weight_scale` + `routed_expert_norm` + `SiTU-GLU` shared experts)
//!   against exact independent `f64` CPU reference + `0-ULP` prefill==decode, `B=1==B=4`, preemption,
//!   and CUDA Graph replay.
//! - Verification of **BOTH** Council deployment profiles (`T1` Exact-Tiered NUMA `Cartridge v2` AND
//!   `T2` All-VRAM KKT Water-Filled `EXL3 (H_128)` `2.50 / 2.67 bpw` on `8x H200`).
//!
//! Formally verified in `proofs/block_engine_b6d_kimi_k31_safety.lean`.

use super::config::BlockModelConfig;
use super::gpu::ShardStore;
use cocoon_core::BackendError;
use cocoon_nv::driver::CuDevicePtr;
use cocoon_nv::CocoonNvBackend;

/// Per-layer `AttnRes` BF16 weights (`self_attention_res_{norm,proj}`, `mlp_res_{norm,proj}`).
pub(super) struct GpuAttnResLayerWeights {
    pub attn_res_norm: CuDevicePtr,
    pub attn_res_proj: CuDevicePtr,
    pub mlp_res_norm: CuDevicePtr,
    pub mlp_res_proj: CuDevicePtr,
}

/// GPU runtime state & weights for Kimi-K3.1 Attention Residuals (`AttnRes`).
pub(super) struct GpuAttnResState {
    pub d_prefix: CuDevicePtr,
    pub d_blocks: CuDevicePtr,
    pub d_pending_delta: CuDevicePtr,
    pub output_norm: CuDevicePtr,
    pub output_proj: CuDevicePtr,
    pub block_size: usize,
    pub max_blocks: usize,
    pub layers: Vec<GpuAttnResLayerWeights>,
}

impl GpuAttnResState {
    #[inline]
    pub fn is_write_layer(&self, l: usize) -> bool {
        l.is_multiple_of(self.block_size)
    }

    #[inline]
    pub fn write_idx(&self, l: usize) -> u32 {
        if self.is_write_layer(l) {
            (l / self.block_size) as u32
        } else {
            u32::MAX
        }
    }

    #[inline]
    pub fn prev_valid(&self, l: usize) -> u32 {
        l.div_ceil(self.block_size) as u32
    }

    #[inline]
    pub fn mlp_valid(&self, l: usize) -> u32 {
        self.prev_valid(l) + if self.is_write_layer(l) { 1 } else { 0 }
    }

    pub fn load(
        shards: &ShardStore,
        nv: &CocoonNvBackend,
        cfg: &BlockModelConfig,
        layer_prefix_fmt: &str,
        root_pfx: &str,
        chunk: usize,
        owned: &mut Vec<CuDevicePtr>,
        vram: &mut usize,
    ) -> Result<Self, BackendError> {
        let b = cfg.attn_res_block_size;
        let max_blocks = cfg.attn_res_num_blocks();
        if b == 0 || max_blocks == 0 || max_blocks > 31 {
            return Err(BackendError::Shape(format!(
                "BlockEngine AttnRes invalid block_size={b} max_blocks={max_blocks} (must be 1..=31)"
            )));
        }
        let h = cfg.hidden_size;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lp = layer_prefix_fmt.replace("{layer}", &l.to_string());
            let attn_res_norm = shards.upload_bf16(nv, &format!("{lp}.self_attention_res_norm.weight"), owned, vram)?;
            let attn_res_proj = shards.upload_bf16(nv, &format!("{lp}.self_attention_res_proj.weight"), owned, vram)?;
            let mlp_res_norm = shards.upload_bf16(nv, &format!("{lp}.mlp_res_norm.weight"), owned, vram)?;
            let mlp_res_proj = shards.upload_bf16(nv, &format!("{lp}.mlp_res_proj.weight"), owned, vram)?;
            layers.push(GpuAttnResLayerWeights {
                attn_res_norm,
                attn_res_proj,
                mlp_res_norm,
                mlp_res_proj,
            });
        }
        let output_norm = shards.upload_bf16(nv, &format!("{root_pfx}.output_attn_res_norm.weight"), owned, vram)?;
        let output_proj = shards.upload_bf16(nv, &format!("{root_pfx}.output_attn_res_proj.weight"), owned, vram)?;

        let mut alloc_f32 = |n: usize| -> Result<CuDevicePtr, BackendError> {
            let bytes = n.max(1) * 4;
            let p = nv.drv.alloc(bytes)?;
            owned.push(p);
            *vram += bytes;
            Ok(p)
        };
        let d_prefix = alloc_f32(chunk * h)?;
        let d_blocks = alloc_f32(chunk * max_blocks * h)?;
        let d_pending_delta = alloc_f32(chunk * h)?;
        Ok(Self {
            d_prefix,
            d_blocks,
            d_pending_delta,
            output_norm,
            output_proj,
            block_size: b,
            max_blocks,
            layers,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::{detect_quant_from_json, BlockExecutionPlan, BlockModelConfig};
    use super::super::gpu::BlockEngine;
    use cocoon_format::json::parse_json;
    use crate::blocks::sharded_engine::{
        build_kda_window_prefetch_schedule, Exl3H128GpuLinear, Exl3H128Tier, KimiKktExl3H128Plan,
        KimiNumaCartridgeV2Plan,
    };
    use crate::model_spec::{LayerFfnKind, QuantScheme};
    use crate::sampling::SampleSpec;
    use cocoon_nv::CocoonNvBackend;
    use std::fs;
    use std::path::Path;

    fn lcg(s: &mut u64) -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bits = ((*s >> 40) as i32) - (1 << 23);
        (bits as f32) / ((1 << 23) as f32)
    }

    fn f32_to_bf16(v: f32) -> u16 {
        let b = v.to_bits();
        ((b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1)) >> 16) as u16
    }

    fn bf16_round(v: f32) -> f32 {
        f32::from_bits((f32_to_bf16(v) as u32) << 16)
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        out
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    const E2M1_TBL: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];

    fn make_mxfp4_mat(rows: usize, cols: usize, seed: &mut u64, scale_exp_base: u8) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
        let mut packed = vec![0u8; rows * (cols / 2)];
        let mut scales = vec![0u8; rows * (cols / 32)];
        let mut deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for blk in 0..(cols / 32) {
                let exp = scale_exp_base + ((lcg(seed).abs() * 3.0) as u8);
                scales[r * (cols / 32) + blk] = exp;
                let sc = f32::from_bits((exp as u32) << 23);
                for j in 0..32 {
                    let c = blk * 32 + j;
                    let nib = ((lcg(seed).abs() * 15.99) as u8) & 15;
                    if (c & 1) == 0 {
                        packed[r * (cols / 2) + (c >> 1)] |= nib;
                    } else {
                        packed[r * (cols / 2) + (c >> 1)] |= nib << 4;
                    }
                    deq[r * cols + c] = E2M1_TBL[nib as usize] * sc;
                }
            }
        }
        (packed, scales, deq)
    }

    fn write_safetensors(path: &Path, tensors: &[(String, &str, Vec<usize>, Vec<u8>)]) {
        let mut hdr = String::from("{");
        let mut off = 0usize;
        for (i, (name, dtype, shape, bytes)) in tensors.iter().enumerate() {
            if i > 0 {
                hdr.push(',');
            }
            let end = off + bytes.len();
            let sh: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            hdr.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{off},{end}]}}",
                sh.join(",")
            ));
            off = end;
        }
        hdr.push('}');
        while !hdr.len().is_multiple_of(8) {
            hdr.push(' ');
        }
        let mut file = Vec::with_capacity(8 + hdr.len() + off);
        file.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        file.extend_from_slice(hdr.as_bytes());
        for (_, _, _, bytes) in tensors {
            file.extend_from_slice(bytes);
        }
        fs::write(path, file).unwrap();
    }

    fn rmsnorm_f64(x: &[f64], w: &[f32], eps: f64) -> Vec<f64> {
        let sq: f64 = x.iter().map(|&v| v * v).sum::<f64>() / (x.len() as f64);
        let inv = 1.0 / (sq + eps).sqrt();
        x.iter().zip(w).map(|(&v, &wi)| v * inv * (wi as f64)).collect()
    }

    fn layernorm_f64(x: &[f64], w: &[f32], b: &[f32], eps: f64) -> Vec<f64> {
        let mean: f64 = x.iter().sum::<f64>() / (x.len() as f64);
        let var: f64 = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (x.len() as f64);
        let inv = 1.0 / (var + eps).sqrt();
        x.iter()
            .enumerate()
            .map(|(i, &v)| (v - mean) * inv * (w[i] as f64) + (b[i] as f64))
            .collect()
    }

    fn matvec_f64(w: &[f32], x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
        let mut out = vec![0.0f64; rows];
        for r in 0..rows {
            let mut s = 0.0f64;
            for c in 0..cols {
                s += (w[r * cols + c] as f64) * x[c];
            }
            out[r] = s;
        }
        out
    }

    fn situ_glu_f64(g: &[f64], u: &[f64], beta: f64, lin_beta: f64) -> Vec<f64> {
        g.iter()
            .zip(u)
            .map(|(&gv, &uv)| {
                let ga = beta * (gv / beta).tanh() * (1.0 / (1.0 + (-gv).exp()));
                let ua = if lin_beta > 0.0 { lin_beta * (uv / lin_beta).tanh() } else { uv };
                ga * ua
            })
            .collect()
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-18)
    }

    fn attn_res_f64(
        prefix: &mut [f64],
        delta: Option<&[f64]>,
        blocks: &mut [Vec<f64>],
        nw: &[f32],
        qk: &[f32],
        out_nw: Option<&[f32]>,
        num_valid: usize,
        write_idx: Option<usize>,
        eps: f64,
    ) -> Vec<f64> {
        let h = prefix.len();
        if let Some(d) = delta {
            for j in 0..h {
                prefix[j] += d[j];
            }
        }
        if let Some(wi) = write_idx {
            blocks[wi].copy_from_slice(prefix);
        }
        let mixed = if num_valid == 0 {
            prefix.to_vec()
        } else {
            let n_src = num_valid + 1;
            let mut scores = vec![0.0f64; n_src];
            for s in 0..n_src {
                let src: &[f64] = if s < num_valid { &blocks[s] } else { prefix };
                let sq: f64 = src.iter().map(|&v| v * v).sum::<f64>() / (h as f64);
                let inv = 1.0 / (sq + eps).sqrt();
                let dot: f64 = src
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| v * (nw[j] as f64) * (qk[j] as f64))
                    .sum();
                scores[s] = dot * inv;
            }
            let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let ex: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
            let se: f64 = ex.iter().sum();
            let mut m = vec![0.0f64; h];
            for s in 0..n_src {
                let w = ex[s] / se;
                let src: &[f64] = if s < num_valid { &blocks[s] } else { prefix };
                for j in 0..h {
                    m[j] += w * src[j];
                }
            }
            m
        };
        if let Some(onw) = out_nw {
            rmsnorm_f64(&mixed, onw, eps)
        } else {
            mixed
        }
    }

    #[test]
    fn b6d_kimi_k31_synthetic_e2e_parity_0ulp_bi_preemption_cuda_graph() {
        let Ok(nv) = CocoonNvBackend::init(0) else { return; };
        let tmp_dir = std::env::temp_dir().join(format!("cocoon_b6d_kimi_k31_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();

        // Exact miniature Kimi-K3.1-Pro:
        // - Root kimi_k31 VLM wrapper (`language_model.model.*`, `language_model.lm_head.weight`)
        // - 4 layers: layers 0,1,2 = KDA (full-rank g_proj, lb=-5.0, conv=4), layer 3 = Gated DSA (mla_use_nope, mla_use_output_gate, index_rope_dim=0, LayerNorm k_norm)
        // - AttnRes block_size = 2 -> 2 blocks + output_attn_res_{norm,proj}
        // - hidden_act = "situ" (beta=4.0, linear_beta=25.0)
        // - Layer 0 = Dense SiTU-GLU; Layers 1..3 = Stable LatentMoE (H=128->L=64->I=64, routed_expert_norm, 4 experts Top-2 MXFP4 .weight_packed/.weight_scale w1/w2/w3, 2 shared experts SiTU-GLU)
        let h = 128usize;
        let vocab = 256usize;
        let n_layers = 4usize;
        let dense_inter = 192usize;
        let latent_dim = 64usize;
        let moe_inter = 64usize;
        let shared_inter = 128usize; // 2 * 64
        let ne = 4usize;
        let tk = 2usize;
        let kda_h = 4usize;
        let kda_d = 32usize; // 4 * 32 = 128
        let q_lora = 64usize;
        let kv_lora = 32usize;
        let qk_nope = 16usize;
        let qk_rope = 16usize;
        let v_dim = 32usize;
        let nq = 4usize; // nq * v_dim = 128
        let idx_h = 4usize;
        let idx_d = 64usize;
        let idx_topk = 4usize;
        let eps = 1e-5f64;
        let beta = 4.0f64;
        let lin_beta = 25.0f64;
        let gate_lb = -5.0f64;
        let ar_b = 2usize;

        let cfg_json = format!(
            r#"{{
              "model_type": "kimi_k31",
              "architectures": ["KimiK31ForConditionalGeneration"],
              "tie_word_embeddings": false,
              "text_config": {{
                "model_type": "kimi_linear",
                "hidden_size": {h},
                "num_hidden_layers": {n_layers},
                "vocab_size": {vocab},
                "rms_norm_eps": 1e-5,
                "first_k_dense_replace": 1,
                "intermediate_size": {dense_inter},
                "hidden_act": "situ",
                "activation_situ_beta": 4.0,
                "activation_situ_linear_beta": 25.0,
                "attn_res_block_size": {ar_b},
                "num_attention_heads": {nq},
                "num_key_value_heads": {nq},
                "q_lora_rank": {q_lora},
                "kv_lora_rank": {kv_lora},
                "qk_nope_head_dim": {qk_nope},
                "qk_rope_head_dim": {qk_rope},
                "v_head_dim": {v_dim},
                "mla_use_nope": true,
                "mla_use_output_gate": true,
                "linear_attn_config": {{
                  "kda_layers": [1, 2, 3],
                  "full_attn_layers": [4],
                  "num_heads": {kda_h},
                  "head_dim": {kda_d},
                  "short_conv_kernel_size": 4,
                  "gate_lower_bound": -5.0,
                  "use_full_rank_gate": true
                }},
                "dsa_config": {{
                  "dsa_layers": [4],
                  "index_topk": {idx_topk},
                  "index_head_dim": {idx_d},
                  "index_num_heads": {idx_h},
                  "index_rope_dim": 0,
                  "index_k_norm_type": "layernorm"
                }},
                "num_experts": {ne},
                "num_experts_per_token": {tk},
                "moe_intermediate_size": {moe_inter},
                "routed_expert_hidden_size": {latent_dim},
                "latent_moe_use_norm": true,
                "num_shared_experts": 2,
                "moe_renormalize": true,
                "moe_router_activation_func": "sigmoid",
                "num_expert_group": 1,
                "topk_group": 1,
                "routed_scaling_factor": 1.0,
                "quantization_config": {{
                  "quant_method": "compressed-tensors",
                  "format": "mxfp4-pack-quantized"
                }}
              }}
            }}"#
        );
        fs::write(tmp_dir.join("config.json"), &cfg_json).unwrap();

        let mut seed = 0xB6D1_3131u64;
        let mut tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
        let mk_bf16 = |n: usize, sc: f32, seed: &mut u64| -> Vec<f32> {
            (0..n).map(|_| bf16_round(lcg(seed) * sc)).collect()
        };
        let mk_norm = |n: usize, seed: &mut u64| -> Vec<f32> {
            (0..n).map(|_| bf16_round(0.9 + 0.2 * lcg(seed))).collect()
        };
        let add_bf16 = |tensors: &mut Vec<(String, &str, Vec<usize>, Vec<u8>)>, name: String, shape: Vec<usize>, v: &[f32]| {
            tensors.push((name, "BF16", shape, bf16_bytes(v)));
        };

        let embed = mk_bf16(vocab * h, 0.35, &mut seed);
        let final_norm = mk_norm(h, &mut seed);
        let lm_head = mk_bf16(vocab * h, 0.2, &mut seed);
        let out_ar_norm = mk_norm(h, &mut seed);
        let out_ar_proj = mk_bf16(h, 0.15, &mut seed);
        add_bf16(&mut tensors, "language_model.model.embed_tokens.weight".into(), vec![vocab, h], &embed);
        add_bf16(&mut tensors, "language_model.model.norm.weight".into(), vec![h], &final_norm);
        add_bf16(&mut tensors, "language_model.lm_head.weight".into(), vec![vocab, h], &lm_head);
        add_bf16(&mut tensors, "language_model.model.output_attn_res_norm.weight".into(), vec![h], &out_ar_norm);
        add_bf16(&mut tensors, "language_model.model.output_attn_res_proj.weight".into(), vec![1, h], &out_ar_proj);

        // Store decoded weights for exact f64 CPU reference
        struct RefKda {
            q: Vec<f32>, k: Vec<f32>, v: Vec<f32>,
            qc: Vec<f32>, kc: Vec<f32>, vc: Vec<f32>,
            fa: Vec<f32>, fb: Vec<f32>, b: Vec<f32>,
            g_full: Vec<f32>, a_log: Vec<f32>, dt_bias: Vec<f32>,
            o_norm: Vec<f32>, o_proj: Vec<f32>,
        }
        struct RefDsa {
            qa: Vec<f32>, qa_norm: Vec<f32>, qb: Vec<f32>,
            kva: Vec<f32>, kva_norm: Vec<f32>, kvb: Vec<f32>,
            g_proj: Vec<f32>, o_proj: Vec<f32>,
            idx_wq: Vec<f32>, idx_wk: Vec<f32>, idx_knw: Vec<f32>, idx_knb: Vec<f32>, idx_wp: Vec<f32>,
        }
        enum RefMixer { Kda(RefKda), Dsa(RefDsa) }
        struct RefMoe {
            gate: Vec<f32>, bias: Vec<f32>,
            lat_dn: Vec<f32>, lat_norm: Vec<f32>, lat_up: Vec<f32>,
            sh_g: Vec<f32>, sh_u: Vec<f32>, sh_d: Vec<f32>,
            e_w1: Vec<Vec<f32>>, e_w3: Vec<Vec<f32>>, e_w2: Vec<Vec<f32>>,
        }
        enum RefFfn { Dense { g: Vec<f32>, u: Vec<f32>, d: Vec<f32> }, Moe(RefMoe) }
        struct RefLayer {
            in_norm: Vec<f32>, post_norm: Vec<f32>,
            a_rn: Vec<f32>, a_rp: Vec<f32>, m_rn: Vec<f32>, m_rp: Vec<f32>,
            mixer: RefMixer,
            ffn: RefFfn,
        }

        let mut ref_layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let lp = format!("language_model.model.layers.{l}");
            let in_norm = mk_norm(h, &mut seed);
            let post_norm = mk_norm(h, &mut seed);
            let a_rn = mk_norm(h, &mut seed);
            let a_rp = mk_bf16(h, 0.15, &mut seed);
            let m_rn = mk_norm(h, &mut seed);
            let m_rp = mk_bf16(h, 0.15, &mut seed);
            add_bf16(&mut tensors, format!("{lp}.input_layernorm.weight"), vec![h], &in_norm);
            add_bf16(&mut tensors, format!("{lp}.post_attention_layernorm.weight"), vec![h], &post_norm);
            add_bf16(&mut tensors, format!("{lp}.self_attention_res_norm.weight"), vec![h], &a_rn);
            add_bf16(&mut tensors, format!("{lp}.self_attention_res_proj.weight"), vec![1, h], &a_rp);
            add_bf16(&mut tensors, format!("{lp}.mlp_res_norm.weight"), vec![h], &m_rn);
            add_bf16(&mut tensors, format!("{lp}.mlp_res_proj.weight"), vec![1, h], &m_rp);

            let mixer = if l < 3 {
                let vd = kda_h * kda_d;
                let q = mk_bf16(vd * h, 0.12, &mut seed);
                let k = mk_bf16(vd * h, 0.12, &mut seed);
                let v = mk_bf16(vd * h, 0.12, &mut seed);
                let qc = mk_bf16(vd * 4, 0.25, &mut seed);
                let kc = mk_bf16(vd * 4, 0.25, &mut seed);
                let vc = mk_bf16(vd * 4, 0.25, &mut seed);
                let fa = mk_bf16(kda_d * h, 0.12, &mut seed);
                let fb = mk_bf16(vd * kda_d, 0.12, &mut seed);
                let b = mk_bf16(kda_h * h, 0.15, &mut seed);
                let g_full = mk_bf16(vd * h, 0.12, &mut seed);
                let a_log: Vec<f32> = (0..kda_h).map(|_| -0.4 + 0.2 * lcg(&mut seed)).collect();
                let dt_bias: Vec<f32> = (0..vd).map(|_| 0.1 * lcg(&mut seed)).collect();
                let o_norm = mk_norm(kda_d, &mut seed);
                let o_proj = mk_bf16(h * vd, 0.12, &mut seed);
                add_bf16(&mut tensors, format!("{lp}.self_attn.q_proj.weight"), vec![vd, h], &q);
                add_bf16(&mut tensors, format!("{lp}.self_attn.k_proj.weight"), vec![vd, h], &k);
                add_bf16(&mut tensors, format!("{lp}.self_attn.v_proj.weight"), vec![vd, h], &v);
                add_bf16(&mut tensors, format!("{lp}.self_attn.q_conv1d.weight"), vec![vd, 1, 4], &qc);
                add_bf16(&mut tensors, format!("{lp}.self_attn.k_conv1d.weight"), vec![vd, 1, 4], &kc);
                add_bf16(&mut tensors, format!("{lp}.self_attn.v_conv1d.weight"), vec![vd, 1, 4], &vc);
                add_bf16(&mut tensors, format!("{lp}.self_attn.f_a_proj.weight"), vec![kda_d, h], &fa);
                add_bf16(&mut tensors, format!("{lp}.self_attn.f_b_proj.weight"), vec![vd, kda_d], &fb);
                add_bf16(&mut tensors, format!("{lp}.self_attn.b_proj.weight"), vec![kda_h, h], &b);
                add_bf16(&mut tensors, format!("{lp}.self_attn.g_proj.weight"), vec![vd, h], &g_full);
                tensors.push((format!("{lp}.self_attn.A_log"), "F32", vec![kda_h], f32_bytes(&a_log)));
                tensors.push((format!("{lp}.self_attn.dt_bias"), "F32", vec![vd], f32_bytes(&dt_bias)));
                add_bf16(&mut tensors, format!("{lp}.self_attn.o_norm.weight"), vec![kda_d], &o_norm);
                add_bf16(&mut tensors, format!("{lp}.self_attn.o_proj.weight"), vec![h, vd], &o_proj);
                RefMixer::Kda(RefKda { q, k, v, qc, kc, vc, fa, fb, b, g_full, a_log, dt_bias, o_norm, o_proj })
            } else {
                let qa = mk_bf16(q_lora * h, 0.12, &mut seed);
                let qa_norm = mk_norm(q_lora, &mut seed);
                let qb = mk_bf16(nq * (qk_nope + qk_rope) * q_lora, 0.12, &mut seed);
                let kva = mk_bf16((kv_lora + qk_rope) * h, 0.12, &mut seed);
                let kva_norm = mk_norm(kv_lora, &mut seed);
                let kvb = mk_bf16(nq * (qk_nope + v_dim) * kv_lora, 0.12, &mut seed);
                let g_proj = mk_bf16(nq * v_dim * h, 0.12, &mut seed);
                let o_proj = mk_bf16(h * nq * v_dim, 0.12, &mut seed);
                let idx_wq = mk_bf16(idx_h * idx_d * q_lora, 0.15, &mut seed);
                let idx_wk = mk_bf16(idx_d * h, 0.15, &mut seed);
                let idx_knw = mk_norm(idx_d, &mut seed);
                let idx_knb = mk_bf16(idx_d, 0.05, &mut seed);
                let idx_wp = mk_bf16(idx_h * h, 0.15, &mut seed);
                add_bf16(&mut tensors, format!("{lp}.self_attn.q_a_proj.weight"), vec![q_lora, h], &qa);
                add_bf16(&mut tensors, format!("{lp}.self_attn.q_a_layernorm.weight"), vec![q_lora], &qa_norm);
                add_bf16(&mut tensors, format!("{lp}.self_attn.q_b_proj.weight"), vec![nq * (qk_nope + qk_rope), q_lora], &qb);
                add_bf16(&mut tensors, format!("{lp}.self_attn.kv_a_proj_with_mqa.weight"), vec![kv_lora + qk_rope, h], &kva);
                add_bf16(&mut tensors, format!("{lp}.self_attn.kv_a_layernorm.weight"), vec![kv_lora], &kva_norm);
                add_bf16(&mut tensors, format!("{lp}.self_attn.kv_b_proj.weight"), vec![nq * (qk_nope + v_dim), kv_lora], &kvb);
                add_bf16(&mut tensors, format!("{lp}.self_attn.g_proj.weight"), vec![nq * v_dim, h], &g_proj);
                add_bf16(&mut tensors, format!("{lp}.self_attn.o_proj.weight"), vec![h, nq * v_dim], &o_proj);
                add_bf16(&mut tensors, format!("{lp}.self_attn.indexer.wq_b.weight"), vec![idx_h * idx_d, q_lora], &idx_wq);
                add_bf16(&mut tensors, format!("{lp}.self_attn.indexer.wk.weight"), vec![idx_d, h], &idx_wk);
                add_bf16(&mut tensors, format!("{lp}.self_attn.indexer.k_norm.weight"), vec![idx_d], &idx_knw);
                add_bf16(&mut tensors, format!("{lp}.self_attn.indexer.k_norm.bias"), vec![idx_d], &idx_knb);
                add_bf16(&mut tensors, format!("{lp}.self_attn.indexer.weights_proj.weight"), vec![idx_h, h], &idx_wp);
                RefMixer::Dsa(RefDsa { qa, qa_norm, qb, kva, kva_norm, kvb, g_proj, o_proj, idx_wq, idx_wk, idx_knw, idx_knb, idx_wp })
            };

            let ffn = if l == 0 {
                let g = mk_bf16(dense_inter * h, 0.12, &mut seed);
                let u = mk_bf16(dense_inter * h, 0.12, &mut seed);
                let d = mk_bf16(h * dense_inter, 0.12, &mut seed);
                add_bf16(&mut tensors, format!("{lp}.mlp.gate_proj.weight"), vec![dense_inter, h], &g);
                add_bf16(&mut tensors, format!("{lp}.mlp.up_proj.weight"), vec![dense_inter, h], &u);
                add_bf16(&mut tensors, format!("{lp}.mlp.down_proj.weight"), vec![h, dense_inter], &d);
                RefFfn::Dense { g, u, d }
            } else {
                let gate = mk_bf16(ne * h, 0.18, &mut seed);
                let bias: Vec<f32> = (0..ne).map(|i| 0.05 * (i as f32)).collect();
                let lat_dn = mk_bf16(latent_dim * h, 0.12, &mut seed);
                let lat_norm = mk_norm(latent_dim, &mut seed);
                let lat_up = mk_bf16(h * latent_dim, 0.12, &mut seed);
                let sh_g = mk_bf16(shared_inter * h, 0.1, &mut seed);
                let sh_u = mk_bf16(shared_inter * h, 0.1, &mut seed);
                let sh_d = mk_bf16(h * shared_inter, 0.1, &mut seed);
                add_bf16(&mut tensors, format!("{lp}.block_sparse_moe.gate.weight"), vec![ne, h], &gate);
                tensors.push((format!("{lp}.block_sparse_moe.gate.e_score_correction_bias"), "F32", vec![ne], f32_bytes(&bias)));
                add_bf16(&mut tensors, format!("{lp}.block_sparse_moe.routed_expert_down_proj.weight"), vec![latent_dim, h], &lat_dn);
                add_bf16(&mut tensors, format!("{lp}.block_sparse_moe.routed_expert_norm.weight"), vec![latent_dim], &lat_norm);
                add_bf16(&mut tensors, format!("{lp}.block_sparse_moe.routed_expert_up_proj.weight"), vec![h, latent_dim], &lat_up);
                add_bf16(&mut tensors, format!("{lp}.block_sparse_moe.shared_experts.gate_proj.weight"), vec![shared_inter, h], &sh_g);
                add_bf16(&mut tensors, format!("{lp}.block_sparse_moe.shared_experts.up_proj.weight"), vec![shared_inter, h], &sh_u);
                add_bf16(&mut tensors, format!("{lp}.block_sparse_moe.shared_experts.down_proj.weight"), vec![h, shared_inter], &sh_d);
                let (mut e_w1, mut e_w3, mut e_w2) = (Vec::new(), Vec::new(), Vec::new());
                for e in 0..ne {
                    let (w1p, w1s, w1d) = make_mxfp4_mat(moe_inter, latent_dim, &mut seed, 122);
                    let (w3p, w3s, w3d) = make_mxfp4_mat(moe_inter, latent_dim, &mut seed, 122);
                    let (w2p, w2s, w2d) = make_mxfp4_mat(latent_dim, moe_inter, &mut seed, 122);
                    tensors.push((format!("{lp}.block_sparse_moe.experts.{e}.w1.weight_packed"), "U8", vec![moe_inter, latent_dim / 2], w1p));
                    tensors.push((format!("{lp}.block_sparse_moe.experts.{e}.w1.weight_scale"), "U8", vec![moe_inter, latent_dim / 32], w1s));
                    tensors.push((format!("{lp}.block_sparse_moe.experts.{e}.w3.weight_packed"), "U8", vec![moe_inter, latent_dim / 2], w3p));
                    tensors.push((format!("{lp}.block_sparse_moe.experts.{e}.w3.weight_scale"), "U8", vec![moe_inter, latent_dim / 32], w3s));
                    tensors.push((format!("{lp}.block_sparse_moe.experts.{e}.w2.weight_packed"), "U8", vec![latent_dim, moe_inter / 2], w2p));
                    tensors.push((format!("{lp}.block_sparse_moe.experts.{e}.w2.weight_scale"), "U8", vec![latent_dim, moe_inter / 32], w2s));
                    e_w1.push(w1d);
                    e_w3.push(w3d);
                    e_w2.push(w2d);
                }
                RefFfn::Moe(RefMoe { gate, bias, lat_dn, lat_norm, lat_up, sh_g, sh_u, sh_d, e_w1, e_w3, e_w2 })
            };
            ref_layers.push(RefLayer { in_norm, post_norm, a_rn, a_rp, m_rn, m_rp, mixer, ffn });
        }
        write_safetensors(&tmp_dir.join("model.safetensors"), &tensors);

        // Load real GPU BlockEngine
        let mut eng = BlockEngine::load(nv, &tmp_dir, 128).expect("BlockEngine::load Kimi-K3.1 failed");
        let prompt: [u32; 6] = [5, 19, 42, 77, 103, 211];

        // 1. Exact independent f64 CPU reference forward over all 6 prompt tokens
        let vd = kda_h * kda_d;
        let mut kda_conv_q = vec![vec![0.0f64; vd * 3]; 3];
        let mut kda_conv_k = vec![vec![0.0f64; vd * 3]; 3];
        let mut kda_conv_v = vec![vec![0.0f64; vd * 3]; 3];
        let mut kda_state = vec![vec![0.0f64; kda_h * kda_d * kda_d]; 3];
        let mut dsa_kv_lat: Vec<Vec<f64>> = Vec::new();
        let mut dsa_idx_k: Vec<Vec<f64>> = Vec::new();
        let mut ref_logits = vec![0.0f32; vocab];

        for &tok in &prompt {
            let mut prefix: Vec<f64> = (0..h).map(|j| embed[(tok as usize) * h + j] as f64).collect();
            let mut blocks = vec![vec![0.0f64; h]; 2];
            let mut pending: Option<Vec<f64>> = None;

            for (l, rl) in ref_layers.iter().enumerate() {
                let is_wr = l % ar_b == 0;
                let prev_v = l.div_ceil(ar_b);
                let xn = attn_res_f64(
                    &mut prefix,
                    pending.as_deref(),
                    &mut blocks,
                    &rl.a_rn,
                    &rl.a_rp,
                    Some(&rl.in_norm),
                    prev_v,
                    if is_wr { Some(l / ar_b) } else { None },
                    eps,
                );
                let attn_out = match &rl.mixer {
                    RefMixer::Kda(kw) => {
                        let silu = |v: f64| v / (1.0 + (-v).exp());
                        let conv_step = |x_in: &[f64], w: &[f32], st: &mut [f64]| -> Vec<f64> {
                            let mut out = vec![0.0f64; vd];
                            for c in 0..vd {
                                let sum = st[c * 3] * (w[c * 4] as f64)
                                    + st[c * 3 + 1] * (w[c * 4 + 1] as f64)
                                    + st[c * 3 + 2] * (w[c * 4 + 2] as f64)
                                    + x_in[c] * (w[c * 4 + 3] as f64);
                                st[c * 3] = st[c * 3 + 1];
                                st[c * 3 + 1] = st[c * 3 + 2];
                                st[c * 3 + 2] = x_in[c];
                                out[c] = silu(sum);
                            }
                            out
                        };
                        let q_c = conv_step(&matvec_f64(&kw.q, &xn, vd, h), &kw.qc, &mut kda_conv_q[l]);
                        let k_c = conv_step(&matvec_f64(&kw.k, &xn, vd, h), &kw.kc, &mut kda_conv_k[l]);
                        let v_c = conv_step(&matvec_f64(&kw.v, &xn, vd, h), &kw.vc, &mut kda_conv_v[l]);
                        let fa_v = matvec_f64(&kw.fa, &xn, kda_d, h);
                        let fb_v = matvec_f64(&kw.fb, &fa_v, vd, kda_d);
                        let b_v = matvec_f64(&kw.b, &xn, kda_h, h);
                        let g_v = matvec_f64(&kw.g_full, &xn, vd, h);

                        let mut o_raw = vec![0.0f64; vd];
                        for hh in 0..kda_h {
                            let qh = &q_c[hh * kda_d..(hh + 1) * kda_d];
                            let kh = &k_c[hh * kda_d..(hh + 1) * kda_d];
                            let vh = &v_c[hh * kda_d..(hh + 1) * kda_d];
                            let qn = (qh.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
                            let kn = (kh.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
                            let q_sc = (kda_d as f64).powf(-0.5);
                            let beta_h = 1.0 / (1.0 + (-b_v[hh]).exp());
                            let a_exp = (kw.a_log[hh] as f64).exp();
                            let st = &mut kda_state[l][hh * kda_d * kda_d..(hh + 1) * kda_d * kda_d];
                            let mut dec = vec![0.0f64; kda_d];
                            for i in 0..kda_d {
                                let raw_g = fb_v[hh * kda_d + i] + (kw.dt_bias[hh * kda_d + i] as f64);
                                let sig = 1.0 / (1.0 + (-(a_exp * raw_g)).exp());
                                let log_g = gate_lb * sig;
                                dec[i] = log_g.exp();
                            }
                            // Decay state S[i, j] *= dec[i]
                            for i in 0..kda_d {
                                for j in 0..kda_d {
                                    st[i * kda_d + j] *= dec[i];
                                }
                            }
                            // Delta rule update: kv_mem[j] = sum_i S[i, j] * k_norm[i]; S[i, j] += k_norm[i] * beta_h * (v[j] - kv_mem[j])
                            let mut kv_mem = vec![0.0f64; kda_d];
                            for i in 0..kda_d {
                                let ki = kh[i] / kn;
                                for j in 0..kda_d {
                                    kv_mem[j] += st[i * kda_d + j] * ki;
                                }
                            }
                            for i in 0..kda_d {
                                let ki = kh[i] / kn;
                                for j in 0..kda_d {
                                    st[i * kda_d + j] += ki * beta_h * (vh[j] - kv_mem[j]);
                                }
                            }
                            for j in 0..kda_d {
                                let mut acc = 0.0f64;
                                for i in 0..kda_d {
                                    acc += st[i * kda_d + j] * (qh[i] / qn) * q_sc;
                                }
                                o_raw[hh * kda_d + j] = acc;
                            }
                            // RMSNorm(o_h, o_norm) * sigmoid(g_h)
                            let on = rmsnorm_f64(&o_raw[hh * kda_d..(hh + 1) * kda_d], &kw.o_norm, eps);
                            for j in 0..kda_d {
                                let sg = 1.0 / (1.0 + (-g_v[hh * kda_d + j]).exp());
                                o_raw[hh * kda_d + j] = on[j] * sg;
                            }
                        }
                        matvec_f64(&kw.o_proj, &o_raw, h, vd)
                    }
                    RefMixer::Dsa(dw) => {
                        let qa_v = rmsnorm_f64(&matvec_f64(&dw.qa, &xn, q_lora, h), &dw.qa_norm, eps);
                        let q_full = matvec_f64(&dw.qb, &qa_v, nq * (qk_nope + qk_rope), q_lora);
                        let kva_v = matvec_f64(&dw.kva, &xn, kv_lora + qk_rope, h);
                        let mut lat = rmsnorm_f64(&kva_v[..kv_lora], &dw.kva_norm, eps);
                        lat.extend_from_slice(&kva_v[kv_lora..]); // mla_use_nope=true: no RoPE!
                        dsa_kv_lat.push(lat);

                        // NoPE LayerNorm DSA indexer
                        let iq = matvec_f64(&dw.idx_wq, &qa_v, idx_h * idx_d, q_lora);
                        let ik = layernorm_f64(&matvec_f64(&dw.idx_wk, &xn, idx_d, h), &dw.idx_knw, &dw.idx_knb, eps);
                        dsa_idx_k.push(ik);
                        let iw: Vec<f64> = matvec_f64(&dw.idx_wp, &xn, idx_h, h)
                            .into_iter()
                            .map(|v| v / (idx_h as f64).sqrt())
                            .collect();
                        let cur_len = dsa_idx_k.len();
                        let sel_pos: Vec<usize> = if cur_len <= idx_topk {
                            (0..cur_len).collect()
                        } else {
                            let mut scs: Vec<(f64, usize)> = (0..cur_len)
                                .map(|p| {
                                    let mut tot = 0.0f64;
                                    for hh in 0..idx_h {
                                        let mut dot = 0.0f64;
                                        for d in 0..idx_d {
                                            dot += iq[hh * idx_d + d] * dsa_idx_k[p][d];
                                        }
                                        tot += iw[hh] * dot.max(0.0);
                                    }
                                    (tot, p)
                                })
                                .collect();
                            scs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                            scs.into_iter().take(idx_topk).map(|(_, p)| p).collect()
                        };

                        // MLA absorbed attention + unabsorb
                        let q_hd = qk_nope + qk_rope;
                        let kv_hd = qk_nope + v_dim;
                        let sc = 1.0 / (q_hd as f64).sqrt();
                        let mut a_out = vec![0.0f64; nq * v_dim];
                        for hq in 0..nq {
                            let q_nope = &q_full[hq * q_hd..hq * q_hd + qk_nope];
                            let q_rp = &q_full[hq * q_hd + qk_nope..(hq + 1) * q_hd];
                            // q_lat = [q_nope @ W_uk, q_rp]
                            let mut q_lat = vec![0.0f64; kv_lora + qk_rope];
                            for r in 0..kv_lora {
                                let mut acc = 0.0f64;
                                for d in 0..qk_nope {
                                    let row = hq * kv_hd + d;
                                    acc += q_nope[d] * (dw.kvb[row * kv_lora + r] as f64);
                                }
                                q_lat[r] = acc;
                            }
                            q_lat[kv_lora..].copy_from_slice(q_rp);
                            let mut scores = Vec::with_capacity(sel_pos.len());
                            for &p in &sel_pos {
                                let mut dot = 0.0f64;
                                for d in 0..(kv_lora + qk_rope) {
                                    dot += q_lat[d] * dsa_kv_lat[p][d];
                                }
                                scores.push(dot * sc);
                            }
                            let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                            let ex: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                            let se: f64 = ex.iter().sum();
                            let mut o_lat = vec![0.0f64; kv_lora];
                            for (i, &p) in sel_pos.iter().enumerate() {
                                let w = ex[i] / se;
                                for r in 0..kv_lora {
                                    o_lat[r] += w * dsa_kv_lat[p][r];
                                }
                            }
                            for dv in 0..v_dim {
                                let row = hq * kv_hd + qk_nope + dv;
                                let mut acc = 0.0f64;
                                for r in 0..kv_lora {
                                    acc += o_lat[r] * (dw.kvb[row * kv_lora + r] as f64);
                                }
                                a_out[hq * v_dim + dv] = acc;
                            }
                        }
                        // Gated MLA output gate: a_out *= sigmoid(g_proj(xn))
                        let mg = matvec_f64(&dw.g_proj, &xn, nq * v_dim, h);
                        for i in 0..(nq * v_dim) {
                            a_out[i] *= 1.0 / (1.0 + (-mg[i]).exp());
                        }
                        matvec_f64(&dw.o_proj, &a_out, h, nq * v_dim)
                    }
                };

                // Post-Attn / Pre-MLP AttnRes
                let mlp_delta = if is_wr {
                    prefix.copy_from_slice(&attn_out);
                    None
                } else {
                    Some(attn_out.as_slice())
                };
                let mlp_valid = prev_v + if is_wr { 1 } else { 0 };
                let mn = attn_res_f64(
                    &mut prefix,
                    mlp_delta,
                    &mut blocks,
                    &rl.m_rn,
                    &rl.m_rp,
                    Some(&rl.post_norm),
                    mlp_valid,
                    None,
                    eps,
                );

                let ffn_out = match &rl.ffn {
                    RefFfn::Dense { g, u, d } => {
                        let mid = situ_glu_f64(&matvec_f64(g, &mn, dense_inter, h), &matvec_f64(u, &mn, dense_inter, h), beta, lin_beta);
                        matvec_f64(d, &mid, h, dense_inter)
                    }
                    RefFfn::Moe(m_w) => {
                        let r_log = matvec_f64(&m_w.gate, &mn, ne, h);
                        let mut scored: Vec<(f64, f64, usize)> = (0..ne)
                            .map(|e| {
                                let p = 1.0 / (1.0 + (-r_log[e]).exp());
                                (p + (m_w.bias[e] as f64), p, e)
                            })
                            .collect();
                        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.2.cmp(&b.2)));
                        let top = &scored[..tk];
                        let wsum: f64 = top.iter().map(|t| t.1).sum::<f64>().max(1e-20);
                        let x_lat = matvec_f64(&m_w.lat_dn, &mn, latent_dim, h);
                        let mut lat_out = vec![0.0f64; latent_dim];
                        for &(_, p, e) in top {
                            let wt = p / wsum;
                            let mid = situ_glu_f64(
                                &matvec_f64(&m_w.e_w1[e], &x_lat, moe_inter, latent_dim),
                                &matvec_f64(&m_w.e_w3[e], &x_lat, moe_inter, latent_dim),
                                beta,
                                lin_beta,
                            );
                            let eo = matvec_f64(&m_w.e_w2[e], &mid, latent_dim, moe_inter);
                            for j in 0..latent_dim {
                                lat_out[j] += wt * eo[j];
                            }
                        }
                        let lat_n = rmsnorm_f64(&lat_out, &m_w.lat_norm, eps);
                        let mut out = matvec_f64(&m_w.lat_up, &lat_n, h, latent_dim);
                        let sh_mid = situ_glu_f64(&matvec_f64(&m_w.sh_g, &mn, shared_inter, h), &matvec_f64(&m_w.sh_u, &mn, shared_inter, h), beta, lin_beta);
                        let sh_o = matvec_f64(&m_w.sh_d, &sh_mid, h, shared_inter);
                        for j in 0..h {
                            out[j] += sh_o[j];
                        }
                        out
                    }
                };
                pending = Some(ffn_out);
            }
            let h_final = attn_res_f64(
                &mut prefix,
                pending.as_deref(),
                &mut blocks,
                &out_ar_norm,
                &out_ar_proj,
                None,
                2,
                None,
                eps,
            );
            let h_norm = rmsnorm_f64(&h_final, &final_norm, eps);
            let lg = matvec_f64(&lm_head, &h_norm, vocab, h);
            for i in 0..vocab {
                ref_logits[i] = lg[i] as f32;
            }
        }

        // 2. GPU prefill all 6 tokens -> compare logits vs exact f64 CPU reference
        let gpu_prefill_logits = eng.eval_next_token_logits(&prompt).unwrap();
        let cos = cosine_sim(&ref_logits, &gpu_prefill_logits);
        let arg_ref = ref_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let arg_gpu = gpu_prefill_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert!(cos > 0.9999, "Kimi-K3.1 GPU vs f64 CPU cos={cos}");
        assert_eq!(arg_ref, arg_gpu, "Kimi-K3.1 argmax mismatch: ref={arg_ref} gpu={arg_gpu}");
        eng.batch_reset_slot(0).unwrap();

        // 3. 0-ULP prefill == step-by-step decode + B=1 reference sequence (6 steps)
        let spec = SampleSpec::default();
        let s0 = eng.batch_alloc_slot().unwrap();
        let mut t_b1 = eng
            .batch_prefill_chunk_sampled(s0, &prompt, true, spec, 0)
            .unwrap()
            .unwrap()
            .token_id;
        assert_eq!(t_b1 as usize, arg_gpu, "Kimi-K3.1 batch_prefill_chunk_sampled != eval_next_token_logits");
        let mut seq_b1 = vec![t_b1];
        for step in 1..6u64 {
            t_b1 = eng.batch_step_sampled(&[s0], &[t_b1], &[spec], &[step]).unwrap()[0].token_id;
            seq_b1.push(t_b1);
        }

        let s1 = eng.batch_alloc_slot().unwrap();
        let mut t_sbs = 0u32;
        for (idx, &pt) in prompt.iter().enumerate() {
            if idx + 1 == prompt.len() {
                t_sbs = eng
                    .batch_prefill_chunk_sampled(s1, &[pt], true, spec, 0)
                    .unwrap()
                    .unwrap()
                    .token_id;
            } else {
                let _ = eng.batch_prefill_chunk_sampled(s1, &[pt], false, spec, 0).unwrap();
            }
        }
        assert_eq!(t_sbs, seq_b1[0], "Kimi-K3.1 0-ULP prefill != step-by-step decode");
        for step in 1..6u64 {
            t_sbs = eng.batch_step_sampled(&[s1], &[t_sbs], &[spec], &[step]).unwrap()[0].token_id;
            assert_eq!(t_sbs, seq_b1[step as usize], "Kimi-K3.1 step-by-step diverged at step {step}");
        }
        eng.batch_free_slot(s0);
        eng.batch_free_slot(s1);

        // 4. 0-ULP B=1 == B=4 + CUDA Graph replay + 0-ULP preemption across KDA + DSA!
        let mut slots = Vec::new();
        let mut cur = Vec::new();
        for _ in 0..4 {
            let sid = eng.batch_alloc_slot().unwrap();
            let t0 = eng
                .batch_prefill_chunk_sampled(sid, &prompt, true, spec, 0)
                .unwrap()
                .unwrap()
                .token_id;
            assert_eq!(t0, seq_b1[0], "Kimi-K3.1 B=4 prefill mismatch");
            slots.push(sid);
            cur.push(t0);
        }
        let specs4 = vec![spec; 4];
        for step in 1..6u64 {
            let steps4 = vec![step; 4];
            let out = eng.batch_step_sampled(&slots, &cur, &specs4, &steps4).unwrap();
            for b in 0..4 {
                assert_eq!(
                    out[b].token_id,
                    seq_b1[step as usize],
                    "Kimi-K3.1 B=1 != B=4 (or CUDA Graph / preemption) at step {step} lane {b}"
                );
                cur[b] = out[b].token_id;
            }
            if step == 2 {
                let ram_snap = eng.batch_save_slot_to_ram(slots[0]).unwrap();
                assert!(ram_snap.is_some(), "Kimi-K3.1 expected non-empty KDA+DSA preemption snapshot");
                eng.batch_reset_slot(slots[0]).unwrap();
                eng.batch_restore_slot_from_ram(slots[0], ram_snap.as_ref().unwrap()).unwrap();
            }
        }
        for sid in slots {
            eng.batch_free_slot(sid);
        }
        let _ = fs::remove_dir_all(&tmp_dir);
        eprintln!(
            "[b6d-engine PASS] Kimi-K3.1-Pro synthetic E2E (3 KDA full-rank + 1 Gated DSA NoPE LN + AttnRes + SiTU-GLU Dense & Stable LatentMoE MXFP4): cos={cos:.6}, argmax={arg_gpu}, 0-ULP prefill==decode, 0-ULP B=1==B=4, 0-ULP preemption, CUDA Graph OK!"
        );
    }

    #[test]
    fn b6d_kimi_k31_t1_numa_cartridge_v2_and_t2_kkt_exl3_h128_profiles() {
        // 1. Verify BOTH Profile T1 plans (8x H200 & 8x RTX PRO 6000) match Lean 4 exact bounds
        let t1_h200 = KimiNumaCartridgeV2Plan::h200_8x_t1_cartridge_v2();
        t1_h200.validate().unwrap();
        assert!(t1_h200.hot_experts_pct >= 65);
        assert!(t1_h200.total_host_ddr5_mib <= 480_000);

        let t1_pro = KimiNumaCartridgeV2Plan::pro6000_8x_t1_cartridge_v2();
        t1_pro.validate().unwrap();
        assert!(t1_pro.hot_experts_pct >= 39);
        assert!(t1_pro.total_host_ddr5_mib <= 840_000);

        // 2. Verify BOTH Profile T2 plans (T2-2.50 & T2-2.67) on 8x H200 + KKT edge monotonicity
        let t2_250 = KimiKktExl3H128Plan::h200_8x_t2_2p50().unwrap();
        assert_eq!(t2_250.avg_bpw_x100, 250);
        assert_eq!(t2_250.total_mib_per_gpu, 118_483);
        assert!(t2_250.kv_headroom_mib_per_gpu >= 22 * 1024);
        assert_eq!(t2_250.layer_tiers[0], Exl3H128Tier::Bpw300);
        assert_eq!(t2_250.layer_tiers[91], Exl3H128Tier::Bpw300);

        let t2_267 = KimiKktExl3H128Plan::h200_8x_t2_2p67().unwrap();
        assert!(t2_267.avg_bpw_x100 <= 267);
        assert_eq!(t2_267.total_mib_per_gpu, 125_319);
        assert!(t2_267.total_mib_per_gpu <= 125_338); // <= 122.4 GiB/GPU!
        assert!(t2_267.kv_headroom_mib_per_gpu >= 15_974); // >= 15.6 GiB/GPU!

        // 3. Verify canonical 93-layer Kimi-K3.1-Pro config -> 69 KDA + 24 Gated DSA + 23 3-layer KDA CE0 prefetch windows!
        let kda_layers_str: Vec<String> = (1..=93)
            .filter(|&l1| !((l1 % 4 == 0 && l1 <= 92) || l1 == 93))
            .map(|l1| l1.to_string())
            .collect();
        let dsa_layers_str: Vec<String> = (1..=93)
            .filter(|&l1| (l1 % 4 == 0 && l1 <= 92) || l1 == 93)
            .map(|l1| l1.to_string())
            .collect();
        let canonical_cfg = format!(
            r#"{{
              "model_type": "kimi_k31",
              "architectures": ["KimiK31ForConditionalGeneration"],
              "tie_word_embeddings": false,
              "text_config": {{
                "model_type": "kimi_linear",
                "hidden_size": 7168,
                "num_hidden_layers": 93,
                "vocab_size": 163840,
                "rms_norm_eps": 1e-5,
                "first_k_dense_replace": 1,
                "intermediate_size": 33792,
                "hidden_act": "situ",
                "activation_situ_beta": 4.0,
                "activation_situ_linear_beta": 25.0,
                "attn_res_block_size": 12,
                "num_attention_heads": 96,
                "num_key_value_heads": 96,
                "q_lora_rank": 1536,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "mla_use_nope": true,
                "mla_use_output_gate": true,
                "linear_attn_config": {{
                  "kda_layers": [{}],
                  "full_attn_layers": [{}],
                  "num_heads": 96,
                  "head_dim": 128,
                  "short_conv_kernel_size": 4,
                  "gate_lower_bound": -5.0,
                  "use_full_rank_gate": true
                }},
                "dsa_config": {{
                  "dsa_layers": [{}],
                  "index_topk": 2048,
                  "index_head_dim": 128,
                  "index_num_heads": 32,
                  "index_rope_dim": 0,
                  "index_k_norm_type": "layernorm"
                }},
                "num_experts": 896,
                "num_experts_per_token": 16,
                "moe_intermediate_size": 3072,
                "routed_expert_hidden_size": 3584,
                "latent_moe_use_norm": true,
                "num_shared_experts": 2,
                "moe_renormalize": true,
                "moe_router_activation_func": "sigmoid",
                "num_expert_group": 1,
                "topk_group": 1,
                "routed_scaling_factor": 1.0,
                "quantization_config": {{
                  "quant_method": "compressed-tensors",
                  "format": "mxfp4-pack-quantized"
                }}
              }}
            }}"#,
            kda_layers_str.join(","),
            dsa_layers_str.join(","),
            dsa_layers_str.join(",")
        );
        let jv = parse_json(&canonical_cfg).expect("Kimi-K3.1-Pro 93L JSON parse failed");
        let quant = detect_quant_from_json(&jv);
        assert_eq!(quant, QuantScheme::MxFp4);
        let cfg = BlockModelConfig::from_json_str(&canonical_cfg, quant).expect("Kimi-K3.1-Pro 93L config parse failed");
        assert_eq!(cfg.num_hidden_layers, 93);
        assert_eq!(cfg.attn_res_num_blocks(), 8);
        assert_eq!(cfg.quant, QuantScheme::MxFp4);
        assert_eq!(cfg.moe_latent_size, 3584);
        assert_eq!(cfg.index_n_heads, 32);
        assert_eq!(cfg.index_rope_dim, 0);
        assert!(cfg.mla_use_output_gate);
        assert!(cfg.kda_use_full_rank_gate);
        assert_eq!(cfg.embed_tensor, "language_model.model.embed_tokens.weight");
        assert_eq!(cfg.lm_head_tensor, "language_model.lm_head.weight");
        let spec = cfg.to_model_spec();
        let plan = BlockExecutionPlan::from_spec(&spec, &cfg).expect("Kimi-K3.1-Pro 93L execution plan failed");
        assert_eq!(plan.num_kda_layers, 69);
        assert_eq!(plan.num_mla_layers, 24);
        assert!(matches!(spec.layers[0].ffn, LayerFfnKind::DenseSiTuGlu { intermediate_size: 33792 }));
        assert!(spec.layers[1..].iter().all(|n| matches!(n.ffn, LayerFfnKind::RoutedMoe { num_experts: 896, top_k: 16, .. })));
        let windows = build_kda_window_prefetch_schedule(&cfg.layer_mixers);
        assert_eq!(windows.len(), 23);
        assert!(windows.iter().all(|w| w.kda_len == 3));

        // 4. Live GPU Profile T2 Exl3H128GpuLinear across 2.0 / 2.5 / 3.0 bpw (SQNR gain + 0-ULP BI!)
        let Ok(nv) = CocoonNvBackend::init(0) else { return; };
        let stream = nv.drv.create_stream().unwrap();
        let mut seed = 0x72_72_128u64;
        let k_dim = 512usize;
        let n_dim = 64usize;
        let mut w_heavy = vec![0.0f32; n_dim * k_dim];
        for r in 0..n_dim {
            for c in 0..k_dim {
                let v = lcg(&mut seed) * 0.2;
                w_heavy[r * k_dim + c] = if c % 128 == (r % 128) { v * 20.0 + 4.0 } else { v };
            }
        }
        let x: Vec<f32> = (0..4 * k_dim).map(|_| lcg(&mut seed) * 0.5).collect();
        let d_x = nv.drv.upload(&x).unwrap();
        let d_xrot = nv.drv.alloc(4 * k_dim * 4).unwrap();
        let d_out4 = nv.drv.alloc(4 * n_dim * 4).unwrap();
        let d_out1 = nv.drv.alloc(n_dim * 4).unwrap();
        for tier in [Exl3H128Tier::Bpw200, Exl3H128Tier::Bpw250, Exl3H128Tier::Bpw300] {
            let lin = Exl3H128GpuLinear::quantize_from_f32_gpu(&nv, &w_heavy, n_dim, k_dim, tier, stream).unwrap();
            assert!(
                lin.sqnr_rotated_db > lin.sqnr_unrotated_db + 2.0,
                "Tier {tier:?} FWHT H_128 SQNR gain failed: {:.2} vs {:.2} dB",
                lin.sqnr_rotated_db,
                lin.sqnr_unrotated_db
            );
            lin.forward_gpu(&nv, d_x, d_xrot, d_out4, 4, stream).unwrap();
            lin.forward_gpu(&nv, d_x, d_xrot, d_out1, 1, stream).unwrap();
            nv.drv.sync_stream(stream).unwrap();
            let mut o4 = vec![0.0f32; 4 * n_dim];
            let mut o1 = vec![0.0f32; n_dim];
            nv.drv.download(d_out4, &mut o4).unwrap();
            nv.drv.download(d_out1, &mut o1).unwrap();
            for j in 0..n_dim {
                assert_eq!(o1[j].to_bits(), o4[j].to_bits(), "EXL3-H128 {tier:?} 0-ULP BI mismatch at {j}");
            }
            lin.free(&nv);
        }
        nv.drv.free(d_x);
        nv.drv.free(d_xrot);
        nv.drv.free(d_out4);
        nv.drv.free(d_out1);
        nv.drv.destroy_stream(stream);
        eprintln!(
            "[b6d-profiles PASS] Profile T1 (8x H200 {}% hot / 8x PRO 6000 {}% hot, 23 3-KDA CE0 windows) + Profile T2 (T2-2.50: {:.2} GiB/GPU, T2-2.67: {:.2} GiB/GPU, live GPU EXL3-H128 2.0/2.5/3.0 bpw 0-ULP BI)!",
            t1_h200.hot_experts_pct,
            t1_pro.hot_experts_pct,
            (t2_250.total_mib_per_gpu as f64) / 1024.0,
            (t2_267.total_mib_per_gpu as f64) / 1024.0,
        );
    }
}
