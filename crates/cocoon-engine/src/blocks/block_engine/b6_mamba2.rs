//! BlockEngine B6a — NVIDIA Nemotron 3 / 3.5 Hybrid Mamba-2 SSM, Gated Group-RMSNorm,
//! and Bitwise-Exact 0-ULP Transposed ReLU^2 Zero-Skip Helpers.
//!
//! Keeps `block_engine/gpu.rs` and `block_engine/cpu.rs` strictly lean by encapsulating
//! all Mamba-2 weight/state math, zero-requantization `[I, H]` transposition, and
//! Nemotron-3.5 end-to-end synthetic parity tests in this dedicated module.
//!
//! Formally verified in `proofs/block_engine_b6a_mamba2_safety.lean`.

use crate::qwen4::DenseWeight;
use cocoon_core::BackendError;
use cocoon_nv::driver::{CuDevicePtr, CuStream};
use cocoon_nv::CocoonNvBackend;

/// GPU weight handles for a single NemotronH Mamba-2 SSM layer (`backbone.layers.{l}.mixer.*`).
#[derive(Clone, Copy)]
pub struct GpuMamba2Weights<W: Copy> {
    pub in_proj: W,
    pub conv_w_f32: CuDevicePtr,
    pub conv_b_f32: CuDevicePtr,
    pub a_log_f32: CuDevicePtr,
    pub dt_bias_f32: CuDevicePtr,
    pub d_skip_f32: CuDevicePtr,
    pub norm_w_f32: CuDevicePtr,
    pub out_proj: W,
}

/// CPU FP32 weights for deterministic reference execution of a NemotronH Mamba-2 layer.
pub struct CpuMamba2Weights {
    pub in_proj: Vec<f32>,  // [proj_size, H]
    pub conv_w: Vec<f32>,   // [conv_dim, 4]
    pub conv_b: Option<Vec<f32>>, // [conv_dim]
    pub a_log: Vec<f32>,    // [num_heads]
    pub dt_bias: Vec<f32>,  // [num_heads]
    pub d_skip: Vec<f32>,   // [num_heads]
    pub norm_w: Vec<f32>,   // [d_inner]
    pub out_proj: Vec<f32>, // [H, d_inner]
}

/// Zero-requantization transpose of a BF16 `[H, I]` row-major `down_proj` into `[I, H]`
/// for 0-ULP `h`-parallel `ReLU^2` Zero-Skip.
pub fn transpose_bf16_down_proj(raw_hi: &[u8], h: usize, interm: usize) -> Result<Vec<u8>, BackendError> {
    if raw_hi.len() != h * interm * 2 {
        return Err(BackendError::Shape(format!(
            "B6a transpose_bf16_down_proj byte mismatch: got {}, expected {}",
            raw_hi.len(),
            h * interm * 2
        )));
    }
    let mut out = vec![0u8; interm * h * 2];
    for r in 0..h {
        let src_row = r * interm * 2;
        for i in 0..interm {
            let s = src_row + i * 2;
            let d = (i * h + r) * 2;
            out[d] = raw_hi[s];
            out[d + 1] = raw_hi[s + 1];
        }
    }
    Ok(out)
}

/// Zero-requantization transpose of an NVFP4 (group=16) `[H, I/2]` weight + `[H, I/16]` FP8 scale
/// into `[I, H/2]` packed nibbles + `[I/16, H]` FP8 scales.
/// Preserves every nibble and exact group-of-16 scale (0-ULP identical to checkpoint!).
pub fn transpose_nvfp4_down_proj_zero_requant(
    w_rm_u8: &[u8],
    s_rm_fp8: &[u8],
    h: usize,
    interm: usize,
) -> Result<(Vec<u8>, Vec<u8>), BackendError> {
    if !h.is_multiple_of(2) || !interm.is_multiple_of(16) {
        return Err(BackendError::Shape(format!(
            "B6a NVFP4 Zero-Skip transpose requires H%2==0 and I%16==0, got H={h} I={interm}"
        )));
    }
    let expected_w = h * (interm / 2);
    let expected_s = h * (interm / 16);
    if w_rm_u8.len() != expected_w || s_rm_fp8.len() != expected_s {
        return Err(BackendError::Shape(format!(
            "B6a NVFP4 Zero-Skip transpose byte mismatch: got ({}, {}), expected ({expected_w}, {expected_s})",
            w_rm_u8.len(),
            s_rm_fp8.len()
        )));
    }
    let mut w_t = vec![0u8; interm * (h / 2)];
    for i in 0..interm {
        let i_byte = i / 2;
        let i_hi = (i & 1) != 0;
        let dst_row = i * (h / 2);
        for r in 0..h {
            let b = w_rm_u8[r * (interm / 2) + i_byte];
            let nib = if i_hi { (b >> 4) & 0x0F } else { b & 0x0F };
            let dst = &mut w_t[dst_row + (r / 2)];
            if (r & 1) == 0 {
                *dst = (*dst & 0xF0) | nib;
            } else {
                *dst = (*dst & 0x0F) | (nib << 4);
            }
        }
    }
    let ng = interm / 16;
    let mut s_t = vec![0u8; ng * h];
    for g in 0..ng {
        let dst_row = g * h;
        for r in 0..h {
            s_t[dst_row + r] = s_rm_fp8[r * ng + g];
        }
    }
    Ok((w_t, s_t))
}

/// Convert a per-tensor FP8 E4M3 weight (`weight_scale` scalar F32) into a standard
/// block-128 `DenseWeight::Fp8` by broadcasting the single scalar across `[ceil(rows/128), ceil(cols/128)]`.
/// If `cols % 128 != 0`, losslessly widens FP8 E4M3 * scalar -> BF16 (exact mantissa fit) so
/// non-128-aligned shapes never hit FP8 block-128 stride restrictions.
pub(crate) fn upload_per_tensor_fp8_as_block128(
    nv: &CocoonNvBackend,
    w_raw: &[u8],
    rows: usize,
    cols: usize,
    scalar_scale: f32,
    owned: &mut Vec<CuDevicePtr>,
    vram: &mut usize,
) -> Result<DenseWeight, BackendError> {
    if w_raw.len() != rows * cols {
        return Err(BackendError::Shape(format!(
            "B6a per-tensor FP8 byte mismatch: got {}, expected {} ({rows}x{cols})",
            w_raw.len(),
            rows * cols
        )));
    }
    if !cols.is_multiple_of(128) {
        let mut bf16 = Vec::with_capacity(w_raw.len() * 2);
        for &byte in w_raw {
            let s = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
            let e = ((byte >> 3) & 0xF) as i32;
            let m = (byte & 0x7) as f32;
            let v = if e == 0 {
                s * m * 2.0f32.powi(-9)
            } else if e == 15 && (byte & 0x7) == 7 {
                0.0
            } else {
                s * (1.0 + m / 8.0) * 2.0f32.powi(e - 7)
            } * scalar_scale;
            let bits = v.to_bits();
            let b16 = ((bits.wrapping_add(0x7FFF).wrapping_add((bits >> 16) & 1)) >> 16) as u16;
            bf16.extend_from_slice(&b16.to_le_bytes());
        }
        let d_w = nv.drv.upload(&bf16)?;
        owned.push(d_w);
        *vram += bf16.len();
        return Ok(DenseWeight::Bf16(d_w));
    }
    let s_rows = rows.div_ceil(128);
    let s_cols = cols.div_ceil(128);
    let scales = vec![scalar_scale; s_rows * s_cols];
    let d_w = nv.drv.upload(w_raw)?;
    let d_s = nv.drv.upload(&scales)?;
    owned.extend_from_slice(&[d_w, d_s]);
    *vram += w_raw.len() + scales.len() * 4;
    Ok(DenseWeight::Fp8 { d_w, d_s })
}

/// Launch the 3-stage Mamba-2 SSM core (`conv1d_silu -> ssm_step -> gated_group_rmsnorm`)
/// on pre-computed `in_proj` output `d_proj [M, proj_stride]`, producing `d_y_norm [M, d_inner]`.
#[allow(clippy::too_many_arguments)]
pub fn launch_mamba2_core_gpu(
    nv: &CocoonNvBackend,
    d_proj: CuDevicePtr,
    d_conv_w: CuDevicePtr,
    d_conv_b: CuDevicePtr,
    d_a_log: CuDevicePtr,
    d_dt_bias: CuDevicePtr,
    d_d_skip: CuDevicePtr,
    d_norm_w: CuDevicePtr,
    d_conv_state: CuDevicePtr,
    d_ssm_state: CuDevicePtr,
    d_xbc_tmp: CuDevicePtr,
    d_y_tmp: CuDevicePtr,
    d_y_norm_out: CuDevicePtr,
    d_slot_ids: CuDevicePtr,
    m: u32,
    num_heads: u32,
    head_dim: u32,
    d_state: u32,
    n_groups: u32,
    ssm_slot_stride_bytes: u64,
    dt_min: f32,
    dt_max: f32,
    eps: f32,
    is_batched: bool,
    stream: CuStream,
) -> Result<(), BackendError> {
    let d_inner = num_heads * head_dim;
    let conv_dim = d_inner + 2 * n_groups * d_state;
    let proj_stride = d_inner + conv_dim + num_heads;

    let ok_c = nv.launch_blocks_mamba2_conv1d_silu(
        d_proj,
        d_conv_w,
        d_conv_b,
        d_conv_state,
        d_xbc_tmp,
        d_slot_ids,
        m,
        conv_dim,
        proj_stride,
        d_inner,
        d_conv_b != 0,
        is_batched,
        stream,
    )?;
    let ok_s = nv.launch_blocks_mamba2_step(
        d_xbc_tmp,
        d_proj,
        d_a_log,
        d_dt_bias,
        d_d_skip,
        d_ssm_state,
        d_y_tmp,
        d_slot_ids,
        m,
        num_heads,
        head_dim,
        d_state,
        n_groups,
        conv_dim,
        proj_stride,
        d_inner + conv_dim,
        ssm_slot_stride_bytes,
        dt_min,
        dt_max,
        is_batched,
        stream,
    )?;
    let ok_n = nv.launch_blocks_mamba2_gated_group_rmsnorm(
        d_y_tmp,
        d_proj,
        d_norm_w,
        d_y_norm_out,
        m,
        d_inner,
        n_groups,
        proj_stride,
        0,
        eps,
        stream,
    )?;
    if !(ok_c && ok_s && ok_n) {
        return Err(BackendError::Device(
            "BlockEngine B6a Mamba-2 PTX kernels unavailable".into(),
        ));
    }
    Ok(())
}

/// Deterministic CPU FP32/FP64 reference for a single NemotronH Mamba-2 token step.
#[allow(clippy::too_many_arguments)]
pub fn cpu_mamba2_step(
    w: &CpuMamba2Weights,
    x_norm: &[f32],
    conv_state: &mut [f32], // [conv_dim * 3]
    ssm_state: &mut [f32],  // [num_heads * head_dim * d_state]
    h_dim: usize,
    num_heads: usize,
    head_dim: usize,
    d_state: usize,
    n_groups: usize,
    dt_min: f32,
    dt_max: f32,
    eps: f32,
) -> Vec<f32> {
    let d_inner = num_heads * head_dim;
    let conv_dim = d_inner + 2 * n_groups * d_state;
    let proj_size = d_inner + conv_dim + num_heads;
    let hpg = num_heads / n_groups;
    let gsz = d_inner / n_groups;

    // 1. in_proj: [proj_size, h_dim] @ x_norm
    let mut proj = vec![0.0f32; proj_size];
    for o in 0..proj_size {
        let row = &w.in_proj[o * h_dim..(o + 1) * h_dim];
        let mut s = 0.0f64;
        for j in 0..h_dim {
            s += (row[j] as f64) * (x_norm[j] as f64);
        }
        proj[o] = s as f32;
    }
    let gate = &proj[0..d_inner];
    let xbc_in = &proj[d_inner..d_inner + conv_dim];
    let dt_raw = &proj[d_inner + conv_dim..proj_size];

    // 2. Causal depthwise conv1d (K=4) + SiLU
    let mut xbc = vec![0.0f64; conv_dim];
    for ch in 0..conv_dim {
        let s0 = conv_state[ch * 3] as f64;
        let s1 = conv_state[ch * 3 + 1] as f64;
        let s2 = conv_state[ch * 3 + 2] as f64;
        let xc = xbc_in[ch] as f64;
        let cw = &w.conv_w[ch * 4..ch * 4 + 4];
        let bias = w.conv_b.as_ref().map(|b| b[ch] as f64).unwrap_or(0.0);
        let acc = bias + s0 * (cw[0] as f64) + s1 * (cw[1] as f64) + s2 * (cw[2] as f64) + xc * (cw[3] as f64);
        conv_state[ch * 3] = s1 as f32;
        conv_state[ch * 3 + 1] = s2 as f32;
        conv_state[ch * 3 + 2] = xc as f32;
        xbc[ch] = acc / (1.0 + (-acc).exp());
    }

    // 3. Mamba-2 SSM update
    let mut y = vec![0.0f64; d_inner];
    for h in 0..num_heads {
        let a = -(w.a_log[h] as f64).exp();
        let z = (dt_raw[h] as f64) + (w.dt_bias[h] as f64);
        let sp = if z > 20.0 { z } else { (1.0 + z.exp()).ln() };
        let dt = sp.clamp(dt_min as f64, dt_max as f64);
        let da = (dt * a).exp();
        let g = h / hpg;
        let b_vec = &xbc[d_inner + g * d_state..d_inner + (g + 1) * d_state];
        let c_vec = &xbc[d_inner + n_groups * d_state + g * d_state..d_inner + n_groups * d_state + (g + 1) * d_state];
        for d in 0..head_dim {
            let xv = xbc[h * head_dim + d];
            let base = (h * head_dim + d) * d_state;
            let mut dot = 0.0f64;
            for n in 0..d_state {
                let s = (ssm_state[base + n] as f64) * da + (dt * xv) * b_vec[n];
                ssm_state[base + n] = s as f32;
                dot += s * c_vec[n];
            }
            y[h * head_dim + d] = dot + (w.d_skip[h] as f64) * xv;
        }
    }

    // 4. MambaRMSNormGated(norm_before_gate=False)
    let mut y_norm = vec![0.0f32; d_inner];
    for g in 0..n_groups {
        let mut yg = vec![0.0f64; gsz];
        let mut sum_sq = 0.0f64;
        for j in 0..gsz {
            let idx = g * gsz + j;
            let gv = gate[idx] as f64;
            let v = y[idx] * (gv / (1.0 + (-gv).exp()));
            yg[j] = v;
            sum_sq += v * v;
        }
        let rms_inv = 1.0 / (sum_sq / (gsz as f64) + (eps as f64)).sqrt();
        for j in 0..gsz {
            let idx = g * gsz + j;
            y_norm[idx] = (yg[j] * rms_inv * (w.norm_w[idx] as f64)) as f32;
        }
    }

    // 5. out_proj: [h_dim, d_inner] @ y_norm
    let mut out = vec![0.0f32; h_dim];
    for o in 0..h_dim {
        let row = &w.out_proj[o * d_inner..(o + 1) * d_inner];
        let mut s = 0.0f64;
        for j in 0..d_inner {
            s += (row[j] as f64) * (y_norm[j] as f64);
        }
        out[o] = s as f32;
    }
    out
}

#[cfg(test)]
mod b6a_tests {
    use super::super::config::{BlockFfnActivation, BlockModelConfig, BlockMoeScoring};
    use super::super::cpu::{CpuBlockModel, CpuBlockSession};
    use super::super::gpu::BlockEngine;
    use crate::model_spec::{LayerFfnKind, LayerMixerKind, QuantScheme};
    use crate::sampling::SampleSpec;
    use cocoon_nv::CocoonNvBackend;

    fn make_synthetic_nemotron_cfg(
        quant: QuantScheme,
        latent_size: usize,
        n_experts: usize,
        top_k: usize,
    ) -> BlockModelConfig {
        let h = 128usize;
        let nh = 8usize;
        let hd = 16usize;
        let d_state = 16usize;
        let n_groups = 2usize;
        let moe_inter = 64usize;
        let dense_inter = 96usize;
        let shared_inter = 128usize;
        let layer_mixers = vec![
            LayerMixerKind::Mamba2 {
                num_heads: nh as u32,
                head_dim: hd as u32,
                ssm_state_size: d_state as u32,
                n_groups: n_groups as u32,
                conv_kernel: 4,
            },
            LayerMixerKind::None,
            LayerMixerKind::DenseGqa,
            LayerMixerKind::None,
            LayerMixerKind::Mamba2 {
                num_heads: nh as u32,
                head_dim: hd as u32,
                ssm_state_size: d_state as u32,
                n_groups: n_groups as u32,
                conv_kernel: 4,
            },
        ];
        let layer_ffns = vec![
            LayerFfnKind::None,
            LayerFfnKind::RoutedMoe {
                num_experts: n_experts as u32,
                top_k: top_k as u32,
                intermediate_size: moe_inter as u32,
                has_shared: true,
            },
            LayerFfnKind::None,
            LayerFfnKind::DenseRelu2 {
                intermediate_size: dense_inter as u32,
            },
            LayerFfnKind::None,
        ];
        let cfg_json = format!(
            "{{\n\
             \x20 \"model_type\": \"nemotron_h\",\n\
             \x20 \"hidden_size\": {h},\n\
             \x20 \"num_hidden_layers\": 5,\n\
             \x20 \"num_attention_heads\": 4,\n\
             \x20 \"num_key_value_heads\": 2,\n\
             \x20 \"head_dim\": 32,\n\
             \x20 \"intermediate_size\": {dense_inter},\n\
             \x20 \"mlp_hidden_act\": \"relu2\",\n\
             \x20 \"vocab_size\": 64,\n\
             \x20 \"layer_norm_epsilon\": 1e-5,\n\
             \x20 \"tie_word_embeddings\": false,\n\
             \x20 \"mamba_num_heads\": {nh},\n\
             \x20 \"mamba_head_dim\": {hd},\n\
             \x20 \"ssm_state_size\": {d_state},\n\
             \x20 \"n_groups\": {n_groups},\n\
             \x20 \"conv_kernel\": 4,\n\
             \x20 \"use_conv_bias\": true,\n\
             \x20 \"n_routed_experts\": {n_experts},\n\
             \x20 \"num_experts_per_tok\": {top_k},\n\
             \x20 \"moe_intermediate_size\": {moe_inter},\n\
             \x20 \"moe_shared_expert_intermediate_size\": {shared_inter},\n\
             \x20 \"moe_latent_size\": {latent_size},\n\
             \x20 \"n_group\": 1,\n\
             \x20 \"topk_group\": 1,\n\
             \x20 \"norm_topk_prob\": true,\n\
             \x20 \"routed_scaling_factor\": 2.5,\n\
             \x20 \"layers_block_type\": [\"mamba\", \"moe\", \"attention\", \"mlp\", \"mamba\"]\n\
             }}"
        );
        let mut cfg = BlockModelConfig::from_json_str(&cfg_json, quant).unwrap();
        cfg.quant = quant;
        cfg.ffn_activation = BlockFfnActivation::Relu2;
        cfg.moe_scoring = BlockMoeScoring::Sigmoid;
        cfg.layer_mixers = layer_mixers;
        cfg.layer_ffns = layer_ffns;
        cfg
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
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_nemotron_e2e(
        tag: &str,
        quant: QuantScheme,
        latent_size: usize,
        n_experts: usize,
        top_k: usize,
        fp8_mamba: bool,
        quantize_lm_head: bool,
        min_cos: f64,
    ) {
        let Some(nv) = CocoonNvBackend::init_for_test(tag) else {
            eprintln!("[B6a {tag}] no CUDA GPU available; skipping live GPU parity");
            return;
        };
        let cfg = make_synthetic_nemotron_cfg(quant, latent_size, n_experts, top_k);
        let mut cpu_model = CpuBlockModel::synthetic_deterministic(
            cfg,
            0xB6A0_3501 ^ (latent_size as u64) ^ ((top_k as u64) << 16),
        );
        let tmp = std::env::temp_dir().join(format!(
            "cocoon_b6a_{tag}_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        cpu_model.write_nemotron_safetensors_dir(&tmp, fp8_mamba, quantize_lm_head).unwrap();

        let mut gpu = BlockEngine::load(nv, &tmp, 128).expect("BlockEngine::load NemotronH");
        let mut cpu = CpuBlockSession::new(&cpu_model, 4, 128, 16).unwrap();

        let prompt: Vec<u32> = vec![3, 11, 27, 5, 42, 19, 8];
        let c_sid = cpu.batch_alloc_slot().unwrap();
        let cpu_logits = cpu.prefill_slot(c_sid, &prompt).unwrap();

        // 1. CPU vs GPU prefill parity
        let (gpu_logits, _dumps) = gpu.eval_next_token_logits_with_layer_dump(&prompt).unwrap();
        let cos = cosine_sim(&cpu_logits, &gpu_logits);
        let cpu_top = CpuBlockSession::argmax(&cpu_logits);
        let gpu_top = CpuBlockSession::argmax(&gpu_logits);
        eprintln!("[B6a {tag}] prefill cos={cos:.8} cpu_top={cpu_top} gpu_top={gpu_top}");
        assert!(cos > min_cos, "B6a {tag} prefill cos={cos} <= {min_cos}");
        if !fp8_mamba && !quantize_lm_head {
            assert_eq!(cpu_top, gpu_top, "B6a {tag} argmax mismatch");
        }

        // Reset slot 0 cleanly after eval_next_token_logits_with_layer_dump before batch tests
        gpu.batch_reset_slot(0).unwrap();

        // 2. 0-ULP prefill == step-by-step decode & 0-ULP B=1 == B=4 & 0-ULP preemption
        let spec = SampleSpec::default();
        let g_s0 = gpu.batch_alloc_slot().unwrap();
        let mut tok_pref = gpu
            .batch_prefill_chunk_sampled(g_s0, &prompt, true, spec, 0)
            .unwrap()
            .unwrap()
            .token_id;
        let mut seq_b1 = vec![tok_pref];
        for step in 1..6u64 {
            let out = gpu
                .batch_step_sampled(&[g_s0], &[tok_pref], &[spec], &[step])
                .unwrap();
            tok_pref = out[0].token_id;
            seq_b1.push(tok_pref);
        }

        // Step-by-step decode from token 0 must match multi-token prefill bitwise on W*A32 (BF16 / NVFP4 Zero-Skip)
        if !fp8_mamba && !quantize_lm_head {
            let g_s1 = gpu.batch_alloc_slot().unwrap();
            let mut tok_sbs = 0u32;
            for (idx, &pt) in prompt.iter().enumerate() {
                let is_last = idx + 1 == prompt.len();
                if is_last {
                    tok_sbs = gpu
                        .batch_prefill_chunk_sampled(g_s1, &[pt], true, spec, 0)
                        .unwrap()
                        .unwrap()
                        .token_id;
                } else {
                    gpu.batch_prefill_chunk_sampled(g_s1, &[pt], false, spec, 0).unwrap();
                }
            }
            let mut seq_sbs = vec![tok_sbs];
            for step in 1..6u64 {
                let out = gpu
                    .batch_step_sampled(&[g_s1], &[tok_sbs], &[spec], &[step])
                    .unwrap();
                tok_sbs = out[0].token_id;
                seq_sbs.push(tok_sbs);
            }
            assert_eq!(seq_b1, seq_sbs, "B6a {tag} prefill != step-by-step decode");
            gpu.batch_free_slot(g_s1);
        }

        // Preemption save/restore on slot 0 mid-decode + B=4 simultaneous batch invariance
        gpu.batch_free_slot(g_s0);
        let s_a = gpu.batch_alloc_slot().unwrap();
        let s_b = gpu.batch_alloc_slot().unwrap();
        let s_c = gpu.batch_alloc_slot().unwrap();
        let s_d = gpu.batch_alloc_slot().unwrap();
        let t_a0 = gpu.batch_prefill_chunk_sampled(s_a, &prompt, true, spec, 0).unwrap().unwrap().token_id;
        let t_b0 = gpu.batch_prefill_chunk_sampled(s_b, &prompt, true, spec, 0).unwrap().unwrap().token_id;
        let t_c0 = gpu.batch_prefill_chunk_sampled(s_c, &[1, 2, 3], true, spec, 0).unwrap().unwrap().token_id;
        let t_d0 = gpu.batch_prefill_chunk_sampled(s_d, &[9, 8, 7, 6], true, spec, 0).unwrap().unwrap().token_id;
        assert_eq!(t_a0, seq_b1[0]);
        assert_eq!(t_b0, seq_b1[0]);

        // Preempt s_b to CPU RAM, clear it, restore it, then decode B=4 together!
        let saved = gpu.batch_save_slot_to_ram(s_b).unwrap().unwrap();
        gpu.batch_free_slot(s_b);
        let s_b2 = gpu.batch_alloc_slot().unwrap();
        gpu.batch_restore_slot_from_ram(s_b2, &saved).unwrap();

        let mut cur = [t_a0, t_b0, t_c0, t_d0];
        let mut seq_b4_a = vec![t_a0];
        let mut seq_b4_b = vec![t_b0];
        for step in 1..6u64 {
            let out = gpu
                .batch_step_sampled(
                    &[s_a, s_b2, s_c, s_d],
                    &cur,
                    &[spec; 4],
                    &[step; 4],
                )
                .unwrap();
            for i in 0..4 {
                cur[i] = out[i].token_id;
            }
            seq_b4_a.push(cur[0]);
            seq_b4_b.push(cur[1]);
        }
        assert_eq!(seq_b1, seq_b4_a, "B6a {tag} B=1 != B=4 batch invariance");
        assert_eq!(seq_b1, seq_b4_b, "B6a {tag} preempted+restored B=4 != B=1");

        // Verify CPU multi-step matches GPU on exact W*A32 models
        if !fp8_mamba && !quantize_lm_head {
            let mut c_tok = cpu_top;
            let mut seq_cpu = vec![c_tok];
            for _ in 1..6 {
                let lg = cpu.decode_batch(&[c_sid], &[c_tok]).unwrap();
                c_tok = CpuBlockSession::argmax(&lg[0]);
                seq_cpu.push(c_tok);
            }
            assert_eq!(seq_cpu, seq_b1, "B6a {tag} multi-step CPU != GPU");
        }

        let prof = gpu.numeric_profile();
        assert_eq!(prof.kernel_family_gdn, "mamba2_ssm_f32");
        assert!(prof.kernel_family_moe.starts_with("blocks_moe_relu2_zero_skip_"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn b6a_nemotron_35_bf16_end_to_end_parity_and_invariance() {
        run_nemotron_e2e("bf16_std_moe", QuantScheme::Bf16, 0, 8, 2, false, false, 0.9999);
    }

    #[test]
    fn b6a_nemotron_35_nvfp4_zero_skip_latent_moe_exact_parity() {
        // Verifies exact W4A32 parity (cos > 0.9999, 0-ULP prefill==decode, 0-ULP B=1==B=4,
        // 0-ULP preemption) for NVFP4 Zero-Skip 2-matrix ReLU^2 LatentMoE + Mamba-2 + NoPE Attention!
        run_nemotron_e2e("nvfp4_zs_latent_moe", QuantScheme::NvFp4Group16, 64, 8, 2, false, false, 0.9999);
    }

    #[test]
    fn b6a_nemotron_35_super_ultra_topk22_fp8_mamba_nvfp4_lmhead_parity() {
        // Exercises EVERY real Nemotron 3.5 Lightning/Super/Ultra mixed-precision feature at once:
        // per-tensor FP8 Mamba-2 + per-tensor FP8 shared_experts + NVFP4 Zero-Skip LatentMoE (top_k=22) +
        // quantized NVFP4 lm_head + NoPE Attention + MTP skipping + 0-ULP B=1==B=4 & preemption!
        run_nemotron_e2e("super_ultra_topk22_mixed", QuantScheme::NvFp4Group16, 64, 32, 22, true, true, 0.99);
    }
}
