//! BlockEngine B6b — `Amazon-FMR/Ergo 1.1T` Architecture Support (`b6_ergo.rs`).
//!
//! Implements the exact upstream `ErgoForCausalLM` (`transformers` + `vllm`) equations:
//! - Hybrid Attention: 3 local sliding-window (`W=512`) interleaved-RoPE GQA layers + 1 global
//!   NoPE GQA layer (`(l + 1) % global_attention_every_n_layers == 0`), fused `wqkv`, FP32 `q_norm`/`k_norm`.
//! - 4-norm FP32 sandwich (`eps = 1e-12`) + variance-preserving `ErgoResidualGate`:
//!   `b = sigmoid(s)`, `r = sqrt(1 - b^2)`, `h_next = b * norm(branch) + r * residual`.
//! - Leading dense `ReLU^2` MLP (`l < num_dense_blocks`) + sparse 2-matrix OCP MXFP4 `ReLU^2` MoE:
//!   - `32x UE8M0` power-of-two scale factoring on `up_proj` + `down_proj`
//!   - Load-time zero-requantization `[E, H, I/2] -> [E, I, H/2]` + `[E, H, I/32] -> [E, I/32, H]`
//!     transposition powering `0-ULP` `ReLU^2` Zero-Skip HBM bypass
//!   - Per-expert FP32 post-RMSNorm (`expert_output_norm.scale [E, H]`) before weighted top-K reduction
//!   - Shared `ReLU^2` expert + `shared_expert_output_norm.scale [H]`
//!   - Automatic `[in, out] -> [out, in]` transposition for `.gate_kernel`, `.shared_up_proj`, `.shared_down_proj`.
//!
//! Formally verified in `proofs/block_engine_b6b_ergo_sharded_safety.lean`.

use super::config::{BlockLayerRoute, BlockModelConfig};
use super::gpu::{BlockEngine, BlockWeight, ShardStore};
use crate::model_spec::LayerFfnKind;
use crate::qwen4::DenseWeight;
use cocoon_core::BackendError;
use cocoon_format::safetensors::SafeDtype;
use cocoon_nv::driver::CuDevicePtr;
use cocoon_nv::CocoonNvBackend;

pub(super) enum GpuErgoFfn {
    Dense {
        up: BlockWeight,
        down: BlockWeight,
        inter: u32,
    },
    Moe {
        gate_bf16: CuDevicePtr,
        router_bias_f32: CuDevicePtr,
        up_q: CuDevicePtr,
        up_s: CuDevicePtr,
        down_q_t: CuDevicePtr,
        down_s_t: CuDevicePtr,
        exp_norm_f32: CuDevicePtr,
        shared_up: BlockWeight,
        shared_down: BlockWeight,
        shared_norm_f32: CuDevicePtr,
        num_exp: u32,
        top_k: u32,
        moe_inter: u32,
        shared_inter: u32,
    },
}

pub(super) struct GpuErgoLayerWeights {
    pub is_global: bool,
    pub qk_scale: f32,
    pub attn_norm_f32: CuDevicePtr,
    pub post_attn_norm_f32: CuDevicePtr,
    pub attn_b_coeff: CuDevicePtr,
    pub attn_r_coeff: CuDevicePtr,
    pub ffn_norm_f32: CuDevicePtr,
    pub post_ffn_norm_f32: CuDevicePtr,
    pub ffn_b_coeff: CuDevicePtr,
    pub ffn_r_coeff: CuDevicePtr,
    pub q_norm_f32: CuDevicePtr,
    pub k_norm_f32: CuDevicePtr,
    pub wqkv: BlockWeight,
    pub wo: BlockWeight,
    pub ffn: GpuErgoFfn,
}

/// Exact variance-preserving `ErgoResidualGate` coefficients (matches `vllm/models/ergo/nvidia/norm.py`
/// and `transformers/models/ergo/modeling_ergo.py`):
///   `branch_coeff = sigmoid(s)`
///   `residual_coeff = sqrt(1 - sigmoid(s)^2)` (cancellation-free form for `s >= 1.0`).
pub fn compute_ergo_residual_coeffs(scale: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut b_out = Vec::with_capacity(scale.len());
    let mut r_out = Vec::with_capacity(scale.len());
    for &s in scale {
        let sf = s as f64;
        let b = 1.0 / (1.0 + (-sf).exp());
        let r = if sf < 1.0 {
            (1.0 - b * b).max(0.0).sqrt()
        } else {
            b * (2.0 * (-sf).exp() + (-2.0 * sf).exp()).sqrt()
        };
        b_out.push(b as f32);
        r_out.push(r as f32);
    }
    (b_out, r_out)
}

/// Zero-requantization load-time transposition of 3D stacked MXFP4 `down_proj`:
///   `q_rm [E, H, I/2]`  -> `q_t [E, I, H/2]`
///   `s_rm [E, H, I/32]` -> `s_t [E, I/32, H]`
/// Preserves exact byte count (0 extra VRAM, 0 requantization; Lean 4 Theorem 3b).
pub fn transpose_mxfp4_3d_to_ih(
    q_rm: &[u8],
    s_rm: &[u8],
    num_exp: usize,
    h: usize,
    inter: usize,
) -> Result<(Vec<u8>, Vec<u8>), BackendError> {
    if !h.is_multiple_of(2) || !inter.is_multiple_of(32) {
        return Err(BackendError::Shape(format!(
            "transpose_mxfp4_3d_to_ih requires H%2==0 and I%32==0 (got H={h}, I={inter})"
        )));
    }
    let exp_q_in = h * (inter / 2);
    let exp_s_in = h * (inter / 32);
    if q_rm.len() != num_exp * exp_q_in || s_rm.len() != num_exp * exp_s_in {
        return Err(BackendError::Shape(format!(
            "MXFP4 3D down_proj shape mismatch: q={} (exp {}), s={} (exp {})",
            q_rm.len(),
            num_exp * exp_q_in,
            s_rm.len(),
            num_exp * exp_s_in
        )));
    }
    let half_i = inter / 2;
    let half_h = h / 2;
    let blks_i = inter / 32;
    let mut q_t = vec![0u8; num_exp * inter * half_h];
    let mut s_t = vec![0u8; num_exp * blks_i * h];
    for e in 0..num_exp {
        let q_e_in = &q_rm[e * exp_q_in..(e + 1) * exp_q_in];
        let q_e_out = &mut q_t[e * inter * half_h..(e + 1) * inter * half_h];
        for i in 0..inter {
            let ib = i >> 1;
            let ishift = (i & 1) << 2;
            let out_row = &mut q_e_out[i * half_h..(i + 1) * half_h];
            for r in 0..h {
                let nib = (q_e_in[r * half_i + ib] >> ishift) & 0x0F;
                let dst = &mut out_row[r >> 1];
                if (r & 1) == 0 {
                    *dst = (*dst & 0xF0) | nib;
                } else {
                    *dst = (*dst & 0x0F) | (nib << 4);
                }
            }
        }
        let s_e_in = &s_rm[e * exp_s_in..(e + 1) * exp_s_in];
        let s_e_out = &mut s_t[e * blks_i * h..(e + 1) * blks_i * h];
        for blk in 0..blks_i {
            let out_row = &mut s_e_out[blk * h..(blk + 1) * h];
            for r in 0..h {
                out_row[r] = s_e_in[r * blks_i + blk];
            }
        }
    }
    Ok((q_t, s_t))
}

/// Transpose a `[rows_in, cols_out]` BF16 matrix (`u16` bytes) into row-major `[cols_out, rows_in]`.
pub fn transpose_bf16_bytes(raw_bf16: &[u8], rows_in: usize, cols_out: usize) -> Result<Vec<u8>, BackendError> {
    if raw_bf16.len() != rows_in * cols_out * 2 {
        return Err(BackendError::Shape(format!(
            "transpose_bf16_bytes len {} != {}*{}*2",
            raw_bf16.len(),
            rows_in,
            cols_out
        )));
    }
    let mut out = vec![0u8; raw_bf16.len()];
    for r in 0..rows_in {
        for c in 0..cols_out {
            let src = (r * cols_out + c) * 2;
            let dst = (c * rows_in + r) * 2;
            out[dst] = raw_bf16[src];
            out[dst + 1] = raw_bf16[src + 1];
        }
    }
    Ok(out)
}

fn read_f32_vec(shards: &ShardStore, name: &str) -> Result<Vec<f32>, BackendError> {
    let (ent, raw) = shards.read_raw(name)?;
    match ent.dtype {
        SafeDtype::F32 => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        SafeDtype::BF16 => Ok(raw
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect()),
        other => Err(BackendError::Shape(format!(
            "Ergo F32 tensor '{name}' got unsupported dtype {other:?}"
        ))),
    }
}

fn upload_bf16_transposed(
    shards: &ShardStore,
    nv: &CocoonNvBackend,
    name: &str,
    expected_in: usize,
    expected_out: usize,
    owned: &mut Vec<CuDevicePtr>,
    vram: &mut usize,
) -> Result<CuDevicePtr, BackendError> {
    let (ent, bf16_bytes) = shards.read_bf16_bytes(name)?;
    if ent.shape.len() != 2 {
        return Err(BackendError::Shape(format!("Ergo tensor '{name}' expected 2D, got {:?}", ent.shape)));
    }
    // Real Ergo checkpoints store `.gate_kernel`, `.shared_up_proj`, `.shared_down_proj` as `[in, out]`;
    // transpose to standard `[out, in]` row-major! (If square, always transpose since checkpoint is `[in, out]`.)
    let transposed = if ent.shape[0] == expected_in && ent.shape[1] == expected_out {
        transpose_bf16_bytes(&bf16_bytes, expected_in, expected_out)?
    } else if ent.shape[0] == expected_out && ent.shape[1] == expected_in {
        bf16_bytes
    } else {
        return Err(BackendError::Shape(format!(
            "Ergo tensor '{name}' shape {:?} mismatches ({expected_in},{expected_out})",
            ent.shape
        )));
    };
    let ptr = nv.drv.upload(&transposed)?;
    owned.push(ptr);
    *vram += transposed.len();
    Ok(ptr)
}

pub(super) fn upload_ergo_layer(
    shards: &ShardStore,
    nv: &CocoonNvBackend,
    cfg: &BlockModelConfig,
    layer_idx: usize,
    ffn_kind: LayerFfnKind,
    route: BlockLayerRoute,
    owned: &mut Vec<CuDevicePtr>,
    vram: &mut usize,
) -> Result<GpuErgoLayerWeights, BackendError> {
    let lp = format!("layers.{layer_idx}");
    let is_global = matches!(route, BlockLayerRoute::Attention { is_full: true, .. });
    let qk_scale = if is_global { cfg.global_attention_scale } else { 1.0 };

    let attn_norm_f32 = shards.upload_f32(nv, &format!("{lp}.attention_norm.weight"), owned, vram)?;
    let post_attn_norm_f32 = shards.upload_f32(nv, &format!("{lp}.post_attention_norm.weight"), owned, vram)?;
    let ffn_norm_f32 = shards.upload_f32(nv, &format!("{lp}.ffn_norm.weight"), owned, vram)?;
    let post_ffn_norm_f32 = shards.upload_f32(nv, &format!("{lp}.post_ffn_norm.weight"), owned, vram)?;
    let q_norm_f32 = shards.upload_f32(nv, &format!("{lp}.attention.q_norm.weight"), owned, vram)?;
    let k_norm_f32 = shards.upload_f32(nv, &format!("{lp}.attention.k_norm.weight"), owned, vram)?;

    let attn_res_s = read_f32_vec(shards, &format!("{lp}.post_attention_residual.scale"))?;
    let (ab, ar) = compute_ergo_residual_coeffs(&attn_res_s);
    let attn_b_coeff = nv.drv.upload(&ab)?;
    let attn_r_coeff = nv.drv.upload(&ar)?;
    owned.extend_from_slice(&[attn_b_coeff, attn_r_coeff]);
    *vram += (ab.len() + ar.len()) * 4;

    let ffn_res_s = read_f32_vec(shards, &format!("{lp}.post_ffn_residual.scale"))?;
    let (fb, fr) = compute_ergo_residual_coeffs(&ffn_res_s);
    let ffn_b_coeff = nv.drv.upload(&fb)?;
    let ffn_r_coeff = nv.drv.upload(&fr)?;
    owned.extend_from_slice(&[ffn_b_coeff, ffn_r_coeff]);
    *vram += (fb.len() + fr.len()) * 4;

    let wqkv = shards.upload_block_weight(nv, &format!("{lp}.attention.wqkv"), owned, vram)?;
    let wo = shards.upload_block_weight(nv, &format!("{lp}.attention.wo"), owned, vram)?;

    let h = cfg.hidden_size;
    let ffn = match ffn_kind {
        LayerFfnKind::DenseRelu2 { intermediate_size } => {
            let up = shards.upload_block_weight(nv, &format!("{lp}.feed_forward.up"), owned, vram)?;
            let down = shards.upload_block_weight(nv, &format!("{lp}.feed_forward.down"), owned, vram)?;
            GpuErgoFfn::Dense {
                up,
                down,
                inter: intermediate_size,
            }
        }
        LayerFfnKind::RoutedMoe {
            num_experts,
            top_k,
            intermediate_size,
            ..
        } => {
            let n_exp = num_experts as usize;
            let moe_i = intermediate_size as usize;
            let sh_i = cfg.shared_expert_intermediate_size;
            let gate_bf16 = upload_bf16_transposed(
                shards,
                nv,
                &format!("{lp}.feed_forward.gate_kernel"),
                h,
                n_exp,
                owned,
                vram,
            )?;
            let router_bias_f32 = shards.upload_f32(nv, &format!("{lp}.feed_forward.router_bias"), owned, vram)?;

            let (_, up_q_bytes) = shards.read_raw(&format!("{lp}.feed_forward.up_proj"))?;
            let (_, up_s_bytes) = shards.read_raw(&format!("{lp}.feed_forward.up_proj_scale"))?;
            let up_q = nv.drv.upload(&up_q_bytes)?;
            let up_s = nv.drv.upload(&up_s_bytes)?;
            owned.extend_from_slice(&[up_q, up_s]);
            *vram += up_q_bytes.len() + up_s_bytes.len();

            let (_, dn_q_rm) = shards.read_raw(&format!("{lp}.feed_forward.down_proj"))?;
            let (_, dn_s_rm) = shards.read_raw(&format!("{lp}.feed_forward.down_proj_scale"))?;
            let (dn_q_t_bytes, dn_s_t_bytes) = transpose_mxfp4_3d_to_ih(&dn_q_rm, &dn_s_rm, n_exp, h, moe_i)?;
            let down_q_t = nv.drv.upload(&dn_q_t_bytes)?;
            let down_s_t = nv.drv.upload(&dn_s_t_bytes)?;
            owned.extend_from_slice(&[down_q_t, down_s_t]);
            *vram += dn_q_t_bytes.len() + dn_s_t_bytes.len();

            let exp_norm_f32 =
                shards.upload_f32(nv, &format!("{lp}.feed_forward.expert_output_norm.scale"), owned, vram)?;
            let shared_up_ptr = upload_bf16_transposed(
                shards,
                nv,
                &format!("{lp}.feed_forward.shared_up_proj"),
                h,
                sh_i,
                owned,
                vram,
            )?;
            let shared_down_ptr = upload_bf16_transposed(
                shards,
                nv,
                &format!("{lp}.feed_forward.shared_down_proj"),
                sh_i,
                h,
                owned,
                vram,
            )?;
            let shared_norm_f32 =
                shards.upload_f32(nv, &format!("{lp}.feed_forward.shared_expert_output_norm.scale"), owned, vram)?;
            GpuErgoFfn::Moe {
                gate_bf16,
                router_bias_f32,
                up_q,
                up_s,
                down_q_t,
                down_s_t,
                exp_norm_f32,
                shared_up: BlockWeight::Dense(DenseWeight::Bf16(shared_up_ptr)),
                shared_down: BlockWeight::Dense(DenseWeight::Bf16(shared_down_ptr)),
                shared_norm_f32,
                num_exp: num_experts,
                top_k,
                moe_inter: intermediate_size,
                shared_inter: sh_i as u32,
            }
        }
        other => {
            return Err(BackendError::Shape(format!(
                "Ergo layer {layer_idx} unsupported FFN kind {other:?}"
            )));
        }
    };

    Ok(GpuErgoLayerWeights {
        is_global,
        qk_scale,
        attn_norm_f32,
        post_attn_norm_f32,
        attn_b_coeff,
        attn_r_coeff,
        ffn_norm_f32,
        post_ffn_norm_f32,
        ffn_b_coeff,
        ffn_r_coeff,
        q_norm_f32,
        k_norm_f32,
        wqkv,
        wo,
        ffn,
    })
}

impl BlockEngine {
    pub(super) fn forward_ergo_layer(
        &self,
        layer_idx: usize,
        ergo: &GpuErgoLayerWeights,
        m: u32,
        is_batched: bool,
    ) -> Result<(), BackendError> {
        let h = self.cfg.hidden_size as u32;
        let nq = self.cfg.num_attention_heads as u32;
        let nkv = self.cfg.num_key_value_heads as u32;
        let hd = self.cfg.head_dim as u32;
        let eps = self.cfg.rms_norm_eps;
        let attn_idx = match self.plan.routes[layer_idx] {
            BlockLayerRoute::Attention { attn_idx, .. } => attn_idx,
            other => {
                return Err(BackendError::Shape(format!(
                    "Ergo layer {layer_idx} expected Attention route, got {other:?}"
                )));
            }
        };
        let kv = self
            .paged_kv
            .as_ref()
            .ok_or_else(|| BackendError::Shape("Ergo layer missing paged_kv".into()))?;

        // 1. Pre-attention F32 RMSNorm
        if !self.nv.launch_blocks_ergo_rmsnorm_f32(
            self.d_h,
            ergo.attn_norm_f32,
            self.d_xn,
            m,
            h,
            eps,
            self.stream,
        )? {
            return Err(BackendError::Device("blocks_ergo_rmsnorm_f32 unavailable".into()));
        }

        // 2. Fused wqkv -> F32 QK-Norm -> interleaved RoPE (sliding) or NoPE (global) -> paged BF16 KV
        let qkv_out_dim = (nq + 2 * nkv) * hd;
        self.forward_block_weight(self.d_xn, ergo.wqkv, self.d_ergo_qkv, m, h, qkv_out_dim)?;
        if !self.nv.launch_blocks_ergo_qk_norm_rope_paged(
            self.d_ergo_qkv,
            ergo.q_norm_f32,
            ergo.k_norm_f32,
            self.d_rope_cos,
            self.d_rope_sin,
            self.d_q_out,
            kv.d_k_pools[attn_idx],
            kv.d_v_pools[attn_idx],
            kv.d_block_tables,
            self.batch_table.d_slot_ids(),
            self.batch_table.d_pos_arr(),
            m,
            nq,
            nkv,
            hd,
            kv.max_blocks_per_slot as u32,
            !ergo.is_global,
            is_batched,
            eps,
            ergo.qk_scale,
            self.stream,
        )? {
            return Err(BackendError::Device("blocks_ergo_qk_norm_rope_paged unavailable".into()));
        }

        // 3. Paged GQA Attention (sliding window W=512 on local layers, full causal W=0 on global NoPE layers)
        let window = if ergo.is_global { 0u32 } else { self.cfg.sliding_window as u32 };
        let attn_scale = (hd as f32).sqrt().recip();
        if hd == 128 && self.nv.fn_block_gqa_paged_attn_splitkv_hd128.is_some() {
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
                nkv,
                window,
                attn_scale,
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
                nkv,
                hd,
                window,
                attn_scale,
                is_batched,
                self.stream,
            )?;
        }

        // 4. wo -> post_attention_norm -> ErgoResidualGate (attention)
        self.forward_block_weight(self.d_attn_out, ergo.wo, self.d_blk_out, m, nq * hd, h)?;
        self.nv.launch_blocks_ergo_rmsnorm_f32(
            self.d_blk_out,
            ergo.post_attn_norm_f32,
            self.d_xn,
            m,
            h,
            eps,
            self.stream,
        )?;
        if !self.nv.launch_blocks_ergo_residual_gate(
            self.d_xn,
            self.d_h,
            ergo.attn_b_coeff,
            ergo.attn_r_coeff,
            self.d_h,
            m,
            h,
            self.stream,
        )? {
            return Err(BackendError::Device("blocks_ergo_residual_gate (attn) unavailable".into()));
        }

        // 5. Pre-FFN F32 RMSNorm
        self.nv.launch_blocks_ergo_rmsnorm_f32(
            self.d_h,
            ergo.ffn_norm_f32,
            self.d_xn,
            m,
            h,
            eps,
            self.stream,
        )?;

        // 6. FFN: Dense ReLU^2 (layer 0) OR MXFP4 32x-UE8M0 + [I,H] 0-ULP Zero-Skip MoE + Post-Expert Norm + Shared
        match &ergo.ffn {
            GpuErgoFfn::Dense { up, down, inter } => {
                self.forward_block_weight(self.d_xn, *up, self.d_mlp_gate, m, h, *inter)?;
                if !self.nv.launch_blocks_relu2(self.d_mlp_gate, self.d_mlp_mid, m * *inter, self.stream)? {
                    return Err(BackendError::Device("blocks_relu2 unavailable".into()));
                }
                self.forward_block_weight(self.d_mlp_mid, *down, self.d_blk_out, m, *inter, h)?;
            }
            GpuErgoFfn::Moe {
                gate_bf16,
                router_bias_f32,
                up_q,
                up_s,
                down_q_t,
                down_s_t,
                exp_norm_f32,
                shared_up,
                shared_down,
                shared_norm_f32,
                num_exp,
                top_k,
                moe_inter,
                shared_inter,
            } => {
                self.forward_block_weight(
                    self.d_xn,
                    BlockWeight::Dense(DenseWeight::Bf16(*gate_bf16)),
                    self.d_moe_logits,
                    m,
                    h,
                    *num_exp,
                )?;
                if !self.nv.launch_blocks_moe_router_sigmoid_bias_topk(
                    self.d_moe_logits,
                    *router_bias_f32,
                    self.d_moe_eids,
                    self.d_moe_ewts,
                    m,
                    *num_exp,
                    *top_k,
                    self.cfg.moe_routed_scaling_factor,
                    false, // score-space bias (ErgoTopkRouter)
                    self.stream,
                )? {
                    return Err(BackendError::Device("blocks_moe_router_sigmoid_bias_topk unavailable".into()));
                }
                if !self.nv.launch_blocks_mxfp4_up_relu2_32x(
                    self.d_xn,
                    *up_q,
                    *up_s,
                    self.d_moe_eids,
                    self.d_ergo_mid,
                    m,
                    h,
                    *moe_inter,
                    *top_k,
                    self.stream,
                )? {
                    return Err(BackendError::Device("blocks_mxfp4_up_relu2_32x unavailable".into()));
                }
                if !self.nv.launch_blocks_mxfp4_relu2_zero_skip_down(
                    self.d_ergo_mid,
                    *down_q_t,
                    *down_s_t,
                    self.d_moe_eids,
                    self.d_ergo_exp_out,
                    m,
                    *top_k,
                    *moe_inter,
                    h,
                    true, // 0-ULP [I, H] ReLU^2 Zero-Skip enabled!
                    self.stream,
                )? {
                    return Err(BackendError::Device("blocks_mxfp4_relu2_zero_skip_down unavailable".into()));
                }
                if !self.nv.launch_blocks_ergo_post_expert_norm_inplace(
                    self.d_ergo_exp_out,
                    *exp_norm_f32,
                    self.d_moe_eids,
                    m,
                    *top_k,
                    h,
                    eps,
                    self.stream,
                )? {
                    return Err(BackendError::Device("blocks_ergo_post_expert_norm_inplace unavailable".into()));
                }

                // Shared expert + shared_expert_output_norm
                self.forward_block_weight(self.d_xn, *shared_up, self.d_mlp_gate, m, h, *shared_inter)?;
                if !self.nv.launch_blocks_relu2(self.d_mlp_gate, self.d_mlp_mid, m * *shared_inter, self.stream)? {
                    return Err(BackendError::Device("blocks_relu2 (shared) unavailable".into()));
                }
                self.forward_block_weight(self.d_mlp_mid, *shared_down, self.d_blk_out, m, *shared_inter, h)?;
                self.nv.launch_blocks_ergo_rmsnorm_f32(
                    self.d_blk_out,
                    *shared_norm_f32,
                    self.d_shared_out,
                    m,
                    h,
                    eps,
                    self.stream,
                )?;

                // Canonical ascending-k weighted reduce + shared add
                if !self.nv.launch_blocks_ergo_weighted_reduce_k(
                    self.d_ergo_exp_out,
                    self.d_moe_ewts,
                    self.d_shared_out,
                    self.d_blk_out,
                    m,
                    h,
                    *top_k,
                    true,
                    self.stream,
                )? {
                    return Err(BackendError::Device("blocks_ergo_weighted_reduce_k unavailable".into()));
                }
            }
        }

        // 7. post_ffn_norm -> ErgoResidualGate (ffn)
        self.nv.launch_blocks_ergo_rmsnorm_f32(
            self.d_blk_out,
            ergo.post_ffn_norm_f32,
            self.d_xn,
            m,
            h,
            eps,
            self.stream,
        )?;
        if !self.nv.launch_blocks_ergo_residual_gate(
            self.d_xn,
            self.d_h,
            ergo.ffn_b_coeff,
            ergo.ffn_r_coeff,
            self.d_h,
            m,
            h,
            self.stream,
        )? {
            return Err(BackendError::Device("blocks_ergo_residual_gate (ffn) unavailable".into()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod b6b_tests {
    use super::*;
    use crate::blocks::sharded_engine::{
        LatentRoutedMoeExecutor, ShardedPlan, ShardedVramEstimate, T8SplitKCollective,
        VocabParallelShard,
    };
    use crate::sampling::SampleSpec;
    use std::path::Path;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bits = ((*seed >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        bits * 2.0 - 1.0
    }

    fn f32_to_bf16_u16(x: f32) -> u16 {
        let b = x.to_bits();
        (b.wrapping_add(0x7FFF + ((b >> 16) & 1)) >> 16) as u16
    }

    fn bf16_to_f32(h: u16) -> f32 {
        f32::from_bits((h as u32) << 16)
    }

    fn decode_fp4_e2m1(nib: u8) -> f64 {
        const LUT: [f64; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        LUT[(nib & 0x0F) as usize]
    }

    fn decode_ue8m0(e: u8) -> f64 {
        if e == 0 {
            f32::from_bits(0x0040_0000) as f64
        } else if e == 255 {
            0.0
        } else {
            f32::from_bits((e as u32) << 23) as f64
        }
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

    fn argmax(v: &[f32]) -> usize {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &x) in v.iter().enumerate() {
            if x > best_v {
                best_v = x;
                best_i = i;
            }
        }
        best_i
    }

    fn rms_norm_f64(x: &[f64], w: &[f32], eps: f64) -> Vec<f64> {
        let sq: f64 = x.iter().map(|&v| v * v).sum::<f64>() / (x.len() as f64);
        let inv = 1.0 / (sq + eps).sqrt();
        x.iter().zip(w.iter()).map(|(&v, &wi)| v * inv * (wi as f64)).collect()
    }

    fn matvec_bf16_f64(x: &[f64], w_bf16: &[u16], out_n: usize, in_k: usize) -> Vec<f64> {
        let mut y = vec![0.0f64; out_n];
        for r in 0..out_n {
            let mut acc = 0.0f64;
            for k in 0..in_k {
                acc += x[k] * (bf16_to_f32(w_bf16[r * in_k + k]) as f64);
            }
            y[r] = acc;
        }
        y
    }

    fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut offset = 0usize;
        let mut hdr = String::from("{");
        let mut body = Vec::new();
        for (i, (name, dtype, shape, bytes)) in tensors.iter().enumerate() {
            if i > 0 { hdr.push(','); }
            let start = offset;
            let end = start + bytes.len();
            offset = end;
            let sh_str: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            hdr.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
                sh_str.join(",")
            ));
            body.extend_from_slice(bytes);
        }
        hdr.push('}');
        let hdr_bytes = hdr.as_bytes();
        let mut full = Vec::with_capacity(8 + hdr_bytes.len() + body.len());
        full.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        full.extend_from_slice(hdr_bytes);
        full.extend_from_slice(&body);
        std::fs::write(path, full).unwrap();
    }

    fn f32s_to_bytes(v: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for &x in v { out.extend_from_slice(&x.to_le_bytes()); }
        out
    }

    fn u16s_to_bytes(v: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 2);
        for &x in v { out.extend_from_slice(&x.to_le_bytes()); }
        out
    }

    struct SynthErgoLayer {
        is_global: bool,
        attn_norm: Vec<f32>,
        post_attn_norm: Vec<f32>,
        attn_res_s: Vec<f32>,
        ffn_norm: Vec<f32>,
        post_ffn_norm: Vec<f32>,
        ffn_res_s: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        wqkv: Vec<u16>,
        wo: Vec<u16>,
        // Dense (l == 0)
        dense_up: Vec<u16>,
        dense_down: Vec<u16>,
        // MoE (l >= 1)
        gate_out_in: Vec<u16>, // [E, H] (saved transposed [H, E] as gate_kernel!)
        router_bias: Vec<f32>,
        up_q: Vec<u8>,
        up_s: Vec<u8>,
        dn_q: Vec<u8>,
        dn_s: Vec<u8>,
        exp_norm: Vec<f32>,
        shared_up_out_in: Vec<u16>,   // [sh_i, H] (saved transposed [H, sh_i]!)
        shared_down_out_in: Vec<u16>, // [H, sh_i] (saved transposed [sh_i, H]!)
        shared_norm: Vec<f32>,
    }

    #[test]
    fn b6b_ergo_synthetic_safetensors_end_to_end_parity_and_invariance() {
        let Ok(nv) = CocoonNvBackend::init(0) else { return; };

        let h = 128usize;
        let nq = 2usize;
        let nkv = 1usize;
        let hd = 64usize; // nq*hd = 128, qkv = 256
        let vocab = 64usize;
        let n_layers = 4usize; // L0: dense sliding-RoPE; L1,L2: MoE sliding-RoPE; L3: MoE global-NoPE!
        let dense_inter = 128usize;
        let moe_inter = 64usize;
        let shared_inter = 64usize;
        let n_exp = 8usize;
        let top_k = 2usize;
        let window = 4usize;
        let eps = 1e-12f64;
        let rope_theta = 1_000_000.0f64;
        let routed_scale = 2.8284271247461903f64;

        let mut seed = 0xB6B0_E760u64;
        fn mk_f32(seed: &mut u64, n: usize, sc: f32, bias: f32) -> Vec<f32> {
            (0..n).map(|_| bias + lcg(seed) * sc).collect()
        }
        fn mk_bf16(seed: &mut u64, n: usize, sc: f32) -> Vec<u16> {
            (0..n).map(|_| f32_to_bf16_u16(lcg(seed) * sc)).collect()
        }

        // Store tok_embeddings as F32 (matching real Ergo), exact BF16 values so CPU == GPU embed bit-exact
        let embed_bf16 = mk_bf16(&mut seed, vocab * h, 0.35);
        let embed_f32: Vec<f32> = embed_bf16.iter().map(|&u| bf16_to_f32(u)).collect();
        let final_norm = mk_f32(&mut seed, h, 0.2, 1.0);
        let output_w = mk_bf16(&mut seed, vocab * h, 0.25);

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let is_global = (l + 1) % 4 == 0;
            let attn_norm = mk_f32(&mut seed, h, 0.15, 1.0);
            let post_attn_norm = mk_f32(&mut seed, h, 0.15, 1.0);
            let attn_res_s = mk_f32(&mut seed, h, 1.5, 0.0);
            let ffn_norm = mk_f32(&mut seed, h, 0.15, 1.0);
            let post_ffn_norm = mk_f32(&mut seed, h, 0.15, 1.0);
            let ffn_res_s = mk_f32(&mut seed, h, 1.5, 0.0);
            let q_norm = mk_f32(&mut seed, hd, 0.15, 1.0);
            let k_norm = mk_f32(&mut seed, hd, 0.15, 1.0);
            let wqkv = mk_bf16(&mut seed, (nq + 2 * nkv) * hd * h, 0.18);
            let wo = mk_bf16(&mut seed, h * nq * hd, 0.18);
            let dense_up = if l == 0 { mk_bf16(&mut seed, dense_inter * h, 0.18) } else { Vec::new() };
            let dense_down = if l == 0 { mk_bf16(&mut seed, h * dense_inter, 0.18) } else { Vec::new() };
            let gate_out_in = if l > 0 { mk_bf16(&mut seed, n_exp * h, 0.22) } else { Vec::new() };
            let router_bias = if l > 0 { mk_f32(&mut seed, n_exp, 0.15, 0.0) } else { Vec::new() };
            let up_q: Vec<u8> = if l > 0 {
                (0..n_exp * moe_inter * (h / 2)).map(|_| (lcg(&mut seed).abs() * 255.0) as u8).collect()
            } else { Vec::new() };
            let up_s: Vec<u8> = if l > 0 {
                (0..n_exp * moe_inter * (h / 32)).map(|_| 123u8 + ((lcg(&mut seed).abs() * 4.0) as u8)).collect()
            } else { Vec::new() };
            let dn_q: Vec<u8> = if l > 0 {
                (0..n_exp * h * (moe_inter / 2)).map(|_| (lcg(&mut seed).abs() * 255.0) as u8).collect()
            } else { Vec::new() };
            let dn_s: Vec<u8> = if l > 0 {
                (0..n_exp * h * (moe_inter / 32)).map(|_| 123u8 + ((lcg(&mut seed).abs() * 4.0) as u8)).collect()
            } else { Vec::new() };
            let exp_norm = if l > 0 { mk_f32(&mut seed, n_exp * h, 0.15, 1.0) } else { Vec::new() };
            let shared_up_out_in = if l > 0 { mk_bf16(&mut seed, shared_inter * h, 0.18) } else { Vec::new() };
            let shared_down_out_in = if l > 0 { mk_bf16(&mut seed, h * shared_inter, 0.18) } else { Vec::new() };
            let shared_norm = if l > 0 { mk_f32(&mut seed, h, 0.15, 1.0) } else { Vec::new() };
            layers.push(SynthErgoLayer {
                is_global,
                attn_norm,
                post_attn_norm,
                attn_res_s,
                ffn_norm,
                post_ffn_norm,
                ffn_res_s,
                q_norm,
                k_norm,
                wqkv,
                wo,
                dense_up,
                dense_down,
                gate_out_in,
                router_bias,
                up_q,
                up_s,
                dn_q,
                dn_s,
                exp_norm,
                shared_up_out_in,
                shared_down_out_in,
                shared_norm,
            });
        }

        // Write real-schema Ergo SafeTensors dir
        let tmp = std::env::temp_dir().join(format!("cocoon_b6b_ergo_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let cfg_json = format!(r#"{{
  "architectures": ["ErgoForCausalLM"],
  "model_type": "ergo",
  "hidden_size": {h},
  "num_hidden_layers": {n_layers},
  "num_attention_heads": {nq},
  "num_key_value_heads": {nkv},
  "head_dim": {hd},
  "first_dense_intermediate_size": {dense_inter},
  "num_dense_blocks": 1,
  "intermediate_size": {moe_inter},
  "moe_intermediate_size": {moe_inter},
  "shared_intermediate_size": {shared_inter},
  "num_experts": {n_exp},
  "num_experts_per_tok": {top_k},
  "moe_expert_output_rms_norm": true,
  "moe_routed_scaling_factor": {routed_scale},
  "moe_routing_method": "sigmoid_topk",
  "global_attention_every_n_layers": 4,
  "global_attention_scale": null,
  "local_attention_window": {window},
  "rms_norm_eps": 1e-12,
  "rope_theta": {rope_theta},
  "max_position_embeddings": 128,
  "tie_word_embeddings": false,
  "vocab_size": {vocab},
  "quantization_config": {{ "quant_method": "mxfp4" }}
}}"#);
        std::fs::write(tmp.join("config.json"), cfg_json).unwrap();

        let mut names_owned: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        names_owned.push(("tok_embeddings.weight".into(), "F32", vec![vocab, h], f32s_to_bytes(&embed_f32)));
        names_owned.push(("norm.weight".into(), "F32", vec![h], f32s_to_bytes(&final_norm)));
        names_owned.push(("output.weight".into(), "BF16", vec![vocab, h], u16s_to_bytes(&output_w)));
        for (l, ly) in layers.iter().enumerate() {
            let p = format!("layers.{l}");
            names_owned.push((format!("{p}.attention_norm.weight"), "F32", vec![h], f32s_to_bytes(&ly.attn_norm)));
            names_owned.push((format!("{p}.post_attention_norm.weight"), "F32", vec![h], f32s_to_bytes(&ly.post_attn_norm)));
            names_owned.push((format!("{p}.post_attention_residual.scale"), "F32", vec![h], f32s_to_bytes(&ly.attn_res_s)));
            names_owned.push((format!("{p}.ffn_norm.weight"), "F32", vec![h], f32s_to_bytes(&ly.ffn_norm)));
            names_owned.push((format!("{p}.post_ffn_norm.weight"), "F32", vec![h], f32s_to_bytes(&ly.post_ffn_norm)));
            names_owned.push((format!("{p}.post_ffn_residual.scale"), "F32", vec![h], f32s_to_bytes(&ly.ffn_res_s)));
            names_owned.push((format!("{p}.attention.q_norm.weight"), "F32", vec![hd], f32s_to_bytes(&ly.q_norm)));
            names_owned.push((format!("{p}.attention.k_norm.weight"), "F32", vec![hd], f32s_to_bytes(&ly.k_norm)));
            names_owned.push((format!("{p}.attention.wqkv.weight"), "BF16", vec![(nq + 2 * nkv) * hd, h], u16s_to_bytes(&ly.wqkv)));
            names_owned.push((format!("{p}.attention.wo.weight"), "BF16", vec![h, nq * hd], u16s_to_bytes(&ly.wo)));
            if l == 0 {
                names_owned.push((format!("{p}.feed_forward.up.weight"), "BF16", vec![dense_inter, h], u16s_to_bytes(&ly.dense_up)));
                names_owned.push((format!("{p}.feed_forward.down.weight"), "BF16", vec![h, dense_inter], u16s_to_bytes(&ly.dense_down)));
            } else {
                // Real Ergo stores gate_kernel [H, E], shared_up_proj [H, sh_i], shared_down_proj [sh_i, H]!
                let gate_in_out = transpose_bf16_bytes(&u16s_to_bytes(&ly.gate_out_in), n_exp, h).unwrap();
                let sh_up_in_out = transpose_bf16_bytes(&u16s_to_bytes(&ly.shared_up_out_in), shared_inter, h).unwrap();
                let sh_dn_in_out = transpose_bf16_bytes(&u16s_to_bytes(&ly.shared_down_out_in), h, shared_inter).unwrap();
                names_owned.push((format!("{p}.feed_forward.gate_kernel"), "BF16", vec![h, n_exp], gate_in_out));
                names_owned.push((format!("{p}.feed_forward.router_bias"), "F32", vec![n_exp], f32s_to_bytes(&ly.router_bias)));
                names_owned.push((format!("{p}.feed_forward.up_proj"), "U8", vec![n_exp, moe_inter, h / 2], ly.up_q.clone()));
                names_owned.push((format!("{p}.feed_forward.up_proj_scale"), "U8", vec![n_exp, moe_inter, h / 32], ly.up_s.clone()));
                names_owned.push((format!("{p}.feed_forward.down_proj"), "U8", vec![n_exp, h, moe_inter / 2], ly.dn_q.clone()));
                names_owned.push((format!("{p}.feed_forward.down_proj_scale"), "U8", vec![n_exp, h, moe_inter / 32], ly.dn_s.clone()));
                names_owned.push((format!("{p}.feed_forward.expert_output_norm.scale"), "F32", vec![n_exp, h], f32s_to_bytes(&ly.exp_norm)));
                names_owned.push((format!("{p}.feed_forward.shared_up_proj"), "BF16", vec![h, shared_inter], sh_up_in_out));
                names_owned.push((format!("{p}.feed_forward.shared_down_proj"), "BF16", vec![shared_inter, h], sh_dn_in_out));
                names_owned.push((format!("{p}.feed_forward.shared_expert_output_norm.scale"), "F32", vec![h], f32s_to_bytes(&ly.shared_norm)));
            }
        }
        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = names_owned
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone()))
            .collect();
        write_safetensors(&tmp.join("model.safetensors"), &refs);

        // Exact f64 CPU reference on prompt length 7 (> sliding window=4 so both sliding & global NoPE are exercised!)
        let prompt: Vec<u32> = vec![4, 17, 29, 2, 51, 8, 33];
        let t_len = prompt.len();
        let mut h_states: Vec<Vec<f64>> = prompt
            .iter()
            .map(|&tid| (0..h).map(|j| embed_f32[(tid as usize) * h + j] as f64).collect())
            .collect();

        for (l, ly) in layers.iter().enumerate() {
            let mut k_hist: Vec<Vec<f64>> = Vec::with_capacity(t_len);
            let mut v_hist: Vec<Vec<f64>> = Vec::with_capacity(t_len);
            let mut q_all: Vec<Vec<f64>> = Vec::with_capacity(t_len);

            for t in 0..t_len {
                let xn = rms_norm_f64(&h_states[t], &ly.attn_norm, eps);
                let qkv = matvec_bf16_f64(&xn, &ly.wqkv, (nq + 2 * nkv) * hd, h);
                let mut q = vec![0.0f64; nq * hd];
                let mut k = vec![0.0f64; nkv * hd];
                let v = qkv[(nq + nkv) * hd..].to_vec();
                for hq in 0..nq {
                    let mut qh = rms_norm_f64(&qkv[hq * hd..(hq + 1) * hd], &ly.q_norm, eps);
                    if !ly.is_global {
                        for i in 0..(hd / 2) {
                            let inv_f = 1.0 / rope_theta.powf((2 * i) as f64 / (hd as f64));
                            let ang = (t as f64) * inv_f;
                            let (c, s) = (ang.cos(), ang.sin());
                            let (x0, x1) = (qh[2 * i], qh[2 * i + 1]);
                            qh[2 * i] = x0 * c - x1 * s;
                            qh[2 * i + 1] = x0 * s + x1 * c;
                        }
                    }
                    q[hq * hd..(hq + 1) * hd].copy_from_slice(&qh);
                }
                for hk in 0..nkv {
                    let mut kh = rms_norm_f64(&qkv[(nq + hk) * hd..(nq + hk + 1) * hd], &ly.k_norm, eps);
                    if !ly.is_global {
                        for i in 0..(hd / 2) {
                            let inv_f = 1.0 / rope_theta.powf((2 * i) as f64 / (hd as f64));
                            let ang = (t as f64) * inv_f;
                            let (c, s) = (ang.cos(), ang.sin());
                            let (x0, x1) = (kh[2 * i], kh[2 * i + 1]);
                            kh[2 * i] = x0 * c - x1 * s;
                            kh[2 * i + 1] = x0 * s + x1 * c;
                        }
                    }
                    k[hk * hd..(hk + 1) * hd].copy_from_slice(&kh);
                }
                q_all.push(q);
                k_hist.push(k);
                v_hist.push(v);
            }

            let (ab, ar) = compute_ergo_residual_coeffs(&ly.attn_res_s);
            let (fb, fr) = compute_ergo_residual_coeffs(&ly.ffn_res_s);
            for t in 0..t_len {
                let t_start = if ly.is_global { 0 } else { (t + 1).saturating_sub(window) };
                let mut attn_out = vec![0.0f64; nq * hd];
                let scale = 1.0 / (hd as f64).sqrt();
                for hq in 0..nq {
                    let hk = hq / (nq / nkv);
                    let mut scores = Vec::with_capacity(t + 1 - t_start);
                    let mut max_s = f64::NEG_INFINITY;
                    for s_t in t_start..=t {
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += q_all[t][hq * hd + d] * k_hist[s_t][hk * hd + d];
                        }
                        let sc = dot * scale;
                        max_s = max_s.max(sc);
                        scores.push(sc);
                    }
                    let exps: Vec<f64> = scores.iter().map(|&sc| (sc - max_s).exp()).collect();
                    let sum_e: f64 = exps.iter().sum();
                    for (idx, s_t) in (t_start..=t).enumerate() {
                        let p = exps[idx] / sum_e;
                        for d in 0..hd {
                            attn_out[hq * hd + d] += p * v_hist[s_t][hk * hd + d];
                        }
                    }
                }
                let o = matvec_bf16_f64(&attn_out, &ly.wo, h, nq * hd);
                let on = rms_norm_f64(&o, &ly.post_attn_norm, eps);
                for j in 0..h {
                    h_states[t][j] = (ab[j] as f64) * on[j] + (ar[j] as f64) * h_states[t][j];
                }

                let xn = rms_norm_f64(&h_states[t], &ly.ffn_norm, eps);
                let ffn_out = if l == 0 {
                    let up = matvec_bf16_f64(&xn, &ly.dense_up, dense_inter, h);
                    let act: Vec<f64> = up.iter().map(|&v| { let r = v.max(0.0); r * r }).collect();
                    matvec_bf16_f64(&act, &ly.dense_down, h, dense_inter)
                } else {
                    let logits = matvec_bf16_f64(&xn, &ly.gate_out_in, n_exp, h);
                    let scores: Vec<f64> = logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
                    let mut keyed: Vec<(f64, usize)> = scores
                        .iter()
                        .enumerate()
                        .map(|(e, &sc)| (sc + (ly.router_bias[e] as f64), e))
                        .collect();
                    keyed.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    let chosen: Vec<usize> = keyed.iter().take(top_k).map(|x| x.1).collect();
                    let sum_w: f64 = chosen.iter().map(|&e| scores[e]).sum();
                    let mut acc = vec![0.0f64; h];
                    for &e in &chosen {
                        let w_e = (scores[e] / (sum_w + 1e-20)) * routed_scale;
                        let mut mid = vec![0.0f64; moe_inter];
                        for i in 0..moe_inter {
                            let mut s = 0.0f64;
                            for k in 0..h {
                                let b = ly.up_q[(e * moe_inter + i) * (h / 2) + (k / 2)];
                                let nib = if (k & 1) == 0 { b & 0x0F } else { (b >> 4) & 0x0F };
                                let sc = decode_ue8m0(ly.up_s[(e * moe_inter + i) * (h / 32) + (k / 32)]);
                                s += decode_fp4_e2m1(nib) * sc * xn[k];
                            }
                            let r = s.max(0.0);
                            mid[i] = r * r;
                        }
                        let mut eo = vec![0.0f64; h];
                        for r_i in 0..h {
                            let mut s = 0.0f64;
                            for i in 0..moe_inter {
                                let b = ly.dn_q[e * h * (moe_inter / 2) + r_i * (moe_inter / 2) + (i / 2)];
                                let nib = if (i & 1) == 0 { b & 0x0F } else { (b >> 4) & 0x0F };
                                let sc = decode_ue8m0(ly.dn_s[e * h * (moe_inter / 32) + r_i * (moe_inter / 32) + (i / 32)]);
                                s += decode_fp4_e2m1(nib) * sc * mid[i];
                            }
                            eo[r_i] = s;
                        }
                        let eo_n = rms_norm_f64(&eo, &ly.exp_norm[e * h..(e + 1) * h], eps);
                        for j in 0..h {
                            acc[j] += w_e * eo_n[j];
                        }
                    }
                    let sh_up = matvec_bf16_f64(&xn, &ly.shared_up_out_in, shared_inter, h);
                    let sh_act: Vec<f64> = sh_up.iter().map(|&v| { let r = v.max(0.0); r * r }).collect();
                    let sh_dn = matvec_bf16_f64(&sh_act, &ly.shared_down_out_in, h, shared_inter);
                    let sh_n = rms_norm_f64(&sh_dn, &ly.shared_norm, eps);
                    for j in 0..h { acc[j] += sh_n[j]; }
                    acc
                };
                let fn_n = rms_norm_f64(&ffn_out, &ly.post_ffn_norm, eps);
                for j in 0..h {
                    h_states[t][j] = (fb[j] as f64) * fn_n[j] + (fr[j] as f64) * h_states[t][j];
                }
            }
        }
        let fin_n = rms_norm_f64(&h_states[t_len - 1], &final_norm, eps);
        let cpu_logits: Vec<f32> = matvec_bf16_f64(&fin_n, &output_w, vocab, h).into_iter().map(|v| v as f32).collect();

        // Load into BlockEngine GPU and verify!
        let mut gpu = BlockEngine::load(nv, &tmp, 128).expect("BlockEngine::load Ergo");
        let gpu_logits = gpu.eval_next_token_logits(&prompt).unwrap();
        let cos = cosine_sim(&cpu_logits, &gpu_logits);
        let cpu_top = argmax(&cpu_logits);
        let gpu_top = argmax(&gpu_logits);
        eprintln!("[B6b Ergo] prefill cos={cos:.8} cpu_top={cpu_top} gpu_top={gpu_top}");
        assert!(cos > 0.9999, "Ergo prefill cos={cos} <= 0.9999");
        assert_eq!(cpu_top, gpu_top, "Ergo argmax mismatch");
        gpu.batch_reset_slot(0).unwrap();

        // 0-ULP prefill == step-by-step decode, B=1 == B=4, and preemption!
        let spec = SampleSpec::default();
        let s0 = gpu.batch_alloc_slot().unwrap();
        let mut t_b1 = gpu.batch_prefill_chunk_sampled(s0, &prompt, true, spec, 0).unwrap().unwrap().token_id;
        let mut seq_b1 = vec![t_b1];
        for step in 1..6u64 {
            t_b1 = gpu.batch_step_sampled(&[s0], &[t_b1], &[spec], &[step]).unwrap()[0].token_id;
            seq_b1.push(t_b1);
        }
        let s1 = gpu.batch_alloc_slot().unwrap();
        let mut t_sbs = 0u32;
        for (idx, &pt) in prompt.iter().enumerate() {
            if idx + 1 == prompt.len() {
                t_sbs = gpu.batch_prefill_chunk_sampled(s1, &[pt], true, spec, 0).unwrap().unwrap().token_id;
            } else {
                let _ = gpu.batch_prefill_chunk_sampled(s1, &[pt], false, spec, 0).unwrap();
            }
        }
        assert_eq!(t_sbs, seq_b1[0], "Ergo prefill != step-by-step decode");
        gpu.batch_free_slot(s0);
        gpu.batch_free_slot(s1);

        let mut slots = Vec::new();
        let mut cur = Vec::new();
        for _ in 0..4 {
            let sid = gpu.batch_alloc_slot().unwrap();
            let t0 = gpu.batch_prefill_chunk_sampled(sid, &prompt, true, spec, 0).unwrap().unwrap().token_id;
            assert_eq!(t0, seq_b1[0], "Ergo B=4 prefill mismatch");
            slots.push(sid);
            cur.push(t0);
        }
        let specs4 = vec![spec; 4];
        for step in 1..6u64 {
            let steps4 = vec![step; 4];
            let out = gpu.batch_step_sampled(&slots, &cur, &specs4, &steps4).unwrap();
            for b in 0..4 {
                assert_eq!(out[b].token_id, seq_b1[step as usize], "Ergo B=1 != B=4 at step {step} slot {b}");
                cur[b] = out[b].token_id;
            }
            if step == 2 {
                let ram_snap = gpu.batch_save_slot_to_ram(slots[0]).unwrap();
                assert!(ram_snap.is_some());
                gpu.batch_reset_slot(slots[0]).unwrap();
                gpu.batch_restore_slot_from_ram(slots[0], ram_snap.as_ref().unwrap()).unwrap();
            }
        }
        let _ = std::fs::remove_dir_all(&tmp);
        eprintln!("[B6b Ergo PASS] cos={cos:.8}, exact argmax, 0-ULP prefill==decode, 0-ULP B=1==B=4, 0-ULP preemption!");
    }

    #[test]
    fn b6b_sharded_block_engine_0ulp_g1_eq_g2_eq_g4_eq_g8_and_ecc_vram_gate() {
        // 1. Exact ECC VRAM ledger validation for Amazon-FMR/Ergo 1.1T
        let routed_mib = 68_544 * 8;   // 548,352 MiB (~575 GB MXFP4 experts)
        let non_routed_mib = 27_000;   // ~26.4 GiB dense+attn+shared+norms
        let vocab_mib = 8_796;         // BF16 embed + lm_head
        let overhead_mib = 4_096;

        let pro6000 = ShardedVramEstimate::compute(
            &ShardedPlan::pro6000_2xtp4_dp2_ep8(),
            routed_mib,
            non_routed_mib,
            vocab_mib,
            overhead_mib,
        ).unwrap();
        assert!(pro6000.fits_ecc(), "Ergo must fit 8x PRO 6000 ECC: {pro6000:?}");
        assert!(pro6000.headroom_mib() >= 12 * 1024, "expected >=12 GiB headroom on PRO 6000");

        let h200 = ShardedVramEstimate::compute(
            &ShardedPlan::h200_tp8_ep8(),
            routed_mib,
            non_routed_mib,
            vocab_mib,
            overhead_mib,
        ).unwrap();
        assert!(h200.fits_ecc(), "Ergo must fit 8x H200 ECC: {h200:?}");
        assert!(h200.headroom_mib() >= 55 * 1024, "expected >=55 GiB headroom on H200");

        // Confirm naive DP8+EP8 (no TP, no Vocab-Parallel) FAILS 92.5 GiB ECC on 8x PRO 6000!
        let naive_dp8 = ShardedPlan {
            world_size: 8,
            tp_size: 1,
            ep_size: 8,
            dp_size: 8,
            vocab_parallel: false,
            interconnect: crate::blocks::tp_nvlink::TpInterconnectMode::PcieArena,
            topology_emulated: false,
            ecc_vram_limit_mib_per_gpu: 92 * 1024 + 512,
        };
        let naive_est = ShardedVramEstimate::compute(&naive_dp8, routed_mib, non_routed_mib, vocab_mib, overhead_mib).unwrap();
        assert!(!naive_est.fits_ecc(), "naive DP8+EP8 must overflow 92.5 GiB PRO 6000 ECC!");

        // 2. Live RTX 5070 emulated 0-ULP G=1 == G=2 == G=4 == G=8 across T_8 TP + Snake EP + Vocab-Parallel
        let Ok(nv) = CocoonNvBackend::init(0) else { return; };
        let stream = nv.drv.create_stream().unwrap();
        let m = 4usize;
        let h = 128usize;
        let v = 256usize;
        let mut seed = 0xB6B0_54ADu64;
        let x: Vec<f32> = (0..m * h).map(|_| lcg(&mut seed) * 0.4).collect();
        let w: Vec<u16> = (0..h * h).map(|_| f32_to_bf16_u16(lcg(&mut seed) * 0.3)).collect();
        let lm: Vec<u16> = (0..v * h).map(|_| f32_to_bf16_u16(lcg(&mut seed) * 0.3)).collect();

        let t8_g1 = T8SplitKCollective::run_emulated_bf16_gpu(&nv, &x, &w, m, h, h, 1, stream).unwrap();
        let (v_g1, id_g1) = VocabParallelShard::run_emulated_lm_head_argmax_gpu(&nv, &t8_g1, &lm, m, v, h, 1, stream).unwrap();

        let eids: Vec<usize> = vec![0, 5, 11, 2, 7, 15, 3, 12]; // m=4, top_k=2
        let ewts: Vec<f32> = vec![1.6, 1.2, 1.5, 1.3, 1.7, 1.1, 1.4, 1.4];
        let per_exp_out: Vec<f32> = (0..16 * h).map(|_| lcg(&mut seed) * 0.5).collect();
        let shared: Vec<f32> = (0..m * h).map(|_| lcg(&mut seed) * 0.2).collect();

        let mut ep_ref = Vec::new();
        for &g in &[1usize, 2, 4, 8] {
            let plan = ShardedPlan::emulated(g).unwrap();
            plan.validate().unwrap();
            let t8_g = T8SplitKCollective::run_emulated_bf16_gpu(&nv, &x, &w, m, h, h, g, stream).unwrap();
            for idx in 0..t8_g1.len() {
                assert_eq!(t8_g1[idx].to_bits(), t8_g[idx].to_bits(), "T_8 TP G=1 != G={g}");
            }
            let (v_g, id_g) = VocabParallelShard::run_emulated_lm_head_argmax_gpu(&nv, &t8_g, &lm, m, v, h, g, stream).unwrap();
            for r in 0..m {
                assert_eq!(v_g1[r].to_bits(), v_g[r].to_bits(), "Vocab-TP val G=1 != G={g}");
                assert_eq!(id_g1[r], id_g[r], "Vocab-TP id G=1 != G={g}");
            }
            let ep = LatentRoutedMoeExecutor::new_snake(16, 2, g).unwrap();
            let mut slot_outs = vec![0.0f32; m * 2 * h];
            for (pair, &eid) in eids.iter().enumerate() {
                let _owner = ep.owner_rank(eid);
                slot_outs[pair * h..(pair + 1) * h].copy_from_slice(&per_exp_out[eid * h..(eid + 1) * h]);
            }
            let ep_g = ep.combine_canonical_gpu(&nv, &slot_outs, &ewts, Some(&shared), m, h, stream).unwrap();
            if g == 1 {
                ep_ref = ep_g;
            } else {
                for idx in 0..ep_ref.len() {
                    assert_eq!(ep_ref[idx].to_bits(), ep_g[idx].to_bits(), "Snake EP G=1 != G={g}");
                }
            }
        }
        nv.drv.destroy_stream(stream);
        eprintln!(
            "[B6b ShardedBlockEngine PASS] PRO6000={} MiB (headroom={} MiB), H200={} MiB (headroom={} MiB), 0-ULP G=1==G=2==G=4==G=8 across T_8 TP + Snake EP + Vocab-Parallel!",
            pro6000.total_mib_per_gpu, pro6000.headroom_mib(), h200.total_mib_per_gpu, h200.headroom_mib()
        );
    }
}
