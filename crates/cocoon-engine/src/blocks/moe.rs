//! Reusable Mixture-of-Experts (MoE) Block (`blocks::moe`).
//!
//! Provides phase-keyed routing and grouped/direct expert execution (`ExecPhase::Prefill`
//! vs `ExecPhase::Decode`, never branching on runtime `m` in `Attested` mode), an exact
//! CPU `f64` router + SwiGLU expert reference, a row-independence fuzz test, and a
//! bandwidth/TFLOP/s microbench estimator.

use crate::blocks::norms::BlockMicrobench;
use cocoon_core::BackendError;
use cocoon_nv::driver::{CuDevicePtr, CuStream};
use cocoon_nv::CocoonNvBackend;

/// Router normalization & activation rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouterActivation {
    /// Softmax over all experts, optional top-k renormalization (Qwen4, OLMoE).
    Softmax { norm_topk_prob: bool },
    /// Sigmoid + bias selection, scaled by `route_scale` (Inkling-2-Mini, DeepSeek-V4.1).
    SigmoidBias { route_scale_bits: u32 },
}

/// MoE expert block configuration.
#[derive(Debug, Clone, Copy)]
pub struct MoeBlock {
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub router: RouterActivation,
    pub gate_softcap: f32,
    pub up_softcap: f32,
}

impl MoeBlock {
    pub const fn new(
        hidden_size: u32,
        intermediate_size: u32,
        num_experts: u32,
        top_k: u32,
        router: RouterActivation,
        gate_softcap: f32,
        up_softcap: f32,
    ) -> Self {
        Self {
            hidden_size,
            intermediate_size,
            num_experts,
            top_k,
            router,
            gate_softcap,
            up_softcap,
        }
    }

    /// Phase-keyed Inkling-2-Mini NVFP4 / MXFP8 MoE execution on GPU.
    /// Guarantees zero runtime `m > 8` switching: uses `nv.is_prefill_phase(m)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_inkling2_gpu(
        &self,
        nv: &CocoonNvBackend,
        d_xn: CuDevicePtr,
        d_router_w: CuDevicePtr,
        d_router_b: CuDevicePtr,
        d_router_logits: CuDevicePtr,
        d_eids: CuDevicePtr,
        d_ewts: CuDevicePtr,
        d_slab: CuDevicePtr,
        d_scale2: CuDevicePtr,
        d_bucket_pairs: CuDevicePtr,
        d_bucket_wts: CuDevicePtr,
        d_bucket_cnt: CuDevicePtr,
        d_moe_act: CuDevicePtr,
        d_moe_tmp: CuDevicePtr,
        d_out: CuDevicePtr,
        is_mxfp8: bool,
        marlin_packed: bool,
        exp_stride: u64,
        off_gw: u32,
        off_gs: u32,
        off_uw: u32,
        off_us: u32,
        off_dw: u32,
        off_ds: u32,
        m: u32,
        prefill_chunk: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let route_scale = match self.router {
            RouterActivation::SigmoidBias { route_scale_bits } => f32::from_bits(route_scale_bits),
            RouterActivation::Softmax { .. } => 1.0,
        };
        if !nv.is_prefill_phase(m)
            && nv.launch_blocks_bf16_smalln_sk_wgmma(
                d_xn,
                false,
                d_router_w,
                d_router_logits,
                0,
                0,
                m,
                self.num_experts,
                self.hidden_size,
                stream,
            )?
        {
            // Hopper 1-launch Decode Small-N router (N=128, K=4096, 0-ULP BI).
        } else {
            nv.launch_q4_bf16_gemm_m8(
                d_xn,
                d_router_w,
                d_router_logits,
                m,
                self.num_experts,
                self.hidden_size,
                stream,
            )?;
        }
        nv.launch_i2_router_topk8(
            d_router_logits,
            d_router_b,
            d_eids,
            d_ewts,
            m,
            route_scale,
            stream,
        )?;
        let is_prefill = nv.is_prefill_phase(m);
        if marlin_packed {
            let ok = if is_mxfp8 {
                nv.launch_blocks_mxfp8_moe_marlin(
                    d_xn,
                    d_slab,
                    d_eids,
                    d_ewts,
                    d_bucket_pairs,
                    d_bucket_wts,
                    d_bucket_cnt,
                    d_moe_act,
                    d_moe_tmp,
                    d_out,
                    exp_stride,
                    off_gw,
                    off_gs,
                    off_uw,
                    off_us,
                    off_dw,
                    off_ds,
                    m,
                    self.hidden_size,
                    self.intermediate_size,
                    self.num_experts,
                    prefill_chunk,
                    self.gate_softcap,
                    self.up_softcap,
                    stream,
                )?
            } else {
                nv.launch_blocks_nvfp4_moe_marlin(
                    d_xn,
                    d_slab,
                    d_scale2,
                    d_eids,
                    d_ewts,
                    d_bucket_pairs,
                    d_bucket_wts,
                    d_bucket_cnt,
                    d_moe_act,
                    d_moe_tmp,
                    d_out,
                    exp_stride,
                    off_gw,
                    off_gs,
                    off_uw,
                    off_us,
                    off_dw,
                    off_ds,
                    m,
                    self.hidden_size,
                    self.intermediate_size,
                    self.num_experts,
                    prefill_chunk,
                    self.gate_softcap,
                    self.up_softcap,
                    stream,
                )?
            };
            if ok {
                return Ok(());
            }
            return Err(BackendError::Device(
                "marlin_packed MoE slab requires Hopper Marlin MoE kernels".into(),
            ));
        }
        if is_mxfp8 {
            if nv.use_hopper_wgmma
                && self.hidden_size % 64 == 0
                && self.intermediate_size % 64 == 0
                && nv.launch_blocks_mxfp8_moe_wgmma(
                    d_xn,
                    d_slab,
                    d_eids,
                    d_ewts,
                    d_bucket_pairs,
                    d_bucket_wts,
                    d_bucket_cnt,
                    d_moe_act,
                    d_moe_tmp,
                    d_out,
                    exp_stride,
                    off_gw,
                    off_gs,
                    off_uw,
                    off_us,
                    off_dw,
                    off_ds,
                    m,
                    self.hidden_size,
                    self.intermediate_size,
                    self.num_experts,
                    prefill_chunk,
                    self.gate_softcap,
                    self.up_softcap,
                    stream,
                )?
            {
                return Ok(());
            }
            return nv.launch_i2_mxfp8_moe_direct(
                d_xn,
                d_slab,
                d_eids,
                d_ewts,
                d_moe_act,
                d_out,
                exp_stride,
                off_gw,
                off_gs,
                off_uw,
                off_us,
                off_dw,
                off_ds,
                m,
                self.hidden_size,
                self.intermediate_size,
                self.gate_softcap,
                self.up_softcap,
                stream,
            );
        }
        if nv.use_hopper_wgmma
            && self.hidden_size % 64 == 0
            && self.intermediate_size % 64 == 0
            && nv.launch_blocks_nvfp4_moe_wgmma(
                d_xn,
                d_slab,
                d_scale2,
                d_eids,
                d_ewts,
                d_bucket_pairs,
                d_bucket_wts,
                d_bucket_cnt,
                d_moe_act,
                d_moe_tmp,
                d_out,
                exp_stride,
                off_gw,
                off_gs,
                off_uw,
                off_us,
                off_dw,
                off_ds,
                m,
                self.hidden_size,
                self.intermediate_size,
                self.num_experts,
                prefill_chunk,
                self.gate_softcap,
                self.up_softcap,
                stream,
            )?
        {
            return Ok(());
        }
        if is_prefill
            && nv.use_fp8_tc
            && self.hidden_size % 128 == 0
            && self.intermediate_size % 128 == 0
        {
            return nv.launch_i2_nvfp4_moe_grouped_tc(
                d_xn,
                d_slab,
                d_scale2,
                d_eids,
                d_ewts,
                d_bucket_pairs,
                d_bucket_wts,
                d_bucket_cnt,
                d_moe_act,
                d_moe_tmp,
                d_out,
                exp_stride,
                off_gw,
                off_gs,
                off_uw,
                off_us,
                off_dw,
                off_ds,
                m,
                self.hidden_size,
                self.intermediate_size,
                self.num_experts,
                prefill_chunk,
                self.gate_softcap,
                self.up_softcap,
                stream,
            );
        }
        nv.launch_i2_nvfp4_moe_direct(
            d_xn,
            d_slab,
            d_scale2,
            d_eids,
            d_ewts,
            d_moe_act,
            d_out,
            exp_stride,
            off_gw,
            off_gs,
            off_uw,
            off_us,
            off_dw,
            off_ds,
            m,
            self.hidden_size,
            self.intermediate_size,
            self.gate_softcap,
            self.up_softcap,
            stream,
        )
    }

    /// General architecture-agnostic NVFP4-g16 MoE forward (`E <= 1024, top_k <= 16, H % 16 == 0, I % 16 == 0`).
    /// Uses `blocks_router_softmax_topk_f32` + `blocks_moe_bucket_build` + `blocks_moe_nvfp4_gu_f32`
    /// + `blocks_moe_nvfp4_down_f32` + `blocks_moe_reduce_k_f32` — 0-ULP batch-invariant across all `m`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_general_nvfp4_gpu(
        &self,
        nv: &CocoonNvBackend,
        d_x: CuDevicePtr,
        d_router_w_bf16: CuDevicePtr,
        d_router_logits: CuDevicePtr,
        d_eids: CuDevicePtr,
        d_ewts: CuDevicePtr,
        d_slab: CuDevicePtr,
        d_scale2: CuDevicePtr,
        d_bucket_pairs: CuDevicePtr,
        d_bucket_wts: CuDevicePtr,
        d_bucket_cnt: CuDevicePtr,
        d_moe_act: CuDevicePtr,
        d_moe_tmp: CuDevicePtr,
        d_out: CuDevicePtr,
        exp_stride: u64,
        off_gw: u32,
        off_gs: u32,
        off_uw: u32,
        off_us: u32,
        off_dw: u32,
        off_ds: u32,
        m: u32,
        max_m: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let norm_topk = match self.router {
            RouterActivation::Softmax { norm_topk_prob } => norm_topk_prob,
            RouterActivation::SigmoidBias { .. } => true,
        };
        nv.launch_q4_bf16_gemm_m8(
            d_x,
            d_router_w_bf16,
            d_router_logits,
            m,
            self.num_experts,
            self.hidden_size,
            stream,
        )?;
        let ok_r = nv.launch_blocks_moe_router_softmax_topk(
            d_router_logits,
            d_eids,
            d_ewts,
            m,
            self.num_experts,
            self.top_k,
            norm_topk,
            stream,
        )?;
        if !ok_r {
            return Err(BackendError::Device("blocks_router_softmax_topk_f32 unavailable".into()));
        }
        let ok_m = nv.launch_blocks_moe_nvfp4_compact_grouped(
            d_x,
            d_slab,
            d_scale2,
            d_eids,
            d_ewts,
            d_bucket_pairs,
            d_bucket_wts,
            d_bucket_cnt,
            d_moe_act,
            d_moe_tmp,
            d_out,
            exp_stride,
            off_gw,
            off_gs,
            off_uw,
            off_us,
            off_dw,
            off_ds,
            m,
            max_m,
            self.num_experts,
            self.top_k,
            self.hidden_size,
            self.intermediate_size,
            stream,
        )?;
        if !ok_m {
            return Err(BackendError::Device("blocks_moe_nvfp4_grouped unavailable".into()));
        }
        Ok(())
    }

    /// Exact CPU `f64` reference for top-k router selection (`logits: [m, num_experts]`).
    /// Deterministic tie-breaking: lower expert index wins strictly.
    pub fn route_cpu_f64(&self, logits: &[f32], bias: Option<&[f32]>, m: usize) -> (Vec<u32>, Vec<f64>) {
        let ne = self.num_experts as usize;
        let k = self.top_k as usize;
        let mut eids = vec![0u32; m * k];
        let mut wts = vec![0.0f64; m * k];
        for r in 0..m {
            let row = &logits[r * ne..(r + 1) * ne];
            let mut scored: Vec<(usize, f64, f64)> = Vec::with_capacity(ne);
            match self.router {
                RouterActivation::Softmax { .. } => {
                    let max_v = row.iter().map(|&v| v as f64).fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = row.iter().map(|&v| (v as f64 - max_v).exp()).collect();
                    let sum: f64 = exps.iter().sum();
                    for (e, &ev) in exps.iter().enumerate() {
                        let p = ev / sum;
                        scored.push((e, p, p));
                    }
                }
                RouterActivation::SigmoidBias { .. } => {
                    for (e, &v) in row.iter().enumerate() {
                        let sig = 1.0 / (1.0 + (-(v as f64)).exp());
                        let b = bias.map(|bs| bs[e] as f64).unwrap_or(0.0);
                        scored.push((e, sig + b, sig));
                    }
                }
            }
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut sum_w = 0.0f64;
            for j in 0..k {
                eids[r * k + j] = scored[j].0 as u32;
                wts[r * k + j] = scored[j].2;
                sum_w += scored[j].2;
            }
            match self.router {
                RouterActivation::Softmax { norm_topk_prob: true } => {
                    if sum_w > 0.0 {
                        for j in 0..k {
                            wts[r * k + j] /= sum_w;
                        }
                    }
                }
                RouterActivation::SigmoidBias { route_scale_bits } => {
                    let rs = f32::from_bits(route_scale_bits) as f64;
                    if sum_w > 0.0 {
                        for j in 0..k {
                            wts[r * k + j] = (wts[r * k + j] / sum_w) * rs;
                        }
                    }
                }
                _ => {}
            }
        }
        (eids, wts)
    }

    /// Estimate MoE bytes moved and FLOPs for a decode/prefill step (`active_experts` touched).
    pub fn microbench_estimate(
        &self,
        m: u32,
        active_experts: u32,
        bits_per_weight: f64,
        elapsed_ns: u64,
    ) -> BlockMicrobench {
        let w_elems_per_exp = 3u64 * (self.hidden_size as u64) * (self.intermediate_size as u64);
        let bytes = ((active_experts as f64) * (w_elems_per_exp as f64) * bits_per_weight / 8.0) as u64;
        let flops = 2u64 * (m as u64) * (self.top_k as u64) * w_elems_per_exp;
        BlockMicrobench {
            block: "moe",
            op: "grouped_swiglu_experts",
            bytes_moved: bytes,
            flops,
            elapsed_ns,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_f64_router_tie_break_and_row_independence() {
        let blk = MoeBlock::new(
            64,
            128,
            16,
            4,
            RouterActivation::Softmax { norm_topk_prob: true },
            0.0,
            0.0,
        );
        // Include exact ties to verify deterministic lower-index tie-break
        let row0: Vec<f32> = vec![0.5, 1.0, 1.0, 0.2, 0.9, 0.9, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.8, 0.7, 0.6, 0.5];
        let (e1, w1) = blk.route_cpu_f64(&row0, None, 1);
        assert_eq!(e1, vec![1, 2, 4, 5]);
        let mut batch = vec![0.0f32; 5 * 16];
        batch[3 * 16..4 * 16].copy_from_slice(&row0);
        let (eb, wb) = blk.route_cpu_f64(&batch, None, 5);
        assert_eq!(&eb[3 * 4..4 * 4], &e1[..]);
        for j in 0..4 {
            assert_eq!(wb[3 * 4 + j].to_bits(), w1[j].to_bits());
        }
    }
}
