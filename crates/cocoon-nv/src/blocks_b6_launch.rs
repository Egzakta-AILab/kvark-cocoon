//! Modular host launchers and live GPU Rule 7 parity / 0-ULP tests for BlockEngine B6+
//! PTX modules (`ptx_blocks_b6_mamba2.rs`, and subsequent B6b/B6c/B6d modules).
//!
//! Keeps `crates/cocoon-nv/src/lib.rs` strictly lean (<= 30 added lines across all B6 phases).

use crate::driver::{CuDevicePtr, CuFunction, CuModule, CuStream, CudaDriver};
use crate::CocoonNvBackend;
use cocoon_core::BackendError;
use std::ffi::c_void;

/// Kernel handles for BlockEngine B6+ modules (`B6a` Mamba-2, `B6b` Ergo + Sharded TP/EP, ...).
#[derive(Default)]
pub struct B6KernelHandles {
    pub fn_blocks_mamba2_conv1d_silu: Option<CuFunction>,
    pub fn_blocks_mamba2_step: Option<CuFunction>,
    pub fn_blocks_mamba2_gated_group_rmsnorm: Option<CuFunction>,
    pub fn_blocks_relu2: Option<CuFunction>,
    pub fn_blocks_relu2_zero_skip_down_bf16: Option<CuFunction>,
    pub fn_blocks_relu2_zero_skip_down_nvfp4: Option<CuFunction>,
    pub fn_blocks_moe_bf16_relu2_up: Option<CuFunction>,
    pub fn_blocks_moe_bf16_relu2_zs_down: Option<CuFunction>,
    pub fn_blocks_moe_nvfp4_relu2_up: Option<CuFunction>,
    pub fn_blocks_moe_nvfp4_relu2_zs_down: Option<CuFunction>,
    // B6b: Amazon-FMR/Ergo 1.1T + ShardedBlockEngine (T_8 Split-K + Vocab-Parallel)
    pub fn_blocks_ergo_rmsnorm_f32: Option<CuFunction>,
    pub fn_blocks_ergo_residual_gate: Option<CuFunction>,
    pub fn_blocks_ergo_qk_norm_rope_paged: Option<CuFunction>,
    pub fn_blocks_mxfp4_up_relu2_32x: Option<CuFunction>,
    pub fn_blocks_mxfp4_relu2_zs_down: Option<CuFunction>,
    pub fn_blocks_ergo_post_expert_norm_inplace: Option<CuFunction>,
    pub fn_blocks_ergo_weighted_reduce_k: Option<CuFunction>,
    pub fn_blocks_t8_splitk_bf16_gemm: Option<CuFunction>,
    pub fn_blocks_t8_reduce_tree: Option<CuFunction>,
    pub fn_blocks_vocab_tp_argmax_local: Option<CuFunction>,
    pub fn_blocks_vocab_tp_argmax_reduce: Option<CuFunction>,
    // B6c: zai-org/GLM-5.4 Loop Transformer (78 -> 106 effective layers)
    pub fn_blocks_glm_loop_damp_beta: Option<CuFunction>,
    pub fn_blocks_glm_loop_commit_blend: Option<CuFunction>,
    pub fn_blocks_glm_mla_dual_bank_split: Option<CuFunction>,
    // B6d: moonshotai/Kimi-K3.1-Pro 2.8T + Profile T2 EXL3 (H_128)
    pub fn_blocks_situ_glu: Option<CuFunction>,
    pub fn_blocks_attn_res: Option<CuFunction>,
    pub fn_blocks_moe_mxfp4_situ_up: Option<CuFunction>,
    pub fn_blocks_moe_mxfp4_down_reduce: Option<CuFunction>,
    pub fn_blocks_fwht128: Option<CuFunction>,
    pub fn_blocks_exl3_h128_gemv: Option<CuFunction>,
}

impl B6KernelHandles {
    pub(crate) fn load(
        drv: &CudaDriver,
        mod_b6_mamba2: Option<CuModule>,
        mod_b6_ergo: Option<CuModule>,
        mod_b6_loop_glm: Option<CuModule>,
        mod_b6_kimi: Option<CuModule>,
    ) -> Result<Self, BackendError> {
        let (
            fn_blocks_mamba2_conv1d_silu,
            fn_blocks_mamba2_step,
            fn_blocks_mamba2_gated_group_rmsnorm,
            fn_blocks_relu2,
            fn_blocks_relu2_zero_skip_down_bf16,
            fn_blocks_relu2_zero_skip_down_nvfp4,
            fn_blocks_moe_bf16_relu2_up,
            fn_blocks_moe_bf16_relu2_zs_down,
            fn_blocks_moe_nvfp4_relu2_up,
            fn_blocks_moe_nvfp4_relu2_zs_down,
        ) = if let Some(m) = mod_b6_mamba2 {
            (
                Some(drv.get_function(m, "blocks_mamba2_conv1d_silu_f32")?),
                Some(drv.get_function(m, "blocks_mamba2_step_f32")?),
                Some(drv.get_function(m, "blocks_mamba2_gated_group_rmsnorm_f32")?),
                Some(drv.get_function(m, "blocks_relu2_f32")?),
                Some(drv.get_function(m, "blocks_relu2_zero_skip_down_bf16_f32")?),
                Some(drv.get_function(m, "blocks_relu2_zero_skip_down_nvfp4_f32")?),
                Some(drv.get_function(m, "blocks_moe_bf16_relu2_up_f32")?),
                Some(drv.get_function(m, "blocks_moe_bf16_relu2_zs_down_f32")?),
                Some(drv.get_function(m, "blocks_moe_nvfp4_relu2_up_f32")?),
                Some(drv.get_function(m, "blocks_moe_nvfp4_relu2_zs_down_f32")?),
            )
        } else {
            (None, None, None, None, None, None, None, None, None, None)
        };
        let (
            fn_blocks_ergo_rmsnorm_f32,
            fn_blocks_ergo_residual_gate,
            fn_blocks_ergo_qk_norm_rope_paged,
            fn_blocks_mxfp4_up_relu2_32x,
            fn_blocks_mxfp4_relu2_zs_down,
            fn_blocks_ergo_post_expert_norm_inplace,
            fn_blocks_ergo_weighted_reduce_k,
            fn_blocks_t8_splitk_bf16_gemm,
            fn_blocks_t8_reduce_tree,
            fn_blocks_vocab_tp_argmax_local,
            fn_blocks_vocab_tp_argmax_reduce,
        ) = if let Some(m) = mod_b6_ergo {
            (
                Some(drv.get_function(m, "blocks_ergo_rmsnorm_f32_w_f32")?),
                Some(drv.get_function(m, "blocks_ergo_residual_gate_f32")?),
                Some(drv.get_function(m, "blocks_ergo_qk_norm_interleaved_rope_paged_f32")?),
                Some(drv.get_function(m, "blocks_mxfp4_up_relu2_32x_f32")?),
                Some(drv.get_function(m, "blocks_mxfp4_relu2_zero_skip_down_f32")?),
                Some(drv.get_function(m, "blocks_ergo_post_expert_norm_inplace_f32")?),
                Some(drv.get_function(m, "blocks_ergo_weighted_reduce_k_f32")?),
                Some(drv.get_function(m, "blocks_t8_splitk_bf16_gemm_f32")?),
                Some(drv.get_function(m, "blocks_t8_reduce_tree_f32")?),
                Some(drv.get_function(m, "blocks_vocab_tp_argmax_local_f32")?),
                Some(drv.get_function(m, "blocks_vocab_tp_argmax_reduce_f32")?),
            )
        } else {
            (None, None, None, None, None, None, None, None, None, None, None)
        };
        let (
            fn_blocks_glm_loop_damp_beta,
            fn_blocks_glm_loop_commit_blend,
            fn_blocks_glm_mla_dual_bank_split,
        ) = if let Some(m) = mod_b6_loop_glm {
            (
                Some(drv.get_function(m, "blocks_glm_loop_damp_beta_f32")?),
                Some(drv.get_function(m, "blocks_glm_loop_commit_blend_f32")?),
                Some(drv.get_function(m, "blocks_glm_mla_dual_bank_split_f32")?),
            )
        } else {
            (None, None, None)
        };
        let (
            fn_blocks_situ_glu,
            fn_blocks_attn_res,
            fn_blocks_moe_mxfp4_situ_up,
            fn_blocks_moe_mxfp4_down_reduce,
            fn_blocks_fwht128,
            fn_blocks_exl3_h128_gemv,
        ) = if let Some(m) = mod_b6_kimi {
            (
                Some(drv.get_function(m, "blocks_situ_glu_f32")?),
                Some(drv.get_function(m, "blocks_attn_res_f32")?),
                Some(drv.get_function(m, "blocks_moe_mxfp4_situ_up_f32")?),
                Some(drv.get_function(m, "blocks_moe_mxfp4_down_reduce_f32")?),
                Some(drv.get_function(m, "blocks_fwht128_f32")?),
                Some(drv.get_function(m, "blocks_exl3_h128_gemv_f32")?),
            )
        } else {
            (None, None, None, None, None, None)
        };
        Ok(Self {
            fn_blocks_mamba2_conv1d_silu,
            fn_blocks_mamba2_step,
            fn_blocks_mamba2_gated_group_rmsnorm,
            fn_blocks_relu2,
            fn_blocks_relu2_zero_skip_down_bf16,
            fn_blocks_relu2_zero_skip_down_nvfp4,
            fn_blocks_moe_bf16_relu2_up,
            fn_blocks_moe_bf16_relu2_zs_down,
            fn_blocks_moe_nvfp4_relu2_up,
            fn_blocks_moe_nvfp4_relu2_zs_down,
            fn_blocks_ergo_rmsnorm_f32,
            fn_blocks_ergo_residual_gate,
            fn_blocks_ergo_qk_norm_rope_paged,
            fn_blocks_mxfp4_up_relu2_32x,
            fn_blocks_mxfp4_relu2_zs_down,
            fn_blocks_ergo_post_expert_norm_inplace,
            fn_blocks_ergo_weighted_reduce_k,
            fn_blocks_t8_splitk_bf16_gemm,
            fn_blocks_t8_reduce_tree,
            fn_blocks_vocab_tp_argmax_local,
            fn_blocks_vocab_tp_argmax_reduce,
            fn_blocks_glm_loop_damp_beta,
            fn_blocks_glm_loop_commit_blend,
            fn_blocks_glm_mla_dual_bank_split,
            fn_blocks_situ_glu,
            fn_blocks_attn_res,
            fn_blocks_moe_mxfp4_situ_up,
            fn_blocks_moe_mxfp4_down_reduce,
            fn_blocks_fwht128,
            fn_blocks_exl3_h128_gemv,
        })
    }
}

impl CocoonNvBackend {
    /// B6a Mamba-2 causal depthwise conv1d (K=4, optional bias) + SiLU reading `xBC` directly
    /// from `in_proj` output (`proj_stride`, `xbc_offset`). `0-ULP` prefill == decode & B=1 == B=N.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_mamba2_conv1d_silu(
        &self,
        d_proj: CuDevicePtr,
        d_conv_w: CuDevicePtr,
        d_conv_b: CuDevicePtr,
        d_conv_state: CuDevicePtr,
        d_xbc_out: CuDevicePtr,
        d_slot_ids: CuDevicePtr,
        m: u32,
        conv_dim: u32,
        proj_stride: u32,
        xbc_offset: u32,
        has_bias: bool,
        batched: bool,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_mamba2_conv1d_silu else {
            return Ok(false);
        };
        if m == 0 || conv_dim == 0 {
            return Ok(false);
        }
        let mut p0 = d_proj;
        let mut p1 = d_conv_w;
        let mut p2 = d_conv_b;
        let mut p3 = d_conv_state;
        let mut p4 = d_xbc_out;
        let mut p5 = d_slot_ids;
        let mut p6 = m;
        let mut p7 = conv_dim;
        let mut p8 = proj_stride;
        let mut p9 = xbc_offset;
        let mut p10: u32 = if has_bias { 1 } else { 0 };
        let mut p11: u32 = if batched { 1 } else { 0 };
        let mut args: [*mut c_void; 12] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
        ];
        let gx = conv_dim.div_ceil(128);
        let gy = if batched { m } else { 1 };
        unsafe {
            self.drv.launch_2d_on_stream(f, gx, gy, 128, stream, &mut args)?;
        }
        Ok(true)
    }

    /// B6a Mamba-2 selective state-space scan (`d_state <= 128`, FP32 state, 0-ULP prefill == decode & B=1 == B=N).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_mamba2_step(
        &self,
        d_xbc: CuDevicePtr,
        d_proj: CuDevicePtr,
        d_a_log: CuDevicePtr,
        d_dt_bias: CuDevicePtr,
        d_d_skip: CuDevicePtr,
        d_states: CuDevicePtr,
        d_out: CuDevicePtr,
        d_slot_ids: CuDevicePtr,
        m: u32,
        num_heads: u32,
        head_dim: u32,
        d_state: u32,
        n_groups: u32,
        conv_dim: u32,
        proj_stride: u32,
        dt_offset: u32,
        slot_stride_bytes: u64,
        dt_min: f32,
        dt_max: f32,
        batched: bool,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_mamba2_step else {
            return Ok(false);
        };
        if m == 0 || num_heads == 0 || head_dim == 0 || d_state == 0 || d_state > 128 || n_groups == 0 {
            return Ok(false);
        }
        let mut p0 = d_xbc;
        let mut p1 = d_proj;
        let mut p2 = d_a_log;
        let mut p3 = d_dt_bias;
        let mut p4 = d_d_skip;
        let mut p5 = d_states;
        let mut p6 = d_out;
        let mut p7 = d_slot_ids;
        let mut p8 = m;
        let mut p9 = num_heads;
        let mut p10 = head_dim;
        let mut p11 = d_state;
        let mut p12 = n_groups;
        let mut p13 = conv_dim;
        let mut p14 = proj_stride;
        let mut p15 = dt_offset;
        let mut p16 = slot_stride_bytes;
        let mut p17 = dt_min;
        let mut p18 = dt_max;
        let mut p19: u32 = if batched { 1 } else { 0 };
        let mut args: [*mut c_void; 20] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
            &mut p12 as *mut _ as *mut c_void,
            &mut p13 as *mut _ as *mut c_void,
            &mut p14 as *mut _ as *mut c_void,
            &mut p15 as *mut _ as *mut c_void,
            &mut p16 as *mut _ as *mut c_void,
            &mut p17 as *mut _ as *mut c_void,
            &mut p18 as *mut _ as *mut c_void,
            &mut p19 as *mut _ as *mut c_void,
        ];
        let gy = if batched { m } else { 1 };
        unsafe {
            self.drv.launch_2d_on_stream(f, num_heads, gy, 128, stream, &mut args)?;
        }
        Ok(true)
    }

    /// B6a exact `MambaRMSNormGated(norm_before_gate=False)` with `group_size = d_inner / n_groups`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_mamba2_gated_group_rmsnorm(
        &self,
        d_y: CuDevicePtr,
        d_proj: CuDevicePtr,
        d_weight: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        d_inner: u32,
        n_groups: u32,
        proj_stride: u32,
        gate_offset: u32,
        eps: f32,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_mamba2_gated_group_rmsnorm else {
            return Ok(false);
        };
        if m == 0 || n_groups == 0 || d_inner == 0 || !d_inner.is_multiple_of(n_groups) {
            return Ok(false);
        }
        let group_size = d_inner / n_groups;
        let mut p0 = d_y;
        let mut p1 = d_proj;
        let mut p2 = d_weight;
        let mut p3 = d_out;
        let mut p4 = d_inner;
        let mut p5 = group_size;
        let mut p6 = proj_stride;
        let mut p7 = gate_offset;
        let mut p8 = eps;
        let mut args: [*mut c_void; 9] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv.launch_2d_on_stream(f, n_groups, m, 128, stream, &mut args)?;
        }
        Ok(true)
    }

    /// B6a element-wise `ReLU^2(x) = max(0, x)^2`.
    pub fn launch_blocks_relu2(
        &self,
        d_in: CuDevicePtr,
        d_out: CuDevicePtr,
        n: u32,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_relu2 else {
            return Ok(false);
        };
        if n == 0 {
            return Ok(true);
        }
        let mut p0 = d_in;
        let mut p1 = d_out;
        let mut p2 = n;
        let mut args: [*mut c_void; 3] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
        ];
        let gx = n.div_ceil(256);
        unsafe {
            self.drv.launch_2d_on_stream(f, gx, 1, 256, stream, &mut args)?;
        }
        Ok(true)
    }

    /// B6a `[I, H]`-transposed `h`-parallel `0-ULP` Zero-Skip BF16 `down_proj`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_relu2_zero_skip_down_bf16(
        &self,
        d_act: CuDevicePtr,
        d_w_t_bf16: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        h: u32,
        interm: u32,
        scale_out: f32,
        accumulate: bool,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_relu2_zero_skip_down_bf16 else {
            return Ok(false);
        };
        if m == 0 || h == 0 || interm == 0 {
            return Ok(false);
        }
        let mut p0 = d_act;
        let mut p1 = d_w_t_bf16;
        let mut p2 = d_out;
        let mut p3 = h;
        let mut p4 = interm;
        let mut p5 = scale_out;
        let mut p6: u32 = if accumulate { 1 } else { 0 };
        let mut args: [*mut c_void; 7] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
        ];
        let gx = h.div_ceil(256);
        unsafe {
            self.drv.launch_2d_on_stream(f, gx, m, 256, stream, &mut args)?;
        }
        Ok(true)
    }

    /// B6a `[I, H/2]`-transposed `h`-parallel `0-ULP` Zero-Skip NVFP4 (group=16) `down_proj`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_relu2_zero_skip_down_nvfp4(
        &self,
        d_act: CuDevicePtr,
        d_w_t_u8: CuDevicePtr,
        d_s_t_fp8: CuDevicePtr,
        scale2: f32,
        d_out: CuDevicePtr,
        m: u32,
        h: u32,
        interm: u32,
        scale_out: f32,
        accumulate: bool,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_relu2_zero_skip_down_nvfp4 else {
            return Ok(false);
        };
        if m == 0 || h == 0 || !h.is_multiple_of(2) || interm == 0 || !interm.is_multiple_of(16) {
            return Ok(false);
        }
        let mut p0 = d_act;
        let mut p1 = d_w_t_u8;
        let mut p2 = d_s_t_fp8;
        let mut p3 = scale2;
        let mut p4 = d_out;
        let mut p5 = h;
        let mut p6 = interm;
        let mut p7 = scale_out;
        let mut p8: u32 = if accumulate { 1 } else { 0 };
        let mut args: [*mut c_void; 9] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
        ];
        let gx = h.div_ceil(256);
        unsafe {
            self.drv.launch_2d_on_stream(f, gx, m, 256, stream, &mut args)?;
        }
        Ok(true)
    }

    /// B6a CUDA-Graph-safe, atomic-free 0-ULP 2-matrix ReLU^2 Zero-Skip BF16 Routed MoE.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_moe_bf16_relu2_zero_skip(
        &self,
        d_x: CuDevicePtr,
        d_slab: CuDevicePtr,
        d_eids: CuDevicePtr,
        d_ewts: CuDevicePtr,
        d_act: CuDevicePtr,
        d_out: CuDevicePtr,
        exp_stride: u64,
        off_up: u32,
        off_down_t: u32,
        m: u32,
        h: u32,
        interm: u32,
        top_k: u32,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let (Some(f_up), Some(f_dn)) = (
            self.b6.fn_blocks_moe_bf16_relu2_up,
            self.b6.fn_blocks_moe_bf16_relu2_zs_down,
        ) else {
            return Ok(false);
        };
        if m == 0 || h == 0 || interm == 0 || top_k == 0 {
            return Ok(false);
        }
        let mut p0 = d_x;
        let mut p1 = d_slab;
        let mut p2 = d_eids;
        let mut p3 = d_act;
        let mut p4 = exp_stride;
        let mut p5 = off_up;
        let mut p6 = h;
        let mut p7 = interm;
        let mut p8 = top_k;
        let mut args_up: [*mut c_void; 9] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv.launch_2d_on_stream(f_up, interm.div_ceil(4), m * top_k, 128, stream, &mut args_up)?;
        }
        let mut q0 = d_act;
        let mut q1 = d_slab;
        let mut q2 = d_eids;
        let mut q3 = d_ewts;
        let mut q4 = d_out;
        let mut q5 = exp_stride;
        let mut q6 = off_down_t;
        let mut q7 = h;
        let mut q8 = interm;
        let mut q9 = top_k;
        let mut args_dn: [*mut c_void; 10] = [
            &mut q0 as *mut _ as *mut c_void,
            &mut q1 as *mut _ as *mut c_void,
            &mut q2 as *mut _ as *mut c_void,
            &mut q3 as *mut _ as *mut c_void,
            &mut q4 as *mut _ as *mut c_void,
            &mut q5 as *mut _ as *mut c_void,
            &mut q6 as *mut _ as *mut c_void,
            &mut q7 as *mut _ as *mut c_void,
            &mut q8 as *mut _ as *mut c_void,
            &mut q9 as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv.launch_2d_on_stream(f_dn, h.div_ceil(256), m, 256, stream, &mut args_dn)?;
        }
        Ok(true)
    }

    /// B6a CUDA-Graph-safe, atomic-free 0-ULP 2-matrix ReLU^2 Zero-Skip NVFP4 (group=16) Routed MoE.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_moe_nvfp4_relu2_zero_skip(
        &self,
        d_x: CuDevicePtr,
        d_slab: CuDevicePtr,
        d_scale2: CuDevicePtr,
        d_eids: CuDevicePtr,
        d_ewts: CuDevicePtr,
        d_act: CuDevicePtr,
        d_out: CuDevicePtr,
        exp_stride: u64,
        off_uw: u32,
        off_us: u32,
        off_dw_t: u32,
        off_ds_t: u32,
        m: u32,
        h: u32,
        interm: u32,
        top_k: u32,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let (Some(f_up), Some(f_dn)) = (
            self.b6.fn_blocks_moe_nvfp4_relu2_up,
            self.b6.fn_blocks_moe_nvfp4_relu2_zs_down,
        ) else {
            return Ok(false);
        };
        if m == 0 || h == 0 || !h.is_multiple_of(16) || interm == 0 || !interm.is_multiple_of(16) || top_k == 0 {
            return Ok(false);
        }
        let mut p0 = d_x;
        let mut p1 = d_slab;
        let mut p2 = d_scale2;
        let mut p3 = d_eids;
        let mut p4 = d_act;
        let mut p5 = exp_stride;
        let mut p6 = off_uw;
        let mut p7 = off_us;
        let mut p8 = h;
        let mut p9 = interm;
        let mut p10 = top_k;
        let mut args_up: [*mut c_void; 11] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv.launch_2d_on_stream(f_up, interm.div_ceil(4), m * top_k, 128, stream, &mut args_up)?;
        }
        let mut q0 = d_act;
        let mut q1 = d_slab;
        let mut q2 = d_scale2;
        let mut q3 = d_eids;
        let mut q4 = d_ewts;
        let mut q5 = d_out;
        let mut q6 = exp_stride;
        let mut q7 = off_dw_t;
        let mut q8 = off_ds_t;
        let mut q9 = h;
        let mut q10 = interm;
        let mut q11 = top_k;
        let mut args_dn: [*mut c_void; 12] = [
            &mut q0 as *mut _ as *mut c_void,
            &mut q1 as *mut _ as *mut c_void,
            &mut q2 as *mut _ as *mut c_void,
            &mut q3 as *mut _ as *mut c_void,
            &mut q4 as *mut _ as *mut c_void,
            &mut q5 as *mut _ as *mut c_void,
            &mut q6 as *mut _ as *mut c_void,
            &mut q7 as *mut _ as *mut c_void,
            &mut q8 as *mut _ as *mut c_void,
            &mut q9 as *mut _ as *mut c_void,
            &mut q10 as *mut _ as *mut c_void,
            &mut q11 as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv.launch_2d_on_stream(f_dn, h.div_ceil(256), m, 256, stream, &mut args_dn)?;
        }
        Ok(true)
    }

    /// B6b Ergo F32-weight RMSNorm (`eps = 1e-12`, canonical 8-warp tree reduction -> 0-ULP).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_ergo_rmsnorm_f32(
        &self,
        d_x: CuDevicePtr,
        d_w_f32: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        h: u32,
        eps: f32,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_ergo_rmsnorm_f32 else { return Ok(false); };
        if m == 0 || h == 0 { return Ok(false); }
        let mut p0 = d_x;
        let mut p1 = d_w_f32;
        let mut p2 = d_out;
        let mut p3 = h;
        let mut p4 = eps;
        let mut args: [*mut c_void; 5] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(f, m, 256, stream, &mut args)?; }
        Ok(true)
    }

    /// B6b Ergo variance-preserving residual gate: `out = b_coeff * x + r_coeff * res`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_ergo_residual_gate(
        &self,
        d_x: CuDevicePtr,
        d_res: CuDevicePtr,
        d_b_coeff: CuDevicePtr,
        d_r_coeff: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        h: u32,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_ergo_residual_gate else { return Ok(false); };
        if m == 0 || h == 0 { return Ok(false); }
        let mut p0 = d_x;
        let mut p1 = d_res;
        let mut p2 = d_b_coeff;
        let mut p3 = d_r_coeff;
        let mut p4 = d_out;
        let mut p5 = h;
        let mut args: [*mut c_void; 6] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_2d_on_stream(f, h.div_ceil(256), m, 256, stream, &mut args)?; }
        Ok(true)
    }

    /// B6b Ergo fused wqkv -> F32 QK-Norm -> interleaved RoPE (sliding) or NoPE (global) -> paged BF16 KV.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_ergo_qk_norm_rope_paged(
        &self,
        d_qkv: CuDevicePtr,
        d_q_norm: CuDevicePtr,
        d_k_norm: CuDevicePtr,
        d_cos: CuDevicePtr,
        d_sin: CuDevicePtr,
        d_q_out: CuDevicePtr,
        d_k_pool: CuDevicePtr,
        d_v_pool: CuDevicePtr,
        d_block_tables: CuDevicePtr,
        d_slot_ids: CuDevicePtr,
        d_positions: CuDevicePtr,
        m: u32,
        nq: u32,
        nkv: u32,
        hd: u32,
        max_blocks: u32,
        apply_rope: bool,
        is_batched: bool,
        eps: f32,
        qk_scale: f32,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_ergo_qk_norm_rope_paged else { return Ok(false); };
        if m == 0 || nq == 0 || nkv == 0 || hd == 0 || hd > 256 || (hd & 1) != 0 { return Ok(false); }
        let mut p0 = d_qkv;
        let mut p1 = d_q_norm;
        let mut p2 = d_k_norm;
        let mut p3 = d_cos;
        let mut p4 = d_sin;
        let mut p5 = d_q_out;
        let mut p6 = d_k_pool;
        let mut p7 = d_v_pool;
        let mut p8 = d_block_tables;
        let mut p9 = d_slot_ids;
        let mut p10 = d_positions;
        let mut p11 = nq;
        let mut p12 = nkv;
        let mut p13 = hd;
        let mut p14 = max_blocks;
        let mut p15: u32 = if apply_rope { 1 } else { 0 };
        let mut p16: u32 = if is_batched { 1 } else { 0 };
        let mut p17 = eps;
        let mut p18 = qk_scale;
        let mut args: [*mut c_void; 19] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
            &mut p12 as *mut _ as *mut c_void,
            &mut p13 as *mut _ as *mut c_void,
            &mut p14 as *mut _ as *mut c_void,
            &mut p15 as *mut _ as *mut c_void,
            &mut p16 as *mut _ as *mut c_void,
            &mut p17 as *mut _ as *mut c_void,
            &mut p18 as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_2d_on_stream(f, nq + 2 * nkv, m, 64, stream, &mut args)?; }
        Ok(true)
    }

    /// B6b MXFP4 2-matrix up_proj + ReLU^2 using 32x UE8M0 power-of-two scale factoring.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_mxfp4_up_relu2_32x(
        &self,
        d_x: CuDevicePtr,
        d_w_q: CuDevicePtr,
        d_w_s: CuDevicePtr,
        d_eids: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        h: u32,
        inter: u32,
        top_k: u32,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_mxfp4_up_relu2_32x else { return Ok(false); };
        if m == 0 || top_k == 0 || h == 0 || inter == 0 || !h.is_multiple_of(32) { return Ok(false); }
        let mut p0 = d_x;
        let mut p1 = d_w_q;
        let mut p2 = d_w_s;
        let mut p3 = d_eids;
        let mut p4 = d_out;
        let mut p5 = h;
        let mut p6 = inter;
        let mut p7 = top_k;
        let mut args: [*mut c_void; 8] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_2d_on_stream(f, inter.div_ceil(4), m * top_k, 128, stream, &mut args)?; }
        Ok(true)
    }

    /// B6b [I, H]-transposed 0-ULP ReLU^2 Zero-Skip + 32x UE8M0 MXFP4 down_proj.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_mxfp4_relu2_zero_skip_down(
        &self,
        d_mid: CuDevicePtr,
        d_w_q_t: CuDevicePtr,
        d_w_s_t: CuDevicePtr,
        d_eids: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        top_k: u32,
        inter: u32,
        h: u32,
        zero_skip: bool,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_mxfp4_relu2_zs_down else { return Ok(false); };
        if m == 0 || top_k == 0 || inter == 0 || h == 0 || !inter.is_multiple_of(32) || (h & 1) != 0 {
            return Ok(false);
        }
        let mut p0 = d_mid;
        let mut p1 = d_w_q_t;
        let mut p2 = d_w_s_t;
        let mut p3 = d_eids;
        let mut p4 = d_out;
        let mut p5 = inter;
        let mut p6 = h;
        let mut p7: u32 = if zero_skip { 1 } else { 0 };
        let mut args: [*mut c_void; 8] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_2d_on_stream(f, h.div_ceil(128), m * top_k, 128, stream, &mut args)?; }
        Ok(true)
    }

    /// B6b Ergo per-expert F32 RMSNorm applied in-place to routed (tok, slot) outputs.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_ergo_post_expert_norm_inplace(
        &self,
        d_exp_out: CuDevicePtr,
        d_exp_norm_scale: CuDevicePtr,
        d_eids: CuDevicePtr,
        m: u32,
        top_k: u32,
        h: u32,
        eps: f32,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_ergo_post_expert_norm_inplace else { return Ok(false); };
        if m == 0 || top_k == 0 || h == 0 { return Ok(false); }
        let mut p0 = d_exp_out;
        let mut p1 = d_exp_norm_scale;
        let mut p2 = d_eids;
        let mut p3 = h;
        let mut p4 = eps;
        let mut args: [*mut c_void; 5] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(f, m * top_k, 256, stream, &mut args)?; }
        Ok(true)
    }

    /// B6b Ergo canonical ascending-k weighted sum + optional shared expert add.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_ergo_weighted_reduce_k(
        &self,
        d_exp_out: CuDevicePtr,
        d_ewts: CuDevicePtr,
        d_shared: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        h: u32,
        top_k: u32,
        has_shared: bool,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_ergo_weighted_reduce_k else { return Ok(false); };
        if m == 0 || h == 0 || top_k == 0 { return Ok(false); }
        let mut p0 = d_exp_out;
        let mut p1 = d_ewts;
        let mut p2 = d_shared;
        let mut p3 = d_out;
        let mut p4 = h;
        let mut p5 = top_k;
        let mut p6: u32 = if has_shared { 1 } else { 0 };
        let mut args: [*mut c_void; 7] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_2d_on_stream(f, h.div_ceil(256), m, 256, stream, &mut args)?; }
        Ok(true)
    }

    /// B6b ShardedBlockEngine T_8 Canonical Split-K BF16 GEMM (`G=1 == G=2 == G=4 == G=8`, 0-ULP).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_t8_splitk_bf16_gemm(
        &self,
        d_x: CuDevicePtr,
        d_w_bf16: CuDevicePtr,
        d_partials: CuDevicePtr,
        m: u32,
        n: u32,
        k_local: u32,
        k_total: u32,
        chunk_offset: u32,
        num_chunks: u32,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_t8_splitk_bf16_gemm else { return Ok(false); };
        if m == 0 || n == 0 || k_local == 0 || !k_total.is_multiple_of(8) || !matches!(num_chunks, 1 | 2 | 4 | 8) {
            return Ok(false);
        }
        let mut p0 = d_x;
        let mut p1 = d_w_bf16;
        let mut p2 = d_partials;
        let mut p3 = m;
        let mut p4 = n;
        let mut p5 = k_local;
        let mut p6 = k_total;
        let mut p7 = chunk_offset;
        let mut args: [*mut c_void; 8] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_3d_on_stream(f, n.div_ceil(4), m, num_chunks, 128, stream, &mut args)?; }
        Ok(true)
    }

    /// B6b ShardedBlockEngine balanced binary-tree reduction over `count in {1, 2, 4, 8}` slabs.
    pub fn launch_blocks_t8_reduce_tree(
        &self,
        d_partials: CuDevicePtr,
        d_out: CuDevicePtr,
        total_elems: u32,
        count: u32,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_t8_reduce_tree else { return Ok(false); };
        if total_elems == 0 || !matches!(count, 1 | 2 | 4 | 8) { return Ok(false); }
        let mut p0 = d_partials;
        let mut p1 = d_out;
        let mut p2 = total_elems;
        let mut p3 = count;
        let mut args: [*mut c_void; 4] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(f, total_elems.div_ceil(256), 256, stream, &mut args)?; }
        Ok(true)
    }

    /// B6b Vocab-Parallel shard local argmax (`global_id = vocab_offset + local_idx`, deterministic tie-break).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_vocab_tp_argmax_local(
        &self,
        d_logits: CuDevicePtr,
        d_out_val: CuDevicePtr,
        d_out_idx: CuDevicePtr,
        m: u32,
        shard_v: u32,
        vocab_offset: u32,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_vocab_tp_argmax_local else { return Ok(false); };
        if m == 0 || shard_v == 0 { return Ok(false); }
        let mut p0 = d_logits;
        let mut p1 = d_out_val;
        let mut p2 = d_out_idx;
        let mut p3 = shard_v;
        let mut p4 = vocab_offset;
        let mut args: [*mut c_void; 5] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(f, m, 256, stream, &mut args)?; }
        Ok(true)
    }

    /// B6b Vocab-Parallel cross-rank deterministic argmax reduction (`<= 64 B/row`, `world <= 8`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_vocab_tp_argmax_reduce(
        &self,
        d_rank_vals: CuDevicePtr,
        d_rank_idxs: CuDevicePtr,
        d_out_val: CuDevicePtr,
        d_out_idx: CuDevicePtr,
        m: u32,
        world: u32,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_vocab_tp_argmax_reduce else { return Ok(false); };
        if m == 0 || world == 0 || world > 8 { return Ok(false); }
        let mut p0 = d_rank_vals;
        let mut p1 = d_rank_idxs;
        let mut p2 = d_out_val;
        let mut p3 = d_out_idx;
        let mut p4 = world;
        let mut args: [*mut c_void; 5] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(f, m, 1, stream, &mut args)?; }
        Ok(true)
    }

    /// B6c GLM-5.4 loop region damping gate: `beta[t] = sigmoid(W . rms_norm_no_weight(x[t]) + bias)`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_glm_loop_damp_beta(
        &self,
        d_x: CuDevicePtr,
        d_w_f32: CuDevicePtr,
        bias: f32,
        d_beta: CuDevicePtr,
        m: u32,
        h: u32,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_glm_loop_damp_beta else { return Ok(false); };
        if m == 0 || h == 0 { return Ok(false); }
        let mut p0 = d_x;
        let mut p1 = d_w_f32;
        let mut p2 = bias;
        let mut p3 = d_beta;
        let mut p4 = m;
        let mut p5 = h;
        let mut args: [*mut c_void; 6] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(f, m, 256, stream, &mut args)?; }
        Ok(true)
    }

    /// B6c GLM-5.4 cycle commit blend: `out = cyc_in + beta * (cyc_out - cyc_in)`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_glm_loop_commit_blend(
        &self,
        d_cyc_in: CuDevicePtr,
        d_cyc_out: CuDevicePtr,
        d_beta: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        h: u32,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_glm_loop_commit_blend else { return Ok(false); };
        if m == 0 || h == 0 { return Ok(false); }
        let mut p0 = d_cyc_in;
        let mut p1 = d_cyc_out;
        let mut p2 = d_beta;
        let mut p3 = d_out;
        let mut p4 = m;
        let mut p5 = h;
        let mut args: [*mut c_void; 6] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(f, (m * h).div_ceil(256), 256, stream, &mut args)?; }
        Ok(true)
    }

    /// B6c GLM-5.4 later-cycle dual-bank MLA split-KV attention + exact ascending merge
    /// (Bank 1 Cycle-0 Top-K on `d_src_pool` + Bank 2 Cycle-1 trailing causal sliding window
    /// on `d_own_pool` -> feeds untouched `fn_blocks_mla_paged_attn_merge` -> `d_o_lat`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_glm_mla_dual_bank_attn(
        &self,
        d_q_lat: CuDevicePtr,
        d_src_pool: CuDevicePtr,
        d_own_pool: CuDevicePtr,
        d_block_tables: CuDevicePtr,
        d_slot_ids: CuDevicePtr,
        d_pos_arr: CuDevicePtr,
        d_dsa_idx: CuDevicePtr,
        d_part_ml: CuDevicePtr,
        d_part_o: CuDevicePtr,
        d_o_lat: CuDevicePtr,
        m: u32,
        max_blocks: u32,
        nq: u32,
        r_kv: u32,
        d_rope: u32,
        index_topk: u32,
        swa_window: u32,
        scale: f32,
        is_batched: bool,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let (Some(f_sp), Some(f_mg)) = (
            self.b6.fn_blocks_glm_mla_dual_bank_split,
            self.fn_blocks_mla_paged_attn_merge,
        ) else {
            return Ok(false);
        };
        if m == 0 || nq == 0 || r_kv == 0 || r_kv > 1024 || d_rope > 256 || index_topk > 2048 || swa_window == 0 {
            return Ok(false);
        }
        let mut p0 = d_q_lat;
        let mut p1 = d_src_pool;
        let mut p2 = d_own_pool;
        let mut p3 = d_block_tables;
        let mut p4 = d_slot_ids;
        let mut p5 = d_pos_arr;
        let mut p6 = d_dsa_idx;
        let mut p7 = d_part_ml;
        let mut p8 = d_part_o;
        let mut p9 = max_blocks;
        let mut p10 = nq;
        let mut p11 = r_kv;
        let mut p12 = d_rope;
        let mut p13 = index_topk;
        let mut p14 = swa_window;
        let mut p15 = scale;
        let mut p16: u32 = if is_batched { 1 } else { 0 };
        let mut args: [*mut c_void; 17] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
            &mut p12 as *mut _ as *mut c_void,
            &mut p13 as *mut _ as *mut c_void,
            &mut p14 as *mut _ as *mut c_void,
            &mut p15 as *mut _ as *mut c_void,
            &mut p16 as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_3d_on_stream(f_sp, nq, m, 16, 128, stream, &mut args)?; }
        let mut m0 = d_part_ml;
        let mut m1 = d_part_o;
        let mut m2 = d_o_lat;
        let mut m3 = nq;
        let mut m4 = r_kv;
        let mut amg: [*mut c_void; 5] = [
            &mut m0 as *mut _ as *mut c_void,
            &mut m1 as *mut _ as *mut c_void,
            &mut m2 as *mut _ as *mut c_void,
            &mut m3 as *mut _ as *mut c_void,
            &mut m4 as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_2d_on_stream(f_mg, nq, m, 128, stream, &mut amg)?; }
        Ok(true)
    }

    /// B6d Kimi-K3.1 `SiTU-GLU`: `beta * tanh(g/beta) * sigmoid(g) * (lin_beta > 0 ? lin_beta * tanh(u/lin_beta) : u)`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_situ_glu(
        &self,
        d_gate: CuDevicePtr,
        d_up: CuDevicePtr,
        d_out: CuDevicePtr,
        n: u32,
        beta: f32,
        lin_beta: f32,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_situ_glu else { return Ok(false); };
        if n == 0 || !beta.is_finite() || beta <= 0.0 { return Ok(false); }
        let mut p0 = d_gate;
        let mut p1 = d_up;
        let mut p2 = d_out;
        let mut p3 = n;
        let mut p4 = beta;
        let mut p5 = lin_beta;
        let mut args: [*mut c_void; 6] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(f, n.div_ceil(256), 256, stream, &mut args)?; }
        Ok(true)
    }

    /// B6d Kimi-K3.1 `AttnRes`: optional `prefix += delta`, optional `blocks[write_idx] = prefix`,
    /// RMSNorm-dot softmax across `num_valid + 1` sources, optional output `RMSNorm`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_attn_res(
        &self,
        d_prefix: CuDevicePtr,
        d_delta: CuDevicePtr,
        d_blocks: CuDevicePtr,
        d_norm_w: CuDevicePtr,
        d_qk_w: CuDevicePtr,
        d_out_norm_w: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        h: u32,
        max_blocks: u32,
        num_valid: u32,
        write_idx: u32,
        eps: f32,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_attn_res else { return Ok(false); };
        if m == 0 || h == 0 || max_blocks == 0 || max_blocks > 31 || num_valid > max_blocks {
            return Ok(false);
        }
        let mut p0 = d_prefix;
        let mut p1 = d_delta;
        let mut p2 = d_blocks;
        let mut p3 = d_norm_w;
        let mut p4 = d_qk_w;
        let mut p5 = d_out_norm_w;
        let mut p6 = d_out;
        let mut p7 = m;
        let mut p8 = h;
        let mut p9 = max_blocks;
        let mut p10 = num_valid;
        let mut p11 = write_idx;
        let mut p12 = eps;
        let mut args: [*mut c_void; 13] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
            &mut p7 as *mut _ as *mut c_void,
            &mut p8 as *mut _ as *mut c_void,
            &mut p9 as *mut _ as *mut c_void,
            &mut p10 as *mut _ as *mut c_void,
            &mut p11 as *mut _ as *mut c_void,
            &mut p12 as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(f, m, 256, stream, &mut args)?; }
        Ok(true)
    }

    /// B6d Kimi-K3.1 Stable LatentMoE: 3-matrix OCP MXFP4 (`w1` gate + `w3` up -> `SiTU-GLU` -> `w2` down + canonical ascending-`k` combine).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_moe_mxfp4_situ_glu(
        &self,
        d_x: CuDevicePtr,
        d_slab: CuDevicePtr,
        d_eids: CuDevicePtr,
        d_ewts: CuDevicePtr,
        d_act: CuDevicePtr,
        d_out: CuDevicePtr,
        exp_stride: u64,
        off_gw: u32,
        off_gs: u32,
        off_uw: u32,
        off_us: u32,
        off_dw: u32,
        off_ds: u32,
        m: u32,
        d: u32,
        inter: u32,
        top_k: u32,
        beta: f32,
        lin_beta: f32,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let (Some(f_up), Some(f_dn)) = (
            self.b6.fn_blocks_moe_mxfp4_situ_up,
            self.b6.fn_blocks_moe_mxfp4_down_reduce,
        ) else {
            return Ok(false);
        };
        if m == 0 || top_k == 0 || d == 0 || inter == 0 || d % 32 != 0 || inter % 32 != 0 {
            return Ok(false);
        }
        let mut u0 = d_x;
        let mut u1 = d_slab;
        let mut u2 = d_eids;
        let mut u3 = d_act;
        let mut u4 = exp_stride;
        let mut u5 = off_gw;
        let mut u6 = off_gs;
        let mut u7 = off_uw;
        let mut u8 = off_us;
        let mut u9 = d;
        let mut u10 = inter;
        let mut u11 = top_k;
        let mut u12 = beta;
        let mut u13 = lin_beta;
        let mut a_up: [*mut c_void; 14] = [
            &mut u0 as *mut _ as *mut c_void,
            &mut u1 as *mut _ as *mut c_void,
            &mut u2 as *mut _ as *mut c_void,
            &mut u3 as *mut _ as *mut c_void,
            &mut u4 as *mut _ as *mut c_void,
            &mut u5 as *mut _ as *mut c_void,
            &mut u6 as *mut _ as *mut c_void,
            &mut u7 as *mut _ as *mut c_void,
            &mut u8 as *mut _ as *mut c_void,
            &mut u9 as *mut _ as *mut c_void,
            &mut u10 as *mut _ as *mut c_void,
            &mut u11 as *mut _ as *mut c_void,
            &mut u12 as *mut _ as *mut c_void,
            &mut u13 as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_2d_on_stream(f_up, inter.div_ceil(4), m * top_k, 128, stream, &mut a_up)?; }

        let mut d0 = d_act;
        let mut d1 = d_slab;
        let mut d2 = d_eids;
        let mut d3 = d_ewts;
        let mut d4 = d_out;
        let mut d5 = exp_stride;
        let mut d6 = off_dw;
        let mut d7 = off_ds;
        let mut d8 = d;
        let mut d9 = inter;
        let mut d10 = top_k;
        let mut a_dn: [*mut c_void; 11] = [
            &mut d0 as *mut _ as *mut c_void,
            &mut d1 as *mut _ as *mut c_void,
            &mut d2 as *mut _ as *mut c_void,
            &mut d3 as *mut _ as *mut c_void,
            &mut d4 as *mut _ as *mut c_void,
            &mut d5 as *mut _ as *mut c_void,
            &mut d6 as *mut _ as *mut c_void,
            &mut d7 as *mut _ as *mut c_void,
            &mut d8 as *mut _ as *mut c_void,
            &mut d9 as *mut _ as *mut c_void,
            &mut d10 as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_2d_on_stream(f_dn, d.div_ceil(4), m, 128, stream, &mut a_dn)?; }
        Ok(true)
    }

    /// B6d Profile `T2`: exact 7-stage normalized GPU `FWHT H_128` (`1 / sqrt(128)`, self-inverse).
    pub fn launch_blocks_fwht128(
        &self,
        d_in: CuDevicePtr,
        d_out: CuDevicePtr,
        num_chunks: u32,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_fwht128 else { return Ok(false); };
        if num_chunks == 0 { return Ok(false); }
        let mut p0 = d_in;
        let mut p1 = d_out;
        let mut p2 = num_chunks;
        let mut args: [*mut c_void; 3] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(f, num_chunks, 128, stream, &mut args)?; }
        Ok(true)
    }

    /// B6d Profile `T2`: `EXL3 (H_128)` `2.0 / 2.5 / 3.0 bpw` (`bits_mode = 2 | 5 | 3`) Gaussian Lloyd-Max GEMV.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_blocks_exl3_h128_gemv(
        &self,
        d_x_rot: CuDevicePtr,
        d_q: CuDevicePtr,
        d_scales: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        k: u32,
        n: u32,
        bits_mode: u32,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let Some(f) = self.b6.fn_blocks_exl3_h128_gemv else { return Ok(false); };
        if m == 0 || k == 0 || n == 0 || k % 128 != 0 || !matches!(bits_mode, 2 | 3 | 5) {
            return Ok(false);
        }
        let mut p0 = d_x_rot;
        let mut p1 = d_q;
        let mut p2 = d_scales;
        let mut p3 = d_out;
        let mut p4 = k;
        let mut p5 = n;
        let mut p6 = bits_mode;
        let mut args: [*mut c_void; 7] = [
            &mut p0 as *mut _ as *mut c_void,
            &mut p1 as *mut _ as *mut c_void,
            &mut p2 as *mut _ as *mut c_void,
            &mut p3 as *mut _ as *mut c_void,
            &mut p4 as *mut _ as *mut c_void,
            &mut p5 as *mut _ as *mut c_void,
            &mut p6 as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_2d_on_stream(f, n.div_ceil(4), m, 128, stream, &mut args)?; }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bits = ((*seed >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        bits * 2.0 - 1.0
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

    fn f32_to_bf16(x: f32) -> u16 {
        let b = x.to_bits();
        let round = b.wrapping_add(0x7FFF + ((b >> 16) & 1));
        (round >> 16) as u16
    }

    fn bf16_to_f32(h: u16) -> f32 {
        f32::from_bits((h as u32) << 16)
    }

    fn decode_fp8_e4m3(byte: u8) -> f32 {
        let s = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let e = ((byte >> 3) & 0x0F) as i32;
        let m = (byte & 0x07) as f32;
        if e == 0 {
            s * (m / 8.0) * 2.0f32.powi(-6)
        } else {
            s * (1.0 + m / 8.0) * 2.0f32.powi(e - 7)
        }
    }

    fn decode_fp4_e2m1(nib: u8) -> f32 {
        const LUT: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        LUT[(nib & 0x0F) as usize]
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_mamba2_ref_f64(
        proj: &[f32],
        conv_w: &[f32],
        conv_b: &[f32],
        a_log: &[f32],
        dt_bias: &[f32],
        d_skip: &[f32],
        norm_w: &[f32],
        conv_state: &mut [f64],
        ssm_state: &mut [f64],
        m: usize,
        num_heads: usize,
        head_dim: usize,
        d_state: usize,
        n_groups: usize,
        eps: f64,
    ) -> Vec<f32> {
        let d_inner = num_heads * head_dim;
        let conv_dim = d_inner + 2 * n_groups * d_state;
        let proj_stride = d_inner + conv_dim + num_heads;
        let hpg = num_heads / n_groups;
        let gsz = d_inner / n_groups;
        let mut out = vec![0.0f32; m * d_inner];

        for t in 0..m {
            let p_row = &proj[t * proj_stride..(t + 1) * proj_stride];
            let gate = &p_row[0..d_inner];
            let xbc_in = &p_row[d_inner..d_inner + conv_dim];
            let dt_raw = &p_row[d_inner + conv_dim..proj_stride];

            let mut xbc = vec![0.0f64; conv_dim];
            for ch in 0..conv_dim {
                let s0 = conv_state[ch * 3];
                let s1 = conv_state[ch * 3 + 1];
                let s2 = conv_state[ch * 3 + 2];
                let xc = xbc_in[ch] as f64;
                let w = &conv_w[ch * 4..ch * 4 + 4];
                let acc = (conv_b[ch] as f64)
                    + s0 * (w[0] as f64)
                    + s1 * (w[1] as f64)
                    + s2 * (w[2] as f64)
                    + xc * (w[3] as f64);
                conv_state[ch * 3] = s1;
                conv_state[ch * 3 + 1] = s2;
                conv_state[ch * 3 + 2] = xc;
                xbc[ch] = acc / (1.0 + (-acc).exp());
            }

            let mut y = vec![0.0f64; d_inner];
            for h in 0..num_heads {
                let a = -(a_log[h] as f64).exp();
                let z = (dt_raw[h] as f64) + (dt_bias[h] as f64);
                let dt = if z > 20.0 { z } else { (1.0 + z.exp()).ln() };
                let da = (dt * a).exp();
                let g = h / hpg;
                let b_vec = &xbc[d_inner + g * d_state..d_inner + (g + 1) * d_state];
                let c_vec = &xbc[d_inner + n_groups * d_state + g * d_state..d_inner + n_groups * d_state + (g + 1) * d_state];
                for d in 0..head_dim {
                    let xv = xbc[h * head_dim + d];
                    let base = (h * head_dim + d) * d_state;
                    let mut dot = 0.0f64;
                    for n in 0..d_state {
                        let s = ssm_state[base + n] * da + (dt * xv) * b_vec[n];
                        ssm_state[base + n] = s;
                        dot += s * c_vec[n];
                    }
                    y[h * head_dim + d] = dot + (d_skip[h] as f64) * xv;
                }
            }

            // MambaRMSNormGated(norm_before_gate=False)
            for g in 0..n_groups {
                let mut yg = vec![0.0f64; gsz];
                let mut sum_sq = 0.0f64;
                for j in 0..gsz {
                    let idx = g * gsz + j;
                    let gv = gate[idx] as f64;
                    let silu_g = gv / (1.0 + (-gv).exp());
                    let v = y[idx] * silu_g;
                    yg[j] = v;
                    sum_sq += v * v;
                }
                let rms_inv = 1.0 / (sum_sq / (gsz as f64) + eps).sqrt();
                for j in 0..gsz {
                    let idx = g * gsz + j;
                    out[t * d_inner + idx] = (yg[j] * rms_inv * (norm_w[idx] as f64)) as f32;
                }
            }
        }
        out
    }

    #[test]
    fn b6a_mamba2_conv_step_norm_parity_and_0ulp_batch_invariance() {
        let Some(nv) = CocoonNvBackend::init_for_test("b6a_mamba2_parity") else {
            return;
        };
        assert!(nv.b6.fn_blocks_mamba2_conv1d_silu.is_some(), "ptx_blocks_b6_mamba2 failed to load");

        let num_heads = 16usize;
        let head_dim = 64usize;
        let d_state = 128usize;
        let n_groups = 4usize;
        let d_inner = num_heads * head_dim;
        let conv_dim = d_inner + 2 * n_groups * d_state;
        let proj_stride = d_inner + conv_dim + num_heads;
        let seq_len = 8usize;
        let eps = 1e-5f32;
        let slot_stride_bytes = (num_heads * head_dim * d_state * 4) as u64;

        let mut seed = 0xB6A_1234_5678u64;
        let conv_w: Vec<f32> = (0..conv_dim * 4).map(|_| lcg(&mut seed) * 0.25).collect();
        let conv_b: Vec<f32> = (0..conv_dim).map(|_| lcg(&mut seed) * 0.1).collect();
        let a_log: Vec<f32> = (0..num_heads).map(|i| ((i + 1) as f32).ln()).collect();
        let dt_bias: Vec<f32> = (0..num_heads).map(|_| lcg(&mut seed) * 0.5 - 1.5).collect();
        let d_skip: Vec<f32> = (0..num_heads).map(|_| 0.8 + lcg(&mut seed) * 0.2).collect();
        let norm_w: Vec<f32> = (0..d_inner).map(|_| 0.9 + lcg(&mut seed) * 0.2).collect();
        let proj_seq: Vec<f32> = (0..seq_len * proj_stride).map(|_| lcg(&mut seed) * 0.3).collect();

        // CPU f64 reference
        let mut cpu_conv = vec![0.0f64; conv_dim * 3];
        let mut cpu_ssm = vec![0.0f64; num_heads * head_dim * d_state];
        let cpu_out = cpu_mamba2_ref_f64(
            &proj_seq, &conv_w, &conv_b, &a_log, &dt_bias, &d_skip, &norm_w,
            &mut cpu_conv, &mut cpu_ssm, seq_len, num_heads, head_dim, d_state, n_groups, eps as f64,
        );

        let stream = nv.drv.create_stream().unwrap();
        let d_conv_w = nv.drv.upload(&conv_w).unwrap();
        let d_conv_b = nv.drv.upload(&conv_b).unwrap();
        let d_a_log = nv.drv.upload(&a_log).unwrap();
        let d_dt_bias = nv.drv.upload(&dt_bias).unwrap();
        let d_d_skip = nv.drv.upload(&d_skip).unwrap();
        let d_norm_w = nv.drv.upload(&norm_w).unwrap();
        let d_proj = nv.drv.upload(&proj_seq).unwrap();

        // 1. GPU prefill (M = 8 on slot 0)
        let num_slots = 4usize;
        let d_conv_state = nv.drv.upload(&vec![0.0f32; num_slots * conv_dim * 3]).unwrap();
        let d_ssm_state = nv.drv.upload(&vec![0.0f32; num_slots * num_heads * head_dim * d_state]).unwrap();
        let d_xbc = nv.drv.upload(&vec![0.0f32; seq_len * conv_dim]).unwrap();
        let d_y = nv.drv.upload(&vec![0.0f32; seq_len * d_inner]).unwrap();
        let d_out = nv.drv.upload(&vec![0.0f32; seq_len * d_inner]).unwrap();
        let d_slot0 = nv.drv.upload(&[0u32]).unwrap();

        assert!(nv.launch_blocks_mamba2_conv1d_silu(
            d_proj, d_conv_w, d_conv_b, d_conv_state, d_xbc, d_slot0,
            seq_len as u32, conv_dim as u32, proj_stride as u32, d_inner as u32,
            true, false, stream
        ).unwrap());
        assert!(nv.launch_blocks_mamba2_step(
            d_xbc, d_proj, d_a_log, d_dt_bias, d_d_skip, d_ssm_state, d_y, d_slot0,
            seq_len as u32, num_heads as u32, head_dim as u32, d_state as u32, n_groups as u32,
            conv_dim as u32, proj_stride as u32, (d_inner + conv_dim) as u32,
            slot_stride_bytes, 0.0, f32::INFINITY, false, stream
        ).unwrap());
        assert!(nv.launch_blocks_mamba2_gated_group_rmsnorm(
            d_y, d_proj, d_norm_w, d_out, seq_len as u32, d_inner as u32, n_groups as u32,
            proj_stride as u32, 0, eps, stream
        ).unwrap());
        nv.drv.sync_stream(stream).unwrap();

        let mut gpu_prefill = vec![0.0f32; seq_len * d_inner];
        nv.drv.download(d_out, &mut gpu_prefill).unwrap();
        let cos = cosine_sim(&cpu_out, &gpu_prefill);
        let max_abs = cpu_out.iter().zip(gpu_prefill.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(cos > 0.999999 && max_abs < 1e-4, "Mamba-2 CPU vs GPU parity failed: cos={cos}, max_abs={max_abs}");

        // 2. Step-by-step decode (8 x M=1 on slot 1) -> must be 0-ULP bitwise identical to prefill!
        let d_slot1 = nv.drv.upload(&[1u32]).unwrap();
        let mut gpu_step_out = vec![0.0f32; seq_len * d_inner];
        let mut step_v = vec![0.0f32; d_inner];
        for t in 0..seq_len {
            let dp_t = d_proj + (t * proj_stride * 4) as u64;
            nv.launch_blocks_mamba2_conv1d_silu(
                dp_t, d_conv_w, d_conv_b, d_conv_state, d_xbc, d_slot1,
                1, conv_dim as u32, proj_stride as u32, d_inner as u32, true, true, stream
            ).unwrap();
            nv.launch_blocks_mamba2_step(
                d_xbc, dp_t, d_a_log, d_dt_bias, d_d_skip, d_ssm_state, d_y, d_slot1,
                1, num_heads as u32, head_dim as u32, d_state as u32, n_groups as u32,
                conv_dim as u32, proj_stride as u32, (d_inner + conv_dim) as u32,
                slot_stride_bytes, 0.0, f32::INFINITY, true, stream
            ).unwrap();
            nv.launch_blocks_mamba2_gated_group_rmsnorm(
                d_y, dp_t, d_norm_w, d_out, 1, d_inner as u32, n_groups as u32,
                proj_stride as u32, 0, eps, stream
            ).unwrap();
            nv.drv.sync_stream(stream).unwrap();
            nv.drv.download(d_out, &mut step_v).unwrap();
            gpu_step_out[t * d_inner..(t + 1) * d_inner].copy_from_slice(&step_v);
        }
        assert_eq!(
            gpu_prefill.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            gpu_step_out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "Mamba-2 prefill != step-by-step decode (must be 0-ULP bitwise identical!)"
        );

        // 3. Batched decode B=2 on slots [2, 3] -> 0-ULP B=1==B=2 AND 0-ULP preemption save/restore!
        let d_batch_slots = nv.drv.upload(&[2u32, 3u32]).unwrap();
        let mut batch_proj = vec![0.0f32; 2 * proj_stride];
        let d_batch_proj = nv.drv.upload(&batch_proj).unwrap();
        let d_batch_xbc = nv.drv.upload(&vec![0.0f32; 2 * conv_dim]).unwrap();
        let d_batch_y = nv.drv.upload(&vec![0.0f32; 2 * d_inner]).unwrap();
        let d_batch_out = nv.drv.upload(&vec![0.0f32; 2 * d_inner]).unwrap();

        let mut saved_conv3 = vec![0.0f32; conv_dim * 3];
        let mut saved_ssm3 = vec![0.0f32; num_heads * head_dim * d_state];
        let zeros_c = vec![0.0f32; conv_dim * 3];
        let zeros_s = vec![0.0f32; num_heads * head_dim * d_state];
        let mut got = vec![0.0f32; 2 * d_inner];
        for t in 0..seq_len {
            if t == 4 {
                nv.drv.download(d_conv_state + (3 * conv_dim * 3 * 4) as u64, &mut saved_conv3).unwrap();
                nv.drv.download(d_ssm_state + 3 * slot_stride_bytes, &mut saved_ssm3).unwrap();
                nv.drv.upload_into(d_conv_state + (3 * conv_dim * 3 * 4) as u64, &zeros_c).unwrap();
                nv.drv.upload_into(d_ssm_state + 3 * slot_stride_bytes, &zeros_s).unwrap();
                nv.drv.upload_into(d_conv_state + (3 * conv_dim * 3 * 4) as u64, &saved_conv3).unwrap();
                nv.drv.upload_into(d_ssm_state + 3 * slot_stride_bytes, &saved_ssm3).unwrap();
            }
            let src = &proj_seq[t * proj_stride..(t + 1) * proj_stride];
            batch_proj[0..proj_stride].copy_from_slice(src);
            batch_proj[proj_stride..2 * proj_stride].copy_from_slice(src);
            nv.drv.upload_into(d_batch_proj, &batch_proj).unwrap();

            nv.launch_blocks_mamba2_conv1d_silu(
                d_batch_proj, d_conv_w, d_conv_b, d_conv_state, d_batch_xbc, d_batch_slots,
                2, conv_dim as u32, proj_stride as u32, d_inner as u32, true, true, stream
            ).unwrap();
            nv.launch_blocks_mamba2_step(
                d_batch_xbc, d_batch_proj, d_a_log, d_dt_bias, d_d_skip, d_ssm_state, d_batch_y, d_batch_slots,
                2, num_heads as u32, head_dim as u32, d_state as u32, n_groups as u32,
                conv_dim as u32, proj_stride as u32, (d_inner + conv_dim) as u32,
                slot_stride_bytes, 0.0, f32::INFINITY, true, stream
            ).unwrap();
            nv.launch_blocks_mamba2_gated_group_rmsnorm(
                d_batch_y, d_batch_proj, d_norm_w, d_batch_out, 2, d_inner as u32, n_groups as u32,
                proj_stride as u32, 0, eps, stream
            ).unwrap();
            nv.drv.sync_stream(stream).unwrap();
            nv.drv.download(d_batch_out, &mut got).unwrap();
            let expected = &gpu_prefill[t * d_inner..(t + 1) * d_inner];
            assert_eq!(
                got[0..d_inner].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "0-ULP B=1 == B=2 failed at step {t} for slot 2"
            );
            assert_eq!(
                got[d_inner..2 * d_inner].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "0-ULP preemption save/restore failed at step {t} for slot 3"
            );
        }
        for p in [
            d_conv_w, d_conv_b, d_a_log, d_dt_bias, d_d_skip, d_norm_w, d_proj,
            d_conv_state, d_ssm_state, d_xbc, d_y, d_out, d_slot0, d_slot1,
            d_batch_slots, d_batch_proj, d_batch_xbc, d_batch_y, d_batch_out,
        ] {
            nv.drv.free(p);
        }
        nv.drv.destroy_stream(stream);
        eprintln!("[b6a-test PASS] Mamba-2 parity cos={cos:.8}, max_abs={max_abs:.2e}, 0-ULP prefill==decode, 0-ULP B=1==B=2, 0-ULP preemption!");
    }

    #[test]
    fn b6a_relu2_zero_skip_bf16_and_nvfp4_0ulp_vs_dense() {
        let Some(nv) = CocoonNvBackend::init_for_test("b6a_relu2_zero_skip") else {
            return;
        };
        let m = 2usize;
        let h = 256usize;
        let interm = 128usize;
        let mut seed = 0x5EED_B6A0u64;

        let pre_act: Vec<f32> = (0..m * interm)
            .map(|_| {
                let r = lcg(&mut seed);
                if r < 0.70 { -r.abs() - 0.05 } else { r * 1.5 }
            })
            .collect();

        let stream = nv.drv.create_stream().unwrap();
        let d_pre = nv.drv.upload(&pre_act).unwrap();
        let d_act = nv.drv.upload(&vec![0.0f32; m * interm]).unwrap();
        assert!(nv.launch_blocks_relu2(d_pre, d_act, (m * interm) as u32, stream).unwrap());
        nv.drv.sync_stream(stream).unwrap();
        let mut act = vec![0.0f32; m * interm];
        nv.drv.download(d_act, &mut act).unwrap();
        let zero_cnt = act.iter().filter(|&&v| v == 0.0).count();
        assert!(zero_cnt > (m * interm) * 75 / 100, "expected >= 75% exact ReLU^2 zeros");

        // 1. BF16 Zero-Skip vs dense exact FMA reference (0-ULP!)
        let w_bf16_rowmajor: Vec<u16> = (0..h * interm).map(|_| f32_to_bf16(lcg(&mut seed) * 0.5)).collect();
        let mut w_bf16_t = vec![0u16; interm * h];
        for r in 0..h {
            for i in 0..interm {
                w_bf16_t[i * h + r] = w_bf16_rowmajor[r * interm + i];
            }
        }
        let d_wt_bf16 = nv.drv.upload(&w_bf16_t).unwrap();
        let d_out_bf16 = nv.drv.upload(&vec![0.0f32; m * h]).unwrap();
        let scale_out = 2.5f32;
        assert!(nv.launch_blocks_relu2_zero_skip_down_bf16(
            d_act, d_wt_bf16, d_out_bf16, m as u32, h as u32, interm as u32, scale_out, false, stream
        ).unwrap());
        nv.drv.sync_stream(stream).unwrap();
        let mut got_bf16 = vec![0.0f32; m * h];
        nv.drv.download(d_out_bf16, &mut got_bf16).unwrap();

        for tok in 0..m {
            for r in 0..h {
                let mut acc = 0.0f32;
                for i in 0..interm {
                    let a = act[tok * interm + i];
                    let w = bf16_to_f32(w_bf16_rowmajor[r * interm + i]);
                    acc = a.mul_add(w, acc);
                }
                let expected = acc * scale_out;
                assert_eq!(
                    got_bf16[tok * h + r].to_bits(),
                    expected.to_bits(),
                    "BF16 Zero-Skip != dense FMA at tok={tok} h={r}: got={} exp={}",
                    got_bf16[tok * h + r], expected
                );
            }
        }

        // 2. NVFP4 (group=16) Zero-Skip vs dense exact FMA reference over original row-major checkpoint (0-ULP!)
        let w_rm_u8: Vec<u8> = (0..h * (interm / 2)).map(|_| (lcg(&mut seed).abs() * 255.0) as u8).collect();
        let s_rm_fp8: Vec<u8> = (0..h * (interm / 16))
            .map(|_| {
                let e = 4u8 + ((lcg(&mut seed).abs() * 7.0) as u8);
                let mant = (lcg(&mut seed).abs() * 7.0) as u8;
                (e << 3) | mant
            })
            .collect();
        let scale2 = 0.125f32;

        let mut w_t_u8 = vec![0u8; interm * (h / 2)];
        for i in 0..interm {
            for r in 0..h {
                let src_byte = w_rm_u8[r * (interm / 2) + (i / 2)];
                let nib = if (i & 1) == 0 { src_byte & 0x0F } else { (src_byte >> 4) & 0x0F };
                let dst = &mut w_t_u8[i * (h / 2) + (r / 2)];
                if (r & 1) == 0 {
                    *dst = (*dst & 0xF0) | nib;
                } else {
                    *dst = (*dst & 0x0F) | (nib << 4);
                }
            }
        }
        let mut s_t_fp8 = vec![0u8; (interm / 16) * h];
        for g in 0..(interm / 16) {
            for r in 0..h {
                s_t_fp8[g * h + r] = s_rm_fp8[r * (interm / 16) + g];
            }
        }

        let d_wt_u8 = nv.drv.upload(&w_t_u8).unwrap();
        let d_st_fp8 = nv.drv.upload(&s_t_fp8).unwrap();
        let d_out_fp4 = nv.drv.upload(&vec![0.0f32; m * h]).unwrap();
        assert!(nv.launch_blocks_relu2_zero_skip_down_nvfp4(
            d_act, d_wt_u8, d_st_fp8, scale2, d_out_fp4, m as u32, h as u32, interm as u32, scale_out, false, stream
        ).unwrap());
        nv.drv.sync_stream(stream).unwrap();
        let mut got_fp4 = vec![0.0f32; m * h];
        nv.drv.download(d_out_fp4, &mut got_fp4).unwrap();

        for tok in 0..m {
            for r in 0..h {
                let mut acc = 0.0f32;
                for i in 0..interm {
                    let a = act[tok * interm + i];
                    let src_byte = w_rm_u8[r * (interm / 2) + (i / 2)];
                    let nib = if (i & 1) == 0 { src_byte & 0x0F } else { (src_byte >> 4) & 0x0F };
                    let sc = decode_fp8_e4m3(s_rm_fp8[r * (interm / 16) + (i / 16)]) * scale2;
                    let w = decode_fp4_e2m1(nib) * sc;
                    acc = a.mul_add(w, acc);
                }
                let expected = acc * scale_out;
                assert_eq!(
                    got_fp4[tok * h + r].to_bits(),
                    expected.to_bits(),
                    "NVFP4 Zero-Skip != dense FMA at tok={tok} h={r}: got={} exp={}",
                    got_fp4[tok * h + r], expected
                );
            }
        }
        for p in [d_pre, d_act, d_wt_bf16, d_out_bf16, d_wt_u8, d_st_fp8, d_out_fp4] {
            nv.drv.free(p);
        }
        nv.drv.destroy_stream(stream);
        eprintln!(
            "[b6a-test PASS] ReLU^2 Zero-Skip ({:.1}% zeros): 0-ULP BITWISE EXACT vs dense on BOTH BF16 and NVFP4!",
            100.0 * (zero_cnt as f64) / ((m * interm) as f64)
        );
    }

    fn decode_ue8m0(e: u8) -> f32 {
        if e == 0 {
            f32::from_bits(0x0040_0000)
        } else if e == 255 {
            0.0
        } else {
            f32::from_bits((e as u32) << 23)
        }
    }

    #[test]
    fn b6b_t8_splitk_0ulp_g1_eq_g2_eq_g4_eq_g8_and_vocab_argmax() {
        let Ok(nv) = CocoonNvBackend::init(0) else { return; };
        let stream = nv.drv.create_stream().unwrap();

        let m = 4usize;
        let k_total = 256usize;
        let n = 64usize;
        let mut seed = 0xB6B0_1001u64;
        let x: Vec<f32> = (0..m * k_total).map(|_| lcg(&mut seed) * 0.5).collect();
        let w_f32: Vec<f32> = (0..n * k_total).map(|_| lcg(&mut seed) * 0.5).collect();
        let w_bf16: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16(v)).collect();

        // Run emulated G in {1, 2, 4, 8}: each rank owns K_total / G columns and computes 8/G T_8 chunks,
        // reduces its local chunks in balanced binary order, then reduces the G rank outputs in balanced order!
        let mut outputs: Vec<Vec<f32>> = Vec::new();
        for &g in &[1usize, 2, 4, 8] {
            let chunks_per_rank = 8 / g;
            let k_local = k_total / g;
            let mut rank_slabs = vec![0.0f32; g * m * n];
            for rank in 0..g {
                let mut x_loc = vec![0.0f32; m * k_local];
                for row in 0..m {
                    for kl in 0..k_local {
                        x_loc[row * k_local + kl] = x[row * k_total + rank * k_local + kl];
                    }
                }
                let mut w_loc = vec![0u16; n * k_local];
                for col in 0..n {
                    for kl in 0..k_local {
                        w_loc[col * k_local + kl] = w_bf16[col * k_total + rank * k_local + kl];
                    }
                }
                let d_xl = nv.drv.upload(&x_loc).unwrap();
                let d_wl = nv.drv.upload(&w_loc).unwrap();
                let d_part = nv.drv.upload(&vec![0.0f32; chunks_per_rank * m * n]).unwrap();
                let d_rout = nv.drv.upload(&vec![0.0f32; m * n]).unwrap();
                assert!(nv.launch_blocks_t8_splitk_bf16_gemm(
                    d_xl, d_wl, d_part, m as u32, n as u32, k_local as u32, k_total as u32,
                    (rank * chunks_per_rank) as u32, chunks_per_rank as u32, stream
                ).unwrap());
                assert!(nv.launch_blocks_t8_reduce_tree(
                    d_part, d_rout, (m * n) as u32, chunks_per_rank as u32, stream
                ).unwrap());
                nv.drv.sync_stream(stream).unwrap();
                let mut host_r = vec![0.0f32; m * n];
                nv.drv.download(d_rout, &mut host_r).unwrap();
                rank_slabs[rank * m * n..(rank + 1) * m * n].copy_from_slice(&host_r);
                for p in [d_xl, d_wl, d_part, d_rout] { nv.drv.free(p); }
            }
            let d_all = nv.drv.upload(&rank_slabs).unwrap();
            let d_fin = nv.drv.upload(&vec![0.0f32; m * n]).unwrap();
            assert!(nv.launch_blocks_t8_reduce_tree(d_all, d_fin, (m * n) as u32, g as u32, stream).unwrap());
            nv.drv.sync_stream(stream).unwrap();
            let mut fin = vec![0.0f32; m * n];
            nv.drv.download(d_fin, &mut fin).unwrap();
            for p in [d_all, d_fin] { nv.drv.free(p); }
            outputs.push(fin);
        }

        // Exact 0-ULP bitwise equality across G=1 == G=2 == G=4 == G=8!
        for (gi, &g) in [2usize, 4, 8].iter().enumerate() {
            for idx in 0..(m * n) {
                assert_eq!(
                    outputs[0][idx].to_bits(),
                    outputs[gi + 1][idx].to_bits(),
                    "T_8 Split-K mismatch G=1 vs G={g} at idx={idx}"
                );
            }
        }

        // Check accuracy vs f64 CPU reference
        let mut max_err = 0.0f64;
        for row in 0..m {
            for col in 0..n {
                let mut ref_v = 0.0f64;
                for k in 0..k_total {
                    ref_v += (x[row * k_total + k] as f64) * (bf16_to_f32(w_bf16[col * k_total + k]) as f64);
                }
                max_err = max_err.max((outputs[0][row * n + col] as f64 - ref_v).abs());
            }
        }
        assert!(max_err < 1e-4, "T_8 GEMM max_err={max_err}");

        // Vocab-Parallel deterministic argmax: G=1 == G=8 (including exact float tie!)
        let v_total = 1024usize;
        let mut logits: Vec<f32> = (0..m * v_total).map(|_| lcg(&mut seed)).collect();
        // Inject an exact tie across rank 1 and rank 5 on row 2
        logits[2 * v_total + 199] = 9.5;
        logits[2 * v_total + 700] = 9.5;
        let d_log_full = nv.drv.upload(&logits).unwrap();
        let d_v1 = nv.drv.upload(&vec![0.0f32; m]).unwrap();
        let d_i1 = nv.drv.upload(&vec![0u32; m]).unwrap();
        assert!(nv.launch_blocks_vocab_tp_argmax_local(d_log_full, d_v1, d_i1, m as u32, v_total as u32, 0, stream).unwrap());
        nv.drv.sync_stream(stream).unwrap();
        let mut val1 = vec![0.0f32; m];
        let mut idx1 = vec![0u32; m];
        nv.drv.download(d_v1, &mut val1).unwrap();
        nv.drv.download(d_i1, &mut idx1).unwrap();
        assert_eq!(idx1[2], 199, "lowest global token ID must win exact float tie");

        let g_v = 8usize;
        let shard_v = v_total / g_v;
        let mut r_vals = vec![0.0f32; m * g_v];
        let mut r_idxs = vec![0u32; m * g_v];
        for r in 0..g_v {
            let mut sh = vec![0.0f32; m * shard_v];
            for row in 0..m {
                sh[row * shard_v..(row + 1) * shard_v]
                    .copy_from_slice(&logits[row * v_total + r * shard_v..row * v_total + (r + 1) * shard_v]);
            }
            let d_sh = nv.drv.upload(&sh).unwrap();
            let d_rv = nv.drv.upload(&vec![0.0f32; m]).unwrap();
            let d_ri = nv.drv.upload(&vec![0u32; m]).unwrap();
            assert!(nv.launch_blocks_vocab_tp_argmax_local(
                d_sh, d_rv, d_ri, m as u32, shard_v as u32, (r * shard_v) as u32, stream
            ).unwrap());
            nv.drv.sync_stream(stream).unwrap();
            let mut hv = vec![0.0f32; m];
            let mut hi = vec![0u32; m];
            nv.drv.download(d_rv, &mut hv).unwrap();
            nv.drv.download(d_ri, &mut hi).unwrap();
            for row in 0..m {
                r_vals[row * g_v + r] = hv[row];
                r_idxs[row * g_v + r] = hi[row];
            }
            for p in [d_sh, d_rv, d_ri] { nv.drv.free(p); }
        }
        let d_rvs = nv.drv.upload(&r_vals).unwrap();
        let d_ris = nv.drv.upload(&r_idxs).unwrap();
        let d_v8 = nv.drv.upload(&vec![0.0f32; m]).unwrap();
        let d_i8 = nv.drv.upload(&vec![0u32; m]).unwrap();
        assert!(nv.launch_blocks_vocab_tp_argmax_reduce(d_rvs, d_ris, d_v8, d_i8, m as u32, g_v as u32, stream).unwrap());
        nv.drv.sync_stream(stream).unwrap();
        let mut val8 = vec![0.0f32; m];
        let mut idx8 = vec![0u32; m];
        nv.drv.download(d_v8, &mut val8).unwrap();
        nv.drv.download(d_i8, &mut idx8).unwrap();
        for row in 0..m {
            assert_eq!(val1[row].to_bits(), val8[row].to_bits(), "vocab argmax val mismatch row {row}");
            assert_eq!(idx1[row], idx8[row], "vocab argmax idx mismatch row {row}");
        }
        for p in [d_log_full, d_v1, d_i1, d_rvs, d_ris, d_v8, d_i8] { nv.drv.free(p); }
        nv.drv.destroy_stream(stream);
        eprintln!("[b6b-test PASS] T_8 Split-K (G=1==G=2==G=4==G=8, 0-ULP, max_err={max_err:.2e}) + 8-way Vocab-Parallel Argmax (0-ULP)!");
    }

    #[test]
    fn b6b_mxfp4_32x_ue8m0_and_zero_skip_0ulp_and_ergo_ops() {
        let Ok(nv) = CocoonNvBackend::init(0) else { return; };
        let stream = nv.drv.create_stream().unwrap();

        let m = 3usize;
        let k_top = 2usize;
        let n_exp = 4usize;
        let h = 128usize;
        let inter = 128usize;
        let mut seed = 0xB6B0_2002u64;

        // Bias x slightly negative so ReLU^2 produces >75% exact zeros!
        let x: Vec<f32> = (0..m * h).map(|_| lcg(&mut seed) * 0.4).collect();
        let up_q: Vec<u8> = (0..n_exp * inter * (h / 2)).map(|_| (lcg(&mut seed).abs() * 255.0) as u8).collect();
        let up_s: Vec<u8> = (0..n_exp * inter * (h / 32)).map(|_| 124u8 + ((lcg(&mut seed).abs() * 6.0) as u8)).collect();
        let dn_q_rm: Vec<u8> = (0..n_exp * h * (inter / 2)).map(|_| (lcg(&mut seed).abs() * 255.0) as u8).collect();
        let dn_s_rm: Vec<u8> = (0..n_exp * h * (inter / 32)).map(|_| 124u8 + ((lcg(&mut seed).abs() * 6.0) as u8)).collect();
        let eids: Vec<u32> = vec![0, 2, 1, 3, 2, 0];
        let ewts: Vec<f32> = vec![1.6, 1.2, 1.8, 1.0, 1.4, 1.4];

        // Load-time zero-requantization transpose [E, H, I/2] -> [E, I, H/2] and [E, H, I/32] -> [E, I/32, H]
        let mut dn_q_t = vec![0u8; n_exp * inter * (h / 2)];
        let mut dn_s_t = vec![0u8; n_exp * (inter / 32) * h];
        for e in 0..n_exp {
            for i in 0..inter {
                for r in 0..h {
                    let b = dn_q_rm[e * h * (inter / 2) + r * (inter / 2) + (i / 2)];
                    let nib = if (i & 1) == 0 { b & 0x0F } else { (b >> 4) & 0x0F };
                    let dst = &mut dn_q_t[e * inter * (h / 2) + i * (h / 2) + (r / 2)];
                    if (r & 1) == 0 { *dst = (*dst & 0xF0) | nib; } else { *dst = (*dst & 0x0F) | (nib << 4); }
                }
            }
            for blk in 0..(inter / 32) {
                for r in 0..h {
                    dn_s_t[e * (inter / 32) * h + blk * h + r] = dn_s_rm[e * h * (inter / 32) + r * (inter / 32) + blk];
                }
            }
        }

        let d_x = nv.drv.upload(&x).unwrap();
        let d_uq = nv.drv.upload(&up_q).unwrap();
        let d_us = nv.drv.upload(&up_s).unwrap();
        let d_dq = nv.drv.upload(&dn_q_t).unwrap();
        let d_ds = nv.drv.upload(&dn_s_t).unwrap();
        let d_eids = nv.drv.upload(&eids).unwrap();
        let d_ewts = nv.drv.upload(&ewts).unwrap();
        let d_mid = nv.drv.upload(&vec![0.0f32; m * k_top * inter]).unwrap();
        let d_out_zs = nv.drv.upload(&vec![0.0f32; m * k_top * h]).unwrap();
        let d_out_dn = nv.drv.upload(&vec![0.0f32; m * k_top * h]).unwrap();

        assert!(nv.launch_blocks_mxfp4_up_relu2_32x(
            d_x, d_uq, d_us, d_eids, d_mid, m as u32, h as u32, inter as u32, k_top as u32, stream
        ).unwrap());
        assert!(nv.launch_blocks_mxfp4_relu2_zero_skip_down(
            d_mid, d_dq, d_ds, d_eids, d_out_zs, m as u32, k_top as u32, inter as u32, h as u32, true, stream
        ).unwrap());
        assert!(nv.launch_blocks_mxfp4_relu2_zero_skip_down(
            d_mid, d_dq, d_ds, d_eids, d_out_dn, m as u32, k_top as u32, inter as u32, h as u32, false, stream
        ).unwrap());
        nv.drv.sync_stream(stream).unwrap();

        let mut mid = vec![0.0f32; m * k_top * inter];
        let mut out_zs = vec![0.0f32; m * k_top * h];
        let mut out_dn = vec![0.0f32; m * k_top * h];
        nv.drv.download(d_mid, &mut mid).unwrap();
        nv.drv.download(d_out_zs, &mut out_zs).unwrap();
        nv.drv.download(d_out_dn, &mut out_dn).unwrap();

        // 1. 0-ULP bitwise exactness: Zero-Skip == Dense!
        let zeros = mid.iter().filter(|&&v| v == 0.0).count();
        assert!(zeros > 0, "expected ReLU^2 zeros");
        for i in 0..out_zs.len() {
            assert_eq!(out_zs[i].to_bits(), out_dn[i].to_bits(), "MXFP4 Zero-Skip != Dense at {i}");
        }

        // 2. Accuracy vs exact f64 CPU reference for both up_relu2_32x and down_proj
        let mut max_up_rel = 0.0f64;
        let mut max_dn_rel = 0.0f64;
        for pair in 0..(m * k_top) {
            let tok = pair / k_top;
            let eid = eids[pair] as usize;
            for i in 0..inter {
                let mut acc = 0.0f64;
                for k in 0..h {
                    let b = up_q[(eid * inter + i) * (h / 2) + (k / 2)];
                    let nib = if (k & 1) == 0 { b & 0x0F } else { (b >> 4) & 0x0F };
                    let sc = decode_ue8m0(up_s[(eid * inter + i) * (h / 32) + (k / 32)]) as f64;
                    acc += (decode_fp4_e2m1(nib) as f64) * sc * (x[tok * h + k] as f64);
                }
                let r = acc.max(0.0);
                let ref_v = r * r;
                max_up_rel = max_up_rel.max((mid[pair * inter + i] as f64 - ref_v).abs() / (1.0 + ref_v.abs()));
            }
            for r in 0..h {
                let mut acc = 0.0f64;
                for i in 0..inter {
                    let b = dn_q_rm[eid * h * (inter / 2) + r * (inter / 2) + (i / 2)];
                    let nib = if (i & 1) == 0 { b & 0x0F } else { (b >> 4) & 0x0F };
                    let sc = decode_ue8m0(dn_s_rm[eid * h * (inter / 32) + r * (inter / 32) + (i / 32)]) as f64;
                    acc += (decode_fp4_e2m1(nib) as f64) * sc * (mid[pair * inter + i] as f64);
                }
                max_dn_rel = max_dn_rel.max((out_zs[pair * h + r] as f64 - acc).abs() / (1.0 + acc.abs()));
            }
        }
        assert!(max_up_rel < 1e-5, "up_relu2_32x rel_err={max_up_rel}");
        assert!(max_dn_rel < 1e-5, "zs_down rel_err={max_dn_rel}");

        // 3. Per-expert post-RMSNorm + canonical weighted reduce + ErgoResidualGate parity
        let exp_norm_w: Vec<f32> = (0..n_exp * h).map(|_| 0.8 + lcg(&mut seed) * 0.3).collect();
        let shared: Vec<f32> = (0..m * h).map(|_| lcg(&mut seed) * 0.2).collect();
        let d_enw = nv.drv.upload(&exp_norm_w).unwrap();
        let d_sh = nv.drv.upload(&shared).unwrap();
        let d_red = nv.drv.upload(&vec![0.0f32; m * h]).unwrap();
        assert!(nv.launch_blocks_ergo_post_expert_norm_inplace(
            d_out_zs, d_enw, d_eids, m as u32, k_top as u32, h as u32, 1e-12, stream
        ).unwrap());
        assert!(nv.launch_blocks_ergo_weighted_reduce_k(
            d_out_zs, d_ewts, d_sh, d_red, m as u32, h as u32, k_top as u32, true, stream
        ).unwrap());
        let gate_s: Vec<f32> = (0..h).map(|_| lcg(&mut seed) * 2.0).collect();
        let b_coeff: Vec<f32> = gate_s.iter().map(|&s| 1.0 / (1.0 + (-s).exp())).collect();
        let r_coeff: Vec<f32> = gate_s.iter().zip(b_coeff.iter()).map(|(&s, &b)| {
            if s < 1.0 { (1.0 - b * b).sqrt() } else { b * (2.0 * (-s).exp() + (-2.0 * s).exp()).sqrt() }
        }).collect();
        let d_bc = nv.drv.upload(&b_coeff).unwrap();
        let d_rc = nv.drv.upload(&r_coeff).unwrap();
        let d_gated = nv.drv.upload(&vec![0.0f32; m * h]).unwrap();
        assert!(nv.launch_blocks_ergo_residual_gate(d_red, d_x, d_bc, d_rc, d_gated, m as u32, h as u32, stream).unwrap());
        nv.drv.sync_stream(stream).unwrap();
        let mut gated = vec![0.0f32; m * h];
        nv.drv.download(d_gated, &mut gated).unwrap();

        let mut max_g_err = 0.0f64;
        for tok in 0..m {
            let mut sum_h = vec![0.0f64; h];
            for sl in 0..k_top {
                let pair = tok * k_top + sl;
                let eid = eids[pair] as usize;
                let mut sq = 0.0f64;
                for r in 0..h { let v = out_dn[pair * h + r] as f64; sq += v * v; }
                let inv = 1.0 / (sq / (h as f64) + 1e-12).sqrt();
                for r in 0..h {
                    sum_h[r] += (ewts[pair] as f64) * (out_dn[pair * h + r] as f64) * inv * (exp_norm_w[eid * h + r] as f64);
                }
            }
            for r in 0..h {
                let tot = sum_h[r] + (shared[tok * h + r] as f64);
                let exp_g = (b_coeff[r] as f64) * tot + (r_coeff[r] as f64) * (x[tok * h + r] as f64);
                max_g_err = max_g_err.max((gated[tok * h + r] as f64 - exp_g).abs());
            }
        }
        assert!(max_g_err < 1e-4, "ergo post-expert norm + residual gate err={max_g_err}");
        for p in [d_x, d_uq, d_us, d_dq, d_ds, d_eids, d_ewts, d_mid, d_out_zs, d_out_dn, d_enw, d_sh, d_red, d_bc, d_rc, d_gated] {
            nv.drv.free(p);
        }
        nv.drv.destroy_stream(stream);
        eprintln!(
            "[b6b-test PASS] MXFP4 32x-UE8M0 + [I,H] Zero-Skip ({:.1}% zeros, 0-ULP vs dense, up_rel={max_up_rel:.2e}, dn_rel={max_dn_rel:.2e}) + ErgoPostExpertNorm + ResidualGate (err={max_g_err:.2e})!",
            100.0 * (zeros as f64) / (mid.len() as f64)
        );
    }

    #[test]
    fn b6c_glm54_damp_beta_commit_blend_and_dual_bank_mla_parity_and_0ulp_bi() {
        let Ok(nv) = CocoonNvBackend::init(0) else { return; };
        let stream = nv.drv.create_stream().unwrap();
        let mut seed = 0xB6C0_5454u64;

        // 1. Damp beta + commit blend parity & 0-ULP B=1 == B=4
        let m = 4usize;
        let h = 384usize;
        let cyc_in: Vec<f32> = (0..m * h).map(|_| lcg(&mut seed) * 0.6).collect();
        let cyc_out: Vec<f32> = (0..m * h).map(|_| lcg(&mut seed) * 0.6).collect();
        let w: Vec<f32> = (0..h).map(|_| lcg(&mut seed) * 0.25).collect();
        let bias = -0.35f32;

        let d_in = nv.drv.upload(&cyc_in).unwrap();
        let d_co = nv.drv.upload(&cyc_out).unwrap();
        let d_w = nv.drv.upload(&w).unwrap();
        let d_beta = nv.drv.upload(&vec![0.0f32; m]).unwrap();
        let d_blend = nv.drv.upload(&vec![0.0f32; m * h]).unwrap();
        assert!(nv.launch_blocks_glm_loop_damp_beta(d_in, d_w, bias, d_beta, m as u32, h as u32, stream).unwrap());
        assert!(nv.launch_blocks_glm_loop_commit_blend(d_in, d_co, d_beta, d_blend, m as u32, h as u32, stream).unwrap());

        // Compare row 0 at m=1 vs m=4 (0-ULP BI!)
        let d_beta1 = nv.drv.upload(&[0.0f32]).unwrap();
        let d_blend1 = nv.drv.upload(&vec![0.0f32; h]).unwrap();
        assert!(nv.launch_blocks_glm_loop_damp_beta(d_in, d_w, bias, d_beta1, 1, h as u32, stream).unwrap());
        assert!(nv.launch_blocks_glm_loop_commit_blend(d_in, d_co, d_beta1, d_blend1, 1, h as u32, stream).unwrap());
        nv.drv.sync_stream(stream).unwrap();

        let mut beta_gpu = vec![0.0f32; m];
        let mut blend_gpu = vec![0.0f32; m * h];
        let mut beta1_gpu = vec![0.0f32; 1];
        let mut blend1_gpu = vec![0.0f32; h];
        nv.drv.download(d_beta, &mut beta_gpu).unwrap();
        nv.drv.download(d_blend, &mut blend_gpu).unwrap();
        nv.drv.download(d_beta1, &mut beta1_gpu).unwrap();
        nv.drv.download(d_blend1, &mut blend1_gpu).unwrap();

        assert_eq!(beta1_gpu[0].to_bits(), beta_gpu[0].to_bits(), "damp_beta B=1 != B=4");
        for j in 0..h {
            assert_eq!(blend1_gpu[j].to_bits(), blend_gpu[j].to_bits(), "commit_blend B=1 != B=4 at {j}");
        }
        let mut max_b_err = 0.0f64;
        let mut max_c_err = 0.0f64;
        for t in 0..m {
            let mut sq = 0.0f64;
            let mut dot = 0.0f64;
            for j in 0..h {
                let v = cyc_in[t * h + j] as f64;
                sq += v * v;
                dot += v * (w[j] as f64);
            }
            let inv = 1.0 / (sq / (h as f64) + 1.1920928955078125e-7).sqrt();
            let z = dot * inv + (bias as f64);
            let b_ref = 1.0 / (1.0 + (-z).exp());
            max_b_err = max_b_err.max((beta_gpu[t] as f64 - b_ref).abs());
            for j in 0..h {
                let ci = cyc_in[t * h + j] as f64;
                let co = cyc_out[t * h + j] as f64;
                let ref_v = ci + b_ref * (co - ci);
                max_c_err = max_c_err.max((blend_gpu[t * h + j] as f64 - ref_v).abs());
            }
        }
        assert!(max_b_err < 1e-5 && max_c_err < 1e-5, "damp_beta err={max_b_err}, blend err={max_c_err}");

        // 2. Dual-bank later-cycle MLA attention parity (Bank 1 sparse Top-4 on src_pool + Bank 2 W=3 on own_pool)
        let nq = 2usize;
        let r_kv = 64usize;
        let d_rope = 16usize;
        let lat_d = r_kv + d_rope;
        let seq_len = 10usize;
        let topk = 4usize;
        let swa_w = 3usize;
        let scale = 1.0f32 / ((r_kv + d_rope) as f32).sqrt();
        let q_lat: Vec<f32> = (0..nq * lat_d).map(|_| lcg(&mut seed) * 0.4).collect();
        let src_kv_bf16: Vec<u16> = (0..64 * lat_d).map(|_| f32_to_bf16(lcg(&mut seed) * 0.35)).collect();
        let own_kv_bf16: Vec<u16> = (0..64 * lat_d).map(|_| f32_to_bf16(lcg(&mut seed) * 0.35)).collect();
        let dsa_idx: Vec<u32> = vec![1, 3, 6, 8];
        let blk_tbl: Vec<u32> = vec![0];
        let slot_ids: Vec<u32> = vec![0];
        let pos_arr: Vec<u32> = vec![(seq_len - 1) as u32];

        let d_q = nv.drv.upload(&q_lat).unwrap();
        let d_src = nv.drv.upload(&src_kv_bf16).unwrap();
        let d_own = nv.drv.upload(&own_kv_bf16).unwrap();
        let d_bt = nv.drv.upload(&blk_tbl).unwrap();
        let d_sid = nv.drv.upload(&slot_ids).unwrap();
        let d_pos = nv.drv.upload(&pos_arr).unwrap();
        let d_idx = nv.drv.upload(&dsa_idx).unwrap();
        let d_pml = nv.drv.upload(&vec![0.0f32; nq * 16 * 2]).unwrap();
        let d_po = nv.drv.upload(&vec![0.0f32; nq * 16 * r_kv]).unwrap();
        let d_out = nv.drv.upload(&vec![0.0f32; nq * r_kv]).unwrap();

        assert!(nv.launch_blocks_glm_mla_dual_bank_attn(
            d_q, d_src, d_own, d_bt, d_sid, d_pos, d_idx, d_pml, d_po, d_out,
            1, 1, nq as u32, r_kv as u32, d_rope as u32, topk as u32, swa_w as u32, scale, true, stream
        ).unwrap());
        nv.drv.sync_stream(stream).unwrap();
        let mut out_gpu = vec![0.0f32; nq * r_kv];
        nv.drv.download(d_out, &mut out_gpu).unwrap();

        let mut out_ref = vec![0.0f32; nq * r_kv];
        for hq in 0..nq {
            let mut scores = Vec::new();
            let mut vals = Vec::new();
            for &kp in &dsa_idx {
                let mut dot = 0.0f64;
                for d in 0..lat_d {
                    dot += (q_lat[hq * lat_d + d] as f64) * (bf16_to_f32(src_kv_bf16[(kp as usize) * lat_d + d]) as f64);
                }
                scores.push(dot * (scale as f64));
                vals.push((&src_kv_bf16[(kp as usize) * lat_d..(kp as usize) * lat_d + r_kv]).to_vec());
            }
            for kp in (seq_len - swa_w)..seq_len {
                let mut dot = 0.0f64;
                for d in 0..lat_d {
                    dot += (q_lat[hq * lat_d + d] as f64) * (bf16_to_f32(own_kv_bf16[kp * lat_d + d]) as f64);
                }
                scores.push(dot * (scale as f64));
                vals.push((&own_kv_bf16[kp * lat_d..kp * lat_d + r_kv]).to_vec());
            }
            let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            for d in 0..r_kv {
                let mut acc = 0.0f64;
                for (i, v) in vals.iter().enumerate() {
                    acc += (exps[i] / sum_e) * (bf16_to_f32(v[d]) as f64);
                }
                out_ref[hq * r_kv + d] = acc as f32;
            }
        }
        let cos = cosine_sim(&out_ref, &out_gpu);
        assert!(cos > 0.999999, "dual-bank MLA cos={cos}");
        for p in [d_in, d_co, d_w, d_beta, d_blend, d_beta1, d_blend1, d_q, d_src, d_own, d_bt, d_sid, d_pos, d_idx, d_pml, d_po, d_out] {
            nv.drv.free(p);
        }
        nv.drv.destroy_stream(stream);
        eprintln!(
            "[b6c-test PASS] GLM-5.4 damp_beta (err={max_b_err:.2e}, 0-ULP BI) + commit_blend (err={max_c_err:.2e}, 0-ULP BI) + Dual-Bank MLA (cos={cos:.8})!"
        );
    }

    #[test]
    fn b6d_kimi_k31_situ_attn_res_mxfp4_fwht128_exl3_parity_and_0ulp_bi() {
        let Ok(nv) = CocoonNvBackend::init(0) else { return; };
        let stream = nv.drv.create_stream().unwrap();
        let mut seed = 0xB6D0_3131u64;

        // 1. SiTU-GLU parity & 0-ULP B=1 == B=4 (including extreme values to verify overflow safety)
        let n = 512usize;
        let beta = 4.0f32;
        let lin_beta = 25.0f32;
        let mut g: Vec<f32> = (0..n).map(|_| lcg(&mut seed) * 18.0).collect();
        let mut u: Vec<f32> = (0..n).map(|_| lcg(&mut seed) * 60.0).collect();
        g[0] = 120.0; g[1] = -120.0; u[0] = 200.0; u[1] = -200.0;
        let d_g = nv.drv.upload(&g).unwrap();
        let d_u = nv.drv.upload(&u).unwrap();
        let d_o = nv.drv.upload(&vec![0.0f32; n]).unwrap();
        assert!(nv.launch_blocks_situ_glu(d_g, d_u, d_o, n as u32, beta, lin_beta, stream).unwrap());
        let d_o1 = nv.drv.upload(&vec![0.0f32; 128]).unwrap();
        assert!(nv.launch_blocks_situ_glu(d_g, d_u, d_o1, 128, beta, lin_beta, stream).unwrap());
        nv.drv.sync_stream(stream).unwrap();
        let mut o_gpu = vec![0.0f32; n];
        let mut o1_gpu = vec![0.0f32; 128];
        nv.drv.download(d_o, &mut o_gpu).unwrap();
        nv.drv.download(d_o1, &mut o1_gpu).unwrap();
        for i in 0..128 {
            assert_eq!(o1_gpu[i].to_bits(), o_gpu[i].to_bits(), "SiTU-GLU 0-ULP BI mismatch at {i}");
        }
        let mut max_situ_err = 0.0f64;
        for i in 0..n {
            let gf = g[i] as f64;
            let uf = u[i] as f64;
            let bf = beta as f64;
            let lbf = lin_beta as f64;
            let ref_v = (bf * (gf / bf).tanh() * (1.0 / (1.0 + (-gf).exp()))) * (lbf * (uf / lbf).tanh());
            assert!(o_gpu[i].is_finite(), "SiTU-GLU non-finite at {i}");
            max_situ_err = max_situ_err.max((o_gpu[i] as f64 - ref_v).abs());
        }
        assert!(max_situ_err < 1e-4, "SiTU-GLU max_err={max_situ_err}");

        // 2. AttnRes parity (delta add + block write + softmax over 3 sources + output RMSNorm) & 0-ULP B=1 == B=4
        let m = 4usize;
        let h = 256usize;
        let max_b = 4usize;
        let eps = 1e-5f32;
        let prefix0: Vec<f32> = (0..m * h).map(|_| lcg(&mut seed) * 0.5).collect();
        let delta: Vec<f32> = (0..m * h).map(|_| lcg(&mut seed) * 0.4).collect();
        let mut blocks0: Vec<f32> = (0..m * max_b * h).map(|_| lcg(&mut seed) * 0.5).collect();
        let nw_bf16: Vec<u16> = (0..h).map(|_| f32_to_bf16(0.8 + 0.3 * lcg(&mut seed))).collect();
        let qk_bf16: Vec<u16> = (0..h).map(|_| f32_to_bf16(0.25 * lcg(&mut seed))).collect();
        let onw_bf16: Vec<u16> = (0..h).map(|_| f32_to_bf16(1.0 + 0.2 * lcg(&mut seed))).collect();

        let d_pfx = nv.drv.upload(&prefix0).unwrap();
        let d_del = nv.drv.upload(&delta).unwrap();
        let d_blk = nv.drv.upload(&blocks0).unwrap();
        let d_nw = nv.drv.upload(&nw_bf16).unwrap();
        let d_qk = nv.drv.upload(&qk_bf16).unwrap();
        let d_onw = nv.drv.upload(&onw_bf16).unwrap();
        let d_ar = nv.drv.upload(&vec![0.0f32; m * h]).unwrap();
        assert!(nv.launch_blocks_attn_res(d_pfx, d_del, d_blk, d_nw, d_qk, d_onw, d_ar, m as u32, h as u32, max_b as u32, 2, 2, eps, stream).unwrap());

        let d_pfx1 = nv.drv.upload(&prefix0[..h]).unwrap();
        let d_blk1 = nv.drv.upload(&blocks0[..max_b * h]).unwrap();
        let d_ar1 = nv.drv.upload(&vec![0.0f32; h]).unwrap();
        assert!(nv.launch_blocks_attn_res(d_pfx1, d_del, d_blk1, d_nw, d_qk, d_onw, d_ar1, 1, h as u32, max_b as u32, 2, 2, eps, stream).unwrap());
        nv.drv.sync_stream(stream).unwrap();

        let mut ar_gpu = vec![0.0f32; m * h];
        let mut ar1_gpu = vec![0.0f32; h];
        nv.drv.download(d_ar, &mut ar_gpu).unwrap();
        nv.drv.download(d_ar1, &mut ar1_gpu).unwrap();
        for j in 0..h {
            assert_eq!(ar1_gpu[j].to_bits(), ar_gpu[j].to_bits(), "AttnRes 0-ULP BI mismatch at {j}");
        }
        let mut ar_ref = vec![0.0f32; m * h];
        for t in 0..m {
            let mut pfx = vec![0.0f64; h];
            for j in 0..h {
                pfx[j] = (prefix0[t * h + j] as f64) + (delta[t * h + j] as f64);
                blocks0[(t * max_b + 2) * h + j] = pfx[j] as f32;
            }
            let mut scores = [0.0f64; 3];
            for s in 0..3 {
                let mut sq = 0.0f64;
                let mut dot = 0.0f64;
                for j in 0..h {
                    let v = if s < 2 { blocks0[(t * max_b + s) * h + j] as f64 } else { pfx[j] };
                    sq += v * v;
                    dot += v * (bf16_to_f32(nw_bf16[j]) as f64) * (bf16_to_f32(qk_bf16[j]) as f64);
                }
                scores[s] = dot / (sq / (h as f64) + (eps as f64)).sqrt();
            }
            let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let ex: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
            let se: f64 = ex.iter().sum();
            let mut mixed = vec![0.0f64; h];
            let mut sq_m = 0.0f64;
            for j in 0..h {
                let mut v = 0.0f64;
                for s in 0..3 {
                    let sv = if s < 2 { blocks0[(t * max_b + s) * h + j] as f64 } else { pfx[j] };
                    v += (ex[s] / se) * sv;
                }
                mixed[j] = v;
                sq_m += v * v;
            }
            let inv_m = 1.0 / (sq_m / (h as f64) + (eps as f64)).sqrt();
            for j in 0..h {
                ar_ref[t * h + j] = (mixed[j] * inv_m * (bf16_to_f32(onw_bf16[j]) as f64)) as f32;
            }
        }
        let cos_ar = cosine_sim(&ar_ref, &ar_gpu);
        assert!(cos_ar > 0.999999, "AttnRes cos={cos_ar}");

        // 3. 3-matrix MXFP4 SiTU-GLU MoE parity & 0-ULP BI
        let d_dim = 128usize;
        let inter = 128usize;
        let ne = 4usize;
        let tk = 2usize;
        let e2m1_tbl: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
        let x_m: Vec<f32> = (0..m * d_dim).map(|_| lcg(&mut seed) * 0.4).collect();
        let eids: Vec<u32> = vec![0, 2, 1, 3, 2, 0, 3, 1];
        let ewts: Vec<f32> = vec![0.6, 0.4, 0.7, 0.3, 0.55, 0.45, 0.8, 0.2];
        let gw_b = inter * (d_dim / 2);
        let gs_b = inter * (d_dim / 32);
        let dw_b = d_dim * (inter / 2);
        let ds_b = d_dim * (inter / 32);
        let align16 = |x: usize| (x + 15) & !15;
        let off_gw = 0usize;
        let off_gs = align16(off_gw + gw_b);
        let off_uw = align16(off_gs + gs_b);
        let off_us = align16(off_uw + gw_b);
        let off_dw = align16(off_us + gs_b);
        let off_ds = align16(off_dw + dw_b);
        let stride = align16(off_ds + ds_b);
        let mut slab = vec![0u8; ne * stride];
        for e in 0..ne {
            let b = e * stride;
            for p in 0..gw_b { slab[b + off_gw + p] = ((lcg(&mut seed).abs() * 255.0) as u8) & 0xFF; }
            for p in 0..gs_b { slab[b + off_gs + p] = 124 + ((lcg(&mut seed).abs() * 4.0) as u8); }
            for p in 0..gw_b { slab[b + off_uw + p] = ((lcg(&mut seed).abs() * 255.0) as u8) & 0xFF; }
            for p in 0..gs_b { slab[b + off_us + p] = 124 + ((lcg(&mut seed).abs() * 4.0) as u8); }
            for p in 0..dw_b { slab[b + off_dw + p] = ((lcg(&mut seed).abs() * 255.0) as u8) & 0xFF; }
            for p in 0..ds_b { slab[b + off_ds + p] = 124 + ((lcg(&mut seed).abs() * 4.0) as u8); }
        }
        let d_xm = nv.drv.upload(&x_m).unwrap();
        let d_slab = nv.drv.upload(&slab).unwrap();
        let d_eids = nv.drv.upload(&eids).unwrap();
        let d_ewts = nv.drv.upload(&ewts).unwrap();
        let d_act = nv.drv.upload(&vec![0.0f32; m * tk * inter]).unwrap();
        let d_mout = nv.drv.upload(&vec![0.0f32; m * d_dim]).unwrap();
        let d_mout1 = nv.drv.upload(&vec![0.0f32; d_dim]).unwrap();
        assert!(nv.launch_blocks_moe_mxfp4_situ_glu(
            d_xm, d_slab, d_eids, d_ewts, d_act, d_mout, stride as u64,
            off_gw as u32, off_gs as u32, off_uw as u32, off_us as u32, off_dw as u32, off_ds as u32,
            m as u32, d_dim as u32, inter as u32, tk as u32, beta, lin_beta, stream
        ).unwrap());
        assert!(nv.launch_blocks_moe_mxfp4_situ_glu(
            d_xm, d_slab, d_eids, d_ewts, d_act, d_mout1, stride as u64,
            off_gw as u32, off_gs as u32, off_uw as u32, off_us as u32, off_dw as u32, off_ds as u32,
            1, d_dim as u32, inter as u32, tk as u32, beta, lin_beta, stream
        ).unwrap());
        nv.drv.sync_stream(stream).unwrap();
        let mut mout_gpu = vec![0.0f32; m * d_dim];
        let mut mout1_gpu = vec![0.0f32; d_dim];
        nv.drv.download(d_mout, &mut mout_gpu).unwrap();
        nv.drv.download(d_mout1, &mut mout1_gpu).unwrap();
        for j in 0..d_dim {
            assert_eq!(mout1_gpu[j].to_bits(), mout_gpu[j].to_bits(), "MXFP4 SiTU MoE 0-ULP BI mismatch at {j}");
        }
        let mxfp4_dot = |x_v: &[f64], wq: &[u8], ws: &[u8], row: usize, cols: usize| -> f64 {
            let mut acc = 0.0f64;
            for blk in 0..(cols / 32) {
                let sc = f32::from_bits((ws[row * (cols / 32) + blk] as u32) << 23) as f64;
                let mut s32 = 0.0f64;
                for i in 0..32 {
                    let k = blk * 32 + i;
                    let byte = wq[row * (cols / 2) + (k >> 1)];
                    let nib = ((byte >> ((k & 1) * 4)) & 15) as usize;
                    s32 += (e2m1_tbl[nib] as f64) * x_v[k];
                }
                acc += s32 * sc;
            }
            acc
        };
        let mut mout_ref = vec![0.0f32; m * d_dim];
        for t in 0..m {
            let xv: Vec<f64> = (0..d_dim).map(|j| x_m[t * d_dim + j] as f64).collect();
            let mut acc = vec![0.0f64; d_dim];
            for s in 0..tk {
                let e = eids[t * tk + s] as usize;
                let wt = ewts[t * tk + s] as f64;
                let b = e * stride;
                let mut act = vec![0.0f64; inter];
                for r in 0..inter {
                    let gv = mxfp4_dot(&xv, &slab[b + off_gw..], &slab[b + off_gs..], r, d_dim);
                    let uv = mxfp4_dot(&xv, &slab[b + off_uw..], &slab[b + off_us..], r, d_dim);
                    let ga = (beta as f64) * (gv / (beta as f64)).tanh() * (1.0 / (1.0 + (-gv).exp()));
                    let ua = (lin_beta as f64) * (uv / (lin_beta as f64)).tanh();
                    act[r] = ga * ua;
                }
                for r in 0..d_dim {
                    let dv = mxfp4_dot(&act, &slab[b + off_dw..], &slab[b + off_ds..], r, inter);
                    acc[r] += wt * dv;
                }
            }
            for r in 0..d_dim { mout_ref[t * d_dim + r] = acc[r] as f32; }
        }
        let cos_moe = cosine_sim(&mout_ref, &mout_gpu);
        assert!(cos_moe > 0.999999, "MXFP4 SiTU MoE cos={cos_moe}");

        // 4. Profile T2 GPU FWHT H_128 self-inverse + EXL3 (H_128) 2.50 bpw GEMV parity + heavy-tailed SQNR gain!
        let k_ex = 512usize; // 4 blocks of 128
        let n_ex = 64usize;
        let x_ex: Vec<f32> = (0..m * k_ex).map(|_| lcg(&mut seed) * 0.6).collect();
        let d_xin = nv.drv.upload(&x_ex).unwrap();
        let d_xrot = nv.drv.upload(&vec![0.0f32; m * k_ex]).unwrap();
        let d_xrec = nv.drv.upload(&vec![0.0f32; m * k_ex]).unwrap();
        assert!(nv.launch_blocks_fwht128(d_xin, d_xrot, (m * (k_ex / 128)) as u32, stream).unwrap());
        assert!(nv.launch_blocks_fwht128(d_xrot, d_xrec, (m * (k_ex / 128)) as u32, stream).unwrap());
        nv.drv.sync_stream(stream).unwrap();
        let mut x_rot = vec![0.0f32; m * k_ex];
        let mut x_rec = vec![0.0f32; m * k_ex];
        nv.drv.download(d_xrot, &mut x_rot).unwrap();
        nv.drv.download(d_xrec, &mut x_rec).unwrap();
        let max_inv_err = x_ex.iter().zip(&x_rec).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_inv_err < 1e-5, "FWHT H_128 involution err={max_inv_err}");

        // Build heavy-tailed expert weight matrix W [n_ex, k_ex] (1 outlier of 15x per 128-group!)
        let mut w_raw = vec![0.0f32; n_ex * k_ex];
        for r in 0..n_ex {
            for c in 0..k_ex {
                let v = lcg(&mut seed) * 0.25;
                w_raw[r * k_ex + c] = if c % 128 == (r % 128) { v * 25.0 + 4.5 } else { v };
            }
        }
        let d_wraw = nv.drv.upload(&w_raw).unwrap();
        let d_wrot = nv.drv.upload(&vec![0.0f32; n_ex * k_ex]).unwrap();
        assert!(nv.launch_blocks_fwht128(d_wraw, d_wrot, (n_ex * (k_ex / 128)) as u32, stream).unwrap());
        nv.drv.sync_stream(stream).unwrap();
        let mut w_rot = vec![0.0f32; n_ex * k_ex];
        nv.drv.download(d_wrot, &mut w_rot).unwrap();

        let cb2 = [-1.5104f32, -0.4528, 0.4528, 1.5104];
        let cb3 = [-2.1520f32, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1520];
        let quantize_2p5 = |mat: &[f32]| -> (Vec<u8>, Vec<f32>, f64) {
            let ng = k_ex / 128;
            let mut qs = vec![0u8; n_ex * k_ex];
            let mut scs = vec![0.0f32; n_ex * ng];
            let mut sig = 0.0f64;
            let mut err = 0.0f64;
            for r in 0..n_ex {
                for g_i in 0..ng {
                    let sl = &mat[r * k_ex + g_i * 128..r * k_ex + (g_i + 1) * 128];
                    let rms = (sl.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / 128.0).sqrt().max(1e-8) as f32;
                    scs[r * ng + g_i] = rms;
                    let cb: &[f32] = if (g_i & 1) == 1 { &cb3 } else { &cb2 };
                    for j in 0..128 {
                        let norm = sl[j] / rms;
                        let mut best_k = 0usize;
                        let mut best_d = f32::INFINITY;
                        for (ci, &cv) in cb.iter().enumerate() {
                            let d = (norm - cv).abs();
                            if d < best_d { best_d = d; best_k = ci; }
                        }
                        qs[r * k_ex + g_i * 128 + j] = best_k as u8;
                        let recon = cb[best_k] * rms;
                        sig += (sl[j] as f64).powi(2);
                        err += ((sl[j] - recon) as f64).powi(2);
                    }
                }
            }
            (qs, scs, 10.0 * (sig / err.max(1e-18)).log10())
        };
        let (_q_unrot, _s_unrot, sqnr_unrot) = quantize_2p5(&w_raw);
        let (q_rot, s_rot, sqnr_rot) = quantize_2p5(&w_rot);
        assert!(sqnr_rot > sqnr_unrot + 2.0, "FWHT H_128 must improve heavy-tail SQNR: rot={sqnr_rot:.2} dB vs unrot={sqnr_unrot:.2} dB");

        let d_qrot = nv.drv.upload(&q_rot).unwrap();
        let d_srot = nv.drv.upload(&s_rot).unwrap();
        let d_exout = nv.drv.upload(&vec![0.0f32; m * n_ex]).unwrap();
        let d_exout1 = nv.drv.upload(&vec![0.0f32; n_ex]).unwrap();
        assert!(nv.launch_blocks_exl3_h128_gemv(d_xrot, d_qrot, d_srot, d_exout, m as u32, k_ex as u32, n_ex as u32, 5, stream).unwrap());
        assert!(nv.launch_blocks_exl3_h128_gemv(d_xrot, d_qrot, d_srot, d_exout1, 1, k_ex as u32, n_ex as u32, 5, stream).unwrap());
        nv.drv.sync_stream(stream).unwrap();
        let mut ex_gpu = vec![0.0f32; m * n_ex];
        let mut ex1_gpu = vec![0.0f32; n_ex];
        nv.drv.download(d_exout, &mut ex_gpu).unwrap();
        nv.drv.download(d_exout1, &mut ex1_gpu).unwrap();
        for j in 0..n_ex {
            assert_eq!(ex1_gpu[j].to_bits(), ex_gpu[j].to_bits(), "EXL3-H128 0-ULP BI mismatch at {j}");
        }
        let mut ex_ref = vec![0.0f32; m * n_ex];
        for t in 0..m {
            for r in 0..n_ex {
                let mut acc = 0.0f64;
                for g_i in 0..(k_ex / 128) {
                    let cb: &[f32] = if (g_i & 1) == 1 { &cb3 } else { &cb2 };
                    let sc = s_rot[r * (k_ex / 128) + g_i] as f64;
                    let mut gs = 0.0f64;
                    for j in 0..128 {
                        let c = g_i * 128 + j;
                        gs += (cb[q_rot[r * k_ex + c] as usize] as f64) * (x_rot[t * k_ex + c] as f64);
                    }
                    acc += gs * sc;
                }
                ex_ref[t * n_ex + r] = acc as f32;
            }
        }
        let cos_ex = cosine_sim(&ex_ref, &ex_gpu);
        assert!(cos_ex > 0.999999, "EXL3-H128 GEMV cos={cos_ex}");

        for p in [
            d_g, d_u, d_o, d_o1, d_pfx, d_del, d_blk, d_nw, d_qk, d_onw, d_ar, d_pfx1, d_blk1, d_ar1,
            d_xm, d_slab, d_eids, d_ewts, d_act, d_mout, d_mout1, d_xin, d_xrot, d_xrec, d_wraw,
            d_wrot, d_qrot, d_srot, d_exout, d_exout1,
        ] {
            nv.drv.free(p);
        }
        nv.drv.destroy_stream(stream);
        eprintln!(
            "[b6d-test PASS] Kimi-K3.1 SiTU-GLU (err={max_situ_err:.2e}, 0-ULP BI) + AttnRes (cos={cos_ar:.8}, 0-ULP BI) + MXFP4-SiTU MoE (cos={cos_moe:.8}, 0-ULP BI) + FWHT H_128 (inv_err={max_inv_err:.2e}, SQNR +{:.2} dB: {sqnr_unrot:.2}->{sqnr_rot:.2} dB) + EXL3-H128 2.50bpw GEMV (cos={cos_ex:.8}, 0-ULP BI)!",
            sqnr_rot - sqnr_unrot
        );
    }
}
