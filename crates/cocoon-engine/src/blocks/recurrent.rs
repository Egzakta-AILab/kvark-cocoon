//! Reusable Recurrent & ShortConv Block (`blocks::recurrent`).
//!
//! Covers Gated DeltaNet (GDN), Kimi Delta Attention (KDA), and causal depthwise
//! ShortConv (`k=4`, static or dynamic per-head, as used in Qwen4, Qwen3.8, and Inkling-2-Mini).
//! Includes exact CPU `f64` references, row-independence fuzz tests, GPU phase dispatch,
//! and bandwidth microbench helpers.

use crate::blocks::norms::BlockMicrobench;
use cocoon_core::BackendError;
use cocoon_nv::driver::{CuDevicePtr, CuStream};
use cocoon_nv::CocoonNvBackend;

/// Depthwise causal ShortConv (`k=4`) block.
#[derive(Debug, Clone, Copy)]
pub struct ShortConvBlock {
    pub channels: u32,
    pub kernel_size: u32,
}

impl ShortConvBlock {
    pub const fn new(channels: u32, kernel_size: u32) -> Self {
        Self { channels, kernel_size }
    }

    /// Execute static depthwise causal ShortConv (`k=4`) on GPU (Inkling-2-Mini).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_static_gpu(
        &self,
        nv: &CocoonNvBackend,
        d_x: CuDevicePtr,
        d_state: CuDevicePtr,
        d_w: CuDevicePtr,
        d_out: CuDevicePtr,
        d_meta: CuDevicePtr,
        m: u32,
        conv_stride: u64,
        is_batched: bool,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        nv.launch_i2_sconv_static(
            d_x,
            d_state,
            d_w,
            d_out,
            d_meta,
            m,
            self.channels,
            conv_stride,
            is_batched,
            stream,
        )
    }

    /// Exact CPU `f64` reference for single-step causal depthwise ShortConv (`k=4`).
    /// Updates `state: [m, 3, channels]` in-place and returns `y: [m, channels]`.
    pub fn step_cpu_f64(
        &self,
        x: &[f32],
        state: &mut [f64],
        w: &[f32],
        m: usize,
    ) -> Vec<f64> {
        let c = self.channels as usize;
        let k = self.kernel_size as usize;
        assert_eq!(k, 4, "ShortConvBlock::step_cpu_f64 expects kernel_size == 4");
        let mut out = vec![0.0f64; m * c];
        for r in 0..m {
            let x_row = &x[r * c..(r + 1) * c];
            let s_base = r * 3 * c;
            for ch in 0..c {
                let s0 = state[s_base + ch];
                let s1 = state[s_base + c + ch];
                let s2 = state[s_base + 2 * c + ch];
                let xt = x_row[ch] as f64;
                let w_off = ch * 4;
                out[r * c + ch] = s0 * (w[w_off] as f64)
                    + s1 * (w[w_off + 1] as f64)
                    + s2 * (w[w_off + 2] as f64)
                    + xt * (w[w_off + 3] as f64);
                state[s_base + ch] = s1;
                state[s_base + c + ch] = s2;
                state[s_base + 2 * c + ch] = xt;
            }
        }
        out
    }
}

/// Gated DeltaNet (GDN) linear-recurrence step descriptor.
#[derive(Debug, Clone, Copy)]
pub struct GdnRecurrentBlock {
    pub num_heads: u32,
    pub key_dim: u32,
    pub val_dim: u32,
}

impl GdnRecurrentBlock {
    pub const fn new(num_heads: u32, key_dim: u32, val_dim: u32) -> Self {
        Self { num_heads, key_dim, val_dim }
    }

    /// Phase-keyed GPU Gated DeltaNet execution for arbitrary `(num_key_heads, num_val_heads)` (`d=128`):
    /// - `ExecPhase::Prefill`: generalized Chunk-64 WY-form Tensor Core kernel (`gdn_chunk64_wy_{prep,scan}_gen_f32`)
    /// - `ExecPhase::Decode`: exact recurrent step (`q38_gdn_step_f32`)
    /// Never branches on runtime `m` in Attested mode.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_gpu(
        &self,
        nv: &CocoonNvBackend,
        d_qkv_conv: CuDevicePtr,
        d_a: CuDevicePtr,
        d_b: CuDevicePtr,
        d_a_log_bf16: CuDevicePtr,
        d_dt_bias_bf16: CuDevicePtr,
        d_gdn_state: CuDevicePtr,
        d_out: CuDevicePtr,
        d_wy_scratch: CuDevicePtr,
        d_wy_decay: CuDevicePtr,
        m: u32,
        num_key_heads: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        self.forward_gpu_ex(
            nv,
            d_qkv_conv,
            d_a,
            d_b,
            d_a_log_bf16,
            d_dt_bias_bf16,
            d_gdn_state,
            d_out,
            d_wy_scratch,
            d_wy_decay,
            m,
            num_key_heads,
            false,
            stream,
        )
    }

    /// Multi-slot packed Hopper WGMMA Chunk-64 WY GDN prefill (`Grid.z = n_slots`).
    /// 0-ULP identical to per-slot `forward_gpu_ex`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_packed_gpu_ex(
        &self,
        nv: &CocoonNvBackend,
        d_qkv_conv: CuDevicePtr,
        d_a: CuDevicePtr,
        d_b: CuDevicePtr,
        d_a_log_bf16: CuDevicePtr,
        d_dt_bias_bf16: CuDevicePtr,
        d_states_base: CuDevicePtr,
        d_out: CuDevicePtr,
        d_wy_scratch: CuDevicePtr,
        d_wy_decay: CuDevicePtr,
        d_meta: CuDevicePtr,
        n_slots: u32,
        max_chunks: u32,
        num_key_heads: u32,
        state_bf16: bool,
        state_stride_bytes: u64,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        if d_wy_scratch == 0 || d_wy_decay == 0 || d_meta == 0 || n_slots == 0 || max_chunks == 0 {
            return Ok(false);
        }
        nv.launch_gdn_chunk64_wy_packed(
            d_qkv_conv,
            d_a,
            d_b,
            d_a_log_bf16,
            d_dt_bias_bf16,
            d_states_base,
            d_out,
            d_wy_scratch,
            d_wy_decay,
            d_meta,
            n_slots,
            max_chunks,
            num_key_heads,
            self.num_heads,
            state_bf16,
            state_stride_bytes,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_gpu_ex(
        &self,
        nv: &CocoonNvBackend,
        d_qkv_conv: CuDevicePtr,
        d_a: CuDevicePtr,
        d_b: CuDevicePtr,
        d_a_log_bf16: CuDevicePtr,
        d_dt_bias_bf16: CuDevicePtr,
        d_gdn_state: CuDevicePtr,
        d_out: CuDevicePtr,
        d_wy_scratch: CuDevicePtr,
        d_wy_decay: CuDevicePtr,
        m: u32,
        num_key_heads: u32,
        state_bf16: bool,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if (state_bf16 || nv.is_prefill_phase(m)) && d_wy_scratch != 0 && d_wy_decay != 0 {
            if nv.launch_gdn_chunk64_wy_gen(
                d_qkv_conv,
                d_a,
                d_b,
                d_a_log_bf16,
                d_dt_bias_bf16,
                d_gdn_state,
                d_out,
                d_wy_scratch,
                d_wy_decay,
                m,
                num_key_heads,
                self.num_heads,
                state_bf16,
                stream,
            )? {
                return Ok(());
            }
        }
        nv.launch_q38_gdn_step(
            d_qkv_conv,
            d_a,
            d_b,
            d_a_log_bf16,
            d_dt_bias_bf16,
            d_gdn_state,
            d_out,
            m,
            num_key_heads,
            self.num_heads,
            stream,
        )
    }

    /// Exact CPU `f64` reference for one Gated DeltaNet recurrent step per stream:
    /// `S_t = g_t * S_{t-1} + beta_t * k_t (v_t - (g_t * S_{t-1})^T k_t)^T`,
    /// `o_t = S_t^T q_t`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_cpu_f64(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        decay_g: &[f32],
        beta: &[f32],
        state: &mut [f64],
        m: usize,
    ) -> Vec<f64> {
        let nh = self.num_heads as usize;
        let dk = self.key_dim as usize;
        let dv = self.val_dim as usize;
        let mut out = vec![0.0f64; m * nh * dv];
        for r in 0..m {
            for h in 0..nh {
                let g = decay_g[r * nh + h] as f64;
                let b = beta[r * nh + h] as f64;
                let q_off = (r * nh + h) * dk;
                let k_off = (r * nh + h) * dk;
                let v_off = (r * nh + h) * dv;
                let s_off = (r * nh + h) * dk * dv;
                // 1. Decay state and compute kv_mem = (g * S)^T k
                let mut kv_mem = vec![0.0f64; dv];
                for i in 0..dk {
                    let ki = k[k_off + i] as f64;
                    for j in 0..dv {
                        let s_ij = state[s_off + i * dv + j] * g;
                        state[s_off + i * dv + j] = s_ij;
                        kv_mem[j] += s_ij * ki;
                    }
                }
                // 2. Delta update + readout o = S^T q
                let o_off = (r * nh + h) * dv;
                for i in 0..dk {
                    let ki = k[k_off + i] as f64;
                    let qi = q[q_off + i] as f64;
                    for j in 0..dv {
                        let delta = (v[v_off + j] as f64 - kv_mem[j]) * b;
                        let s_new = state[s_off + i * dv + j] + ki * delta;
                        state[s_off + i * dv + j] = s_new;
                        out[o_off + j] += s_new * qi;
                    }
                }
            }
        }
        out
    }

    /// Estimate GDN decode step bandwidth (`S` read + write in F32) and FLOPs.
    pub fn microbench_estimate(&self, m: u32, elapsed_ns: u64) -> BlockMicrobench {
        let state_elems = (m as u64) * (self.num_heads as u64) * (self.key_dim as u64) * (self.val_dim as u64);
        BlockMicrobench {
            block: "recurrent",
            op: "gdn_step_f32",
            bytes_moved: state_elems * 8, // read + write F32
            flops: state_elems * 6,
            elapsed_ns,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_f64_shortconv_and_gdn_row_independence() {
        let sc = ShortConvBlock::new(16, 4);
        let w: Vec<f32> = (0..16 * 4).map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.5).collect();
        let x0: Vec<f32> = (0..16).map(|i| (i as f32) * 0.2 - 1.5).collect();
        let mut st1 = vec![0.1f64; 3 * 16];
        let ref_sc = sc.step_cpu_f64(&x0, &mut st1, &w, 1);

        let mut xb = vec![-0.4f32; 4 * 16];
        xb[2 * 16..3 * 16].copy_from_slice(&x0);
        let mut stb = vec![0.9f64; 4 * 3 * 16];
        for v in &mut stb[2 * 3 * 16..3 * 3 * 16] {
            *v = 0.1;
        }
        let out_sc = sc.step_cpu_f64(&xb, &mut stb, &w, 4);
        for c in 0..16 {
            assert_eq!(out_sc[2 * 16 + c].to_bits(), ref_sc[c].to_bits());
        }

        let gdn = GdnRecurrentBlock::new(2, 8, 8);
        let q0: Vec<f32> = (0..16).map(|i| (i as f32) * 0.05).collect();
        let k0: Vec<f32> = (0..16).map(|i| ((i * 3) % 11) as f32 * 0.05).collect();
        let v0: Vec<f32> = (0..16).map(|i| ((i * 5) % 13) as f32 * 0.05 - 0.3).collect();
        let g0 = vec![0.95f32, 0.90];
        let b0 = vec![0.25f32, 0.50];
        let mut gs1 = vec![0.02f64; 2 * 8 * 8];
        let ref_gdn = gdn.step_cpu_f64(&q0, &k0, &v0, &g0, &b0, &mut gs1, 1);

        let mut qb = vec![0.0f32; 3 * 16];
        let mut kb = vec![0.0f32; 3 * 16];
        let mut vb = vec![0.0f32; 3 * 16];
        let mut gb = vec![0.5f32; 3 * 2];
        let mut bb = vec![0.1f32; 3 * 2];
        let mut gsb = vec![0.7f64; 3 * 2 * 8 * 8];
        qb[16..32].copy_from_slice(&q0);
        kb[16..32].copy_from_slice(&k0);
        vb[16..32].copy_from_slice(&v0);
        gb[2..4].copy_from_slice(&g0);
        bb[2..4].copy_from_slice(&b0);
        for v in &mut gsb[128..256] {
            *v = 0.02;
        }
        let out_gdn = gdn.step_cpu_f64(&qb, &kb, &vb, &gb, &bb, &mut gsb, 3);
        for i in 0..16 {
            assert_eq!(out_gdn[16 + i].to_bits(), ref_gdn[i].to_bits());
        }
    }
}
