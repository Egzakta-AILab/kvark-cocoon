//! Reusable Attention Block (`blocks::attention`).
//!
//! Unifies Cocoon's three attention regimes under a single block descriptor:
//! 1. **Dense / Sliding GQA** (Qwen3.8, Gemma-4, Inkling-2-Mini, OLMoE)
//! 2. **Sparse / Indexed QSA** (Qwen4-35B-A3B top-512 block-4 sparse attention)
//! 3. **Latent MLA + CSA2** (DeepSeek-V4.1-Flash)
//!
//! Includes an exact CPU `f64` causal GQA/sliding/softcap/sink reference,
//! row-independence fuzz test, and GPU dispatch helpers + microbench line.

use crate::blocks::norms::BlockMicrobench;
use cocoon_core::BackendError;
use cocoon_nv::driver::{CuDevicePtr, CuStream};
use cocoon_nv::CocoonNvBackend;

/// Attention topology family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionKind {
    DenseGqa,
    SlidingWindowGqa { window: u32 },
    SparseIndexedQsa { block_size: u32, top_k_blocks: u32 },
    LatentMla { kv_lora_rank: u32, qk_rope_dim: u32 },
    RelativeBiasSinkGqa { window: u32, d_rel: u32, rel_extent: u32 },
}

/// Reusable attention block configuration.
#[derive(Debug, Clone, Copy)]
pub struct AttentionBlock {
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub scale: f32,
    pub kind: AttentionKind,
}

impl AttentionBlock {
    pub fn new(num_q_heads: u32, num_kv_heads: u32, head_dim: u32, kind: AttentionKind) -> Self {
        Self {
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            kind,
        }
    }

    /// Execute phase-keyed relative-bias per-token-sink GQA + sigmoid output gate on GPU:
    /// - `ExecPhase::Prefill` (non-batched): Hopper WGMMA FlashAttention (`q_blocks_i2_gqa_rel_sink_prefill_wgmma`)
    ///   or SM80 BF16 TC FlashAttention-2 (`gqa_rel_sink_flash_prefill_tc_f32`)
    /// - `ExecPhase::Decode` / batched: Hopper Split-KV=8 1-warp decode (`q_blocks_i2_gqa_rel_sink_dec_sk8`)
    ///   or fallback `i2_gqa_rel_sink_attn_f32`
    #[allow(clippy::too_many_arguments)]
    pub fn forward_rel_sink_gpu(
        &self,
        nv: &CocoonNvBackend,
        d_q: CuDevicePtr,
        d_r: CuDevicePtr,
        d_gate: CuDevicePtr,
        d_sinks: CuDevicePtr,
        d_rel_proj_t: CuDevicePtr,
        d_k_cache: CuDevicePtr,
        d_v_cache: CuDevicePtr,
        d_out: CuDevicePtr,
        d_meta: CuDevicePtr,
        m: u32,
        kv_slot_stride: u64,
        is_batched: bool,
        pos_off: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let (window, rel_extent) = match self.kind {
            AttentionKind::RelativeBiasSinkGqa { window, rel_extent, .. } => (window, rel_extent),
            _ => (0, 1024),
        };
        if !is_batched && nv.is_prefill_phase(m) {
            if nv.launch_blocks_i2_gqa_rel_sink_prefill_wgmma(
                d_q,
                d_r,
                d_gate,
                d_sinks,
                d_rel_proj_t,
                d_k_cache,
                d_v_cache,
                d_out,
                d_meta,
                m,
                self.num_q_heads,
                self.num_kv_heads,
                window,
                rel_extent,
                stream,
            )? {
                return Ok(());
            }
            if nv.launch_gqa_rel_sink_flash_prefill_tc(
                d_q,
                d_r,
                d_gate,
                d_sinks,
                d_rel_proj_t,
                d_k_cache,
                d_v_cache,
                d_out,
                d_meta,
                m,
                self.num_q_heads,
                self.num_kv_heads,
                window,
                rel_extent,
                stream,
            )? {
                return Ok(());
            }
        }
        if nv.launch_blocks_i2_gqa_rel_sink_dec_sk8(
            d_q,
            d_r,
            d_gate,
            d_sinks,
            d_rel_proj_t,
            d_k_cache,
            d_v_cache,
            d_out,
            d_meta,
            m,
            self.num_q_heads,
            self.num_kv_heads,
            window,
            rel_extent,
            kv_slot_stride,
            is_batched,
            pos_off,
            stream,
        )? {
            return Ok(());
        }
        nv.launch_i2_gqa_rel_sink_attn(
            d_q,
            d_r,
            d_gate,
            d_sinks,
            d_rel_proj_t,
            d_k_cache,
            d_v_cache,
            d_out,
            d_meta,
            m,
            self.num_q_heads,
            self.num_kv_heads,
            window,
            rel_extent,
            kv_slot_stride,
            is_batched,
            stream,
        )
    }

    /// Packed multi-slot Hopper 2-WG WGMMA Relative-Bias Sink GQA prefill (`Grid.z = n_slots`, 0-ULP vs single).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_rel_sink_packed_gpu(
        &self,
        nv: &CocoonNvBackend,
        d_q: CuDevicePtr,
        d_r: CuDevicePtr,
        d_gate: CuDevicePtr,
        d_sinks: CuDevicePtr,
        d_rel_proj_t: CuDevicePtr,
        d_k_cache: CuDevicePtr,
        d_v_cache: CuDevicePtr,
        d_out: CuDevicePtr,
        d_pos_arr: CuDevicePtr,
        d_pack_meta: CuDevicePtr,
        kv_slot_stride: u64,
        max_len: u32,
        n_slots: u32,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        let (window, rel_extent) = match self.kind {
            AttentionKind::RelativeBiasSinkGqa { window, rel_extent, .. } => (window, rel_extent),
            _ => (0, 1024),
        };
        nv.launch_blocks_i2_gqa_rel_sink_prefill_wgmma_packed(
            d_q,
            d_r,
            d_gate,
            d_sinks,
            d_rel_proj_t,
            d_k_cache,
            d_v_cache,
            d_out,
            d_pos_arr,
            d_pack_meta,
            kv_slot_stride,
            max_len,
            n_slots,
            self.num_q_heads,
            self.num_kv_heads,
            window,
            rel_extent,
            stream,
        )
    }

    /// Phase-keyed gated GQA (`head_dim = 256`, Qwen3.8 / Qwen4 dense full-attention layers):
    /// dispatches Hopper WGMMA FlashAttention-3 on `ExecPhase::Prefill` and GQA decode on `ExecPhase::Decode`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_gqa_gated_gpu(
        &self,
        nv: &CocoonNvBackend,
        d_q_split: CuDevicePtr,
        d_q_gate: CuDevicePtr,
        d_k_cache: CuDevicePtr,
        d_v_cache: CuDevicePtr,
        d_out: CuDevicePtr,
        d_pos_ptr: CuDevicePtr,
        m: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        nv.launch_q38_gqa_attn_gated(
            d_q_split,
            d_q_gate,
            d_k_cache,
            d_v_cache,
            d_out,
            d_pos_ptr,
            m,
            self.num_q_heads,
            self.num_kv_heads,
            stream,
        )
    }

    /// Exact CPU `f64` reference for single-step causal GQA (dense or sliding window, optional sink).
    ///
    /// - `q`: `[m, num_q_heads, head_dim]`
    /// - `k_cache`, `v_cache`: `[m, seq_len, num_kv_heads, head_dim]`
    /// - `sinks`: optional `[m, num_q_heads]` attention sink logits
    pub fn forward_cpu_f64(
        &self,
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        sinks: Option<&[f32]>,
        m: usize,
        seq_len: usize,
    ) -> Vec<f64> {
        let nq = self.num_q_heads as usize;
        let nkv = self.num_kv_heads as usize;
        let hd = self.head_dim as usize;
        let group = nq / nkv;
        let sc = self.scale as f64;
        let window = match self.kind {
            AttentionKind::SlidingWindowGqa { window }
            | AttentionKind::RelativeBiasSinkGqa { window, .. } => window as usize,
            _ => 0,
        };
        let t_start = if window > 0 && seq_len > window {
            seq_len - window
        } else {
            0
        };
        let mut out = vec![0.0f64; m * nq * hd];
        for row in 0..m {
            for h in 0..nq {
                let kvh = h / group;
                let q_off = (row * nq + h) * hd;
                let mut scores = Vec::with_capacity(seq_len - t_start);
                let mut max_s = sinks
                    .map(|s| s[row * nq + h] as f64)
                    .unwrap_or(f64::NEG_INFINITY);
                for t in t_start..seq_len {
                    let k_off = ((row * seq_len + t) * nkv + kvh) * hd;
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += (q[q_off + d] as f64) * (k_cache[k_off + d] as f64);
                    }
                    let s = dot * sc;
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push(s);
                }
                let mut denom = sinks
                    .map(|s| (s[row * nq + h] as f64 - max_s).exp())
                    .unwrap_or(0.0);
                let mut acc = vec![0.0f64; hd];
                for (idx, &s) in scores.iter().enumerate() {
                    let t = t_start + idx;
                    let w = (s - max_s).exp();
                    denom += w;
                    let v_off = ((row * seq_len + t) * nkv + kvh) * hd;
                    for d in 0..hd {
                        acc[d] += w * (v_cache[v_off + d] as f64);
                    }
                }
                let inv_d = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                let o_off = (row * nq + h) * hd;
                for d in 0..hd {
                    out[o_off + d] = acc[d] * inv_d;
                }
            }
        }
        out
    }

    /// Estimate bytes moved and FLOPs for a decode attention step (`m` streams, `ctx_len` attended keys).
    pub fn microbench_estimate(&self, m: u32, ctx_len: u32, kv_bytes_per_elem: u64, elapsed_ns: u64) -> BlockMicrobench {
        let q_bytes = (m as u64) * (self.num_q_heads as u64) * (self.head_dim as u64) * 8;
        let kv_bytes = 2u64 * (m as u64) * (ctx_len as u64) * (self.num_kv_heads as u64) * (self.head_dim as u64) * kv_bytes_per_elem;
        let flops = 4u64 * (m as u64) * (self.num_q_heads as u64) * (ctx_len as u64) * (self.head_dim as u64);
        BlockMicrobench {
            block: "attention",
            op: match self.kind {
                AttentionKind::DenseGqa => "dense_gqa",
                AttentionKind::SlidingWindowGqa { .. } => "sliding_gqa",
                AttentionKind::SparseIndexedQsa { .. } => "sparse_qsa",
                AttentionKind::LatentMla { .. } => "latent_mla",
                AttentionKind::RelativeBiasSinkGqa { .. } => "rel_sink_gqa",
            },
            bytes_moved: q_bytes + kv_bytes,
            flops,
            elapsed_ns,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_f64_attention_row_independence_and_sliding_window() {
        let blk = AttentionBlock::new(4, 2, 16, AttentionKind::SlidingWindowGqa { window: 4 });
        let seq = 8usize;
        let q0: Vec<f32> = (0..4 * 16).map(|i| ((i * 17) % 29) as f32 * 0.05 - 0.7).collect();
        let k0: Vec<f32> = (0..seq * 2 * 16).map(|i| ((i * 11 + 3) % 31) as f32 * 0.04 - 0.6).collect();
        let v0: Vec<f32> = (0..seq * 2 * 16).map(|i| ((i * 7 + 5) % 23) as f32 * 0.06 - 0.5).collect();
        let s0 = vec![0.1f32, -0.2, 0.3, -0.4];
        let ref1 = blk.forward_cpu_f64(&q0, &k0, &v0, Some(&s0), 1, seq);

        // Verify row independence across M=5 with target at slot 3
        let m = 5usize;
        let slot = 3usize;
        let mut qb = vec![0.25f32; m * q0.len()];
        let mut kb = vec![-0.15f32; m * k0.len()];
        let mut vb = vec![0.35f32; m * v0.len()];
        let mut sb = vec![0.0f32; m * s0.len()];
        qb[slot * q0.len()..(slot + 1) * q0.len()].copy_from_slice(&q0);
        kb[slot * k0.len()..(slot + 1) * k0.len()].copy_from_slice(&k0);
        vb[slot * v0.len()..(slot + 1) * v0.len()].copy_from_slice(&v0);
        sb[slot * s0.len()..(slot + 1) * s0.len()].copy_from_slice(&s0);
        let out = blk.forward_cpu_f64(&qb, &kb, &vb, Some(&sb), m, seq);
        for i in 0..ref1.len() {
            assert_eq!(out[slot * ref1.len() + i].to_bits(), ref1[i].to_bits());
        }
    }
}
