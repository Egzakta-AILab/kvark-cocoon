//! Reusable Dense Linear & Fused SwiGLU MLP Block (`blocks::dense`).
//!
//! Centralizes phase-keyed dense projections (BF16, FP8-b128, NVFP4-g16) and
//! Hopper fused WGMMA SwiGLU MLPs (`gate + up` prequant reuse + fused
//! `swiglu_quant_f32_to_fp8_b128` + `down`) so every model family shares one
//! optimized, batch-invariant dense fast path.
//!
//! Includes exact CPU `f64` reference, row-independence test, and microbench helper.

use crate::blocks::norms::BlockMicrobench;
use crate::qwen4::DenseWeight;
use cocoon_core::BackendError;
use cocoon_nv::driver::{CuDevicePtr, CuStream};
use cocoon_nv::CocoonNvBackend;

/// Reusable dense linear projection block (`Y = X W^T`, `[M, K] -> [M, N]`).
#[derive(Debug, Clone, Copy)]
pub struct DenseLinearBlock {
    pub in_dim: u32,
    pub out_dim: u32,
}

impl DenseLinearBlock {
    pub const fn new(in_dim: u32, out_dim: u32) -> Self {
        Self { in_dim, out_dim }
    }

    /// Execute phase-keyed linear projection on GPU (BF16, FP8-b128, or NVFP4-g16).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_gpu(
        &self,
        nv: &CocoonNvBackend,
        d_x: CuDevicePtr,
        w: DenseWeight,
        d_out: CuDevicePtr,
        m: u32,
        reuse_prequant: bool,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        self.forward_gpu_ktree(nv, d_x, w, d_out, m, reuse_prequant, None, 0, 0, stream)
    }

    /// Phase-keyed linear projection with optional Blackwell/Ada native FP8 `m16n8k32`
    /// canonical K-tree dispatch (`n_chunks in {1, 2, 4, 8}`, 0-ULP `decode == prefill` & `TP=1..8`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_gpu_ktree(
        &self,
        nv: &CocoonNvBackend,
        d_x: CuDevicePtr,
        w: DenseWeight,
        d_out: CuDevicePtr,
        m: u32,
        reuse_prequant: bool,
        ktree_chunks: Option<u32>,
        d_chunk_scratch: CuDevicePtr,
        chunk_scratch_bytes: usize,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if let (Some(nc), DenseWeight::Fp8 { d_w, d_s }) = (ktree_chunks, w) {
            if !nv.use_hopper_wgmma
                && nv.launch_sm120_fp8_ktree_gemm(
                    d_x,
                    d_w,
                    d_s,
                    d_out,
                    m,
                    self.out_dim,
                    self.in_dim,
                    nc,
                    reuse_prequant,
                    d_chunk_scratch,
                    chunk_scratch_bytes,
                    stream,
                )?
            {
                return Ok(());
            }
        }
        match w {
            DenseWeight::Bf16(dw) => {
                nv.launch_q4_bf16_gemm_m8(d_x, dw, d_out, m, self.out_dim, self.in_dim, stream)
            }
            DenseWeight::Fp8 { d_w, d_s } => nv.launch_q4_fp8_gemm_m8_accum_preq(
                d_x,
                d_w,
                d_s,
                d_out,
                0,
                m,
                self.out_dim,
                self.in_dim,
                reuse_prequant,
                stream,
            ),
            DenseWeight::NvFp4 { d_w, d_s, scale2 } => nv.launch_q4_nvfp4_gemm_m8_accum_preq(
                d_x,
                d_w,
                d_s,
                scale2,
                d_out,
                0,
                m,
                self.out_dim,
                self.in_dim,
                reuse_prequant,
                stream,
            ),
            DenseWeight::Gguf { d_w, ty } => nv.launch_q4_gguf_gemm(
                d_x,
                d_w,
                ty,
                d_out,
                0,
                m,
                self.out_dim,
                self.in_dim,
                false,
                stream,
            ),
        }
    }

    /// Generalized small-N (`1 <= N <= 64`, `K % 64 == 0`) BF16 projection (1 or 2 matrices).
    /// Dispatches to Hopper WGMMA (`q_blocks_bf16_smalln_wgmma_64x64`) when eligible,
    /// eliminating scalar `smalln_prefill` launches across all model families.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_smalln_pair_bf16_gpu(
        nv: &CocoonNvBackend,
        d_x: CuDevicePtr,
        d_wa: CuDevicePtr,
        d_oa: CuDevicePtr,
        d_wb: CuDevicePtr,
        d_ob: CuDevicePtr,
        m: u32,
        n: u32,
        k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if nv.launch_blocks_bf16_smalln_wgmma(d_x, d_wa, d_oa, d_wb, d_ob, m, n, k, stream)? {
            return Ok(());
        }
        if nv.launch_sm120_bf16_ab_pair_prefill(d_x, d_wa, d_oa, d_wb, d_ob, m, n, k, stream)? {
            return Ok(());
        }
        if d_wb != 0 && m <= 32 && nv.launch_q4_bf16_gemm_ab_pair(d_x, d_wa, d_oa, n, d_wb, d_ob, n, m, k, stream)? {
            return Ok(());
        }
        nv.launch_q4_bf16_gemm_m8(d_x, d_wa, d_oa, m, n, k, stream)?;
        if d_wb != 0 {
            nv.launch_q4_bf16_gemm_m8(d_x, d_wb, d_ob, m, n, k, stream)?;
        }
        Ok(())
    }

    /// Fused 2- or 3-matrix projection sharing input `d_x` (FP8-b128 Hopper 4-stage multi-decode
    /// in decode phase; shared `reuse_prequant` in prefill or non-Hopper).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_multi3_gpu(
        nv: &CocoonNvBackend,
        d_x: CuDevicePtr,
        w0: DenseWeight,
        d_o0: CuDevicePtr,
        n0: u32,
        w1: DenseWeight,
        d_o1: CuDevicePtr,
        n1: u32,
        w2: Option<(DenseWeight, CuDevicePtr, u32)>,
        m: u32,
        k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        Self::forward_multi3_gpu_preq(nv, d_x, w0, d_o0, n0, w1, d_o1, n1, w2, m, k, false, stream)
    }

    /// Same as `forward_multi3_gpu`, optionally reusing FP8-b128 pre-quantized `(d_wgmma_xq, d_wgmma_xs)`
    /// already produced by a fused RMSNorm+Quant kernel.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_multi3_gpu_preq(
        nv: &CocoonNvBackend,
        d_x: CuDevicePtr,
        w0: DenseWeight,
        d_o0: CuDevicePtr,
        n0: u32,
        w1: DenseWeight,
        d_o1: CuDevicePtr,
        n1: u32,
        w2: Option<(DenseWeight, CuDevicePtr, u32)>,
        m: u32,
        k: u32,
        reuse_prequant: bool,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        Self::forward_multi3_gpu_preq_ktree(
            nv, d_x, w0, d_o0, n0, w1, d_o1, n1, w2, m, k, reuse_prequant, None, 0, 0, stream,
        )
    }

    /// Multi-matrix FP8 projection with optional Blackwell/Ada native FP8 `m16n8k32` canonical K-tree dispatch.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_multi3_gpu_preq_ktree(
        nv: &CocoonNvBackend,
        d_x: CuDevicePtr,
        w0: DenseWeight,
        d_o0: CuDevicePtr,
        n0: u32,
        w1: DenseWeight,
        d_o1: CuDevicePtr,
        n1: u32,
        w2: Option<(DenseWeight, CuDevicePtr, u32)>,
        m: u32,
        k: u32,
        reuse_prequant: bool,
        ktree_chunks: Option<u32>,
        d_chunk_scratch: CuDevicePtr,
        chunk_scratch_bytes: usize,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if let Some(nc) = ktree_chunks {
            if !nv.use_hopper_wgmma && !nv.is_prefill_phase(m) && m <= 64 && k % 128 == 0 {
                if let (DenseWeight::Fp8 { d_w: dw0, d_s: ds0 }, DenseWeight::Fp8 { d_w: dw1, d_s: ds1 }) = (w0, w1) {
                    let (dw2, ds2, do2, n2, fp8_ok) = match w2 {
                        None => (0u64, 0u64, 0u64, 0u32, true),
                        Some((DenseWeight::Fp8 { d_w, d_s }, d_o, n)) => (d_w, d_s, d_o, n, true),
                        Some(_) => (0, 0, 0, 0, false),
                    };
                    if fp8_ok
                        && nv.launch_sm120_fp8_ktree_multi3_decode(
                            d_x, dw0, ds0, d_o0, n0, dw1, ds1, d_o1, n1, dw2, ds2, do2, n2,
                            m, k, nc, reuse_prequant, stream,
                        )?
                    {
                        return Ok(());
                    }
                }
            }
        }
        if !nv.is_prefill_phase(m) && !nv.use_hopper_wgmma && k % 512 == 0 {
            if let (
                DenseWeight::NvFp4 { d_w: dw0, d_s: ds0, scale2: sc0 },
                DenseWeight::NvFp4 { d_w: dw1, d_s: ds1, scale2: sc1 },
            ) = (w0, w1)
            {
                let (dw2, ds2, sc2, do2, n2, nv4_ok) = match w2 {
                    None => (0u64, 0u64, 0.0f32, 0u64, 0u32, true),
                    Some((DenseWeight::NvFp4 { d_w, d_s, scale2 }, d_o, n)) => (d_w, d_s, scale2, d_o, n, true),
                    Some(_) => (0, 0, 0.0, 0, 0, false),
                };
                if nv4_ok
                    && nv.launch_sm120_nvfp4_coop_multi3_decode_preq(
                        d_x,
                        dw0, ds0, sc0, d_o0, n0,
                        dw1, ds1, sc1, d_o1, n1,
                        dw2, ds2, sc2, do2, n2,
                        m, k, reuse_prequant, stream,
                    )?
                {
                    return Ok(());
                }
            }
        }
        if !nv.is_prefill_phase(m) && (nv.use_hopper_wgmma || nv.fn_sm120_fp8_hmma_multi3_bm64_bn16_sk4.is_some()) && m <= 64 && k % 128 == 0 {
            if let (DenseWeight::Fp8 { d_w: dw0, d_s: ds0 }, DenseWeight::Fp8 { d_w: dw1, d_s: ds1 }) = (w0, w1) {
                let (dw2, ds2, do2, n2, fp8_ok) = match w2 {
                    None => (0u64, 0u64, 0u64, 0u32, true),
                    Some((DenseWeight::Fp8 { d_w, d_s }, d_o, n)) => (d_w, d_s, d_o, n, true),
                    Some(_) => (0, 0, 0, 0, false),
                };
                let align = if nv.use_hopper_wgmma { 64 } else { 16 };
                if fp8_ok
                    && n0 % align == 0
                    && n1 % align == 0
                    && n2 % align == 0
                    && nv.launch_q4_wgmma_fp8_multi_decode(
                        d_x, dw0, ds0, d_o0, n0, dw1, ds1, d_o1, n1, dw2, ds2, do2, n2, m, k, reuse_prequant, stream,
                    )?
                {
                    return Ok(());
                }
            }
        }
        let reuse0 = reuse_prequant
            && (matches!(w0, DenseWeight::Fp8 { .. })
                || (matches!(w0, DenseWeight::NvFp4 { .. })
                    && nv.mxf4_xq_cap > 0
                    && if nv.is_prefill_phase(m) {
                        !nv.want_w4a8_dense_for_shape(n0, k)
                    } else {
                        nv.mxf4_decode_active()
                    }));
        DenseLinearBlock::new(k, n0).forward_gpu_ktree(
            nv, d_x, w0, d_o0, m, reuse0, ktree_chunks, d_chunk_scratch, chunk_scratch_bytes, stream,
        )?;
        let reuse1 = match (w0, w1) {
            (DenseWeight::Fp8 { .. }, DenseWeight::Fp8 { .. }) => true,
            (DenseWeight::NvFp4 { .. }, DenseWeight::NvFp4 { .. }) => n0 >= 256 && k % 64 == 0,
            _ => false,
        };
        DenseLinearBlock::new(k, n1).forward_gpu_ktree(
            nv, d_x, w1, d_o1, m, reuse1, ktree_chunks, d_chunk_scratch, chunk_scratch_bytes, stream,
        )?;
        if let Some((w2w, d_o2, n2)) = w2 {
            let reuse2 = match (w0, w2w) {
                (DenseWeight::Fp8 { .. }, DenseWeight::Fp8 { .. }) => true,
                (DenseWeight::NvFp4 { .. }, DenseWeight::NvFp4 { .. }) => n0 >= 256 && k % 64 == 0,
                _ => false,
            };
            DenseLinearBlock::new(k, n2).forward_gpu_ktree(
                nv, d_x, w2w, d_o2, m, reuse2, ktree_chunks, d_chunk_scratch, chunk_scratch_bytes, stream,
            )?;
        }
        Ok(())
    }

    /// Fused 2-, 3-, or 4-matrix BF16 projection sharing input `d_x` on Hopper:
    /// converts `d_x` F32->BF16 ONCE and runs 1-launch 4-stage `cp.async.cg` WGMMA decode
    /// (`launch_q4_wgmma_bf16_multi_decode_4s`) or 2-WG 128x256 prefill
    /// (`launch_q4_bf16_multi4_prefill_xbf16`). Falls back cleanly on non-Hopper or unaligned dims.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_multi4_bf16_gpu(
        nv: &CocoonNvBackend,
        d_x: CuDevicePtr,
        d_w0: CuDevicePtr,
        d_o0: CuDevicePtr,
        n0: u32,
        d_w1: CuDevicePtr,
        d_o1: CuDevicePtr,
        n1: u32,
        d_w2: CuDevicePtr,
        d_o2: CuDevicePtr,
        n2: u32,
        d_w3: CuDevicePtr,
        d_o3: CuDevicePtr,
        n3: u32,
        m: u32,
        k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let elems = (m as usize).saturating_mul(k as usize);
        if nv.use_hopper_wgmma
            && m > 0
            && k == 64
            && n0 > 0
            && n0 == n1
            && n0 % 64 == 0
            && n2 == 0
            && n3 == 0
            && nv.launch_blocks_bf16_k64_dual_wgmma(d_x, d_w0, d_o0, d_w1, d_o1, m, n0, stream)?
        {
            return Ok(());
        }
        if nv.use_hopper_wgmma && m > 0 && k % 64 == 0 && nv.fn_q4_f32_to_bf16_vec.is_some() {
            if !nv.is_prefill_phase(m)
                && m <= 64
                && nv.d_bf16_blk != 0
                && elems <= nv.bf16_scratch_max_m.saturating_mul(2048)
                && n0 % 32 == 0
                && n1 % 32 == 0
                && n2 % 32 == 0
                && n3 % 32 == 0
            {
                nv.launch_q4_f32_to_bf16_vec(d_x, nv.d_bf16_blk, elems as u32, stream)?;
                if nv.launch_q4_wgmma_bf16_multi_decode_4s_bn(
                    d_x, d_w0, d_o0, n0, d_w1, d_o1, n1, d_w2, d_o2, n2, d_w3, d_o3, n3, m, k,
                    Some(64), stream,
                )? {
                    return Ok(());
                }
            } else if nv.is_prefill_phase(m)
                && nv.d_bf16_x != 0
                && elems <= nv.bf16_scratch_max_m.saturating_mul(8192)
                && n0 % 128 == 0
                && n1 % 128 == 0
                && n2 % 128 == 0
                && n3 % 128 == 0
            {
                nv.launch_q4_f32_to_bf16_vec(d_x, nv.d_bf16_x, elems as u32, stream)?;
                if nv.launch_q4_bf16_multi4_prefill_xbf16(
                    nv.d_bf16_x, d_w0, d_o0, n0, d_w1, d_o1, n1, d_w2, d_o2, n2, d_w3, d_o3, n3, m, k, stream,
                )? {
                    return Ok(());
                }
            }
        }
        if n0 > 0 {
            nv.launch_q4_bf16_gemm_m8(d_x, d_w0, d_o0, m, n0, k, stream)?;
        }
        if n1 > 0 {
            nv.launch_q4_bf16_gemm_m8(d_x, d_w1, d_o1, m, n1, k, stream)?;
        }
        if n2 > 0 {
            nv.launch_q4_bf16_gemm_m8(d_x, d_w2, d_o2, m, n2, k, stream)?;
        }
        if n3 > 0 {
            nv.launch_q4_bf16_gemm_m8(d_x, d_w3, d_o3, m, n3, k, stream)?;
        }
        Ok(())
    }

    /// Exact CPU `f64` reference (`x: [m, in_dim]`, `w: [out_dim, in_dim]`).
    pub fn forward_cpu_f64(&self, x: &[f32], w: &[f32], m: usize) -> Vec<f64> {
        let k = self.in_dim as usize;
        let n = self.out_dim as usize;
        let mut out = vec![0.0f64; m * n];
        for r in 0..m {
            let xr = &x[r * k..(r + 1) * k];
            for c in 0..n {
                let wr = &w[c * k..(c + 1) * k];
                let mut acc = 0.0f64;
                for i in 0..k {
                    acc += (xr[i] as f64) * (wr[i] as f64);
                }
                out[r * n + c] = acc;
            }
        }
        out
    }

    /// Estimate bytes moved and FLOPs for a dense GEMM step.
    pub fn microbench_estimate(&self, m: u32, weight_bits: f64, elapsed_ns: u64) -> BlockMicrobench {
        let w_bytes = ((self.in_dim as f64) * (self.out_dim as f64) * weight_bits / 8.0) as u64;
        let act_bytes = (m as u64) * ((self.in_dim as u64) + (self.out_dim as u64)) * 4;
        let flops = 2u64 * (m as u64) * (self.in_dim as u64) * (self.out_dim as u64);
        BlockMicrobench {
            block: "dense",
            op: "linear",
            bytes_moved: w_bytes + act_bytes,
            flops,
            elapsed_ns,
        }
    }
}

/// Reusable dense SwiGLU MLP block (`down(SiLU(gate(x)) * up(x))`).
#[derive(Debug, Clone, Copy)]
pub struct SwiGluMlpBlock {
    pub hidden_size: u32,
    pub intermediate_size: u32,
}

impl SwiGluMlpBlock {
    pub const fn new(hidden_size: u32, intermediate_size: u32) -> Self {
        Self { hidden_size, intermediate_size }
    }

    /// Execute phase-keyed dense SwiGLU MLP on GPU (uses Hopper fused WGMMA FP8 path when eligible).
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn forward_gpu(
        &self,
        nv: &CocoonNvBackend,
        d_x: CuDevicePtr,
        gate: DenseWeight,
        up: DenseWeight,
        down: DenseWeight,
        d_mid: CuDevicePtr,
        d_up_scratch: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        self.forward_gpu_preq(nv, d_x, gate, up, down, d_mid, d_up_scratch, d_out, m, false, stream)
    }

    /// Same as `forward_gpu`, optionally reusing FP8-b128 pre-quantized `(d_wgmma_xq, d_wgmma_xs)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_gpu_preq(
        &self,
        nv: &CocoonNvBackend,
        d_x: CuDevicePtr,
        gate: DenseWeight,
        up: DenseWeight,
        down: DenseWeight,
        d_mid: CuDevicePtr,
        d_up_scratch: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        reuse_prequant: bool,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        self.forward_gpu_preq_ktree(
            nv, d_x, gate, up, down, d_mid, d_up_scratch, d_out, m, reuse_prequant, None, None, 0, 0, stream,
        )
    }

    /// SwiGLU MLP with optional Blackwell/Ada native FP8 `m16n8k32` canonical K-tree dispatch
    /// (`gu_chunks` for `gate+up`, `down_chunks = 8 / tp_world` for `down` -> 0-ULP `TP=1..8`!).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_gpu_preq_ktree(
        &self,
        nv: &CocoonNvBackend,
        d_x: CuDevicePtr,
        gate: DenseWeight,
        up: DenseWeight,
        down: DenseWeight,
        d_mid: CuDevicePtr,
        d_up_scratch: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        reuse_prequant: bool,
        gu_chunks: Option<u32>,
        down_chunks: Option<u32>,
        d_chunk_scratch: CuDevicePtr,
        chunk_scratch_bytes: usize,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if let (
            DenseWeight::Fp8 { d_w: gw, d_s: gs },
            DenseWeight::Fp8 { d_w: uw, d_s: us },
            DenseWeight::Fp8 { d_w: dw, d_s: ds },
        ) = (gate, up, down)
        {
            if !nv.use_hopper_wgmma && d_up_scratch != 0 {
                if let (Some(guc), Some(dc)) = (gu_chunks, down_chunks) {
                    if !nv.is_prefill_phase(m) && m <= 64 {
                        if nv.launch_sm120_fp8_ktree_multi3_decode(
                            d_x,
                            gw,
                            gs,
                            d_mid,
                            self.intermediate_size,
                            uw,
                            us,
                            d_up_scratch,
                            self.intermediate_size,
                            0,
                            0,
                            0,
                            0,
                            m,
                            self.hidden_size,
                            guc,
                            reuse_prequant,
                            stream,
                        )? {
                            let sw_preq = nv.launch_sm120_swiglu_mul_quant_fp8_b128(
                                d_mid,
                                d_up_scratch,
                                m,
                                self.intermediate_size,
                                stream,
                            )?;
                            if !sw_preq {
                                nv.launch_swiglu(
                                    d_mid,
                                    d_up_scratch,
                                    d_mid,
                                    m * self.intermediate_size,
                                    stream,
                                )?;
                            }
                            if nv.launch_sm120_fp8_ktree_gemm(
                                d_mid,
                                dw,
                                ds,
                                d_out,
                                m,
                                self.hidden_size,
                                self.intermediate_size,
                                dc,
                                sw_preq,
                                d_chunk_scratch,
                                chunk_scratch_bytes,
                                stream,
                            )? {
                                return Ok(());
                            }
                        }
                    } else if nv.launch_sm120_fp8_ktree_gemm(
                        d_x,
                        gw,
                        gs,
                        d_mid,
                        m,
                        self.intermediate_size,
                        self.hidden_size,
                        guc,
                        reuse_prequant,
                        d_chunk_scratch,
                        chunk_scratch_bytes,
                        stream,
                    )? {
                        if nv.launch_sm120_fp8_ktree_gemm(
                            d_x,
                            uw,
                            us,
                            d_up_scratch,
                            m,
                            self.intermediate_size,
                            self.hidden_size,
                            guc,
                            true,
                            d_chunk_scratch,
                            chunk_scratch_bytes,
                            stream,
                        )? {
                            let sw_preq = nv.launch_sm120_swiglu_mul_quant_fp8_b128(
                                d_mid,
                                d_up_scratch,
                                m,
                                self.intermediate_size,
                                stream,
                            )?;
                            if !sw_preq {
                                nv.launch_swiglu(
                                    d_mid,
                                    d_up_scratch,
                                    d_mid,
                                    m * self.intermediate_size,
                                    stream,
                                )?;
                            }
                            if nv.launch_sm120_fp8_ktree_gemm(
                                d_mid,
                                dw,
                                ds,
                                d_out,
                                m,
                                self.hidden_size,
                                self.intermediate_size,
                                dc,
                                sw_preq,
                                d_chunk_scratch,
                                chunk_scratch_bytes,
                                stream,
                            )? {
                                return Ok(());
                            }
                        }
                    }
                }
            }
            if nv.use_hopper_wgmma
                && d_up_scratch != 0
                && nv.launch_q38_hopper_mlp_fp8_ex(
                    d_x,
                    gw,
                    gs,
                    uw,
                    us,
                    dw,
                    ds,
                    d_mid,
                    d_up_scratch,
                    d_out,
                    m,
                    self.intermediate_size,
                    self.hidden_size,
                    reuse_prequant,
                    stream,
                )?
            {
                return Ok(());
            }
        }
        match (gate, up) {
            (DenseWeight::Bf16(dg), DenseWeight::Bf16(du)) => {
                nv.launch_q4_shared_gu_swiglu_bf16(
                    d_x,
                    dg,
                    du,
                    d_mid,
                    0,
                    0,
                    m,
                    self.intermediate_size,
                    self.hidden_size,
                    stream,
                )?;
            }
            (DenseWeight::Fp8 { d_w: dg, d_s: sg }, DenseWeight::Fp8 { d_w: du, d_s: su }) => {
                nv.launch_q4_shared_gu_swiglu_fp8(
                    d_x,
                    dg,
                    sg,
                    du,
                    su,
                    d_mid,
                    0,
                    0,
                    m,
                    self.intermediate_size,
                    self.hidden_size,
                    stream,
                )?;
            }
            (
                DenseWeight::NvFp4 { d_w: dg, d_s: sg, scale2: s2g },
                DenseWeight::NvFp4 { d_w: du, d_s: su, scale2: s2u },
            ) => {
                // Item 2B (Lean 4 `proofs/item2_invariance_and_cloud_closing.lean` Theorem 1):
                // Keep split gate+up prefill strictly phase-keyed (independent of runtime `m`)
                // so short `B=1` prompts (`m < 64`) and packed `B=8` prefills (`m >= 64`) always
                // execute the identical `S8-g64` (`sm_86`) / `FP8-g128` (`sm_89`) kernel path.
                let use_ada_f16_split_gu = !nv.use_hopper_wgmma
                    && nv.mxf4_xq_cap == 0
                    && nv.fp16_x_cap > 0
                    && CocoonNvBackend::sm120_fast10_enabled()
                    && self.intermediate_size >= 256
                    && self.hidden_size % 64 == 0;
                if nv.is_prefill_phase(m) && d_up_scratch != 0 && use_ada_f16_split_gu {
                    // Ada/Ampere fast10: 2-stage cp.async 128x128 FP16-TC prefill for gate + up
                    // (reusing pre-converted d_fp16_x) + fused SwiGLU (~2.3x faster than 64x64 fast8!).
                    nv.launch_q4_nvfp4_gemm_m8_accum_preq(
                        d_x,
                        dg,
                        sg,
                        s2g,
                        d_mid,
                        0,
                        m,
                        self.intermediate_size,
                        self.hidden_size,
                        false,
                        stream,
                    )?;
                    nv.launch_q4_nvfp4_gemm_m8_accum_preq(
                        d_x,
                        du,
                        su,
                        s2u,
                        d_up_scratch,
                        0,
                        m,
                        self.intermediate_size,
                        self.hidden_size,
                        true,
                        stream,
                    )?;
                    nv.launch_swiglu(d_mid, d_up_scratch, d_mid, m * self.intermediate_size, stream)?;
                } else {
                    let down_is_nvfp4 = matches!(down, DenseWeight::NvFp4 { .. });
                    let qout = nv.launch_q4_shared_gu_swiglu_nvfp4_ex(
                        d_x,
                        dg,
                        sg,
                        s2g,
                        du,
                        su,
                        s2u,
                        d_mid,
                        0,
                        0,
                        m,
                        self.intermediate_size,
                        self.hidden_size,
                        reuse_prequant,
                        down_is_nvfp4,
                        stream,
                    )?;
                    if qout {
                        if let DenseWeight::NvFp4 { d_w: dd, d_s: sd, scale2: s2d } = down {
                            return nv.launch_q4_nvfp4_gemm_m8_accum_preq_buf(
                                d_mid,
                                dd,
                                sd,
                                s2d,
                                d_out,
                                0,
                                m,
                                self.hidden_size,
                                self.intermediate_size,
                                true,
                                true,
                                stream,
                            );
                        }
                    }
                }
            }
            _ => {
                return Err(BackendError::Shape(
                    "SwiGluMlpBlock: gate/up weight dtype mismatch".into(),
                ));
            }
        }
        DenseLinearBlock::new(self.intermediate_size, self.hidden_size)
            .forward_gpu(nv, d_mid, down, d_out, m, false, stream)
    }

    /// Exact CPU `f64` reference for SwiGLU MLP.
    pub fn forward_cpu_f64(
        &self,
        x: &[f32],
        w_gate: &[f32],
        w_up: &[f32],
        w_down: &[f32],
        m: usize,
    ) -> Vec<f64> {
        let g = DenseLinearBlock::new(self.hidden_size, self.intermediate_size)
            .forward_cpu_f64(x, w_gate, m);
        let u = DenseLinearBlock::new(self.hidden_size, self.intermediate_size)
            .forward_cpu_f64(x, w_up, m);
        let mid_f32: Vec<f32> = g
            .iter()
            .zip(u.iter())
            .map(|(&gv, &uv)| ((gv / (1.0 + (-gv).exp())) * uv) as f32)
            .collect();
        DenseLinearBlock::new(self.intermediate_size, self.hidden_size)
            .forward_cpu_f64(&mid_f32, w_down, m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_f64_dense_and_swiglu_row_independence() {
        let mlp = SwiGluMlpBlock::new(8, 16);
        let wg: Vec<f32> = (0..16 * 8).map(|i| ((i * 11 + 3) % 23) as f32 * 0.04 - 0.4).collect();
        let wu: Vec<f32> = (0..16 * 8).map(|i| ((i * 7 + 5) % 19) as f32 * 0.05 - 0.4).collect();
        let wd: Vec<f32> = (0..8 * 16).map(|i| ((i * 13 + 1) % 29) as f32 * 0.03 - 0.3).collect();
        let x0: Vec<f32> = (0..8).map(|i| (i as f32) * 0.15 - 0.5).collect();
        let ref1 = mlp.forward_cpu_f64(&x0, &wg, &wu, &wd, 1);

        let mut xb = vec![0.3f32; 5 * 8];
        xb[3 * 8..4 * 8].copy_from_slice(&x0);
        let out = mlp.forward_cpu_f64(&xb, &wg, &wu, &wd, 5);
        for c in 0..8 {
            assert_eq!(out[3 * 8 + c].to_bits(), ref1[c].to_bits());
        }
    }
}
