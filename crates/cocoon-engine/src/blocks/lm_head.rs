//! Reusable LM Head / Output Projection Block (`blocks::lm_head`).
//!
//! Supports BF16 vocabulary projection, optional tanh logit softcapping
//! (`final_logit_softcapping`, e.g. Gemma-4 / Inkling-2-Mini), CPU `f64`
//! reference, GPU row-independence fuzz test, and microbench reporting.

use crate::blocks::norms::BlockMicrobench;
use cocoon_core::BackendError;
use cocoon_nv::driver::{CuDevicePtr, CuStream};
use cocoon_nv::CocoonNvBackend;

/// Output vocabulary head block.
#[derive(Debug, Clone, Copy)]
pub struct LmHeadBlock {
    pub vocab_size: u32,
    pub hidden_size: u32,
    /// `0.0` disables softcapping; `> 0.0` applies `cap * tanh(x / cap)`.
    pub logit_softcap: f32,
}

impl LmHeadBlock {
    pub const fn new(vocab_size: u32, hidden_size: u32, logit_softcap: f32) -> Self {
        Self { vocab_size, hidden_size, logit_softcap }
    }

    /// Execute BF16 LM head + optional softcapping on GPU.
    pub fn forward_bf16_gpu(
        &self,
        nv: &CocoonNvBackend,
        d_x: CuDevicePtr,
        d_w_bf16: CuDevicePtr,
        d_logits: CuDevicePtr,
        m: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        self.forward_bf16_padded_gpu(nv, d_x, d_w_bf16, d_logits, m, self.vocab_size, stream)
    }

    /// Execute BF16 LM head using a 128-aligned padded weight matrix (`padded_vocab >= vocab_size`)
    /// so Hopper WGMMA (`N % 128 == 0`) runs at peak HBM bandwidth even for unaligned vocabularies
    /// (e.g. Inkling-2-Mini `200058 -> 200192`). Softcap is applied to all `m * padded_vocab` entries;
    /// callers take argmax / sampling strictly over `0..vocab_size`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_bf16_padded_gpu(
        &self,
        nv: &CocoonNvBackend,
        d_x: CuDevicePtr,
        d_w_bf16: CuDevicePtr,
        d_logits: CuDevicePtr,
        m: u32,
        padded_vocab: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let elems = (m as usize).saturating_mul(self.hidden_size as usize);
        let handled = if !nv.is_prefill_phase(m)
            && nv.use_hopper_wgmma
            && m <= 64
            && padded_vocab % 128 == 0
            && self.hidden_size % 64 == 0
            && nv.d_bf16_blk != 0
            && nv.fn_q4_f32_to_bf16_vec.is_some()
            && elems <= nv.bf16_scratch_max_m.saturating_mul(2048)
        {
            nv.launch_q4_f32_to_bf16_vec(d_x, nv.d_bf16_blk, elems as u32, stream)?;
            nv.launch_q4_wgmma_bf16_lm_head_xbf16_decode(
                d_w_bf16,
                d_logits,
                m,
                padded_vocab,
                self.hidden_size,
                stream,
            )?
        } else {
            false
        };
        if !handled {
            nv.launch_q4_bf16_gemm_m8(d_x, d_w_bf16, d_logits, m, padded_vocab, self.hidden_size, stream)?;
        }
        if self.logit_softcap > 0.0 {
            nv.launch_g4_softcap(d_logits, self.logit_softcap, m * padded_vocab, stream)?;
        }
        Ok(())
    }

    /// Exact CPU `f64` reference for BF16 LM head + optional softcapping.
    pub fn forward_cpu_f64(&self, x: &[f32], w_bf16: &[u16], m: usize) -> Vec<f64> {
        let v = self.vocab_size as usize;
        let h = self.hidden_size as usize;
        assert_eq!(x.len(), m * h);
        assert_eq!(w_bf16.len(), v * h);
        let mut out = vec![0.0f64; m * v];
        let cap = self.logit_softcap as f64;
        for r in 0..m {
            for col in 0..v {
                let mut acc = 0.0f64;
                let wrow = col * h;
                let xrow = r * h;
                for k in 0..h {
                    let wf = f32::from_bits((w_bf16[wrow + k] as u32) << 16) as f64;
                    acc += (x[xrow + k] as f64) * wf;
                }
                if cap > 0.0 {
                    acc = cap * (acc / cap).tanh();
                }
                out[r * v + col] = acc;
            }
        }
        out
    }

    /// Measure LM head effective bandwidth & TFLOP/s on GPU.
    pub fn microbench_gpu(
        &self,
        nv: &CocoonNvBackend,
        d_x: CuDevicePtr,
        d_w_bf16: CuDevicePtr,
        d_logits: CuDevicePtr,
        m: u32,
        iters: u32,
        stream: CuStream,
    ) -> Result<BlockMicrobench, BackendError> {
        self.forward_bf16_gpu(nv, d_x, d_w_bf16, d_logits, m, stream)?;
        nv.drv.sync_stream(stream)?;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            self.forward_bf16_gpu(nv, d_x, d_w_bf16, d_logits, m, stream)?;
        }
        nv.drv.sync_stream(stream)?;
        let elapsed_ns = (t0.elapsed().as_nanos() as u64) / (iters.max(1) as u64);
        let w_bytes = (self.vocab_size as u64) * (self.hidden_size as u64) * 2;
        let io_bytes = (m as u64) * ((self.hidden_size as u64) + (self.vocab_size as u64)) * 4;
        let flops = 2u64 * (m as u64) * (self.vocab_size as u64) * (self.hidden_size as u64);
        Ok(BlockMicrobench {
            block: "lm_head",
            op: if self.logit_softcap > 0.0 { "bf16_lm_head_softcap" } else { "bf16_lm_head" },
            bytes_moved: w_bytes + io_bytes,
            flops,
            elapsed_ns,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cocoon_nv::ExecPhase;

    #[test]
    fn cpu_f64_lm_head_softcap_row_independence() {
        let blk = LmHeadBlock::new(64, 32, 30.0);
        let w: Vec<u16> = (0..64 * 32)
            .map(|i| (((((i * 13) % 29) as f32) * 0.05 - 0.7).to_bits() >> 16) as u16)
            .collect();
        let x0: Vec<f32> = (0..32).map(|i| (i as f32) * 0.08 - 1.2).collect();
        let ref1 = blk.forward_cpu_f64(&x0, &w, 1);
        let mut bx = vec![0.0f32; 5 * 32];
        bx[3 * 32..4 * 32].copy_from_slice(&x0);
        let out = blk.forward_cpu_f64(&bx, &w, 5);
        for c in 0..64 {
            assert_eq!(out[3 * 64 + c].to_bits(), ref1[c].to_bits());
            assert!(out[3 * 64 + c].abs() <= 30.0);
        }
    }

    #[test]
    fn gpu_lm_head_parity_and_row_independence() {
        let Ok(nv) = CocoonNvBackend::init(0) else {
            if std::env::var("COCOON_REQUIRE_GPU").ok().as_deref() == Some("1") {
                panic!("COCOON_REQUIRE_GPU=1 set but CUDA unavailable");
            }
            eprintln!("[gpu-test-skip] blocks::lm_head::gpu_lm_head_parity_and_row_independence");
            return;
        };
        let stream = nv.drv.create_stream().unwrap();
        nv.set_exec_phase(ExecPhase::Decode);
        let (v, h) = (128usize, 128usize);
        let blk = LmHeadBlock::new(v as u32, h as u32, 30.0);
        let w: Vec<u16> = (0..v * h)
            .map(|i| (((((i * 17 + 3) % 37) as f32) * 0.01 - 0.18).to_bits() >> 16) as u16)
            .collect();
        let x0: Vec<f32> = (0..h).map(|i| ((i % 23) as f32) * 0.04 - 0.4).collect();
        let ref1 = blk.forward_cpu_f64(&x0, &w, 1);

        let d_w = nv.drv.upload(&w).unwrap();
        let d_x = nv.drv.alloc(16 * h * 4).unwrap();
        let d_y = nv.drv.alloc(16 * v * 4).unwrap();
        nv.drv.upload_into(d_x, &x0).unwrap();

        blk.forward_bf16_gpu(&nv, d_x, d_w, d_y, 1, stream).unwrap();
        nv.drv.sync_stream(stream).unwrap();
        let mut g1 = vec![0.0f32; v];
        nv.drv.download(d_y, &mut g1).unwrap();
        for c in 0..v {
            assert!((g1[c] as f64 - ref1[c]).abs() < 2e-2, "lm_head parity c={c}: {} vs {}", g1[c], ref1[c]);
        }

        let mut bx = vec![0.0f32; 8 * h];
        for r in 0..8 {
            for c in 0..h {
                bx[r * h + c] = if r == 5 { x0[c] } else { ((r * 7 + c * 3) % 19) as f32 * 0.05 };
            }
        }
        nv.drv.upload_into(d_x, &bx).unwrap();
        blk.forward_bf16_gpu(&nv, d_x, d_w, d_y, 8, stream).unwrap();
        nv.drv.sync_stream(stream).unwrap();
        let mut g8 = vec![0.0f32; 8 * v];
        nv.drv.download(d_y, &mut g8).unwrap();
        for c in 0..v {
            assert_eq!(g8[5 * v + c].to_bits(), g1[c].to_bits(), "lm_head row-indep fail c={c}");
        }
        let mb = blk.microbench_gpu(&nv, d_x, d_w, d_y, 8, 10, stream).unwrap();
        eprintln!("{}", mb.format_line());
        let _ = nv.drv.free(d_w);
        let _ = nv.drv.free(d_x);
        let _ = nv.drv.free(d_y);
        let _ = nv.drv.destroy_stream(stream);
    }
}
