//! Reusable Normalization & Residual Block (`blocks::norms`).
//!
//! Provides phase-keyed GPU dispatch (`ExecPhase::Prefill` vs `ExecPhase::Decode`),
//! exact CPU `f64` reference implementations, a deterministic row-independence fuzz
//! test, and a bandwidth/throughput microbench helper.

use cocoon_core::BackendError;
use cocoon_nv::driver::{CuDevicePtr, CuStream};
use cocoon_nv::CocoonNvBackend;

/// Bandwidth/compute microbench measurement for a block call.
#[derive(Debug, Clone, Copy)]
pub struct BlockMicrobench {
    pub block: &'static str,
    pub op: &'static str,
    pub bytes_moved: u64,
    pub flops: u64,
    pub elapsed_ns: u64,
}

impl BlockMicrobench {
    pub fn gb_per_s(&self) -> f64 {
        if self.elapsed_ns == 0 {
            0.0
        } else {
            (self.bytes_moved as f64) / (self.elapsed_ns as f64)
        }
    }

    pub fn tflops(&self) -> f64 {
        if self.elapsed_ns == 0 {
            0.0
        } else {
            (self.flops as f64) / (self.elapsed_ns as f64 * 1e3)
        }
    }

    pub fn format_line(&self) -> String {
        format!(
            "[block-bench] {:12} {:24} {:8.1} GB/s | {:6.2} TFLOP/s | {:.3} ms",
            self.block,
            self.op,
            self.gb_per_s(),
            self.tflops(),
            self.elapsed_ns as f64 / 1e6,
        )
    }
}

/// RMSNorm variant supported across Cocoon models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RmsNormKind {
    /// Standard RMSNorm: `y_i = (x_i / sqrt(mean(x^2) + eps)) * w_i` (Qwen, Inkling2, DeepSeek).
    Standard,
    /// Unit-offset RMSNorm: `y_i = (x_i / sqrt(mean(x^2) + eps)) * (1 + w_i)` (Gemma-4).
    UnitOffset,
}

/// Reusable RMSNorm + Residual Add block.
#[derive(Debug, Clone, Copy)]
pub struct RmsNormBlock {
    pub hidden_size: u32,
    pub eps: f32,
    pub kind: RmsNormKind,
}

impl RmsNormBlock {
    pub const fn new(hidden_size: u32, eps: f32, kind: RmsNormKind) -> Self {
        Self { hidden_size, eps, kind }
    }

    /// Execute RMSNorm on GPU using the backend's current execution phase.
    pub fn forward_gpu(
        &self,
        nv: &CocoonNvBackend,
        d_x: CuDevicePtr,
        d_w: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        match self.kind {
            RmsNormKind::Standard => {
                nv.launch_g4_rmsnorm(d_x, d_w, d_out, m, self.hidden_size, self.eps, stream)
            }
            RmsNormKind::UnitOffset => {
                nv.launch_q4_gemma_rmsnorm(d_x, d_w, d_out, m, self.hidden_size, self.eps, stream)
            }
        }
    }

    /// Execute elementwise residual add `d_out = d_a + d_b` on GPU.
    pub fn residual_add_gpu(
        &self,
        nv: &CocoonNvBackend,
        d_a: CuDevicePtr,
        d_b: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        nv.launch_i2_vec_add(d_a, d_b, d_out, m * self.hidden_size, stream)
    }

    /// Exact CPU `f64` reference for RMSNorm (`x: [m, hidden_size]`, `w: [hidden_size]`).
    pub fn forward_cpu_f64(&self, x: &[f32], w: &[f32], m: usize) -> Vec<f64> {
        let h = self.hidden_size as usize;
        assert_eq!(x.len(), m * h);
        assert_eq!(w.len(), h);
        let mut out = vec![0.0f64; m * h];
        let eps = self.eps as f64;
        for row in 0..m {
            let base = row * h;
            let mut ss = 0.0f64;
            for c in 0..h {
                let v = x[base + c] as f64;
                ss += v * v;
            }
            let inv = 1.0 / (ss / (h as f64) + eps).sqrt();
            for c in 0..h {
                let scale = match self.kind {
                    RmsNormKind::Standard => w[c] as f64,
                    RmsNormKind::UnitOffset => 1.0 + w[c] as f64,
                };
                out[base + c] = (x[base + c] as f64) * inv * scale;
            }
        }
        out
    }

    /// Measure RMSNorm effective memory bandwidth (GB/s) on GPU.
    pub fn microbench_gpu(
        &self,
        nv: &CocoonNvBackend,
        d_x: CuDevicePtr,
        d_w: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        iters: u32,
        stream: CuStream,
    ) -> Result<BlockMicrobench, BackendError> {
        self.forward_gpu(nv, d_x, d_w, d_out, m, stream)?;
        nv.drv.sync_stream(stream)?;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            self.forward_gpu(nv, d_x, d_w, d_out, m, stream)?;
        }
        nv.drv.sync_stream(stream)?;
        let elapsed_ns = (t0.elapsed().as_nanos() as u64) / (iters.max(1) as u64);
        // Read x (F32) + read w (F32) + write out (F32)
        let bytes = (2u64 * (m as u64) * (self.hidden_size as u64) + (self.hidden_size as u64)) * 4;
        let flops = 4u64 * (m as u64) * (self.hidden_size as u64);
        Ok(BlockMicrobench {
            block: "norms",
            op: match self.kind {
                RmsNormKind::Standard => "rmsnorm_std",
                RmsNormKind::UnitOffset => "rmsnorm_unit_offset",
            },
            bytes_moved: bytes,
            flops,
            elapsed_ns,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_f64_reference_row_independence_fuzz() {
        let blk = RmsNormBlock::new(128, 1e-6, RmsNormKind::Standard);
        let w: Vec<f32> = (0..128).map(|i| 0.5 + (i as f32) * 0.01).collect();
        let row0: Vec<f32> = (0..128).map(|i| ((i * 37) % 19) as f32 * 0.1 - 0.9).collect();
        let ref_m1 = blk.forward_cpu_f64(&row0, &w, 1);

        for &m in &[2usize, 5, 9, 17, 33] {
            let mut batch = vec![0.0f32; m * 128];
            let target_slot = m / 2;
            for r in 0..m {
                for c in 0..128 {
                    batch[r * 128 + c] = if r == target_slot {
                        row0[c]
                    } else {
                        ((r * 97 + c * 13) % 29) as f32 * 0.25 - 3.0
                    };
                }
            }
            let out = blk.forward_cpu_f64(&batch, &w, m);
            let slice = &out[target_slot * 128..(target_slot + 1) * 128];
            for c in 0..128 {
                assert_eq!(slice[c].to_bits(), ref_m1[c].to_bits());
            }
        }
    }

    #[test]
    fn gpu_rmsnorm_parity_and_row_independence() {
        let Ok(nv) = CocoonNvBackend::init(0) else {
            if std::env::var("COCOON_REQUIRE_GPU").ok().as_deref() == Some("1") {
                panic!("COCOON_REQUIRE_GPU=1 set but CUDA unavailable");
            }
            eprintln!("[gpu-test-skip] blocks::norms::gpu_rmsnorm_parity_and_row_independence");
            return;
        };
        let stream = nv.drv.create_stream().unwrap();
        let h = 256usize;
        let blk = RmsNormBlock::new(h as u32, 1e-6, RmsNormKind::Standard);
        let w: Vec<f32> = (0..h).map(|i| 0.8 + ((i % 17) as f32) * 0.02).collect();
        let row0: Vec<f32> = (0..h).map(|i| (((i * 23 + 7) % 41) as f32) * 0.07 - 1.4).collect();
        let w_bf16: Vec<u16> = w.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        let w_quant: Vec<f32> = w_bf16.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
        let cpu_ref = blk.forward_cpu_f64(&row0, &w_quant, 1);

        let d_w = nv.drv.upload(&w_bf16).unwrap();
        let d_x = nv.drv.alloc(32 * h * 4).unwrap();
        let d_y = nv.drv.alloc(32 * h * 4).unwrap();
        nv.drv.upload_into(d_x, &row0).unwrap();

        blk.forward_gpu(&nv, d_x, d_w, d_y, 1, stream).unwrap();
        nv.drv.sync_stream(stream).unwrap();
        let mut y1 = vec![0.0f32; h];
        nv.drv.download(d_y, &mut y1).unwrap();
        for c in 0..h {
            let err = (y1[c] as f64 - cpu_ref[c]).abs();
            assert!(err < 1e-5, "rmsnorm parity c={c}: gpu={} ref={}", y1[c], cpu_ref[c]);
        }

        // Row-independence fuzz across M in {2, 5, 9, 17, 32}
        for &m in &[2usize, 5, 9, 17, 32] {
            let slot = m - 1;
            let mut bx = vec![0.0f32; m * h];
            for r in 0..m {
                for c in 0..h {
                    bx[r * h + c] = if r == slot { row0[c] } else { ((r * 19 + c * 7) % 31) as f32 * 0.1 - 1.5 };
                }
            }
            nv.drv.upload_into(d_x, &bx).unwrap();
            blk.forward_gpu(&nv, d_x, d_w, d_y, m as u32, stream).unwrap();
            nv.drv.sync_stream(stream).unwrap();
            let mut ym = vec![0.0f32; m * h];
            nv.drv.download(d_y, &mut ym).unwrap();
            for c in 0..h {
                assert_eq!(ym[slot * h + c].to_bits(), y1[c].to_bits(), "row-indep fail m={m} c={c}");
            }
        }
        let mb = blk.microbench_gpu(&nv, d_x, d_w, d_y, 16, 10, stream).unwrap();
        eprintln!("{}", mb.format_line());
        let _ = nv.drv.free(d_w);
        let _ = nv.drv.free(d_x);
        let _ = nv.drv.free(d_y);
        let _ = nv.drv.destroy_stream(stream);
    }
}
