//! Product Line 3: **`cocoon-uni`** — Universal Edge & Heterogeneous Backend (Zero External Crates).
//!
//! Implements the **1970 Method of Four Russians / Vector-LUT (`Vec-LUT`)** zero-multiplier
//! engine using **AVX2 `VPSHUFB` (`_mm256_shuffle_epi8`)** across 32-row SIMD tiles
//! (64 effective weight MACs per `VPSHUFB` instruction, 100% overflow-free `i16` accumulators)
//! parallelized with zero-dependency `std::thread::scope` across all CPU cores!

use cocoon_core::{BackendError, CocoonBackend, DeviceCapabilities, KernelStats, ProductLine};
use cocoon_format::{
    bf16_to_f32, num_cpus, par_chunks_mut_exec, StratumATensor, TcaTbeTensor, GROUP_SIZE,
};
use std::time::Instant;

pub struct CpuVlutPacked {
    pub rows: usize,
    pub cols: usize,
    pub packed: Vec<u8>,
    pub scales: Vec<f32>,
}

impl CpuVlutPacked {
    pub fn from_stratum_a(sa: &StratumATensor) -> Result<Self, BackendError> {
        if !sa.rows.is_multiple_of(32) || !sa.cols.is_multiple_of(GROUP_SIZE) {
            return Err(BackendError::Shape(
                "CpuVlutPacked requires rows % 32 == 0 and cols % 128 == 0".into(),
            ));
        }
        let groups_per_row = sa.cols / GROUP_SIZE;
        let row_blocks = sa.rows / 32;
        let bytes_per_row_block = groups_per_row * 32 * 32;
        let mut packed = vec![0u8; row_blocks * bytes_per_row_block];

        let row_nibs = sa.to_cpu_nibble_lut_bytes();
        let row_bytes = sa.cols / 4;

        par_chunks_mut_exec(&mut packed, bytes_per_row_block, |rb, dst_blk| {
            let r0 = rb * 32;
            for g in 0..groups_per_row {
                for b in 0..32 {
                    let dst_off = (g * 32 + b) * 32;
                    let src_col = g * 32 + b;
                    for r in 0..32 {
                        dst_blk[dst_off + r] = row_nibs[(r0 + r) * row_bytes + src_col];
                    }
                }
            }
        });

        Ok(Self {
            rows: sa.rows,
            cols: sa.cols,
            packed,
            scales: sa.scales.clone(),
        })
    }

    pub fn byte_size(&self) -> usize {
        self.packed.len() + self.scales.len() * 4
    }
}

fn build_activation_luts(x: &[f32]) -> (Vec<[i8; 16]>, Vec<f32>) {
    let groups = x.len() / GROUP_SIZE;
    let mut luts = vec![[0i8; 16]; groups * 64];
    let mut x_scales = vec![0.0f32; groups];

    for g in 0..groups {
        let xg = &x[g * GROUP_SIZE..(g + 1) * GROUP_SIZE];
        let mut max_abs = 0.0f32;
        for &v in xg {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let x_scale = if max_abs > 0.0 { max_abs / 20.0 } else { 0.0 };
        let inv = if x_scale > 0.0 { 1.0 / x_scale } else { 0.0 };
        x_scales[g] = x_scale;

        for p in 0..64 {
            let q0 = (xg[p * 2] * inv).round().clamp(-20.0, 20.0) as i32;
            let q1 = (xg[p * 2 + 1] * inv).round().clamp(-20.0, 20.0) as i32;
            let lut = &mut luts[g * 64 + p];
            for c1 in 0..4i32 {
                let w1 = 2 * c1 - 3;
                for c0 in 0..4i32 {
                    let w0 = 2 * c0 - 3;
                    lut[(c0 | (c1 << 2)) as usize] = (w0 * q0 + w1 * q1) as i8;
                }
            }
        }
    }
    (luts, x_scales)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vlut_row_block_avx2(
    blk_packed: &[u8],
    blk_scales: &[f32],
    groups_per_row: usize,
    luts: &[[i8; 16]],
    x_scales: &[f32],
    y_blk: &mut [f32],
) {
    use std::arch::x86_64::*;

    let mask_0f = _mm256_set1_epi8(0x0F);
    let mut acc_f32 = [0.0f32; 32];

    for g in 0..groups_per_row {
        let mut acc_lo = _mm256_setzero_si256();
        let mut acc_hi = _mm256_setzero_si256();
        let g_base_bytes = g * 32 * 32;
        let lut_base = g * 64;

        for b in 0..32 {
            let v = _mm256_loadu_si256(
                blk_packed.as_ptr().add(g_base_bytes + b * 32) as *const __m256i,
            );
            let idx_lo = _mm256_and_si256(v, mask_0f);
            let idx_hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f);

            let lut0_128 = _mm_loadu_si128(luts[lut_base + b * 2].as_ptr() as *const __m128i);
            let lut1_128 = _mm_loadu_si128(luts[lut_base + b * 2 + 1].as_ptr() as *const __m128i);
            let lut0 = _mm256_broadcastsi128_si256(lut0_128);
            let lut1 = _mm256_broadcastsi128_si256(lut1_128);

            let p0 = _mm256_shuffle_epi8(lut0, idx_lo);
            let p1 = _mm256_shuffle_epi8(lut1, idx_hi);

            let p0_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(p0));
            let p0_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(p0, 1));
            let p1_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(p1));
            let p1_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(p1, 1));

            acc_lo = _mm256_add_epi16(acc_lo, _mm256_add_epi16(p0_lo, p1_lo));
            acc_hi = _mm256_add_epi16(acc_hi, _mm256_add_epi16(p0_hi, p1_hi));
        }

        let mut sums = [0i16; 32];
        _mm256_storeu_si256(sums.as_mut_ptr() as *mut __m256i, acc_lo);
        _mm256_storeu_si256(sums.as_mut_ptr().add(16) as *mut __m256i, acc_hi);

        let xs = x_scales[g];
        for r in 0..32 {
            let ws = blk_scales[r * groups_per_row + g];
            acc_f32[r] += (sums[r] as f32) * (ws * xs);
        }
    }
    y_blk.copy_from_slice(&acc_f32);
}

fn vlut_row_block_scalar(
    blk_packed: &[u8],
    blk_scales: &[f32],
    groups_per_row: usize,
    luts: &[[i8; 16]],
    x_scales: &[f32],
    y_blk: &mut [f32],
) {
    let mut acc_f32 = [0.0f32; 32];
    for g in 0..groups_per_row {
        let mut sums = [0i32; 32];
        let g_base = g * 32 * 32;
        let lut_base = g * 64;
        for b in 0..32 {
            let lut0 = &luts[lut_base + b * 2];
            let lut1 = &luts[lut_base + b * 2 + 1];
            let strip = &blk_packed[g_base + b * 32..g_base + (b + 1) * 32];
            for r in 0..32 {
                let byte = strip[r];
                sums[r] += lut0[(byte & 0x0F) as usize] as i32 + lut1[(byte >> 4) as usize] as i32;
            }
        }
        let xs = x_scales[g];
        for r in 0..32 {
            acc_f32[r] += (sums[r] as f32) * (blk_scales[r * groups_per_row + g] * xs);
        }
    }
    y_blk.copy_from_slice(&acc_f32);
}

pub struct CocoonUniBackend {
    caps: DeviceCapabilities,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    has_avx2: bool,
}

impl CocoonUniBackend {
    pub fn init() -> Self {
        let has_avx2 = {
            #[cfg(target_arch = "x86_64")]
            {
                std::arch::is_x86_feature_detected!("avx2")
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        };
        let threads = num_cpus();
        let name = format!(
            "Universal CPU ({threads} threads, {})",
            if has_avx2 {
                "AVX2 VPSHUFB Vec-LUT"
            } else {
                "Scalar LUT"
            }
        );
        Self {
            caps: DeviceCapabilities {
                product_line: ProductLine::CocoonUni,
                name,
                total_memory_bytes: 0,
                compute_capability: (0, 0),
                supports_fp4: false,
                supports_tma: false,
                driver_version: "cpu".into(),
                cuda_driver_api: "none".into(),
            },
            has_avx2,
        }
    }

    pub fn run_cpu_bf16_baseline(
        &self,
        w_bf16: &[u16],
        rows: usize,
        cols: usize,
        x: &[f32],
        iters: usize,
    ) -> (Vec<f32>, KernelStats) {
        let mut y = vec![0.0f32; rows];
        let run_once = |y: &mut [f32]| {
            par_chunks_mut_exec(y, 1, |r, dst| {
                let row = &w_bf16[r * cols..(r + 1) * cols];
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += bf16_to_f32(row[c]) * x[c];
                }
                dst[0] = acc;
            });
        };
        run_once(&mut y);
        let t0 = Instant::now();
        for _ in 0..iters {
            run_once(&mut y);
        }
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let bytes = (rows * cols * 2 + cols * 4 + rows * 4) as u64;
        (
            y,
            KernelStats {
                elapsed_ms: avg_ms,
                effective_gb_s: bytes as f64 / (avg_ms * 1e6),
                gflops: (2.0 * (rows * cols) as f64) / (avg_ms * 1e6),
                bytes_moved: bytes,
            },
        )
    }

    pub fn run_packed_vlut_gemv(
        &self,
        packed: &CpuVlutPacked,
        x: &[f32],
        iters: usize,
    ) -> (Vec<f32>, KernelStats) {
        let groups_per_row = packed.cols / GROUP_SIZE;
        let bytes_per_blk = groups_per_row * 32 * 32;
        let mut y = vec![0.0f32; packed.rows];
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = self.has_avx2;

        let run_once = |y: &mut [f32]| {
            let (luts, x_scales) = build_activation_luts(x);
            par_chunks_mut_exec(y, 32, |rb, y_blk| {
                let blk_p = &packed.packed[rb * bytes_per_blk..(rb + 1) * bytes_per_blk];
                let blk_s =
                    &packed.scales[rb * 32 * groups_per_row..(rb + 1) * 32 * groups_per_row];
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe {
                        vlut_row_block_avx2(
                            blk_p,
                            blk_s,
                            groups_per_row,
                            &luts,
                            &x_scales,
                            y_blk,
                        );
                    }
                    return;
                }
                vlut_row_block_scalar(blk_p, blk_s, groups_per_row, &luts, &x_scales, y_blk);
            });
        };

        run_once(&mut y);
        let t0 = Instant::now();
        for _ in 0..iters {
            run_once(&mut y);
        }
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let bytes = (packed.byte_size() + packed.cols * 4 + packed.rows * 4) as u64;
        (
            y,
            KernelStats {
                elapsed_ms: avg_ms,
                effective_gb_s: bytes as f64 / (avg_ms * 1e6),
                gflops: (2.0 * (packed.rows * packed.cols) as f64) / (avg_ms * 1e6),
                bytes_moved: bytes,
            },
        )
    }
}

impl CocoonBackend for CocoonUniBackend {
    fn capabilities(&self) -> &DeviceCapabilities {
        &self.caps
    }

    fn run_stratum_a_gemv(
        &self,
        weights: &StratumATensor,
        x: &[f32],
        iters: usize,
    ) -> Result<(Vec<f32>, KernelStats), BackendError> {
        let packed = CpuVlutPacked::from_stratum_a(weights)?;
        Ok(self.run_packed_vlut_gemv(&packed, x, iters))
    }

    fn run_stratum_b_zip_gemm(
        &self,
        weights: &TcaTbeTensor,
        x_batch: &[f32],
        batch_k: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, KernelStats), BackendError> {
        let decoded = weights.decode_bf16();
        let t0 = Instant::now();
        let mut y = vec![0.0f32; batch_k * weights.rows];
        for _ in 0..iters {
            for k in 0..batch_k {
                let xk = &x_batch[k * weights.cols..(k + 1) * weights.cols];
                let yk = &mut y[k * weights.rows..(k + 1) * weights.rows];
                par_chunks_mut_exec(yk, 1, |r, dst| {
                    let row = &decoded[r * weights.cols..(r + 1) * weights.cols];
                    let mut acc = 0.0f32;
                    for c in 0..weights.cols {
                        acc += bf16_to_f32(row[c]) * xk[c];
                    }
                    dst[0] = acc;
                });
            }
        }
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let bytes = (weights.byte_size() + batch_k * (weights.cols + weights.rows) * 4) as u64;
        Ok((
            y,
            KernelStats {
                elapsed_ms: avg_ms,
                effective_gb_s: bytes as f64 / (avg_ms * 1e6),
                gflops: (2.0 * (batch_k * weights.rows * weights.cols) as f64) / (avg_ms * 1e6),
                bytes_moved: bytes,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cocoon_format::generate_llm_bf16_weights;

    #[test]
    fn avx2_four_russians_vlut_matches_dequantized_reference() {
        let rows = 128;
        let cols = 512;
        let w = generate_llm_bf16_weights(rows, cols, 0.025, 7);
        let sa = StratumATensor::from_bf16(&w, rows, cols).unwrap();
        let approx = sa.dequantize_f32();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.13).sin()) * 0.5).collect();

        let mut ref_y = vec![0.0f32; rows];
        for r in 0..rows {
            let mut acc = 0.0f32;
            for c in 0..cols {
                acc += approx[r * cols + c] * x[c];
            }
            ref_y[r] = acc;
        }

        let uni = CocoonUniBackend::init();
        let (vlut_y, _) = uni.run_stratum_a_gemv(&sa, &x, 1).unwrap();

        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in ref_y.iter().zip(vlut_y.iter()) {
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos > 0.995, "AVX2 Four-Russians Vec-LUT cosine similarity was {cos:.5}");
    }
}
