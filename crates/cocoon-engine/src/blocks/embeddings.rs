//! Reusable Token & N-gram Embedding Block (`blocks::embeddings`).
//!
//! Supports BF16 token embedding tables (with optional Gemma-style `sqrt(H)` scaling)
//! and deterministic CPU `f64` n-gram table hashing / lookup references.

use crate::blocks::norms::BlockMicrobench;
use cocoon_core::BackendError;
use cocoon_nv::driver::{CuDevicePtr, CuStream};
use cocoon_nv::CocoonNvBackend;

/// Token embedding table lookup specification.
#[derive(Debug, Clone, Copy)]
pub struct TokenEmbeddingBlock {
    pub vocab_size: usize,
    pub hidden_size: usize,
    /// Optional multiplier applied after embedding lookup (`1.0` for Qwen/Inkling2, `sqrt(H)` for Gemma-4).
    pub scale: f32,
}

impl TokenEmbeddingBlock {
    pub const fn new(vocab_size: usize, hidden_size: usize, scale: f32) -> Self {
        Self { vocab_size, hidden_size, scale }
    }

    /// Decode a BF16 row into F32 on CPU (`f64` reference precision for tests).
    #[inline]
    pub fn bf16_to_f64(bits: u16) -> f64 {
        f32::from_bits((bits as u32) << 16) as f64
    }

    /// Exact CPU `f64` reference lookup for a token batch from a host BF16 embedding table.
    pub fn forward_cpu_f64(&self, table_bf16: &[u16], token_ids: &[u32]) -> Vec<f64> {
        let h = self.hidden_size;
        let sc = self.scale as f64;
        let mut out = vec![0.0f64; token_ids.len() * h];
        for (r, &tid) in token_ids.iter().enumerate() {
            let row = (tid as usize).min(self.vocab_size.saturating_sub(1));
            let src = &table_bf16[row * h..(row + 1) * h];
            let dst = &mut out[r * h..(r + 1) * h];
            for c in 0..h {
                dst[c] = Self::bf16_to_f64(src[c]) * sc;
            }
        }
        out
    }

    /// Gather embeddings from host BF16 table and upload into `d_out` (F32, `[m, hidden_size]`).
    pub fn gather_host_bf16_to_gpu(
        &self,
        nv: &CocoonNvBackend,
        table_bf16: &[u16],
        token_ids: &[u32],
        d_out: CuDevicePtr,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let h = self.hidden_size;
        let sc = self.scale;
        let mut buf = vec![0.0f32; token_ids.len() * h];
        for (r, &tid) in token_ids.iter().enumerate() {
            let row = (tid as usize).min(self.vocab_size.saturating_sub(1));
            let src = &table_bf16[row * h..(row + 1) * h];
            let dst = &mut buf[r * h..(r + 1) * h];
            if sc == 1.0 {
                for c in 0..h {
                    dst[c] = f32::from_bits((src[c] as u32) << 16);
                }
            } else {
                for c in 0..h {
                    dst[c] = f32::from_bits((src[c] as u32) << 16) * sc;
                }
            }
        }
        nv.drv.upload_into_stream(d_out, &buf, stream)
    }

    /// Gather embeddings directly from GPU BF16 table `d_embed_bf16` via `bf16_embed_row_f32`
    /// when `scale == 1.0` (single token decode fast path) or host gather fallback.
    pub fn gather_gpu_bf16(
        &self,
        nv: &CocoonNvBackend,
        d_embed_bf16: CuDevicePtr,
        token_ids: &[u32],
        d_out: CuDevicePtr,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let h = self.hidden_size as u32;
        for (i, &tid) in token_ids.iter().enumerate() {
            let clamped = (tid as usize).min(self.vocab_size.saturating_sub(1)) as u32;
            let dst = d_out + ((i * self.hidden_size * 4) as u64);
            nv.launch_bf16_embed_row(d_embed_bf16, dst, clamped, h, stream)?;
        }
        if (self.scale - 1.0).abs() > 1e-6 && !token_ids.is_empty() {
            let total = (token_ids.len() * self.hidden_size) as u32;
            let ok = nv.launch_blocks_vec_scale_inplace(d_out, total, self.scale, stream)?;
            if !ok {
                return Err(BackendError::Device(
                    "TokenEmbeddingBlock scale kernel (blocks_vec_scale_inplace) unavailable".into(),
                ));
            }
        }
        Ok(())
    }

    /// Deterministic N-gram polynomial hash (`Engram` / `PLE` n-gram table index).
    #[inline]
    pub fn ngram_hash_index(tokens: &[u32], prime: u64, table_rows: u64) -> usize {
        let mut acc: u64 = 0;
        for &t in tokens {
            acc = acc.wrapping_mul(prime).wrapping_add(t as u64 + 1);
        }
        (acc % table_rows.max(1)) as usize
    }

    /// Microbench host-or-device gather bandwidth.
    pub fn microbench_gpu(
        &self,
        nv: &CocoonNvBackend,
        d_embed_bf16: CuDevicePtr,
        token_ids: &[u32],
        d_out: CuDevicePtr,
        iters: u32,
        stream: CuStream,
    ) -> Result<BlockMicrobench, BackendError> {
        self.gather_gpu_bf16(nv, d_embed_bf16, token_ids, d_out, stream)?;
        nv.drv.sync_stream(stream)?;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            self.gather_gpu_bf16(nv, d_embed_bf16, token_ids, d_out, stream)?;
        }
        nv.drv.sync_stream(stream)?;
        let elapsed_ns = (t0.elapsed().as_nanos() as u64) / (iters.max(1) as u64);
        // Read BF16 (2 B) + write F32 (4 B) per element
        let bytes = (token_ids.len() as u64) * (self.hidden_size as u64) * 6;
        Ok(BlockMicrobench {
            block: "embeddings",
            op: "bf16_embed_gather",
            bytes_moved: bytes,
            flops: (token_ids.len() as u64) * (self.hidden_size as u64),
            elapsed_ns,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_f64_embedding_and_ngram_row_independence() {
        let blk = TokenEmbeddingBlock::new(64, 32, 1.0);
        let mut table = vec![0u16; 64 * 32];
        for r in 0..64 {
            for c in 0..32 {
                let f = ((r * 7 + c * 3) as f32) * 0.01 - 1.0;
                table[r * 32 + c] = (f.to_bits() >> 16) as u16;
            }
        }
        let ref_single = blk.forward_cpu_f64(&table, &[17]);
        for batch in [&[3u32, 17][..], &[17, 0, 5, 9][..], &[63, 12, 17, 1, 2][..]] {
            let out = blk.forward_cpu_f64(&table, batch);
            let idx = batch.iter().position(|&x| x == 17).unwrap();
            let row = &out[idx * 32..(idx + 1) * 32];
            for c in 0..32 {
                assert_eq!(row[c].to_bits(), ref_single[c].to_bits());
            }
        }
        // N-gram hash determinism check
        let h1 = TokenEmbeddingBlock::ngram_hash_index(&[101, 202, 303], 1_000_003, 131_072);
        let h2 = TokenEmbeddingBlock::ngram_hash_index(&[101, 202, 303], 1_000_003, 131_072);
        assert_eq!(h1, h2);
        assert!(h1 < 131_072);
    }

    #[test]
    fn gpu_bf16_embed_parity_and_row_independence() {
        let Ok(nv) = CocoonNvBackend::init(0) else {
            if std::env::var("COCOON_REQUIRE_GPU").ok().as_deref() == Some("1") {
                panic!("COCOON_REQUIRE_GPU=1 set but CUDA unavailable");
            }
            eprintln!("[gpu-test-skip] blocks::embeddings::gpu_bf16_embed_parity_and_row_independence");
            return;
        };
        let stream = nv.drv.create_stream().unwrap();
        let blk = TokenEmbeddingBlock::new(32, 128, 1.0);
        let mut table = vec![0u16; 32 * 128];
        for r in 0..32 {
            for c in 0..128 {
                let f = ((r * 11 + c * 5) % 97) as f32 * 0.02 - 0.9;
                table[r * 128 + c] = (f.to_bits() >> 16) as u16;
            }
        }
        let d_tab = nv.drv.upload(&table).unwrap();
        let d_out = nv.drv.alloc(8 * 128 * 4).unwrap();

        let ref1 = blk.forward_cpu_f64(&table, &[11]);
        blk.gather_gpu_bf16(&nv, d_tab, &[11], d_out, stream).unwrap();
        nv.drv.sync_stream(stream).unwrap();
        let mut g1 = vec![0.0f32; 128];
        nv.drv.download(d_out, &mut g1).unwrap();
        for c in 0..128 {
            assert_eq!(g1[c] as f64, ref1[c]);
        }

        blk.gather_gpu_bf16(&nv, d_tab, &[0, 5, 11, 29, 3], d_out, stream).unwrap();
        nv.drv.sync_stream(stream).unwrap();
        let mut gm = vec![0.0f32; 5 * 128];
        nv.drv.download(d_out, &mut gm).unwrap();
        for c in 0..128 {
            assert_eq!(gm[2 * 128 + c].to_bits(), g1[c].to_bits());
        }
        let mb = blk.microbench_gpu(&nv, d_tab, &[0, 5, 11, 29], d_out, 10, stream).unwrap();
        eprintln!("{}", mb.format_line());
        let _ = nv.drv.free(d_tab);
        let _ = nv.drv.free(d_out);
        let _ = nv.drv.destroy_stream(stream);
    }
}
