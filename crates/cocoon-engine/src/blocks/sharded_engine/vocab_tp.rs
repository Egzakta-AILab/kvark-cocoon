//! 8-Way Vocab-Parallel Embedding & LM-Head Sharding (`ShardedBlockEngine`, `B6b+`).
//!
//! Eliminates `8x` DP replication of `embed_tokens` + `lm_head` (saving `~7.5 GiB/GPU` on
//! `Amazon-FMR/Ergo 1.1T` `V = 262,144, H = 8,192`) while transferring at most `64` bytes
//! per token step (`8` ranks * `(f32 val, u32 global_id)`) for exact deterministic greedy argmax.
//! Formally verified in `proofs/block_engine_b6b_ergo_sharded_safety.lean` Theorems 2a–2c.

use cocoon_core::BackendError;
use cocoon_nv::driver::CuStream;
use cocoon_nv::CocoonNvBackend;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VocabParallelShard {
    pub vocab_size: usize,
    pub world_size: usize,
    pub rank: usize,
    pub shard_vocab: usize,
    pub vocab_offset: usize,
}

impl VocabParallelShard {
    pub fn new(vocab_size: usize, world_size: usize, rank: usize) -> Result<Self, BackendError> {
        if !matches!(world_size, 1 | 2 | 4 | 8) || rank >= world_size {
            return Err(BackendError::Shape(format!(
                "VocabParallelShard invalid world={world_size} rank={rank}"
            )));
        }
        if vocab_size == 0 || !vocab_size.is_multiple_of(world_size) {
            return Err(BackendError::Shape(format!(
                "VocabParallelShard requires vocab_size ({vocab_size}) divisible by world_size ({world_size})"
            )));
        }
        let shard_vocab = vocab_size / world_size;
        Ok(Self {
            vocab_size,
            world_size,
            rank,
            shard_vocab,
            vocab_offset: rank * shard_vocab,
        })
    }

    #[inline]
    pub fn owns_token(&self, token_id: u32) -> Option<usize> {
        let tid = token_id as usize;
        if tid >= self.vocab_offset && tid < self.vocab_offset + self.shard_vocab {
            Some(tid - self.vocab_offset)
        } else {
            None
        }
    }

    /// Emulated `G`-way Vocab-Parallel BF16 `lm_head` projection + `<= 64 B` cross-rank argmax
    /// reduction on GPU (`0-ULP` `G=1 == G=2 == G=4 == G=8`, exact lowest-ID tie-break).
    pub fn run_emulated_lm_head_argmax_gpu(
        nv: &CocoonNvBackend,
        h_final: &[f32],      // [M, H]
        lm_head_bf16: &[u16], // [V, H]
        m: usize,
        v_total: usize,
        h: usize,
        world_size: usize,
        stream: CuStream,
    ) -> Result<(Vec<f32>, Vec<u32>), BackendError> {
        let shard0 = Self::new(v_total, world_size, 0)?;
        let shard_v = shard0.shard_vocab;
        let d_h = nv.drv.upload(h_final)?;

        let mut rank_vals = vec![0.0f32; m * world_size];
        let mut rank_idxs = vec![0u32; m * world_size];
        for r in 0..world_size {
            let off = r * shard_v;
            let w_slice = &lm_head_bf16[off * h..(off + shard_v) * h];
            let d_w = nv.drv.upload(w_slice)?;
            let d_part = nv.drv.upload(&vec![0.0f32; 8 * m * shard_v])?;
            let d_log = nv.drv.upload(&vec![0.0f32; m * shard_v])?;
            let d_rv = nv.drv.upload(&vec![0.0f32; m])?;
            let d_ri = nv.drv.upload(&vec![0u32; m])?;

            // Use canonical T_8 Split-K (chunks=8 on rank-local H) so logits are 100% invariant
            let ok = nv.launch_blocks_t8_splitk_bf16_gemm(
                d_h, d_w, d_part, m as u32, shard_v as u32, h as u32, h as u32, 0, 8, stream,
            )? && nv.launch_blocks_t8_reduce_tree(
                d_part, d_log, (m * shard_v) as u32, 8, stream,
            )? && nv.launch_blocks_vocab_tp_argmax_local(
                d_log, d_rv, d_ri, m as u32, shard_v as u32, off as u32, stream,
            )?;

            if ok {
                nv.drv.sync_stream(stream)?;
                let mut hv = vec![0.0f32; m];
                let mut hi = vec![0u32; m];
                nv.drv.download(d_rv, &mut hv)?;
                nv.drv.download(d_ri, &mut hi)?;
                for row in 0..m {
                    rank_vals[row * world_size + r] = hv[row];
                    rank_idxs[row * world_size + r] = hi[row];
                }
            }
            for p in [d_w, d_part, d_log, d_rv, d_ri] {
                nv.drv.free(p);
            }
            if !ok {
                nv.drv.free(d_h);
                return Err(BackendError::Device("vocab_tp lm_head/argmax kernel unavailable".into()));
            }
        }
        nv.drv.free(d_h);

        let d_rvs = nv.drv.upload(&rank_vals)?;
        let d_ris = nv.drv.upload(&rank_idxs)?;
        let d_ov = nv.drv.upload(&vec![0.0f32; m])?;
        let d_oi = nv.drv.upload(&vec![0u32; m])?;
        let ok = nv.launch_blocks_vocab_tp_argmax_reduce(
            d_rvs, d_ris, d_ov, d_oi, m as u32, world_size as u32, stream,
        )?;
        let mut out_v = vec![0.0f32; m];
        let mut out_i = vec![0u32; m];
        if ok {
            nv.drv.sync_stream(stream)?;
            nv.drv.download(d_ov, &mut out_v)?;
            nv.drv.download(d_oi, &mut out_i)?;
        }
        for p in [d_rvs, d_ris, d_ov, d_oi] {
            nv.drv.free(p);
        }
        if !ok {
            return Err(BackendError::Device("blocks_vocab_tp_argmax_reduce unavailable".into()));
        }
        Ok((out_v, out_i))
    }
}
