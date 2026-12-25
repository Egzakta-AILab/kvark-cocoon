//! Reusable Continuous-Batch Graph Table & Canonical 64-Token Prefix Cache (`blocks::paged_batch`).
//!
//! Lifts `B = 1..=64` batch slot metadata management, lazy per-`B` CUDA Graph capture,
//! 8-slot wave-sliced metadata packing (for legacy 8-slot kernels), and canonical 64-token
//! prefix-state indexing into the shared block library so every engine (`Qwen3.8`,
//! `Inkling-2`, `Qwen3.8-Flash-Next`, etc.) reaches `B = 64` + CUDA Graphs + prefix cache
//! without duplicating boilerplate.

use cocoon_core::BackendError;
use cocoon_nv::driver::{CuDevicePtr, CuGraphExec, CuStream};
use cocoon_nv::CocoonNvBackend;
use std::collections::HashMap;

/// Maximum concurrent batch size supported by the shared block library.
pub const BLOCK_MAX_BATCH: usize = 64;

/// Reusable per-`B` CUDA Graph table + GPU slot/pos metadata buffer for `B = 1..=max_batch`.
pub struct BatchGraphTable {
    pub max_batch: usize,
    pub decode_graphs: Vec<Option<CuGraphExec>>,
    pub prefill_graphs: Vec<Option<CuGraphExec>>,
    pub tp_greedy_graphs: Vec<Option<CuGraphExec>>,
    /// Device buffer layout: `[slot_ids: u32 * max_batch][pos_arr: u32 * max_batch]`.
    pub d_meta: CuDevicePtr,
    /// Optional wave-sliced 64-byte (`[sid0..7, pos0..7]`) blocks for legacy 8-slot kernels.
    pub d_wave_meta: CuDevicePtr,
    pub slot_pos: Vec<usize>,
}

impl BatchGraphTable {
    /// Allocate a `BatchGraphTable` on GPU for up to `max_batch` concurrent slots (`1..=64`).
    pub fn alloc(nv: &CocoonNvBackend, req_max_batch: usize, stream: CuStream) -> Result<(Self, usize), BackendError> {
        let max_batch = req_max_batch.clamp(1, BLOCK_MAX_BATCH);
        let meta_bytes = max_batch * 2 * 4;
        let n_waves = max_batch.div_ceil(8);
        let wave_bytes = n_waves * 64;
        let d_meta = nv.drv.alloc(meta_bytes)?;
        let d_wave_meta = nv.drv.alloc(wave_bytes)?;
        nv.drv.memset_zero_async(d_meta, meta_bytes, stream)?;
        nv.drv.memset_zero_async(d_wave_meta, wave_bytes, stream)?;
        Ok((
            Self {
                max_batch,
                decode_graphs: vec![None; max_batch + 1],
                prefill_graphs: vec![None; max_batch + 1],
                tp_greedy_graphs: vec![None; max_batch + 1],
                d_meta,
                d_wave_meta,
                slot_pos: vec![0usize; max_batch],
            },
            meta_bytes + wave_bytes,
        ))
    }

    #[inline]
    pub fn d_slot_ids(&self) -> CuDevicePtr {
        self.d_meta
    }

    #[inline]
    pub fn d_pos_arr(&self) -> CuDevicePtr {
        self.d_meta + (self.max_batch * 4) as u64
    }

    #[inline]
    pub fn d_wave_ptr(&self, wave_idx: usize) -> CuDevicePtr {
        self.d_wave_meta + (wave_idx * 64) as u64
    }

    /// Upload `[sids, pos_arr]` into `d_meta` AND wave-packed `[sid0..7, pos0..7]` into `d_wave_meta`.
    pub fn upload_step_meta(&self, nv: &CocoonNvBackend, sids: &[usize], stream: CuStream) -> Result<(), BackendError> {
        let b = sids.len();
        debug_assert!(b <= self.max_batch);
        let mut flat = vec![0u32; self.max_batch * 2];
        for (bi, &sid) in sids.iter().enumerate() {
            flat[bi] = sid as u32;
            flat[self.max_batch + bi] = self.slot_pos[sid] as u32;
        }
        nv.drv.upload_into_stream(self.d_meta, &flat, stream)?;

        let n_waves = b.div_ceil(8);
        let mut waves = vec![0u32; n_waves * 16];
        for (bi, &sid) in sids.iter().enumerate() {
            let w = bi / 8;
            let k = bi % 8;
            waves[w * 16 + k] = sid as u32;
            waves[w * 16 + 8 + k] = self.slot_pos[sid] as u32;
        }
        nv.drv.upload_into_stream(self.d_wave_meta, &waves, stream)?;
        Ok(())
    }

    /// Execute `launch_body` directly or through a lazily-captured per-`B` CUDA Graph.
    pub fn run_or_capture<F>(
        &mut self,
        nv: &CocoonNvBackend,
        b: usize,
        is_decode_logits: bool,
        use_graphs: bool,
        stream: CuStream,
        launch_body: F,
    ) -> Result<(), BackendError>
    where
        F: FnOnce() -> Result<(), BackendError>,
    {
        if !use_graphs {
            return launch_body();
        }
        let table = if is_decode_logits {
            &mut self.decode_graphs
        } else {
            &mut self.prefill_graphs
        };
        if table[b].is_none() {
            nv.drv.sync_stream(stream)?;
            nv.drv.begin_capture(stream)?;
            let cap_res = launch_body();
            let graph = nv.drv.end_capture(stream)?;
            cap_res?;
            let exec = nv.drv.instantiate_graph(graph)?;
            nv.drv.destroy_graph(graph);
            table[b] = Some(exec);
        }
        nv.drv.launch_graph(table[b].unwrap(), stream)
    }

    /// Release all captured CUDA Graphs and device buffers.
    pub fn destroy(&mut self, nv: &CocoonNvBackend) {
        for g in self
            .decode_graphs
            .iter_mut()
            .chain(self.prefill_graphs.iter_mut())
            .chain(self.tp_greedy_graphs.iter_mut())
        {
            if let Some(exec) = g.take() {
                nv.drv.destroy_graph_exec(exec);
            }
        }
        if self.d_meta != 0 {
            nv.drv.free(self.d_meta);
            self.d_meta = 0;
        }
        if self.d_wave_meta != 0 {
            nv.drv.free(self.d_wave_meta);
            self.d_wave_meta = 0;
        }
    }
}

/// Canonical 64-token-aligned prefix hash index (deterministic FNV-1a-64 chain, zero external crates).
pub const CANONICAL_PREFIX_GRANULARITY: usize = 64;

/// Compute deterministic rolling prefix hash over `tokens` (must be multiple of 64 tokens for canonical caching).
#[inline]
pub fn hash_token_prefix(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Reusable LRU index mapping canonical 64-token prefix hashes -> snapshot slot IDs.
pub struct CanonicalPrefixIndex {
    cap: usize,
    tick: u64,
    by_hash: HashMap<u64, (usize, usize, u64)>, // hash -> (snap_slot, prefix_len, last_used_tick)
    slot_hashes: Vec<Option<u64>>,
}

impl CanonicalPrefixIndex {
    pub fn new(cap: usize) -> Self {
        Self {
            cap,
            tick: 0,
            by_hash: HashMap::new(),
            slot_hashes: vec![None; cap],
        }
    }

    /// Find the longest cached canonical 64-token prefix strictly shorter than `prompt.len()`.
    pub fn lookup_longest(&mut self, prompt: &[u32]) -> Option<(usize, usize)> {
        if self.cap == 0 || prompt.len() <= CANONICAL_PREFIX_GRANULARITY {
            return None;
        }
        let max_len = ((prompt.len() - 1) / CANONICAL_PREFIX_GRANULARITY) * CANONICAL_PREFIX_GRANULARITY;
        let mut len = max_len;
        while len >= CANONICAL_PREFIX_GRANULARITY {
            let h = hash_token_prefix(&prompt[..len]);
            if let Some(entry) = self.by_hash.get_mut(&h) {
                if entry.1 == len {
                    self.tick += 1;
                    entry.2 = self.tick;
                    return Some((entry.0, len));
                }
            }
            len -= CANONICAL_PREFIX_GRANULARITY;
        }
        None
    }

    /// Allocate or reuse a snapshot slot for a canonical 64-token-aligned prefix.
    pub fn reserve_slot(&mut self, prefix_tokens: &[u32]) -> Option<usize> {
        if self.cap == 0
            || prefix_tokens.is_empty()
            || prefix_tokens.len() % CANONICAL_PREFIX_GRANULARITY != 0
        {
            return None;
        }
        let h = hash_token_prefix(prefix_tokens);
        self.tick += 1;
        if let Some(entry) = self.by_hash.get_mut(&h) {
            entry.2 = self.tick;
            return Some(entry.0);
        }
        // Prefer an unused slot; otherwise evict LRU slot
        let slot = if let Some(free) = self.slot_hashes.iter().position(|x| x.is_none()) {
            free
        } else {
            let (&victim_h, &(victim_slot, _, _)) = self
                .by_hash
                .iter()
                .min_by_key(|(_, v)| v.2)?;
            self.by_hash.remove(&victim_h);
            victim_slot
        };
        self.slot_hashes[slot] = Some(h);
        self.by_hash.insert(h, (slot, prefix_tokens.len(), self.tick));
        Some(slot)
    }

    pub fn clear(&mut self) {
        self.by_hash.clear();
        for s in &mut self.slot_hashes {
            *s = None;
        }
    }

    pub fn len(&self) -> usize {
        self.by_hash.len()
    }
}

/// Reusable 64-token Paged BF16 KV Pool for arbitrary full-attention layer counts (`head_dim = 256`).
/// Shared across dense/hybrid engines (`Qwen3.8-27B`, `Qwen3.8-Flash-Next`) to unlock `B = 1..=64`
/// + long context (32K-40K) inside H200 VRAM with 0-ULP batch-invariant Split-K FlashDecoding.
pub const KV_BLOCK_TOKENS: usize = 64;
pub const PAGED_KV_NUM_SPLITS: u32 = 8;

pub struct PagedKvPool {
    pub max_batch: usize,
    pub max_seq: usize,
    pub max_blocks_per_slot: usize,
    pub num_phys_blocks: usize,
    pub num_full_layers: usize,
    pub nq: usize,
    pub nkv: usize,
    pub head_dim: usize,
    /// Per full-attention layer K & V physical pools: `[num_phys_blocks, 64, nkv * head_dim]` BF16.
    pub d_k_pools: Vec<CuDevicePtr>,
    pub d_v_pools: Vec<CuDevicePtr>,
    /// Device block table `[max_batch, max_blocks_per_slot]` U32.
    pub d_block_tables: CuDevicePtr,
    /// Split-K scratch: `d_part_o [max_batch, nq, num_splits, head_dim]` F32,
    /// `d_part_ml [max_batch, nq, num_splits, 2]` F32.
    pub d_part_o: CuDevicePtr,
    pub d_part_ml: CuDevicePtr,
    /// Host mirror of block tables and free-block stack.
    pub host_tables: Vec<Vec<u32>>,
    pub free_blocks: Vec<u32>,
}

impl PagedKvPool {
    /// Allocate a VRAM-adaptive Paged BF16 KV pool for `max_batch` concurrent slots (`1..=64`).
    #[allow(clippy::too_many_arguments)]
    pub fn alloc(
        nv: &CocoonNvBackend,
        max_batch: usize,
        max_seq: usize,
        num_full_layers: usize,
        nq: usize,
        nkv: usize,
        head_dim: usize,
        target_kv_bytes: usize,
        stream: CuStream,
    ) -> Result<(Self, usize), BackendError> {
        let max_blocks_per_slot = max_seq.div_ceil(KV_BLOCK_TOKENS);
        let bytes_per_block_all_layers = num_full_layers * KV_BLOCK_TOKENS * nkv * head_dim * 2 * 2;
        let min_blocks = max_blocks_per_slot.max(16);
        let max_possible = max_batch * max_blocks_per_slot;
        let num_phys_blocks = (target_kv_bytes / bytes_per_block_all_layers.max(1))
            .clamp(min_blocks, max_possible);

        let pool_layer_bytes = num_phys_blocks * KV_BLOCK_TOKENS * nkv * head_dim * 2;
        let mut d_k_pools = Vec::with_capacity(num_full_layers);
        let mut d_v_pools = Vec::with_capacity(num_full_layers);
        let mut total_bytes = 0usize;
        for _ in 0..num_full_layers {
            let dk = nv.drv.alloc(pool_layer_bytes)?;
            let dv = nv.drv.alloc(pool_layer_bytes)?;
            nv.drv.memset_zero_async(dk, pool_layer_bytes, stream)?;
            nv.drv.memset_zero_async(dv, pool_layer_bytes, stream)?;
            d_k_pools.push(dk);
            d_v_pools.push(dv);
            total_bytes += pool_layer_bytes * 2;
        }
        let bt_bytes = max_batch * max_blocks_per_slot * 4;
        let d_block_tables = nv.drv.alloc(bt_bytes)?;
        nv.drv.memset_zero_async(d_block_tables, bt_bytes, stream)?;
        total_bytes += bt_bytes;

        let part_o_bytes = max_batch * nq * (PAGED_KV_NUM_SPLITS as usize) * head_dim * 4;
        let part_ml_bytes = max_batch * nq * (PAGED_KV_NUM_SPLITS as usize) * 2 * 4;
        let d_part_o = nv.drv.alloc(part_o_bytes)?;
        let d_part_ml = nv.drv.alloc(part_ml_bytes)?;
        total_bytes += part_o_bytes + part_ml_bytes;

        let free_blocks: Vec<u32> = (0..num_phys_blocks as u32).rev().collect();
        let host_tables = vec![Vec::new(); max_batch];
        Ok((
            Self {
                max_batch,
                max_seq,
                max_blocks_per_slot,
                num_phys_blocks,
                num_full_layers,
                nq,
                nkv,
                head_dim,
                d_k_pools,
                d_v_pools,
                d_block_tables,
                d_part_o,
                d_part_ml,
                host_tables,
                free_blocks,
            },
            total_bytes,
        ))
    }

    #[inline]
    pub fn slot_block_table_ptr(&self, sid: usize) -> CuDevicePtr {
        self.d_block_tables + ((sid * self.max_blocks_per_slot) * 4) as u64
    }

    /// Ensure slot `sid` owns physical blocks covering `total_tokens` positions and sync its GPU block table row.
    pub fn ensure_tokens(
        &mut self,
        nv: &CocoonNvBackend,
        sid: usize,
        total_tokens: usize,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let need_blks = total_tokens.div_ceil(KV_BLOCK_TOKENS);
        if need_blks > self.max_blocks_per_slot {
            return Err(BackendError::Shape(format!(
                "PagedKvPool slot {sid} needs {need_blks} blocks > max_blocks_per_slot {}",
                self.max_blocks_per_slot
            )));
        }
        let cur = self.host_tables[sid].len();
        if need_blks <= cur {
            return Ok(());
        }
        let add = need_blks - cur;
        if self.free_blocks.len() < add {
            return Err(BackendError::Device(format!(
                "PagedKvPool out of physical blocks (need {add}, free {})",
                self.free_blocks.len()
            )));
        }
        for _ in 0..add {
            let blk = self.free_blocks.pop().unwrap();
            self.host_tables[sid].push(blk);
        }
        let dst = self.slot_block_table_ptr(sid) + (cur * 4) as u64;
        nv.drv.upload_into_stream(dst, &self.host_tables[sid][cur..], stream)?;
        Ok(())
    }

    /// Return all physical blocks owned by `sid` back to the free stack.
    pub fn free_slot(&mut self, sid: usize) {
        if sid < self.host_tables.len() {
            while let Some(blk) = self.host_tables[sid].pop() {
                self.free_blocks.push(blk);
            }
        }
    }

    pub fn stats(&self) -> (usize, usize) {
        (self.num_phys_blocks, self.free_blocks.len())
    }

    pub fn destroy(&mut self, nv: &CocoonNvBackend) {
        for &p in &self.d_k_pools {
            if p != 0 { nv.drv.free(p); }
        }
        for &p in &self.d_v_pools {
            if p != 0 { nv.drv.free(p); }
        }
        self.d_k_pools.clear();
        self.d_v_pools.clear();
        for p in [&mut self.d_block_tables, &mut self.d_part_o, &mut self.d_part_ml] {
            if *p != 0 {
                nv.drv.free(*p);
                *p = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_prefix_index_alignment_and_lru_eviction() {
        let mut idx = CanonicalPrefixIndex::new(2);
        let p1: Vec<u32> = (0..128).collect();
        let p2: Vec<u32> = (1000..1128).collect();
        let p3: Vec<u32> = (2000..2128).collect();
        // Non-multiple of 64 rejected
        assert_eq!(idx.reserve_slot(&p1[..65]), None);
        let s1 = idx.reserve_slot(&p1).unwrap();
        let s2 = idx.reserve_slot(&p2).unwrap();
        assert_ne!(s1, s2);
        // Lookup with continuation tokens hits p1 (128 tokens)
        let mut q1 = p1.clone();
        q1.extend_from_slice(&[999, 1000, 1001]);
        assert_eq!(idx.lookup_longest(&q1), Some((s1, 128)));
        // Inserting p3 evicts p2 (LRU since p1 was just touched)
        let s3 = idx.reserve_slot(&p3).unwrap();
        assert_eq!(s3, s2);
        let mut q2 = p2.clone();
        q2.push(42);
        assert_eq!(idx.lookup_longest(&q2), None);
        assert_eq!(idx.lookup_longest(&q1), Some((s1, 128)));
    }
}
