//! Cocoon Core IR, Hardware Backend Trait, Bytecode Command Tape, and Hybrid CoW State Ring.
//! Zero external crate dependencies — pure Rust `std`.

use cocoon_format::{StratumATensor, TcaTbeTensor};
use std::fmt;

#[derive(Debug)]
pub enum BackendError {
    Unavailable(String),
    Device(String),
    Shape(String),
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(s) => write!(f, "backend unavailable: {s}"),
            Self::Device(s) => write!(f, "device/driver error: {s}"),
            Self::Shape(s) => write!(f, "shape mismatch: {s}"),
        }
    }
}

impl std::error::Error for BackendError {}

/// The three first-class Cocoon accelerator product lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProductLine {
    CocoonNv,
    CocoonAmd,
    CocoonUni,
}

/// Physical memory residency tier managed by Cocoon's Actor Fabric.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryTier {
    Tier0Vram = 0,
    Tier1RamOrUnified = 1,
    Tier2Nvme = 2,
}

#[derive(Debug, Clone)]
pub struct DeviceCapabilities {
    pub product_line: ProductLine,
    pub name: String,
    pub total_memory_bytes: u64,
    pub compute_capability: (u32, u32),
    pub supports_fp4: bool,
    pub supports_tma: bool,
    pub driver_version: String,
    pub cuda_driver_api: String,
}

/// Forth-inspired compact 64-byte bytecode command word (1 cache line).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpWord64 {
    pub opcode: u16,
    pub layer_id: u16,
    pub flags: u32,
    pub expert_id: u32,
    pub batch_tokens: u32,
    pub src_slot: u64,
    pub dst_slot: u64,
    pub weight_handle: u64,
    pub aux0: u64,
    pub aux1: u64,
    pub aux2: u64,
}

pub mod opcodes {
    pub const NOP: u16 = 0x0000;
    pub const LOAD_KDA_STATE: u16 = 0x0001;
    pub const KDA_RECURRENT_STEP: u16 = 0x0002;
    pub const MLA_DSA_ATTENTION: u16 = 0x0003;
    pub const ATTNRES_SKIP_MERGE: u16 = 0x0004;
    pub const PRE_ATTN_PREDICT: u16 = 0x0005;
    pub const DRAFT_VLUT_2BIT: u16 = 0x0006;
    pub const STREAM_STRATUM_B: u16 = 0x0007;
    pub const VERIFY_ZIP_GEMM: u16 = 0x0008;
    pub const SAMPLE_REJECT: u16 = 0x0009;
    pub const EMIT_TOKEN_PKT: u16 = 0x000A;
}

impl OpWord64 {
    pub fn new(opcode: u16, layer_id: u16, expert_id: u32, batch_tokens: u32) -> Self {
        Self {
            opcode,
            layer_id,
            flags: 0,
            expert_id,
            batch_tokens,
            src_slot: 0,
            dst_slot: 0,
            weight_handle: 0,
            aux0: 0,
            aux1: 0,
            aux2: 0,
        }
    }
}

/// Copy-on-Write Hybrid State Ring for speculative execution on hybrid recurrent + attention models
/// (Kimi K3.1's 69 KDA recurrent delta layers + 24 Gated DSA/MLA KV layers).
#[derive(Debug, Clone)]
pub struct HybridStateRing {
    pub max_draft_k: usize,
    pub state_dim: usize,
    committed_kda: Vec<f32>,
    committed_kv_len: usize,
    kda_snapshots: Vec<Vec<f32>>,
    kv_len_snapshots: Vec<usize>,
    working_kda: Vec<f32>,
    working_kv_len: usize,
}

impl HybridStateRing {
    pub fn new(state_dim: usize, max_draft_k: usize) -> Self {
        Self {
            max_draft_k,
            state_dim,
            committed_kda: vec![0.0; state_dim],
            committed_kv_len: 0,
            kda_snapshots: Vec::with_capacity(max_draft_k + 1),
            kv_len_snapshots: Vec::with_capacity(max_draft_k + 1),
            working_kda: vec![0.0; state_dim],
            working_kv_len: 0,
        }
    }

    pub fn committed_kda(&self) -> &[f32] {
        &self.committed_kda
    }

    pub fn committed_kv_len(&self) -> usize {
        self.committed_kv_len
    }

    pub fn begin_draft_burst(&mut self) {
        self.kda_snapshots.clear();
        self.kv_len_snapshots.clear();
        self.working_kda.copy_from_slice(&self.committed_kda);
        self.working_kv_len = self.committed_kv_len;
        self.kda_snapshots.push(self.working_kda.clone());
        self.kv_len_snapshots.push(self.working_kv_len);
    }

    pub fn step_draft_kda(&mut self, decay: f32, delta: &[f32]) {
        assert_eq!(delta.len(), self.state_dim);
        for (s, &d) in self.working_kda.iter_mut().zip(delta.iter()) {
            *s = (*s) * decay + d;
        }
        self.working_kv_len += 1;
        self.kda_snapshots.push(self.working_kda.clone());
        self.kv_len_snapshots.push(self.working_kv_len);
    }

    pub fn commit_prefix(&mut self, accepted_tokens: usize) {
        let idx = accepted_tokens.min(self.kda_snapshots.len().saturating_sub(1));
        self.committed_kda.copy_from_slice(&self.kda_snapshots[idx]);
        self.committed_kv_len = self.kv_len_snapshots[idx];
        self.working_kda.copy_from_slice(&self.committed_kda);
        self.working_kv_len = self.committed_kv_len;
        self.kda_snapshots.clear();
        self.kv_len_snapshots.clear();
    }
}

#[derive(Debug, Clone, Copy)]
pub struct KernelStats {
    pub elapsed_ms: f64,
    pub effective_gb_s: f64,
    pub gflops: f64,
    pub bytes_moved: u64,
}

/// Unified hardware backend trait shared across `cocoon-nv`, `cocoon-amd`, and `cocoon-uni`.
pub trait CocoonBackend: Send + Sync {
    fn capabilities(&self) -> &DeviceCapabilities;

    fn run_stratum_a_gemv(
        &self,
        weights: &StratumATensor,
        x: &[f32],
        iters: usize,
    ) -> Result<(Vec<f32>, KernelStats), BackendError>;

    fn run_stratum_b_zip_gemm(
        &self,
        weights: &TcaTbeTensor,
        x_batch: &[f32],
        batch_k: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, KernelStats), BackendError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opword64_is_exact_cache_line() {
        assert_eq!(std::mem::size_of::<OpWord64>(), 64);
        assert_eq!(std::mem::align_of::<OpWord64>(), 64);
    }

    #[test]
    fn hybrid_cow_state_ring_rolls_back_kda_and_mla_exactly() {
        let mut ring = HybridStateRing::new(4, 8);
        ring.begin_draft_burst();
        ring.step_draft_kda(0.9, &[1.0, 2.0, 3.0, 4.0]);
        ring.step_draft_kda(0.9, &[1.0, 1.0, 1.0, 1.0]);
        ring.step_draft_kda(0.9, &[9.0, 9.0, 9.0, 9.0]);

        ring.commit_prefix(2);
        assert_eq!(ring.committed_kv_len(), 2);
        assert!((ring.committed_kda()[0] - 1.9).abs() < 1e-6);
        assert!((ring.committed_kda()[3] - 4.6).abs() < 1e-6);

        ring.begin_draft_burst();
        ring.step_draft_kda(0.5, &[100.0, 100.0, 100.0, 100.0]);
        ring.commit_prefix(0);
        assert_eq!(ring.committed_kv_len(), 2);
        assert!((ring.committed_kda()[0] - 1.9).abs() < 1e-6);
    }
}
