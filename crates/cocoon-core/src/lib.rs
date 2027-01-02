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

/// Opaque device buffer handle managed by a `BlockDeviceBackend`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceBufferHandle(pub u64);

/// Quantization layout tag understood by `BlockDeviceBackend` projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockWeightQuant {
    F32,
    Bf16,
    Fp16,
    Fp8E4m3,
    Nvfp4G16,
    GgufQ4K,
    GgufQ6K,
    GgufQ8_0,
}

/// Gated FFN activation family supported by `BlockDeviceBackend::activation_gated`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GatedActivationKind {
    SwiGlu,
    GeGlu,
    ClampedRelu2,
}

/// RoPE pair layout (`Interleaved` = GPT-NeoX even/odd pairs; `HalfSplit` = Llama/Qwen first/second half).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeLayout {
    HalfSplit,
    Interleaved,
}

/// Portable Hardware Abstraction Layer (~14 primitives) for executing declarative `ModelSpec`
/// graphs on any accelerator (NVIDIA CUDA, AMD ROCm/HIP, Apple Metal, Intel SYCL, or CPU).
///
/// Backends can port incrementally by delegating unimplemented primitives to
/// `CpuBlockDeviceBackend` while maintaining exact numerical conformance.
pub trait BlockDeviceBackend: Send + Sync {
    /// 1. Report backend capabilities, memory capacity, and hardware family.
    fn device_info(&self) -> &DeviceCapabilities;

    /// 2a. Allocate `bytes` of zero-initialized device memory.
    fn alloc_buffer(&self, bytes: usize) -> Result<DeviceBufferHandle, BackendError>;

    /// 2b. Free a device buffer previously allocated via `alloc_buffer`.
    fn free_buffer(&self, handle: DeviceBufferHandle) -> Result<(), BackendError>;

    /// 3a. Copy host bytes into device buffer `dst` at byte offset `offset`.
    fn copy_h2d(&self, dst: DeviceBufferHandle, offset: usize, src: &[u8]) -> Result<(), BackendError>;

    /// 3b. Copy bytes from device buffer `src` at byte offset `offset` into host slice `dst`.
    fn copy_d2h(&self, src: DeviceBufferHandle, offset: usize, dst: &mut [u8]) -> Result<(), BackendError>;

    /// 4. Block until all previously submitted operations on this backend complete.
    fn synchronize(&self) -> Result<(), BackendError>;

    /// 5. RMSNorm (`out[i] = (x[i] / rms) * (weight[i] + weight_offset)`).
    fn rms_norm(
        &self,
        out: &mut [f32],
        x: &[f32],
        weight: &[f32],
        eps: f32,
        weight_offset: f32,
    ) -> Result<(), BackendError>;

    /// 6. Apply Rotary Positional Embeddings in-place to `q` (`n_heads * head_dim`) and `k` (`n_kv * head_dim`).
    #[allow(clippy::too_many_arguments)]
    fn rope_apply(
        &self,
        q: &mut [f32],
        k: &mut [f32],
        pos: usize,
        head_dim: usize,
        rotary_dim: usize,
        theta: f32,
        layout: RopeLayout,
    ) -> Result<(), BackendError>;

    /// 7. Matrix-vector projection (`y = W * x`, `W` is `[out_dim, in_dim]`) with f64-accurate accumulation.
    fn gemv_dense(
        &self,
        out: &mut [f32],
        weight: &[f32],
        x: &[f32],
        out_dim: usize,
        in_dim: usize,
        _quant: BlockWeightQuant,
    ) -> Result<(), BackendError>;

    /// 8. Batched / prefill matrix multiplication (`Y[m, n] = X[m, k] * W[n, k]^T`).
    ///
    /// Default implementation calls `gemv_dense` per token row.
    #[allow(clippy::too_many_arguments)]
    fn gemm_prefill(
        &self,
        out: &mut [f32],
        weight: &[f32],
        x: &[f32],
        m: usize,
        n: usize,
        k: usize,
        quant: BlockWeightQuant,
    ) -> Result<(), BackendError> {
        if out.len() != m * n || x.len() != m * k {
            return Err(BackendError::Shape(format!(
                "gemm_prefill shape mismatch: m={m}, n={n}, k={k}, out={}, x={}",
                out.len(),
                x.len()
            )));
        }
        for row in 0..m {
            self.gemv_dense(
                &mut out[row * n..(row + 1) * n],
                weight,
                &x[row * k..(row + 1) * k],
                n,
                k,
                quant,
            )?;
        }
        Ok(())
    }

    /// 9. Single-token causal GQA/MQA attention decode against flat contiguous K/V cache slices.
    #[allow(clippy::too_many_arguments)]
    fn paged_attention_decode(
        &self,
        out: &mut [f32],
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<(), BackendError>;

    /// 10. Causal prefill attention for `q_len` queries ending at total length `total_seq_len`.
    #[allow(clippy::too_many_arguments)]
    fn paged_attention_prefill(
        &self,
        out: &mut [f32],
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        q_len: usize,
        past_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<(), BackendError> {
        let q_stride = n_heads * head_dim;
        if q.len() != q_len * q_stride || out.len() != q_len * q_stride {
            return Err(BackendError::Shape("paged_attention_prefill shape mismatch".into()));
        }
        for t in 0..q_len {
            self.paged_attention_decode(
                &mut out[t * q_stride..(t + 1) * q_stride],
                &q[t * q_stride..(t + 1) * q_stride],
                k_cache,
                v_cache,
                past_len + t + 1,
                n_heads,
                n_kv_heads,
                head_dim,
                scale,
            )?;
        }
        Ok(())
    }

    /// 11. Gated FFN elementwise activation (`SwiGLU`, `GeGLU`, or `ClampedRelu2`).
    fn activation_gated(
        &self,
        out: &mut [f32],
        gate: &[f32],
        up: &[f32],
        kind: GatedActivationKind,
    ) -> Result<(), BackendError>;

    /// 12. Scaled in-place residual accumulation (`dst[i] += scale * src[i]`).
    fn residual_add(&self, dst: &mut [f32], src: &[f32], scale: f32) -> Result<(), BackendError>;

    /// 13. Deterministic top-K MoE router selecting `(expert_idx, normalized_weight)` pairs.
    fn moe_route_topk(
        &self,
        logits: &[f32],
        top_k: usize,
        use_sigmoid: bool,
    ) -> Result<Vec<(usize, f32)>, BackendError>;

    /// 14. Single-step linear recurrent update (`state = decay * state + delta`, `out = state`).
    fn recurrent_step_gdn_or_ssm(
        &self,
        state: &mut [f32],
        decay: f32,
        delta: &[f32],
    ) -> Result<(), BackendError>;
}

/// Exact `f64`-accumulated pure-Rust CPU reference implementation of `BlockDeviceBackend`.
///
/// Used both as the conformance oracle for new hardware backends (ROCm / Metal / SYCL) and as
/// the automatic fallback for unimplemented primitives during incremental backend bring-up.
pub struct CpuBlockDeviceBackend {
    caps: DeviceCapabilities,
    buffers: std::sync::Mutex<std::collections::HashMap<u64, Vec<u8>>>,
    next_id: std::sync::atomic::AtomicU64,
}

impl Default for CpuBlockDeviceBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuBlockDeviceBackend {
    pub fn new() -> Self {
        Self {
            caps: DeviceCapabilities {
                product_line: ProductLine::CocoonUni,
                name: "CPU Reference (f64-accumulated)".into(),
                total_memory_bytes: 0,
                compute_capability: (0, 0),
                supports_fp4: false,
                supports_tma: false,
                driver_version: "cpu-ref".into(),
                cuda_driver_api: "none".into(),
            },
            buffers: std::sync::Mutex::new(std::collections::HashMap::new()),
            next_id: std::sync::atomic::AtomicU64::new(1),
        }
    }
}

impl BlockDeviceBackend for CpuBlockDeviceBackend {
    fn device_info(&self) -> &DeviceCapabilities {
        &self.caps
    }

    fn alloc_buffer(&self, bytes: usize) -> Result<DeviceBufferHandle, BackendError> {
        let id = self.next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut guard = self
            .buffers
            .lock()
            .map_err(|_| BackendError::Device("cpu buffer lock poisoned".into()))?;
        guard.insert(id, vec![0u8; bytes]);
        Ok(DeviceBufferHandle(id))
    }

    fn free_buffer(&self, handle: DeviceBufferHandle) -> Result<(), BackendError> {
        let mut guard = self
            .buffers
            .lock()
            .map_err(|_| BackendError::Device("cpu buffer lock poisoned".into()))?;
        guard
            .remove(&handle.0)
            .map(|_| ())
            .ok_or_else(|| BackendError::Device(format!("unknown buffer handle {}", handle.0)))
    }

    fn copy_h2d(&self, dst: DeviceBufferHandle, offset: usize, src: &[u8]) -> Result<(), BackendError> {
        let mut guard = self
            .buffers
            .lock()
            .map_err(|_| BackendError::Device("cpu buffer lock poisoned".into()))?;
        let buf = guard
            .get_mut(&dst.0)
            .ok_or_else(|| BackendError::Device(format!("unknown buffer handle {}", dst.0)))?;
        let end = offset
            .checked_add(src.len())
            .ok_or_else(|| BackendError::Shape("copy_h2d offset overflow".into()))?;
        if end > buf.len() {
            return Err(BackendError::Shape(format!(
                "copy_h2d out of bounds: {end} > {}",
                buf.len()
            )));
        }
        buf[offset..end].copy_from_slice(src);
        Ok(())
    }

    fn copy_d2h(&self, src: DeviceBufferHandle, offset: usize, dst: &mut [u8]) -> Result<(), BackendError> {
        let guard = self
            .buffers
            .lock()
            .map_err(|_| BackendError::Device("cpu buffer lock poisoned".into()))?;
        let buf = guard
            .get(&src.0)
            .ok_or_else(|| BackendError::Device(format!("unknown buffer handle {}", src.0)))?;
        let end = offset
            .checked_add(dst.len())
            .ok_or_else(|| BackendError::Shape("copy_d2h offset overflow".into()))?;
        if end > buf.len() {
            return Err(BackendError::Shape(format!(
                "copy_d2h out of bounds: {end} > {}",
                buf.len()
            )));
        }
        dst.copy_from_slice(&buf[offset..end]);
        Ok(())
    }

    fn synchronize(&self) -> Result<(), BackendError> {
        Ok(())
    }

    fn rms_norm(
        &self,
        out: &mut [f32],
        x: &[f32],
        weight: &[f32],
        eps: f32,
        weight_offset: f32,
    ) -> Result<(), BackendError> {
        if out.len() != x.len() || weight.len() != x.len() || x.is_empty() {
            return Err(BackendError::Shape("rms_norm length mismatch".into()));
        }
        let sum_sq: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv_rms = 1.0 / ((sum_sq / (x.len() as f64)) + (eps as f64)).sqrt();
        for ((o, &xi), &wi) in out.iter_mut().zip(x.iter()).zip(weight.iter()) {
            *o = ((xi as f64) * inv_rms * ((wi as f64) + (weight_offset as f64))) as f32;
        }
        Ok(())
    }

    fn rope_apply(
        &self,
        q: &mut [f32],
        k: &mut [f32],
        pos: usize,
        head_dim: usize,
        rotary_dim: usize,
        theta: f32,
        layout: RopeLayout,
    ) -> Result<(), BackendError> {
        if head_dim == 0 || rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) {
            return Err(BackendError::Shape("invalid rope head_dim/rotary_dim".into()));
        }
        if !q.len().is_multiple_of(head_dim) || !k.len().is_multiple_of(head_dim) {
            return Err(BackendError::Shape("q/k length not divisible by head_dim".into()));
        }
        let half = rotary_dim / 2;
        let apply_vec = |buf: &mut [f32]| {
            for head in buf.chunks_exact_mut(head_dim) {
                for i in 0..half {
                    let freq = 1.0f64 / (theta as f64).powf((2 * i) as f64 / (rotary_dim as f64));
                    let angle = (pos as f64) * freq;
                    let (sin_a, cos_a) = angle.sin_cos();
                    let (idx0, idx1) = match layout {
                        RopeLayout::HalfSplit => (i, i + half),
                        RopeLayout::Interleaved => (2 * i, 2 * i + 1),
                    };
                    let x0 = head[idx0] as f64;
                    let x1 = head[idx1] as f64;
                    head[idx0] = (x0 * cos_a - x1 * sin_a) as f32;
                    head[idx1] = (x0 * sin_a + x1 * cos_a) as f32;
                }
            }
        };
        apply_vec(q);
        apply_vec(k);
        Ok(())
    }

    fn gemv_dense(
        &self,
        out: &mut [f32],
        weight: &[f32],
        x: &[f32],
        out_dim: usize,
        in_dim: usize,
        _quant: BlockWeightQuant,
    ) -> Result<(), BackendError> {
        if out.len() != out_dim || x.len() != in_dim || weight.len() != out_dim * in_dim {
            return Err(BackendError::Shape("gemv_dense shape mismatch".into()));
        }
        for r in 0..out_dim {
            let row = &weight[r * in_dim..(r + 1) * in_dim];
            let mut acc = 0.0f64;
            for (&w, &xv) in row.iter().zip(x.iter()) {
                acc += (w as f64) * (xv as f64);
            }
            out[r] = acc as f32;
        }
        Ok(())
    }

    fn paged_attention_decode(
        &self,
        out: &mut [f32],
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<(), BackendError> {
        if n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) || seq_len == 0 {
            return Err(BackendError::Shape("invalid attention head or seq_len config".into()));
        }
        let kv_stride = n_kv_heads * head_dim;
        if out.len() != n_heads * head_dim
            || q.len() != n_heads * head_dim
            || k_cache.len() < seq_len * kv_stride
            || v_cache.len() < seq_len * kv_stride
        {
            return Err(BackendError::Shape("paged_attention_decode buffer mismatch".into()));
        }
        let group = n_heads / n_kv_heads;
        let mut scores = vec![0.0f64; seq_len];
        for h in 0..n_heads {
            let kvh = h / group;
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let mut max_s = f64::NEG_INFINITY;
            for (t, slot) in scores.iter_mut().enumerate().take(seq_len) {
                let kh = &k_cache[t * kv_stride + kvh * head_dim..t * kv_stride + (kvh + 1) * head_dim];
                let dot: f64 = qh.iter().zip(kh.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
                let s = dot * (scale as f64);
                *slot = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut denom = 0.0f64;
            for s in scores.iter_mut() {
                *s = (*s - max_s).exp();
                denom += *s;
            }
            let oh = &mut out[h * head_dim..(h + 1) * head_dim];
            for d in 0..head_dim {
                let mut acc = 0.0f64;
                for (t, &w) in scores.iter().enumerate() {
                    let v = v_cache[t * kv_stride + kvh * head_dim + d] as f64;
                    acc += (w / denom) * v;
                }
                oh[d] = acc as f32;
            }
        }
        Ok(())
    }

    fn activation_gated(
        &self,
        out: &mut [f32],
        gate: &[f32],
        up: &[f32],
        kind: GatedActivationKind,
    ) -> Result<(), BackendError> {
        if out.len() != gate.len() || out.len() != up.len() {
            return Err(BackendError::Shape("activation_gated length mismatch".into()));
        }
        for ((o, &g), &u) in out.iter_mut().zip(gate.iter()).zip(up.iter()) {
            let gf = g as f64;
            let uf = u as f64;
            let act = match kind {
                GatedActivationKind::SwiGlu => gf / (1.0 + (-gf).exp()),
                GatedActivationKind::GeGlu => {
                    let c = (2.0f64 / std::f64::consts::PI).sqrt();
                    0.5 * gf * (1.0 + (c * (gf + 0.044715 * gf * gf * gf)).tanh())
                }
                GatedActivationKind::ClampedRelu2 => {
                    let r = gf.clamp(0.0, 16.0);
                    r * r
                }
            };
            *o = (act * uf) as f32;
        }
        Ok(())
    }

    fn residual_add(&self, dst: &mut [f32], src: &[f32], scale: f32) -> Result<(), BackendError> {
        if dst.len() != src.len() {
            return Err(BackendError::Shape("residual_add length mismatch".into()));
        }
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = ((*d as f64) + (scale as f64) * (s as f64)) as f32;
        }
        Ok(())
    }

    fn moe_route_topk(
        &self,
        logits: &[f32],
        top_k: usize,
        use_sigmoid: bool,
    ) -> Result<Vec<(usize, f32)>, BackendError> {
        if top_k == 0 || top_k > logits.len() {
            return Err(BackendError::Shape("invalid moe_route_topk top_k".into()));
        }
        let mut probs: Vec<(usize, f64)> = if use_sigmoid {
            logits
                .iter()
                .enumerate()
                .map(|(i, &v)| (i, 1.0 / (1.0 + (-(v as f64)).exp())))
                .collect()
        } else {
            let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let exps: Vec<f64> = logits.iter().map(|&v| ((v as f64) - max_v).exp()).collect();
            let sum: f64 = exps.iter().sum();
            exps.into_iter().enumerate().map(|(i, e)| (i, e / sum)).collect()
        };
        // Canonical deterministic tie-break by ascending expert_idx
        probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        probs.truncate(top_k);
        let norm: f64 = probs.iter().map(|&(_, w)| w).sum();
        Ok(probs
            .into_iter()
            .map(|(idx, w)| (idx, (if norm > 0.0 { w / norm } else { 0.0 }) as f32))
            .collect())
    }

    fn recurrent_step_gdn_or_ssm(
        &self,
        state: &mut [f32],
        decay: f32,
        delta: &[f32],
    ) -> Result<(), BackendError> {
        if state.len() != delta.len() {
            return Err(BackendError::Shape("recurrent_step length mismatch".into()));
        }
        for (s, &d) in state.iter_mut().zip(delta.iter()) {
            *s = ((*s as f64) * (decay as f64) + (d as f64)) as f32;
        }
        Ok(())
    }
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

    #[test]
    fn block_device_backend_cpu_reference_all_primitives() {
        let b = CpuBlockDeviceBackend::new();
        assert_eq!(b.device_info().product_line, ProductLine::CocoonUni);
        b.synchronize().unwrap();

        // Buffer alloc / h2d / d2h / bounds / free
        let h = b.alloc_buffer(16).unwrap();
        b.copy_h2d(h, 4, &[1, 2, 3, 4]).unwrap();
        let mut rd = [0u8; 4];
        b.copy_d2h(h, 4, &mut rd).unwrap();
        assert_eq!(rd, [1, 2, 3, 4]);
        assert!(b.copy_h2d(h, 14, &[1, 2, 3, 4]).is_err());
        b.free_buffer(h).unwrap();
        assert!(b.free_buffer(h).is_err());

        // RMSNorm
        let mut out = [0.0f32; 4];
        b.rms_norm(&mut out, &[3.0, 4.0, 0.0, 0.0], &[1.0; 4], 0.0, 0.0).unwrap();
        let inv = 1.0 / (25.0f32 / 4.0).sqrt();
        assert!((out[0] - 3.0 * inv).abs() < 1e-5);
        assert!((out[1] - 4.0 * inv).abs() < 1e-5);

        // RoPE at pos=0 is identity, pos=1 preserves norm
        let mut q = [1.0f32, 0.0, 0.0, 1.0];
        let mut k = [1.0f32, 0.0, 0.0, 1.0];
        b.rope_apply(&mut q, &mut k, 0, 4, 4, 10000.0, RopeLayout::HalfSplit).unwrap();
        assert!((q[0] - 1.0).abs() < 1e-6 && (q[3] - 1.0).abs() < 1e-6);
        b.rope_apply(&mut q, &mut k, 1, 4, 4, 10000.0, RopeLayout::Interleaved).unwrap();
        let norm_sq: f32 = q.iter().map(|v| v * v).sum();
        assert!((norm_sq - 2.0).abs() < 1e-5);

        // GEMV & Prefill GEMM
        let w = [1.0f32, 2.0, 3.0, 4.0]; // 2x2
        let mut y = [0.0f32; 2];
        b.gemv_dense(&mut y, &w, &[5.0, 6.0], 2, 2, BlockWeightQuant::Bf16).unwrap();
        assert_eq!(y, [17.0, 39.0]);
        let mut ym = [0.0f32; 4];
        b.gemm_prefill(&mut ym, &w, &[5.0, 6.0, 1.0, 0.0], 2, 2, 2, BlockWeightQuant::Bf16).unwrap();
        assert_eq!(ym, [17.0, 39.0, 1.0, 3.0]);

        // Paged attention decode & prefill
        let mut ao = [0.0f32; 2];
        b.paged_attention_decode(&mut ao, &[1.0, 0.0], &[1.0, 0.0, 0.0, 1.0], &[10.0, 20.0, 30.0, 40.0], 2, 1, 1, 2, 1.0).unwrap();
        assert!(ao[0] > 10.0 && ao[0] < 30.0);
        let mut ap = [0.0f32; 4];
        b.paged_attention_prefill(&mut ap, &[1.0, 0.0, 1.0, 0.0], &[1.0, 0.0, 0.0, 1.0], &[10.0, 20.0, 30.0, 40.0], 2, 0, 1, 1, 2, 1.0).unwrap();
        assert!((ap[0] - 10.0).abs() < 1e-5); // causal token 0 attends only to pos 0
        assert!((ap[2] - ao[0]).abs() < 1e-5); // causal token 1 matches decode at seq_len=2

        // Gated activations, residual, MoE router, recurrent step
        let mut act = [0.0f32; 2];
        b.activation_gated(&mut act, &[2.0, -1.0], &[3.0, 5.0], GatedActivationKind::ClampedRelu2).unwrap();
        assert_eq!(act, [12.0, 0.0]);
        let mut dst = [1.0f32, 2.0];
        b.residual_add(&mut dst, &[10.0, 20.0], 0.5).unwrap();
        assert_eq!(dst, [6.0, 12.0]);
        let topk = b.moe_route_topk(&[0.1, 2.0, 2.0, -1.0], 2, true).unwrap();
        assert_eq!(topk[0].0, 1);
        assert_eq!(topk[1].0, 2); // deterministic tie-break
        assert!((topk[0].1 + topk[1].1 - 1.0).abs() < 1e-5);
        let mut st = [2.0f32, 4.0];
        b.recurrent_step_gdn_or_ssm(&mut st, 0.5, &[1.0, 1.0]).unwrap();
        assert_eq!(st, [2.0, 3.0]);
    }
}
