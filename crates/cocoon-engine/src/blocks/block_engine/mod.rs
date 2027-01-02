//! Factory F3 — Generic `ModelSpec`-Driven `BlockEngine` (`blocks::block_engine`).
//!
//! Executes arbitrary L0/L1 `ModelSpec` architectures assembled purely from reusable `blocks::*`
//! without per-model family Rust files:
//! - Mixers: Dense GQA, Sliding-Window GQA, GatedDeltaNet (GDN), and Sparse Indexed QSA metadata
//! - FFNs: Dense SwiGLU, Dense GeGLU, Routed MoE (+ optional shared expert)
//! - Weight formats: BF16, FP8-b128 (`weight` + `weight_scale_inv`), NVFP4-g16 (`weight` + `weight_scale` + `weight_scale_2`)
//! - Serving capabilities: streaming, continuous batching, 64-token Paged KV (`PagedKvPool`),
//!   lazy per-`B` CUDA Graphs (`BatchGraphTable`), and bit-exact preemption (`PreemptedSlotRamState`).
//! - Machine-checked invariants in `proofs/block_engine_f3_safety.lean`.

pub mod b6_ergo;
pub mod b6_kimi;
pub mod b6_loop_glm;
pub mod b6_mamba2;
pub mod config;
pub mod cpu;
pub mod gpu;

pub use config::{BlockExecutionPlan, BlockLayerRoute, BlockModelConfig, BlockMoeScoring};
pub use cpu::{CpuBlockModel, CpuBlockSession, CpuPagedKvPool};
pub use gpu::BlockEngine;
