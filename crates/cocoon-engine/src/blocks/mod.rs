//! Work Order #3 (W1) Model Factory — Reusable Block Library.
//!
//! Each block module provides:
//! - exact CPU `f64` reference implementation,
//! - phase-keyed GPU dispatch (`ExecPhase::Prefill` vs `ExecPhase::Decode`),
//! - deterministic row-independence fuzz tests, and
//! - a bandwidth/compute microbench reporter (`BlockMicrobench`).

pub mod attention;
pub mod block_engine;
pub mod dense;
pub mod dflash2;
pub mod dp_router;
pub mod draft;
pub mod dsv41_dpep;
pub mod dsv41_mxfp4_engine;
pub mod dsv41_pcie_ep;
pub mod embeddings;
pub mod lm_head;
pub mod moe;
pub mod mtp_batch;
pub mod norms;
pub mod paged_batch;
pub mod pp_stage;
pub mod prefix_index;
pub mod qwen4_exp;
pub mod recurrent;
pub mod sam_lookup;
pub mod serve_sched;
pub mod sharded_engine;
pub mod solospec;
pub mod svila;
pub mod tp_comm;
pub mod tp_nvlink;

pub use attention::{AttentionBlock, AttentionKind};
pub use block_engine::{BlockEngine, BlockExecutionPlan, BlockModelConfig};
pub use dense::{DenseLinearBlock, SwiGluMlpBlock};
pub use draft::{
    DFlash2Config, DrafterBlock, DrafterCatalogEntry, DrafterInput, DrafterKind, DrafterProposals,
    DrafterVramBudget, MtpDraftFuseBlock, DRAFTER_CATALOG, MAX_DRAFTER_BLOCK_LEN,
};
pub use embeddings::TokenEmbeddingBlock;
pub use lm_head::LmHeadBlock;
pub use moe::{MoeBlock, RouterActivation};
pub use norms::{BlockMicrobench, RmsNormBlock, RmsNormKind};
pub use paged_batch::{
    BatchGraphTable, CanonicalPrefixIndex, PagedKvPool, BLOCK_MAX_BATCH,
    CANONICAL_PREFIX_GRANULARITY, KV_BLOCK_TOKENS, PAGED_KV_NUM_SPLITS,
};
pub use recurrent::{GdnRecurrentBlock, ShortConvBlock};
pub use sam_lookup::{SamLookupPool, StreamSam};
