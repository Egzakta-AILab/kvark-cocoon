//! `cocoon-serve` — Kvark Cocoon (Apache-2.0) OpenAI/Anthropic-Compatible Streaming LLM Server & CLI.
//!
//! Unified single binary wiring `cocoon_batch::BatchServeHooks` (batched serving, paged KV cache,
//! shared prefix cache, Prometheus `/metrics`, audit log, Model Factory `BlockEngine`, and multi-GPU hooks) unconditionally.

fn main() {
    cocoon_serve_core::run_main(
        concat!("Kvark Cocoon v", env!("CARGO_PKG_VERSION"), " (Apache-2.0)"),
        &cocoon_batch::BatchServeHooks,
    );
}
