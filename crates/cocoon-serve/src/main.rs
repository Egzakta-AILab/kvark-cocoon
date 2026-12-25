//! `cocoon-serve` — Kvark Cocoon (Apache-2.0) OpenAI-Compatible Streaming LLM Server & CLI.
//!
//! - Default full Apache-2.0 builds wire in `cocoon_enterprise::EnterpriseHooks` (batched serving,
//!   paged KV cache, shared prefix cache, Prometheus `/metrics`, audit log, and multi-GPU hooks).
//! - Minimal single-user builds (`--no-default-features`) invoke `cocoon_serve_core` exclusively.

fn main() {
    #[cfg(feature = "enterprise")]
    {
        cocoon_serve_core::run_main(
            "Kvark Cocoon v0.9.0 (Apache-2.0)",
            &cocoon_enterprise::EnterpriseHooks,
        );
    }
    #[cfg(not(feature = "enterprise"))]
    {
        cocoon_serve_core::run_main(
            cocoon_serve_core::COCOON_EDITION_CORE,
            &cocoon_serve_core::CoreHooks,
        );
    }
}
