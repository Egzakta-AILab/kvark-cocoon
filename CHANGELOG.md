# Changelog

All notable releases of Kvark Cocoon.

## [Unreleased]

## [0.9.1] - 2027-01-01

### Added
- **Native Single-File GGUF Support for `Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF` Across ALL NVIDIA GPUs (`8 GB..141 GB`, `sm_80..sm_121`) & ALL Setups (`ptx_qwen4_gguf.rs`, `qwen4_gguf_launch.rs`, `qwen4_gguf.rs`, `cocoon-format/src/{gguf,profile}.rs`, `cocoon-tok/src/lib.rs`, `cocoon-engine/src/blocks/dflash2.rs`, `cocoon-serve-core/src/{lib,doctor}.rs`, Lean 4 proved in `proofs/qwen4_sparkle22_gguf_safety.lean`):**
  - **5 additive pure-ASCII PTX 8.0 (`sm_80` portable) kernels** (`ptx_qwen4_gguf.rs`, `bare_f32=0`, `0 B` dynamic SMEM, `0` spills across `sm_80..sm_120a`, CUDA-Graph safe, atomic-free): `q4_gguf_embed_gather_hc_f32`, `q4_gguf_gemm_f32`, `q4_gguf_moe_gu_silu_f32`, `q4_gguf_moe_down_reduce_f32`, and `q4_gguf_moe_down_accum_f32` executing native GGUF `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`, and `F32` weights directly on GPU with exact `ggml` super-block math.
  - **Zero-external-file embedded GGUF BPE tokenizer & single-command CLI (`cocoon-tok`, `cocoon-serve-core`):** loads `tokenizer.ggml.{tokens,merges,token_type}` directly from the `.gguf` file, adds selective `--pull hf://org/repo[:QUANT][@rev]` downloading (`UD-Q4_K_XL`, `UD-Q6_K_XL`, `Q8_0`, `DFlash2-F16`, `DFlash2-Q8_0`), `--dflash2 <path|hf://...>`, and hardware-tier `doctor` / `setup` recommendations for `8 GB` (`3-Tier NVMe`), `16–24 GB` (`DEVICEMAP` Mapped-RAM), and `32–141 GB` (`Full-VRAM`).
  - **Zero-VRAM `IQ4_NL`/`Q8_0` PLE, built-in `blk.40` MTP-3, companion `DFlash2-F16/Q8_0.gguf` & `0-ULP` Batch Invariance (`qwen4_gguf.rs`, `qwen4.rs`, `dflash2.rs`, `profile.rs`):** runs `per_layer_token_embd.weight` (`IQ4_NL` `72 B/row` or `Q8_0` `136 B/row`) straight from host mmap/pread with zero VRAM, supports built-in `blk.40` `MTP-3` and `DFlash2-F16/Q8_0.gguf` (`DraftLmHead::Gguf` sharing base `output.weight`), and admits `portable_gguf_sm80`, `portable_gguf_moe_sm80`, `mapped_gguf_sm80`, and `tiered_gguf_sm80` in `NumericProfile::is_batch_invariant()`.
  - **Built-in `blk.40` `MTP-3` in `DEVICEMAP-ZERO-COPY` (`>= 20 GiB` GPUs) & Ampere `sm_86` `GDN` `bf16s` `Contig32` `0-ULP` Parity (`crates/cocoon-engine/src/qwen4.rs`, `crates/cocoon-nv/src/lib.rs`, Lean 4 proved in `proofs/sparkle22_devicemap_mtp_and_sm86_gdn_safety.lean`):** enables resident-VRAM `blk.40` `MTP-3` (`mtp_max_b <= 4` default, `220 MiB` zero-overlap scratch aliasing, `1,280 MiB` `batch_pool_reserve`) in tiered DEVICEMAP mode on `>= 20 GiB` GPUs (`RTX 3090 24 GB`, `RTX 4090 24 GB`, `RTX 5090 32 GB Q6`) while strictly isolating `8–16 GB` consumer cards and 3-Tier NVMe; routes `sm_86` and `nv != 32` `state_bf16` GDN decode to the canonical contiguous-32 K-reduction tree in `ProfileMode::Attested` so `MTP=0 == MTP-3 == DFlash2` (`0-ULP`) across `sm_80..sm_121`.
  - **`ptx_qwen4_gguf_v2` `Q8_0_SOA` `v4.u32` + `dp4a` + Canonical Split-K, 24 GB Tier-0 Reclamation, `PLE: RAM` Auto-Load & `sm_90`/`sm_86` `0-ULP` Fixes (`ptx_qwen4_gguf_v2.rs`, `qwen4_gguf_launch.rs`, `qwen4.rs`, `dflash2.rs`, Lean 4 proved in `proofs/qwen4_sparkle22_gguf_v2_roofline_and_0ulp.lean`):** adds 7 additive pure-ASCII `sm_80` PTX kernels (`0 B` spills across `sm_80..sm_120a`, lazy `4.63 MiB` scratch) delivering zero-requant `Q8_0_SOA` `dp4a` + canonical Split-K GEMM (`lm_head` `89.0%` of raw GDDR7 peak, `attn_qkv` `2.72x` faster), 4-row/CTA SMEM `moe_up_swiglu_v2`, 8-warp `moe_down_reduce_v2`, and dense K-quant `dp4a` (`blk.40` MTP); reclaims `+2.3 GiB` (`+1,100+` hot Tier-0 slots) on 24 GB cards (`RTX 3090`/`RTX 4090`) while keeping host-embed `blk.40` `MTP-3`; auto-loads `per_layer_token_embd.weight` into `PLE: RAM` when host RAM fits; fixes Hopper `sm_90` GGUF lossless `BF16` KV + `can_inline_prefix_snap` + calibrated adaptive-K `DFlash2` and Ampere `sm_86` `want_gdn_pingpong` in `Attested`. Live 6-card `v2` vs `llama.cpp b13866` cloud sweep pending.
  - **Tight-VRAM Full-VRAM Fit (`32 GB` Q6 + `24 GB` VMM-Aligned `WeightArena` & Contiguous Slabs + Packed WY-64 Bound + Total `0-ULP` Lazy-Graph OOM Fallback, Lean 4 proved in `proofs/qwen4_sparkle22_gguf_v1132_fit_and_routing.lean` & `proofs/qwen4_sparkle22_gguf_24gb_full_vram_v1140.lean`, 18 theorems):** fits `100%` of `UD-Q6_K_XL` (`10,240/10,240` experts) inside `RTX 5090 32 GB` and `99.2%–99.8%` of `UD-Q4_K_XL` inside `24 GB` (`RTX 4090`/`RTX 3090`) via zero-env lean Qwen4-GGUF PTX profile (`CocoonNvBackend::init_with_profile`), `32 MiB` VMM-aligned `WeightArena`, contiguous recurrent/MTP slabs, exact `wy_cap_m = pc + max_batch * 64` packed WY-64 bound, no-ping-pong 24 GB speculative sizing, and total `0-ULP` eager fallback on all 5 lazy `instantiate_graph` OOM sites — winning **all 6/6 NVIDIA GPU classes** (`RTX PRO 6000 WS`, `H200 SXM`, `RTX 6000 Ada`, `RTX 5090` Q4 & Q6, `RTX 4090`, `RTX 3090`) against `llama.cpp b13866` with `100% 0-ULP` `B=1 == B=4 == B=8` vs `25%–75%` SHA drift and 24 GB `MTP-3` CUDA OOM on `llama.cpp`.
  - **Verification (`5/5` Lean 4 proofs + live RTX 5070 Laptop `sm_120` GPU + 6-card all-win cloud sweep PASS):** live `sm_120` GPU E2E tests verify `Full-VRAM == DEVICEMAP Mapped-RAM == 3-Tier NVMe (4 cold experts)` `0-ULP`, `DEVICEMAP MTP=3 == MTP=0` `0-ULP`, concurrent `B=1 == B=4` `0-ULP`, `MTP=3 == MTP=0` `0-ULP`, `DFlash2-Q8_0.gguf` `0-ULP`, and zero-VRAM `IQ4_NL` PLE. Real 35B `Kvark-Sparkle-2.2-35B-A3B-GGUF` cloud sweeps across all 6 GPU classes (`RTX 3090`, `RTX 4090`, `RTX 5090`, `RTX 6000 Ada`, `RTX PRO 6000 WS 96 GB`, `H200 SXM 141 GB`; identical shared-engine clean Linux build, pending Egzakta CI rebuild; full table in [docs/public/BENCHMARKS.md §9](docs/public/BENCHMARKS.md#9-live-6-card-egzaktakvark-sparkle-22-35b-a3b-gguf-h2h-sweep-vs-llamacpp-b13866)) confirm **6/6 all-card wins** and `100% 0-ULP` `B=1 == B=4 == B=8` across all 6 cards (vs `25%–75%` SHA drift on `llama.cpp b13866`).

## [0.9.0] - 2026-12-24

Unified `0.9.0` release combining desktop/workstation GPU support (`RTX 3090`, `RTX 4090`, `RTX 6000 Ada`), the H200 [`Kvark-Sparkle-2.1-35B-A3B-FP8`](https://huggingface.co/Egzakta/Kvark-Sparkle-2.1-35B-A3B-FP8) multi-user server preview, security and audit-log fixes, CI updates, and rewritten documentation. Formal release signing remains pending.

### Fixed
- TLS and HTTP hardening: made OpenSSL hostname verification (`SSL_set1_host`) and `SSL_get_error` required symbols that fail closed, checked TLS setup return codes and freed handles on error, capped `ssl_read` buffers at 64 MiB, stripped `?query` strings before route matching, rejected malformed or conflicting duplicate `Content-Length` headers with HTTP 400, required API authentication on `GET /v1/spec_stats`, checked the 64 KiB body limit before buffering `POST /v1/records/shred`, and added `SIGTERM`/`SIGINT` graceful shutdown draining.
- Audit log and offline replay hardening (`cocoon-enterprise` and `cocoon-verify`): appended ledger entries on streaming OpenAI/Anthropic completions and stop-string early breaks, surfaced append failures explicitly (Prometheus counter plus HTTP 500 or SSE error), restored the recorded seed on replay, failed replay when expected log probabilities are missing, and required engine fingerprint match by default (opt out via `--allow-fingerprint-mismatch`).
- Tool-calling default: enabled declared tool-name normalization by default (`73.91%`, `68/92` on the 92-task function-calling suite), keeping `--no-normalize-tool-names` to inspect raw output (`39.13%`).
- Licensing and packaging: bumped workspace version from `0.9.0-beta` to `0.9.0`, relicensed the full 18-crate workspace under canonical Apache-2.0 (`LICENSE` and `NOTICE`), removed the commercial Enterprise split so multi-user batching, paged KV cache, shared prompt cache, `/metrics`, audit log, and multi-GPU preview all ship publicly, and updated cross-platform `scripts/stage_public_export.py`.
- CI and PTX checks: widened `.github/workflows/ci.yml` and `gpu-ci.yml` triggers to `main`, `release/**`, `cycle-*`, and `enterprise-server`; added a minimal single-user `--no-default-features` check; updated `scripts/check_ptxas_all.py` to cover `sm_86`, check `-v` register spills, and report legacy `bare_f32` counts as warnings.
- Documentation and charts: rewrote `README.md`, `AGENT_INSTALL.md`, and `docs/public/*.md` in plain language for `0.9.0`; added `KNOWN_ISSUES.md`; added four clean editorial visuals under `docs/public/assets/`.

### Added
- Support and verified single-user benchmarks for `RTX 3090`, `RTX 4090` (`Qwen4` and `Qwen3.8`), and `RTX 6000 Ada 48 GB`.
- H200 `Sparkle 2.1` multi-user preview supporting up to `448` concurrent sessions with speculative decoding, host-RAM embedding offloading, and an `O(1)` prefix-block cache index.
- Independent H200 repeatability check across 192 math and science problems (`0/192` diffs and flips on Cocoon at `72.92%`, vs `192/192` diffs and `31/192` flips swinging `67.19%` to `71.88%` on tuned vLLM).
- Setup and agent tooling: `cocoon-serve doctor`, `cocoon-serve setup`, `--pull hf://...`, and native Anthropic `POST /v1/messages` SSE streaming.
- Upgraded `cocoon-record/3` audit-log format with salted HMAC-SHA256 hiding commitments, fixed-bucket ciphertext padding, ECDSA P-256 checkpoint signing, and external `cocoon-anchor/3` export stream.

### Known caveats carried into `0.9.0`
- The raw-probability bit-exactness check (`0/2,029` diffs) ran with speculative decoding off over short prompts (`18` to `384` tokens); a speculative-on raw-probability test is pending.
- H200 serving throughput compares single runs of Cocoon and stock vLLM against a 3-run median of tuned vLLM, used a higher batch cap (`448` vs `256`) at peak chat, and trails tuned vLLM by `2.4%` at 6 rps and `5.6%` at 8 rps.
- Newer `RTX 50`-series Blackwell cards (`0/6`, including an open quality drop on `RTX 5070 12 GB`) and larger workstation configurations (`0/4`) remain in progress.
- Multi-GPU scaling has only been tested on one H200 with emulated topology. See [KNOWN_ISSUES.md](KNOWN_ISSUES.md) for full details.

## [0.9.0-beta] - 2026-12-07

Early 4-pillar verification milestone (500-prompt accuracy, head-to-head speed, paged KV cache up to 64 users and 128K context, and initial security hardening).

- Added 500-prompt reference fidelity checks across four models and fixed Qwen3.8 pretokenization (`500/500` exact).
- Added paged KV caching (`64`-token blocks), shared prefix cache, and continuous batching up to `64` users.
- Added direct NVMe disk offload (`COCOON_NVME_DIRECT=1`) and standalone CLIs (`cocoon-rashomon`, `cocoon-verify`, `cocoon-horizon-calib`).
- Added initial `cocoon-record/2` ledger, Open-Core split (`Apache-2.0` Core vs commercial Enterprise), and native engines for `Gemma-4-31B-IT` and `Inkling-2-Mini`.

## [0.5.0] - 2026-12-05

- Added direct SafeTensors loaders for `Qwen4` and `Qwen3.8` checkpoints.
- Initial multi-session repeatability checks and RoCE v2 RDMA prototype across two DGX Spark machines.

## [0.1.0] - 2026-12-04

- Initial zero-crate Rust workspace with direct NVMe streaming and embedded GPU kernels.
