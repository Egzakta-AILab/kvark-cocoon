# Changelog

All notable releases of Kvark Cocoon.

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
