# Known issues and open gaps in 0.9.0

This page lists every open gap, unverified claim, and hardware limitation in Kvark Cocoon `0.9.0`. Read it alongside [README.md](README.md) before deciding whether Cocoon fits your workload.

## Repeatability and verification gaps

### Raw-probability check has not yet run with speculative decoding on
Our bit-level probability test (`0` differences out of `2,029` pairs from batch 1 to 448) ran with speculative decoding turned off (`mtp_depth = 0`), short prompts (`18` to `384` tokens), a dirty development build, and the unattested dev flag enabled. Because of that, `NumericProfile::is_batch_invariant()` in `crates/cocoon-format/src/profile.rs` still returns `false` whenever speculative decoding or a drafter is active.

A clean-build raw-probability test with speculative decoding on across longer contexts, cache hits and misses, preemptions, and sampled decoding (`temperature > 0`) above 512 tokens is still pending. Today's speculative-mode evidence covers end-to-end HTTP outputs and grades (`0/192` diffs and flips on 192 hard reasoning problems, `0/400` on 400 multiple-choice items, `0/92` on 92 function-calling tasks, `0/32` at `temperature = 1.0` with a fixed seed, and `0/509` on single-turn prompts).

### What exact repeatability covers
Bit-identical probabilities hold only within a single NVIDIA GPU architecture family (Ampere, Ada, Hopper, or Blackwell). Comparing two different families (for example Ada against Blackwell) produces small differences because native matrix instructions round differently across generations. Cocoon also does not match PyTorch, vLLM, or SGLang outputs bit-for-bit.

### Full reasoning transcripts were not archived
Side-by-side H200 HTTP checks for the 400 multiple-choice items, `temperature = 1.0` sampling, speculative vs non-speculative decoding, and cross-GPU comparison checked complete response text and reasoning text byte for byte. For the 192 hard reasoning problems and 92 function-calling tasks, the saved archives keep parsed answers, the final 300 characters, token counts, and pass/fail verdicts rather than full chain-of-thought transcripts. Archiving complete transcripts is planned.

### vLLM deterministic-mode crash log is not archived
During the H200 [`Kvark-Sparkle-2.1-35B-A3B-FP8`](https://huggingface.co/Egzakta/Kvark-Sparkle-2.1-35B-A3B-FP8) evaluation, tuned vLLM launched with `VLLM_BATCH_INVARIANT=1` exited with an error at boot, but its crash log and exact command line were not saved. Earlier H200 `Qwen4` runs recorded `0` valid boots out of `4` under `VLLM_BATCH_INVARIANT=1` in [d1_competitor_matrix_h200_c3.json](docs/public/benchmarks/d1_competitor_matrix_h200_c3.json). Re-testing newer vLLM releases with archived logs remains open.

### Optional Hopper warp-group matrix kernel drifts under speculation
Experimental Hopper warp-group matrix (`WGMMA`) sparse-attention verification kernels (`COCOON_QSA_VERIFY_2WG_F16=1` and `COCOON_QSA_VERIFY_3WG=1`) improve H200 speed, but they disagreed with non-speculative decode (`HMMA`) on `195` of `509` prompts because of 1-bit rounding differences. Both flags remain off by default in `0.9.0`. The default verification kernel passes `0` of `509` mismatches at both 64 and 256 concurrent requests.

### Formal release signatures remain pending
Evidence JSON files under `docs/public/` are currently unsigned (`evidence_signature` is empty) and carry provisional verdicts until formal release signing finishes.

## H200 multi-user serving caveats (`Sparkle 2.1` preview)

### Single run vs repeated baselines
The H200 `Sparkle 2.1` preview numbers come from single runs of Cocoon and stock vLLM compared against a 3-run median of tuned vLLM. A formal same-day 3-run alternating sweep across all three engines has not yet been executed.

### Unequal batch caps on heavy chat
On the 2-turn chat test at 10 and 12 requests per second, Cocoon ran with a batch cap of `448` while tuned vLLM ran with `256`. Part of Cocoon's lead at those two load levels (`1.33x` and `1.88x`) comes from fitting more active sessions at once. An equal-cap (`256` vs `256`) test has not yet been run.

### Slightly slower at light chat load
With the default exact speculative verification kernel, Cocoon trails tuned vLLM by `2.4%` at 6 requests per second (`5,048` vs `5,171` tok/s, both meeting latency targets 100% of the time) and `5.6%` at 8 requests per second (`5,714` vs `6,052` tok/s, though Cocoon met the latency target more often: `99.4%` vs `98.8%`).

### Memory headroom with speculation enabled
With speculative decoding on and a batch cap of `448`, reserving speculation buffers, recurrent state, and CUDA-graph memory leaves `5.70 million` FP8 KV-cache tokens (`64.5 GiB`), compared with `7.87 million` (`81.0 GiB`) with speculation off and `6.45 million` on tuned vLLM. All seven long-context tests up to `165` concurrent users finished with zero pauses. At `200` concurrent users (`6.89M` tokens demanded), extra requests wait cleanly in the queue (`200/200` completed, `0` drops).

### Synthetic traffic and missing soak test
H200 serving benchmarks used synthetic chat and long-context cache-reuse workloads rather than replayed production traffic. A 24 to 72 hour stability test covering memory, KV cache, and file descriptors under live traffic is still pending.

### Earlier dense `Sparkle 1.0` capacity test is superseded, not resolved
An earlier H200 test on the dense 27B `Sparkle 1.0` model showed `0.904x` correct answers per GPU-hour (`572` vs `633`) and was flagged invalid because the vLLM baseline measured only the tail of a resumed run. Tuning subsequently moved to the mixture-of-experts `Sparkle 2.1` model; the dense 27B capacity run was never cleanly repeated.

### Function-calling normalization changed default behavior
In `0.9.0`, declared tool-name normalization is enabled by default (`73.91%`, `68/92` on the 92-task function-calling suite). Without normalization, raw model output scores `39.13%` (`36/92`). Pass `--no-normalize-tool-names` to restore raw output. A fresh 500-item quality check with normalization enabled by default is recommended before broad rollout.

## Desktop, Blackwell, and workstation GPU gaps

Release `0.9.0` covers only the four Ampere and Ada configurations (`RTX 3090`, `RTX 4090` on `Qwen4` and `Qwen3.8`, and `RTX 6000 Ada 48 GB`). Across all 14 tested consumer and workstation configurations, `0.9.0` leads on 4, trails on 8, and leaves 2 open:

- The 4 Ampere and Ada configurations (`RTX 3090`, `RTX 4090` on `Qwen4` and `Qwen3.8`, and `RTX 6000 Ada 48 GB`) had `0` behind results across `503` scored comparisons (`369` ahead, `133` within competitor noise, `1` unresolved). On `RTX 4090 Qwen4`, `FLYX v0.4.2` running 8 sessions also showed `0/8` concurrency drift. Some unscored end-to-end latency comparisons at 8 concurrent speculative sessions still trail `HyperQwen` on `RTX 3090` (8 comparisons, `1.05x` to `1.66x`) and `RTX 6000 Ada` (6 comparisons, `1.07x` to `1.16x`).
- Newer `RTX 50`-series Blackwell cards stand at `0` of `6` configurations won (`4` trailing, `2` open). `RTX 5090`, `RTX 5070 8 GB Laptop`, and `RTX 5070 12 GB` trail on best-mode runs; `RTX 5070 Ti 16 GB` and `RTX 5060 Ti 16 GB` await clean re-runs. On the separate Blackwell development branch, `RTX 5070 12 GB` also dropped from `446/500` (`89.2%`) to `441/500` (`88.2%`) on the 500-item quality check (behind another evaluated engine, `Basalt`, at `451/500`); root-cause investigation is still open.
- Larger workstation configurations (`RTX PRO 6000` on `Qwen4` and `Qwen3.8`, `RTX 6000 Ada` on `Qwen3.8`, and `RTX 3090` on `Qwen3.8`) stand at `0` of `4` won (`82` trailing cells).
- Benchmark methodology notes: desktop runs use rented single-host machines with one 8-token warmup call, some older 32/64-user vLLM comparisons remain table-only, and the archival H200 `Gemma-4-31B-IT` script counts non-empty stream chunks if `usage.completion_tokens` is missing.

## Multi-GPU, security, and platform readiness

### Multi-GPU scaling is mostly emulated on one GPU
The tensor-parallel (`TP=2/4`) and data-parallel (`DP=2`) checks ran on a single H200 with emulated topology (`topology_emulated: true`) and make no multi-GPU performance claims. Real multi-GPU hardware coverage so far is limited to an early `8x RTX 5090` PCIe `TP=8` run in [BENCHMARKS.md](docs/public/BENCHMARKS.md). Real runs across NVLink nodes remain pending.

### Signed audit log and replay are experimental previews
Release `0.9.0` fixes streaming and stop-string audit-log drops in the batched server, restores the recorded seed during offline replay, fails replay when expected log probabilities are missing, and checks the engine fingerprint by default. Treat both the audit log (`cocoon-record/3`) and `cocoon-verify` as experimental previews until full GPU end-to-end re-verification, external KMS/HSM key wrapping, OS-validated FIPS 140-3 crypto modules, and external WORM or RFC 3161 timestamp anchoring are in place.

### Observability, authentication, and operations gaps
`cocoon-serve` writes plain-text logs to stderr, exposes Prometheus `GET /metrics` and a single `GET /health` endpoint, and authenticates with static `--api-key` and `--admin-key` tokens. Structured JSON logging, OpenTelemetry tracing, request IDs, separate `/live` and `/ready` probes, role-based access control, per-tenant quotas, JWT/OIDC, and automatic key rotation are not yet implemented.

### GPU assembly register and spill checks
Embedded GPU assembly (`PTX`) sources contain no `.maxnreg`, `.reqntid`, or `.local` directives. Register-count and local-memory spill checks in `scripts/check_ptxas_all.py` require `ptxas` installed on a CUDA host. CI workflows run offline assembly checks across supported GPU architectures on `main` and release branches.

### Runtime libraries and supply-chain CVEs
`Cargo.lock` has zero external Rust crates. On Linux, the binary dynamically loads the NVIDIA driver (`libcuda.so.1`) and system TLS/crypto libraries (`libssl.so` and `libcrypto.so`). Host OS, libc, TLS library, and NVIDIA driver CVEs depend on your host image. Cocoon is not FIPS 140-3 validated.

### Maintenance burden and onboarding new models
Core engine and kernel code sits in a few very large files (`cocoon-nv/src/lib.rs`, `ptx_hopper_wgmma.rs`, `qwen4.rs`), most model implementations share very little helper code, and git history comes from one primary author (bus factor of 1). Adding a new model architecture still requires thousands of lines of custom engine code plus dedicated GPU kernels.

### Benchmark grader scripts to tighten
Inside `benchmarks/repro/`, the public-task grader accepts partial F1 overlap (`>= 0.5`) and substring matches even though its config specifies exact match, the instruction-following grader accepts any non-empty text for language checks, and one capacity runner includes grading time inside total wall time. These scripts are test harnesses and do not affect the `cocoon-serve` binary.
