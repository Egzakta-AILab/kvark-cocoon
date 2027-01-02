# Kvark Cocoon `1.13.0` benchmarks and evidence

This page collects the detailed benchmark tables behind [README.md](../../README.md), with links to the underlying JSON artifacts under [`docs/public/`](./). Open gaps and caveats are also summarized in [KNOWN_ISSUES.md](../../KNOWN_ISSUES.md).

## 1. H200 repeatability and quality (`Sparkle 2.1`, speculative decoding on)

![Multi-model overview showing zero drift across six open-weight models and H200 64-user decode speed](assets/multi_model_overview.png)

On 2026-12-24, a side-by-side evaluation sent identical `/v1/chat/completions` HTTP requests for [`Kvark-Sparkle-2.1-35B-A3B-FP8`](https://huggingface.co/Egzakta/Kvark-Sparkle-2.1-35B-A3B-FP8) (speculative decoding depth 3) to two H200 GPUs: Kvark Cocoon (batch cap 448, tool-name normalization on, 18 s boot) and tuned vLLM (batch cap 256, `hermes` tool parser, 128 s boot), resetting the prefix cache before each test.

| Test (identical HTTP requests) | Kvark Cocoon | Tuned vLLM | Cocoon diffs / flips | vLLM diffs / flips |
|---|---|---|---|---|
| Bit-level probability check (batch 1 to 448; see caveat) | Pass (50.2 s) | `VLLM_BATCH_INVARIANT=1` failed at boot (log not archived) | `0 / 2,029` bit diffs | Exited with error |
| 400 Balkan multiple-choice items (`T=0`, 4 vs 64 at a time) | `98.50%` vs `98.50%` (6.3 s at 64) | `98.75%` vs `98.75%` (11.6 s at 64) | `0 / 400`, `0` flips | `335 / 400` (`83.8%`), `2` flips |
| 92 function-calling tasks (`T=0`, fixed seed, 1 vs 32 at a time) | `73.91%` vs `73.91%` (4.1 s at 32) | `71.74%` -> `70.65%` (4.4 s at 32) | `0 / 92`, `0` flips | `67 / 92` (`72.8%`), `3` flips |
| Sampled decoding (`T=1.0`, fixed seed, 32 items, 1 vs 32 at a time) | `32 / 32` identical | `3 / 32` identical | `0 / 32`, `0` flips | `29 / 32` (`90.6%`), `0` flips |
| 192 hard reasoning problems (16K tokens, `T=0`, 12 vs 64 at a time) | `72.92%` vs `72.92%` (384 s / 185 s) | `67.19%` -> `71.88%` (469 s / 192 s, `+4.69 pp`) | `0 / 192`, `0` flips | `192 / 192` (`100%`), `31` flips (`16.2%`) |
| Speculative on vs off (400 multiple-choice items, 64 at a time) | `98.50%` (6.3 s) vs `98.50%` (9.1 s) | - | `0 / 400`, `0` flips | - |
| Cross-GPU check (two physical H200 GPUs, 400 items) | `98.50%` (6.3 s) vs `98.50%` (6.5 s) | - | `0 / 400`, `0` flips | - |

Caveats:
- The initial `0.9.0` raw probability bit-exactness check (`0/2,029` diffs) ran with speculative decoding off (`mtp_depth = 0`) in a dirty dev build; in `v1.2.1` (`git_dirty=false`), built-in `MTP=3` raw IEEE-754 `logprob` parity is now verified across `T = 0` (`509/509`, `0/16,288` bit diffs), `T = 1.0, seed = 42, 600 tok > 512` (`0/9,600` bit diffs), cold/warm prefix cache (`0/2,048` bit diffs), and live preemption (`0/2,048` bit diffs) in Section 9.6 below, promoting `qwen4` built-in `MTP 1..=3` in `NumericProfile::is_batch_invariant()` (external drafters remain fail-closed).
- Overall accuracy matches tuned vLLM within statistical noise (exact McNemar: 192 reasoning problems vs 64 at a time `p = 0.8318`; 400 multiple-choice `p = 1.0000`; 92 function-calling `p = 0.3750` to `0.6875`).
- Function-calling accuracy (`73.91%`) uses declared tool-name normalization, enabled by default in `0.9.0` (pass `--no-normalize-tool-names` for raw `39.13%` output).
- Complete response and reasoning text was checked byte for byte on the 400 multiple-choice, `T=1.0`, speculative vs non-speculative, and cross-GPU tests; saved archives for the 192 reasoning and 92 function-calling suites record parsed answers, final 300 characters, token counts, and pass/fail verdicts rather than full reasoning transcripts.
- On 509 single-turn prompts, the default speculative verification kernel matched non-speculative decode on `509/509` prompts at both 64 and 256 concurrent requests (mean accepted tokens `2.893`), and an 8-round 256-session concurrency check recorded `0/8` text or log-probability differences.

## 2. H200 multi-user serving speed (`Sparkle 2.1` preview, speculative decoding on)

Single run of Kvark Cocoon on one H200 (`--max-batch 448`, `5.70 million` FP8 KV tokens, BF16 recurrent state, host-RAM embedding offload) compared against a 3-run median of tuned vLLM and a single run of stock vLLM (both capped at `256` concurrent sessions).

![H200 serving comparison on Sparkle 2.1 with speculative decoding: 2-turn chat throughput from 6 to 12 requests per second and long-context cache-reuse throughput from 16K to 36K tokens.](assets/h200_serving_goodput.png)

| Workload | Tuned vLLM (3-run median) | Stock vLLM (1 run) | Kvark Cocoon (1 run) | Ratio vs tuned / stock |
|---|---:|---:|---:|---|
| 2-turn chat, 6 req/s (tok/s) | `5,171` (`100.0%` on time) | `4,771` (`100.0%`, `0` pauses) | `5,048.4` (`100.0%` on time) | `0.976x` (`-2.4%`) / `1.058x` |
| 2-turn chat, 8 req/s (tok/s) | `6,052` (`98.8%` on time) | `3,038` (`58.9%`, `20` pauses) | `5,713.8` (`99.38%` on time) | `0.944x` (`-5.6%`) / `1.881x` |
| 2-turn chat, 10 req/s (tok/s) | `4,418` (`62.5%` on time) | `1,847` (`34.5%`, `28` pauses) | `5,880.2` (`85.00%` on time) | `1.331x` / `3.183x` |
| 2-turn chat, 12 req/s (tok/s) | `2,752` (`37.6%` on time) | `1,279` (`23.5%`, `44` pauses) | `5,167.8` (`63.54%` on time) | `1.878x` / `4.041x` |
| Long-context reuse, 64 x 16K (tok/s) | `3,044` | `2,052` | `3,757.8` (`0` pauses) | `1.235x` / `1.831x` |
| Long-context reuse, 64 x 32K (tok/s) | `3,226` | `2,205` | `3,485.8` (`0` pauses) | `1.081x` / `1.581x` |
| Long-context reuse, 28K-36K, 32 users | `3,002` | `2,307.3` | `3,095.0` (`0` pauses) | `1.031x` / `1.341x` |
| Long-context reuse, 28K-36K, 64 users | `3,679` | `2,896` | `3,782.5` (`0` pauses) | `1.028x` / `1.306x` |
| Long-context reuse, 28K-36K, 128 users | `3,163` | `757` | `4,492.3` (`0` pauses) | `1.420x` / `5.934x` |
| Long-context reuse, 28K-36K, 150 users | `3,819` | `418` | `4,556.9` (`0` pauses) | `1.193x` / `10.895x` |
| Long-context reuse, 28K-36K, 165 users | `2,372` | `241` | `4,498.1` (`0` pauses) | `1.896x` / `18.646x` |
| Overload test, 28K-36K, 200 users | not run | not run | `522.3` (`200/200` ok, `0` pauses) | queued cleanly |

Caveats: single runs of Kvark Cocoon and stock vLLM vs a 3-run median of tuned vLLM (a 3-run alternating comparison is planned); heavy chat (10 to 12 req/s) used batch cap `448` on Cocoon vs `256` on vLLM; light chat trailed tuned vLLM by `2.4%` at 6 req/s and `5.6%` at 8 req/s (with more 8 req/s requests meeting the latency target: `99.38%` vs `98.8%`). All seven long-context tests finished with zero pauses and zero dropped requests.

## 3. Supported `0.9.0` desktop and workstation GPUs (9-round medians)

Release `0.9.0` covers the four Ampere and Ada configurations below (`RTX 3090 24 GB`, `RTX 4090 24 GB` on `Qwen4` and `Qwen3.8`, and `RTX 6000 Ada 48 GB`): `0` behind results across `503` scored comparisons (`369` ahead, `133` within competitor noise, `1` unresolved). Newer `RTX 50`-series Blackwell cards (Wave 2 results in Section 9.3) and additional workstation configurations are tracked in [KNOWN_ISSUES.md](../../KNOWN_ISSUES.md).

Kvark Cocoon ran `Qwen4-35B-A3B-NVFP4` entirely on GPU. On 24 GB cards (`RTX 3090` and `RTX 4090`), `vLLM*` required `--cpu-offload-gb 4` to fit its 45.7 GB `W4A16` checkpoint, explaining its `16` to `21 tok/s` single-user decode. When an opponent supports parallel requests (`llama.cpp -np 8`, `FLYX --sessions 8`, `vLLM`, `SGLang`, `HyperQwen`, `Magnitude`), 8-user runs execute in parallel; token latency is reported unscored only when an opponent lacks a concurrency mode. Asterisks (`*`) indicate earlier verified runs on the same Cocoon kernels.

| Card and model | Status | 1 user, spec off (Cocoon) | 1 user, spec on (Cocoon) | 8 / 64 users total tok/s | 2K prompt latency | 8-session drift and 500-item quality | Evidence |
|---|---|---|---|---|---|---|---|
| `RTX 4090` (24 GB) `Qwen4-35B-A3B` | Release win (`111` ahead, `0` behind) | `231.1-234.4 tok/s` (`1.50-1.60x` `FLYX v0.4.2`, `1.29-1.34x` `Magnitude 0.3.49`, `1.40-1.64x` `HyperQwen`) | `287.4-450.6 tok/s` (`3.29-6.59x` `FLYX v0.4.2`, `1.39-2.54x` `Magnitude 0.3.49`, `2.81-5.55x` `HyperQwen`) | `8u`: `941.8-1,155.7`; `64u`: `2,213` (carried) | `161.6-164.9 ms` | Cocoon `0/8`; `FLYX v0.4.2` `0/8`; quality `445/500` (`89.0%`) | [HyperQwen](benchmarks/h2h_rtx4090_qwen4_vs_hyperqwen_r123_c3.json), [Magnitude](benchmarks/h2h_rtx4090_qwen4_vs_magnitude_r123_c3.json), [FLYX v0.4.2](benchmarks/h2h_rtx4090_qwen4_vs_flyx_v042_r123_c3.json), [vLLM/SGLang](benchmarks/h2h_rtx4090_qwen4_vllm_sglang_a11_c3.json), [llama/Strata](benchmarks/h2h_rtx4090_qwen4_ruling3_llama_strata_r102_c3.json) |
| `RTX 4090` (24 GB) `Qwen3.8-27B` | Release win (`70` ahead, `0` behind) | `53.1 tok/s` (`1.19-1.21x` `Magnitude 0.3.49`) | `108.7-205.2 tok/s` (`1.03-5.05x` `Magnitude 0.3.49`) | `8u`: `254.5-298.5` | `465.5-475.0 ms` | Cocoon `0/8`; quality `451/500` (`90.2%`) | [Magnitude](benchmarks/h2h_rtx4090_qwen38_vs_magnitude_r123_c3.json), [r95](benchmarks/h2h_rtx4090_qwen38_q4_rented_c3.json), [Attempts](benchmarks/attempts_rtx4090_qwen38_strata_hyperqwen_r123_c3.json) |
| `RTX 3090` (24 GB) `Qwen4-35B-A3B` | Release win (`107` ahead, `0` behind) | `204.9-206.2 tok/s` (`1.06-1.16x` `HyperQwen`) | `265.1-466.3 tok/s` (`2.41-5.00x` `HyperQwen`) | `8u`: `900.0-1,025.4`; `64u`: `1,196` (carried) | `274.1-274.2 ms` | Cocoon `0/8` vs `HyperQwen` `7/8`; quality `446/500` (`89.2%`) vs `445/500` | [HyperQwen](benchmarks/h2h_rtx3090_qwen4_vs_hyperqwen_r123_c3.json), [llama/FLYX](benchmarks/h2h_rtx3090_qwen4_r103_llama_flyx_c3.json), [vLLM](benchmarks/h2h_rtx3090_qwen4_r103_vllm_c3.json), [Mag/Strata](benchmarks/h2h_rtx3090_qwen4_r103_mag_strata_c3.json) |
| `RTX 6000 Ada` (48 GB) `Qwen4-35B-A3B` | Release win (`81` ahead, `0` behind) | `222.1-223.5 tok/s` (`1.31-1.61x` `HyperQwen`) | `278.9-439.7 tok/s` (`3.56-5.88x` `HyperQwen`) | `8u`: `942.3-1,551.8` | `169.9-170.5 ms` | Cocoon `0/8` vs `HyperQwen` `7/8`; quality `445/500` (`89.0%`) vs `445/500` | [HyperQwen](benchmarks/h2h_rtx6000ada_qwen4_vs_hyperqwen_r123_c3.json), [r99](benchmarks/h2h_rtx6000_ada_qwen4_rented_c3.json), [Magnitude](benchmarks/h2h_rtx6000ada_qwen4_vs_magnitude_r104_c3.json) |

Unscored 8-user speculative end-to-end latency comparisons (measured, not dropped): `RTX 3090 Qwen4` vs `HyperQwen` has `8` trailing cells (`1.05x` to `1.66x`), and `RTX 6000 Ada Qwen4` vs `HyperQwen` has `6` noisy trailing cells (`1.07x` to `1.16x`). `RTX 4090` rows have `0` unscored trailing cells.

<!-- evidence: docs/public/benchmarks/h2h_rtx4090_qwen4_vs_hyperqwen_r123_c3.json#bands_v2_state_counts.behind=0 -->
<!-- evidence: docs/public/benchmarks/h2h_rtx4090_qwen4_vs_hyperqwen_r123_c3.json#rashomon_k1_k8.cocoon_ent_off.k1_vs_k8_mismatches=0 -->
<!-- evidence: docs/public/benchmarks/h2h_rtx4090_qwen4_vs_magnitude_r123_c3.json#bands_v2_state_counts.behind=0 -->
<!-- evidence: docs/public/benchmarks/h2h_rtx4090_qwen4_vs_flyx_v042_r123_c3.json#bands_v2_state_counts.behind=0 -->
<!-- evidence: docs/public/benchmarks/h2h_rtx4090_qwen4_vs_flyx_v042_r123_c3.json#bands_v2_state_counts.ahead=24 -->
<!-- evidence: docs/public/benchmarks/h2h_rtx4090_qwen38_vs_magnitude_r123_c3.json#bands_v2_state_counts.behind=0 -->
<!-- evidence: docs/public/benchmarks/h2h_rtx4090_qwen38_vs_magnitude_r123_c3.json#bands_v2_state_counts.ahead=20 -->
<!-- evidence: docs/public/benchmarks/h2h_rtx3090_qwen4_vs_hyperqwen_r123_c3.json#bands_v2_state_counts.behind=0 -->
<!-- evidence: docs/public/benchmarks/h2h_rtx3090_qwen4_vs_hyperqwen_r123_c3.json#bands_v2_state_counts.ahead=27 -->
<!-- evidence: docs/public/benchmarks/h2h_rtx3090_qwen4_vs_hyperqwen_r123_c3.json#c2_equal_bits_quality_500.cocoon_ent_off.correct=446 -->
<!-- evidence: docs/public/benchmarks/h2h_rtx3090_qwen4_vs_hyperqwen_r123_c3.json#rashomon_k1_k8.cocoon_ent_off.k1_vs_k8_mismatches=0 -->
<!-- evidence: docs/public/benchmarks/h2h_rtx6000ada_qwen4_vs_hyperqwen_r123_c3.json#bands_v2_state_counts.behind=0 -->
<!-- evidence: docs/public/benchmarks/h2h_rtx6000ada_qwen4_vs_hyperqwen_r123_c3.json#c2_equal_bits_quality_500.cocoon_ent_off.correct=445 -->
<!-- evidence: docs/public/benchmarks/h2h_rtx6000ada_qwen4_vs_hyperqwen_r123_c3.json#rashomon_k1_k8.cocoon_ent_off.k1_vs_k8_mismatches=0 -->

Within-family bit-exact logit proofs: [RTX 4090 Qwen4](benchmarks/invariance_logits_sm89_rtx4090_qwen4_r123_c3.json), [RTX 6000 Ada Qwen4](benchmarks/invariance_logits_sm89_rtx6000ada_qwen4_r123_c3.json), [RTX 4090 Qwen3.8](benchmarks/invariance_logits_sm89_rtx4090_qwen38_r123_c3.json), [RTX 3090 Qwen4](benchmarks/invariance_logits_sm86_rtx3090_qwen4_r123_c3.json), [RTX PRO 6000 Qwen4](benchmarks/invariance_logits_sm120_pro6000_qwen4_r99_c3.json), and [RTX PRO 6000 Qwen3.8](benchmarks/invariance_logits_sm120_pro6000_qwen38_r99_c3.json). Cross-OS/architecture comparison (`Win11 x86_64 RTX 5070 8 GB` 1 user vs `Linux Arm64 DGX Spark` 4 users): `0 / 7,693,698,560` raw `f32` logits ([cross_device_laptop5070_dgxspark_qwen4_logits_sha_invariance_r49_c3.json](capacity/cross_device_laptop5070_dgxspark_qwen4_logits_sha_invariance_r49_c3.json)).
<!-- evidence: docs/public/benchmarks/invariance_logits_sm120_pro6000_qwen4_r99_c3.json#total_f32_logits_verified=8511168000 -->
<!-- evidence: docs/public/benchmarks/invariance_logits_sm120_pro6000_qwen38_r99_c3.json#total_f32_logits_verified=15818232320 -->
<!-- evidence: docs/public/capacity/cross_device_laptop5070_dgxspark_qwen4_logits_sha_invariance_r49_c3.json#comparisons.combined_totals.total_prompts=200 -->
<!-- evidence: docs/public/capacity/cross_device_laptop5070_dgxspark_qwen4_logits_sha_invariance_r49_c3.json#comparisons.combined_totals.total_f32_logits_compared=7693698560 -->
<!-- evidence: docs/public/capacity/cross_device_laptop5070_dgxspark_qwen4_logits_sha_invariance_r49_c3.json#comparisons.combined_totals.total_position_logits_mismatches=0 -->

## 4. Binary size, cold start, and runtime dependencies

Kvark Cocoon ships as a single native Rust `std` binary that loads the host NVIDIA driver and system TLS/crypto libraries directly (host OS and driver CVEs depend on your host image). Measurements below come from bare-binary timing on `RTX 4090` ([d4_consumer_rtx4090_footprint_coldstart_cve_c3.json](benchmarks/d4_consumer_rtx4090_footprint_coldstart_cve_c3.json)) and `H200` ([d4_footprint_coldstart_cve_c3.json](benchmarks/d4_footprint_coldstart_cve_c3.json)).

| Runtime (`RTX 4090`) | Binary size | Cold start to first token |
|---|---:|---:|
| `cocoon-serve` (unified Apache-2.0 build) | `19.73 MiB` | `17.57 s` |
| `cocoon-serve` (historical single-stream build) | `19.17 MiB` | `28.24 s` |
| `llama.cpp` | `97.77 MiB` | `12.22 s` |
| `Ollama` | - | `98.86 s` |

On `H200` (earlier `8.96 MiB` build), cold start to first token measured `17.44 s` vs `111.06 s` for stock `vLLM` (`0.157x`). Note: archival JSON evidence files retain their original unmodified engine keys (where `cocoon_ent_*` / `cocoon_enterprise` denote batched serving mode).
<!-- evidence: docs/public/benchmarks/d4_consumer_rtx4090_footprint_coldstart_cve_c3.json#engines.cocoon_core.binary_mib=19.17 -->
<!-- evidence: docs/public/benchmarks/d4_consumer_rtx4090_footprint_coldstart_cve_c3.json#engines.cocoon_enterprise.binary_mib=19.73 -->
<!-- evidence: docs/public/benchmarks/d4_consumer_rtx4090_footprint_coldstart_cve_c3.json#engines.cocoon_core.cold_start_to_first_token_s=28.24 -->
<!-- evidence: docs/public/benchmarks/d4_consumer_rtx4090_footprint_coldstart_cve_c3.json#engines.cocoon_enterprise.cold_start_to_first_token_s=17.57 -->
<!-- evidence: docs/public/benchmarks/d4_consumer_rtx4090_footprint_coldstart_cve_c3.json#engines.llama_cpp.cold_start_to_first_token_s=12.22 -->
<!-- evidence: docs/public/benchmarks/d4_consumer_rtx4090_footprint_coldstart_cve_c3.json#engines.ollama.cold_start_to_first_token_s=98.86 -->
<!-- evidence: docs/public/benchmarks/d4_footprint_coldstart_cve_c3.json#cocoon_attested.binary_mib=8.96 -->
<!-- evidence: docs/public/benchmarks/d4_footprint_coldstart_cve_c3.json#cocoon_attested.third_party_rust_crates=0 -->
<!-- evidence: docs/public/benchmarks/d4_footprint_coldstart_cve_c3.json#cocoon_attested.cold_start_to_first_token_s=17.44 -->
<!-- evidence: docs/public/benchmarks/d4_footprint_coldstart_cve_c3.json#vllm_stock_fp8.cold_start_to_first_token_s=111.06 -->

## 5. Earlier H200 `Qwen4-35B-A3B-FP8` runs (speculative decoding off)

Controlled HTTP head-to-head on one H200 NVL (5 runs, [h2h_qwen4_base_fp8_h200_c3.json](benchmarks/h2h_qwen4_base_fp8_h200_c3.json), test log [gpu_tests_h200_cycle3_r3.txt](logs/gpu_tests_h200_cycle3_r3.txt)):

| Configuration (1x H200, spec off) | 1 user ms/tok | 8 users ms/tok | 32 users ms/tok | 64 users ms/tok | 2K TTFT | 8K TTFT | 32K TTFT |
|---|---:|---:|---:|---:|---:|---:|---:|
| Kvark Cocoon | `3.638 ms` | `5.399 ms` | `8.499 ms` | `11.119 ms` | `53.12 ms` | `179.88 ms` | `697.22 ms` |
| `vLLM` stock FP8 | `4.583 ms` | `5.905 ms` | `8.611 ms` | `11.153 ms` | `60.05 ms` | `190.40 ms` | `720.68 ms` |
| Ratio (`Cocoon / vLLM`) | `0.794x` | `0.914x` | `0.987x` | `0.997x` | `0.885x` | `0.945x` | `0.967x` |

Burst and multi-turn production shape on one H200 NVL:

| Engine | 64 x 2K wall | 64 x 2K TTFT p50 | 29 x 39K cold turn 1 | 29 x 39K warm turn 2 | Artifact |
|---|---:|---:|---:|---:|---|
| Kvark Cocoon | `4.000 s` (`0.970x`) | `1,393.8 ms` (`0.957x`) | `25.41 s` (`0.995x`) | `1.06 s` (`0.771x`) | [h2h_qwen4_base_fp8_h200_c3.json](benchmarks/h2h_qwen4_base_fp8_h200_c3.json) |
| `vLLM` stock FP8 | `4.126 s` | `1,456.7 ms` | `25.53 s` | `1.38 s` | [h2h_qwen4_base_fp8_h200_c3.json](benchmarks/h2h_qwen4_base_fp8_h200_c3.json) |

Subsequent 9-round H200 runs (speculative decoding off): vs `vLLM nightly` (`0` behind, `2` noisy, `7` ahead: [h2h_qwen4_base_fp8_h200_bands2_c3.json](benchmarks/h2h_qwen4_base_fp8_h200_bands2_c3.json)); vs `SGLang` (`0` behind, `3` noisy, `6` ahead: [h2h_qwen4_base_fp8_sglang_h200_bands2_c3.json](benchmarks/h2h_qwen4_base_fp8_sglang_h200_bands2_c3.json)).
<!-- evidence: docs/public/benchmarks/h2h_qwen4_base_fp8_h200_bands2_c3.json#bands_v2.decode_b1_tpot_vs_vllm.ratio=0.9521 -->
<!-- evidence: docs/public/benchmarks/h2h_qwen4_base_fp8_h200_bands2_c3.json#bands_v2.decode_b8_tpot_vs_vllm.ratio=0.9116 -->
<!-- evidence: docs/public/benchmarks/h2h_qwen4_base_fp8_h200_bands2_c3.json#bands_v2.decode_b32_tpot_vs_vllm.ratio=0.9511 -->
<!-- evidence: docs/public/benchmarks/h2h_qwen4_base_fp8_h200_bands2_c3.json#bands_v2.decode_b64_tpot_vs_vllm.ratio=0.9327 -->
<!-- evidence: docs/public/benchmarks/h2h_qwen4_base_fp8_h200_bands2_c3.json#bands_v2.ttft_8k_vs_vllm.ratio=0.8817 -->
<!-- evidence: docs/public/benchmarks/h2h_qwen4_base_fp8_h200_bands2_c3.json#bands_v2.burst_64x2k_wall_vs_vllm.ratio=0.9876 -->
<!-- evidence: docs/public/benchmarks/h2h_qwen4_base_fp8_sglang_h200_bands2_c3.json#bands_v2.decode_b1_tpot_vs_sglang.ratio=0.6098 -->
<!-- evidence: docs/public/benchmarks/h2h_qwen4_base_fp8_sglang_h200_bands2_c3.json#bands_v2.burst_64x2k_wall_vs_sglang.ratio=0.8736 -->

## 6. Repeatability across 20 runs and competitor deterministic modes

Competitor boot checks ([d1_competitor_matrix_h200_c3.json](benchmarks/d1_competitor_matrix_h200_c3.json)): `vllm/vllm-openai:nightly` and `:qwen4` failed to boot under `VLLM_BATCH_INVARIANT=1` (`0/4` valid boots); `lmsysorg/sglang:latest` did not support `qwen4_moe`.

Twenty-repetition repeatability check at `temperature = 0` in 16-request waves ([d2_rashomon_extract_500_c3.json](benchmarks/d2_rashomon_extract_500_c3.json), [d2_rashomon_real_docs_200_c3.json](benchmarks/d2_rashomon_real_docs_200_c3.json)):

| Engine (1x H200, `T=0`, 16-user waves) | 500 extraction prompts: outcome flip / req disagree | 500 extraction prompts: text flip / req disagree | 200 real docs: outcome flip / req disagree | 200 real docs: text flip / req disagree |
|---|---:|---:|---:|---:|
| Kvark Cocoon | `0.00%` (`0/500`) / `0.00%` | `0.00%` / `0.00%` | `0.00%` (`0/200`) / `0.00%` | `0.00%` / `0.00%` |
| `vLLM` stock FP8 | `63.60%` (`318/500`) / `19.16%` | `100.00%` / `71.67%` | `90.00%` (`180/200`) / `37.40%` | `100.00%` / `75.68%` |
<!-- evidence: docs/public/benchmarks/d2_rashomon_extract_500_c3.json#cocoon_attested.outcome_prompt_flip_rate_pct=0.0 -->
<!-- evidence: docs/public/benchmarks/d2_rashomon_extract_500_c3.json#vllm_stock_fp8.outcome_prompt_flip_rate_pct=63.6 -->
<!-- evidence: docs/public/benchmarks/d2_rashomon_extract_500_c3.json#vllm_stock_fp8.outcome_per_request_disagree_with_mode_rate_pct=19.16 -->
<!-- evidence: docs/public/benchmarks/d2_rashomon_extract_500_c3.json#vllm_stock_fp8.prompt_flip_rate_pct=100.0 -->
<!-- evidence: docs/public/benchmarks/d2_rashomon_extract_500_c3.json#vllm_stock_fp8.per_request_disagree_with_mode_rate_pct=71.67 -->
<!-- evidence: docs/public/benchmarks/d2_rashomon_real_docs_200_c3.json#cocoon_attested.outcome_prompt_flip_rate_pct=0.0 -->
<!-- evidence: docs/public/benchmarks/d2_rashomon_real_docs_200_c3.json#vllm_stock_fp8.outcome_prompt_flip_rate_pct=90.0 -->
<!-- evidence: docs/public/benchmarks/d2_rashomon_real_docs_200_c3.json#vllm_stock_fp8.outcome_per_request_disagree_with_mode_rate_pct=37.4 -->
<!-- evidence: docs/public/benchmarks/d2_rashomon_real_docs_200_c3.json#vllm_stock_fp8.per_request_disagree_with_mode_rate_pct=75.675 -->

## 7. Direct NVMe disk offload on an 8 GB laptop GPU

Running `Qwen4-35B-A3B-NVFP4` on an `RTX 5070 Laptop GPU` (`6.08 GiB` VRAM used, speculative decoding off; [d3_rtx5070_8gb_direct_nvme_c3.json](benchmarks/d3_rtx5070_8gb_direct_nvme_c3.json)):

| Memory tier (`128` output tokens) | RAM expert slots | Direct NVMe | Prefill | Decode (`tok/s`) |
|---|---:|---|---:|---:|
| Full pinned RAM + OS-buffered embeddings | `10,240` | Off | `110.9 tok/s` | `49.33 tok/s` |
| Full pinned RAM + direct NVMe embeddings | `10,240` | On | `106.0 tok/s` | `49.18 tok/s` |
| `16 GB` laptop RAM cap + direct NVMe | `4,500` | On | `46.9 tok/s` | `32.34 tok/s` |
| Zero-RAM pure direct NVMe | `0` | On | `9.3 tok/s` | `10.81 tok/s` |
<!-- evidence: docs/public/benchmarks/d3_rtx5070_8gb_direct_nvme_c3.json#per_item.1.decode_tok_s=49.18 -->
<!-- evidence: docs/public/benchmarks/d3_rtx5070_8gb_direct_nvme_c3.json#per_item.3.decode_tok_s=10.81 -->

## 8. Multi-GPU PCIe and archival model runs

- `8x RTX 5090` tensor-parallel over PCIe (`Qwen3.8-27B-FP8`, no NVLink, [h2h_rtx5090x8_qwen38_tp8_vs_vllm_bands2_c3.json](benchmarks/h2h_rtx5090x8_qwen38_tp8_vs_vllm_bands2_c3.json)): `0` behind, `3` noisy, `1` ahead (1-user decode ratio `0.7077x`).
<!-- evidence: docs/public/benchmarks/h2h_rtx5090x8_qwen38_tp8_vs_vllm_bands2_c3.json#bands_v2.decode_b1_tpot_ms.ratio=0.7077 -->
<!-- evidence: docs/public/benchmarks/h2h_rtx5090x8_qwen38_tp8_vs_vllm_bands2_c3.json#bands_v2_state_counts.behind=0 -->
<!-- evidence: docs/public/benchmarks/h2h_rtx5090x8_qwen38_tp8_vs_vllm_bands2_c3.json#bands_v2_state_counts.ahead=1 -->
- Archival dense `Sparkle-1.0-27B` capacity test ([stack_a6_v2_pair1_qwen38_sparkle10_h200_c3.json](benchmarks/stack_a6_v2_pair1_qwen38_sparkle10_h200_c3.json)): `0/400` text diffs and `400/400` offline replay. Recorded `0.9038x` capacity (`capacity_valid_from_this_file: false`; superseded, not resolved).
<!-- evidence: docs/public/benchmarks/stack_a6_v2_pair1_qwen38_sparkle10_h200_c3.json#repeat_determinism.arm2_cocoon_base.text_diffs=0 -->
<!-- evidence: docs/public/benchmarks/stack_a6_v2_pair1_qwen38_sparkle10_h200_c3.json#repeat_determinism.arm4_cocoon_recipe.text_diffs=0 -->
<!-- evidence: docs/public/benchmarks/stack_a6_v2_pair1_qwen38_sparkle10_h200_c3.json#ledger_replay.arm2_cocoon_base.n_replayed_ok=200 -->
<!-- evidence: docs/public/benchmarks/stack_a6_v2_pair1_qwen38_sparkle10_h200_c3.json#ledger_replay.arm4_cocoon_recipe.n_replayed_ok=200 -->
- Archival earlier models (`Sparkle-1.0-27B`, `Gemma-4-31B-IT` scalar BF16, `Inkling-2-Mini`): [cocoon_sparkle27b_fp8_2k.json](benchmarks/cocoon_sparkle27b_fp8_2k.json), [vllm_sparkle27b_fp8_2k.json](benchmarks/vllm_sparkle27b_fp8_2k.json), [cocoon_gemma4_bf16_2k.json](benchmarks/cocoon_gemma4_bf16_2k.json), [vllm_gemma4_bf16_2k.json](benchmarks/vllm_gemma4_bf16_2k.json), [vllm_gemma4_bi_bf16_2k.json](benchmarks/vllm_gemma4_bi_bf16_2k.json), [cocoon_inkling2_2k.json](benchmarks/cocoon_inkling2_2k.json). On the earlier scalar BF16 `Gemma-4-31B-IT` path (`8.8` / `35.4 tok/s`), Cocoon trailed `vLLM` (`51.4` / `247.6 tok/s` stock; `15.3` / `96.5 tok/s` batch-invariant); see Section 9.4 for the updated H200 `Gemma-4-31B-IT` Tensor Core decode result (`55.34 tok/s`).
- Full GPU test log (300 passed, 0 failed, 3 ignored): [gpu_test_cycle3_r123_c3.log](logs/gpu_test_cycle3_r123_c3.log).

## 9. PCIe-only 8x Multi-GPU, Single-GPU `DeepSeek-V4.1-Flash`, Blackwell Wave 2 & Model Factory results

### 9.1 Multi-GPU `DeepSeek-V4.1-Flash` Wave-12g & Wave-11b (`0 NCCL`, Strictly Separated Interconnect Regimes)

Measured on real 4-GPU and 8-GPU servers (`topology_emulated: false`) with zero NCCL collectives, backed by `93` numbered machine-checked Lean 4 theorems in [proofs/Dsv41PcieRoofline.lean](../../proofs/Dsv41PcieRoofline.lean), `0`-spill `ptxas` (`sm_90a` `C7511=0` & `sm_120a`), exact `0/387,840` `EP1 == DP4 == DP8` `0-ULP` raw-logit parity on H200 SXM, H200 NVL, and PRO 6000, hardware `nvidia-smi nvlink -gt d` counter proofs (`288/288 = 0 KiB` strict PCIe; `144/144 = 0 KiB` GPUs `4..7` asymmetric `0x0F`), and `239/239` SHA-256 archived lab logs (`27` Wave-12g + `100` Wave-11b + `112` archival Wave-8b/10b).

**Same-Batch Comparison at `B=512` (`--max-tokens 64`)** (published `700 W` `8x H200 HGX NVSwitch` vLLM `15,891 tok/s` is at `B=512`, `TPOT 29.6 ms`, `DSpark=OFF`, `non-0ULP`; cross-batch percentages are intentionally omitted, and `700 W` H200 SXM vs `600 W` H200 NVL are kept strictly separate):

| Cluster & Interconnect Regime | Engine / Mode | `DSpark` | Batch `B` | Decode Agg (`tok/s`) | Per-User (`tok/s/u`) | `TPOT` | Strict `F32-0ULP` (`B=512`) |
|---|---|---|---:|---:|---:|---:|---:|
| *Published baseline: `8x H200 HGX NVSwitch (700 W)`* | *vLLM (`non-0ULP`)* | *OFF* | `512` | *`15,891`* | *`~31.0`* | *`29.6 ms`* | *N/A* |
| **`8x H200 SXM (700 W)` — Wave-12g `FULL8-P2P` (`DP8+EP8`, `0` NCCL)** | **Cocoon `F32-0ULP` (3-rep med)** | **OFF (`OFF-vs-OFF`)** | **`512`** | **`16,352.28`** [`16,319–16,356`] | **`31.94`** | **`31.31 ms`** | **`16,352.28`** (`16/16` `0-ULP`) |
| **`8x H200 SXM (700 W)` — Wave-12g `FULL8-P2P` (`DP8+EP8`, `0` NCCL)** | **Cocoon `F32-0ULP` (3-rep med)** | **ON `k=2` (`mean_len=2.43`)** | **`512`** | **`16,861.26`** [`16,843–16,862`] | **`32.93`** | **`30.37 ms`** | **`16,861.26`** (`16/16` `0-ULP`) |
| `8x H200 SXM (700 W)` — Wave-12g `2x(DP4+EP4)` (`2x4` NVL, `0` NVSwitch) | Cocoon `F32-0ULP` (3-rep med) | OFF | `512` | **`14,425.25`** (`14,745.32` indep) | `28.17` | **`35.49 ms`** | `14,425.25` (`2/2` `0-ULP`) |
| `8x H200 SXM (700 W)` — Wave-12g `Hybrid 2x4` (`DP8+EP8`) | Cocoon `FP8-b32` (3-rep med) | OFF | `512` | **`13,720.53`** [`13,719–13,788`] | `26.80` | **`37.32 ms`** | `10,883.38` (`47.04 ms`, `2/2`) |
| `8x H200 SXM (700 W)` — Wave-12g `LM TEK 0x0F` (GPUs `4..7 = 0 KiB` NVL) | Cocoon `FP8-b32` (3-rep med) | OFF | `512` | **`13,161.80`** [`13,161–13,184`] | `25.71` | **`38.90 ms`** | `9,959.36` (`51.41 ms`, `4/4`) |
| `8x H200 SXM (700 W)` — Wave-12g `Strict 0 KiB NVLink` (`288/288 = 0 KiB`) | Cocoon `FP8-b32` (3-rep med) | OFF | `512` | **`12,895.52`** [`12,875–12,912`] | `25.19` | **`39.70 ms`** | `10,137.64` (`50.50 ms`, `4/4`) |
| `8x H200 NVL (600 W)` — Wave-11b Full `2x4` `NV6` NVLink (`0` NVSwitch) | Cocoon `FP8-b32` (3-rep med) | OFF | `512` | **`8,258`** (`8,257.75` `[8,255–8,258]`) | `16.13` | **`62.0 ms`** | `7,998 tok/s` (`64.0 ms`) |
| `8x H200 NVL (600 W)` — Wave-11b Asymmetric `1x4 NVL + 4x PCIe` (`0x0F`) | Cocoon `FP8-b32` (3-rep med) | OFF | `512` | **`7,939`** sync (`8,095` indep) | `15.51` | **`64.5 ms`** | — |
| `8x H200 NVL (600 W)` — Wave-11b Strict `0 KiB` NVLink (`288/288 = 0 KiB`) | Cocoon `FP8-b32` (3-rep med) | OFF | `512` | **`7,885`** (`7,885.44` `[7,880–7,886]`) | `15.40` | **`64.9 ms`** | `6,675 tok/s` (`76.7 ms`) |
| `8x RTX PRO 6000 (600 W, 0 NVLink HW, Wave-11b dual-Xeon PIX+NODE)` | Cocoon `FP8-b32` (3-rep med) | OFF | `512` | **`8,001`** (`8,000.79` `[7,997–8,054]`) | `15.63` | **`64.0 ms`** | `6,036 tok/s` (`84.8 ms`) |

**High-Batch Peak Saturation (`B=1536..4096`, `TPOT 74–237 ms`) & `B=1` Single-User Speed:**

| Cluster & Interconnect Regime | Peak aggregate (`tok/s`) | Strict `F32-0ULP` (`100%` Parity) | Best `B=1` (`DSpark`) | Scaling & Topology Notes |
|---|---:|---:|---:|---|
| **`8x H200 SXM (700 W)` — Wave-12g `FULL8-P2P` (`DP8+EP8`, `0` NCCL)** | **`29,125.28 tok/s`** (`B=4096`, `TPOT 140.6 ms`, TBO `4/16`) | **`27,745.85 tok/s`** (`B=2048`, `TPOT 73.8 ms`, `8/8`) | `149.20` (`DP8 k=2 0-ULP`) / `219.36` (`TP=4 k=5`) | `B=512`: `16,352.28` `OFF` / `16,861.26` `k=2` (`16/16` `0-ULP`) |
| **`8x H200 SXM (700 W)` — Wave-12g `2x(DP4+EP4)` (`0` NVSwitch)** | **`27,328.69 tok/s`** sync (`27,386.08` indep, `B=4096`, `TPOT 149.9 ms`) | **`27,328.69 tok/s`** (`B=4096`, **`16/16` `0-ULP`**) | `149.20` (`DP8 k=2 0-ULP`) | `B=512`: `14,425.25` sync / `14,745.32` indep (`0-ULP`) |
| **`8x H200 SXM (700 W)` — Wave-12g `Hybrid 2x4` (`DP8+EP8`)** | **`27,675.99 tok/s`** (`B=4096 FP8-b32`, `TPOT 148.0 ms`) | `15,408.97` (`B=2048`, `8/8` `0-ULP`) | — | `B=512`: `13,720.53` (`FP8-b32`) / `10,883.38` (`F32-0ULP`) |
| **`8x H200 SXM (700 W)` — Wave-12g `LM TEK 0x0F` (GPUs `4..7 = 0 KiB`)** | **`21,654.83 tok/s`** (`B=2048 FP8-b32`, `TPOT 94.6 ms`) | `13,808.91` (`B=2048`, `16/16` `0-ULP`) | — | `GPUs 4..7`: `144/144` counters = `0 KiB` NVLink |
| **`8x H200 SXM (700 W)` — Wave-12g `Strict 0 KiB NVLink`** | **`20,990.83 tok/s`** (`B=2048 FP8-b32`, `TPOT 97.6 ms`) | `14,100.33` (`B=2048`, `16/16` `0-ULP`) | — | `288/288` NVLink counters = `0 KiB` (`B=512`: `12,895.52`) |
| `8x H200 NVL (600 W)` — Wave-11b Full `2x4` `NV6` NVLink (`0` NVSwitch) | **`24,623.07 tok/s`** [`24,622–24,661`] (`B=4096`, `6.01 tok/s/u`, `TPOT 166.4 ms`, 3-rep) | **`22,601.78 tok/s`** (`B=4096`, `TPOT 181.2 ms`) | **`288.90 tok/s`** (`TP=1 0-ULP`, `TPOT 3.46 ms`, `4x`) | `B=512`: `8,258 tok/s` (`62.0 ms`); `2.00x` `4x->8x` island scaling |
| `8x H200 NVL (600 W)` — Wave-11b Asymmetric `1x4 NVL + 4x PCIe` (`0x0F`) | **`22,563.44 tok/s`** indep (`B=4096`, `i0=12,312` NVL + `i1=10,252` PCIe); **`21,278.92`** sync `55/45` (`B=3712`, `TPOT 174.4 ms`) | **`18,227.82 tok/s`** indep / `13,803.10` sync | `288.90` (NVL) / `275.33` (PCIe) | `GPUs 4..7`: `144/144` counters = `0 KiB` NVLink |
| `8x H200 NVL (600 W)` — Wave-11b Strict `0 KiB` NVLink (`288/288 = 0 KiB`) | **`21,002.01 tok/s`** (`B=4096 TBO=1`, `TPOT 195.0 ms`); **`20,486.02`** [`20,430–20,489`] (`B=4096 TBO=0`, `TPOT 199.9 ms`, 3-rep) | **`13,779.44 tok/s`** (`B=4096`, `TPOT 297.3 ms`) | **`275.33 tok/s`** (`TP=1 0-ULP`, `TPOT 3.63 ms`, `4x`) | `288/288` NVLink counters = `0 KiB` |
| `4x H200 NVL (600 W)` — Wave-11b `1x4` `NV6` NVLink / Strict `0 KiB` NVL | **`12,312.45 tok/s`** (NVL) / **`10,250.64 tok/s`** (`0 KiB` NVL, `B=2048`, 3-rep) | **`11,311.87`** (NVL) / `6,912.40` (`0` NVL) | `288.90` (NVL) / `275.33` (`0` NVL) | `2.00x` linear `4x->8x` island scaling in both regimes |
| `8x RTX PRO 6000 (600 W, 0 NVLink HW, Wave-11b dual-Xeon PIX+NODE)` | **`17,249.12 tok/s`** (`B=4096`, `TPOT 237.5 ms`, `78.3 GiB` VRAM); `17,104.13` (`B=3072 TBO=1`); `16,959.70` 3-rep | `9,334.28 tok/s` (`B=3072`) | `252.55 tok/s` (`4x TP=4`) | `B=512`: `8,001 tok/s` (`64.0 ms`); `B=4096` fits in `96 GB` |
| `4x RTX PRO 6000 (600 W, 0 NVLink HW, Wave-11b dual-Xeon PIX+NODE)` | **`8,981.23 tok/s`** (`B=2048`, `TPOT 228.0 ms`); `8,489.72 tok/s` 3-rep (`B=1536`) | `4,740.20 tok/s` (`B=1536`) | `252.55` (`TP=4`) / `241.72` (`TP=1 0-ULP`) | `2.00x` linear `4x->8x` island scaling |
| *Archival: `8x / 4x RTX PRO 6000` (Wave-8b single-switch `PIX`)* | `16,606.12` (`B=2048`, 3-rep) / `8,403.05` (`B=1024`, 3-rep) | **`13,958.99`** (`B=2048`) / `6,952.42` (`B=1024`) | **`317.90 tok/s`** (`TPOT 3.15 ms`) / `302.75` | Same-batch `PIX` vs `NODE`: `F32` at `B=2048` (`+57.5%`), `B=1` (`+25.9%`) |

Caveats: `FP8-b32` combine, `TP=4+DSpark`, and Wave-12g `DP8+EP8` `B=4096` TBO (`4/16` greedy parity due to non-Split-K4 dense GEMM) are `non-0ULP`; strict `0-ULP` batch invariance runs in `F32-0ULP` (`B=1..2048` in `DP8+EP8` and `B=1..4096` in `2x(DP4+EP4)` at `27,328.69 tok/s`, `16/16` parity) and `TP=1+DSpark` modes. All `239/239` raw SHA-256 server logs and the full Wave-11b/Wave-12g reports remain internal in the private lab repo pending reviewer review.

### 9.2 Single-GPU `DeepSeek-V4.1-Flash-1214` EXL3 (4 cards, `0/144` behind)

Measured across four single-GPU hosts against `ExLlamaV3`, `Basalt`, `llama.cpp`, and `Magnitude` (`75` ahead, `1` tie, `67` unstable [41 opponent-only], `1` unresolved on `PRO 6000` BEST `b8_pu` vs `Basalt`, `0/144` behind; `4/4 Runs`, `100.0%` Top-1 over `200/200` prompts vs ExLlamaV3, `0/559` HTTP invariance per card [`0/2,236` total], `32K` needle + parallel DSML tool calls, and `107` Lean 4 theorems):

| Card & checkpoint | Cocoon `B=1` off / best | Cocoon `B=8` off / best | Host RAM vs ExLlamaV3 | Conformance & invariance | Evidence |
|---|---:|---:|---|---|---|
| `RTX PRO 6000 96 GB` (`2.9 bpw`) | `82.71`–`87.87` / `119.6`–`151.84 tok/s` | `258.7`–`298.55` / `255.38`–`304.25 tok/s` | `102,427.8` vs `221,210.3 MiB` (`2.15x` less) | **Runs** (`0/559`) | [ExL3](benchmarks/dsv41_1214_pro6000_bands2_c3.json), [Basalt](benchmarks/dsv41_1214_pro6000_vs_basalt_bands2_c3.json), [llama/Mag](benchmarks/dsv41_1214_pro6000_vs_llamacpp_magnitude_bands2_c3.json), [Conf](conformance/dsv41_1214_exl3_2p9bpw_pro6000_c3.json) |
| `RTX 5090 32 GB` (`2.25 bpw`) | `64.82` / `88.96 tok/s` | `174.89` / `178.7 tok/s` | `122,128.0` vs `258,787.7 MiB` (`2.12x` less) | **Runs** (`0/559`) | [ExL3](benchmarks/dsv41_1214_rtx5090_bands2_c3.json), [Basalt](benchmarks/dsv41_1214_rtx5090_vs_basalt_bands2_c3.json), [llama/Mag](benchmarks/dsv41_1214_rtx5090_vs_llamacpp_magnitude_bands2_c3.json), [Conf](conformance/dsv41_1214_exl3_2p25bpw_rtx5090_c3.json) |
| `RTX 6000 Ada 48 GB` (`2.25 bpw`) | `51.21` / `80.01 tok/s` | `189.9` / `186.8 tok/s` | `106,215.2` vs `225,732.0 MiB` (`2.14x` less) | **Runs** (`0/559`) | [ExL3](benchmarks/dsv41_1214_rtx6000ada_bands2_c3.json), [llama/Mag](benchmarks/dsv41_1214_rtx6000ada_vs_llamacpp_magnitude_bands2_c3.json), [Conf](conformance/dsv41_1214_exl3_2p25bpw_rtx6000ada_c3.json) |
| `Stock RTX 4090 24 GB` (`2.25 bpw`) | `45.33` / `61.89 tok/s` | `134.48` / `128.29 tok/s` | `129,951.1` vs `275,509.7 MiB` (`2.12x` less) | **Runs** (`0/559`, bit-identical `sm_89` logits with 6000 Ada) | [ExL3/Maya](benchmarks/dsv41_1214_rtx4090_450w_vs_exl3_maya_bands2_c3.json), [llama/Mag](benchmarks/dsv41_1214_rtx4090_450w_vs_llamacpp_magnitude_bands2_c3.json), [Conf](conformance/dsv41_1214_exl3_2p25bpw_rtx4090_c3.json) |
<!-- evidence: docs/public/benchmarks/dsv41_1214_pro6000_vs_basalt_bands2_c3.json#summaries.cocoon_best.b1_median_tok_s=151.84 -->
<!-- evidence: docs/public/benchmarks/dsv41_1214_pro6000_vs_basalt_bands2_c3.json#summaries.cocoon_best.b8_total_median_tok_s=304.25 -->
<!-- evidence: docs/public/benchmarks/dsv41_1214_rtx5090_bands2_c3.json#summaries.cocoon_best.b1_median_tok_s=88.96 -->
<!-- evidence: docs/public/benchmarks/dsv41_1214_rtx6000ada_bands2_c3.json#summaries.cocoon_best.b1_median_tok_s=80.01 -->
<!-- evidence: docs/public/benchmarks/dsv41_1214_rtx4090_450w_vs_exl3_maya_bands2_c3.json#summaries.cocoon_best.b1_median_tok_s=61.89 -->

### 9.2b NVIDIA DGX Spark (`1x` & `2x` `GB10 sm_121` RoCE v2 `TP=2`) `DeepSeek-V4.1-Flash-1214` EXL3

Measured on physical `1x` (`128 GB` LPDDR5X UMA) and `2x` (`256 GB` UMA, dual-rail 200GbE ConnectX-7 RoCE v2 symmetric `TP=2`) NVIDIA DGX Spark systems (`dirty=false`, `env={}`, `9` alternating rounds, **`0` unstable cells**, Lean 4 proved in [proofs/Dsv41SparkProofs.lean](../../proofs/Dsv41SparkProofs.lean)):

| Topology & Pinned EXL3 Pack | Engine / Mode | `B=1` (`tok/s`) | `TTFT 2K` (`ms`) | `TTFT 8K` (`ms`) | `B=4` (`tok/s`) | `B=8` Total (`tok/s`) | `B=8` Per-User (`tok/s`, `q`) | Conformance & Invariance | Evidence |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `1x DGX Spark` (`Mia-AiLab One-DGX-Spark 1.55 bpw`, `rev 79cfc0c7`) | **Cocoon OFF / BEST** (exact top-6) | `29.52` / **`55.43`** | `1,244.18` / **`1,243.05`** | `3,717.28` / **`3,716.30`** | `74.49` / **`87.08`** | **`118.76`** / **`118.19`** | `15.42` / `15.37` (`q=False`) | **Runs** (`100.0%` Top-1, `0/550` inv, `0/16` `K1==K8`) | [bands2](benchmarks/dsv41_1214_dgx_spark_1x_mia155_bands2_c3.json), [Conf](conformance/dsv41_1214_dgx_spark_1x_mia155_c3.json), [S3](conformance/dsv41_1214_dgx_spark_1x_mia155_s3_determinism_c2.json) |
| `1x DGX Spark` (`1.55 bpw`) | `TensorFold Exact` OFF / BEST (`EXPERT_TOPP=1.0`) | `28.56` / `48.19` | `1,274.04` / `1,284.64` | `3,829.08` / `3,827.07` | `65.78` / `79.07` | `93.77` / `100.80` | `14.71` / `16.98` (`q=True`) | C2 `89.17%` vs Cocoon `88.33%` (`1` task) | [bands2](benchmarks/dsv41_1214_dgx_spark_1x_mia155_bands2_c3.json), [S3](conformance/dsv41_1214_dgx_spark_1x_mia155_s3_determinism_c2.json) |
| `1x DGX Spark` (`1.55 bpw`) | `ExLlamaV3 + TabbyAPI` OFF / `TF Pruned` BEST (`0.85`) | `19.27` / `53.33` | `3,232.22` / `1,282.42` | `9,738.84` / `3,828.77` | `25.08` / `80.22` | `23.97` / `105.90` | `6.29` / `17.85` (`q=True`) | Cocoon `7/7` ahead vs ExLlamaV3 (`1.53x–4.95x`) | [bands2](benchmarks/dsv41_1214_dgx_spark_1x_mia155_bands2_c3.json) |
| `2x DGX Spark` (`Mia-AiLab 2.9 bpw`, `rev deadcf39`, RoCE v2 `TP=2`) | **Cocoon OFF / BEST** (exact top-6) | `40.23` / **`69.75`** | **`932.32`** / **`933.77`** | **`2,703.33`** / **`2,706.90`** | **`96.56`** / **`108.46`** | **`152.31`** / **`157.54`** | **`19.77`** / **`20.54`** (`q=False`) | **Runs** (`100.0%` Top-1, `0/550` inv, `0/16` `K1==K8`) | [bands2](benchmarks/dsv41_1214_dgx_spark_2x_mia29_bands2_c3.json), [Conf](conformance/dsv41_1214_dgx_spark_2x_mia29_c3.json), [S3](conformance/dsv41_1214_dgx_spark_2x_mia29_s3_determinism_c2.json) |
| `2x DGX Spark` (`2.9 bpw`) | `TensorFold Exact` OFF / BEST (`EXPERT_TOPP=1.0`) | `40.43` / `64.49` | `979.11` / `989.26` | `2,807.27` / `2,809.32` | `85.39` / `98.54` | `131.36` / `127.80` | `18.79` / `20.07` (`q=True`) | Cocoon **`0/14` behind** (`11` ahead, `2` tie, `1` unres) | [bands2](benchmarks/dsv41_1214_dgx_spark_2x_mia29_bands2_c3.json) |
| `2x DGX Spark` (`2.9 bpw`) | `TensorFold Stock Pruned` BEST (`EXPERT_TOPP=0.85`) | `78.00` | `987.98` | `2,809.10` | `106.55` | `137.37` | `21.44` (`q=True`) | C2 `90.00%` vs Cocoon `89.17%` (`1` task) | [bands2](benchmarks/dsv41_1214_dgx_spark_2x_mia29_bands2_c3.json), [S3](conformance/dsv41_1214_dgx_spark_2x_mia29_s3_vs_tf_pruned_c2.json) |

Caveats: Both `1x` and `2x` Spark packs pair with `deepseek-ai/DeepSeek-V4.1-Flash-1214` FP8 Engram (`rev 1589ebaad349`, streamed from NVMe) and pass `33,848`-token 32K needle + parallel DSML tool calls ([1x](conformance/dsv41_1214_dgx_spark_1x_mia155_32k_tools.json), [2x](conformance/dsv41_1214_dgx_spark_2x_mia29_32k_tools.json)). On `1x` Spark, Cocoon records `2` behind cells in BEST mode on `b8_per_user_tok_s` where `TensorFold` queues `B=8` requests (`q=True`) while Cocoon serves all 8 concurrently (`q=False`, `+11.6%` to `+17.3%` higher `B=8` total). On `2x` Spark, Cocoon scores **`0/14` behind** vs exact top-6 `TensorFold Exact` (`EXPERT_TOPP=1.0`), and `2` behind cells vs stock non-exact `TensorFold` (`EXPERT_TOPP=0.85` dynamic expert pruning on `B=1` BEST `69.75` vs `78.00 tok/s`, plus queued `b8_per_user` `20.54` vs `21.44 tok/s`, while beating `B=8` total by `+14.7%`). GB10 firmware reports `[N/A]` for software power cap (`default_power_limit_w: null`, unmodified stock envelope).
<!-- evidence: docs/public/benchmarks/dsv41_1214_dgx_spark_1x_mia155_bands2_c3.json#summaries.cocoon_best.b1_median_tok_s=55.43 -->
<!-- evidence: docs/public/benchmarks/dsv41_1214_dgx_spark_1x_mia155_bands2_c3.json#summaries.cocoon_off.b8_total_median_tok_s=118.76 -->
<!-- evidence: docs/public/benchmarks/dsv41_1214_dgx_spark_1x_mia155_bands2_c3.json#summaries.cocoon_best.ttft_2k_median_ms=1243.05 -->
<!-- evidence: docs/public/conformance/dsv41_1214_dgx_spark_1x_mia155_c3.json#invariance_runs_tier.mismatches=0 -->
<!-- evidence: docs/public/benchmarks/dsv41_1214_dgx_spark_2x_mia29_bands2_c3.json#summaries.cocoon_best.b1_median_tok_s=69.75 -->
<!-- evidence: docs/public/benchmarks/dsv41_1214_dgx_spark_2x_mia29_bands2_c3.json#summaries.cocoon_off.ttft_2k_median_ms=932.32 -->
<!-- evidence: docs/public/benchmarks/dsv41_1214_dgx_spark_2x_mia29_bands2_c3.json#summaries.cocoon_best.b8_total_median_tok_s=157.54 -->
<!-- evidence: docs/public/conformance/dsv41_1214_dgx_spark_2x_mia29_c3.json#invariance_runs_tier.mismatches=0 -->

### 9.3 Wave 2 Blackwell (`sm_120`) sweeps and `RTX 5090` disclosure

Latest Wave 2 `bands-2` sweeps across consumer Blackwell GPUs:

| Card & model | Wave 2 sweep counts | Disclosure / caveats | Evidence |
|---|---|---|---|
| `RTX 5070 Ti 16 GB` `Qwen4-35B-A3B` | `47` ahead, `31` unstable, `0` behind | `0` behind across all scored `off_vs_off` and `best_vs_best` cells (`w2-r32`). | [w2r32](benchmarks/h2h_rtx5070ti_16gb_qwen4_w2r32_c3.json) |
| `RTX 5060 Ti 16 GB` `Qwen4-35B-A3B` | `32` ahead, `20` unstable, `0` behind | `0` behind across all scored `off_vs_off` and `best_vs_best` cells (`w2-r32`). | [w2r32](benchmarks/h2h_rtx5060ti_16gb_qwen4_w2r32_c3.json) |
| `RTX 5070 12 GB` `Qwen4-35B-A3B` | `27` ahead, `25` unstable, `0` behind | `0` behind on speed (`w2-r32`); `C2-500` quality verified at `446/500 = 89.2%` (`0` truncations, matching `RTX 3090`). | [w2r32](benchmarks/h2h_rtx5070_12gb_qwen4_w2r32_c3.json) |
| `RTX 5070 8 GB Laptop` `Qwen4-35B-A3B` | `0` strict behind, `32` unstable (OEM Dynamic Boost) | Beats `Basalt` in `off_vs_off`; 3 `best` unstable cells trail `1.027x`–`1.119x`; `0` raw-logit drift in [w2r40 invariance](benchmarks/invariance_logits_sm120_laptop_8gb_qwen4_w2r40_c3.json). | [w2r40](benchmarks/c2_laptop_rtx5070_8gb_w2r40_bands2_c3.json) |
| `RTX 5090 32 GB` `Qwen4-35B-A3B` | `74` ahead, `1` tie, `4` behind, `1` unresolved, `11` unstable (`w2-r39`) | `0` behind in `off_vs_off`, `TTFT 2K`, and wall-clock `agg_tok_s` (`+8.5%` to `+39.4%` vs `Basalt`, `2.87x` vs `HyperFlare`). All `4` `w2-r39` behind cells are `best_vs_best` `tpot_ms` SSE-buffering asymmetries where Cocoon beats or ties wall-clock `agg_tok_s`; retained pre-Wave-2 `vLLM`/`SGLang`/`NInfer` records keep overall board state open. | [w2r39](benchmarks/h2h_rtx5090_qwen4_w2r39_c3.json), [invariance](benchmarks/invariance_logits_sm120_rtx5090_qwen4_w2r40_c3.json) |
| `RTX 5090 32 GB` `Qwen3.8-27B` | `45` ahead, `3` tie, `2` behind, `2` unstable (`w2-r39`) | `0` behind in `off_vs_off` and wall-clock `agg_tok_s`. Both `2` `w2-r39` behind cells are `best_vs_best` `tpot_ms` SSE-buffering asymmetries; retained pre-Wave-2 records keep overall board state open. | [w2r39](benchmarks/h2h_rtx5090_qwen38_w2r39_c3.json), [invariance](benchmarks/invariance_logits_sm120_rtx5090_qwen38_w2r40_c3.json) |
<!-- evidence: docs/public/benchmarks/h2h_rtx5070ti_16gb_qwen4_w2r32_c3.json#state_counts.ahead=47 -->
<!-- evidence: docs/public/benchmarks/h2h_rtx5060ti_16gb_qwen4_w2r32_c3.json#state_counts.ahead=32 -->
<!-- evidence: docs/public/benchmarks/h2h_rtx5070_12gb_qwen4_w2r32_c3.json#state_counts.ahead=27 -->
<!-- evidence: docs/public/benchmarks/h2h_rtx5090_qwen4_w2r39_c3.json#state_counts.ahead=74 -->
<!-- evidence: docs/public/benchmarks/h2h_rtx5090_qwen4_w2r39_c3.json#state_counts.behind=4 -->
<!-- evidence: docs/public/benchmarks/h2h_rtx5090_qwen38_w2r39_c3.json#state_counts.ahead=45 -->
<!-- evidence: docs/public/benchmarks/h2h_rtx5090_qwen38_w2r39_c3.json#state_counts.behind=2 -->

### 9.4 Model Factory onboarding time & `Gemma-4-31B-IT` H200

- **Model Factory onboarding clock (`Qwen3.8-Flash-Next` on H200):** onboarded from weights on disk (`10:06:45Z`) to **`Runs`** (`10:52:14Z`) in **`45m 29s`** (`45.5 min`): `100.0%` tokenizer parity (`185/185`), `100.0%` Top-1 / `100.0%` Top-5 (`KL = 0.000050`, `n = 200` vs `vLLM`), `0/559` HTTP invariance, with `85.81%` of engine code inside the reusable block library ([qwen38_flash_next_h200_c3.json](conformance/qwen38_flash_next_h200_c3.json)).
- **`Gemma-4-31B-IT` on `1x H200` (updated BF16 Tensor Core path):** `55.34 tok/s` `B=1` decode (`18.07 ms`, beating `vLLM` `51.01 tok/s` [`0.9218x`] and `SGLang` `54.37 tok/s` [`0.9830x`]) and `52.63 tok/s` `B=8` decode (ahead of `vLLM` `50.83 tok/s`, `0.9660x`; unresolved vs `SGLang` `52.27 tok/s`), with `100.0%` Top-1, `cos = 0.999942` (`1.000` rounded), and `0/559` invariance ([h2h_gemma4_31b_it_h200_bands2_c3.json](benchmarks/h2h_gemma4_31b_it_h200_bands2_c3.json), [gemma_4_31b_it_h200_c3.json](conformance/gemma_4_31b_it_h200_c3.json)). *Caveat:* `TTFT 2K` still trails (`455.43 ms` vs `241.84 ms` `vLLM`, `1.8902x`, and `291.69 ms` `SGLang`, `1.5619x`) due to `hd=512` global attention prefill.
<!-- evidence: docs/public/conformance/qwen38_flash_next_h200_c3.json#onboarding_clock.elapsed_minutes_t0_to_t_runs=45.5 -->
<!-- evidence: docs/public/conformance/qwen38_flash_next_h200_c3.json#fidelity_runs_tier.top20_support_kl_mean=0.00005 -->
<!-- evidence: docs/public/conformance/qwen38_flash_next_h200_c3.json#invariance_runs_tier.mismatches=0 -->
<!-- evidence: docs/public/benchmarks/h2h_gemma4_31b_it_h200_bands2_c3.json#bands_v2.vllm_nightly.b1_tpot_ms.ours_median_tok_s=55.34 -->
<!-- evidence: docs/public/benchmarks/h2h_gemma4_31b_it_h200_bands2_c3.json#bands_v2.vllm_nightly.b1_tpot_ms.ratio=0.9218 -->
<!-- evidence: docs/public/benchmarks/h2h_gemma4_31b_it_h200_bands2_c3.json#bands_v2.sglang_latest.b1_tpot_ms.ratio=0.983 -->
<!-- evidence: docs/public/benchmarks/h2h_gemma4_31b_it_h200_bands2_c3.json#bands_v2.vllm_nightly.ttft_2k_ms.ours_median_ms=455.43 -->
<!-- evidence: docs/public/conformance/gemma_4_31b_it_h200_c3.json#fidelity_runs_tier.mean_cosine=0.999942 -->

### 9.5 Phase B Part 2 (`v1.0.0-rc1`) live 5-GPU verification

Measured on a clean `git_dirty=false` `v1.0.0-rc1` (`5b9e33b`) binary with zero development flags across five single-GPU cloud hosts (Hopper, Blackwell Workstation, Blackwell Consumer, Ada, and Ampere):

| Card & model | Key throughput & head-to-head result | Determinism & invariance | Disclosure / open gaps | Evidence |
|---|---|---|---|---|
| `1x H200` (141 GB) `Sparkle 2.1` | `COCOON_QSA_2WG_UNIFIED=1` sparse QSA `4K`: `B=64` `+1.77%` (`1,837.58` vs `1,805.61 tok/s`), `B=128` `+0.53%` (`3,081.26`), `B=256` `+0.64%` (`3,247.54`), `B=64 @ 16K` `-0.17%` tie; light equal-cap `--max-batch 256` chat (`6/8/10 rps`) `100%` SLA (`0.991x–0.999x`, arrival-rate limited) | **`509/509` `MTP=0 == MTP=3`**: `0 / 16,288` raw `logprob` bit diffs (`0-ULP`, `381` short + `128` sparse `> 2048`); **`B=1 == B=64` `MTP=3` ON**: `0 / 4,608` bit diffs (`exact_0ulp = true`) | Closes historical `195/509` `2wg_f16` drift and `T=0` `MTP=3` raw-logprob gap; `COCOON_QSA_2WG_UNIFIED` stays opt-in (`0` default) because light short-context decode is `0.1%–2.7%` slower than default `HMMA`. | [qsa_2wg](benchmarks/h200_phase_b_qsa_2wg_c3.json), [sparse_509](benchmarks/h200_phase_b_sparse_sat_and_509_c3.json) |
| `1x RTX PRO 6000 WS` (96 GB) `Qwen4-35B-A3B` | `13` ahead, `1` tie, `7` behind, `5` unstable (5 alt rounds vs `Basalt v0.12.0`): `off B=1` `2.891 ms` (`+23.4%` vs `r99`), `TTFT 2K` `72.51` vs `94.14 ms` (`1.30x` faster), `best B=8 structured` `2,922.36` vs `2,057.48 tok/s` (`+42.0%`), **`B=64` probe `5,235.20 tok/s` prose / `5,127.73` structured** | `0/36` `B=1==B=8` AND `0/36` `off==best` (`2,304/2,304`, SHA-256 `0b53e3f9d1cce5ef`, **byte-identical to `RTX 5090` drv `610.57` vs `615.71`**) | `7` `tpot_ms` behind cells vs `Basalt v0.12.0` where Cocoon wins or ties wall-clock `agg_tok_s`. | [pro6000_q4](benchmarks/phase_b_pro6000ws_qwen4_c3.json) |
| `1x RTX PRO 6000 WS` (96 GB) `Qwen3.8-27B` | `30` ahead, `5` tie, `2` behind, `2` unstable (5 alt rounds vs `Basalt v0.12.0` & `llama.cpp b13171`): **`0` behind `off_vs_off` vs `Basalt`** (`B=8` `667.02` vs `467.82 tok/s`, `+42.6%`), **`13/13` ahead vs `llama.cpp`** (`TTFT 2K` `157.19` vs `598.33 ms`, `3.81x` faster), **`6/6` `agg_tok_s` `best_vs_best`** (`B=8 structured` `1,239.30` vs `837.34`, `+48.0%`), **`B=64` probe `1,928.11 tok/s`** | `0/36` `B=1==B=8` AND `0/36` `off==best` (`2,304/2,304`, SHA-256 `1139fd2b5aec0727`, **byte-identical to `RTX 5090` drv `610.57` vs `615.71`**) | Only `2` `B=1 best tpot_ms` SSE-buffering behind cells vs `Basalt v0.12.0` where Cocoon wins wall-clock `agg_tok_s`. | [pro6000_q38](benchmarks/phase_b_pro6000ws_qwen38_c3.json) |
| `1x RTX 5090` (32 GB) `Qwen3.8` & `Qwen4` | `Qwen3.8`: `22` ahead, `1` tie, `2` behind, `1` unstable (9 alt rounds vs `Basalt v0.12.0`) — `12/12` `agg_tok_s` wins (`B=8 best` `1,143.01` vs `755.03 tok/s`, `+51.4%`), `0` behind `off_vs_off` & `TTFT 2K`. `Qwen4`: `6/6` `best_vs_best` `agg_tok_s` wins (`B=8 structured` `3,003.84` vs `2,088.13`, `+43.9%`); `adaptive_k` halved `prose B=1 tpot_ms` gap (`2.186 -> 2.059 ms`, `1.0746x`) | `Qwen3.8`: `0/36` `B=1==B=8` & `0/36` `off==best` (`1139fd2b5aec0727`). `Qwen4`: `0/36` `B=1==B=8` (`0b53e3f9d1cce5ef`) | Host power limit was capped at **`400 W / 575 W`** (`Qwen4` `22` unstable `Basalt` cells and `2` `TTFT 2K` behind cells); `Qwen4` experimental `best` tuning recorded `27/36` `off_vs_best_spec_b1` diffs (default `PRO 6000 WS` matched `0/36`). | [rtx5090_master](benchmarks/phase_b_rtx5090_master_c3.json) |
| `1x RTX 6000 Ada` (48 GB) `Qwen3.8-27B` | `20` ahead, `0` tie, `3` behind, `3` unstable (9 alt rounds vs `llama.cpp b13171`): **`0` behind in all `agg_tok_s` cells & `best_vs_llama_off`** (`B=8 best structured` `348.43` vs `217.99 tok/s` `+59.8%`, `B=8 off prose` `266.22` vs `225.81` `+17.9%`, `TTFT 2K` `530.51` vs `1,117.69 ms` `2.11x` faster) | `0/32` `B=1==B=8` (`2,048/2,048`, `exact=true`) | `3` minor `off B=8 tpot_ms` cells trail by `2.4%–4.5%`; `1/32` `off_vs_best_spec_b1` `sm_89` DFlash2 edge case tracked in [KNOWN_ISSUES.md](../../KNOWN_ISSUES.md). | [ada_q38](benchmarks/phase_b_rtx6000ada_qwen38_c3.json) |
| `1x RTX 3090` (24 GB) `Qwen3.8-27B` | **`1.96x` `B=8` recovery** vs `r101` (`65.23 -> 33.29 ms`, `225.85` vs `200.36 tok/s` `+12.7%` across all 3 `off B=8 agg_tok_s` cells), `TTFT 2K` `1,230.72` vs `1,555.70 ms` (`1.26x` faster), `B=1 best` `69.73–127.50 tok/s` (`1.6x–3.0x` `llama.cpp b13171`) | `0/32` `off==best` (`exact=true`); **`16/32` `b1_vs_b8_off` divergence** | Overall `11` ahead / `1` tie / `14` behind (`B=1 off` and `B=8 best` where `sm_86` DFlash2 is `B=1`-only); `sm_86 Qwen3.8` `16/32` `b1_vs_b8_off` divergence tracked open in [KNOWN_ISSUES.md](../../KNOWN_ISSUES.md). | [rtx3090_q38](benchmarks/phase_b_rtx3090_qwen38_c3.json) |

`Gemma-4-31B-IT` workstation note: during Phase B Part 2 on `1x RTX PRO 6000 WS` (`96 GB`), BF16 weights (`60/60` layers, `65.13 GiB` VRAM) loaded cleanly (`attested`, `git_dirty=false`), then default `B=8` continuous-batch KV allocation exceeded `96 GB`. Release `1.0.1` adds Lean-4-proved VRAM-aware auto-batch sizing (`gemma4_auto_batch_cap` in `crates/cocoon-engine/src/gemma4.rs` and [gemma4_splitkv_portable_safety.lean](../../proofs/gemma4_splitkv_portable_safety.lean), auto-clamping `B=8 -> B=3` on `96 GB` cards); live `96 GB` re-verification is scheduled next.
<!-- evidence: docs/public/benchmarks/h200_phase_b_sparse_sat_and_509_c3.json#parity_509.total_prompts=509 -->
<!-- evidence: docs/public/benchmarks/h200_phase_b_sparse_sat_and_509_c3.json#parity_509.text_mismatches=0 -->
<!-- evidence: docs/public/benchmarks/h200_phase_b_sparse_sat_and_509_c3.json#parity_509.logprob_positions=16288 -->
<!-- evidence: docs/public/benchmarks/h200_phase_b_sparse_sat_and_509_c3.json#parity_509.logprob_bit_diffs=0 -->
<!-- evidence: docs/public/benchmarks/h200_phase_b_sparse_sat_and_509_c3.json#sparse_saturation.comparison.b64_ctx4k.delta_pct=1.77 -->
<!-- evidence: docs/public/benchmarks/h200_phase_b_sparse_sat_and_509_c3.json#sparse_saturation.comparison.b128_ctx4k.delta_pct=0.53 -->
<!-- evidence: docs/public/benchmarks/h200_phase_b_sparse_sat_and_509_c3.json#sparse_saturation.comparison.b256_ctx4k.delta_pct=0.64 -->
<!-- evidence: docs/public/benchmarks/h200_phase_b_qsa_2wg_c3.json#parity_0ulp.b1_vs_b64_mtp3_unified.logprob_positions_compared=4608 -->
<!-- evidence: docs/public/benchmarks/h200_phase_b_qsa_2wg_c3.json#parity_0ulp.b1_vs_b64_mtp3_unified.logprob_bit_diffs=0 -->
<!-- evidence: docs/public/benchmarks/phase_b_pro6000ws_qwen4_c3.json#bands_v2_state_counts.ahead=13 -->
<!-- evidence: docs/public/benchmarks/phase_b_pro6000ws_qwen4_c3.json#banded_comparisons.off_vs_off.basalt_off.ttft_2k_ms.ours_median=72.51 -->
<!-- evidence: docs/public/benchmarks/phase_b_pro6000ws_qwen4_c3.json#invariance.b1_vs_b8_off.request_mismatches=0 -->
<!-- evidence: docs/public/benchmarks/phase_b_pro6000ws_qwen4_c3.json#invariance.off_vs_best_spec_b1.request_mismatches=0 -->
<!-- evidence: docs/public/benchmarks/phase_b_pro6000ws_qwen38_c3.json#bands_v2_state_counts.ahead=30 -->
<!-- evidence: docs/public/benchmarks/phase_b_pro6000ws_qwen38_c3.json#banded_comparisons.off_vs_off.llama_cpp_off.ttft_2k_ms.ours_median=157.19 -->
<!-- evidence: docs/public/benchmarks/phase_b_pro6000ws_qwen38_c3.json#invariance.b1_vs_b8_off.request_mismatches=0 -->
<!-- evidence: docs/public/benchmarks/phase_b_pro6000ws_qwen38_c3.json#invariance.off_vs_best_spec_b1.request_mismatches=0 -->
<!-- evidence: docs/public/benchmarks/phase_b_rtx5090_master_c3.json#stages.qwen38.bands_v2_state_counts.ahead=22 -->
<!-- evidence: docs/public/benchmarks/phase_b_rtx5090_master_c3.json#stages.qwen38.bands_v2_state_counts.behind=2 -->
<!-- evidence: docs/public/benchmarks/phase_b_rtx5090_master_c3.json#stages.qwen38.invariance.b1_vs_b8_off.request_mismatches=0 -->
<!-- evidence: docs/public/benchmarks/phase_b_rtx5090_master_c3.json#stages.qwen4.invariance.b1_vs_b8_off.request_mismatches=0 -->
<!-- evidence: docs/public/benchmarks/phase_b_rtx6000ada_qwen38_c3.json#bands_v2_state_counts.ahead=20 -->
<!-- evidence: docs/public/benchmarks/phase_b_rtx6000ada_qwen38_c3.json#bands_v2_state_counts.behind=3 -->
<!-- evidence: docs/public/benchmarks/phase_b_rtx6000ada_qwen38_c3.json#banded_comparisons.off_vs_llama_off.ttft_2k_ms.ours_median=530.51 -->
<!-- evidence: docs/public/benchmarks/phase_b_rtx6000ada_qwen38_c3.json#invariance.b1_vs_b8_off.request_mismatches=0 -->
<!-- evidence: docs/public/benchmarks/phase_b_rtx3090_qwen38_c3.json#bands_v2_state_counts.ahead=11 -->
<!-- evidence: docs/public/benchmarks/phase_b_rtx3090_qwen38_c3.json#banded_comparisons.off_vs_llama_off.ttft_2k_ms.ours_median=1230.72 -->
<!-- evidence: docs/public/benchmarks/phase_b_rtx3090_qwen38_c3.json#invariance.off_vs_best_spec_b1.request_mismatches=0 -->

### 9.6 `v1.2.1` clean-build 5-GPU determinism, Gemma-4 96 GB & `MTP` `0-ULP` closing

Measured on a clean `git_dirty=false` `v1.2.1` (`eeb4f5e9292e`) Linux binary (`sha256=1952217338aa13f7335862d249f24a0bb641331655157bb9089c80bbf5638cf2`, built in GitHub Actions) across five single-GPU cloud hosts after formal verification in [item2_invariance_and_cloud_closing.lean](../../proofs/item2_invariance_and_cloud_closing.lean) (`33/33` Lean 4 proofs PASS):

| Card & model | Determinism & raw-`logprob` result | Throughput / capacity verification | Closed gap | Evidence |
|---|---|---|---|---|
| `1x H200 NVL` (141 GB) `Sparkle 2.1` (`MTP=3` ON) | **`0 / 13,696` raw IEEE-754 `logprob` bit diffs (`0 / 68,480` top-5 diffs, `max_abs_diff = 0.0`):** `T=1.0 seed=42` `600 tok > 512` (`16/16`, `0/9,600` diffs, `B=1==B=16` & `MTP=0==MTP=3`), prefix cache cold `0` vs warm `3,200` (`16/16`, `0/2,048` diffs), live preemption `COCOON_KV_BLOCKS=128` `preemptions_delta=1` (`16/16`, `0/2,048` diffs) | `280` live MTP-3 cycles (`2,292` drafted, `1,283` accepted, `mean_accepted_length = 2.66`) during preemption; `3,200` cached prefix tokens on warm hits | Closes Gap 2F; promotes `qwen4` built-in `MTP 1..=3` in `NumericProfile::is_batch_invariant()` | [h200_0ulp](benchmarks/h200_phase_b_spec_t1_preempt_cache_0ulp_c3.json) |
| `1x RTX PRO 6000 WS` (96 GB, `600 W`) `Gemma-4-31B-IT` BF16 | **`0/24` (`1,536/1,536`)** `B=1 == B=3` (`--max-seq 8192`) AND **`0/24` (`1,536/1,536`)** `B=1 == B=8` (`--max-seq 3072`), identical SHA-256 `4c6733afab2e8f50` across all 3 batch sizes (`batch_invariant=true`) | `--max-batch 8 --max-seq 8192`: **`0` OOM**, auto-clamped `8 -> 3`, `B=1` `22.74 tok/s`, `B=3` `65.05 tok/s`; `--max-batch 8 --max-seq 3072`: full `B=8` **`159.38 tok/s`** | Closes Gap 2E (live 96 GB proof of Lean-4 `gemma4_auto_batch_cap`) | [pro6000_g4](benchmarks/phase_b_pro6000ws_gemma4_c3.json) |
| `1x RTX 5090` (32 GB, **`600 W` full TDP**) `Qwen4` + `Qwen3.8` | **`Qwen4`: `0/36`** `b1_vs_b8_off`, **`0/36`** `off_vs_best_spec_b1`, **`0/36`** `b1_vs_b8_best`; **`Qwen3.8`: `0/36`** across all 3 axes (`1139fd2b5aec0727`) | Full `600 W` medians (5 rounds): `Qwen4` `TTFT 2K = 89.31 ms`, `B=1 best = 334.55 / 410.00 / 742.18 tok/s`, `B=8 best structured = 2,696.76 tok/s`; `Qwen3.8` `TTFT 2K = 158.97 ms`, `B=1 best = 259.74 / 261.70 / 470.90 tok/s`, `B=8 best structured = 1,210.57 tok/s` | Closes Gap 2D (`27/36 -> 0/36` ping-pong GDN `k=1` fix + unthrottled `600 W` host) | [rtx5090_closed](benchmarks/phase_b_rtx5090_closed_c3.json) |
| `1x RTX 6000 Ada` (48 GB, `300 W`) `Qwen3.8-27B` | **`0/32`** `b1_vs_b8_off`, **`0/32`** `off_vs_best_spec_b1`, **`0/32`** `b1_vs_b8_best` (`2,048/2,048` pairs each) | **`23` ahead, `0` tie, `3` behind, `0` unstable** (5 alt rounds vs `llama.cpp b13171`): `TTFT 2K` `549.48` vs `1,190.01 ms` (`2.17x` faster), `B=1 best` `83.31 / 110.59 / 171.99 tok/s`, `B=8 best structured` `345.95` vs `210.87 tok/s` (`+64.1%`) | Closes Gap 2C (`1/32 -> 0/32` canonical `Contig32` GDN decode unification) | [ada_closed](benchmarks/phase_b_rtx6000ada_qwen38_closed_c3.json) |
| `1x RTX 3090` (24 GB, `420 W`) `Qwen3.8-27B` | **`0/32`** `b1_vs_b8_off`, **`0/32`** `off_vs_best_spec_b1`, **`0/32`** `b1_vs_b8_best` (`2,048/2,048` pairs each) | `8` ahead, `6` tie, `3` behind, `9` unstable (5 alt rounds vs `llama.cpp b13171`): `TTFT 2K` `1,189.92` vs `1,813.92 ms` (`1.52x` faster), `B=8 off agg_tok_s` `227.66` vs `162.28 tok/s` (`+40.3%`), `B=1 best` `72.79 / 82.55 / 128.15 tok/s` | Closes Gap 2B (`16/32 -> 0/32` `dense.rs` `m >= 64` removal + `Contig32` GDN) | [rtx3090_closed](benchmarks/phase_b_rtx3090_qwen38_closed_c3.json) |
<!-- evidence: docs/public/benchmarks/h200_phase_b_spec_t1_preempt_cache_0ulp_c3.json#axis1_t1_long_gt512.mtp0_b1_vs_mtp3_b16.logprob_positions_compared=9600 -->
<!-- evidence: docs/public/benchmarks/h200_phase_b_spec_t1_preempt_cache_0ulp_c3.json#axis1_t1_long_gt512.mtp0_b1_vs_mtp3_b16.logprob_bit_diffs=0 -->
<!-- evidence: docs/public/benchmarks/h200_phase_b_spec_t1_preempt_cache_0ulp_c3.json#axis2_prefix_cache.cold_mtp0_vs_warm_mtp3_b8.logprob_bit_diffs=0 -->
<!-- evidence: docs/public/benchmarks/h200_phase_b_spec_t1_preempt_cache_0ulp_c3.json#axis3_live_preemption.preemptions_delta=1 -->
<!-- evidence: docs/public/benchmarks/h200_phase_b_spec_t1_preempt_cache_0ulp_c3.json#axis3_live_preemption.base_mtp0_vs_preempt_mtp3.logprob_bit_diffs=0 -->
<!-- evidence: docs/public/benchmarks/phase_b_pro6000ws_gemma4_c3.json#test1_autocap_max_batch8_max_seq8192.effective_max_batch=3 -->
<!-- evidence: docs/public/benchmarks/phase_b_pro6000ws_gemma4_c3.json#test1_autocap_max_batch8_max_seq8192.summary.mismatches=0 -->
<!-- evidence: docs/public/benchmarks/phase_b_pro6000ws_gemma4_c3.json#test2_full_b8_max_seq3072.summary.b8_prose_agg_tok_s=159.38 -->
<!-- evidence: docs/public/benchmarks/phase_b_pro6000ws_gemma4_c3.json#test2_full_b8_max_seq3072.summary.mismatches=0 -->
<!-- evidence: docs/public/benchmarks/phase_b_rtx5090_closed_c3.json#stages.qwen4.invariance.off_vs_best_spec_b1.request_mismatches=0 -->
<!-- evidence: docs/public/benchmarks/phase_b_rtx5090_closed_c3.json#stages.qwen38.invariance.off_vs_best_spec_b1.request_mismatches=0 -->
<!-- evidence: docs/public/benchmarks/phase_b_rtx5090_closed_c3.json#stages.qwen4.medians.hive_best_b1.ttft_2k_ms=89.31 -->
<!-- evidence: docs/public/benchmarks/phase_b_rtx6000ada_qwen38_closed_c3.json#bands_v2_state_counts.ahead=23 -->
<!-- evidence: docs/public/benchmarks/phase_b_rtx6000ada_qwen38_closed_c3.json#bands_v2_state_counts.unstable=0 -->
<!-- evidence: docs/public/benchmarks/phase_b_rtx6000ada_qwen38_closed_c3.json#invariance.off_vs_best_spec_b1.request_mismatches=0 -->
<!-- evidence: docs/public/benchmarks/phase_b_rtx3090_qwen38_closed_c3.json#invariance.b1_vs_b8_off.request_mismatches=0 -->
<!-- evidence: docs/public/benchmarks/phase_b_rtx3090_qwen38_closed_c3.json#invariance.off_vs_best_spec_b1.request_mismatches=0 -->
<!-- evidence: docs/public/benchmarks/phase_b_rtx3090_qwen38_closed_c3.json#medians.hive_off_b1.ttft_2k_ms=1189.92 -->
<!-- evidence: docs/public/benchmarks/phase_b_rtx3090_qwen38_closed_c3.json#bands_v2_state_counts.ahead=8 -->
<!-- evidence: docs/public/benchmarks/h2h_rtx5070_12gb_qwen4_w2r32_c3.json#c2_equal_bits_quality_500.by_engine.cocoon_off_b8.passed=446 -->

## 10. Live 6-card `Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF` H2H sweep vs `llama.cpp b13866` (`v1.13.1`–`v1.14.4`)

Measured on real single-file [`Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF`](https://huggingface.co/Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF) checkpoints (`UD-Q4_K_XL` `34.10 GiB`, `UD-Q6_K_XL` `48.63 GiB`, `Q8_0` `55.89 GiB`, plus companion `DFlash2-Q8_0.gguf` `412 MiB`) with zero external `config.json` or `tokenizer.json` files across **all 6 NVIDIA GPU classes** (`sm_86`, `sm_89`, `sm_90`, `sm_120`). Both engines served the exact same `.gguf` file on the exact same physical GPU (`T=0`, `seed=42`, `llama.cpp b13866 CUDA 12.8` with `-ngl 999 -np 4 --jinja`; `MTP-3` via `--spec-type draft-mtp --spec-draft-n-max 3`; 3 coherence prompts × 200 tokens + `B=1 == B=4 == B=8` raw `logprob` batch invariance × 96 tokens):

| GPU (arch, power cap, Cocoon build) | Quant & Tier | Cocoon `B=1` `MTP=0` vs `llama.cpp` | Cocoon `B=1` `MTP-3` vs `llama.cpp` (`0-ULP` parity) | Cocoon `DFlash2` `B=1` (`0-ULP` parity) | Cocoon `B=4` / `B=8` agg (`0-ULP`) vs `llama.cpp B=4` (drift) | Evidence |
|---|---|---|---|---|---|---|
| `RTX PRO 6000 WS 96 GB` (`sm_120`, `600/600 W`, `v1.13.1`) | `UD-Q4_K_XL` (**Full-VRAM**) | **`218.36`** vs `173.60` (**`+25.8%`**) | **`334.84`** vs `247.71` (**`+35.2%`**, `3/3 0/0`) | **`397.51 tok/s`** (`3/3 0/0`) | **`552.43`** (`597.07` MTP3) / **`738.17`** (`12/12 0-ULP`) vs `410.44` / `430.57` (**`3/4` drift**) | [pro6000_q4](benchmarks/sparkle22_gguf_live/sparkle22_pro6000_q4_v1131.json) |
| `RTX PRO 6000 WS 96 GB` (`sm_120`, `600/600 W`, `v1.13.1`) | `Q8_0` (**Full-VRAM**) | **`212.40`** vs `174.34` (**`+21.8%`**) | **`338.49`** vs `231.02` (**`+46.5%`**, `3/3 0/0`) | **`393.21 tok/s`** (`3/3 0/0`) | **`507.81`** (`572.38` MTP3) / **`676.31`** (`12/12 0-ULP`) vs `388.36` / `381.45` (**`1/4`–`3/4` drift**) | [pro6000_q8](benchmarks/sparkle22_gguf_live/sparkle22_pro6000_q8_v1131.json) |
| `H200 SXM 141 GB` (`sm_90`, `700/700 W`, `v1.13.1`) | `UD-Q4_K_XL` (**Full-VRAM**) | **`210.62`** vs `47.81` (**`4.41×`**) | **`317.58`** vs `185.90` (**`+70.8%`**, `3/3 0/0`) | **`336.30 tok/s`** (`sm_90` caveat) | **`500.23`** / **`640.23`** (`12/12 0-ULP`) vs `51.06` (**`9.80×`**) / `222.87` (**`3/4` drift**) | [h200_q4](benchmarks/sparkle22_gguf_live/sparkle22_h200_q4_v1131.json) |
| `H200 SXM 141 GB` (`sm_90`, `700/700 W`, `v1.13.1`) | `Q8_0` (**Full-VRAM**) | **`215.05`** vs `167.21` (**`+28.6%`**) | **`363.24`** vs `239.14` (**`+51.9%`**, `3/3 0/0`) | **`376.01 tok/s`** (`sm_90` caveat) | **`531.06`** (`612.84` MTP3) / **`701.74`** (`12/12 0-ULP`) vs `387.83` / `189.95` (**`3.23×`**, `2/4`–`3/4` drift) | [h200_q8](benchmarks/sparkle22_gguf_live/sparkle22_h200_q8_v1131.json) |
| `RTX 6000 Ada 48 GB` (`sm_89`, `300/300 W`, `v1.13.1`) | `UD-Q4_K_XL` (**Full-VRAM**) | **`158.70`** vs `123.28` (**`+28.7%`**) | **`234.91`** vs `176.42` (**`+33.2%`**, `3/3 0/0`) | **`285.04 tok/s`** (`3/3 0/0`) | **`370.89`** / **`466.50`** (`12/12 0-ULP`) vs `288.38` / `296.61` (**`3/4` drift**) | [ada6000_q4](benchmarks/sparkle22_gguf_live/sparkle22_rtx6000ada_q4_v1131.json) |
| `RTX 6000 Ada 48 GB` (`sm_89`, `300/300 W`, `v1.13.1`) | `Q8_0` (**Full-VRAM**, `0-VRAM` PLE) | **`149.69`** vs `118.57` (**`+26.2%`**) | **`226.01`** vs `161.16` (**`+40.2%`**, `3/3 0/0`) | **`247.42 tok/s`** (`3/3 0/0`) | **`326.26`** (`362.82` MTP3) / **`416.67`** (`12/12 0-ULP`) vs `261.13` / `257.83` (**`3/4` drift**) | [ada6000_q8](benchmarks/sparkle22_gguf_live/sparkle22_rtx6000ada_q8_v1131.json) |
| `RTX 5090 32 GB` (`sm_120`, `575/575 W`, `v1.13.2`) | `UD-Q4_K_XL` (**100% Full-VRAM**) | **`218.21`** vs `191.88` (**`+13.7%`**) | **`334.22`** vs `258.25` (**`+29.4%`**, `3/3 0/0`) | **`404.72 tok/s`** (`3/3 0/0`) | **`536.18`** (`552.45` MTP3) / **`690.47`** (`12/12 0-ULP`) vs `463.62` / `439.31` (**`1/4`–`3/4` drift**) | [rtx5090_q4](benchmarks/sparkle22_gguf_live/sparkle22_rtx5090_q4_v1132.json) |
| `RTX 5090 32 GB` (`sm_120`, `575/575 W`, `v1.13.2`) | `UD-Q6_K_XL` (**100% Full-VRAM**) | **`213.31`** vs `188.29` (**`+13.3%`**) | **`319.90`** vs `265.64` (**`+20.4%`**, `3/3 0/0`) | **`377.31 tok/s`** (`0` tok diffs, `2/3` lp) | **`511.17`** (`548.94` MTP3) / **`590.55`** (`12/12 0-ULP`) vs `452.39` / `444.26` (**`3/4` drift**) | [rtx5090_q6](benchmarks/sparkle22_gguf_live/sparkle22_rtx5090_q6_v1132.json) |
| `RTX 4090 24 GB` (`sm_89`, `450/450 W`, `v1.14.3`) | `UD-Q4_K_XL` (`99.2%` VRAM: `10,163/10,240`) | **`152.97`** vs `130.04` (**`+17.6%`**) | **`108.40`** vs **OOM** (`3/3 0/0`, `BI=true`) | **`137.55 tok/s`** (`3/3 0/0`) | `286.99` / **`368.25`** (`12/12 0-ULP`) vs `298.27` (**`2/4` drift**) / **OOM** | [rtx4090_q4](benchmarks/sparkle22_gguf_live/sparkle22_rtx4090_q4_v1143.json) |
| `RTX 3090 24 GB` (`sm_86`, `350/390 W`, `v1.14.4`) | `UD-Q4_K_XL` (`99.8%` VRAM: `10,219/10,240`) | **`125.88`** vs `110.92` (**`+13.5%`**) | **`75.62`** vs **OOM** (`3/3 0/0`, `BI=true`) | **`95.79 tok/s`** (`3/3 0/0`) | `227.90` / **`269.44`** (`12/12 0-ULP`) vs `231.52` (**`3/4` drift**) / **OOM** | [rtx3090_q4](benchmarks/sparkle22_gguf_live/sparkle22_rtx3090_q4_v1144.json) |

<!-- evidence: docs/public/benchmarks/sparkle22_gguf_live/sparkle22_pro6000_q4_v1131.json#hive_exact_mtp0.coherence_b1.mean_tok_s=218.36 -->
<!-- evidence: docs/public/benchmarks/sparkle22_gguf_live/sparkle22_pro6000_q4_v1131.json#hive_dflash2.coherence_b1.mean_tok_s=397.51 -->
<!-- evidence: docs/public/benchmarks/sparkle22_gguf_live/sparkle22_h200_q4_v1131.json#hive_exact_mtp0.coherence_b1.mean_tok_s=210.62 -->
<!-- evidence: docs/public/benchmarks/sparkle22_gguf_live/sparkle22_h200_q8_v1131.json#hive_spec_mtp3.coherence_b1.mean_tok_s=363.24 -->
<!-- evidence: docs/public/benchmarks/sparkle22_gguf_live/sparkle22_rtx6000ada_q4_v1131.json#hive_dflash2.coherence_b1.mean_tok_s=285.04 -->
<!-- evidence: docs/public/benchmarks/sparkle22_gguf_live/sparkle22_rtx5090_q4_v1132.json#hive_dflash2.coherence_b1.mean_tok_s=404.72 -->
<!-- evidence: docs/public/benchmarks/sparkle22_gguf_live/sparkle22_rtx5090_q6_v1132.json#hive_exact_mtp0.coherence_b1.mean_tok_s=213.31 -->
<!-- evidence: docs/public/benchmarks/sparkle22_gguf_live/sparkle22_rtx4090_q4_v1143.json#hive_exact_mtp0.coherence_b1.mean_tok_s=152.97 -->
<!-- evidence: docs/public/benchmarks/sparkle22_gguf_live/sparkle22_rtx3090_q4_v1144.json#hive_exact_mtp0.coherence_b1.mean_tok_s=125.88 -->

Honest caveats:
- On `RTX 4090` (`24 GB`) and `RTX 3090` (`24 GB`), `llama.cpp b13866` fails to boot (`cudaMalloc failed: out of memory`) under `--spec-type draft-mtp --spec-draft-n-max 3`; Cocoon boots and passes `100% 0-ULP` across `MTP=0`, `MTP-3`, and `DFlash2` (`B=1`/`B=4`/`B=8`), while `MTP-3` (`+566 MiB` `blk.40`) and `DFlash2` (`+438 MiB`) trade ~310–370 VRAM expert slots to zero-copy pinned RAM on `24 GB`, making `ExactK1` (`MTP=0`, `99.2%–99.8%` resident VRAM) the fastest single-user mode on `24 GB` hosts with PCIe Gen1/Gen3 x8 links (whereas `B=4` `llama.cpp` `MTP=0` sits within `1.6%–3.9%` of Cocoon `B=4` while drifting on `2/4`–`3/4` requests vs `0/4` `0-ULP` on Cocoon).
- On Hopper `H200 SXM` (`sm_90`), `MTP=0`, built-in `MTP-3` (`3/3 0/0` diffs), and `B=4`/`B=8` (`12/12 0-ULP`) are `100% 0-ULP`, while companion `DFlash2` (`336.30` Q4 / `376.01` Q8 `tok/s`) still exhibits a `sm_90`-specific tie-break divergence vs `MTP=0` (tracked in [KNOWN_ISSUES.md](../../KNOWN_ISSUES.md)); on `RTX 5090` `UD-Q6_K_XL`, `DFlash2` matches `0/600` token diffs (`3/3` identical text) with `63` minor logprob diffs on 1 of 3 prompts (`3/3 0/0` on `MTP-3` and `UD-Q4_K_XL`).
- Full `8 GB` laptop real-35B `UD-Q4_K_XL` NVMe timing was not run in this cloud sweep (local `sm_120` 3-Tier NVMe `0-ULP` parity is verified in `qwen4_gguf::tests::sparkle22_gguf_live_sm120_e2e_parity_tiers_mtp_dflash2_and_ple`).

## 11. Wave 5A Live Cloud `BlockEngine` & `COCOON_SVILA=1` Verification (`4/4` PASS, `100% 0-ULP`)

Measured on real full-size Hugging Face checkpoints on cloud `1x RTX PRO 6000 WS 96 GB` (`v1.13.1`, `600 W`) and `1x H200 SXM 141 GB` (`v1.13.2`, `700 W`), verifying `B=1 == B=4` bitwise raw-`logprob` invariance (`0` SHA mismatches, `0` logprob diffs, `exact_0ulp = true`) across all four targets:

| Target & Architecture | Cloud GPU (build) | VRAM | `B=1` Mean (`tok/s`) | `B=4` Agg (`tok/s`) | `B=1 == B=4` Determinism | Evidence |
|---|---|---:|---:|---:|---|---|
| `COCOON_SVILA=1` (`Kvark-Sparkle-2.2-35B-A3B-UD-Q4_K_XL`, tiered pinned KV) | `1x RTX PRO 6000 WS 96 GB` (`v1.13.1`) | `27.71 GiB` | **`222.00 tok/s`** | **`540.07 tok/s`** | **`0` SHA / `0` lp diffs (`exact_0ulp=true`)** | [wave5a_pro6000](benchmarks/wave5a_live/wave5a_pro6000_v1131.json) |
| `BlockEngine B6a` — `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` (Mamba-2 + Zero-Skip NVFP4 MoE) | `1x RTX PRO 6000 WS 96 GB` (`v1.13.1`) | `19.34 GiB` | **`33.01 tok/s`** | **`106.12 tok/s`** | **`0` SHA / `0` lp diffs (`exact_0ulp=true`)** | [wave5a_pro6000](benchmarks/wave5a_live/wave5a_pro6000_v1131.json) |
| `BlockEngine B3` — `google/gemma-4-26B-A4B-it` BF16 (Parallel Dense + 128-exp MoE) | `1x H200 SXM 141 GB` (`v1.13.2`) | `56.00 GiB` | **`137.35 tok/s`** | **`339.52 tok/s`** | **`0` SHA / `0` lp diffs (`exact_0ulp=true`)** | [wave5a_h200](benchmarks/wave5a_live/wave5a_h200_v1132.json) |
| `BlockEngine B5` — `moonshotai/Kimi-Linear-48B-A3B-Instruct` BF16 (KDA + NoPE MLA + `block_sparse_moe`) | `1x H200 SXM 141 GB` (`v1.13.2`) | `94.17 GiB` | **`104.08 tok/s`** | **`277.36 tok/s`** | **`0` SHA / `0` lp diffs (`exact_0ulp=true`)** | [wave5a_h200](benchmarks/wave5a_live/wave5a_h200_v1132.json) |

<!-- evidence: docs/public/benchmarks/wave5a_live/wave5a_pro6000_v1131.json#svila_sparkle22_q4.b1_mean_tok_s=222.0 -->
<!-- evidence: docs/public/benchmarks/wave5a_live/wave5a_pro6000_v1131.json#b6a_nemotron35_lightning_nvfp4.b1_mean_tok_s=33.01 -->
<!-- evidence: docs/public/benchmarks/wave5a_live/wave5a_h200_v1132.json#b3_gemma4_26b_a4b_it.b1_mean_tok_s=137.35 -->
<!-- evidence: docs/public/benchmarks/wave5a_live/wave5a_h200_v1132.json#b5_kimi_linear_48b.b1_mean_tok_s=104.08 -->

*Honest note:* Wave 5A covers single-GPU live cloud checkpoints; full-size `8x` multi-GPU checkpoints (`Amazon-FMR/Ergo 1.1T`, `zai-org/GLM-5.4`, `moonshotai/Kimi-K3.1-Pro 2.8T`, `Mistral 5`) remain `not_run` pending dedicated `8x` hardware (Stage 5.0 8-rank SPMD `ShardedBlockEngine` `0-ULP` `G=1==G=2==G=4==G=8` is verified live on `sm_120`).

## 12. `v1.16.0` `Kvark-Sparkle-2.2-35B-A3B-NVFP4` (`8 GB`–`96 GB`) & `gguf_v3` / `H200` P0 / `5090 Q6` Live Verification

### 12.1 `Kvark-Sparkle-2.2-35B-A3B-NVFP4` (MSE-optimal NVFP4-g16 + FP8 PLE, `100% 0-ULP` across 4 GPU classes)

Quantized directly from BF16 (`Egzakta/Kvark-Sparkle-2.2-35B-A3B`) using Apache-2.0 `scripts/quantize_sparkle22_nvfp4.py` (`10,240` routed experts MSE-optimal NVFP4-g16 + `128` FP8 PLE shards, `11` SafeTensors shards, `43.643 GiB` on disk, `19.58–21.22 GiB` VRAM, sample `rel_rmse = 0.08811`; `C2-500` vs official `Egzakta/Kvark-Sparkle-2.2-35B-A3B-FP8`: **`94.2%` Top-1, `100.0%` (`500/500`) Top-5, `KL = 0.114386`**; Lean 4 proved in [sparkle22_nvfp4_quant_safety.lean](../../proofs/sparkle22_nvfp4_quant_safety.lean)). Every GPU below passed **`0` token diffs & `0` logprob diffs (`100% 0-ULP`)** across `Exact (MTP=0)`, `MTP-3`, `DFlash2`, and concurrent batching (`B=4` / `B=8`):

| GPU (VRAM, Power Cap, Tier) | Exact `MTP=0` `B=1` | `MTP-3` `B=1` (`0-ULP`) | `DFlash2` `B=1` (`512`-tok steady) | Concurrent `B=4` / `B=8` Agg (`0-ULP`) | Evidence |
|---|---:|---:|---:|---|---|
| `RTX 5070 Laptop 8 GB` (`sm_120`, Win 11, **3-Tier NVMe `6.55 GiB` VRAM**) | **`20.67 tok/s`** | **`22.54 tok/s`** (`0/0`) | **`22.92`** (**`45.31 tok/s`** steady, `0/0`) | **`40.62 tok/s`** `B=4` (`0/0`) — **`5.1×–6.7×`** vs `UD-Q4_K_XL` GGUF | [laptop_8gb_nvfp4](benchmarks/sparkle22_nvfp4_live/sparkle22_rtx5070_laptop_8gb_nvfp4_v1160.json) |
| `RTX 4090 24 GB` (`sm_89`, `300 W` cap, **100% Full-VRAM `19.58 GiB`**) | **`231.80 tok/s`** | **`342.14 tok/s`** (`0/0`) | **`493.88`** (**`388.95 tok/s`** steady, `0/0`) | **`578.77 tok/s`** `B=4` (`0/0`, `10,240/10,240` experts + `32K` KV) | [rtx4090_nvfp4](benchmarks/sparkle22_nvfp4_live/sparkle22_rtx4090_nvfp4_v1160.json) |
| `RTX 5090 32 GB` (`sm_120`, `480 W` cap, **100% Full-VRAM**) | **`331.81 tok/s`** | **`514.87 tok/s`** (`0/0`) | **`724.63`** (**`538.90 tok/s`** steady, `0/0`) | Exact **`951.13`** / **`1,476.24`**; DFlash2 **`1,154.83`** / **`1,615.57 tok/s`** (`0/0`) | [rtx5090_nvfp4](benchmarks/sparkle22_nvfp4_live/sparkle22_rtx5090_nvfp4_v1160.json) |
| `RTX PRO 6000 S 96 GB` (`sm_120`, `300 W` cap, **100% Full-VRAM**) | **`270.70 tok/s`** | **`423.61 tok/s`** (`0/0`) | **`542.44 tok/s`** (`0/0`) | Exact **`724.04`** `B=4` / **`1,090.67 tok/s`** `B=8` (`0/0`) | [pro6000_nvfp4](benchmarks/sparkle22_nvfp4_live/sparkle22_nvfp4_pro6000_v100.json), [quant_report](benchmarks/sparkle22_nvfp4_live/sparkle22_nvfp4_quant_report.json) |

<!-- evidence: docs/public/benchmarks/sparkle22_nvfp4_live/sparkle22_nvfp4_quant_report.json#total_gib=43.643 -->
<!-- evidence: docs/public/benchmarks/sparkle22_nvfp4_live/sparkle22_nvfp4_pro6000_v100.json#c2_vs_bf16.top1_match_pct=94.2 -->
<!-- evidence: docs/public/benchmarks/sparkle22_nvfp4_live/sparkle22_nvfp4_pro6000_v100.json#c2_vs_bf16.top5_match_pct=100.0 -->
<!-- evidence: docs/public/benchmarks/sparkle22_nvfp4_live/sparkle22_nvfp4_pro6000_v100.json#nvfp4_dflash2.mean_tok_s=542.44 -->
<!-- evidence: docs/public/benchmarks/sparkle22_nvfp4_live/sparkle22_rtx5070_laptop_8gb_nvfp4_v1160.json#nvfp4_exact_mtp0.b1_mean_tok_s=20.67 -->
<!-- evidence: docs/public/benchmarks/sparkle22_nvfp4_live/sparkle22_rtx5070_laptop_8gb_nvfp4_v1160.json#nvfp4_exact_mtp0.b4_agg_tok_s=40.62 -->
<!-- evidence: docs/public/benchmarks/sparkle22_nvfp4_live/sparkle22_rtx5070_laptop_8gb_nvfp4_v1160.json#nvfp4_dflash2.b1_steady_512_tok_s=45.31 -->
<!-- evidence: docs/public/benchmarks/sparkle22_nvfp4_live/sparkle22_rtx4090_nvfp4_v1160.json#nvfp4_exact_mtp0.b1_mean_tok_s=231.8 -->
<!-- evidence: docs/public/benchmarks/sparkle22_nvfp4_live/sparkle22_rtx4090_nvfp4_v1160.json#nvfp4_mtp3.b1_mean_tok_s=342.14 -->
<!-- evidence: docs/public/benchmarks/sparkle22_nvfp4_live/sparkle22_rtx4090_nvfp4_v1160.json#nvfp4_dflash2.b1_mean_tok_s=493.88 -->
<!-- evidence: docs/public/benchmarks/sparkle22_nvfp4_live/sparkle22_rtx5090_nvfp4_v1160.json#nvfp4_exact_mtp0.b1_mean_tok_s=331.81 -->
<!-- evidence: docs/public/benchmarks/sparkle22_nvfp4_live/sparkle22_rtx5090_nvfp4_v1160.json#nvfp4_mtp3.b1_mean_tok_s=514.87 -->
<!-- evidence: docs/public/benchmarks/sparkle22_nvfp4_live/sparkle22_rtx5090_nvfp4_v1160.json#nvfp4_dflash2.b1_mean_tok_s=724.63 -->
<!-- evidence: docs/public/benchmarks/sparkle22_nvfp4_live/sparkle22_rtx5090_nvfp4_v1160.json#nvfp4_dflash2.batch_invariance.B8.agg_tok_s=1615.57 -->

### 12.2 `v1.16.0` GGUF `ptx_qwen4_gguf_v3` A/B, `h_batch_pinned` DMA Fix, Hopper P0 Fix & Cross-Machine `sm_120` Bit-Identity

Measured on clean `v1.16.0` (`ptx_qwen4_gguf_v3.rs` multi-token `M=2..8` batched `Q8_0_SOA` + `ptx_ent_mtp_v2.rs`, disjoint `h_batch_pinned` DMA offset `1_048_576`, 24 GB host-mapped `blk.40` Main-First `MTP-3`, and Hopper `sm_90` `qwen4_prefill_ab_xbf16_allowed` guard — Lean 4 proved in [sprint2_beat_basalt_strata_safety.lean](../../proofs/sprint2_beat_basalt_strata_safety.lean) & [h200_gguf_prefill_hc_source_safety.lean](../../proofs/h200_gguf_prefill_hc_source_safety.lean)):

| GPU (Power Cap, Quant) | `Exact` `B=1` / `B=4` / `B=8` | `MTP-3` `B=1` / `B=4` (`0-ULP`) | `DFlash2` `B=1` / `B=4` (`0-ULP` parity) | Verified `v1.16.0` Improvement / Honest Caveat | Evidence |
|---|---|---|---|---|---|
| `RTX 5090 32 GB` (`480 W`, `UD-Q4_K_XL` `v3` vs `v2` A/B) | `195.59` / **`504.24`** (`+12.1%` vs `449.87` `v2`) / **`654.91`** (`8/8 0-ULP`) | **`320.84`** (`+5.3%` vs `304.69`) / **`556.31`** (`+16.4%` vs `477.91`, `3/3` & `8/8` `0-ULP`) | **`362.19`** / **`445.23`** / **`511.03`** `B=8` (`3/3` & `8/8` `0-ULP`) | Same-GPU `gguf_v3` A/B gain (`+5.3%`–`+16.4%`); `3/3` SHA-256 (`2c8e50c9d0e5`, `af37e2014129`, `7b040a802107`) **byte-identical to 8 GB Win 11 Laptop!** | [5090_q4_v3](benchmarks/sparkle22_gguf_live/sparkle22_rtx5090_q4_v1160.json), [5090_q4_v2](benchmarks/sparkle22_gguf_live/sparkle22_rtx5090_q4_v2_baseline.json) |
| `RTX 5090 32 GB` (`480 W`, `UD-Q6_K_XL`) | `189.29` / `424.15` (`4/4 0-ULP`) | `299.28` / `504.27` (`3/3` & `4/4` `0-ULP`) | **`344.04`** / **`446.50`** (**`3/3` `0/0` & `4/4 0-ULP`**) | **Closes `63 -> 0` lp diffs** on `UD-Q6_K_XL` `DFlash2` via disjoint `h_batch_pinned` DMA fix! | [5090_q6_v1160](benchmarks/sparkle22_gguf_live/sparkle22_rtx5090_q6_v1160.json) |
| `H200 NVL 141 GB` (`600 W`, `UD-Q4_K_XL` & `Q8_0`, drv `620.70.10`) | `Q4`: `185.73` / `490.60` (`4/4`); `Q8`: `190.79` / `530.24` (`4/4`) | `Q4`: `320.99` / `537.45` (`3/3`, `4/4`); `Q8`: `345.24` / `597.78` (`3/3`, `4/4`) | `Q4`: **`351.37`** (**`3/3 0/0`**); `Q8`: **`382.95`** / **`518.48`** (**`3/3 0/0` & `4/4 0-ULP`**) | **Verifies Hopper P0 fix** (`DFlash2 == Exact` `3/3 0/0` on Q4 & Q8, `Q8 B=4 0/4 -> 4/4`); honest caveat: `H200` `B=8` on `v1.16.0` (drv `620.70.10`) showed `3/8–5/8` diffs (`5090 B=8` is `8/8`) — tracked in [KNOWN_ISSUES.md](../../KNOWN_ISSUES.md). | [h200_q4_v1160](benchmarks/sparkle22_gguf_live/sparkle22_h200_q4_v1160.json), [h200_q8_v1160](benchmarks/sparkle22_gguf_live/sparkle22_h200_q8_v1160.json) |
| `RTX 4090 24 GB` (`300 W` cap, `UD-Q4_K_XL`) & `RTX 3090 24 GB` (`UD-Q4_K_XL`) | `4090`: `138.73` / `296.97` (`4/4`); `3090`: `128.21` / `216.01` (`4/4`) | `4090`: `96.27` / `101.42` (`3/3`, `4/4`); `3090`: **`100.20`** / `115.81` (`3/3`, `4/4`) | `4090`: `80.26` / `136.78` (`3/3`, `4/4`); `3090`: **`111.08`** / **`169.44`** (`3/3`, `4/4`) | Host-mapped `blk.40` lifts 24 GB `MTP-3` residency to `10,109/10,240`; `100% 0-ULP` across all 3 modes (`3090` `MTP-3` `75.62 -> 100.20` `+32.5%`); for maximum 24 GB speed use `NVFP4` Full-VRAM (§12.1). | [4090_q4_v1160](benchmarks/sparkle22_gguf_live/sparkle22_rtx4090_q4_v1160.json), [3090_q4_v1160](benchmarks/sparkle22_gguf_live/sparkle22_rtx3090_q4_v1160.json) |
| `RTX 5070 Laptop 8 GB` (Win 11, `UD-Q4_K_XL` 3-Tier NVMe) | **`8.91`** (`+32.2%` vs `6.74`) / **`15.69`** (`+52.3%` vs `10.30`, `4/4 0-ULP`) | **`9.77`** / **`17.89`** (`3/3 0/0` & `4/4 0-ULP`) | `8.64` / `17.64` (3-Tier NVMe GGUF `DFlash2` `1/3` caveat) | **3/3 byte-identical `sm_120` SHA-256** (`Exact` & `MTP-3`) matching Linux Full-VRAM `RTX 5090`! For fast 8 GB inference (`0/0` on all 3 modes), use `NVFP4` (§12.1). | [laptop_8gb_q4_v1160](benchmarks/sparkle22_gguf_live/sparkle22_rtx5070_laptop_8gb_q4_v1160.json) |

<!-- evidence: docs/public/benchmarks/sparkle22_gguf_live/sparkle22_rtx5090_q4_v1160.json#hive_exact_mtp0.batch_invariance.batches.B4.agg_tok_s=504.24 -->
<!-- evidence: docs/public/benchmarks/sparkle22_gguf_live/sparkle22_rtx5090_q4_v1160.json#hive_spec_mtp3.coherence_b1.mean_tok_s=320.84 -->
<!-- evidence: docs/public/benchmarks/sparkle22_gguf_live/sparkle22_rtx5090_q4_v1160.json#hive_spec_mtp3.batch_invariance.batches.B4.agg_tok_s=556.31 -->
<!-- evidence: docs/public/benchmarks/sparkle22_gguf_live/sparkle22_rtx5090_q4_v1160.json#hive_dflash2.batch_invariance.batches.B8.agg_tok_s=511.03 -->
<!-- evidence: docs/public/benchmarks/sparkle22_gguf_live/sparkle22_rtx5090_q6_v1160.json#hive_dflash2.mtp0_vs_dflash2_parity.total_logprob_diffs=0 -->
<!-- evidence: docs/public/benchmarks/sparkle22_gguf_live/sparkle22_h200_q4_v1160.json#hive_dflash2.mtp0_vs_dflash2_parity.total_logprob_diffs=0 -->
<!-- evidence: docs/public/benchmarks/sparkle22_gguf_live/sparkle22_h200_q8_v1160.json#hive_dflash2.batch_invariance.batches.B4.exact_0ulp_count=4 -->
<!-- evidence: docs/public/benchmarks/sparkle22_gguf_live/sparkle22_rtx3090_q4_v1160.json#hive_spec_mtp3.coherence_b1.mean_tok_s=100.2 -->
<!-- evidence: docs/public/benchmarks/sparkle22_gguf_live/sparkle22_rtx5070_laptop_8gb_q4_v1160.json#hive_exact_mtp0.coherence_b1.mean_tok_s=8.91 -->
<!-- evidence: docs/public/benchmarks/sparkle22_gguf_live/sparkle22_rtx5070_laptop_8gb_q4_v1160.json#hive_spec_mtp3.batch_invariance.batches.B4.agg_tok_s=17.89 -->

*Cross-precision honesty note:* On `UD-Q4_K_XL` GGUF, `8 GB` Windows 11 Laptop (3-Tier NVMe) and `32 GB` Linux Cloud `RTX 5090` (Full-VRAM) produce `3/3` byte-identical `sm_120` SHA-256 outputs. On `NVFP4`, `< 20 GB` Blackwell cards select `W4A8` (`scope=5`) while `>= 20 GB` cards select native `MXF4` (`scope=0`), so `8 GB NVFP4` and `RTX 5090 NVFP4` each maintain strict `0-ULP` determinism within their own tier (`Exact == MTP-3 == DFlash2 == B4`) without claiming cross-tier `W4A8 == MXF4` bit-identity.

Pre-registered threshold files live under [`benchmarks/`](../../benchmarks/).
