# Kvark Cocoon `0.9.0` benchmarks and evidence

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
- The raw probability bit-exactness check (`0/2,029` diffs) ran with speculative decoding turned off (`mtp_depth = 0`), short prompts (`18` to `384` tokens), a dirty dev build, and the unattested dev flag on. A matching speculative-on raw-probability test is pending.
- Overall accuracy matches tuned vLLM within statistical noise (exact McNemar: 192 reasoning problems vs 64 at a time `p = 0.8318`; 400 multiple-choice `p = 1.0000`; 92 function-calling `p = 0.3750` to `0.6875`).
- Function-calling accuracy (`73.91%`) uses declared tool-name normalization, enabled by default in `0.9.0` (pass `--no-normalize-tool-names` for raw `39.13%` output).
- Complete response and reasoning text was checked byte for byte on the 400 multiple-choice, `T=1.0`, speculative vs non-speculative, and cross-GPU tests; saved archives for the 192 reasoning and 92 function-calling suites record parsed answers, final 300 characters, token counts, and pass/fail verdicts rather than full reasoning transcripts.
- On 509 single-turn prompts, the default speculative verification kernel matched non-speculative decode on `509/509` prompts at both 64 and 256 concurrent requests (mean accepted tokens `2.893`), and an 8-round 256-session concurrency check recorded `0/8` text or log-probability differences.

## 2. H200 multi-user serving speed (`Sparkle 2.1` preview, speculative decoding on)

Single run of Cocoon on one H200 (`--max-batch 448`, `5.70 million` FP8 KV tokens, BF16 recurrent state, host-RAM embedding offload) compared against a 3-run median of tuned vLLM and a single run of stock vLLM (both capped at `256` concurrent sessions).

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

Caveats: single runs of Cocoon and stock vLLM vs a 3-run median of tuned vLLM (a 3-run alternating comparison is planned); heavy chat (10 to 12 req/s) used batch cap `448` on Cocoon vs `256` on vLLM; light chat trailed tuned vLLM by `2.4%` at 6 req/s and `5.6%` at 8 req/s (with more 8 req/s requests meeting the latency target: `99.38%` vs `98.8%`). All seven long-context tests finished with zero pauses and zero dropped requests.

## 3. Supported `0.9.0` desktop and workstation GPUs (9-round medians)

Release `0.9.0` covers the four Ampere and Ada configurations below (`RTX 3090 24 GB`, `RTX 4090 24 GB` on `Qwen4` and `Qwen3.8`, and `RTX 6000 Ada 48 GB`): `0` behind results across `503` scored comparisons (`369` ahead, `133` within competitor noise, `1` unresolved). Newer `RTX 50`-series Blackwell cards and additional workstation configurations are outside `0.9.0` scope and tracked in [KNOWN_ISSUES.md](../../KNOWN_ISSUES.md).

Cocoon ran `Qwen4-35B-A3B-NVFP4` entirely on GPU. On 24 GB cards (`RTX 3090` and `RTX 4090`), `vLLM*` required `--cpu-offload-gb 4` to fit its 45.7 GB `W4A16` checkpoint, explaining its `16` to `21 tok/s` single-user decode. When an opponent supports parallel requests (`llama.cpp -np 8`, `FLYX --sessions 8`, `vLLM`, `SGLang`, `HyperQwen`, `Magnitude`), 8-user runs execute in parallel; token latency is reported unscored only when an opponent lacks a concurrency mode. Asterisks (`*`) indicate earlier verified runs on the same Cocoon kernels.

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
| `cocoon-serve` (default full build) | `19.73 MiB` | `17.57 s` |
| `cocoon-serve` (minimal single-user, `--no-default-features`) | `19.17 MiB` | `28.24 s` |
| `llama.cpp` | `97.77 MiB` | `12.22 s` |
| `Ollama` | - | `98.86 s` |

On `H200` (earlier `8.96 MiB` build), cold start to first token measured `17.44 s` vs `111.06 s` for stock `vLLM` (`0.157x`).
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
- Archival earlier models (`Sparkle-1.0-27B`, `Gemma-4-31B-IT` BF16, `Inkling-2-Mini`): [cocoon_sparkle27b_fp8_2k.json](benchmarks/cocoon_sparkle27b_fp8_2k.json), [vllm_sparkle27b_fp8_2k.json](benchmarks/vllm_sparkle27b_fp8_2k.json), [cocoon_gemma4_bf16_2k.json](benchmarks/cocoon_gemma4_bf16_2k.json), [vllm_gemma4_bf16_2k.json](benchmarks/vllm_gemma4_bf16_2k.json), [vllm_gemma4_bi_bf16_2k.json](benchmarks/vllm_gemma4_bi_bf16_2k.json), [cocoon_inkling2_2k.json](benchmarks/cocoon_inkling2_2k.json). On scalar BF16 `Gemma-4-31B-IT` (`8.8` / `35.4 tok/s`), Cocoon trails `vLLM` (`51.4` / `247.6 tok/s` stock; `15.3` / `96.5 tok/s` batch-invariant).
- Full GPU test log (300 passed, 0 failed, 3 ignored): [gpu_test_cycle3_r123_c3.log](logs/gpu_test_cycle3_r123_c3.log).

## 9. Live 6-card `Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF` H2H sweep vs `llama.cpp b13866`

Measured on real single-file [`Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF`](https://huggingface.co/Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF) checkpoints (`UD-Q4_K_XL` `34.10 GiB`, `UD-Q6_K_XL` `48.63 GiB`, `Q8_0` `55.89 GiB`, plus companion `DFlash2-Q8_0.gguf` `412 MiB`) with zero external `config.json` or `tokenizer.json` files across **all 6 NVIDIA GPU classes** (`sm_86`, `sm_89`, `sm_90`, `sm_120`), executed on the identical shared-engine clean Linux release binary (`git_dirty=false`, pending Egzakta CI rebuild for Kvark Cocoon `0.9.0` binaries). Both engines served the exact same `.gguf` file on the exact same physical GPU (`T=0`, `seed=42`, `llama.cpp b13866 CUDA 12.8` with `-ngl 999 -np 4 --jinja`; `MTP-3` via `--spec-type draft-mtp --spec-draft-n-max 3`):

| GPU (arch, power cap) | Quant & Tier | Shared Engine `B=1` `MTP=0` vs `llama.cpp` | `B=1` `MTP-3` vs `llama.cpp` (`0-ULP` parity) | `DFlash2` `B=1` (`0-ULP` parity) | `B=4` / `B=8` agg (`0-ULP`) vs `llama.cpp B=4` (drift) |
|---|---|---|---|---|---|
| `RTX PRO 6000 WS 96 GB` (`sm_120`, `600/600 W`) | `UD-Q4_K_XL` (**Full-VRAM**) | **`218.36`** vs `173.60` (**`+25.8%`**) | **`334.84`** vs `247.71` (**`+35.2%`**, `3/3 0/0`) | **`397.51 tok/s`** (`3/3 0/0`) | **`552.43`** (`597.07` MTP3) / **`738.17`** (`12/12 0-ULP`) vs `410.44` / `430.57` (**`3/4` drift**) |
| `RTX PRO 6000 WS 96 GB` (`sm_120`, `600/600 W`) | `Q8_0` (**Full-VRAM**) | **`212.40`** vs `174.34` (**`+21.8%`**) | **`338.49`** vs `231.02` (**`+46.5%`**, `3/3 0/0`) | **`393.21 tok/s`** (`3/3 0/0`) | **`507.81`** (`572.38` MTP3) / **`676.31`** (`12/12 0-ULP`) vs `388.36` / `381.45` (**`1/4`–`3/4` drift**) |
| `H200 SXM 141 GB` (`sm_90`, `700/700 W`) | `UD-Q4_K_XL` (**Full-VRAM**) | **`210.62`** vs `47.81` (**`4.41×`**) | **`317.58`** vs `185.90` (**`+70.8%`**, `3/3 0/0`) | **`336.30 tok/s`** (`sm_90` caveat) | **`500.23`** / **`640.23`** (`12/12 0-ULP`) vs `51.06` (**`9.80×`**) / `222.87` (**`3/4` drift**) |
| `H200 SXM 141 GB` (`sm_90`, `700/700 W`) | `Q8_0` (**Full-VRAM**) | **`215.05`** vs `167.21` (**`+28.6%`**) | **`363.24`** vs `239.14` (**`+51.9%`**, `3/3 0/0`) | **`376.01 tok/s`** (`sm_90` caveat) | **`531.06`** (`612.84` MTP3) / **`701.74`** (`12/12 0-ULP`) vs `387.83` / `189.95` (**`3.23×`**, `2/4`–`3/4` drift) |
| `RTX 6000 Ada 48 GB` (`sm_89`, `300/300 W`) | `UD-Q4_K_XL` (**Full-VRAM**) | **`158.70`** vs `123.28` (**`+28.7%`**) | **`234.91`** vs `176.42` (**`+33.2%`**, `3/3 0/0`) | **`285.04 tok/s`** (`3/3 0/0`) | **`370.89`** / **`466.50`** (`12/12 0-ULP`) vs `288.38` / `296.61` (**`3/4` drift**) |
| `RTX 6000 Ada 48 GB` (`sm_89`, `300/300 W`) | `Q8_0` (**Full-VRAM**, `0-VRAM` PLE) | **`149.69`** vs `118.57` (**`+26.2%`**) | **`226.01`** vs `161.16` (**`+40.2%`**, `3/3 0/0`) | **`247.42 tok/s`** (`3/3 0/0`) | **`326.26`** (`362.82` MTP3) / **`416.67`** (`12/12 0-ULP`) vs `261.13` / `257.83` (**`3/4` drift**) |
| `RTX 5090 32 GB` (`sm_120`, `575/575 W`) | `UD-Q4_K_XL` (**100% Full-VRAM**) | **`218.21`** vs `191.88` (**`+13.7%`**) | **`334.22`** vs `258.25` (**`+29.4%`**, `3/3 0/0`) | **`404.72 tok/s`** (`3/3 0/0`) | **`536.18`** (`552.45` MTP3) / **`690.47`** (`12/12 0-ULP`) vs `463.62` / `439.31` (**`1/4`–`3/4` drift**) |
| `RTX 5090 32 GB` (`sm_120`, `575/575 W`) | `UD-Q6_K_XL` (**100% Full-VRAM**) | **`213.31`** vs `188.29` (**`+13.3%`**) | **`319.90`** vs `265.64` (**`+20.4%`**, `3/3 0/0`) | **`377.31 tok/s`** (`0` tok diffs, `2/3` lp) | **`511.17`** (`548.94` MTP3) / **`590.55`** (`12/12 0-ULP`) vs `452.39` / `444.26` (**`3/4` drift**) |
| `RTX 4090 24 GB` (`sm_89`, `450/450 W`) | `UD-Q4_K_XL` (`99.2%` VRAM: `10,163/10,240`) | **`152.97`** vs `130.04` (**`+17.6%`**) | **`108.40`** vs **OOM** (`3/3 0/0`, `BI=true`) | **`137.55 tok/s`** (`3/3 0/0`) | `286.99` / **`368.25`** (`12/12 0-ULP`) vs `298.27` (**`2/4` drift**) / **OOM** |
| `RTX 3090 24 GB` (`sm_86`, `350/390 W`) | `UD-Q4_K_XL` (`99.8%` VRAM: `10,219/10,240`) | **`125.88`** vs `110.92` (**`+13.5%`**) | **`75.62`** vs **OOM** (`3/3 0/0`, `BI=true`) | **`95.79 tok/s`** (`3/3 0/0`) | `227.90` / **`269.44`** (`12/12 0-ULP`) vs `231.52` (**`3/4` drift**) / **OOM** |

Honest caveats: on `RTX 4090` and `RTX 3090` (`24 GB`), `llama.cpp b13866` fails to boot (`cudaMalloc failed: out of memory`) under `MTP-3`, whereas Cocoon boots and passes `100% 0-ULP` across `MTP=0`, `MTP-3`, and `DFlash2` (`ExactK1` `MTP=0` is the fastest `24 GB` single-user mode because `MTP-3`/`DFlash2` spill ~310–370 experts to pinned RAM over PCIe); on Hopper `H200 SXM` (`sm_90`), `MTP=0`, `MTP-3` (`3/3 0/0`), and `B=4`/`B=8` are `100% 0-ULP`, while companion `DFlash2` still shows a `sm_90`-specific tie-break drift vs `MTP=0`; on `RTX 5090` `UD-Q6_K_XL`, `DFlash2` has `0/600` token diffs (`3/3` identical text) with `63` minor logprob diffs on 1 of 3 prompts.

Pre-registered threshold files live under [`benchmarks/`](../../benchmarks/).
