# Kvark Cocoon `0.9.0+` accuracy, repeatability, and memory tests

This report covers how closely Kvark Cocoon matches reference PyTorch/Hugging Face and vLLM outputs, how consistently it behaves under live concurrent HTTP traffic, and how much long-context memory it holds on a single H200 GPU.

- Speed and H200 `Sparkle 2.1` comparisons live in [BENCHMARKS.md](BENCHMARKS.md).
- Supported models live in [SUPPORT_MATRIX.md](SUPPORT_MATRIX.md).
- Open caveats and unverified items live in [KNOWN_ISSUES.md](../../KNOWN_ISSUES.md).

Important scope note: the initial `0.9.0` raw probability bit-exactness check (`0/2,029` diffs) ran with speculative decoding off in a dirty dev build; in `v1.2.1` (`git_dirty=false`, `1x H200` / `1x H200 NVL`), raw IEEE-754 `logprob` `0-ULP` parity with built-in `MTP=3` ON is verified across `T = 0` (`509/509`, `0/16,288` bit diffs), `T = 1.0, seed = 42, 600 tok > 512` (`0/9,600` bit diffs), cold/warm prefix cache (`0/2,048` bit diffs), and live preemption (`0/2,048` bit diffs) in [h200_phase_b_spec_t1_preempt_cache_0ulp_c3.json](benchmarks/h200_phase_b_spec_t1_preempt_cache_0ulp_c3.json), promoting `qwen4` built-in `MTP 1..=3` in `NumericProfile::is_batch_invariant()` (external drafters `dflash2`/`solospec`/`dspark_mxfp4` remain fail-closed).

## 1. Reference accuracy checks

### Layer-by-layer match (`Qwen4-35B-A3B-FP8`, 200 prompts x 40 layers)

Compared against Hugging Face `transformers` mirroring Cocoon's FP8 KV cache and 8-bit mixture-of-experts quantization with teacher-forced layer inputs ([qwen4_f1b_quant_mirrored_200_c3.json](fidelity/qwen4_f1b_quant_mirrored_200_c3.json)).

| Metric | Target threshold | Measured | Note |
|---|---:|---:|---|
| Mean layer output cosine (40 layers x 200 prompts) | `>= 0.99995` | `0.999930` | `31/40` layers slightly below FP32 per-layer bound (uses BF16 dense/recurrent layers) |
| Worst single-layer cosine | `>= 0.9995` | `0.994154` | `3.5x` tighter than unmirrored comparison (`0.979893`) |
| Expert routing Top-8 match (excluding near-ties `<= 2%`) | `>= 99.7%` | `99.888%` (worst `99.487%`) | `37/40` layers meet threshold |
| Sparse-attention Top-512 block match (15 real 8K docs) | `>= 99.5%` | `99.895%` (worst `99.830%`) | All `10/10` sparse-attention layers meet threshold |
<!-- evidence: docs/public/fidelity/qwen4_f1b_quant_mirrored_200_c3.json#global_cos_mean=0.99993 -->
<!-- evidence: docs/public/fidelity/qwen4_f1b_quant_mirrored_200_c3.json#worst_layer_cos_min=0.994154 -->
<!-- evidence: docs/public/fidelity/qwen4_f1b_quant_mirrored_200_c3.json#moe_mean_match_excl_nearties_pct=99.888 -->
<!-- evidence: docs/public/fidelity/qwen4_f1b_quant_mirrored_200_c3.json#qsa_mean_match_excl_ties_pct=99.895 -->
<!-- evidence: docs/public/fidelity/qwen4_f1b_quant_mirrored_200_c3.json#failing_layers_count=31 -->

### Noise-floor accuracy (`1,000` multilingual prompts vs FP32 reference)

Artifact: [qwen4_f2_noise_floor_1000_c3.json](fidelity/qwen4_f2_noise_floor_1000_c3.json) (2,000-resample bootstrap 95% confidence intervals).

| System (vs dequantized FP32 reference, `N = 1,000`) | Top-1 exact | Ref Top-1 in Top-5 | Mean cosine | Mean KL | Relative to `HF BF16` |
|---|---:|---:|---:|---:|---|
| `HF transformers` `BF16` baseline | `96.60%` | `99.90%` | `0.944670` | `0.066055` | Reference noise floor |
| Kvark Cocoon (earlier run) | `95.80%` | `99.90%` | `0.942049` | `0.086300` | Top-1 deficit `+0.80 pp` (`<= 1.0`); KL ratio `1.3065x`; cosine deficit `+0.002621` |
| `vLLM` stock `FP8` (Cocoon vs vLLM: `96.60%`) | `96.50%` | - | - | - | Same checkpoint |
<!-- evidence: docs/public/fidelity/qwen4_f2_noise_floor_1000_c3.json#hf_bf16_vs_hf_fp32.top1_pct=96.6 -->
<!-- evidence: docs/public/fidelity/qwen4_f2_noise_floor_1000_c3.json#cocoon_attested_vs_hf_fp32.top1_pct=95.8 -->
<!-- evidence: docs/public/fidelity/qwen4_f2_noise_floor_1000_c3.json#gate_f2_relative_to_hf_bf16.top1_deficit_pp=0.8 -->
<!-- evidence: docs/public/fidelity/qwen4_f2_noise_floor_1000_c3.json#gate_f2_relative_to_hf_bf16.kl_ratio=1.3065 -->
<!-- evidence: docs/public/fidelity/qwen4_f2_noise_floor_1000_c3.json#gate_f2_relative_to_hf_bf16.cos_deficit=0.002621 -->

A later 32-token-chunk build ([qwen4_b32_f2_noise_floor_1000_c3.json](fidelity/qwen4_b32_f2_noise_floor_1000_c3.json)) improved to Top-1 `96.3%` (`+0.30 pp` deficit), cosine `0.945708` (`-0.001038` deficit), and KL `0.063178` (`0.9564x` `HF BF16`).
<!-- evidence: docs/public/fidelity/qwen4_b32_f2_noise_floor_1000_c3.json#cocoon_attested_vs_hf_fp32.top1_pct=96.3 -->
<!-- evidence: docs/public/fidelity/qwen4_b32_f2_noise_floor_1000_c3.json#gate_f2_relative_to_hf_bf16.top1_deficit_pp=0.3 -->
<!-- evidence: docs/public/fidelity/qwen4_b32_f2_noise_floor_1000_c3.json#gate_f2_relative_to_hf_bf16.kl_ratio=0.9564 -->
<!-- evidence: docs/public/fidelity/qwen4_b32_f2_noise_floor_1000_c3.json#gate_f2_relative_to_hf_bf16.cos_deficit=-0.001038 -->

### Real long documents (`8K`, `32K`, and `128K` tokens)

Thirty real documents per bucket, checking `7,680` token positions per bucket ([qwen4_f3_real_docs_8k_128k_c3.json](fidelity/qwen4_f3_real_docs_8k_128k_c3.json)).

| Document length | Docs / positions | Distinct ref Top-1 | `vLLM FP8` vs `vLLM BF16` | Cocoon vs `vLLM BF16` | Cocoon vs `vLLM FP8` | Deficit vs ref spread (`<= 1.0 pp`) |
|---|---:|---:|---:|---:|---:|---:|
| `8K` (`8,192` tokens) | `30` / `7,680` | `2,209` / `2,219` | `97.513%` | `97.370%` | `97.669%` | `+0.143 pp` |
| `32K` (`32,768` tokens) | `30` / `7,680` | `2,403` / `2,417` | `97.591%` | `97.630%` | `97.695%` | `-0.039 pp` |
| `128K` (`131,072` tokens) | `30` / `7,680` | `2,524` / `2,520` | `97.487%` | `97.513%` | `97.539%` | `-0.026 pp` |
<!-- evidence: docs/public/fidelity/qwen4_f3_real_docs_8k_128k_c3.json#buckets.8192.top1_deficit_pp_vs_reference_spread=0.143 -->
<!-- evidence: docs/public/fidelity/qwen4_f3_real_docs_8k_128k_c3.json#buckets.32768.top1_deficit_pp_vs_reference_spread=-0.039 -->
<!-- evidence: docs/public/fidelity/qwen4_f3_real_docs_8k_128k_c3.json#buckets.131072.top1_deficit_pp_vs_reference_spread=-0.026 -->

### Long-context needle retrieval (`32K` and `128K` tokens)

Artifact: [qwen4_f4_needles_32k_128k_c3.json](fidelity/qwen4_f4_needles_32k_128k_c3.json).

| Context length | Needles (`N`) | Cocoon accuracy | `vLLM` stock `FP8` accuracy | Deficit vs `vLLM` (`<= 3.0 pp`) | Cocoon mean prefill | Cocoon decode speed |
|---|---:|---:|---:|---:|---:|---:|
| `32K` (`32,768` tokens) | `200` | `195/200` (`97.50%`) | `185/200` (`92.50%`) | `-5.00 pp` (ahead of vLLM) | `671.72 ms` | `244.75 tok/s` |
| `128K` (`131,072` tokens) | `200` | `184/200` (`92.00%`) | `177/200` (`88.50%`) | `-3.50 pp` (ahead of vLLM) | `3,278.91 ms` | `213.61 tok/s` |
<!-- evidence: docs/public/fidelity/qwen4_f4_needles_32k_128k_c3.json#buckets.32768.accuracy_deficit_pp_vs_vllm=-5.0 -->
<!-- evidence: docs/public/fidelity/qwen4_f4_needles_32k_128k_c3.json#buckets.131072.accuracy_deficit_pp_vs_vllm=-3.5 -->

### Public tasks (`3,642` items across 8 datasets)

On `Qwen3.8-27B-FP8` ([qwen38_f5c_public_tasks_h200_c3.json](fidelity/qwen38_f5c_public_tasks_h200_c3.json)), Kvark Cocoon scored `88.248%` vs `87.836%` and `88.221%` on stock `vLLM` (parity: `+0.027 pp`, 95% CI `[-0.349, +0.408]`). Repeat runs ([qwen38_f5c_repeat_determinism_h200_c3.json](fidelity/qwen38_f5c_repeat_determinism_h200_c3.json), [qwen4_f5c_repeat_determinism_h200_c3.json](fidelity/qwen4_f5c_repeat_determinism_h200_c3.json)) showed `0/3,642` grade flips and `0` output hash flips on Cocoon, vs `40` grade / `985` hash flips (`Qwen3.8`) and `144` / `1,505` flips (`Qwen4`) on stock `vLLM`. Note: the QA harness accepts partial F1 overlap (`>= 0.5`) and substring matching; see [KNOWN_ISSUES.md](../../KNOWN_ISSUES.md).
<!-- evidence: docs/public/fidelity/qwen38_f5c_repeat_determinism_h200_c3.json#cocoon_run1_vs_run2.correct_flips=0 -->
<!-- evidence: docs/public/fidelity/qwen38_f5c_repeat_determinism_h200_c3.json#cocoon_run1_vs_run2.output_sha256_flips=0 -->
<!-- evidence: docs/public/fidelity/qwen38_f5c_repeat_determinism_h200_c3.json#vllm_run1_vs_run2.correct_flips=40 -->
<!-- evidence: docs/public/fidelity/qwen38_f5c_repeat_determinism_h200_c3.json#vllm_run1_vs_run2.output_sha256_flips=985 -->

An earlier synthetic 2,600-item archive (`sparkle2_f5_tasks_2600_v3.json` (archived superseded lab artifact)) stays on disk untouched (`48.692%` vs `vLLM` `50.462%`, heavy code truncation at `max_tokens=192`) and is not used for claims.

### Earlier 500-prompt model fidelity checks

| Model | Reference backend | Tokenizer exact | Logits compared | Top-1 exact | Ref Top-1 in Top-5 | Mean cosine | Mean KL div | Artifact |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `Kvark-Sparkle-1.5-FP8` (`Qwen3.8-27B`) | `HF transformers 5.24.1` (BF16) | `500/500` | `124.16M` | `99.0%` (`495/500`) | `100.0%` | `0.999505` | `0.001013` | [sparkle15_500.json](fidelity/sparkle15_500.json) |
| `Inkling-2-Mini` (`NVFP4+MXFP8`) | `HF transformers 5.24.1` (ModelOpt) | `500/500` | `100.03M` | `98.4%` (`492/500`) | `100.0%` | `0.999040` | `0.005319` | [inkling2_500.json](fidelity/inkling2_500.json) |
| `Gemma-4-31B-IT` (Cocoon BF16) | `HF transformers 5.24.1` (`float32 eager`) | `500/500` | `131.07M` | `97.8%` (`489/500`) | `100.0%` | `0.998594` | `0.013690` | [gemma4_bf16_vs_hf_f32_500.json](fidelity/gemma4_bf16_vs_hf_f32_500.json) |
| Baseline: `HF` default `bf16 SDPA` (`Gemma-4-31B-IT`) | Same `float32 eager` reference | `500/500` | `131.07M` | `90.0%` (`450/500`) | `98.8%` | `0.988585` | `0.111637` | [gemma4_hf_bf16_sdpa_vs_f32_500.json](fidelity/gemma4_hf_bf16_sdpa_vs_f32_500.json) |

## 2. Live HTTP repeatability, restart, and cross-GPU replay

### Open-loop HTTP invariance (`10,505` pairs, median 256 generated tokens)

Artifact: [qwen4_i1_http_openloop_10k_c3.json](capacity/qwen4_i1_http_openloop_10k_c3.json). Executed live against the continuous-batching HTTP server (`Qwen4-35B-A3B-FP8`).

| Condition tested | Pairs (`N`) | Mismatches | 95% failure UB (`3/N`) |
|---|---:|---:|---:|
| Batch size mix (1 to 64 active users) | `3,881` | `0` | `<= 0.000773` |
| Staggered mid-decode arrivals | `1,312` | `0` | `<= 0.002287` |
| Mixed prefill chunk waves | `1,312` | `0` | `<= 0.002287` |
| Prompt cache (cold, warm, partial, post-reset) | `1,024` | `0` | `<= 0.002930` |
| Sampled decoding (`T=0.8`, fixed seeds) | `1,024` | `0` | `<= 0.002930` |
| Thinking mode on vs off | `640` | `0` | `<= 0.004687` |
| Mid-stream cancellations and slot reuse | `640` | `0` | `<= 0.004687` |
| Warm multi-turn vs cold server | `512` | `0` | `<= 0.005859` |
| Speculative depth 1 vs depth 0 | `128` | `0` | `<= 0.023438` |
| Total across all 9 conditions | `10,505` | `0` | `<= 0.000286` |
<!-- evidence: docs/public/capacity/qwen4_i1_http_openloop_10k_c3.json#total_pairs=10505 -->
<!-- evidence: docs/public/capacity/qwen4_i1_http_openloop_10k_c3.json#total_mismatches=0 -->
<!-- evidence: docs/public/capacity/qwen4_i1_http_openloop_10k_c3.json#generated_tokens_p50=256 -->

### Process restart, second GPU, and offline replay

- Restart and second GPU ([qwen4_i2_restart_second_gpu_1k_c3.json](capacity/qwen4_i2_restart_second_gpu_1k_c3.json)): `0 / 1,000` mismatches after full server restart, and `0 / 1,000` mismatches between two physical H200 GPUs.
<!-- evidence: docs/public/capacity/qwen4_i2_restart_second_gpu_1k_c3.json#restart_mismatches=0 -->
<!-- evidence: docs/public/capacity/qwen4_i2_restart_second_gpu_1k_c3.json#second_gpu_mismatches=0 -->
- Cross-GPU audit-log replay ([e3_cross_gpu_ledger_replay_c3.json](logs/e3_cross_gpu_ledger_replay_c3.json)): offline verify (`exit 0`), replay on second H200 (`exit 0`), key shred (`exit 0`), and post-shred verify (`exit 0`). Treat ledger/replay as an experimental preview until re-verified on GPU with the `0.9.0` streaming, seed, logprob, and fingerprint fixes.
<!-- evidence: docs/public/logs/e3_cross_gpu_ledger_replay_c3.json#verify_before_exit=0 -->
<!-- evidence: docs/public/logs/e3_cross_gpu_ledger_replay_c3.json#replay_exit=0 -->
<!-- evidence: docs/public/logs/e3_cross_gpu_ledger_replay_c3.json#shred_exit=0 -->
<!-- evidence: docs/public/logs/e3_cross_gpu_ledger_replay_c3.json#verify_after_shred_exit=0 -->
- Earlier 8-session HTTP repeatability checks: `Sparkle-1.0-27B` Cocoon `8/8` / `8/8` ([hive](benchmarks/cocoon_sparkle27b_fp8_invariance.json)) vs stock `vLLM` `2/8` / `0/8` ([vllm](benchmarks/vllm_sparkle27b_fp8_invariance.json)) and `llama.cpp` `5/8` / `0/8` ([llama.cpp](benchmarks/llamacpp_sparkle27b_q8_invariance.json)); `Gemma-4-31B-IT` Cocoon `8/8` / `8/8` ([hive](benchmarks/cocoon_gemma4_bf16_invariance.json)) vs stock `vLLM` `7/8` / `0/8` ([vllm](benchmarks/vllm_gemma4_bf16_invariance.json)) and `VLLM_BATCH_INVARIANT=1` `8/8` / `8/8` at `2.57-3.36x` slowdown ([vllm BI](benchmarks/vllm_gemma4_bi_invariance.json)); `Inkling-2-Mini` Cocoon `8/8` / `8/8` ([hive](benchmarks/cocoon_inkling2_invariance.json)).

## 3. Long-context memory and prompt caching (archive)

Earlier dense BF16-KV memory stress runs (Dec 7):

| Workload | Succeeded | Mean prompt | Peak KV tokens | Total VRAM | Wall / decode window | Aggregate decode | Artifact |
|---|---:|---:|---:|---|---:|---|---|
| `64 x 32K` unique sessions | `64 / 64` | `32,408.8` | `2,077,888` | `80.566 GiB` | `800.5 s` / `15.75 s` | `260.09 tok/s` | [sparkle2_64x32k.json](capacity/sparkle2_64x32k.json) |
| `16 x 128K` unique sessions | `16 / 16` | `129,816.6` | `2,077,696` | `76.979 GiB` | `931.8 s` / `8.61 s` | `59.44 tok/s` | [sparkle2_16x128k.json](capacity/sparkle2_16x128k.json) |
| `32 x 128K` unique sessions | `32 / 32` | `129,819.2` | `4,155,264` | `118.140 GiB` | `1,870.9 s` / `16.86 s` | `60.73 tok/s` | [sparkle2_32x128k.json](capacity/sparkle2_32x128k.json) |

Prompt cache reuse test ([sparkle2_prefix_cache.json](capacity/sparkle2_prefix_cache.json)): a `10,291`-token shared prompt (`160` KV blocks plus `63.09 MiB` recurrent state snapshot) cut median time to first token across `16` follow-ups from `3,170.27 ms` to `96.81 ms` (`32.75x`, exact output match), and `POST /reset_prefix_cache` freed all `160` blocks live.

<details>
<summary>Build and provenance identifiers</summary>

- Primary `Qwen4-35B-A3B-FP8` H200 verification build: `cycle3-r3` (`f37380748784`, `dirty=false`, `engine_build_id=404cb3bdff6f`, `numeric_profile_sha256=53769abe725c`, `weights_manifest_sha256=1205c97c9eae`, `qsa_bf16_b4_k512`, `gdn_state_dtype=bf16`).
- Evidence files use unsigned `cocoon-evidence/3` with provisional verdicts pending formal release signing (`benchmarks/gate_verdicts.toml`).
- Superseded `64 x 32K` service archive: `sparkle2_capacity_64x32k_v3.json` (archived superseded lab artifact) (`wall = 42.757 s`, concurrent decode `259.89 tok/s`).

</details>
