# Kvark Cocoon model and GPU support matrix

_Generated from committed evidence files under `docs/public/conformance/` and `docs/public/benchmarks/` by `scripts/generate_support_matrix.py`. Do not hand-edit._

## Status definitions
- **Certified**: Every speed, accuracy, and repeatability check passed on a clean release build.
- **Runs**: Conformance JSON committed on that GPU family: loads cleanly, tokenizer parity `100%`, fidelity measured on `>= 200` prompts, `>= 500` repeatability pairs with `0` mismatches; no speed claim.
- **Benchmarked**: Benchmark or logit-repeatability evidence exists on this GPU family; full conformance suite has only run on Hopper so far.
- **Attempted-failed**: Conformance or bring-up record exists with a recorded failure.
- **Planned**: Target model queued for future conformance runs.
- **Not attempted**: No committed evidence JSON for this `(model, GPU family)` cell yet.

## Model and GPU family overview

| Model | Hopper (`sm_90`) | Blackwell (`sm_120`) | DGX Spark (`sm_121`) | Ada (`sm_89`) | Ampere (`sm_86`) |
|---|---|---|---|---|---|
| `Qwen4-35B-A3B` | **Runs** | **Benchmarked** | **Benchmarked** | **Benchmarked** | **Benchmarked** |
| `Qwen3.8-27B` | **Runs** | **Benchmarked** | **Not attempted** | **Benchmarked** | **Benchmarked** |
| `Qwen3.8-Flash-Next` | **Runs** | **Not attempted** | **Not attempted** | **Not attempted** | **Not attempted** |
| `Gemma-4-31B-IT` | **Runs** | **Not attempted** | **Not attempted** | **Not attempted** | **Not attempted** |
| `Inkling-2-Mini` | **Runs** | **Not attempted** | **Not attempted** | **Not attempted** | **Not attempted** |
| `DeepSeek-V4.1-Flash` | **Runs** | **Not attempted** | **Not attempted** | **Not attempted** | **Not attempted** |
| `Kvark-Sparkle-1.0-27B` | **Runs** | **Benchmarked** | **Not attempted** | **Benchmarked** | **Benchmarked** |
| `Kvark-Sparkle-1.1-27B` | **Not attempted** | **Benchmarked** | **Not attempted** | **Benchmarked** | **Not attempted** |
| `Kvark-Sparkle-2.1-35B-A3B` | **Benchmarked** | **Benchmarked** | **Not attempted** | **Not attempted** | **Not attempted** |

## Detailed evidence by model and GPU family

| Model | GPU Family | State | Conformance JSON | Benchmark Evidence |
|---|---|---|---|---|
| `Qwen4-35B-A3B` | Hopper (H200 / H100, sm_90) | **Runs** | [`docs/public/conformance/qwen4_35b_a3b_fp8_h200_c3.json`](../../docs/public/conformance/qwen4_35b_a3b_fp8_h200_c3.json) | [`h2h_qwen4_base_fp8_h200_bands2_c3.json`](../../docs/public/benchmarks/h2h_qwen4_base_fp8_h200_bands2_c3.json), [`h2h_qwen4_base_fp8_h200_c3.json`](../../docs/public/benchmarks/h2h_qwen4_base_fp8_h200_c3.json), [`h2h_qwen4_base_fp8_sglang_h200_bands2_c3.json`](../../docs/public/benchmarks/h2h_qwen4_base_fp8_sglang_h200_bands2_c3.json) (+1 more) |
| `Qwen4-35B-A3B` | Blackwell (RTX 5090 / PRO 6000 / 5070 / 5060 Ti, sm_120) | **Benchmarked** | none | [`c2_laptop_rtx5070_8gb_r93_bands2_c3.json`](../../docs/public/benchmarks/c2_laptop_rtx5070_8gb_r93_bands2_c3.json), [`c2_laptop_rtx5070_8gb_vs_basalt_bands2_c3.json`](../../docs/public/benchmarks/c2_laptop_rtx5070_8gb_vs_basalt_bands2_c3.json), [`c2_laptop_rtx5070_h2h_c3.json`](../../docs/public/benchmarks/c2_laptop_rtx5070_h2h_c3.json) (+21 more) |
| `Qwen4-35B-A3B` | Blackwell Unified (DGX Spark GB10, sm_121) | **Benchmarked** | none | [`bench_s1_dgx_spark_qwen4_best_vs_vllm_bands2_c3.json`](../../docs/public/benchmarks/bench_s1_dgx_spark_qwen4_best_vs_vllm_bands2_c3.json), [`bench_s1_dgx_spark_qwen4_off_vs_vllm_bands2_c3.json`](../../docs/public/benchmarks/bench_s1_dgx_spark_qwen4_off_vs_vllm_bands2_c3.json) |
| `Qwen4-35B-A3B` | Ada Lovelace (RTX 4090 / RTX 6000 Ada, sm_89) | **Benchmarked** | none | [`h2h_rtx4090_qwen4_q4_rented_c3.json`](../../docs/public/benchmarks/h2h_rtx4090_qwen4_q4_rented_c3.json), [`h2h_rtx4090_qwen4_ruling3_llama_best_r103_c3.json`](../../docs/public/benchmarks/h2h_rtx4090_qwen4_ruling3_llama_best_r103_c3.json), [`h2h_rtx4090_qwen4_ruling3_llama_strata_r102_c3.json`](../../docs/public/benchmarks/h2h_rtx4090_qwen4_ruling3_llama_strata_r102_c3.json) (+20 more) |
| `Qwen4-35B-A3B` | Ampere (RTX 3090, sm_86) | **Benchmarked** | none | [`h2h_rtx3090_qwen4_q4_rented_c3.json`](../../docs/public/benchmarks/h2h_rtx3090_qwen4_q4_rented_c3.json), [`h2h_rtx3090_qwen4_r103_llama_flyx_c3.json`](../../docs/public/benchmarks/h2h_rtx3090_qwen4_r103_llama_flyx_c3.json), [`h2h_rtx3090_qwen4_r103_mag_strata_c3.json`](../../docs/public/benchmarks/h2h_rtx3090_qwen4_r103_mag_strata_c3.json) (+16 more) |
| `Qwen3.8-27B` | Hopper (H200 / H100, sm_90) | **Runs** | [`docs/public/conformance/qwen38_27b_fp8_h200_c3.json`](../../docs/public/conformance/qwen38_27b_fp8_h200_c3.json) | [`h2h_qwen38_27b_fp8_h200_bands2_c3.json`](../../docs/public/benchmarks/h2h_qwen38_27b_fp8_h200_bands2_c3.json), [`h2h_qwen38_27b_fp8_h200_c3.json`](../../docs/public/benchmarks/h2h_qwen38_27b_fp8_h200_c3.json), [`h2h_qwen38_27b_fp8_sglang_h200_bands2_c3.json`](../../docs/public/benchmarks/h2h_qwen38_27b_fp8_sglang_h200_bands2_c3.json) |
| `Qwen3.8-27B` | Blackwell (RTX 5090 / PRO 6000 / 5070 / 5060 Ti, sm_120) | **Benchmarked** | none | [`h2h_pro6000_qwen38_rented_c3.json`](../../docs/public/benchmarks/h2h_pro6000_qwen38_rented_c3.json), [`h2h_pro6000_qwen38_vllm_sglang_a11_c3.json`](../../docs/public/benchmarks/h2h_pro6000_qwen38_vllm_sglang_a11_c3.json), [`h2h_pro6000_qwen38_vs_ninfer6000_fork_a11_c3.json`](../../docs/public/benchmarks/h2h_pro6000_qwen38_vs_ninfer6000_fork_a11_c3.json) (+15 more) |
| `Qwen3.8-27B` | Ada Lovelace (RTX 4090 / RTX 6000 Ada, sm_89) | **Benchmarked** | none | [`h2h_rtx4090_qwen38_q4_rented_c3.json`](../../docs/public/benchmarks/h2h_rtx4090_qwen38_q4_rented_c3.json), [`h2h_rtx4090_qwen38_vllm_sglang_a11_c3.json`](../../docs/public/benchmarks/h2h_rtx4090_qwen38_vllm_sglang_a11_c3.json), [`h2h_rtx4090_qwen38_vs_magnitude_a11_c3.json`](../../docs/public/benchmarks/h2h_rtx4090_qwen38_vs_magnitude_a11_c3.json) (+9 more) |
| `Qwen3.8-27B` | Ampere (RTX 3090, sm_86) | **Benchmarked** | none | [`h2h_rtx3090_qwen38_q4_rented_c3.json`](../../docs/public/benchmarks/h2h_rtx3090_qwen38_q4_rented_c3.json), [`h2h_rtx3090_qwen38_vllm_sglang_a11_c3.json`](../../docs/public/benchmarks/h2h_rtx3090_qwen38_vllm_sglang_a11_c3.json), [`h2h_rtx3090_qwen38_vs_ninfer3090_fork_a11_c3.json`](../../docs/public/benchmarks/h2h_rtx3090_qwen38_vs_ninfer3090_fork_a11_c3.json) (+1 more) |
| `Qwen3.8-Flash-Next` | Hopper (H200 / H100, sm_90) | **Runs** | [`docs/public/conformance/qwen38_flash_next_h200_c3.json`](../../docs/public/conformance/qwen38_flash_next_h200_c3.json) | none |
| `Gemma-4-31B-IT` | Hopper (H200 / H100, sm_90) | **Runs** | [`docs/public/conformance/gemma_4_31b_it_h200_c3.json`](../../docs/public/conformance/gemma_4_31b_it_h200_c3.json) | [`h2h_gemma4_31b_it_h200_bands2_c3.json`](../../docs/public/benchmarks/h2h_gemma4_31b_it_h200_bands2_c3.json), [`h2h_gemma4_31b_it_h200_c3.json`](../../docs/public/benchmarks/h2h_gemma4_31b_it_h200_c3.json) |
| `Inkling-2-Mini` | Hopper (H200 / H100, sm_90) | **Runs** | [`docs/public/conformance/inkling_2_mini_h200_c3.json`](../../docs/public/conformance/inkling_2_mini_h200_c3.json) | [`h2h_inkling2_mini_h200_bands2_c3.json`](../../docs/public/benchmarks/h2h_inkling2_mini_h200_bands2_c3.json), [`h2h_inkling2_mini_h200_c3.json`](../../docs/public/benchmarks/h2h_inkling2_mini_h200_c3.json), [`h2h_inkling2_mini_sglang_h200_bands2_c3.json`](../../docs/public/benchmarks/h2h_inkling2_mini_sglang_h200_bands2_c3.json) |
| `DeepSeek-V4.1-Flash` | Hopper (H200 / H100, sm_90) | **Runs** | [`docs/public/conformance/deepseek_v41_flash_h200_c3.json`](../../docs/public/conformance/deepseek_v41_flash_h200_c3.json) | none |
| `Kvark-Sparkle-1.0-27B` | Hopper (H200 / H100, sm_90) | **Runs** | [`docs/public/conformance/kvark_sparkle_1_0_27b_fp8_h200_c3.json`](../../docs/public/conformance/kvark_sparkle_1_0_27b_fp8_h200_c3.json) | none |
| `Kvark-Sparkle-1.0-27B` | Blackwell (RTX 5090 / PRO 6000 / 5070 / 5060 Ti, sm_120) | **Benchmarked** | none | [`h2h_pro6000_sparkle10_27b_rented_c3.json`](../../docs/public/benchmarks/h2h_pro6000_sparkle10_27b_rented_c3.json), [`h2h_rtx5090_sparkle10_27b_rented_c3.json`](../../docs/public/benchmarks/h2h_rtx5090_sparkle10_27b_rented_c3.json), [`invariance_logits_sm120_pro6000_sparkle10_27b_r98_c3.json`](../../docs/public/benchmarks/invariance_logits_sm120_pro6000_sparkle10_27b_r98_c3.json) (+1 more) |
| `Kvark-Sparkle-1.0-27B` | Ada Lovelace (RTX 4090 / RTX 6000 Ada, sm_89) | **Benchmarked** | none | [`h2h_rtx4090_sparkle10_27b_rented_c3.json`](../../docs/public/benchmarks/h2h_rtx4090_sparkle10_27b_rented_c3.json), [`invariance_logits_sm89_rtx4090_sparkle10_27b_r95_c3.json`](../../docs/public/benchmarks/invariance_logits_sm89_rtx4090_sparkle10_27b_r95_c3.json) |
| `Kvark-Sparkle-1.0-27B` | Ampere (RTX 3090, sm_86) | **Benchmarked** | none | [`h2h_rtx3090_sparkle10_27b_rented_c3.json`](../../docs/public/benchmarks/h2h_rtx3090_sparkle10_27b_rented_c3.json), [`invariance_logits_sm86_rtx3090_sparkle10_27b_r94_c3.json`](../../docs/public/benchmarks/invariance_logits_sm86_rtx3090_sparkle10_27b_r94_c3.json) |
| `Kvark-Sparkle-1.1-27B` | Blackwell (RTX 5090 / PRO 6000 / 5070 / 5060 Ti, sm_120) | **Benchmarked** | none | [`h2h_pro6000_sparkle11_27b_rented_c3.json`](../../docs/public/benchmarks/h2h_pro6000_sparkle11_27b_rented_c3.json), [`invariance_logits_sm120_pro6000_sparkle11_r99_c3.json`](../../docs/public/benchmarks/invariance_logits_sm120_pro6000_sparkle11_r99_c3.json) |
| `Kvark-Sparkle-1.1-27B` | Ada Lovelace (RTX 4090 / RTX 6000 Ada, sm_89) | **Benchmarked** | none | [`h2h_rtx6000_ada_sparkle11_27b_rented_c3.json`](../../docs/public/benchmarks/h2h_rtx6000_ada_sparkle11_27b_rented_c3.json), [`invariance_logits_sm89_rtx6000ada_sparkle11_r99_c3.json`](../../docs/public/benchmarks/invariance_logits_sm89_rtx6000ada_sparkle11_r99_c3.json) |
| `Kvark-Sparkle-2.1-35B-A3B` | Hopper (H200 / H100, sm_90) | **Benchmarked** | none | [`h2h_h100_nvl_sparkle21_fp8_bands2_c3.json`](../../docs/public/benchmarks/h2h_h100_nvl_sparkle21_fp8_bands2_c3.json) |
| `Kvark-Sparkle-2.1-35B-A3B` | Blackwell (RTX 5090 / PRO 6000 / 5070 / 5060 Ti, sm_120) | **Benchmarked** | none | [`h2h_pro6000_sparkle21_35b_rented_c3.json`](../../docs/public/benchmarks/h2h_pro6000_sparkle21_35b_rented_c3.json), [`invariance_logits_sm120_pro6000_sparkle21_r99_c3.json`](../../docs/public/benchmarks/invariance_logits_sm120_pro6000_sparkle21_r99_c3.json) |

## Conformance runs

| Model | GPU Family | Tier | Tokenizer Parity | Fidelity (`>=200` prompts) | Repeatability (`mismatches/pairs`) | Evidence |
|---|---|---|---|---|---|---|
| `DeepSeek-V4.1-Flash` | NVIDIA H200 NVL | **Runs** | `100.000%` (185/185) | top1=`100.000%`, cos=`0.995` (n=200) | `0/559` | [`docs/public/conformance/deepseek_v41_flash_h200_c3.json`](../../docs/public/conformance/deepseek_v41_flash_h200_c3.json) |
| `Gemma-4-31B-IT` | NVIDIA H200 NVL | **Runs** | `100.000%` (185/185) | top1=`100.000%`, cos=`1.000` (n=200) | `0/559` | [`docs/public/conformance/gemma_4_31b_it_h200_c3.json`](../../docs/public/conformance/gemma_4_31b_it_h200_c3.json) |
| `Inkling-2-Mini` | NVIDIA H200 NVL | **Runs** | `100.000%` (185/185) | top1=`94.000%`, cos=`0.998` (n=200) | `0/559` | [`docs/public/conformance/inkling_2_mini_h200_c3.json`](../../docs/public/conformance/inkling_2_mini_h200_c3.json) |
| `Kvark-Sparkle-1.0-27B-FP8` | NVIDIA H200 NVL | **Runs** | `100.000%` (185/185) | top1=`100.000%`, cos=`0.989` (n=200) | `0/559` | [`docs/public/conformance/kvark_sparkle_1_0_27b_fp8_h200_c3.json`](../../docs/public/conformance/kvark_sparkle_1_0_27b_fp8_h200_c3.json) |
| `Qwen3.8-27B-FP8` | NVIDIA H200 NVL | **Runs** | `100.000%` (185/185) | top1=`100.000%`, cos=`0.987` (n=200) | `0/559` | [`docs/public/conformance/qwen38_27b_fp8_h200_c3.json`](../../docs/public/conformance/qwen38_27b_fp8_h200_c3.json) |
| `Qwen3.8-Flash-Next` | NVIDIA H200 NVL | **Runs** | `100.000%` (185/185) | top1=`100.000%`, top5=`100.000%`, KL=`0.000050` vs vllm (n=200) | `0/559` | [`docs/public/conformance/qwen38_flash_next_h200_c3.json`](../../docs/public/conformance/qwen38_flash_next_h200_c3.json) |
| `Qwen4-35B-A3B-FP8` | NVIDIA H200 NVL | **Runs** | `100.000%` (185/185) | top1=`93.500%`, cos=`0.940` (n=200) | `0/559` | [`docs/public/conformance/qwen4_35b_a3b_fp8_h200_c3.json`](../../docs/public/conformance/qwen4_35b_a3b_fp8_h200_c3.json) |
| `GLM-5.3-Flash` | 4x RTX PRO 6000 / 2x DGX Spark | **Planned** | - | - | - | Planned multi-GPU target |
| `Kimi-K3.1` | H200 / 4x RTX PRO 6000 | **Planned** | - | - | - | Planned H200 / workstation target |
| `MiniMax-M3.1-Flash` | H200 | **Planned** | - | - | - | Planned H200 target |
| `Hy4` | H200 | **Planned** | - | - | - | Planned H200 target |
