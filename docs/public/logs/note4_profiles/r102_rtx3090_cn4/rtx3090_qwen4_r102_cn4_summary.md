# RTX 3090 (sm_86) Qwen4-35B-A3B-NVFP4 — Profiler Report (`cycle3-r102`)

- **Build:** `cycle3-r102` (`5bbe2658094f004693d2727f140f03dead352970`, `dirty=false`)
- **Hardware:** NVIDIA GeForce RTX 3090 24 GB (`sm_86`, 82 SMs, 936 GB/s GDDR6X, PCIe Gen4 x16, 350 W TDP, Driver `580.95.05`, CUDA `13.0`)
- **Tools:** `COCOON_PROFILE=kernels` (per-kernel GPU duration & inter-kernel gap), NVIDIA Nsight Systems `2026.5.2` (`nsys`, opponent `HyperQwen`), NVIDIA Nsight Compute `2026.4.1` (`ncu`, hardware counters on top 7 kernels, all `rc=0`)

## 1. Baseline Gaps vs `HyperQwen` (`bands-2`, `n=9` on `cycle3-r102`)

| Cell | Cocoon `r102` | `HyperQwen` | Ratio (Cocoon/Opp) | Target to Win (`<= 0.97x`) |
|---|---:|---:|---:|---:|
| Salted cold `ttft_2k_ms` | `355.7 ms` | `284.5 ms` | `1.25x` behind | `<= 275 ms` (`-81 ms`) |
| `B=1` code `tpot_ms` | `5.365 ms` (`186.4 tok/s`) | `5.009 ms` (`199.6 tok/s`) | `1.07x` behind | `<= 4.85 ms` (`-0.52 ms`) |
| `B=8` prose `tpot_ms` | `10.469 ms` (`677.6 agg`) | `7.563 ms` (`910.3 agg`) | `1.38x` behind | `<= 7.35 ms` (`-3.12 ms`) |
| `B=8` code `tpot_ms` | `10.520 ms` (`671.3 agg`) | `8.509 ms` (`817.7 agg`) | `1.24x` behind | `<= 8.20 ms` (`-2.32 ms`) |
| `best_vs_best B=8` code `tpot_ms` | `10.613 ms` | `10.016 ms` (`MTP`) | `1.05x` behind | `<= 7.50 ms` |

## 2. Prefill Timeline (`prefill_m2560`, Salted Cold `ttft_2k`)

- **Cocoon `r102`:** `wall_ms = 377.750 ms`, `sum_kernel_ms = 375.225 ms` (`99.33%` GPU busy), `gap_ms = 2.526 ms` (`0.67%`), `launches = 1,743` (`0.681/tok`).
  1. `sm86_nvfp4_s8tc_v2_prefill_128m128n_k64_2s_f32`: `118.222 ms` (`31.51%`, `n=412`, `grid=20x2x1/256`)
  2. `sm86_nvfp4_s8tc_v2_moe_gu_bn64_k64_2s_tiled_f32`: `67.798 ms` (`18.07%`, `n=40`, `grid=8x576x1/256`)
  3. `sm86_nvfp4_s8tc_v2_moe_down_bn128_k64_2s_tiled_f32`: `33.795 ms` (`9.01%`, `n=40`, `grid=16x576x1/256`)
  4. `sm120_hc_combine_norm_s8row_inj_f32`: `30.049 ms` (`8.01%`, `n=81`, `grid=2560x1x1/128`)
  5. `sm86_f32_to_s8_g64_vec`: `20.177 ms` (`5.38%`, `n=402`) + #6 `sm120_hc_gate_mix_v4_f32`: `17.882 ms` (`4.77%`, `n=81`)
- **Opponent `HyperQwen` (`nsys 2026.5.2`):** uses pre-repacked `marlin::Marlin` + `marlin_moe_wna16::Marlin` + `_hq_w8_kernel` + `_up_mix_kernel` + `_down_mid_kernel` (zero runtime nibble unpack).
- **Root Cause (Prefill):** In `crates/cocoon-nv/src/lib.rs`, allocation of `d_sm120_fp8_xq` / `sm120_fp8_xq_cap` required `fn_sm120_fp8_prefill_preq_64x128.is_some()` (which only loads on `sm_89+`). On Ampere `sm_86`, `sm120_fp8_xq_cap` evaluated to `0`, silently disabling all three zero-unpack `ldmatrix.x4` INT8-TC prefill kernels (`sm86_s8_row_gemm_128m128n_k64_2s`, `sm86_s8_row_swiglu_gu_64x128_k64_2s`, `sm86_s8_row_hc_up_gate_mix_128m32h_k64_2s`) and fused `s8row` pre-quantization inside `sm120_hc_combine_norm_s8row_inj_f32`.

## 3. Decode Timeline (`decode_b1` & `decode_b8`) & Zero-Edit A/B

- **`decode_b8` (`r102` default):** `wall_ms = 12.067 ms`, `sum_kernel_ms = 11.277 ms`, `gap_ms = 0.790 ms`, `launches = 790`.
  - Top-5: `sm86_nvfp4_zstc_multi3_bm8_bn16_sk4_3s_f32` (`1.789 ms`, `15.86%`), `sm86_nvfp4_zstc_dec_bm8_bn8_sk4_3s_f32` (`1.420 ms`, `12.59%`), `sm120_nvfp4_moe_ptrtbl_zstc_gu_bn16_p2_f32` (`1.405 ms`, `12.46%`), `sm120_nvfp4_hc_up_gate_mix_from_sk8_zstc_bm8_f32` (`1.043 ms`, `9.25%`), `sm120_nvfp4_moe_ptrtbl_zstc_down_bn16_p2_f32` (`1.021 ms`, `9.05%`).
- **Zero-edit A/B (`COCOON_SM120_FAST27_ZSTC3S=0`):**
  - `decode_b8`: `11.277 -> 10.323 ms` (`-0.954 ms`; `multi3` `1.789 -> 1.143 ms`, `dec` `1.420 -> 1.106 ms`).
  - `decode_b1`: `7.379 -> 7.304 ms` (`-0.075 ms`; `multi3` `1.055 -> 1.013 ms`, `dec` `0.892 -> 0.850 ms`).
  - **Root Cause (Decode A):** `cycle3-r99` forced `fast27 zstc3s` (`sm86_nvfp4_zstc_{dec,multi3}_*_3s`) at `m=1..8` on `sm_86`; because `zstc3s` has no `s_x` SMEM activation cache, `B=8` thrashed RTX 3090's 6 MB L2 cache (`63.31%` and `51.03%` `long_scoreboard` stalls).
  - **Root Cause (Decode B, remaining `2.2–2.8 ms` at `B=8`):** With `ZSTC3S=0`, dense + HC projections (`896 MB`) still consume `4.477 ms` (`200 GB/s` = `21%` of `936 GB/s` peak):
    1. `sm120_nvfp4_hc_up_gate_mix_from_sk8_zstc_bm8_f32` (`1.053 ms` B=8 / `0.618 ms` B=1, `20.6%` DRAM, `24.9%` occ): launches `256` CTAs (`BN=8` half-MMA) where every CTA redundantly reduces the full `64 KiB` `sk8` buffer (`1.30 GB` redundant reads/token).
    2. `sm120_nvfp4_smem_zstc_{multi3,dec}_bm8_bn16_sk4` (`2.249 ms` B=8 / `1.863 ms` B=1): zero weight prefetch (synchronous `ld.global` on weights every K-tile) + `128`-CTA wave tail on 82 SMs (`1.56` waves -> `44%` idle tail).
    3. `sm120_nvfp4_hc_down_inj_zstc_bm8_bn16_sk8` (`0.668 ms` B=8, `136` CTAs = `1.66` waves, unpipelined `ld.global`) and `sm120_fp8_rtr_nvfp4_shgu_shs_bm8_bn8_sk4` (`0.507 ms` B=8, `BN=8` half-MMA).

## 4. Nsight Compute (`ncu 2026.4.1`) Hardware Counters (`rc=0`)

| Kernel | Bound | SM % | DRAM % | Regs/Th | SMEM | Occ % | Main Stall |
|---|---|---:|---:|---:|---:|---:|---|
| `sm86_nvfp4_s8tc_v2_prefill_128m128n_k64_2s_f32` | Compute/unpack | `47.17%` | `15.14%` | `174` | `26.62 KiB` | `16.65%` | `math_pipe_throttle 19.04%`, `wait 15.67%` |
| `sm86_nvfp4_s8tc_v2_moe_gu_bn64_k64_2s_tiled_f32` | Compute/wait | `67.05%` | `16.79%` | `103` | `18.43 KiB` | `32.92%` | `wait 23.39%`, `math_pipe_throttle 13.95%` |
| `sm86_nvfp4_s8tc_v2_moe_down_bn128_k64_2s_tiled_f32` | Compute/wait | `68.70%` | `34.73%` | `100` | `18.43 KiB` | `32.80%` | `wait 22.35%`, `math_pipe_throttle 14.85%` |
| `sm86_nvfp4_zstc_multi3_bm8_bn16_sk4_3s_f32` | Memory/L2 | `33.06%` | `58.90%` | `52` | `13.82 KiB` | `41.94%` | `long_scoreboard 63.31%` |
| `sm86_nvfp4_zstc_dec_bm8_bn8_sk4_3s_f32` | Memory/L2 | `13.77%` | `14.77%` | `42` | `6.91 KiB` | `25.09%` | `long_scoreboard 51.03%` |
| `sm120_nvfp4_moe_ptrtbl_zstc_gu_bn8_p2_f32` | Memory | `35.72%` | `65.41%` | `66` | `2.05 KiB` | `48.85%` | `long_scoreboard 70.46%` |
| `sm120_nvfp4_hc_up_gate_mix_from_sk8_zstc_bm8_f32` | Memory/redundant | `15.97%` | `20.60%` | `39` | `5.12 KiB` | `24.92%` | `long_scoreboard 44.82%` |

- **Skip list (under threshold / near peak):** `sm86_fp8_reg_hmma_gemm_bm8_bn16_sk4_f32` (`lm_head`, `0.655 ms` for `508 MB` = `775 GB/s`, `83%` peak) and `q38_gdn_step_batched_bf16s` (`0.651 ms`, `~83%` peak) are left untouched.

## 5. Committed Predictions (`cycle3-r102` -> `cycle3-r103`, `sm_86`-only)

1. **Prefill (`ttft_2k_ms`):** Enabling `d_sm120_fp8_xq` allocation on `sm_86` unlocks `sm86_s8_row_gemm_128m128n_k64_2s`, `sm86_s8_row_swiglu_gu_64x128_k64_2s`, `sm86_s8_row_hc_up_gate_mix_128m32h_k64_2s`, and fused `s8row` pre-quantization (`156.28 ms` / `41.7%` of prefill). Predicted salted cold `ttft_2k_ms`: **`355.7 ms -> 255–270 ms`** (ahead of `HyperQwen` `284.5 ms`).
2. **Decode (`B=1` & `B=8`):** Removing the `is_ampere_sm86` `fast27 zstc3s` override (already measured `-0.954 ms` at `B=8`, `-0.075 ms` at `B=1`) plus new `sm_86`-only `ptx_sm86_fast28.rs` (1-CTA `sk8` pre-reduce + `BN=16` `hc_up_gate_mix`; SMEM-cached + 2-stage register-pipelined `dec`/`multi3` eliminating 82-SM tail waves; `BN=16` `rtr_shgu` and pipelined `hc_down`) is predicted to cut graphed `B=8` from **`10.50 ms -> 6.8–7.4 ms`** (`950–1,050+ tok/s agg`, ahead of `HyperQwen` `7.563 ms` prose / `8.509 ms` code / `10.016 ms` MTP) and graphed `B=1` from **`5.365 ms -> 4.4–4.8 ms`** (`208–227 tok/s`, ahead of `HyperQwen` `5.009 ms`), with `0-ULP` change on `sm_89`/`sm_90`/`sm_120`.
