# audit note Profile — RTX 5090 32 GB (`Qwen4-35B-A3B-NVFP4`, `w2-r1`)

- **Build profiled:** `w2-r1` (`a785cfdc`, `dirty=false`), driver `610.57.04`, CUDA `13.3`, PCIe Gen5 x16 (`54.9 GB/s`), `575.0 W` power limit.
- **Measured on:** `bench-w2-5090-note4` (`1× RTX 5090 32 GB`, `gpu_frac=1.0`), live H2H vs `Basalt v0.11.0` (`14a54d7236`) and archived `A11` baselines (`NInfer`, `vLLM nightly`, `SGLang`, `Hyperflare`).

## 1. Current `w2-r1` vs Opponents (Diagnostic Probes, Not Evidence)

| Cell | `w2-r1` | Closest Opponent | Gap |
|---|---:|---:|---|
| `off` `ttft_2k_ms` | `83.17 ms` | `NInfer 52.9 ms` / `Basalt v0.11.0 74.86 ms` | `1.57×` vs NInfer, `1.11×` vs Basalt |
| `best` `ttft_2k_ms` | `83.01 ms` (Core) / `95.09 ms` (Ent B=8) | `NInfer 53.6 ms` / `Basalt v0.11.0 78.92 ms` | `1.55×`–`1.77×` |
| `off` `B=1` `tpot_ms` | `2.928–2.933 ms` | `NInfer 2.850 ms` / `Basalt v0.11.0 2.875–2.920 ms` | `1.028×` (`+0.08 ms`) |
| `best` `B=1` prose `tpot_ms` | `2.272 ms` (`2.184 ms` w/ `slope_k=0.15`) | `Basalt v0.11.0 1.797 ms` | `1.26×` (`+0.47 ms`) |
| `best` `B=1` code/struct `tpot_ms` | `1.648 / 1.116 ms` | `Basalt v0.11.0 1.636 / 1.061 ms` | `1.01–1.05×` |
| `best` `B=8` prose/code/struct `tpot_ms` | `4.832 / 4.687 / 3.283 ms` (`be150`) | `Basalt v0.11.0 4.032 / 3.739 / 2.060 ms` | `1.20–1.59×` |
| `off` `B=32` prose `agg_tok_s` | `3,081.6 tok/s` (`9.622 ms`) | `vLLM nightly 3,017 tok/s` | **Already ahead** |
| `off` `B=64` prose `tpot_ms` / `agg_tok_s` | `17.136 ms` / `3,473.9 tok/s` | `vLLM nightly 10.49 ms` (`3,009 tok/s`, queued `~32` active) | `1.63×` `tpot` (already `1.15×` ahead `agg`) |

## 2. Exact `COCOON_PROFILE=kernels` X-Ray (`w2-r1`)

### A. `prefill_m2146` (`sum_kernel_ms = 84.758 ms`, `wall_ms = 87.753 ms`, `1,817` launches)
1. `sm120_hc_combine_norm_s8row_inj_f32`: `n=81`, **`12.058 ms` (`14.23%`)**, `grid=2146x1x1/128` — `d_h (70.3 MB) + d_xn (70.3 MB) = 140.6 MB > 96 MB` L2 cache, forcing `19.9 GB` GDDR7 round-trips across 81 HC layers!
2. `sm120_mxf4_prefill_128x128_k128_3s_ldm_u32_f32`: `n=250`, `9.538 ms` (`11.25%`).
3. `sm120_nvfp4_moe_ptrtbl_mxf4_gu_bn64_k128_2s_tiled_f32`: `n=40`, `9.251 ms` (`10.91%`).
4. `sm120_nvfp4_moe_ptrtbl_mxf4_down_bn128_k128_2s_tiled_f32`: `n=40`, `6.575 ms` (`7.76%`).
5. `sm86_s8_row_gemm_128m128n_k64_2s_f32`: `n=81`, **`6.122 ms` (`7.22%`)**, **`grid=17x2x1/256` = only `34` CTAs on `170` SMs (`80%` GPU idle!)**.
6. `sm120_gdn_chunk64_wy_scan_v64_f32` (`5.618 ms`) + `q4_gdn_chunk64_wy_prep_f32` (`4.920 ms`) = `10.538 ms` (`12.44%`).
7. `sm86_s8_row_hc_up_gate_mix_128m32h_k64_2s_f32`: `n=81`, **`4.741 ms` (`5.59%`)** (re-reads `70.3 MB` `d_xn` from GDDR7 `81×`!).
8. `sm86_nvfp4_unpack_to_s8_row_vec` (`1.548 ms`, `n=202`) + `sm86_f32_to_s8_row_vec` (`0.511 ms`, `n=121`).
   - **Total HC prefill (`#1 + #5 + #7 + #8`) = `24.98 ms` (`29.5%` of `ttft_2k`)!**

### B. `decode_b1` (`sum_kernel_ms = 5.534 ms` ungraphed, `2.93 ms` graphed, `881` launches)
1. `sm120_nvfp4_hc_down_inj_zstc_bm8_bn16_sk8_f32`: `n=81`, `0.492 ms` (`8.89%`).
2. `sm120_mxf4_sk8_multi3_bm8_bn16_f32`: `n=40`, `0.469 ms` (`8.48%`).
3. `sm120_nvfp4_hc_up_gate_mix_from_sk8_zstc_bm8_f32`: `n=81`, `0.466 ms` (`8.43%`).
4. **`sm120_quant_f32_to_nvfp4_g16_boost`**: `n=120`, **`0.454 ms` (`8.20%`)** — 120 standalone activation quantization launches (`40×` after `hc_up_gate_mix`, `40×` after `rmsnorm_gated_sigmoid`/`gqa_reduce`, `40×` after `shared_swiglu`).

### C. `decode_b64` (`19.073 ms` ungraphed / `17.14 ms` graphed) & `verify_b8_k7_m64` (`17.945 ms`)
1. `sm120_nvfp4_moe_ptrtbl_zstc_gu_bn64_256_f32`: `n=40`, `3.787–3.946 ms` (`20–22%`).
2. **`sm120_nvfp4_hc_up_gate_mix_from_sk8_zstc_bm8_f32`**: `n=81`, **`2.418–2.433 ms` (`12.8–13.5%`)**, `grid=256x8x1` (`8×` redundant weight reads at `M=64`).
3. **`sm120_fp8_rtr_nvfp4_shgu_shs_bm8_bn8_sk4_f32`**: `n=40`, **`1.942–1.967 ms` (`10.3–10.8%`)**, `grid=97x8x1` (`8×` redundant weight reads at `M=64`).
4. `q38_gdn_step_batched_pdl_bf16s`: `n=30`, `1.961 ms` (`10.3%`).
5. **`sm120_q4_router_topk_bucket_par8_f32`**: `n=40`, **`1.383–1.412 ms` (`7.4–7.7%`)**, **`grid=1x1x1/256` (1 CTA on 170 SMs!)**.
6. `sm120_nvfp4_moe_ptrtbl_zstc_down_bn128_256_f32`: `n=40`, `1.337–1.461 ms` (`7.0–8.1%`).
7. **`sm120_nvfp4_hc_down_inj_zstc_bm8_bn16_sk8_f32`**: `n=81`, **`0.952–0.974 ms` (`5.1–5.3%`)**, `grid=17x8x8` (`8×` redundant weight reads).

## 3. Hypotheses & Committed Predictions (`w2-r2`, `sm_120`-Only, Strict `0-ULP`)

| Lever | Mechanism | Predicted Gain | 0-ULP / C2 Impact |
|---|---|---:|---|
| **L1. L2-resident `M_SUB=512` HC prefill sub-chunking (`qwen4.rs`)** | Reuse `512`-row `d_xn` (`16.8 MB`) + `d_xq` (`4.2 MB`) inside `96 MB` L2 cache (`M > 512`, `sm_120+`), unpacking static HC weights once per layer | **`-8 to -11 ms`** on `ttft_2k` | Exact `0-ULP` |
| **L2. Wide-grid `sm_120` `s8_row` `hc.down` kernel (`BM=64, BN=32, SK=2` or `BM=64, BN=32`, `272+` CTAs)** | Fix `17×2 = 34` CTA starvation on 170-SM RTX 5090 (`6.12 ms -> ~1.5 ms`) | **`-4.5 ms`** on `ttft_2k` | Exact `0-ULP` |
| **L3. Fused `nvfp4_g16_boost` epilogue in `sm120` `hc_up_gate_mix`, `rtr_shgu`, and `rmsnorm_gated_sigmoid`** | Eliminate `110` standalone `sm120_quant_f32_to_nvfp4_g16_boost` launches/step (`0.454 ms`) | **`-0.30 to -0.35 ms`** on `B=1` (`2.93 -> ~2.58 ms`, beats `NInfer 2.85` & `Basalt 2.88`!) | Exact `0-ULP` |
| **L4. `sm_120` `BM=32` `hc_down_inj` + `hc_up_gate_mix` + `rtr_shgu` + Multi-CTA `router_topk_bucket` (`M >= 16`)** | Cut `8×` redundant weight reads (`grid_y=8 -> 2`) and parallelize `1×1×1` bucket across `M` | **`-4.8 to -5.5 ms`** on `M=64` (`B=64 17.14 -> ~11.6 ms`, `verify_b8_k7 18.0 -> ~12.5 ms`) | Exact `0-ULP` (`B=1 == B=64`) |
| **L5. Full-VRAM MoE `DFlash2` `slope_k` (`0.03 -> 0.11`) & `def_be_b8` (`2.85 -> 1.50`) + `Ent` `ttft_2k` fix** | Match true MoE `M=8/M=1 = 1.73×` cost curve and unlock `B=8` DFlash2 on prose/code | `B=1 prose 2.27 -> ~1.75 ms`, `B=8` prose/code/struct beat `Basalt v0.11.0`, `Ent best ttft_2k` `-12 ms` | Lossless (`0-ULP`) |

**Predicted `w2-r2` totals (diagnostic targets):**
- `off` `B=1`: `~2.58 ms` (ahead of `NInfer 2.85`, `Basalt 2.88`).
- `off`/`best` `ttft_2k`: `~64–68 ms` after L1+L2 (beats `Basalt 74.9/78.9`), with Phase B (`MoE` + `GDN WY` + `QSA`) targeting `<52 ms` vs `NInfer 52.9 ms`.
- `best` `B=1` prose/code/struct: `~1.75 / 1.45 / 1.00 ms` (ahead of `Basalt 1.80 / 1.64 / 1.06`).
- `off` `B=64`: `~11.5 ms` (`~5,200+ tok/s`); `best` `B=8` prose/code/struct: `~3.8 / 3.5 / 2.0 ms`.
