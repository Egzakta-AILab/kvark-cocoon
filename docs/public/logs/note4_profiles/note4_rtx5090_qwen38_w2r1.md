# audit note Profile — RTX 5090 32 GB (`Qwen3.8-27B-NVFP4`, `w2-r1`)

- **Build profiled:** `w2-r1` (`a785cfdc`, `dirty=false`), driver `610.57.04`, CUDA `13.3`, PCIe Gen5 x16 (`54.9 GB/s`), `575.0 W` power limit.
- **Measured on:** `bench-w2-5090-note4` (`1× RTX 5090 32 GB`, `gpu_frac=1.0`), live H2H vs `Basalt v0.11.0` (`14a54d7236`) and archived `A11` baselines (`vLLM`, `SGLang`, `NInfer`).

## 1. Current `w2-r1` vs Opponents (Diagnostic Probes, Not Evidence)

| Cell | `w2-r1` | Closest Opponent | Gap |
|---|---:|---:|---|
| `off` `ttft_2k_ms` | **`167.03 ms`** | `vLLM nightly 158.4 ms` (`Basalt v0.11.0 195.9`, `SGLang 172.8`, `NInfer 178.0`) | Only `+8.6 ms` (`1.054×`) vs vLLM nightly; **already ahead of Basalt/SGLang/NInfer** |
| `off` `B=1` `tpot_ms` | `10.662 ms` (`92.8 tok/s`) | `Basalt v0.11.0 9.900 ms` (`97.5 tok/s`) | `1.077×` (`+0.76 ms`) |
| `best` `B=1` prose/code/struct `tpot_ms` | `4.285 / 3.995 / 2.099 ms` | `Basalt v0.11.0 3.201 / 3.795 / 1.738 ms` | `1.34× / 1.05× / 1.21×` (`14.5 ms/cycle` vs Basalt `12.4 ms/cycle`) |
| `off` `B=32` `tpot_ms` / `agg_tok_s` | `18.331 ms` / **`1,616.0 tok/s`** | `vLLM 17.13 ms` (`986 tok/s`, queued), `SGLang 14.21 ms` (`278 tok/s`, serialized `B~4`) | `1.070×` vs vLLM (`+1.20 ms`, already `1.64×` ahead `agg`) |

## 2. Exact `COCOON_Q38_PROF=1` & `COCOON_DECODE_PROF=kernels` X-Ray (`w2-r1`)

### A. `q38_decode_b1` (`sum_kernel_ms = 12.179 ms` ungraphed / `10.66 ms` graphed)
1. `sm120_mxf4_sk8_swiglu_bm8_bn16_f32`: `n=64`, **`4.533 ms` (`37.23%`)** (`6.42 GB` -> `1,417 GB/s`, `79%` of `1,792 GB/s`).
2. `sm120_mxf4_sk16_dec_bm8_bn16_f32`: `n=128`, **`3.093 ms` (`25.39%`)** (`4.34 GB` -> `1,405 GB/s`).
3. `sm120_mxf4_sk8_multi3_bm8_bn16_f32`: `n=64`, **`2.055 ms` (`16.87%`)** (`2.90 GB` -> `1,411 GB/s`).
4. `sm120_res_add_gemma_rmsnorm_quant_nvfp4_g16_v512`: `n=129`, `0.741 ms` (`6.08%`).
5. `sm120_mxf4_sk8_dec_bm8_bn16_f32` (`lm_head`): `n=1`, `0.426 ms` (`3.49%`).
6. `q4_bf16_gemm_ab_pair` (`0.362 ms`) + `q38_gdn_step_batched_pdl_f32` (`0.322 ms`).

### B. `q38_decode_b32` (`sum_kernel_ms = 19.678 ms` ungraphed / `18.33 ms` graphed)
1. `sm120_mxf4_sk8_swiglu_bm32_bn16_f32`: `n=64`, **`4.991 ms` (`25.37%`)**.
2. `q38_gdn_step_batched_pdl_f32`: `n=48`, **`4.791 ms` (`24.35%`)** (`9.66 GB` F32 GDN state read+write -> `2,016 GB/s` effective with L2 hits; F32 required by protocol revision/A3.3).
3. **`sm120_mxf4_sk16_dec_bm32_bn16_f32`**: `n=128`, **`4.688 ms` (`23.82%`)** — **bandwidth collapses from `1,405 -> 925 GB/s` (`+1.58 ms` vs `B=1`!)** because `BN=16` re-reads `X` `320×` (`5.6 GB` extra L2 traffic) and `s_red = 32 KiB` with `512` threads caps occupancy at 1 CTA/SM!
4. `sm120_mxf4_sk8_multi3_bm32_bn16_f32`: `n=64`, `2.404 ms` (`12.22%`).

### C. `Q38 BATCH PREFILL M=2135` (`total = 168.38 ms` / SSE `166.4 ms`)
- `mlp = 79.69 ms` (`47.3%`; switching `FAST27_SWIGLU128=0` regressed `mlp` to `107.39 ms`, confirming `64x128_k128_3s_ldm_qout` is essential).
- `gdn(wy = 20.33 ms, qkvz = 18.80 ms, out = 10.26 ms, conv = 5.77 ms, ab = 4.88 ms)` = `60.04 ms` (`35.7%`).
- `full(wfa = 9.00 ms, qkv = 5.72 ms, o = 2.78 ms, prep = 2.16 ms)` = `19.66 ms` (`11.7%`).
- `norm = 8.92 ms` (`5.3%`).

### D. `DFlash2` Acceptance Parity Diagnostic (`q38_df_bf16` vs `nvfp4` vs `full_vocab`)
- `nvfp4`, `bf16`, and `full_vocab (248320)` produce identical `mean_len` (`prose 3.05–3.46`, `code 3.37–3.97` — **higher than Basalt's `3.0–3.6`**, `structured 6.40–7.53` — **identical to Basalt's `7.5`**).
- Gap vs `Basalt v0.11.0` is purely cycle latency (`14.5–14.7 ms/cycle` vs `12.4–12.8 ms/cycle`) driven by: (i) `B=1` target decode `10.66 ms` vs `9.90 ms` (`+0.76 ms`), (ii) `M=8..16` target verify GEMMs + `144` `cuMemcpyDtoDAsync` copies, and (iii) `5`-layer `H=5120, I=17408` DFlash2 draft cost.

## 3. Hypotheses & Committed Predictions (`w2-r2`, `sm_120`-Only, Strict `0-ULP`)

| Lever | Mechanism | Predicted Gain | 0-ULP Impact |
|---|---|---:|---|
| **Q1. Software-pipelined 2-stage double-buffered `sm_120` `mxf4` decode (`sk8_swiglu`, `sk16_dec`, `sk8_multi3`) + `BN=32` for `bm32`** | Overlap `ld.global.nc.v4.u32` `K+1` with `mma.sync` `K` (lifts GDDR7 BW `1,410 -> ~1,600+ GB/s`) and double `N`-tile width (`BN=16 -> 32`) on `bm32` (halves `X` loads + lifts occupancy) keeping identical `sk8`/`sk16` reduction tree | **`-1.0 to -1.2 ms`** on `B=1 off` (`10.66 -> ~9.5 ms`, beats `Basalt 9.90`!), **`-2.3 to -3.0 ms`** on `B=32` (`18.33 -> ~15.5 ms`, beats `vLLM 17.13`!) | Exact `0-ULP` (`B=1 == B=32`) |
| **Q2. Eliminate `144` `cuMemcpyDtoDAsync` in `qwen38` `verify` + speed up `DFlash2` `H=5120` draft GEMMs with pipelined `mxf4`** | Fused save inside `conv1d_verify_k_s0` + pipelined `sk8` on drafter (`1.21 GB`) | **`-0.8 to -1.2 ms`** per `best` verify+draft cycle (`14.5 -> ~12.0 ms/cycle`) | Exact `0-ULP` |
| **Q3. `Qwen3.8` `ttft_2k` (`167.0 -> <154 ms`)** | Optimize `gdn_wy` (`20.33 ms`) + `norm` (`8.92 ms`) / `down_proj` prefill (`mlp = 79.69 ms`) on `sm_120` | **`-13 to -18 ms`** (`167 -> ~150 ms`, beats `vLLM nightly 158.4 ms`!) | Exact `0-ULP` |
