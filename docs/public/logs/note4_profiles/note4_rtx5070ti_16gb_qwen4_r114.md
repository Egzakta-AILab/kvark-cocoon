# audit note Profile & Committed Prediction — RTX 5070 Ti 16 GB (Qwen4-35B-A3B, cycle3-r114)

- **Branch / Base commit:** `wave2-blackwell` (`c17a409`, binary `cycle3-r114` `44cfdc8`, `dirty=false`)
- **Hardware:** NVIDIA GeForce RTX 5070 Ti (`16,303 MiB` VRAM, PCIe Gen5 x16, `300 W` TDP, driver `610.43.02`, CUDA `13.3`), `60 GiB` RAM, 32 vCPU
- **Tools:** `NVIDIA Nsight Systems 2026.5.2.448` (`--trace=cuda,nvtx --cuda-graph-trace=node`); `ncu 2025.3.1.0` probed (`RmProfilingAdminOnly: 1` on host driver — hardware counter access denied inside container, recorded verbatim per audit note)
- **Full JSON:** `docs/public/logs/note4_profiles/note4_rtx5070ti_16gb_qwen4_r114.json`

## 1. Unprofiled Baseline on Same Machine (3-rep median, B=1, max_tokens=128)

| Engine | prose `tpot_ms` | code `tpot_ms` | structured `tpot_ms` | salted `ttft_2k_ms` | Notes |
|---|---:|---:|---:|---:|---|
| `Cocoon r114 off` | `4.971` | `4.914` | `4.772` | `198.41` | `VRAM 13.26 GiB`, `6,149 / 10,240` slots (`60.0%`), `scope=1` (`W4A8_s8row`) |
| `Basalt v0.10.0 off` | `5.307` | `5.215` | `5.139` | `188.72` | `cuda0 14.1 GiB`, `ram 7.1 GiB`, `hit=96.4..99.8%`, `pcie=0.0%` |
| `Cocoon r114 best` (`NVFP4` DFlash2) | `4.351` | `3.515` | `2.081` | `206.31` | `draft=0.95 ms`, `verify=7.6..8.8 ms`, `lfu-promote` capped `48` swaps / `64` steps |
| `Basalt v0.10.0 best` | `3.381` | `2.699` | `1.772` | `199.55` | `cuda0 13.6 GiB`, `dl=2.0..2.2` (prose), `hit=97.5..99.7%`, `pcie=0.0%` |

## 2. `nsys` Timeline Breakdown (Cocoon r114 vs Basalt v0.10.0)

### 2a. Salted Cold `ttft_2k` (`m=2146`)
- **Cocoon r114 off:** `span=240.00 ms`, `gpu_busy=185.17 ms` (`77.15%`), `gap=54.83 ms`, `5,147` launches, `H2D=5,073.4 MB (103.46 ms)`, **`D2D=3,277.1 MB (1,942 calls, 7.06 ms GPU + 4.86 ms API = 11.9 ms)`**.
  - Top kernels: `sm86_s8_row_gemm_128m128n_k64` **`27.24 ms`** (`371` calls — triggered because `16,303 MiB < 16,384 MiB` misclassified 16 GB cards as `scope=1` instead of `RTX 5090`'s `scope=2`!), `sm120_hc_combine_norm_s8row_inj` `26.35 ms` (`81` calls), `sm120_nvfp4_moe_ptrtbl_mxf4_gu` `20.49 ms` (`118` calls), `mxf4_down` `13.97 ms`, `q4_gdn_chunk64_wy_prep` `10.93 ms`.
- **Basalt v0.10.0 off:** `span=189.18 ms`, `gpu_busy=144.53 ms` (`76.40%`), `gap=44.65 ms`, `7,240` launches, `H2D=7,187.5 MB (154.90 ms)`, `D2D=1.25 MB`.
  - Top kernels: `kernel` `26.00 ms`, `gemm_kernel` `22.07 ms`, `hc_read_kernel` `13.45 ms`, `combine_stream_down` `13.19 ms`, `grouped_up_kernel` `11.10 ms`.

### 2b. `best B=1` Decode (`prose` & `code`, 32-tok warm + 64-tok capture)
- **Cocoon r114 `best prose`:** `span=473.88 ms`, `busy=424.36 ms` (`89.55%`), `gap=49.52 ms`, `47,181` launches, `H2D=1,125.5 MB (25.31 ms)`.
  - **`45.2%` of total GPU time (`191.75 ms`) is inside `zstc` MoE verify:** `gu_bn8_p2` `69.18 ms` (`75.2 us/layer`) + `down_bn8_p2` `35.79 ms` (`38.9 us/layer`) = `114.1 us/layer` (`4.56 ms/step` for `M=2..3`), and `gu_bn16_p2` `58.07 ms` (`96.8 us/layer`) + `down_bn16_p2` `28.71 ms` (`47.9 us/layer`) = `144.7 us/layer` (`5.79 ms/step` for `M=4..8`).
  - Plus `sm86_s8_row_gemm` **`21.48 ms`** (`768` calls) from the `< 16,384 MiB` `scope=1` bug!
- **Cocoon r114 `best code`:** `span=468.11 ms`, `busy=411.61 ms` (`87.93%`), `gap=56.51 ms`, `40,737` launches.
  - **`48.5%` of total GPU time (`199.61 ms`) is `zstc` MoE verify:** `gu_bn16_p2` `97.53 ms` (`121.9 us/layer`) + `down_bn16_p2` `46.68 ms` (`58.4 us/layer`) = **`180.3 us/layer` (`7.21 ms/step`!)**.
- **Basalt v0.10.0 `best prose` / `best code`:** `gate_up_tma` `34.2–34.6 us/layer` + `down_tma` `17.9–18.1 us/layer` = **`52.1–52.7 us/layer` (`2.10 ms/step`)** — `2.8–3.4x` faster MoE verify than Cocoon because Basalt maintains `hit = 97.5–99.7%` (`pcie = 0.0%`), whereas Cocoon only holds `6,149 / 10,240` (`60.0%`) slots in VRAM and blocks single-hit decode promotions (`cur=1` -> `score=13 < stale victim 24+2`) while capping promotion to `48` experts per `64` token-steps (`cands=668..1,817`).

## 3. Committed Prediction (Before Any Code Change — audit note)

The profile shows that `100%` of our `RTX 5070 Ti 16 GB` deficit against `Basalt v0.10.0` comes from two tiered-memory bottlenecks rather than base compute (on `RTX 5090` full-VRAM, Cocoon `best` already beats Basalt on prose and code by up to `11%`, and on `5070 Ti` `Cocoon off` already beats `Basalt off` by `6–12%`):
(1) `45–49%` of `best` GPU time (`145–180 us/layer` vs Basalt's `52 us/layer`) is stalled on cold DEVICEMAP PCIe expert misses during `M=2..8` verify because `16 GB` cards waste `~2.3 GiB` VRAM in redundant `headroom_mib=1024`, `batch_pool_reserve=960 MiB`, and non-loaned `pc=2176` scratch (`< 14 GiB` cutoff), leaving only `6,149` slots (`60.0%`) resident, while `promote_mapped_experts_vram` rejects 1-hit current-request experts against stale `cur=0` victims (`13 < 26`) and caps swaps at `48` per `64` token-steps;
(2) `ttft_2k` loses `~11.9 ms` to `1,942` synchronous `cuMemcpyDtoDAsync` staged-promotion calls during `m=2146` prefill plus `scope=1` (`sm86_s8_row_gemm`) misclassification from `16,303 MiB < 16,384 MiB`.

**Single coherent tiered-Blackwell change (`w2-r1`, 0-ULP placement-invariant, zero `sm_86`/`sm_89` edits):**
reclaim the `~2.1 GiB` wasted VRAM on `12–16 GB` tiered GPUs (`headroom_mib=192`, `batch_pool_reserve>=384 MiB`, extend `want_loaned_prefill` to `< 18 GiB` yielding `~7,700–7,900` VRAM slots + 4-bank 192-expert prefill staging), unify `w4a8_dense_scope=2` for `>= 11 GiB` Blackwell (`0-ULP` family invariance with `RTX 5090`/`PRO 6000`), skip `staged_dtod_promote` on large prefills (`m > 512`), and allow `promote_mapped_experts_vram` on wide tiered pools (`>= 3,500` slots) to eagerly promote `cur_req_hits > 0` cold experts over `cur_req_hits == 0` victims during early decode (`<= 48` token-steps, up to `192` swaps) and steady decode (`96` swaps / `32` steps).

**Predicted `w2-r1` outcome on `RTX 5070 Ti 16 GB` (unprofiled 3-rep median vs Basalt v0.10.0):**
- `ttft_2k_ms`: **`198.41 ms -> 170–180 ms`** (`off`, beating Basalt `188.7 ms` by `~5–10%`) and **`206.31 ms -> 175–186 ms`** (`best`, beating Basalt `199.6 ms` by `~7–12%`);
- `best B=1 tpot_ms`: **`prose 4.35 -> 3.05–3.35 ms`** (vs Basalt `3.38 ms`), **`code 3.52 -> 2.45–2.68 ms`** (vs Basalt `2.70 ms`), **`structured 2.08 -> 1.60–1.75 ms`** (vs Basalt `1.77 ms`), closing all `3` behind + `4` unstable cells vs `Basalt v0.10.0` with `0-ULP` `sm_120` family parity intact.

## 4. Phase 1 Actual vs Prediction (`a8f0a80` + `w2r2dev4..6` on `RTX 5070 Ti 16 GB`)

- **Closed (12/14 cells WON vs `Basalt v0.10.0`):**
  - `off`: `prose 4.477` (`0.840x`), `code 4.750` (`0.909x`), `structured 4.416` (`0.853x`), `ttft_2k 181.69 ms` (`0.967x`).
  - `best`: `prose 3.161` (`0.935x`), `ttft_2k 186.41 ms` (`0.936x`), plus `agg_tok_s` wins on `prose`, `code` (`313.4` vs `301.3`), and `structured` (`467.0` vs `433.9`).
- **Remaining gap (2/14 cells):** `best code tpot_ms 3.005` vs `2.702` (`+0.303 ms`, `1.112x`) and `best structured tpot_ms 1.906` vs `1.772` (`+0.134 ms`, `1.076x`).
- **Root cause confirmed by `DmaMailbox` X-ray (`w2r2dev4`) and `lowreg` A/B (`w2r2dev6`):**
  1. VRAM hit rate on `16 GB` is ALREADY `96.4–99.7%` (`cold_exp = 0..2/layer`, `h2d = 0.07–0.13 ms/cycle`), so the remaining `+0.13..0.30 ms/tok` is **NOT PCIe** — it is pure GPU MoE compute/bandwidth inside `fast19` `zstc` (`m16n8k16` FP16 MMA with software nibble unpack + F32 `X` loads + F32 `d_act` write/read: `111–180 us/layer` vs Basalt's `52.7 us/layer` hardware NVFP4 TMA).
  2. `DmaMailbox` (opt-in `COCOON_DMA_MAILBOX=1`, kept for `12 GB` / lower-hit cards) cost `+0.55–0.86 ms/cycle` roundtrip overhead on `99%`-hit `16 GB`.
  3. `zstc` `lowreg` (`w2r2dev6`, no K-step ping-pong) won L2-hot microbenchmarks (`kprof`) by `1.24–1.71x` but regressed real cold-L2 E2E (`3.045` vs `3.005`), confirming `zstc` instruction count + F32 `X`/`d_act` traffic is the hard floor.

## 5. Phase 2 Committed Prediction — Native Blackwell `mxf4nvf4` MoE Decode (`sm_120+` only)

- **Change (`ptx_sm120_w2_moe.rs`, `sm_120a`/`sm_121a` only, zero `sm_86`/`sm_89` edits):**
  Add native hardware 4-bit Tensor Core (`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`) pointer-table/slab MoE decode kernels (`m = 1..64`):
  - `sm120_nvfp4_moe_ptrtbl_mxf4_dec_gu_bn{16,32}_sk4_f32` with **fused NVFP4-g16 SwiGLU epilogue** writing quantized `(d_mxf4_xq2, d_mxf4_xs2)` directly (zero F32 `d_act` traffic, zero extra quant launch, zero software nibble dequant, race-free vs `stream_aux` `shared_down_proj` which uses `d_mxf4_xq`);
  - `sm120_nvfp4_moe_ptrtbl_mxf4_dec_down_bn{32,64}_sk4_f32` (`K = I = 512` executes in 1 unrolled pass per warp with `SK=4`, all 4 warps reducing in parallel).
  - Exact `0-ULP` bit-identity across `bn16 == bn32` (GU), `bn32 == bn64` (Down), `d_slab == d_exp_ptrs` (placement invariance), and `M = 1 == M = 8 == M = 64` (Rashomon batch invariance).
- **Predicted outcome on `RTX 5070 Ti 16 GB` (`Qwen4-35B-A3B` NVFP4, 3-rep median vs `Basalt v0.10.0`):**
  - Routed MoE verify (`m = 4..8`) drops from `111–180 us/layer` (`4.5–7.2 ms/cycle`) to `50–75 us/layer` (`2.0–3.0 ms/cycle`), saving `2.0–4.0 ms/cycle` (`-0.35 to -0.75 ms/tok`):
  - `best prose`: **`3.16 -> 2.65–2.95 ms`** (vs Basalt `3.380 ms`);
  - `best code`: **`3.00 -> 2.25–2.58 ms`** (vs Basalt `2.702 ms`, **CLOSES GAP**);
  - `best structured`: **`1.91 -> 1.45–1.68 ms`** (vs Basalt `1.772 ms`, **CLOSES GAP**);
  - `off` (`m=1`): **`4.42–4.75 -> 3.60–4.10 ms`** (further extending win over Basalt `5.17–5.33 ms`);
  - Fidelity gate: **`C2-500 >= 446/500`** (must not drop below `r114` / `Basalt 445/500`) and **`Rashomon K1 vs K8 = 0/8`**.
  - Same kernels also apply directly to `RTX 5060 Ti 16 GB`, `RTX 5070 12 GB`, and `RTX 5090` (`B=1, 8, 32, 64`).

## 6. Phase 2 Actual (`w2r2dev8`) & Phase 2b Prediction (`w2r2dev9`, Zero-Empty-Slot Promotion)

- **Phase 2 actual on `RTX 5070 Ti 16 GB` (`Gen4 x16`, vs `Basalt v0.11.0`, 3-rep median):**
  - `13/14` cells WON (`off`: `4.622/4.986/4.467 ms` = `0.80–0.87x`, `ttft_2k`: `210.0/213.8 ms` = `0.67x`; `best prose`: `3.365` vs `3.745 ms` = `0.899x`; `best code`: `2.737` vs `3.010 ms` = `0.909x`; `best structured agg`: `452.8` vs `374.6` = `1.21x`).
  - Remaining `1/14` cell: `best structured tpot_ms` `1.934` vs `1.779 ms` (`reps=[2.302, 1.704, 1.941]` — Rep 1 already beats Basalt at `1.704 ms`!).
- **`COCOON_HYBRID_PROFILE=1` root-cause trace on `w2r2dev8` (`prof_s2.log`):**
  1. On `rep0` of every workload (`prose[0]=4.537`, `code[0]=4.095`, `structured[0]=2.302`), `promote_mapped_experts_vram(256/128, false)` evicted `128–197` VRAM experts upfront (`vram_owner=-1`), leaving `80–150` VRAM slots empty for `3–4` cycles while `flush_staged_promote(24..48)` dribbled them back (`verify` regressed from `8.62 -> 10.82 ms` immediately after `swapped=140+139+128`!).
  2. On warm `structured[1/2]`, `mapped_decode_steps_since_promote >= 8/16` fired `sync_stream` + `40 KiB` download `11–12` times per 128-token request (`~5.3 ms` pure host/sync overhead) even when `cands=5..18`.
  3. `nvidia-smi` showed `543 MiB` free VRAM (`batch_pool_reserve` `480 MiB` overly conservative for `B=1` `80 MiB` KV pool).
- **Phase 2b prediction (`w2r2dev9`, 0-ULP bit-identical):**
  Cap each decode promotion call to 1 single flush chunk (`48–64` swaps, zero empty VRAM slots across cycles), throttle steady-state sync interval to `32` token-steps (`cands >= 12`), reclaim `~192 MiB` idle reserve (`+112` VRAM slots -> `~7,050` slots), and raise blind prefill prefetch threshold `96 -> 256`. Predicted impact: `structured[0]` drops `2.302 -> 1.72–1.90 ms`, `structured[1/2]` drop `-0.04 to -0.06 ms`, pushing `best structured` median below Basalt's `1.779 ms` (closing `14/14` cells) and cutting `prose[0]`/`code[0]` by `0.5–1.0 ms`.

## 7. Phase 3 Root Cause & Actual (`w2-r1` — Strict `0-ULP` `zstc` + Direct-Promote `DmaMailbox v2`)

- **Why Phase 2 `mxf4nvf4` MoE decode (`COCOON_SM120_MXF4_MOE_DEC=1/2`) was rejected (fidelity gate):**
  - Full `mxf4` (`=1`) scored `C2-500 = 439/500`, and hybrid `mxf4_GU + zstc_Down` (`=2`) scored `C2-500 = 442/500`, both below the `cycle3-r114` baseline (`446–447/500`). Keeping `zstc` (`=0`) as default preserves strict `0-ULP` bit-identity with `r114` (`C2-500 = 446/500`, `prose=66b3d0a8`, `code=db43a9f0`, `structured=a9b7bc3d`).
  - Furthermore, per-step timing proved warm `zstc` (`6.93–7.62 ms/step`) is already faster than `mxf4` (`7.06–7.72 ms/step`) at `B=1 M=1..8`.
- **Root cause on `zstc` (`RTX 5070 Ti` PCIe Gen4 x16 vs `Basalt v0.11.0`):**
  1. `qwen4_hot_prior.rs` previously held only `1,536` slots (`94.19%` held-out hit rate at `7,053` slots). Replacing it with a full `10,240`-expert held-out prior collected over `100` stratified prompts from `f2_heldout_1000.jsonl` (`12,056,960` routing hits, zero Arena B prompts) raised held-out VRAM coverage to **`97.30%`** (>2× fewer cold misses).
  2. Cold `code[0]` paid a PCIe double-transfer under `DEVICEMAP`: scattered ~13 GB/s kernel reads followed by a second PCIe H2D copy in `promote_mapped_experts_vram`.
  3. **Direct-Promote `DmaMailbox v2` (`ptx_sm120_w2_moe.rs`, `lib.rs`, `qwen4.rs`, `dflash2.rs`, strict `0-ULP`):**
     - `sm120_dma_mb_signal_u32` checks `d_exp_ptrs_vram[eid] == 0` in GPU L2; warm layers (~90–98% of layers) write `d_gpu_has_cold[l] = 0` + `mb_ready[l] = 2` (zero `mb_active` PCIe payload, zero `membar.sys`), and `sm120_dma_mb_wait_prep_cold` skips CPU polling completely (`~0.8 us`).
     - Cold layers stream missing experts over `pool.dma_stream` (~24–45 GB/s Copy Engine, spin-polled on `ev_dma_done` to avoid Linux futex sleep) overlapped behind Pass 1 VRAM MoE + `shared_down_proj`, execute Pass 2 with wide `bn64_256`/`down_bn128_256` tiles (`6.7–13.3×` fewer empty CTAs on warm layers), and immediately promote every missed expert out of intact VRAM `stage_slots` via **zero-PCIe GDDR7 `cuMemcpyDtoDAsync`** (`~1.7 us/expert`, `max_swaps=96`).
     - Updated `select_confidence_verify_k_wide_tiered` to match the measured linear `DmaMailbox v2` step cost (`slope_k=0.075, quad_k=0.002`) and set `12–16 GiB` base headroom to `96 MiB` (`7,110` VRAM slots, `vram_max = 15,712 MiB`, `591 MiB` free safety margin).
- **Phase 3 Actual on `RTX 5070 Ti 16 GB` (PCIe Gen4 x16, unprofiled dev probe vs live `Basalt v0.11.0`, strict `0-ULP`):**
  - `best prose`: **`3.346–3.371 ms`** (`agg=274.1–275.6`) vs Basalt `3.453 ms` (`agg=239.8`) -> **AHEAD (`0.97×`)**
  - `best code`: **`3.040–3.064 ms`** (`agg=285.2–288.1`) vs Basalt `3.118 ms` (`agg=263.6`) -> **AHEAD (`0.98×`)**
  - `best structured`: **`1.668–1.669 ms`** (`agg=500.2–501.7`) vs Basalt `1.842 ms` (`agg=375.6`) -> **AHEAD (`0.91×`)**
  - `best ttft_2k`: **`216.5–223.3 ms`** vs Basalt `310.95 ms` -> **AHEAD (`0.70×`)**
  - `off`: `prose 4.770`, `code 4.788`, `structured 4.598`, `ttft_2k 220.3 ms` -> **4/4 AHEAD (`0.89–0.92×`)**
  - **14/14 cells AHEAD even on PCIe Gen4 x16**, with `0-ULP` bit-identical hashes (`66b3d0a8`, `db43a9f0`, `a9b7bc3d`). Ready to commit, tag `w2-r1`, and run attested 9-round bands-2 certification on clean `gpu_frac=1.0` `RTX 5070 Ti 16 GB` and `RTX 5060 Ti 16 GB`.
