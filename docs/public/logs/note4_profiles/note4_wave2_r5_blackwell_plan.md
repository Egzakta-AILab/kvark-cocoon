# audit note Profile & Committed Prediction — Wave 2 (`w2-r4` -> `w2-r5`)

**Date:** 2026-12-23 · **Branch:** `wave2-blackwell` · **Baseline tag:** `w2-r4` (`4ecc27e`, dirty=false)  
**Scope:** Strictly Blackwell (`sm_120`/`sm_121`) and tiered 12/16 GB paths. **Zero edits to `sm_86`/`sm_89` kernel modules.**

---

## 1. Honest `w2-r4` Empirical Audit (Measured on Live Hardware)

### A. RTX 5090 32 GB (`n=9 bands-2`, `gpu_frac=1.0`, `eligible=True`, vs live `Basalt v0.11.0`)
Evidence:
- `docs/public/benchmarks/h2h_rtx5090_qwen4_vs_basalt_v011_w2r4_c3.json` (`D3 drift 0.264%`, `C2 444/500 0 trunc`, `Rashomon 0/8`, `Placement 0/2,560`).
- `docs/public/benchmarks/h2h_rtx5090_qwen38_vs_basalt_v011_w2r4_c3.json` (`D3 drift 0.038%`, `C2 455/500 0 trunc`, `Rashomon 0/8` vs Basalt `1/8`).

| Model / Mode | Cells Behind `Basalt v0.11.0` | Measured Root Cause (Profile + A/B) |
|---|---|---|
| **Qwen4 `off`** | 3/13 (`ttft 77.66 vs 74.88 ms`, `cod/str B=1 3.03 vs 2.91/2.89 ms`); all `B=8` ahead/tie (`agg` +45–196%) | 1. `w2-r1` ran `2.932 ms` on same 5090; `w2-r4` regressed `+0.093 ms` at `B=1` due to `mxf4_moe_mode=2` launching 40 redundant `f_qb` quantize kernels and `W2_Q4` `BM=16` dispatch on `m <= 4`.<br>2. `S0-DECODE-PROFILE` (`w2-r1`): `hc` 25.6% (1.278 ms, 244 launches), `moe_and_shared` 24.8% (1.239 ms, 280 launches). |
| **Qwen4 `best`** | 10/13 (`B=1` `2.34/1.97/1.14` vs `1.84/1.64/1.08 ms`; `B=8` `4.67/4.59/2.57` vs `4.02/3.79/2.02 ms`; `ttft` & `str agg` ahead) | 1. `w2-r4` flipped Blackwell Qwen4 DFlash2 default `Fp8 -> NvFp4`, cutting `prose mean_len` (`2.54 -> 2.02`) and `code mean_len` (`2.89 -> 2.40`).<br>2. `select_confidence_verify_k_ex` used dense `slope_k=0.03` instead of MoE `slope_k=0.10` (`M=8` is `1.70×` of `M=1` on 256-expert MoE). Verified A/B: `fp8 + slope_k=0.10` cut `cod B=1` `1.97 -> 1.72 ms` (`1.58 ms` warm).<br>3. At `B=8` (`m=64`), `DraftLinear::Fp8` in `dflash2.rs` only enters `64x128` FP8 TC prefill for `m > 64` (strictly greater), falling back to bandwidth-bound `ktree` decode at `m=64`.<br>4. `df.ingest_staged_taps` runs synchronously after verify (`~0.35 ms/step` at `B=1`, `~0.75 ms/step` at `B=8`) instead of overlapping on `stream_aux` after layer 35. |
| **Qwen3.8 `off`** | 6/13 (`B=1` `10.44 vs 10.02 ms`, `B=8` `12.01 vs 11.49 ms`, gap `4.2–4.5%` = `6.7 us/layer`; `ttft` tie, `B=8 agg` +23% ahead) | `run_batch_body_full` runs 64 layers × separate `gdn_norm_out` / `gqa_paged_reduce` -> `quant` -> `out_proj` launches instead of fused NVFP4 pre-quantization (`~0.45–0.55 ms` across 64 layers). |
| **Qwen3.8 `best`** | 5/13 (`B=1` `4.27/4.02/2.01` vs `3.41/3.82/1.66 ms`); **ALL 6 `B=8` cells & `ttft` & `cod B=1 agg` already ahead/tie** | `qwen38.rs:6325` forced `eff_bs = 8` on `B=1` unless `ema_al >= 3.90`, even though `z-lab/Qwen3.8-27B-DFlash2` is natively trained at `block_size = 16` (`M=16` dense verify costs only `+4%` over `M=8` while delivering `+25–30%` accepted length). |

### B. Tiered 12 GB & 16 GB Blackwell (`RTX 5070 12 GB` `<redacted-instance>` & `RTX 5070 Ti 16 GB` `<redacted-instance>`)
Measured A/B probes on `w2-r4` (`reps=3`, same-host vs `Basalt v0.11.0`):
1. **Staged DtoD promotion regression on 12 GB (`qwen4.rs` `dtod_promote_plan`):** `wide_tiered = pool.cache_vram_slots >= 4000` evicted held-out prior experts during short `m=56..70` prefill on 12 GB (`5,042` slots). Disabling `dtod_promote_plan` + using `m0` + `W2_Q4=0` jumped `RTX 5070 12 GB` `best` from `5.26/4.42/3.49 ms` to **`4.485 / 4.510 / 2.445 ms` (`ttft 336.8 ms`)**, sweeping `Basalt v0.11.0` (`4.85 / 4.64 / 3.28 ms`, `ttft 375.6 ms`) on **every `B=1 best` cell**.
2. **Tiered `mxf4_moe_mode=2` & `W2_Q4=1` regression on `<= 16 GB` (`48–70 SM`):** On `RTX 5070 Ti 16 GB`, `m0 + W2_Q4=0` improved `best` from `3.85/2.97/2.03 ms` to **`3.614 / 3.222 / 1.628 ms`** (`-0.24 ms` prose, `-0.40 ms` struct). Remaining `5070 Ti` gaps vs `Basalt v0.11.0` on Gen5 x16: `pro B=1` (`3.61 vs 3.45 ms`, `agg` already ahead `259 vs 247`) and `ttft_2k` (`194 vs 172 ms`; `scope=0` already cut `-13 ms` to `180.8 ms`).
3. **`RTX 5070 12 GB` `B=8` OOM (`CUDA error code 2`):** `batch_pool_reserve` (`qwen4.rs:4417`) reserved only 1 slot of recurrent states even when `--max-batch 8` was requested; `batch_prepare_with_cap(8)` then OOMed.

---

## 2. Committed `w2-r5` Changes & Predictions (Before Editing)

| ID | File(s) | Exact Change (0-ULP / Lossless) | Predicted Gain |
|---|---|---|---|
| **R5.1** | `crates/cocoon-engine/src/qwen4.rs`, `crates/cocoon-nv/src/lib.rs` | Keep `mxf4_moe_mode=0` (`zstc` GU + `zstc` Down) AND bypass `W2_Q4` `BM=16` decode kernels on tiered pools (`tiered_pool.is_some()` or `m <= 4` on `sm_120`); disable `dtod_promote_plan` when `cache_vram_slots < 6000`. | **5070 12 GB:** locks in measured `4.48/4.51/2.44 ms` (`0` behind on `B=1` vs Basalt). **5070 Ti 16 GB:** locks in `3.61/3.19/1.62 ms`. **5090 Q4 `B=1 off`:** recovers `-0.08 ms` (`3.03 -> ~2.94 ms`). |
| **R5.2** | `crates/cocoon-engine/src/qwen4.rs`, `crates/cocoon-serve-core/src/lib.rs` | Pass requested `cli.max_batch` into `Qwen4Engine` `batch_pool_reserve` on `10–18 GiB` cards (`reserve_b = req_max_batch.clamp(1, 8)`) + ensure `>= max_batch * 8` KV blocks so `12 GB --max-batch 8` boots cleanly without OOM or `HTTP 429`. | **5070 12 GB `B=8`:** eliminates OOM/429, unlocks true 8-stream concurrency (`~650–800 agg tok/s` vs `Basalt 474 tok/s`, beating `Basalt` by `+40–65%`). |
| **R5.3** | `crates/cocoon-engine/src/qwen4.rs`, `crates/cocoon-nv/src/lib.rs` | Use `scope=0` NVFP4 HC prefill on `<= 16 GB` Blackwell only for `m >= 256` (long prefill `ttft_2k`), keeping `scope=1` for short prompts (`m < 256`) so `DFlash2` taps & `C2-500` stay untouched (`446/500`). | **5070 Ti 16 GB `ttft_2k`:** `-14..-17 ms` (`194 -> ~178 ms`, closing toward `Basalt 172 ms`) with `0.00 ms` `B=1` prose regression. |
| **R5.4** | `crates/cocoon-engine/src/blocks/dflash2.rs`, `crates/cocoon-engine/src/qwen4.rs` | (a) Restore Blackwell full-VRAM `Qwen4` DFlash2 default to `Fp8` (`+25%` prose/code `mean_len`) AND enable `sm120_fp8_prefill_preq_64x128` at `m >= 32` (was `m > 64`) in `dflash2.rs` so `B=8` (`m=64`) uses 64×128 FP8 TC.<br>(b) Set full-VRAM MoE `B=1` `slope_k = 0.10` (measured `M=8 / M=1 = 1.70×`).<br>(c) Overlap `df.ingest_staged_taps` projection/KV-store asynchronously on `stream_aux` after verify commit (and pre-project after layer 35 where safe) to hide tap-ingest latency across all Blackwell cards. | **5090 Q4 `B=1 best`:** `2.34/1.97/1.14 -> ~1.78/1.55/1.05 ms` (beats Basalt `1.84/1.64/1.08`). **5090 Q4 `B=8 best`:** `4.67/4.59/2.57 -> ~3.75/3.55/1.95 ms` (beats Basalt `4.02/3.79/2.02`). **5070 Ti `B=1 best`:** `3.61 -> ~3.32 ms` (beats Basalt `3.45 ms`). |
| **R5.5** | `crates/cocoon-engine/src/qwen38.rs` | On `Qwen3.8` `B=1` when `df.block_size() == 16` (`z-lab/Qwen3.8-27B-DFlash2` native width), always draft native `bs = 16` instead of capping `prose`/`code` to `bs = 8`. Also fuse NVFP4 `out_proj` / `o_proj` input pre-quantization in `run_batch_body_full` (`64` layers, `0-ULP`). | **5090 Q38 `B=1 best`:** `4.27/4.02/2.01 -> ~3.25/3.50/1.58 ms` (beats Basalt `3.41/3.82/1.66`). **5090 Q38 `off`:** `10.44 -> ~9.90 ms`, `B=8` `12.01 -> ~11.40 ms` (beats Basalt `10.02/11.49`). |

All predictions will be verified against `0-ULP` GPU tests, `C2-500` (`>= 444/500` Q4, `>= 455/500` Q38, `0` trunc), `Rashomon K1 vs K8 = 0/8`, and `n=9 bands-2`.

---

## 3. Live `w2-r5` Verification & `w2-r5 -> w2-r6` Profile + Committed Predictions (Before Editing)

### A. `w2-r5` (`2e2be54`) Actual vs Predicted (Tiered Blackwell Live Probes)
- **`0-ULP` GPU tests:** `/tmp/work/cocoon-nv-test test_sm120_w2` passed **`2/2`** on both `RTX 5070 12 GB` (`<redacted-instance>`) and `RTX 5070 Ti 16 GB` (`<redacted-instance>`).
- **Non-empty-SHA Cross-SKU Rashomon `K1xK8` (`enable_thinking=False`):** **`0/8`** on `RTX 5070 12 GB` (`sample=5ae9a8fb1630`) AND **`0/8`** on `RTX 5070 Ti 16 GB` (**exact cross-SKU match `sample=5ae9a8fb1630`**).
- **`R5.2` (`12 GB --max-batch 8`):** Eliminated OOM/429 cleanly; `off B=8` measured `12.26/13.43/10.86 ms` (`591/545/627 agg tok/s`) vs `Basalt v0.11.0 off B=8` (`216/217/437 agg tok/s`).
- **`R5.4` async `stream_aux` `df.ingest_staged_taps`:** `[spec-prof]` verified **`ingest = 0.01 ms`** on `RTX 5070 Ti 16 GB` (`0.10 ms` at `B=8` on `12 GB`).
- **New Bottlenecks Exposed by `COCOON_HYBRID_PROFILE=1` on `w2-r5`:**
  1. **`PLE: NVMe-mmap` Page-Fault Tax (`pack = 1.27–1.55 ms/step` on 16 GB `B=1`, `pack = 4.38–7.95 ms/step` on 12 GB `B=8`):** Allocating all `10,240` experts (`17.0 GiB` `mlock`ed pinned RAM) on `30 GiB` RAM hosts evicted the `19.07 GiB` `PLE` mmap from Linux OS page cache, causing synchronous NVMe page faults on every decode step. Live probe on `RTX 5070 Ti` with `COCOON_PLE_RAM=1` + `--ram-slots 3500` cut `pack` `1.27 ms -> 0.02 ms` (`63×` faster) and improved `B=1 best` prose by `-0.51 ms/tok` and code by `-0.48 ms/tok` even before restoring dynamic VRAM swaps!
  2. **Exclusive RAM `swaps=0` (`warm_fill_ordered` & `victims` filter):** With `num_ram_slots < total_experts`, `warm_fill_ordered` loaded `order[vram_n..]` leaving `ram_slot[og] = -1` for all VRAM experts (`swaps=0`, `+1.42 ms` verify penalty). Loading the coldest `num_ram_slots` experts (`order[total - num_ram_slots .. total]`) + filtering `victims` to `pool.ram_slot[og] >= 0` pins the hottest `total - num_ram_slots` prior experts permanently in VRAM while giving the tail VRAM slots + all cold experts 100% RAM-shadowed dynamic LFU-LRU promotion.
  3. **`scope=0` Short-Prompt Tap Penalty:** On `12/16 GB` tiered cards, `scope=0` (MXF4 on all `m`) improved `ttft_2k` (`m=2048`) by `-12..-15 ms`, but cost `+0.42..1.20 ms/tok` on `B=1 best` (`m=56..70`) due to DFlash2 tap quantization shift. `scope=5` (`m < 1024 -> W4A8`, `m >= 1024 -> MXF4`) captures both wins simultaneously while keeping all `B=1`/`B=8`/`C2-500`/`Rashomon` prompts on `W4A8`.
  4. **`12 GB B=8 best` Silent `mtp_max_b = 4` Clamp:** `R5.2` over-reserved `~1.8 GiB` (`Tier-0 VRAM` fell `4,684 -> 3,988`), then `Paged-KV` greedily allocated `512` blocks (`0.64 GiB`), starving `BatchMtpState` to `mtp_max_b = 4`, so `b = 8 > 4` NEVER speculated on `structured B=8` (and `SpecGovernor` defaulted `max_batch_greedy = 2`, `breakeven_b8 = 5.50`).

### B. Committed `w2-r6` Changes & Predictions (0-ULP / Placement & Calibration Only; Zero `sm_86`/`sm_89` Edits)

| ID | File(s) | Exact Change | Predicted Gain |
|---|---|---|---|
| **R6.1** | `crates/cocoon-engine/src/qwen4.rs` | Partial-shadow exclusive Tier-1 RAM (`warm_fill_ordered` loads `order[total - num_ram_slots .. total]`; `promote_hot_devicemap_experts` filters `victims` to `pool.ram_slot[og] >= 0`); auto-enable `PLE: RAM` + `4,096` Tier-1 RAM slots on `>= 14 GiB` tiered GPUs with `>= 28 GiB` host RAM (`eff_tot_vram >= 14 GiB`, preserves `--vram-budget-mb 10000` placement invariance); on `11..14 GiB` tiered GPUs on `~30 GiB` RAM hosts (`!ple_ram`), size Tier-1 RAM to partial-shadow (`6,144` `B=1` / `6,400` `B=8` = `10.2–10.6 GiB` instead of `17.0 GiB`) so all `19.07 GiB` of `PLE: NVMe-mmap` remains hot in OS page cache. | **RTX 5070 Ti 16 GB:** `pack 1.27 -> 0.02 ms`, `swaps` active (`~986` tail slots), `B=1 best` `pro 3.61 -> ~3.05–3.15 ms`, `cod 3.22 -> ~2.70–2.85 ms`, `str 1.63 -> ~1.48–1.55 ms` (beats `Basalt v0.11.0` `3.45/3.19/1.95` on every cell!). **RTX 5070 12 GB:** cuts `PLE` NVMe page faults on `B=1` & `B=8`, cutting `off B=1` `cod 7.67 -> ~6.4–6.8 ms` (beats `Basalt 7.26 ms`) and `B=8` by `-1..2 ms`. |
| **R6.2** | `crates/cocoon-nv/src/lib.rs`, `crates/cocoon-engine/src/qwen4.rs` | Add `want_w4a8_dense_for_m_shape(m, n, k)` with `scope = 5` (`m < 1024 -> W4A8`, `m >= 1024 -> MXF4`) as default on `11..20 GiB` Blackwell (`>= 20 GiB` stays `0`, `< 11 GiB` stays `1`). | **RTX 5070 Ti 16 GB:** `ttft_2k` `194 -> ~168–174 ms` (beats/ties `Basalt 171.8 ms`) with `0.00 ms` `B=1` regression & `C2-500 >= 446/500`. **RTX 5070 12 GB:** `ttft_2k ~320–325 ms` (beats `Basalt 353.7 / 375.6 ms`). |
| **R6.3** | `crates/cocoon-nv/src/lib.rs` | Gate `W2_Q4` prefill `s8_row_gemm_64m32n` and `hc_prefill_l2_tiled` to `>= 20 GiB` Blackwell (`0-ULP` identical; `< 20 GiB` tiered cards keep faster `w2-r1` prefill). | **RTX 5070 12 GB & 5070 Ti 16 GB:** locks in `-10..-15 ms` prefill win from `W2_Q4=0` A/B without env vars. |
| **R6.4** | `crates/cocoon-engine/src/qwen4.rs`, `crates/cocoon-engine/src/blocks/dflash2.rs` | Tighten `10..18 GiB` `req_mb > 1` `batch_pool_reserve` (`20 MiB` per slot + `192 MiB`), cap tiered `max_batch > 1` `want_blocks` to `max_batch * 32` (`0.32 GiB`) and reserve `BatchMtpState` BEFORE `Paged-KV` so `mtp_max_b == 8` with `~4,400+` Tier-0 VRAM slots; set tiered `B=8` governor `max_batch = df_max_b`, `breakeven_b8 = 3.5` and tiered `B>=5` confidence curve (`slope_k = 0.35`) so `prose`/`code` stay near `off B=8` speed while `structured B=8` speculates cleanly. | **RTX 5070 12 GB `B=8 best`:** `pro ~11.2–12.0 ms (~600 agg)`, `cod ~12.5–13.2 ms (~550 agg)`, `str ~7.5–8.2 ms (~700+ agg)` — closing `Basalt best B=8` (`12.35/474`, `13.82/414`, `8.27/544`) across all 6 `B=8` cells! |

---

## 4. Live `w2-r6` Actual vs Predicted & `w2-r6 -> w2-r7` Committed Plan (Before Editing)

### A. `w2-r6` (`82d5b52`) Smoke Audit (Honest Report)
- **`0-ULP` GPU tests:** `2/2` PASSED on both `RTX 5070 Ti 16 GB` (`0.48s`) and `RTX 5070 12 GB` (`0.51s`).
- **`R6.2` (`scope=5`) + `R6.3` (`W2_Q4` prefill gate) CONFIRMED WINS:**
  - `RTX 5070 12 GB` `ttft_2k` dropped to **`313.6 ms`** (`-40..-62 ms` ahead of `Basalt 353.7 / 375.6 ms`).
  - `RTX 5070 Ti 16 GB` `off B=1` dropped to **`4.909 / 4.930 / 4.426 ms`**, `ttft_2k` dropped `-14 ms` (`194 -> 180.2 ms`).
- **`R6.4` (`12 GB mtp_max_b=8`) CONFIRMED:** `best_b8` booted cleanly (`4,139` VRAM slots, `237` KV blocks = `0.30 GiB`, zero OOM, `spec-prof cyc=48` at `B=8`).
- **`R6.1` (Partial-shadow `6,144/6,400` Tier-1 RAM) FAILED HYPOTHESIS & ROOT-CAUSED:**
  - Freezing `4,096` `HOT_ORDER` VRAM slots (`ram_slot[og] < 0`) left only `627` swappable slots on `12 GB B=1` (`299` on `12 GB B=8`, `3,014` on `16 GB`). Once filled, dynamic LFU-LRU promotion stalled at `swaps=0`, inflating `cold_exp` (`207..367/step`) and pushing `verify` `11 -> 23 ms` (`12 GB`) and `6.11 -> 8.06 ms` (`16 GB`).
  - **Root cause of `PLE: NVMe-mmap` `pack = 1.03–6.56 ms` exposed in `qwen4.rs:418,512,662`:**
    1. Linux `try_mmap_readonly` omitted `madvise(MADV_RANDOM)`, triggering `128 KiB` (`32×`) kernel readahead per random `128`-byte PLE lookup.
    2. `prefetch_mmap_ranges` issued `16..32,768` serial `madvise(MADV_WILLNEED)` syscalls per step (`mmap_lock` contention + readahead amplification).
    3. Cold mmap misses were fetched serially on 1 CPU thread (`QD=1`) instead of parallel (`QD=8`).

### B. Committed `w2-r7` Changes & Predictions (`0-ULP` Exact; Zero `sm_86`/`sm_89` Edits)

| ID | File(s) | Exact Change | Predicted Gain |
|---|---|---|---|
| **R7.1** | `crates/cocoon-engine/src/qwen4.rs` | Restore full inclusive `10,240`-slot Tier-1 RAM auto-sizing (auto-enable `PLE: RAM` only when `avail_ram >= total_ple_bytes + total_main_expert_bytes + 4 GiB`, keeping 100% of VRAM slots dynamically swappable on `30 GiB` hosts). | Restores `verify = 6.11 ms` on `5070 Ti` and `4.48 / 4.51 / 2.45 ms` (`B=1`) + `12.26 / 13.43 / 10.86 ms` (`B=8`) baseline on `5070 12 GB`. |
| **R7.2** | `crates/cocoon-engine/src/qwen4.rs` | Optimize `PLE: NVMe-mmap` on Unix (`0-ULP` byte-exact): (a) call `madvise(ptr, len, MADV_RANDOM)` once inside `try_mmap_readonly` (`32×` less disk read amplification); (b) remove per-miss `madvise(MADV_WILLNEED)` syscall loop on Unix; (c) fetch cold mmap misses in parallel across up to 8 threads via `std::thread::scope` (`QD=8` NVMe + zero mutexes during reads, deterministic cache insert order). | **RTX 5070 Ti 16 GB:** `pack` `1.25 -> ~0.15–0.25 ms`, `ttft_2k` `180 -> ~155–168 ms` (beats `Basalt 171.8 ms`), `best B=1` `pro ~3.10–3.25 ms`, `cod ~2.75–2.90 ms`, `str ~1.48–1.55 ms` (beats `Basalt 3.45 / 3.19 / 1.95 ms` across every cell!). **RTX 5070 12 GB:** cuts `pack` by `4–8×` on `B=1` & `B=8`, `ttft_2k ~295–305 ms`, `off B=1` `< 6.9 ms` on all 3 workloads, `best B=1` `< 4.3 / 4.2 / 2.3 ms`, and `best B=8` `str` `< 8.27 ms` with `pro`/`cod` beating `Basalt B=8`! |

---

## 5. Live `w2-r7` Actual vs Predicted & `w2-r7 -> w2-r8` Committed Plan (Before Editing)

### A. `w2-r7` (`fa8e987`) Smoke Audit (Honest Report)
- **`R7.1` (full `10,240` inclusive RAM) CONFIRMED:** Restored full dynamic VRAM promotion on both GPUs (`5070 Ti` `verify 8.06 -> 6.37 ms`, `str 1.633 ms (521 agg)` vs Basalt `1.95 (410)`; `5070 12 GB` `verify 23.07 -> 10.15 ms`, `B=1 best 4.615/4.725/2.409 ms`, `B=8 off 12.375/14.282/10.999 ms (593/513/647 agg)`).
- **`R7.2` (`MADV_RANDOM` + 8-thread parallel miss fetch):** Cut `12 GB B=8` `pack` `6.56 -> 1.07 ms` (`6.1×`), but `5070 Ti` `B=1` `pack` remained `1.32 ms` (and `12 GB` `B=1` `0.69 ms`) because `17.0 GiB` of `mlock`ed inclusive Tier-1 RAM leaves only `~11 GiB` of OS page cache for the `19.07 GiB` `PLE` mmap, forcing live random NVMe reads on every decode step.
- **Remaining exact gaps vs live `Basalt v0.11.0`:**
  - `RTX 5070 Ti 16 GB`: `ttft 184.5 vs 172.1 ms` (`+12.4 ms`), `pro.B=1 3.681 vs 3.45 ms` (`+0.23 ms`), `cod.B=1 3.323 vs 3.19 ms` (`+0.13 ms`) — **100% explained by `pack = 1.32 ms`!**
  - `RTX 5070 12 GB`: `off.B=1 cod 7.896 vs 7.26 ms`, `best.B=1 cod 4.725 vs 4.64 ms`, `best.B=8 str 11.71 vs 8.27 ms` (`slope_k=0.35` prevented `k=5..7` on `structured B=8`).

### B. Committed `w2-r8` Changes & Predictions (`0-ULP` Exact; Zero `sm_86`/`sm_89` Edits)

| ID | File(s) | Exact Change | Predicted Gain |
|---|---|---|---|
| **R8.1** | `crates/cocoon-engine/src/qwen4.rs` | Support partial-shard `PLE: RAM` (`0..=128` shards pinned in RAM; remaining shards backed by `256 MiB` `PleRowCache` + `MADV_RANDOM` parallel mmap). | Zero NVMe page faults for pinned shards (`pack 1.32 -> 0.02 ms` at `128/128` on 16 GB; `80–85%` reduction on 12 GB). |
| **R8.2** | `crates/cocoon-engine/src/qwen4.rs` | Implement race-free **2-way exclusive VRAM ↔ RAM swap** (`DtoH` victim `slot -> spare_rs` + `HtoD` `c_rs -> slot` on `dma_stream`, recycling `c_rs` into `free_ram_slots`) so `Tier-0 VRAM` + `Tier-1 RAM` form an exact disjoint partition (`0` duplicated experts in `mlock` RAM!) while keeping **100% of VRAM slots dynamically swappable** (`0-ULP` exact). | Frees `10.6 GiB` (`16 GB`) / `7.0 GiB` (`12 GB`) of `mlock` RAM with ZERO loss of VRAM cache hit rate (`verify = 6.11 ms` preserved!). |
| **R8.3** | `crates/cocoon-engine/src/qwen4.rs` | Auto-size exclusive `Tier-1 RAM` + `ple_ram_shards` (`128/128` full `PLE: RAM` + `3,840` RAM slots on `16 GB` `30 GiB` hosts with `~3.5 GiB` free OS RAM; `100–108/128` `PLE: RAM` + `6,016–6,784` RAM slots on `12 GB` `30 GiB` hosts with `~3.0 GiB` free OS RAM; disabled on `<11 GiB` / `--vram-budget-mb` sweeps). | **RTX 5070 Ti 16 GB:** `pack 1.32 -> 0.02 ms`, `ttft ~162–168 ms` (beats Basalt `171.8`), `best B=1` `pro ~3.10`, `cod ~2.80`, `str ~1.48 ms` (sweeps Basalt `3.45/3.19/1.95`). **RTX 5070 12 GB:** cuts `off B=1` `cod 7.90 -> ~6.7 ms` (beats Basalt `7.26`), `best B=1` `cod 4.72 -> ~4.2 ms` (beats Basalt `4.64`), `B=8` `-1..2 ms`. |
| **R8.4** | `crates/cocoon-engine/src/blocks/dflash2.rs`, `crates/cocoon-engine/src/qwen4.rs` | Calibrate wide-tiered `B>=5` `slope_k = 0.18` and `breakeven_b8 = 3.2` so `structured B=8` runs full `k=5..7` while `prose`/`code` cool down cleanly. | **RTX 5070 12 GB `B=8 best`:** `str` `< 8.27 ms` (`> 650 agg`), `pro`/`cod` beating `Basalt best B=8`. |

---

## 6. Live `w2-r9` Actual vs Predicted & `w2-r9 -> w2-r10` Committed Plan (Before Build)

### A. `w2-r9` (`45127a4`) Smoke Audit (Honest Report)
- **RTX 5070 Ti 16 GB (`w2-r9` live smoke, `128/128 PLE: RAM`, `7,110/7,417` VRAM slots):**
  - **CONFIRMED BREAKTHROUGH:** `pack` dropped `66×` (`1.32 -> 0.02 ms`), `swaps = 27..32` active!
  - `off_b1`: `4.617 (206) / 4.708 (202) / 4.653 (203)` vs live `Basalt v0.11.0 off` (`5.51 / 5.37 / 5.24 ms`) — **6/6 decode cells won (`-11%` to `-16%` TPOT, `+19%` to `+61%` AGG)!**
  - `best_b1`: `3.198 (291) / 3.060 (299) / 1.689 (506)` vs live `Basalt v0.11.0 best` (`3.45 / 3.19 / 1.95 ms`) — **6/6 decode cells won!**
  - **Two remaining bottlenecks exposed by live profile:**
    1. `cur_prom = 1.97 ms (swaps=32)` synchronous CPU+GPU stall in `promote_dma_mailbox_misses` (`sync_stream(self.stream) + DtoH + DtoD/HtoD + sync_stream(dma_stream)`) on every cycle.
    2. `ttft_2k = 180.0 / 180.6 ms` vs live `Basalt v0.11.0` `171.8 / 172.1 ms` (`+8 ms`, compute-bound on `Gen5 x16`: `off_b1` `7,417` slots and `best_b1` `7,110` slots gave identical `180 ms` despite `519 MB` PCIe difference; `W2_Q4` prefill kernels were gated off for `< 20 GiB`).
- **RTX 5070 12 GB (`w2-r9` live smoke on `Gen4 x16` vs live same-machine `Basalt v0.11.0`):**
  - Live `Basalt v0.11.0` on same `Gen4 x16` host:
    - `off`: `ttft 343.0 ms` | `B=1`: `6.93(102) / 6.88(99) / 6.31(135)` | `B=8`: `12.31(187) / 13.27(182) / 10.62(419)`
    - `best`: `ttft 359.2 ms` | `B=1`: `4.42(182) / 4.48(175) / 2.36(288)` | `B=8`: `11.61(503) / 13.44(441) / 8.02(540)`
  - `w2-r9` beat `Basalt` on `ttft_2k` (`315.3 / 327.1 ms`, `-8.1% / -8.9%`) and `off B=8 agg` (`533 / 441 / 555`, up to `2.85×` ahead), **but trailed on decode `tpot_ms` (`best B=1 5.12/5.87/3.33`, `off B=1 8.66/8.25/8.53`, `best B=8 15.22/20.26/13.79`)** for three exact profiled reasons:
    1. `cur_prom = 2.48–3.05 ms (swaps=32)` synchronous stall on every speculative cycle (`22–26%` of total decode time!) + `32`-expert churn evicting hot experts (`code` Rep 1 `4.378 ms` -> Rep 2 `6.234 ms`).
    2. `promote_mapped_experts_vram` throttled `prefill_boundary` `excl_cap` to `48` (vs `1,536` inclusive), leaving `off_b1` still warming across Reps 0–2 (`9.25 -> 8.66 -> 7.11 ms`) while Basalt finished warming on Rep 0 (`13.58 -> 6.93 -> 6.73 ms`).
    3. `best_b8` over-reserved `~190 MiB` in `batch_pool_reserve` (`VRAM 9.97 GiB`, `4,139` slots) and `6,528` RAM slots (`~108/128 PLE` -> `pack = 1.64 ms`).

### B. Committed `w2-r10` Changes & Predictions (`0-ULP` Exact; Zero `sm_86`/`sm_89` Edits)

| ID | File(s) | Exact Change | Predicted Gain |
|---|---|---|---|
| **R10.1** | `crates/cocoon-engine/src/qwen4.rs` | Make 2-way exclusive VRAM ↔ RAM swaps **100% non-blocking async** via `pool.pending_excl_swaps` on `pool.dma_stream` (`ev_prom_evict` -> `DtoH` -> `DtoD/HtoD` -> `ev_prom_done`), committed in `finish_pending_promote_for_dma_mb` and `poll_mapped_promote` (which always syncs `ev_prom_done` when `pending_excl_swaps` is non-empty -> 100% race-free, `0-ULP` exact). Cap decode `excl_cap` to `16` (hidden completely behind `0.85–1.80 ms` `dflash2.propose` without cache churn) and raise `prefill_boundary` `excl_cap` to `128` for fast Rep-0 warmup. | **RTX 5070 Ti 16 GB:** `cur_prom` `1.97 -> 0.02 ms`, `best B=1` drops to `~2.75 / 2.65 / 1.48 ms` (`+18–25%` ahead of Basalt). **RTX 5070 12 GB:** `cur_prom` `2.7 -> 0.02 ms`, `off B=1` `< 6.8 ms` (`> 135 agg`), `best B=1` `~4.0 / 4.2 / 2.2 ms` (beats Basalt `4.42 / 4.48 / 2.36`), `off B=8` `~11.5 / 12.8 / 10.2 ms` (`~600 agg`). |
| **R10.2** | `crates/cocoon-engine/src/qwen4.rs` | Tighten `12 GB` `B>1` `batch_pool_reserve` (`~190 MiB` reclaimed -> `+115` VRAM slots) and `12 GB` `ple_ram_shards` budget (`est_vram_slots=4200`, `os_res=1.75 GiB` -> `+6` more pinned PLE shards in RAM). | Cuts `12 GB best_b8` cold expert misses & `pack` latency (`1.64 -> ~0.8 ms`), targeting `< 11.5 / 13.3 / 8.0 ms` and `> 520 / 450 / 560 agg` (beating `Basalt best B=8`). |
| **R10.3** | `crates/cocoon-nv/src/lib.rs` | Re-enable `0-ULP`-proven `W2_Q4` prefill-only paths on `>= 11 GiB` `sm_120`: `s8_row_gemm_64m32n_k128_2s`, `hc_prefill_l2_tiled`, and `rmsnorm_gated_sigmoid_nvfp4_boost` for `rows >= 2048` (`m >= 64` prefill only; `B=1/B=8` decode untouched). | Cuts `2K` TTFT compute on `RTX 5070 Ti` (`180 -> ~170–174 ms`) and `RTX 5070 12 GB` (`315 -> ~305 ms`), zero decode regression. |

---

## 7. Live `w2-r10` Actual vs Predicted & `w2-r10 -> w2-r11` Committed Plan (Before Build)

### A. `w2-r10` (`849ee26`) Live Audit & A/B Findings (Honest Report)
- **RTX 5070 Ti 16 GB (`w2-r10` live smoke + A/B):**
  - `R10.1` (`cur_prom` `1.97 -> 0.11 ms`, `18×` reduction) + `R10.3` (`W2_Q4` prefill `ttft_2k` `180.0 -> 176.29 ms`, `-3.7 ms`) **CONFIRMED!** All 12 decode cells (`off` & `best` `B=1`) sweep live `Basalt v0.11.0` (`best`: `3.195(293) / 3.075(300) / 1.721(500)` vs Basalt `3.45(247) / 3.19(264) / 1.95(410)`).
  - Live A/B proved `scope=5` (`MXF4` at `m >= 1024`) beats `scope=1` (`W4A8`) by `-16.5 ms` on `2K` TTFT (`176.3` vs `192.7–195.9 ms`).
- **RTX 5070 12 GB (`w2-r10` live smoke + inclusive `COCOON_PLE_RAM=0` A/B):**
  - **CRITICAL DISCOVERY:** On `12 GB` (`46%` VRAM), exclusive RAM (`5,888` slots) regressed `verify` `10.15 -> 12.71 ms` (`best_b1` `4.95/6.00/4.18`, `off_b1` `8.52/8.25/8.41`, `off_b8` `13.57/16.22/12.61`) because `12 GB` requires zero-PCIe GDDR7 `DtoD` promotion of `96` experts/cycle!
  - Live `COCOON_PLE_RAM=0` (full `10,240` inclusive RAM) A/B on `w2-r10` IMMEDIATELY jumped to:
    - `off_b1`: `ttft 315.8` | `7.145(136) / 7.887(122) / 7.080(131)` (beats Basalt `off` `ttft 343.0` and `agg 102/99`)
    - `best_b1`: `ttft 323.9` | `4.607(190) / 4.666(180) / 2.486(304)` (beats Basalt `best` `ttft 359.2` and ALL 3 `agg 182/175/288`, only `0.12–0.18 ms` from `tpot` BEFORE `PLE: RAM`!)
    - `off_b8`: `ttft 337.7` | `12.413(588) / 13.350(549) / 10.678(652)` (`1.56–3.14×` ahead of Basalt `off B=8 agg 187/182/419` and within `0.05–0.10 ms` of `tpot` BEFORE `PLE: RAM`!)
  - `R10.2` (`112 MiB` tail reserve) was too tight on `12 GB best_b8` (`kv_blocks` dropped `237 -> 81`).

### B. Committed `w2-r11` Changes & Predictions (`0-ULP` Exact; Zero `sm_86`/`sm_89` Edits)

| ID | File(s) | Exact Change | Predicted Gain |
|---|---|---|---|
| **R11.1** | `crates/cocoon-engine/src/qwen4.rs` | Split `11..14 GiB` (`12 GB`) vs `>= 14 GiB` (`16 GB`) RAM/PLE policy: `>= 14 GiB` keeps disjoint exclusive VRAM+RAM + `128/128` `PLE: RAM` (`excl_cap=24`); `11..14 GiB` keeps **FULL `10,240` inclusive Tier-1 RAM** (`96`-expert zero-PCIe `DtoD`!) **PLUS pins `~64–70/128` `PLE: RAM` shards** in remaining host RAM (`3.0 GiB` OS headroom). | **RTX 5070 12 GB:** cuts `pack` `> 55%` (`0.69 -> ~0.25 ms` `B=1`, `1.07 -> ~0.45 ms` `B=8`) while preserving `verify = 10.15 ms` -> flips `best B=1` (`~4.35/4.40/2.28 ms`), `off B=8` (`~11.9/12.9/10.2 ms`), and `off B=1` cleanly ahead of `Basalt v0.11.0`. |
| **R11.2** | `crates/cocoon-engine/src/qwen4.rs` | Restore `12 GB B=8` `batch_pool_reserve` (`kv_blocks >= 224`) and set `12 GB B=8` `breakeven_b8 = 2.40` (was `3.2`) so `structured B=8` stays speculative while `prose`/`code` cool down cleanly. | Restores full `15K` KV capacity on `12 GB best_b8` and unlocks speculative `structured B=8`. |
| **R11.3** | `crates/cocoon-nv/src/lib.rs` | Raise `mxf4_xq2_cap` on `>= 14 GiB` (`16 GB` Blackwell) from `64 * 24576` (`0.84 MiB`) to `2176 * 8192` (`9.56 MiB`, 5 expert slots) for single-pass `2K` prefill SwiGLU->Down ping-pong. | Cuts `RTX 5070 Ti` `2K` TTFT (`176.3 -> ~171–173 ms`), closing the last `~4 ms` gap to `Basalt v0.11.0` (`171.8 ms`). |

---

## 8. Live `w2-r11` Verification & `w2-r11 -> w2-r12` Profile + Committed Predictions (Before Editing)

### A. `w2-r11` (`a789be8`) Live Profiles Across All 3 Blackwell Tiers (Honest Report)
1. **Cross-SKU `0-ULP` & `C2-500` Confirmed Live:**
   - `RTX 5070 Ti 16 GB` (`<redacted-instance>`) AND `RTX 5070 12 GB` (`<redacted-instance>`) produced **identical `combined_sha = 0071062b91df6deb`** across `2,560` positions (`40 x 64`) AND **identical `C2-500 = 447/500 (89.40%, 0 trunc)`** AND **identical non-empty `Rashomon 0/8` (`sample=570811d8ce51`)**.
   - `RTX 5090 32 GB` (`<redacted-instance>`, `575W/575W`, `driver=595.91.07`): `Qwen4` `placement_invariance 0/2,560`, `D3 drift 0.170%`, `off` swept `Basalt v0.11.0` (`0` behind: `ttft 76.8 vs 83.5 ms`, `pro 2.95 vs 3.44 ms`, `cod 2.95 vs 3.13 ms`, `str 2.95 vs 2.92 ms` tie), `best` swept ALL 6 `agg_tok_s` cells vs `Basalt v0.11.0` (`417/508/774` & `1464/1490/2432`). `Qwen3.8` `C2-500 455/500 (0 trunc)`, `Rashomon 0/8` vs Basalt `1/8`, `D3 drift 0.058%`, `ttft 164.6 ms` (down `-18.3 ms` from `182.9 ms`), `B=8 best` swept ALL 6 cells vs `Basalt v0.11.0`.
2. **Exact Remaining Gaps Exposed by `COCOON_PROFILE=kernels` & `COCOON_SPEC_PROF=1`:**
   - **`RTX 5070 Ti 16 GB` (`Qwen4`, Rounds 0–3):** Sweeps ALL decode cells (`off` +8.6–17.5%, `best prose` `313.8 vs 301.9` +3.9%, `best code` `326.8 vs 330.9` tie `1.012x`), ONLY `ttft_2k` trails by `6.5 ms` (`178.5 vs 171.8 ms`). **Root cause (`qwen4.rs:10773`):** `stage_banks = 2` (`96` slots) prefetches only `stage_banks - 1 = 1` bank (`48` of `~72` cold experts/layer), leaving `~24` cold experts stalling after `sync_stream` on all 40 layers (`~27 ms` unhidden PCIe DMA).
   - **`RTX 5070 12 GB` (`Qwen4`):** `R11.2` (`breakeven_b8 = 2.40`) kept `B=8` DFlash2 active on prose, causing cold-expert PCIe fanout (`34.65 tok/s` vs `off_b8` `80.96 tok/s`, and even `breakeven_b8 = 3.2/3.5` measured `13.85–29.50 ms` vs `off_b8 11.73/13.10/10.75 ms`, `596/555/648 agg`). Also `run_wave2_blackwell.py:273` gave `llama.cpp` `-c 16384 -np 8` (`2048`/slot < `2146` `ttft_2k` prompt).
   - **`RTX 5090` (`Qwen3.8`):** `COCOON_PROFILE=kernels` on `q38_verify_b1_k7_m8` (`13.228 ms`) & `q38_verify_b1_k15_m16` (`14.490 ms`) revealed **`q4_bf16_gemm_ab_pair_f32` (`n=48`, only `47 MB` total weights!) burning `1.478 ms` (`10.56%`) at `M=8` and `1.609 ms` (`10.45%`) at `M=16`**, because it launches `24` CTAs × `M` rows and re-reads weights `M` times (and at `M=1` uses only `24/170` SMs!). Also `R5.5` disabled `dual_bs` on `sm_120`, forcing `M=16` (`14.49 ms`) on prose/code; live A/B `COCOON_Q38_DUAL_BS=1` immediately cut `code B=1` `4.27 -> 3.54 ms` (beating Basalt `3.69 ms`!) and `prose` `4.97 -> 4.70 ms`.
   - **`RTX 5090` (`Qwen4`):** `verify_b1_k5_m6` (`6.853 ms`) & `decode_b8` (`6.356 ms`) run `130` separate `sm120_quant_f32_to_nvfp4_g16_boost` launches (`0.460 ms`) because `W2_Q4` `_qout` kernels are gated to `m >= 16`; `select_confidence_verify_k_ex` also allows `k=0` (discarding an already-computed `1.0 ms` draft) and skips `k=4, 6`.

### B. Committed `w2-r12` Changes & Predictions (`0-ULP` Exact; Zero `sm_86`/`sm_89` Edits)

| ID | File(s) | Exact Change | Predicted Gain |
|---|---|---|---|
| **R12.1** | `crates/cocoon-engine/src/qwen4.rs` | In `run_moe_block_staged_dma_prefill` (`L10773`): when `cands.len() <= stage_batch * stage_banks` (true on all `16 GB` cards: `~72 <= 96`), set `eff_prefetch = stage_banks` (`2`) so 100% of layer `l+1` cold experts prefetch asynchronously across both banks (`0-ULP`). | **RTX 5070 Ti 16 GB:** `ttft_2k` `178.5 -> ~158–166 ms` (`-12..-20 ms`), beating `Basalt v0.11.0` (`171.8 ms`) and closing the entire `5070 Ti` row at **`0 behind`**. |
| **R12.2** | `crates/cocoon-engine/src/qwen4.rs`, `benchmarks/repro/rented/run_wave2_blackwell.py` | On tiered `11..14 GiB` (`12 GB`), default `df_max_b = 1` (`df_streams = 2`, returning `~500 MiB` / `+320` expert slots to `B=8` Tier-0 VRAM, overridable via `COCOON_DFLASH2_MAX_BATCH`) so `B=1` keeps `218/214/410+ tok/s` DFlash2 and `B=8` runs zero-overhead `off_b8`. Fix `llama_ctx = 32768` for `include_b8`. | **RTX 5070 12 GB:** `best B=8` recovers `28.8 -> ~11.4 ms` prose (`+2.5x`), `16.5 -> ~12.8 ms` code, `13.8 -> ~10.4 ms` struct (`~610/565/665 agg` vs `Basalt 503/441/540`). |
| **R12.3** | `crates/cocoon-nv/src/ptx_sm120_w2_q4.rs`, `crates/cocoon-nv/src/lib.rs`, `crates/cocoon-engine/src/qwen38.rs` | Add Blackwell-only `0-ULP` `sm120_w2_bf16_ab_pair_bn1_bm8_f32` (`Grid=(na+nb, ceil(M/8), 1)`, `96` CTAs on Q38 vs `24`, reads `W` once per 8 tokens, fast `M=1` path, bit-identical `(w0+w1)+(w2+w3)` reduction, unit-tested `0-ULP` vs `q4_bf16_gemm_ab_pair_f32`). Restore `dual_bs = true` default on `sm_120` in `qwen38.rs`. | **RTX 5090 Qwen3.8:** `ab_pair` `1.48–1.61 -> ~0.22–0.28 ms` (`-1.25 ms` at `M=8/16`, `-0.55 ms` at `M=1`) -> `off B=1` `10.42 -> ~9.85 ms` (beats Basalt `10.00`), `off B=8` `11.99 -> ~10.75 ms` (beats Basalt `11.44`), `best B=1` `code ~3.10 ms`, `str ~1.65 ms`, `prose ~3.95 ms`. **Qwen4 bonus:** `-0.12..-0.35 ms` across `M=1..64`. |
| **R12.4** | `crates/cocoon-nv/src/lib.rs`, `crates/cocoon-engine/src/blocks/dflash2.rs` | Add `COCOON_SM120_W2_Q4_MIN_M` env knob (default `16`) on `hc_up_gate_qout` & `rtr_shgu_qout` for safe live A/B on `M=2..8` (`-0.42 ms` from eliminating `121/130` quant launches). In `select_confidence_verify_k_ex`, when `b <= 1 && b1_slope_override.is_some()`, evaluate `1..=max_k` (never discard already-computed `1.0 ms` draft to `k=0`; include `k=4, 6`). | **RTX 5090 Qwen4:** eliminates wasted `k=0` draft drops + `-0.15 ms` from `ab_pair` -> `best B=1` closes the last `0.03–0.17 ms` gap to `Basalt v0.11.0`. |

---

## 9. Live `w2-r12` Actual vs Predicted & `w2-r12 -> w2-r13` Profile + Committed Predictions (Before Editing)

### A. `w2-r12` (`f17acb6`) Live Verification & Profiles (Honest Report)
1. **`RTX 5070 Ti 16 GB` (`<redacted-instance>`, `w2-r11` complete `n=9` + `w2-r12` smoke + `COCOON_PROFILE=kernels`):**
   - Complete `w2-r11` 9-round bands-2 (`D3 drift = 0.022%`, `C2 447/500`, `placement 0/2560`, `Rashomon 0/8`): **33/35 AHEAD, 1 UNST_OK (`best code tpot 3.06 vs 3.02 = 1.0129x`), ONLY `ttft_2k_ms` behind (`179.35 vs 171.52 ms` off; `178.63 vs 172.19 ms` best — `6.4–7.8 ms` gap).**
   - `R12.1` (`eff_prefetch = stage_banks` when `stage_banks == 2`): **REGRESSED** `ttft_2k` `+37 ms` (`179 -> 217.28 ms` off / `216.16 ms` best) because using both banks for prefetch destroyed ping-pong double-buffering. With `COCOON_STAGE_PREFETCH_BANKS=1`, `ttft_2k` returned to `179.36 ms` (`[187.1, 176.22, 179.36]`).
   - `COCOON_PROFILE=kernels` on `prefill_m2146` (`wall_ms = 187.864`, `sum_kernel_ms = 162.775`, **`gap_ms = 25.089 ms`**) + `COCOON_STAGE_PROF=1` (`tot_pcie_mb = 3,569 MB`, `~53–72` cold experts/layer) proved why: `stage_banks = 2` (`96` slots) prefetches only `1` bank (`48` experts), leaving overflow cold experts stalling `gap_ms = 25.09 ms` at layer entry!
2. **`RTX 5070 12 GB` (`<redacted-instance>`, `w2-r12` live `n=9` in progress):**
   - `R12.2` (`df_max_b = 1` + `llama_ctx = 32768`) booted clean `dirty=false`, passed `0-ULP` cross-SKU parity (`combined_sha = 0071062b91df6deb` identical to `5070 Ti`), `placement 0/2560`, `Rashomon 0/8`, and is running Rounds 1–9 cleanly (unaffected by `R12.1`/`R12.4`).
3. **`RTX 5090 32 GB` (`<redacted-instance>`, `w2-r12` smoke + `COCOON_DECODE_PROF=kernels`):**
   - `R12.3`: `0-ULP` GPU test passed for all 18 Blackwell kernels (`0.57s`). `dual_bs = true` immediately cut `Qwen3.8 B=1 best code` `4.27 -> 3.56 ms` (beating Basalt `3.69 ms`!) and `prose 4.97 -> 4.50 ms`. `ab_pair` A/B (`AB=1` vs `AB=0`) showed `0.00 ms` net wall diff (`11.99 vs 11.99 ms`) because `qwen38.rs` launches `ab_pair` asynchronously on `stream_aux` overlapped with `in_proj_qkv+z`!
   - `R12.4`: `COCOON_SM120_W2_Q4_MIN_M=2` regressed `Qwen4 B=1` (`2.33/1.85/1.21` vs `2.31/1.83/1.20` — keep `16`). `full_vram_b1_dense_grid` regressed `Qwen3.8 str` (`1.92 -> 2.28 ms`) and `Qwen4` (`2.26/1.12 -> 2.31/1.20`) — revert!
   - **`COCOON_DECODE_PROF=kernels` on `q38_decode_b1` & `q38_decode_b8` EXPOSED THE REAL `RTX 5090 Qwen3.8` BOTTLENECK:**
     - `sm120_mxf4_sk8_swiglu_bm8_bn16_f32`: `4.524 ms (34.9%)` = only `1,418 GB/s` (vs `1,686 GB/s` on `lm_head`!)
     - `sm120_mxf4_sk16_dec_bm8_bn16_f32`: `3.078 ms (23.8%)` = only `1,254 GB/s`
     - `sm120_mxf4_sk8_multi3_bm8_bn16_f32`: `2.046 ms (15.8%)` = only `1,295 GB/s`
     - **Root cause in `ptx_sm120_fast22.rs` / `ptx_sm120_fast23.rs`:** ALL THREE inner K-loops reuse `%v0..%v3` and run `emit_quad_transpose_4x4` immediately after EACH `ld.global.nc`, serializing 4–7 independent global memory round-trips per K-iteration! Live A/B confirmed `sk16 (10.40) < sk8 (10.45) < sk4 (11.24 ms)`, proving HBM latency-hiding is the dominant bottleneck.

### B. Committed `w2-r13` Changes & Predictions (`0-ULP` Exact; Zero `sm_86`/`sm_89` Edits; Zero Shared-File Edits)

| ID | File(s) | Exact Change | Predicted Gain |
|---|---|---|---|
| **R13.1** | `crates/cocoon-engine/src/qwen4.rs` | Revert broken `R12.1` (`eff_prefetch = stage_banks - 1`). On `>= 14 GiB` Blackwell (`sm_120+`, `num_vram_slots >= 5000`), allocate `scratch_vram_slots = 144` (`3 banks x 48` experts; `stage_d_ptrs/ev` already sized for 4 banks!) costing only `48` of `7,410` slots (`0.65%`) while letting `eff_prefetch = 2` banks (`96` experts) prefetch **100% of layer `l+1` cold experts (`~53–72`)** AND keeping Bank 2 completely free for ping-pong double buffering (`0-ULP`). | **RTX 5070 Ti 16 GB:** cuts `gap_ms` (`25.1 -> ~8–12 ms`) -> `ttft_2k` drops from `179.35 -> ~162–168 ms` (`-11..-17 ms`), beating `Basalt v0.11.0` (`171.5 ms`) on BOTH `off` and `best` and closing the `5070 Ti` row at **`0 behind / 0 trailing`**! |
| **R13.2** | `crates/cocoon-engine/src/blocks/dflash2.rs` | Revert `R12.4` `full_vram_b1_dense_grid` back to `&[0, 1, 2, 3, 5, 7, 11, 15]`. | **RTX 5090:** restores `Qwen3.8 best str` (`2.28 -> ~1.92 ms`) and `Qwen4 best1` (`2.31/1.20 -> ~2.26/1.12 ms`). |
| **R13.3** | `crates/cocoon-nv/src/ptx_sm120_w2_q38.rs`, `crates/cocoon-nv/src/lib.rs` | Add 6 Blackwell-only (`sm_120a`, gated `compute_capability.0 >= 12`, kill-switch `COCOON_SM120_W2_ILP=0`) `0-ULP` ILP-batched-load MXF4 kernels (`sm120_w2_mxf4_sk8_swiglu_ilp_bm{8,16}_bn16_f32`, `sm120_w2_mxf4_sk16_dec_ilp_bm{8,16}_bn16_f32`, `sm120_w2_mxf4_sk8_multi3_ilp_bm{8,16}_bn16_f32`) that issue ALL `W_row0/1 + SFA + X + XS` loads back-to-back (`ld.global.cs` on streaming weights) before any `emit_quad_transpose_4x4`, preserving exact MMA & tree-reduction order (`0-ULP` GPU unit-tested). | **RTX 5090 Qwen3.8:** eliminates 4–6 serialized HBM load stalls/iter -> `off B=1` `10.40 -> ~9.6–9.9 ms` (beats Basalt `10.00 ms`!), `off B=8` `11.99 -> ~11.1–11.4 ms` (beats Basalt `11.44 ms`!), `best B=1` drops `-0.3..-0.5 ms` across prose/code/str. **Qwen4 bonus:** `-0.10..-0.25 ms` on `multi3` & `sk8_dec`. |

---

## 10. Live `w2-r14` Actual vs Predicted & `w2-r14 -> w2-r15` Discovery + Prediction (Before Editing)

### A. `w2-r14` (`d3c87d9`) Live Verification (Honest Report)
1. **`RTX 5070 Ti 16 GB` (`<redacted-instance>`, `R13.1` 3-bank A/B + `stage-prof` BREAKTHROUGH):**
   - `R13.1` (3 banks = `144` slots, prefetching `2` banks = `72` experts/layer) **REGRESSED** `ttft_2k` from `177.57 ms` (`2` banks = `48` prefetched/layer) -> **`235.05 ms` (`+57.5 ms` slower!!)**, proving a direct linear penalty of `~+2.4 ms` per unnecessary prefetched expert/layer!
   - `COCOON_STAGE_PROF=1` on `2bank_pfb1` (`177.57 ms`) revealed the root cause: on `16 GB` (`7,410/10,240 = 72.4%` VRAM-hot), each layer actually routes only **`cold_e = 6..22` cold experts (`10..37 MB`)** while running **`~375` VRAM-resident expert tiles (`~0.9 ms` compute)** — yet `4b` blindly prefetched **`48` experts/layer (`tot_pcie_mb = 3,569 MB`, 2×–8× wasted PCIe DMA!)**.
   - Disabling staged DMA entirely (`no_sdma`) regressed to `415–548 ms` (proving GDDR7 staged GEMM is essential, only the blind `48`-expert prefetch is bloat!).
2. **`RTX 5090` (`<redacted-instance>`, `R13.2` + `R13.3`):**
   - All **24/24** Blackwell kernels passed `0-ULP` GPU bit-identity (`0.60s`).
   - `R13.3` (`ILP` + `ld.global.cs`): **IMPROVED** `Qwen3.8 off B=8` (`12.23/12.11/11.99 -> 12.11/12.02/11.90`, `-0.10 ms`) and `Qwen4 off B=1` (`2.94 -> 2.93 ms`), but slightly regressed `Qwen3.8 off B=1` (`10.40 -> 10.48 ms`, `+0.08 ms`) from extra register pressure at `M=1`.

### B. Committed `w2-r15` Changes & Predictions (`0-ULP` Exact; Zero `sm_86`/`sm_89` Edits)

| ID | File(s) | Exact Change | Predicted Gain |
|---|---|---|---|
| **R15.1** | `crates/cocoon-engine/src/qwen4.rs` | Restore `scratch_vram_slots = 96` (`2` banks, returning `48` VRAM slots to decode). In `4b` cross-layer prefetch (`L10796`), add `COCOON_STAGE_PREFETCH_CAP` (`usize`, default `0` when `pool.cache_vram_slots >= 5000` on `sm_120+`, else `stage_batch * eff_prefetch`) so `16 GB` Blackwell stops blindly prefetching `48` unrouted experts/layer and overlaps ONLY the `6..22` actually-routed cold experts (`~0.4–0.6 ms` PCIe Gen5) inside the same layer's `~375` VRAM-resident expert tiles (`~0.9 ms`). | **RTX 5070 Ti 16 GB:** cuts `tot_pcie_mb` from `3,569 -> ~1,000–1,400 MB` (`2.5–3.5x` less PCIe) -> `ttft_2k` drops from `177.57 -> ~150–164 ms` (`-14..-27 ms`), beating `Basalt v0.11.0` (`171.5 ms`) cleanly on BOTH `off` and `best` and closing `5070 Ti` at **`35/35 AHEAD (0 behind / 0 trailing)`**! |
| **R15.2** | `crates/cocoon-nv/src/lib.rs` | Gate `w2_ilp_on` to `m > 1` (`B > 1` / verify) so `B=1` keeps lower-register `10.40 ms` while `B=8` keeps `-0.10 ms` ILP speedup (`12.11/12.02/11.90 ms`). | **RTX 5090 Qwen3.8:** restores `B=1 10.40 ms` while keeping `B=8` `-0.10 ms` faster. |

---

## 11. Live `w2-r15` Actual vs Predicted & `w2-r15 -> w2-r16` Discovery + Prediction (Before Editing)

### A. `w2-r15` (`83c11e4`) Live Verification (Honest Report)
1. **`RTX 5070 Ti 16 GB` (`<redacted-instance>`, `R15.1` A/B curve — REGRESSED, reverting):**
   - `R15.1` (`prefetch_cap = 0` on `16 GB`) **REGRESSED** `ttft_2k` from `177.57 ms` (`cap=48`) -> **`182.70 ms` (`+5.13 ms` slower)**.
   - Full `COCOON_STAGE_PREFETCH_CAP` sweep (`task-106823`): `cap=0 -> 182.70 ms` (`tot_pcie_mb = 2,919 MB`, proving average layer actually routes `~43` cold experts!), `cap=24 -> 185.77 ms`, `cap=32 -> 180.05 ms`, **`cap=48` (2 banks, `eff_prefetch=1`) -> `177.57 ms` (optimal)**, `cap=48 + no-DtoD -> 179.50 ms`, `cap=48 + GDN v64 -> 177.91 ms`.
   - `<redacted-instance>` cleanly C6-wiped & destroyed before its `00:29 CET` dead-man (`w2-r11` full `n=9` backup saved locally: `33/35 AHEAD`, `1 UNST_OK`, `2x ttft_2k_ms` behind by `6.4–7.8 ms`). Closing the remaining `6.4–7.8 ms` requires cutting compute/host-gap on `q4_gdn_chunk64_wy_prep_f32` (`10.98 ms`) and the `25.09 ms` host sync gap in a follow-up tag.
2. **`RTX 5070 12 GB` (`<redacted-instance>`, `w2-r12` Round 0 diagnostic + Root-Cause Discovery):**
   - `w2-r12` passed `C2-500`, `placement 0/2560` (`combined_sha = 0071062b91df6deb` identical cross-SKU to `5070 Ti`), and `Rashomon 0/8` (`non_empty=True`).
   - Round 0 exposed a `12 GB` `B=1` decode gap vs `Basalt v0.11.0`: `off B=1` `7.15/7.89/7.03` vs `6.93/6.88/6.30 ms` (`+0.22..+1.01 ms` behind) and `best B=1` `4.57/4.65/2.46` vs `4.47/4.00/2.51 ms` (`code` `+0.65 ms` behind). `ttft_2k` (`322/326` vs `343/364 ms`) and all `B=8 agg` (`602/520/635` off, `559/463/585` best vs `184/186/416` off, `478/429/562` best) were ALREADY ahead!
   - **Root cause found in `qwen4.rs:3842`:** `loan_vram_cap = 10 GiB` excluded `12 GB` (`11.94 GiB`), permanently wasting `~712 MiB` on `pc=2176` prefill scratch + `162 MiB` (`96` staging slots) = **`~874 MiB` (`~515` Tier-0 VRAM expert slots)** even though `12 GB` ALREADY keeps all `10,240` experts in Tier-1 pinned RAM (`pool.num_ram_slots == 10240`, satisfying `PrefillScratchLoan`'s `L5041` guard!).
   - Also discovered `llama_cpp_best` (`-c 32768 -np 8`) OOM'd CUDA graphs on `12 GB` (`ggml_cuda_graph_update_executable: out of memory`), fixed with `-c 20480` + `GGML_CUDA_DISABLE_GRAPHS=1`.
3. **`RTX 5090` (`<redacted-instance>`, `w2-r15` clean binaries + `COCOON_PROFILE=kernels` on `Qwen4`):**
   - `24/24` Blackwell kernels passed `0-ULP` GPU bit-identity (`0.60s`).
   - `Qwen4` kernel trace captured across `decode_b1..b8`, `verify_b1_k1..k7`, `verify_b8_k1..k7`, `dflash2_draft_b1..b8`, and `prefill_m2146` (`79.485 ms` kernel sum).

### B. Committed `w2-r16` Changes & Predictions (`0-ULP` Exact; Zero `sm_86`/`sm_89` Edits; Zero Shared-File Edits)

| ID | File(s) | Exact Change | Predicted Gain |
|---|---|---|---|
| **R16.1** | `crates/cocoon-engine/src/qwen4.rs` | Revert `R15.1` (`prefetch_cap` default back to `stage_batch * eff_prefetch` = `48` on `16 GB`; keep `COCOON_STAGE_PREFETCH_CAP` env override). | **RTX 5070 Ti 16 GB:** restores optimal `177.57 ms` `ttft_2k` (`-5.1 ms` vs `w2-r15`). Zero effect on `5090` / `12 GB`. |
| **R16.2** | `crates/cocoon-engine/src/qwen4.rs` | Raise `loan_vram_cap` from `10 GiB` -> `14 GiB` (`10..14 GiB` uses `big_pc = 128` instead of `64`; `< 10 GiB` stays `64`). Guarded by `pool.num_ram_slots >= local_layers * cfg.num_experts` (`10240 >= 10240` on `12 GB`). | **RTX 5070 12 GB:** reclaims `~874 MiB` (`+500..+530` extra hot Tier-0 VRAM expert slots: `5042 -> ~5,560`, `+10.3%` VRAM residency), never triggers a loan on decode/short prompts `<= 128` tok (`B=1` prose/code/str, `B=8 m=64`), and lends `4x48=192` staging banks during `2K` prefill -> predicted `off B=1` drops `7.15/7.89/7.03 -> ~6.1–6.5 ms` (beats Basalt `6.93/6.88/6.30`), `best B=1` drops `4.57/4.65/2.46 -> ~3.7–4.0 ms` (beats Basalt `4.47/4.00/2.51`), `ttft_2k` drops `322 -> ~295–315 ms`. Zero effect on `8 GB`, `16 GB`, `32 GB`. |
| **R16.3** | `benchmarks/repro/rented/run_wave2_blackwell.py` | On `vram_gb <= 12`, set `llama_ctx = "20480"` (for `include_b8`) and `GGML_CUDA_DISABLE_GRAPHS = "1"` on `llama_cpp_best`. | Eliminates `llama_cpp_best` CUDA graph OOM on `12 GB` cards without affecting `>= 16 GB`. |

---

## 12. Live `w2-r16` Actual vs Predicted & `w2-r16 -> w2-r17` Discovery + Prediction (Before Editing)

### A. `w2-r16` (`d70f849`) Live Verification (Honest Report)
1. **`RTX 5070 12 GB` (3-min smoke + `COCOON_STAGE_PROF=1` A/B before clean teardown):**
   - **WIN on `off B=1`:** `PrefillScratchLoan` reclaimed **`+562` VRAM slots (`5042 -> 5604`)**, immediately cutting `cocoon_off B=1` from `7.15/7.89/7.03` -> **`6.58/6.82/6.13 ms`** — **beating `Basalt v0.11.0` (`6.93/6.88/6.30 ms`) on ALL 3 workloads!**
   - **REGRESSIONS caught immediately by smoke test (root-caused to 3 exact lines!):**
     - `B=8` regressed (`off_b8` `12.16/602 -> 15.91/431`, `best_b8` `12.89/559 -> 21.41/331`) because `B=8` packed prefill (`m_tot = 448 > big_pc = 128`) entered the loan on every `B=8` batch AND setting `scratch_vram_slots = 0` disabled `DmaMailbox` (`qwen4.rs:4956`)!
     - `ttft_2k` regressed (`311.78` noloan -> `429.77 ms` default / `396.35 ms` `cap=0`) because `loan_stage_slots = 192` switched to `4` banks (`eff_prefetch = 3`), evicting `637` slots (`1.07 GB` async restore colliding with rep 2) instead of keeping the permanent `2x48 = 96` staging ring (`stage_banks = 2`)!
2. **`RTX 5070 Ti 16 GB` (`ktrace_5070ti_pf.log` root-cause audit for remaining `6.4–7.8 ms` `ttft_2k` gap):**
   - `wall_ms = 187.864 ms`, `sum_kernel_ms = 162.775 ms`, **`gap_ms = 25.089 ms`** (caused by `40x sync_stream(self.stream)` before launching `vram_tiles` in `run_moe_block_staged_dma_prefill`!).
   - **`sm120_quant_f32_to_nvfp4_g16_boost` ran `n = 158` (`5.905 ms`, `37.37 us` avg)** because `launch_q4_staged_moe_batch` re-quantized the ENTIRE `35.16 MB` `d_act` buffer (`m * 8 * i_dim`) on EVERY cold batch (`78` wasted full-buffer quant launches = `~4.0–4.3 ms` pure waste on `5070 Ti` and `~7 ms` on `12 GB`!).
3. **`RTX 5090`:** Clean `w2-r16` `n=9` for BOTH `Qwen4` and `Qwen3.8` running (`C2 444/500`, `0/8` Rashomon, `0/2560` placement `0-ULP` `d8bb38f508bc36e2`, `D3-REF 2.934 ms`).

### B. Committed `w2-r17` Changes & Predictions (`0-ULP` Exact; Zero `sm_86`/`sm_89` Edits; Zero Shared-File Edits)

| ID | File(s) | Exact Change | Predicted Gain |
|---|---|---|---|
| **R17.1** | `crates/cocoon-nv/src/ptx_sm120_w2_q4.rs`, `crates/cocoon-nv/src/lib.rs`, `crates/cocoon-engine/src/qwen4.rs` | Add Blackwell-only (`sm_120a`/`sm_121a`, `0-ULP` GPU unit-tested) `sm120_w2_staged_filter_vram_tiles_f32` (`~2 us` 1-CTA GPU tile filter) + `pool.stage_d_vram_cnt` (`16 KiB`). In `run_moe_block_staged_dma_prefill` (kill-switch `COCOON_NO_ASYNC_STAGE_VRAM=1`), launch `d_bucket_cnt` DtoH on `self.stream_aux` and **immediately** run GPU VRAM-tile filter + `vram_tiles` MoE GEMM on `self.stream` WITHOUT `sync_stream`, overlapping DtoH + CPU scan + cold DMA inside `~0.9 ms/layer` of VRAM-resident tensor-core compute. | **RTX 5070 Ti 16 GB:** cuts `gap_ms` from `25.09 -> ~4–8 ms` (`-15..-20 ms`). **RTX 5070 12 GB / 5060 Ti / 8 GB:** cuts `12–18 ms` host-sync bubble on `ttft_2k`. Zero effect on full-VRAM `5090`. |
| **R17.2** | `crates/cocoon-nv/src/ptx_sm120_w2_q4.rs`, `crates/cocoon-nv/src/lib.rs` | Add Blackwell-only (`sm_120a`/`sm_121a`, `0-ULP` GPU unit-tested) `sm120_w2_quant_act_tiles_nvfp4_g16_boost` (kill-switch `COCOON_NO_TILE_ACT_QUANT=1`) wired into `launch_q4_staged_moe_batch`: quantizes ONLY the active tile rows in `d_batch_cnt` instead of re-quantizing all `35.16 MB` `d_act` on every batch. | **RTX 5070 Ti 16 GB:** cuts `quant_f32_to_nvfp4_g16_boost` from `5.91 -> ~1.6 ms` (`-4.3 ms`). Combined `R17.1 + R17.2` predicted **`5070 Ti ttft_2k: 177.6 -> ~153–160 ms`** (beats `Basalt v0.11.0` `171.5 ms` by `11–18 ms` -> closes `5070 Ti` at **`35/35 AHEAD`**!). **RTX 5070 12 GB:** `-6..-8 ms` extra `ttft_2k`. |
| **R17.3** | `crates/cocoon-engine/src/qwen4.rs` | Fix `12 GB` `PrefillScratchLoan`: (a) gate `10..14 GiB` loan to `req_mb_boot <= 1` (`B=1` only -> `B=8` keeps `602/520/635` off & `559/463/585` best with zero loan evictions); (b) keep `scratch_vram_slots = 96` permanent (`loan_stage_slots = 0`, `loan_end_slot = total_vram_slots - scratch_vram_slots`) so `DmaMailbox` (`L4956`) stays enabled, `m=56/57/70` keep fast GDDR7 staged DMA, `stage_banks = 2` (no 4-bank bloat!), AND `B=1` keeps **`+466` extra hot VRAM slots (`5042 -> ~5,508`)**. | **RTX 5070 12 GB:** `off B=1` `~6.6/6.8/6.1 ms` (beats Basalt `6.93/6.88/6.30`), `best B=1` `~4.3/3.9/2.3 ms` (beats Basalt `4.47/4.00/2.51`), `B=8` keeps `602/520/635` off & `559/463/585` best (beats Basalt `agg` 6/6), and `ttft_2k` drops to `~295–315 ms` (beats Basalt `342.5 ms`). |

---

## 13. Live `w2-r16`/`w2-r17` Actual vs Predicted & `w2-r17 -> w2-r18` RTX 5090 Closure Profile + Committed Predictions (Before Editing)

### A. `w2-r16` (`9f32626`) Full `RTX 5090` `n=9` & `w2-r17` (`a9e9ef5`) GPU Verification (Honest Report)
1. **`w2-r17` (`a9e9ef5`) Blackwell GPU Unit Test + Tiered `ttft_2k` Ablation (`RTX 5090`, VRAM-capped):**
   - `test_sm120_w2_q4_and_q38_ptx_and_0ulp`: **26/26 Blackwell kernels `0-ULP` PASS (`0.64s`)**; tiered `14000 MiB` placement invariance **`0/2,560`** (`combined_sha256 = d8bb38f508bc36e2`).
   - `15400 MiB` (`6,936` VRAM slots — `RTX 5070 Ti` regime, 2 cold batches): `both_off` `132.04 cold / 117.02 ms med` -> `R17.1 only` `121.67 / 111.59 ms` -> **`R17.1 + R17.2` `117.47 cold / 107.53 ms med` (`-9.49 ms` med, `-14.57 ms` cold -> predicted `-15..-19 ms` on `5070 Ti`)**.
   - `11500 MiB` (`12 GB` `R17.3`): `5,084` hot slots, `ttft_2k = 227.6–237.8 ms` (completely eliminated `w2-r16`'s `429.77 ms` regression).
   - Full `n=9` `w2-r17` certification runs launched on clean `RTX 5070 Ti 16 GB` and `RTX 5070 12 GB` hosts (`gpu_frac=1.0`, `power_limited=false`).
2. **`w2-r16` Complete `RTX 5090` `n=9` Gaps & `COCOON_PROFILE=kernels` / `COCOON_DECODE_PROF=kernels` Root-Cause Audit:**
   - **`Qwen4` vs `Basalt v0.11.0` (`h2h_rtx5090_qwen4_vs_basalt_hyperflare_w2r16_c3.json`, `C2 444/500`, `Rashomon 0/8`):**
     - `off_vs_off`: ONLY 1 trailing cell (`structured B=1 tpot`: `2.940` vs `2.907 ms`, `+0.033 ms`, `1.0114x`).
     - `best_vs_best`: `0 behind / 0 trailing` on ALL `agg_tok_s` and `ttft_2k`. Trailing `tpot_ms` cells: `prose B=1` (`2.269` vs `1.978 ms`), `code B=1` (`1.838` vs `1.718 ms`), `structured B=1` (`1.125` vs `1.089 ms`), `code B=8` (`4.752` vs `4.407 ms`), `structured B=8` (`2.849` vs `2.074 ms`, while Cocoon beats Basalt `agg_tok_s` `2,420.8` vs `2,070.1 tok/s` because Basalt staggers requests with `0.2s` TTFT).
     - **Step-time math proves acceptance is NOT the bottleneck:** Cocoon `mean_len = 2.07 / 2.59 / 5.39` vs Basalt `dl = 2.2 / 2.55 / 4.4` (equal on prose/code, **+22% higher** on structured!). The entire gap is `ms/step`: Cocoon `4.70 / 4.76 / 6.06 ms` vs Basalt `4.35 / 4.39 / 4.80 ms` (`+0.35 / +0.37 / +1.26 ms/step`).
     - **Two exact kernel root causes in the trace:**
       1. **`sm120_nvfp4_hc_up_gate_mix_from_sk8_zstc_bm8_f32` (`n=81`, `ptx_sm120_fast19.rs:2067–2105`):** Doubles from `0.453 ms` (`M=1`) -> `0.499` (`M=3`) -> `0.617` (`M=4`) -> `0.684` (`M=6`) -> **`0.802 ms` (`M=8`, `11.0%` of verify!)** for only `23.9 MB` of weights because all `256` CTAs redundantly load the entire `65.5 KB` `d_hc_sk8_part` and recompute `8`-way reduction + `SiLU` (`ex2.approx + rcp`) across all `M` rows (`42.5M` redundant `ex2.approx` ops/step!), AND `M=1..8` falls back below `w2_q4_min_m=16`, losing fused `NVFP4-g16` `qout` (`80/130` separate `sm120_quant_f32_to_nvfp4_g16_boost` launches = `0.457 ms`).
       2. **`dflash2_draft_b1_bs8` (`wall_ms = 1.021 ms`, `142` launches):** Runs `n=47` separate tiny `grid=32` `sm120_fp8_decode_fast_bm64_bn16_ktree_f32` (`0.482 ms`, `52.0%` share, 81% of 170 SMs idle) + `n=32` `quant_f32_to_fp8` (`0.110 ms`) because `dflash2.rs` `launch_linear_pair` / `launch_linear_triple` calls `launch_q4_fp8_gemm_m8_accum_preq` 2×/3× separately instead of existing `0-ULP` `launch_sm120_fp8_ktree_multi3_decode`.
   - **`Qwen3.8` vs `Basalt v0.11.0` (`h2h_rtx5090_qwen38_vs_basalt_v011_w2r16_c3.json`, `C2 455/500`, `Rashomon 0/8`):**
     - `off_vs_off`: flat `4.0%` behind across all 6 `tpot_ms` cells (`B=1`: `10.410` vs `10.003 ms`, `+0.41 ms`; `B=8`: `11.899` vs `11.435 ms`, `+0.46 ms`); `ttft_2k` tied (`164.83` vs `163.20 ms`).
     - `best_vs_best`: `B=8` wins/ties ALL 6 cells (`+21–35%` `agg_tok_s`!); `B=1` trails on `prose` (`4.289` vs `3.392 ms`), `code` (`4.054` vs `3.804 ms`, Cocoon wins `agg` `237.2` vs `230.7`), `structured` (`2.038` vs `1.655 ms`).
     - **Two exact kernel root causes in `q38_decode_b1` & `q38_verify_b1_k7/k15`:**
       1. At `M=1`, `R15.2` disabled `w2_ilp_on`, reverting `sm120_mxf4_sk8_swiglu_bm8_bn16_f32` (`4.335 ms` unprofiled, `1,480 GB/s` vs `1,694 GB/s` on `lm_head` -> **`0.55 ms` HBM gap!**) and `sk8_multi3` (`1.879 ms`, `1,557 GB/s`) to `fast22`'s 6 serialized `ld.global.nc` loads per K-iter (polluting L2 with `6.4 GB` streaming weights!). `R13.3` `sk8_swiglu_ilp` regressed `+0.08 ms` at `M=1` ONLY because it held all 16 `%vg<8> + %vu<8>` registers simultaneously.
       2. At `M=16` (`q38_verify_b1_k15_m16`), `sm120_w2_mxf4_sk16_dec_ilp_bm16_bn16_f32` (`512` threads, `16 KiB` SMEM, `%vx<8> + %vw<8> + %c<8>`) jumped `+0.837 ms` (`3.070 -> 3.907 ms`) from register spilling!

### B. Committed `w2-r18` Changes & Predictions (`0-ULP` Exact; Zero `sm_86`/`sm_89` Edits; Zero Shared-File Edits)

| ID | File(s) | Exact Change | Predicted Gain |
|---|---|---|---|
| **R18.1** | `crates/cocoon-nv/src/ptx_sm120_w2_q4.rs`, `crates/cocoon-nv/src/lib.rs` | Add Blackwell-only (`cc >= 12`, kill-switch `COCOON_SM120_W2_HC_FUSED=0`, `0-ULP` GPU unit-tested across `M=1..64`) 2-kernel fused HC path using a `1.5 MiB` `d_hc_sk8_part` buffer (`+64 KiB` `d_hc_f16` + `+64 KiB` zero-initialized self-resetting `d_hc_ctr`): (a) `sm120_w2_nvfp4_hc_down_inj_bn16_sk8_fused_f16_f32` (last split-K CTA reduces `sk8` + applies `SiLU` ONCE -> writes `4 KB` `d_hc_f16` + `d_out_inj`, self-resets counter for CUDA Graph safety); (b) `sm120_w2_nvfp4_hc_up_gate_mix_from_f16_bn16_bm8_qout_f32` (loads `4 KB` `d_hc_f16` cooperatively into `s_d` with ZERO `sk8` reduction and ZERO `SiLU`, pre-hoists `rw0..7` before `bar.sync 0`, fuses optional `NVFP4-g16` `qout` across ALL `M=1..64` eliminating `80/130` quant launches!). | **RTX 5090 Qwen4:** `off B=1` `2.939 -> ~2.60–2.70 ms` (`-0.24..-0.34 ms`, crushes Basalt `2.907 ms` -> **`13/13` `off` `0 behind`**!); `verify_b1` `-0.45..-0.75 ms/step` (`code B=1` `1.84 -> ~1.67 ms` beats Basalt `1.72`, `struct B=1` `1.125 -> ~0.98 ms` beats Basalt `1.089`); `best B=8` `-0.7..-1.3 ms/step` (`code B=8` `4.75 -> ~4.25 ms` beats Basalt `4.41`, `struct B=8` `2.85 -> ~2.40 ms`). Also accelerates `5070 Ti` / `5070 12 GB` / `5060 Ti` decode! |
| **R18.2** | `crates/cocoon-engine/src/blocks/dflash2.rs` | On Blackwell (`cc >= 12`, kill-switch `COCOON_SM120_DF_FP8_MULTI=0`), wire existing `0-ULP` `launch_sm120_fp8_ktree_multi3_decode` into `launch_linear_triple` (`Q,K,V`) and `launch_linear_pair` (`gate,up` & `k_ctx,v_ctx`) for `m < fp8_pre_min` (`m < 32`), cutting `dflash2_draft_b1_bs8` from `47` tiny `grid=32` FP8 launches to `27` higher-occupancy fused launches. | **RTX 5090 Qwen4:** `-0.12..-0.22 ms/step` on every `B=1` draft cycle -> combined with `R18.1`, `prose B=1` drops `2.269 -> ~1.92–1.98 ms` (closing `Basalt 1.978 ms`!). |
| **R18.3** | `crates/cocoon-nv/src/ptx_sm120_w2_q38.rs`, `crates/cocoon-nv/src/lib.rs` | Add Blackwell-only (`cc >= 12`, `0-ULP` GPU unit-tested vs `fast22`/`fast23`, kill-switch `COCOON_SM120_W2_CS=0`) low-register streaming (`ld.global.cs`) ping-pong MXF4 kernels active from **`m >= 1`**: (a) `sm120_w2_mxf4_sk8_swiglu_cs_bm{8,16}_bn16_f32` (reuses single `%vw<8>` bank: overlaps `Up` `ld.global.cs` with `Gate` MMAs — half the live weight regs of `R13.3` + zero L2 thrash!); (b) `sm120_w2_mxf4_sk8_multi3_cs_bm{8,16}_bn16_f32` (`ld.global.cs` + single `%vx<4>` bank at `BM=16` for zero spills); (c) `sm120_w2_mxf4_sk16_dec_cs_bm{8,16}_bn16_f32` (`ld.global.cs` + single `%vx<4>` bank at `BM=16`, plus env-selectable `COCOON_SM120_W2_DEC_BM16_SK8=1` routing `M=9..16` to zero-spill 256-thread `sk8_dec_cs_bm16` to eliminate the `+0.837 ms` `BM=16` spill!). | **RTX 5090 Qwen3.8:** `off B=1` `10.41 -> ~9.65–9.90 ms` (`-0.50..-0.75 ms`, beats Basalt `10.00 ms`!); `off B=8` `11.90 -> ~11.05–11.35 ms` (beats Basalt `11.43 ms` -> **closes all 6 `Qwen3.8 off` cells!**); `verify_b1_k15_m16` `-1.1..-1.5 ms/step` (cuts `code B=1` `< 3.65 ms` beating Basalt `3.80 ms`, cuts `struct B=1` `2.04 -> ~1.72–1.80 ms`, cuts `prose B=1` `4.29 -> ~3.6–3.8 ms`). |
| **R18.4** | `crates/cocoon-engine/src/blocks/dflash2.rs` | Add `COCOON_Q38_WIDE_PROMOTE_EMIT` / `COCOON_Q38_WIDE_PROMOTE_EMA` / `COCOON_Q38_WIDE_DEMOTE_EMA` env overrides on `wide_active` hysteresis (defaults unchanged `6 / 3.90 / 3.45`) for clean live A/B on `Qwen3.8` prose vs structured. | Zero risk; enables immediate live A/B on `RTX 5090 Qwen3.8` `prose` vs `structured` promotion threshold. |

---

## 14. Live `w2-r19` Actual vs Predicted & `w2-r19 -> w2-r20` Root Cause + Committed Predictions (Before Editing)

### A. `w2-r19` (`16c8d6c`) Live Dev A/B Verification on Full-Power `RTX 5090` (`575W/575W`, Honest Report)
- **`compute-sanitizer --tool memcheck --report-api-errors no`:** `35/35` Blackwell kernels `0-ULP` bit-identical PASSED, `0 errors` (`11.11 s`); `0-ULP` output SHA identity across all `Qwen4` and `Qwen3.8` probe arms (`off == best_base == best_r19`).
- **What got WORSE (reported first):**
  1. **`Qwen4 off B=1` regressed `+0.017 ms`** (`2.936 -> 2.953 ms`) because `R18.1`'s atomic self-resetting barrier (`hc_down_inj_bn16_sk8_fused_f16`) adds minor CTA-retirement overhead at `M=1` when `M=1` only writes `1 × 256` values.
  2. **`Qwen3.8 off B=1` regressed `+0.074 ms`** (`10.411 -> 10.485 ms`) because `R18.3` `ld.global.cs` (`w2_cs_on`) slightly trails `ld.global.nc` at `M=1` (`BM=8`) despite improving `M=8` (`off B=8`: `11.908 -> 11.834 ms`, `-0.074 ms`) and `best B=8 code` (`7.673 -> 7.518 ms`, `-0.155 ms`).
  3. **`R18.4` aggressive wide-window (`emit=4, ema=2.8, demote=2.4`) regressed `Qwen3.8 best B=1`** (`prose` `4.278 -> 4.645 ms`, `code` `4.044 -> 4.273 ms`) -> keep defaults `6 / 3.90 / 3.45`.
  4. **Setting `COCOON_SM120_W2_Q4_MIN_M=1` regressed `Qwen4`** (`off B=1` `2.936 -> 3.003 ms`, `best B=1` `2.205/1.784/1.060 -> 2.243/1.812/1.077 ms`) -> keep `w2_rtr_min_m = 16`.
- **What IMPROVED (verified on same `575W` host vs live `Basalt v0.11.0`):**
  1. **`Qwen4 best B=1` (`R18.1 + R18.2`, cleanly additive):** `2.278 / 1.843 / 1.129 -> 2.205 / 1.784 / 1.060 ms` (`-3.2% / -3.2% / -6.1%`, `agg 427.1 / 520.2 / 777.8 tok/s`, `ttft 77.84 ms`) — **beats live `Basalt v0.11.0` (`2.356 / 1.888 / 1.145 ms`, `agg 363.4 / 439.9 / 685.6`, `ttft 105.37 ms`) on ALL 7 `B=1` + `ttft` cells!**
  2. **`Qwen4 best B=8` (`R18.1 + R18.2`):** `5.063 / 4.758 / 2.865 -> 4.616 / 4.405 / 2.655 ms` (`-8.8% / -7.4% / -7.3%`, `agg 1,583.1 / 1,592.0 / 2,589.8 tok/s` = `+129 / +113 / +180 tok/s`) — **beats live `Basalt v0.11.0` on 12 of 13 `Qwen4 best` cells** (only `struct B=8 tpot` `2.655` vs `2.041 ms`, while Cocoon beats `struct B=8 agg` `2,590` vs `2,070 tok/s`, `+25%`).
  3. **`Qwen3.8 off B=8` & `best B=8`:** `off B=8` `11.908 -> 11.834 ms` (`agg 659.8` vs Basalt `531.3`), `best B=8 code` `7.673 -> 7.518 ms` (Cocoon beats Basalt on all `B=8` `best` cells).
- **Root cause of the remaining `Qwen3.8` `0.41 ms` `off` gap (`10.41` vs Basalt `10.00 ms`):**
  - `sm120_mxf4_sk8_swiglu_bm8_bn16_f32` (`4.335 ms`, `1,482 GB/s`) runs `grid = 1,088` on `170` SMs (`6.40` waves -> 102 idle SMs on wave 7), holds `2x` accumulators (`%cg + %cu`) and `8 KiB` `s_red`, halving occupancy compared to `lm_head` (`sk8_dec`, `1,688 GB/s` on identical `K=5120, SK=8`).
  - Packing `Gate[col..col+8]` into rows `0..7` (`%a0, %a2`) and `Up[col..col+8]` into rows `8..15` (`%a1, %a3`) of a **SINGLE `m16n8k64` MMA** (`BN=8` packed) matches `lm_head`'s exact register/SMEM/MMA profile, doubles grid to `2,176` CTAs (`12.80` waves = `98.5%` wave fill), halves `s_red` (`4 KiB` / `8 KiB`) and halves accumulators (`4` / `8`), while remaining strict `0-ULP` bit-identical to `fast22 sk8_swiglu`.

### B. Committed `w2-r20` Changes & Predictions (`0-ULP` Exact; Zero `sm_86`/`sm_89` Edits; Zero Shared-File Edits)

| ID | File(s) | Exact Change | Predicted Gain |
|---|---|---|---|
| **R20.1** | `crates/cocoon-nv/src/lib.rs` | Guard `R18.1` (`hc_down/up fused`) and `R18.3` (`w2_cs_on` at all 3 dispatch sites) to `m >= 2`. | Recovers `-0.017 ms` on `Qwen4 off B=1` (`2.953 -> 2.936 ms`) and `-0.074 ms` on `Qwen3.8 off B=1` (`10.485 -> 10.411 ms`) while preserving all `M >= 2` gains (`0-ULP`). |
| **R20.2** | `crates/cocoon-nv/src/lib.rs`, `crates/cocoon-engine/src/qwen4.rs` | Add `qout_to_alt` to `launch_q4_hc_down_up_fused_nvfp4_qout_ex` so `mlp_hc` writes fused `NVFP4-g16` (`boost=4.0`) directly to race-free `(d_mxf4_xq2, d_mxf4_xs2)` (never touched by `stream_aux` `shared_down_proj`, which uses `d_mxf4_xq/xs`), and pass `reuse_x_preq` into `launch_q4_nvfp4_moe_ptrtbl_inner` to skip `f_qb` when `boost == 4.0`. | **RTX 5090 Qwen4:** eliminates `40` redundant `sm120_quant_f32_to_nvfp4_g16_boost` launches per step at `M >= 2` -> `-0.10..-0.16 ms/step` on `verify_b1`, `decode_b8`, `verify_b8` (`best B=1` `-0.03..-0.05 ms`, `best B=8` `-0.12..-0.18 ms`, `0-ULP`). |
| **R20.3** | `crates/cocoon-nv/src/ptx_sm120_w2_q38.rs`, `crates/cocoon-nv/src/lib.rs` | Add Blackwell-only (`cc >= 12`, kill-switch `COCOON_SM120_W2_SWIGLU_BN8=0`, `0-ULP` GPU unit-tested vs `fast22 sk8_swiglu` on BOTH `d_out` and post-`f_qb` `(xq2, xs2)`) **`sm120_w2_mxf4_sk8_swiglu_bn8_packed_bm{8,16}_f32`**: packs `Gate` (`0..7`) + `Up` (`8..15`) into one `m16n8k64` MMA (`selp.u64` selects Gate vs Up scales for `r4==0` vs `r4==1`), `Grid=(I/8, ceil(M/BM), 1)` (`2,176` CTAs on `Qwen3.8`), `4/8 KiB` `s_red`, `4/8` accs, `ld.global.nc`, single `%vx<4>` bank at `BM=16`; followed by hot-L2 `f_qb` when `do_qout=true`. | **RTX 5090 Qwen3.8:** lifts `Gate+Up+SwiGLU` from `1,482 -> ~1,660–1,690 GB/s` (`-0.55 ms` gross, `-0.15 ms` L2 `f_qb` = net **`-0.38..-0.45 ms/step`**) -> `off B=1` `10.41 -> ~9.96–10.03 ms` (closes/beats `Basalt 10.00 ms`!), `off B=8` `11.83 -> ~11.38–11.45 ms` (closes/beats `Basalt 11.44 ms`!), `best B=1` `-0.20..-0.35 ms`, `verify M=16` `-0.55..-0.75 ms/step` (`0-ULP`). |

---

## 15. Live `w2-r20` Actual vs Predicted, `RTX 5070 Ti` Linux `Active(file)` Root Cause & `w2-r21` Committed Predictions (Before Editing)

### A. `w2-r20` (`89dfd84`) Live Dev Verification & `COCOON_DECODE_PROF=kernels` Audit (Honest Report)
- **`compute-sanitizer --tool memcheck --report-api-errors no`:** `37/37` Blackwell kernels `0-ULP` bit-identical PASSED, `0 errors` (`1.02 s`); `0-ULP` output SHA identity across ALL `Qwen4` and `Qwen3.8` probe arms.
- **What fell short / got worse (reported first):**
  1. **`R20.2` (`hc_up -> xq2` MoE preq) was flat on `Qwen4 B=8 best` (`4.641/4.403/2.654` vs `w2-r19` `4.616/4.405/2.655 ms`):** the `40` `f_qb` calls were already hidden behind `stream_aux` `shared_down_proj`.
  2. **`R20.3` (`bn8_packed`) hit `-0.300 ms` on `Qwen3.8 off B=1` (`10.411 -> 10.111 ms`) and `-0.227 ms` on `off B=8` (`11.830 -> 11.603 ms`) — slightly short of the `-0.38..-0.45 ms` prediction because `64` separate `sm120_quant_f32_to_nvfp4_g16_boost` launches still cost `0.232 ms` (`B=1`, `64/80` of `0.290 ms`) / `0.226 ms` (`B=8`) plus `4.46 MB` (`B=1`) / `35.6 MB` (`B=8`) of `d_out` writes.**
  3. **`RTX 5090 Qwen3.8` `COCOON_DECODE_PROF=kernels` + live env ablation revealed `sm120_w2_bf16_ab_pair_bn1_bm8` (`96` CTAs reading `15.4 MB` of `X`/layer) takes `1.751 ms` (`36.48 us` > `multi3` `33.32 us`) at `B=8`:** disabling `COCOON_SM120_W2_AB_PAIR=0` (falling back to `0-ULP`-identical `q4_bf16_gemm_ab_pair` `BN=4`) immediately cuts `Qwen3.8 B=8` by **`-0.065 ms`** (`12.496 -> 12.431 ms` incl. prompt), while `w2_ab_pair` still wins `-0.005 ms` at `B=1` (`10.355` vs `10.360 ms`).
  4. **`RTX 5070 Ti 16 GB` `w2-r17` `n=9` bimodal jitter root cause (`best code` `2.767 ms` on R0/R4/R8 vs `3.112 ms` on R1/R2/R3/R5/R6/R7, `4.269%` D3 drift):** Linux `/proc/meminfo` `MemAvailable` only credits half of `Active(file)` (`23 GiB` of clean read cache left by `Basalt`/`llama.cpp` on the `62.4 GiB` host), causing `available_host_ram_bytes()` to dip from `60 GiB` -> `~39 GiB`, crossing `qwen4.rs:3370`'s `40.07 GiB` (`+ 4 GiB` reserve) threshold and dropping `Tier-1 RAM` from `10,240` inclusive -> `3,584` exclusive (`+0.345 ms` cliff!). Live `w2-r20` probe with inclusive RAM proved `5070 Ti` **`35/35 AHEAD`** vs `Basalt v0.11.0` (`ttft 161.19` vs `198.67 ms`, `best 3.098/2.724/1.537` vs `3.146/2.924/1.856 ms`).
- **What IMPROVED:**
  1. **`R20.1` (`M >= 2` guards):** recovered full `-0.017 ms` on `Qwen4 off B=1` (`2.936 ms`, `ttft 77.49 ms`) and `-0.074 ms` on `Qwen3.8 off B=1` (`10.411 ms`).
  2. **`R20.3` (`bn8_packed`):** cut `Qwen3.8 off B=1` **`10.411 -> 10.111 ms` (`-0.300 ms`)** and `off B=8` **`11.830 -> 11.603 ms` (`-0.227 ms`)**, bringing `Qwen3.8` within `0.108 ms` (`B=1`) and `0.161 ms` (`B=8`) of `Basalt v0.11.0` (`10.003 / 11.442 ms`)!

### B. Committed `w2-r21` Changes & Predictions (`0-ULP` Exact; Zero `sm_86`/`sm_89` Edits; Zero Shared-File Edits)

| ID | File(s) | Exact Change | Predicted Gain |
|---|---|---|---|
| **R21.1** | `crates/cocoon-engine/src/qwen4.rs` | Fix Linux `available_host_ram_bytes()` (`L1020`) to compute `clean_avail = (MemFree + (Active(file) + Inactive(file) - Shmem - Dirty - Writeback) + SReclaimable) - 2 GiB`, clamped to `min(MemTotal, cgroup_memory_max) - 2 GiB`, and return `MemAvailable.max(clean_avail)`; lower `qwen4.rs:3370` inclusive-RAM reserve from `+ 4 GiB` -> `+ 2 GiB` (`38.07 GiB`). | **RTX 5070 Ti 16 GB:** permanently locks `10,240` inclusive RAM + `128/128` `PLE:RAM` across all 9 alternating rounds with zero env vars -> eliminates the `+0.345 ms` bimodal cliff & `4.27%` D3 drift (`< 1%` D3 drift, **`35/35 AHEAD`** vs `Basalt v0.11.0`, `FLYX v0.4.2`, `llama.cpp`). Zero effect on `8 GB`, `12 GB` (<38 GiB RAM), or `32 GB`. |
| **R21.2** | `crates/cocoon-nv/src/ptx_sm120_w2_q38.rs`, `crates/cocoon-nv/src/lib.rs` | Add Blackwell-only (`cc >= 12`, kill-switch `COCOON_SM120_W2_SWIGLU_2WG=0` -> `bn8_packed`, `0-ULP` GPU unit-tested across `M=1,5,13` on BOTH `d_out` and fused `(xq2, xs2)`) **`sm120_w2_mxf4_sk8_swiglu_bn16_2wg_packed_bm{8,16}_f32`**: `Grid=(I/16, ceil(M/BM), 1)`, `Block=512` (`2` warp-groups of `8` warps), each warp-group runs the lean packed `Gate+Up` `m16n8k64` MMA (`4/8` accs, `8/16 KiB` `s_red`), exchanges `wg1`'s `8` SwiGLU values through `256/512 B` `s_q` across `bar.sync 0`, and fuses `emit_swiglu_row_quant_g16` in `wg0` — eliminating ALL `64` separate `f_qb` launches and ALL `d_out` DRAM writes! | **RTX 5090 Qwen3.8:** eliminates `0.232 ms` (`B=1`) / `0.226 ms` (`B=8`) of `64× f_qb` launches + `d_out` writes -> net **`-0.16..-0.23 ms/step`** -> **`off B=1` `10.111 -> ~9.88–9.95 ms` (BEATS `Basalt 10.003 ms`!)**, **`off B=8` `11.603 -> ~11.37–11.44 ms`**, plus `-0.10..-0.20 ms` on `best B=1/B=8` (`0-ULP`). |
| **R21.3** | `crates/cocoon-nv/src/lib.rs` | Gate `sm120_w2_bf16_ab_pair_bn1_bm8` (`L13752`) to `m == 1 || m > 32` so `m = 2..=32` uses `0-ULP`-identical `q4_bf16_gemm_ab_pair` (`BN=4`, `4×` less `X` traffic on `stream_aux`, already `0-ULP` verified vs `w2_ab_pair`). | **RTX 5090 Qwen3.8:** verified **`-0.065 ms`** on `B=8` -> combined with `R21.2`, **`off B=8` drops to `~11.28–11.36 ms` (BEATS `Basalt 11.442 ms` across ALL 6 `Qwen3.8 off` cells!!)** (`0-ULP`). |

---

## 16. Live `w2-r21` Actual vs Predicted, `LDG.E.EF.LTC256B` Microbenchmark Discovery & `w2-r22` Committed Predictions (Before Editing)

### A. `w2-r21` (`f40bdf2`) Live Verification, `cuobjdump` Audit & Root-Cause Measurements (Honest Report)
- **`compute-sanitizer --tool memcheck --report-api-errors no`:** `39/39` Blackwell kernels `0-ULP` bit-identical PASSED, `0 errors` (`0.97 s`); `0-ULP` output SHA identity across ALL `Qwen3.8` probe arms and `RTX 5070 Ti` placement invariance (`0/2,560`, `combined_sha=0071062b91df6deb`) + Rashomon `0/8` (`non_empty=True`).
- **What fell short / got worse (reported first):**
  1. **`R21.1` (`5070 Ti` `<redacted-instance>` Rounds 1–2) STILL fell off the exclusive-RAM cliff (`222.97 -> 213.45 tok/s` off, `368.87 -> 324.46 tok/s` best code):** live `/proc/meminfo` & `/sys/fs/cgroup/memory.stat` revealed TWO causes: (a) a neighbor container on the shared `62.4 GiB` host occupied `~25 GiB`, leaving `MemFree + Cached = 37.15 GiB` (`MemAvailable = 37.01 GiB`); (b) `R21.1` double-subtracted `2 GiB` (`L1069` safety floor `37.68 - 2.0 = 35.68 GiB` AND `L3415` `+ 2 GiB` reserve -> `38.07 GiB` threshold!), dropping `Tier-1 RAM` from `10,240` inclusive -> `2,831` exclusive (`+0.34 ms` 2-way swap cliff) even though `cocoon-serve` had `37.01 GiB` available and pinned `10,123` slots!
  2. **`R21.2` (`bn16_2wg_packed`) was flat under CUDA Graph on `Qwen3.8 off` (`10.105` vs `10.103 ms` `B=1`, `11.546` vs `11.538 ms` `B=8`):** `cuobjdump --dump-resource-usage` proved `bn16_2wg_packed_bm8` uses `44` regs (`2` CTAs/SM = `32` warps/SM) vs `bn8_packed_bm8` (`47` regs, `5` CTAs/SM = `40` warps/SM), offsetting the eliminated `64× f_qb` launches under CUDA Graph. However, `R21.2 + R21.3` DID improve `Qwen3.8 best B=1/B=8` (`4.212/4.002/2.032 ms` B=1, `7.785/7.439/5.309 ms` B=8, `-0.175 ms` on `code B=8`).
  3. **Direct 1.8 GB incompressible-random-weight `libcuda.so` microbenchmark on RTX 5090 (`200 MB` scales >> `96 MB` L2) proved TWO huge Blackwell-only findings:**
     - `w2_cs` (`ld.global.cs` without L2 prefetch) HURT `down_proj` (`2.175` vs `2.049 ms` `fast23` at `M=8`, `2.659` vs `2.453 ms` at `M=16`).
     - Adding Blackwell `sm_120a` 256-byte L2 sector prefetch (`ld.global.cs.L2::256B.v4.u32` -> `LDG.E.EF.LTC256B.128` on `bm8`, `ld.global.nc.L2::256B.v4.u32` -> `LDG.E.LTC256B.128.CONSTANT` on `bm16`, verified **`0-ULP` bit-identical**) delivered massive zero-register-overhead wins across ALL three `Qwen3.8` GEMM families on 1.8 GB random weights:
       - `SwiGLU bn16_2wg`: `M=1` `3.963 -> 3.938 ms`, `M=8` `3.982 -> 3.953 ms`, **`M=16` `4.300 -> 4.108 ms` (`-0.192 ms`)**.
       - `down_proj sk16_dec`: **`M=1` `2.074 -> 1.983 ms` (`-0.091 ms`, `1,618 GB/s`)**, **`M=8` `2.175 -> 2.024 ms` (`-0.151 ms`, `1,585 GB/s`)**, **`M=16` `2.659 -> 2.250 ms` (`-0.409 ms`)**.
       - `multi3 sk8` (`48L` + `16L`): `M=1/8` `-0.04..-0.06 ms`, **`M=16` `-0.20 ms`**.
  4. **`COCOON_SPEC_PROF=1` (graphed) on `Qwen3.8 best` (`task-108574.log`):** `avg: draft = 1.93 ms` (vs `1.34 ms` pure `dflash2_draft`!), `verify = 11.86 ms` (`11.71 ms` at `k=7`, `13.06 ms` at `k=15`). `qwen38.rs:6589` executes `rollback_linear_verify_state` (`~0.55 ms` at `B=1`, `~1.5–2.5 ms` at `B=8` — `604 MB` to `7.2 GB` of GDN state copies/replays!) **serially on `self.stream` BEFORE next cycle's `dflash2_draft`**, even though `rollback` and `dflash2_draft` share **zero GPU buffers**!
- **What IMPROVED:**
  1. **`R21.3` (`w2_ab_pair` `m==1 || m>32`):** delivered exact predicted `-0.065 ms` on `Qwen3.8 off B=8` (`11.603 -> 11.538 ms`, only `0.096 ms` from `Basalt 11.442 ms`).
  2. **`R21.2 + R21.3`:** cut `Qwen3.8 best B=1` (`4.258/4.059/2.074 -> 4.212/4.002/2.032 ms`) and `best B=8` (`7.848/7.614/5.391 -> 7.785/7.439/5.309 ms`, already beating Basalt on `code B=8` and `structured B=8`!).

### B. Committed `w2-r22` Changes & Predictions (`0-ULP` Exact; Zero `sm_86`/`sm_89` Edits; Zero Shared-File Edits)

| ID | File(s) | Exact Change | Predicted Gain |
|---|---|---|---|
| **R22.1** | `crates/cocoon-engine/src/qwen4.rs` | Remove duplicate `2 GiB` safety subtraction inside `available_host_ram_bytes()` (use `1 GiB` floor on `clean_bytes.min(cap_bytes)` since callers add their own OS reserve); on `16 GB` tiered Blackwell (`L3415`), whenever `avail_ram_boot >= total_main_expert_bytes + 15 GiB` (`>= 32 GiB`), ALWAYS preserve FULL `10,240` inclusive `Tier-1 RAM` (`excl_ram_target = None`) and pin `ple_ram_shards = ((avail_ram_boot - total_main_expert_bytes - 1.5 GiB) / shard_bytes).min(128)` (`120..128/128` PLE:RAM), falling back to exclusive swaps only on `< 32 GiB` hosts. | **RTX 5070 Ti 16 GB:** permanently locks `10,240` inclusive RAM + `120..128/128` PLE:RAM across all 9 alternating rounds even under `25+ GiB` host-neighbor memory pressure -> eliminates bimodal cliff completely (`223 tok/s off`, `324/369 tok/s best`, **`35/35 AHEAD`** vs `Basalt v0.11.0`, `FLYX v0.4.2`, `llama.cpp`, `< 1%` D3 drift). |
| **R22.2** | `crates/cocoon-nv/src/ptx_sm120_w2_q38.rs`, `crates/cocoon-nv/src/lib.rs` | Upgrade Blackwell-only `sm_120a`/`sm_121a` `W` loads with 256-byte L2 sector prefetch (`0-ULP` verified): `emit_sk8_swiglu_bn16_2wg_packed` -> `ld.global.nc.L2::256B.v4.u32` (`bm8` & `bm16`); `emit_sk_dec_or_multi3_cs_bn16` -> `ld.global.cs.L2::256B.v4.u32` on `bm8` (`W`) / `ld.global.nc.L2::256B.v4.u32` on `bm16` (`W`) + `ld.global.nc.v2.u32` on `SFA`; enable `w2_cs_on` at **`m >= 1`** for `sk16_dec_cs_bm8` & `sk8_multi3_cs_bm8` (`lib.rs:19334`, `29480`). | **RTX 5090 Qwen3.8:** **`off B=1` `-0.16..-0.20 ms` (`10.105 -> ~9.90–9.95 ms`, BEATS `Basalt 10.003 ms`!)**, **`off B=8` `-0.25..-0.31 ms` (`11.538 -> ~11.23–11.29 ms`, BEATS `Basalt 11.442 ms` across ALL 6 `off` cells!)**, **`verify M=16` `-0.85..-0.95 ms/step`** (`0-ULP`). |
| **R22.3** | `crates/cocoon-engine/src/qwen38.rs` | Overlap `rollback_linear_verify_state` on `self.stream_aux` with `df.ingest_staged_taps` + next-cycle `dflash2_draft` on `self.stream` (Blackwell `cc >= 12`, non-Hopper, non-PP, kill-switch `COCOON_Q38_ASYNC_RB=0`, graphed rollback only), synchronizing via `ev_rb_done` (`wait_rb_done()`) right after `dflash2_draft` returns (before `d_ver_slot_sids` upload & `verify`) and at all non-MTP entry points. Zero shared GPU buffers between `rollback` and `dflash2_draft` (`0-ULP` exact). | **RTX 5090 Qwen3.8 `best_vs_best`:** hides `~0.45–0.55 ms/cycle` (`-0.14..-0.18 ms/tok`) at `B=1` and `~1.0–1.5 ms/cycle` (`-0.30..-0.45 ms/tok`) at `B=8` behind `dflash2_draft`. Combined with `R22.2`: **`best B=8` beats `Basalt` on ALL 3 workloads (`prose < 7.35` vs `7.61 ms`, `code < 7.05` vs `7.51 ms`, `struct < 4.95` vs `5.79 ms`)**, **`best B=1` `code` drops to `~3.55–3.70 ms` (BEATS `Basalt 3.80 ms`!)**, **`struct` drops to `~1.70–1.80 ms`**, **`prose` drops to `~3.80–3.95 ms`**. |













---

## 17. Certified `w2-r22` Actual vs Predicted, 5090 Note 4 `B=32/64` + `DFlash2` Profile & `w2-r23` Committed Predictions (Before Editing)

### A. Certified `w2-r22` (`78a7aa6`) & `w2-r17` (`a9e9ef5`) Actuals vs Predictions (Honest Report)
- **What fell short / remains open (reported first):**
  1. **`RTX 5070 12 GB (Qwen4)` (`w2-r17`, `42edb3c`, `h2h_rtx5070_12gb_qwen4_w2r17_c3.json`):** cut trailing cells from **`11`** (`7 behind + 4 unstable trailing`) down to **`1`** (`35 ahead / 16 unstable ahead / 0 behind / 1 unstable trailing`), `C2 446/500 (0 trunc)`, `Rashomon 0/8`, `Placement 0/2,560`, `D3 drift 0.502%`. The single trailing cell is `structured B=8 best tpot` (`11.539` vs Basalt `11.239 ms` = `1.057x`, while Cocoon `agg_tok_s` is `1.64x` faster: `584.5` vs `355.3`). Root cause proven from boot logs: `cocoon_off_b8` (`4,747` Tier-0 VRAM slots, `snap_ring=0`) ALREADY beats Basalt (`11.106 ms < 11.239 ms`, `625.8 agg`), whereas `cocoon_best_b8` lost **`531` Tier-0 VRAM slots** (`4,747 -> 4,216`) due to `df_max_b=8` + `snap_ring=7` on 12 GB tiered VRAM (`qwen4.rs:4121, 4650, 16019`) and ran destructive tiered `B=8` speculation (`-7%` across all 3 `B=8` workloads).
  2. **`Qwen4 Enterprise --max-batch 8` `batch_invariant=false` bug:** `cocoon-serve-core/src/lib.rs:4762` set `COCOON_REQ_MAX_BATCH` before `Qwen4Engine::load_with_options` and left it in the process environment; `cocoon-format/src/profile.rs::classify_cocoon_env` lacks `COCOON_REQ_MAX_BATCH` (`EnvVarClass::Unknown`), flipping `batch_invariant=false` on `Qwen4` Enterprise `--max-batch 8` even though `Rashomon K1xK8 = 0/8` passed on every card.
  3. **`RTX 5090 (Qwen3.8)` (`w2-r22`, `99a84ea`, `h2h_rtx5090_qwen38_vs_basalt_v011_w2r22_c3.json`, `D3 drift 0.070%`, `C2 455/500`, `Rashomon 0/8` vs Basalt `1/8`):** cut `Basalt v0.11.0` behind cells from **`11` (`w2-r16`) -> `3`**: `prose B=1 tpot` (`3.934` vs `3.394 ms`, `1.159x`), `prose B=1 agg` (`244.0` vs `254.9`, `1.045x`), and `struct B=1 tpot` (`1.841` vs `1.657 ms`, `1.111x`; Cocoon wins `agg` `493` vs `469`). `Basalt` `round_0_basalt_best.log` shows cross-request suffix-draft warming across reps (`262.6 -> 291.0 -> 325.9 tok/s`, `dl=3.2 -> 3.6 -> 4.0`, Rep-1 `3.765 ms`). On `<redacted-instance>` Note 4 A/B probe: **`FP8` DFlash2 beat `NVFP4` DFlash2 on BOTH `prose` (`4.204` vs `4.335 ms`, `-0.131 ms`, `mean_len 3.2` vs `2.9`) and `struct` (`1.786` vs `1.838 ms`, `-0.052 ms`)**. Also `q38 B=32 off` on `w2-r22` measured **`18.18 ms` (`1,518.7 agg`)** vs old `r100` `vLLM 17.08 ms (990 agg)` / `SGLang 14.21 ms (278 agg)` because `R22.2` `L2::256B` only covered `bm8`/`bm16`, leaving `m=17..32` on un-prefetched `fast22 bm32_bn16`.
  4. **`RTX 5090 (Qwen4)` (`w2-r22`, `99a84ea`, `h2h_rtx5090_qwen4_vs_basalt_hyperflare_w2r22_c3.json`, `D3 drift 0.102%`, `C2 444/500 0 trunc`, `Rashomon 0/8` vs Hyperflare `7/8`, `Placement 0/2,560 exact`):** `0` scored cells behind `Hyperflare`, `0` behind `Basalt off` (`ttft 77.7 vs 100.8 ms`), and ONLY **`1` scored cell behind `Basalt best`**: `structured B=8 tpot` (`2.651` vs `2.06 ms`, `1.287x`; Cocoon wins `agg` by `+28%`: `2,591` vs `2,030`). On `<redacted-instance>` Note 4 `B=32/64` probe: `w2-r22` ALREADY cut `B=32 off` `9.89 -> 8.30 ms` (`3,258 agg`, beats `vLLM 3,021`!) and `B=64 off` `18.13 -> 13.02 ms` (`4,171 agg`, `+39%` over `vLLM 3,003`!), but `ptx_sm120_w2_moe.rs` STILL has ZERO `L2::256B` prefetch on its MoE `W` loads (`off B=1 = 2.943 ms` vs `NInfer 2.85 ms`, `B=64 = 13.02 ms` vs `vLLM 10.51 ms`).
- **What IMPROVED / CLOSED:**
  1. **`RTX 5070 Ti 16 GB (Qwen4)` (`w2-r22`, `3bf2679`, `h2h_rtx5070ti_16gb_qwen4_w2r22_c3.json`):** `R22.1` locked `10,240` inclusive pinned RAM across all 9 rounds -> **`39 ahead / 1 tie (0.9964) / 2 unstable ahead / 0 behind / 0 trailing`**, `C2 447/500 (0 trunc)`, `Rashomon 0/8`, `Placement 0/2,560`, `D3 drift 0.463%` — **CLOSED!**
  2. **`RTX 5090 (Qwen3.8)` `R22.2 + R22.3`:** `off_vs_off` **0 behind** (`9.98 ms` B=1, `11.33 ms` B=8, `12/13 ahead + 1 tie`), `best B=8` **6/6 ahead** (`+24–40%` agg), `best B=1 code` **ahead** (`3.70` vs `3.81 ms`).
  3. **`RTX 5090 (Qwen4)` `w2-r22`:** `prose/code/struct B=1 best` (`2.20 / 1.78 / 1.05 ms`), `prose/code B=8 best` (`4.58 / 4.38 ms`), and `ttft_2k` (`77.7 ms`) ALL ahead of `Basalt v0.11.0` and `Hyperflare`.

### B. Committed `w2-r23` Changes & Predictions (`0-ULP` Exact; Zero `sm_86`/`sm_89` Edits; Shared-File Touch: `cocoon-serve-core/src/lib.rs` +2 lines in existing `w2-r5` region)

| ID | File(s) | Exact Change | Predicted Gain |
|---|---|---|---|
| **R23.1** | `crates/cocoon-engine/src/qwen4.rs` | On tiered `<= 14 GiB` GPUs (`pre_tot <= 14 GiB` / `phys_tot_vram <= 14 GiB`), cap `df_max_b = 1` (`L4121`), `bmtp_need` to `1` slot (`L4650`), and `snap_step_cap = 1` (`L16019`) so `B=1` keeps full `226 tok/s` DFlash2 (`+40%` vs Basalt) while `B=8` reclaims `+300..+450` Tier-0 VRAM slots (`4,216 -> ~4,600+`) and avoids destructive tiered `B=8` speculation. Zero impact on `16 GB` (`>14 GiB`), `>=24 GB`, or `8 GB` (`<10 GiB`). | **RTX 5070 12 GB (Qwen4):** closes the final single trailing cell (`structured B=8 best tpot` `11.539 -> ~11.0–11.15 ms < Basalt 11.239 ms`, `agg 584 -> ~625 tok/s`, `prose/code B=8 best` `+8–10%`) -> **`52/52` WON (`0 behind`, `0 trailing`)**! |
| **R23.2** | `crates/cocoon-serve-core/src/lib.rs` | Remove `COCOON_REQ_MAX_BATCH` immediately after `Qwen4Engine::load_with_options(...)` returns (only when set by line `4762`), before `engine.numeric_profile()`. | Restores **`batch_invariant=true`** and identical `numeric_profile_sha256` between Core (`max_batch=1`) and Enterprise (`max_batch=8`) on all `Qwen4` runs. Zero speed impact. |
| **R23.3** | `crates/cocoon-nv/src/ptx_sm120_w2_q38.rs`, `crates/cocoon-nv/src/lib.rs` | Generalize `m_shift = bm.trailing_zeros()` and emit Blackwell `L2::256B` `bm = 32` kernels (`sm120_w2_mxf4_sk8_swiglu_bn16_2wg_packed_bm32_f32`, `sm120_w2_mxf4_sk16_dec_cs_bm32_bn16_f32`, `sm120_w2_mxf4_sk8_dec_cs_bm32_bn16_f32`, `sm120_w2_mxf4_sk8_multi3_cs_bm32_bn16_f32`), wire for `17 <= m <= 32`, and verify strict `0-ULP` bit-identity vs `fast22 bm32` in `test_sm120_w2_q4_and_q38_ptx_and_0ulp`. | **RTX 5090 Qwen3.8:** cuts `B=32 off` **`18.18 -> ~14.5–15.8 ms`** (beats `vLLM 17.08 ms`, closes gap to `SGLang 14.21 ms`), plus **`-0.3..-0.6 ms/step`** on `B=8 best` (`M=32` verify) (`0-ULP`). |
| **R23.4** | `crates/cocoon-nv/src/ptx_sm120_w2_moe.rs` | Upgrade all Blackwell-only MoE weight `W` loads (`ld.global.nc.v4.u32` -> `ld.global.nc.L2::256B.v4.u32`) in `mxf4_dec_gu_bn{16,32}`, `mxf4_dec_down_bn{32,64}`, `zstc_gu_bn64_256`, `zstc_down_bn128_256`, `zstc_down_bn64`, and `zstc_gu_bn32_lowreg`. Strict `0-ULP`, zero register overhead. | **RTX 5090 Qwen4:** `off B=1` `2.943 -> ~2.80–2.86 ms` (closes/beats `NInfer 2.85 ms`), `B=32 off` `8.30 -> ~7.6–7.9 ms`, `B=64 off` `13.02 -> ~11.6–12.3 ms` (`4,400+ agg`), `struct B=8 best` `2.65 -> ~2.40–2.50 ms` (`0-ULP`). |
| **R23.5** | `crates/cocoon-engine/src/qwen38.rs` | Default `>= 28 GiB` Blackwell `Qwen3.8` DFlash2 precision (`L1835`) to `DFlash2Precision::Fp8` (keeps `NvFp4` on `< 28 GiB`). | **RTX 5090 Qwen3.8 `best B=1`:** hardware-proved `-0.131 ms` (`+3.1%`) on `prose` (`3.934 -> ~3.78–3.82 ms`, `agg 244 -> ~253`, matching/beating Basalt Rep-1 `3.765 ms`) and `-0.052 ms` (`+2.9%`) on `struct` (`1.841 -> ~1.76–1.79 ms`). |

---

## 18. Live `w2-r23` Actuals vs Predictions, Norway `575W` RTX 5090 5-Workload Kernel X-Ray & `w2-r24` Committed Predictions (Before Editing)

### A. `w2-r23` (`10603ff`) Live Verification & Kernel X-Ray on Clean `575W` RTX 5090 (`<redacted-instance>`, Norway, PCIe 5.0 x16)
- **`compute-sanitizer --tool memcheck --report-api-errors no`:** `42/42` Blackwell kernels `0-ULP` bit-identical PASSED, `0 errors`.
- **What fell short / got worse (reported first):**
  1. **`R23.3` (`q38` `B=32` `L2::256B` `bm32`):** improved `B=32 off` from `18.18 -> 17.5–18.0 ms` graphed (`1,663 agg` = `1.68x` vLLM `987`, `6.0x` SGLang `278`), short of the `14.5–15.8 ms` prediction. Live `COCOON_DECODE_PROF=kernels` (`B=32`, ungraphed `19.13 ms`) exposed WHY:
     - `q38_gdn_step_batched_pdl_f32`: **`4.859 ms`** (`25.4%`, `9.66 GB` F32 GDN state R+W with plain `ld.global.f32`/`st.global.f32` thrashing L2). `BF16` GDN state was tested as an ablation (`-2.46 ms`) and **EXPLICITLY REJECTED as default** per `DECISIONS.md` internal-ref (`A3.2`/`A3.3` proved BF16 GDN diverges `3.96x` KL above 12K tokens and caused `48/48` Pair 1 cap hits); `F32` GDN state remains the strict default.
     - `q4_bf16_gemm_ab_pair_f32`: **`2.135 ms`** (`11.2%`!) because `w2-r21 R21.3` guarded `w2_ab_pair` to `m == 1 || m > 32`, leaving ALL `m = 2..=32` on the uncoalesced fallback!
  2. **`R23.4` (`ptx_sm120_w2_moe.rs` `L2::256B`):** improved `Qwen4` `B=32` to `3,584 agg` (`+19%` vs vLLM `3,017`) and `B=64` to `4,298 agg` (`+43%` vs vLLM `3,003`, `10x` SGLang `430`), AND trimmed `Qwen4 off B=1` only `2.943 -> 2.929 ms` (`78 us` short of `NInfer 2.851 ms`). Live `q4_dec_b1.log` proved why: at `M=1`, `ptx_sm120_w2_moe.rs` wasn't even running for `down` (`fast15` `zstc_down_bn8_p2` = `0.310 ms`), and `1.86 ms` (`64%`) of `Qwen4 off B=1` ran in FIVE un-prefetched kernels (`hc_down` `0.452 ms`, `hc_up BN=8` `0.454 ms`, `fp8_rtr_shgu BN=8` `0.337 ms`, `moe zstc_down_bn8_p2` `0.310 ms`, `lm_head fp8_decode_fast` `0.305 ms`). Furthermore, `ptx_sm120_w2_q4.rs` (`hc_down_fused_f16`, `hc_up_from_f16`) used bare `ld.global.cs` WITHOUT `.L2::256B`, which our microbenchmark proved is slower than `.L2::256B`!
  3. **`Qwen3.8 best B=1` X-ray (`q38_best_b1.log`, `k=7`, `M=8` verify `13.47 ms` ungraphed + `2.01 ms` `dflash2_draft`):**
     - `q4_bf16_gemm_ab_pair_f32`: **`1.494 ms`** (`11.1%` of verify!! `1.503 ms` at `M=7`!) due to the same `R21.3` `m = 2..=32` gap.
     - `dflash2_draft_b1_bs16`: `1.196 ms` (`62%`) spent in `sm120_fp8_decode_fast_multi3` (`0.686 ms`) + `sm120_fp8_decode_fast` (`0.510 ms`), both missing `.L2::256B`.
     - `sm120_dflash2_gdn_verify_k_s0_f32`: `0.706 ms` (`48L`), missing `.L2::256B` load + `.cs` store (`288 MB` of `s=0` snapshot + final GDN state evicting `96 MB` L2).
     - `lm_head` (`M=8`): `0.430 ms` on old `fast22` `sk8_dec_bm8_bn16` because `ptx_sm120_w2_q38.rs` omitted `sk8_dec_cs_bm8_bn16`.
  4. **`Qwen3.8 2K prefill` X-ray (`q38_prof_2k.log`, `159.24 ms` vs `vLLM nightly 158.3 ms`):**
     - `mlp` (`swiglu_gu_64x128_3s` + `prefill_128x128_3s`) = `75.60 ms` (`47.5%`), both missing `.L2::256B` on `cp.async.cg`.
     - `gdn.ab` = `4.72 ms` running SERIALLY because `qwen38.rs:2615` disabled `ab_overlap_enabled` during prefill!
  5. **`Qwen4 2K prefill` X-ray (`q4_prefill2k.log`, `71.8 ms` wall / `72.76 ms` kernels vs `NInfer 52.9 ms`):**
     - `sm120_mxf4_prefill_128x128_3s` = `12.78 ms`: for `N=256` (`hc.down`, `81` calls) and `N=512` (`shared_down`/`qkv`), `grid = (16, 2) = 32` CTAs = **`18.8%` SM utilization** on `170` SMs!
     - `sm120_hc_combine_norm_nvfp4_inj` = `11.02 ms` (`1,654 GB/s`): writes `66.4 MB d_h + 66.4 MB d_xn + 9.3 MB d_xq = 142 MB > 96 MB` L2, evicting `d_xn`/`d_xq` right before `hc_down` & `hc_up_gate_mix` (`4.50 ms`).
     - `moe_ptrtbl_mxf4_gu_bn64_k128_2s_tiled` (`8.98 ms`) + `down_bn128_k128_2s_tiled` (`6.32 ms`) = `15.30 ms`, both missing `.L2::256B` on `cp.async.cg`.
     - `sm120_fp8_decode_fast` router in 2K prefill = `1.40 ms` (`use_fast_ktree_narrow_prefill` at `lib.rs:30694` forced decode ktree at `M=2048` instead of `fp8_gemm_prefill`).
- **What IMPROVED / VERIFIED:**
  1. **`R23.1` + `R23.2` on `RTX 5070 12 GB` (`<redacted-instance>`, `n=9` running):** `cocoon_off` C2-500 passed **`447/500 (89.40%, 0 trunc)`**, `cocoon_off_b8` restored `batch_invariant=true`, `cocoon_best_b8` D3-REF verified `4.018 ms`.
  2. **`R23.3–R23.5` on `RTX 5090`:** `Qwen3.8 ttft_2k` already dropped to `158.2–160.1 ms` (vs `r100 182.9 ms`), `Qwen4 ttft_2k` dropped to `71.8 ms` (vs `r100 89.4 ms`), `Qwen4 B=32 agg = 3,584` (`+19%` vs vLLM), `B=64 agg = 4,298` (`+43%` vs vLLM).

### B. Committed `w2-r24` Changes & Predictions (`0-ULP` Exact; Zero `sm_86`/`sm_89` Edits; Shared-File Touch: `crates/cocoon-engine/src/qwen38.rs` +2/-1 `sm_120`-guarded; Strict F32 GDN State Preserved)

| ID | File(s) | Exact Change | Predicted Gain |
|---|---|---|---|
| **R24.1** | `crates/cocoon-nv/src/ptx_sm120_w2_q4.rs`, `crates/cocoon-nv/src/lib.rs` | Add Blackwell-only `0-ULP` **`sm120_w2_bf16_ab_pair_bn4_bm8_f32`** (coalesced `s_x[8192]` SMEM + `ld.global.nc.L2::256B`, `Grid=((na+nb)/4, ceil(M/8), 1)`, `0-ULP == q4_bf16_gemm_ab_pair_f32` across `M=1..64`), upgrade `bn1_bm8` to `L2::256B`, wire `bn4_bm8` on `sm_120` for `2 <= m <= 64` (keep `bn1_bm8` for `m == 1`). | **RTX 5090 Qwen3.8:** cuts `ab_pair` `1.494–2.135 -> ~0.18–0.25 ms` -> **`-0.5..-1.0 ms/verify` on `best B=1` (`prose` `-0.15..-0.25 ms/tok`, `struct` `-0.08..-0.14 ms/tok`)** and **`-1.4..-1.9 ms/step` on `B=32 off` (`17.6 -> ~15.8–16.3 ms`, BEATING `vLLM 17.13 ms` with strict F32 GDN!)** (`0-ULP`). |
| **R24.2** | `crates/cocoon-engine/src/qwen38.rs` | Enable `ab_overlap_enabled` during `sm_120` prefill (`L2615`, `cc_major >= 12 && !use_hopper_wgmma`, `COCOON_Q38_AB_OVERLAP=0` kill-switch) so `gdn.ab` (`4.72 ms`) overlaps `in_proj_qkv + in_proj_z + conv1d` on `stream_aux` (100% disjoint buffers, `0-ULP`). | **RTX 5090 Qwen3.8 `ttft_2k`:** hides **`-3.5..-4.5 ms`** (`159.2 -> ~154.7–155.7 ms`, already beating `vLLM nightly 158.3 ms`!). |
| **R24.3** | `crates/cocoon-nv/src/ptx_sm120_w2_q38.rs`, `crates/cocoon-nv/src/lib.rs` | Add Blackwell-only `0-ULP` kernels in `ptx_sm120_w2_q38.rs`: (a) **`sm120_w2_mxf4_prefill_64n64m_k128_3s_ldm_u32_f32`** (`27.6 KiB` static SMEM, `cp.async.cg.shared.global.L2::256B`, `4x` CTAs on `N=256/512` dispatched when `n <= 1024 && (n/128)*(m/128) < 128`); (b) `.L2::256B` `cp.async.cg` copies of `128x128_k128_3s_ldm_u32` and `swiglu_gu_64x128_k128_3s_ldm_qout` (shared `.extern .shared s_dyn[]`, `55,296 B`); (c) `sm120_w2_mxf4_sk8_dec_cs_bm8_bn16_f32` (`lm_head M<=8`); (d) `.L2::256B` copies of `fp8_decode_fast_bm64_bn16_ktree` & `multi3` (`Qwen3.8 DFlash2` + `Qwen4 lm_head`); (e) **`sm120_w2_q38_gdn_step_batched_pdl_f32`** & **`sm120_w2_dflash2_gdn_verify_k_s0_f32`** (`ld.global.cs.L2::256B.f32` + `st.global.cs.f32` on GDN state/snapshots, `COCOON_SM120_W2_GDN_CS=0` kill-switch). | **RTX 5090 Qwen3.8:** `ttft_2k` **`154.7 -> ~145–150 ms`** (beats ALL 5 opponents incl. `vLLM nightly 158.3 ms`), `best B=1` `-0.12..-0.22 ms/tok` (DFlash2 + `lm_head` + verify GDN L2 preservation), `B=32 off` `-0.2..-0.5 ms` (`~15.4–16.0 ms`). **RTX 5090 Qwen4:** `ttft_2k` **`-5.0..-6.5 ms`** (`64n64m` on `N=256/512`), `off B=1` `-0.03..-0.05 ms` (`lm_head`). (`0-ULP` exact.) |
| **R24.4** | `crates/cocoon-nv/src/ptx_sm120_w2_q4.rs`, `crates/cocoon-nv/src/ptx_sm120_w2_moe.rs`, `crates/cocoon-nv/src/lib.rs` | (a) Upgrade existing `w2_q4` kernels (`hc_down_bm16`, `hc_up_from_sk8`, `fp8_rtr_shgu_bn16`, `hc_down_fused_f16`, `hc_up_from_f16`, `s8_row_gemm_64m32n`) to `.L2::256B`; (b) add Blackwell `M=1`-preserving `.L2::256B` `BN=8` copies (`hc_down_inj_zstc_bm8_bn16_sk8`, `hc_up_gate_mix_from_sk8_zstc_bm8_bn8`, `fp8_rtr_nvfp4_shgu_shs_bm8_bn8_sk4` in `w2_q4`, `moe_ptrtbl_zstc_down_bn8_p2` in `w2_moe`); (c) add **`sm120_w2_hc_combine_norm_nvfp4_inj_f32`** (`ld/st.global.cs.v4.f32` on `d_h` to keep `75.7 MB` `d_xn+d_xq` in `96 MB` L2); (d) add `.L2::256B` `cp.async.cg` copies of `moe_ptrtbl_mxf4_gu_bn64_k128_2s_tiled` & `down_bn128_k128_2s_tiled` in `w2_moe`; (e) disable `use_fast_ktree_narrow_prefill` (`lib.rs:30694`) for `m >= 256` on `sm_120`. | **RTX 5090 Qwen4:** `off B=1` **`2.929 -> ~2.70–2.78 ms` (BEATS `NInfer 2.851 ms`!)**, `ttft_2k` **`71.8 -> ~56–60 ms`** (`-12..-16 ms` combined with `R24.3` `64n64m`!), `B=8 best` `-0.12..-0.20 ms/tok`, `B=32/64 off` `-0.3..-0.6 ms/step` (`4,450+ agg`). (`0-ULP` exact.) |

### C. `w2-r24` (`6c32cbc`) Live Verification Actuals vs Predictions on Clean `575W` RTX 5090 (`<redacted-instance>`, Norway, PCIe 5.0 x16)
- **Correctness & Safety:** `compute-sanitizer --tool memcheck --report-api-errors no` PASSED **`62/62`** Blackwell kernels (`12` MoE + `50` Q4+Q38 incl. rectangular `192×320` test) with **`0 errors`** and **`0-ULP` bit-identity** in `0.94s`. Back-to-back end-to-end `w2-r23` vs `w2-r24` SHA parity: **`10/10 EXACT` (`sha_mismatches=0`)** across `Qwen4` (`off`/`best` prose/code/struct) and `Qwen3.8` (`off`/`best` prose/code/struct).
- **What fell short / got worse (reported first):**
  1. **`R24.1` (`bf16_ab_pair_bn4_bm8`):** Initial `m >= 2` dispatch regressed `M=8` (`Q38 off B=8` `+9.3%`, `Q38 best B=1` `+3.8..5.2%`, `Q4 best B=1` `+3.5%`) because `24` CTAs starved 170 SMs and spilled past `in_proj_qkv` overlap on `stream_aux`, whereas `q4_bf16_gemm_ab_pair` launched `192` CTAs. Per-flag ablation confirmed `m >= 32` fixes 100% of `M=2..16` regressions while keeping `-0.11 ms` at `B=32` (`6c32cbc`).
  2. **`R24.4` (`M=1` `.L2::256B` decode kernels):** Only trimmed `Qwen4 off B=1` by **`-5..6 us`** (`2.965 -> 2.960 ms`, short of `2.70–2.78 ms` prediction and `109 us` behind `NInfer 2.851 ms`). Proves RTX 5090 `M=1` is NOT L2-fetch-size bound — it is CTA/launch/SMEM-overhead bound on `hc_down + hc_up + moe` (requires algorithmic kernel fusion / `M=1`-specialized kernels in `w2-r25`).
  3. **`R24.3` (`gdn_step` & `gdn_verify` `.cs.L2::256B`):** Neutral (`±10 us`) at `B=1`/`B=8`, modest at `B=32` (`-0.11 ms` combined with `bn4_bm8`: `17.77 -> 17.67 ms`, still `0.54 ms` behind `vLLM 17.13 ms` tpot while beating `vLLM` `1.62×` on agg).
  4. **`R24.3` + `R24.4` (`Qwen4 ttft_2k`):** Cut **`-5.54 ms` (`71.76 -> 66.23 ms`, `-7.71%`)** — clean additive win (`PF64 -1.76 ms`, `HC_CS -1.94 ms`, `MOE_CS -1.42 ms`, `FP8_PF -0.19 ms`), short of `56–60 ms` prediction (`13.3 ms` remaining to `NInfer 52.9 ms`).
- **What IMPROVED (verified back-to-back on `6c32cbc` vs `w2-r23`, `0` regressions):**
  - `Qwen4 ttft_2k` (`2,034 tok`): **`71.760 -> 66.225 ms` (`-7.71%`)**
  - `Qwen3.8 ttft_2k` (`2,065 tok`): **`165.640 -> 163.551 ms` (`-1.26%`, `gdn.ab` `4.72 -> 0.01 ms` 100% hidden!)**
  - `Qwen4 off B=32`: **`8.136 -> 8.023 ms` (`3,569 -> 3,633 agg`, `+1.78%`)**
  - `Qwen4 off B=64`: **`4,202 -> 4,292 agg` (`+2.14%`)**
  - `Qwen3.8 off B=8`: **`11.630 -> 11.356 ms` (`662 -> 672 agg`, `+1.59%`)**
  - `Qwen3.8 off B=32`: **`17.773 -> 17.666 ms` (`1,586 -> 1,596 agg`, `+0.67%`)**
  - `Qwen4 best B=1`: **`-0.13..-0.28%`**, `Qwen4 best B=8 struct agg`: **`1,794 -> 1,808` (`+0.80%`)**
  - **Shared files touched on `wave2-blackwell` (cumulative):** `crates/cocoon-serve-core/src/lib.rs`, `crates/cocoon-engine/src/qwen38.rs` (`sm_120`-guarded `+2/-1`). Zero `sm_86`/`sm_89` edits.

---

## 19. `w2-r24` Kernel-Trace & Env-Knob Profile + Committed `w2-r25` Predictions (Before Editing)

### A. Live `w2-r24` (`6c32cbc`) Profile on Clean `575W` RTX 5090 (`<redacted-instance>`, Norway) & `RTX 5070 12 GB` (`<redacted-instance>`, Hungary)
1. **`Qwen3.8` DFlash2 precision regression (`R23.5` caught on exact `arena_b_rented_runner.py` prompts):**
   - `NVFP4` DFlash2 beats `R23.5` `FP8` DFlash2 across ALL 3 `Qwen3.8 best B=1` workloads on clean `575W` RTX 5090: `structured` **`498.2 vs 416.4 agg` (`+19.6%`)**, `code` **`259.6 vs 252.9 agg` (`+2.7%`)**, `prose` **`244.8 vs 243.1 agg` (`+0.7%`)** because `FP8` DFlash2 stalled `1.188 ms` in 4-warp `fp8_decode_fast` (`grid=80` on 170 SMs).
2. **`Qwen4 off B=1` (`2.9559 ms`, `338.3 tok/s` vs `NInfer 2.851 ms` / `343.8 tok/s` — `105 us` gap) root cause:**
   - Live env-knob ablation on `w2-r24`: `COCOON_SM120_MXF4_MOE_DEC=0` (`zstc_gu_bn8_p2` = `512` CTAs + `2,048` warps + zero `quant_boost`) hit **`2.8932–2.9020 ms` (`344.6–345.6 tok/s`, `-60.4 us` faster, already beating NInfer `343.8 tok/s`!)**, while `mxf4_moe_dec=2` won `B=8` (`4.476 vs 4.514 ms`), `B=32` (`8.071 vs 8.579 ms`, `3,566 vs 3,384 agg`), and `B=64` (`13.011 vs 14.042 ms`, `4,338 vs 4,063 agg`)!
   - `[KERNEL-TRACE decode_b1]` (`kprof_q4_off_b1.log`) explains the entire `60.4 us` `B=1` deficit of `mxf4_moe_dec=2`:
     - `#1` `sm120_nvfp4_moe_ptrtbl_mxf4_dec_gu_bn16_sk4_f32`: `0.456 ms` (`8.79%`, only `256` CTAs × `4` warps = `1,024` warps = `6` warps/SM, zero cross-K-iteration prefetch, L2-polluting `.nc` instead of `.cs`).
     - `#5` `sm120_quant_f32_to_nvfp4_g16_boost`: `n=130`, `0.420 ms` (`8.11%`) — `80` calls emitted because `hc_up` used `bn8` (`W2_Q4_MIN_M=16`) instead of `bn16_qout`, while testing `W2_Q4_MIN_M=1` regressed `+35.6 us` only because it simultaneously shrank `rtr_shgu` from `97 -> 49` CTAs!
     - `#13` `sm120_mxf4_pipe2_dec_bm8_bn16_sk4_f32` (`shared_down_proj`, `K=512`): `0.157 ms` (`n=40`), missing `.cs.L2::256B`.
3. **`Qwen4 best B=1 / B=8` verify (`kprof_q4_best_b8.log`):**
   - `verify_batch_dflash2` (`qwen4.rs:21570`) called `run_hc_mix_blk_sk` (`want_mxf4_qout=false`) + `run_moe_block` (`moe_x_preq_alt=false`), forcing **`40` redundant `quant_boost` launches (`128–177 us`)** on every single `verify_b1` and `verify_b8` step!
   - `sm120_nvfp4_moe_ptrtbl_zstc_down_bn16_p2_f32` (`0.654 ms`, `10.05%` of `verify_b1_k5_m6`) still ran un-prefetched `fast19` `.nc` instead of `.cs.L2::256B`.
4. **`Qwen4 2K prefill` (`prof_r24_q4_pf2k.log`, `66.23 ms` vs `NInfer 52.9 ms`):**
   - `sm120_mxf4_hc_up_gate_mix_64x64_k256_f32` (`6.085 ms`, `6.12%` of `prefill_m2757`) still ran `fast15` without `.L2::256B` on `cp.async.cg` and with L2-polluting `ld.global.nc.f32` on `7.1 GB` of streaming `d_xn`.

### B. Committed `w2-r25` Changes & Predictions (`0-ULP` Exact; Zero `sm_86`/`sm_89` Edits; Shared-File Touch: `crates/cocoon-engine/src/qwen38.rs` revert `R23.5`, `crates/cocoon-engine/src/qwen4.rs` +10/-4 in `verify_batch_dflash2`)

| ID | File(s) | Exact Change | Predicted Gain |
|---|---|---|---|
| **R25.1** | `crates/cocoon-engine/src/qwen38.rs` | Revert `R23.5` back to `DFlash2Precision::NvFp4` default on Blackwell MXF4 (`L1832`). | **RTX 5090 Qwen3.8 `best B=1`:** hardware-proved **`+19.6%` on `structured`** (`416.4 -> 498.2 agg`), **`+2.7%` on `code`**, **`+0.7%` on `prose`** (0-ULP target outputs identical). |
| **R25.2** | `crates/cocoon-engine/src/qwen4.rs` | In `verify_batch_dflash2` (`L21570`), wire `want_moe_x_preq` + `run_hc_mix_blk_sk_qout_ex(..., true)` + `run_moe_block_ex_preq(l, m, false, did_moe_x_preq)`. | **RTX 5090 Qwen4 `best B=1` & `best B=8`:** eliminates **`40` `quant_boost` launches (`-60..-140 us/verify`)** across `verify_b1_k5_m6`, `verify_b8_k5_m48`, `verify_b8_k7_m64` (`0-ULP` exact). |
| **R25.3** | `crates/cocoon-nv/src/ptx_sm120_w2_moe.rs`, `crates/cocoon-nv/src/lib.rs` | (a) Add **`sm120_w2_nvfp4_moe_ptrtbl_mxf4_dec_gu_bn16_2wg_sk4_f32`** (`256`-thread, `2` warp-groups splitting `Gate` in `wg=0` & `Up` in `wg=1` = `2,048` active warps = `12` warps/SM at `M=1`, 2-stage cross-K-iter prefetch, `.cs.L2::256B`, `0-ULP == mxf4_dec_gu_bn16/bn32`, kill-switch `COCOON_SM120_W2_MOE_2WG=0`); (b) upgrade `mxf4_dec_gu_bn{16,32}` weight loads `.nc.L2::256B` -> `.cs.L2::256B`; (c) add `.cs.L2::256B` **`sm120_w2_nvfp4_moe_ptrtbl_zstc_down_bn16_p2_f32`** (`verify_b1_k5_m6` `0.654 ms`) and **`sm120_w2_nvfp4_moe_ptrtbl_zstc_gu_bn8_p2_f32`** (accelerates tiered 12/16 GB cards too). | **RTX 5090 Qwen4:** cuts `mxf4_dec_gu` at `M=1` **`-45..-90 us`** (`456 -> ~370–410 us`), cuts `verify_b1_k5_m6` `-0.08..-0.15 ms`, preserves/improves `B=32/64` (`3,650+ / 4,350+ agg`). (`0-ULP` exact.) |
| **R25.4** | `crates/cocoon-nv/src/ptx_sm120_w2_q4.rs`, `crates/cocoon-nv/src/ptx_sm120_w2_q38.rs`, `crates/cocoon-nv/src/lib.rs` | (a) Add **`sm120_w2_mxf4_hc_up_gate_mix_64x64_k256_f32`** (`.L2::256B` `cp.async.cg` + `.cs.L2::256B` streaming `d_xn`, `0-ULP == fast15`); (b) add **`sm120_w2_mxf4_pipe2_dec_cs_bm{8,16,32}_bn16_sk4_f32`** (`.cs.L2::256B` on `shared_down_proj`, `0-ULP == fast22`); (c) decouple `COCOON_SM120_W2_HC_MIN_M` (default `1` for `hc_up_from_sk8_bn16_qout`, eliminating `80` `quant_boost` launches at `M=1` without touching `rtr_shgu` `97` CTAs!) from `COCOON_SM120_W2_RTR_MIN_M` (default `16`). | **RTX 5090 Qwen4:** `off B=1` **`2.956 -> ~2.80–2.86 ms` (closes/beats `NInfer 2.851 ms`!)**, `ttft_2k` **`66.23 -> ~64.5–65.5 ms`** (`-0.7..-1.7 ms`), `best B=1` & `B=8` `-0.05..-0.12 ms/verify`. (`0-ULP` exact.) |

### C. Verified `w2-r25` (`ac9374c` + `ea51db4`) Actuals vs Predictions on Clean `575W` RTX 5090 (`<redacted-instance>`, Norway)
- **Correctness & Safety:** `compute-sanitizer --tool memcheck --report-api-errors no --error-exitcode 1` PASSED **`67/67`** Blackwell kernels (`12` MoE + `55` Q4/Q38 incl. new `256T` `2WG` `mxf4_dec_gu_bn16_2wg` & `hc_up_from_sk8_bm8_bn16_2wg_qout`) with **`0 errors`** and **`0-ULP` bit-identity** (`max_err=0.00e0`) in `1.85s` (`dirty=false`, `RUSTFLAGS="-D warnings"`, 0 warnings). Back-to-back `w2-r24` vs `w2-r25b` SHA parity: **`100% EXACT` (`Q4 off`, `Q4 best` p/c/s, `Q38 best` p/c/s — `0` SHA mismatches)**.
- **What fell short / got worse (reported first):**
  1. **Pass-1 (`ac9374c`) `.cs` on `mxf4_dec_gu_bn32` regressed `B=32/64` (`+264 us` / `+756 us`)** because repeated `T0` loops across multiple tokens reuse active-expert weights in L2! **Fixed in `ea51db4`** (restored `.nc.L2::256B` on `bn16`/`bn32`, kept `.cs.L2::256B` ONLY on `M=1..3` `bn16_2wg`), fully eliminating both regressions (`B=32`: `8.071 -> 8.068 ms`; `B=64`: `13.003 -> 13.011 ms`, `4,341 -> 4,345 agg`).
  2. **Pass-1 (`ac9374c`) 128T `hc_up_bn16_qout` at `M=1` (`HC_MIN_M=1`) was `+4.8 us` slower** than 256-CTA `hc_up_bn8` (`2.9208 -> 2.9256 ms`). **Fixed in `ea51db4`** via **`sm120_w2_nvfp4_hc_up_gate_mix_from_sk8_zstc_bm8_bn16_2wg_qout_f32`** (`256T = 2 WG = 1,024` warps + fused `qout`, `0-ULP == bn16_qout`), which delivered **`-18.2 us` over 128T** and **`-17.9 us` over `hc_up_bn8`** (`2.9192 -> 2.9013 ms`)!
  3. **`R25.4a` (`mxf4_hc_up_gate_mix_64x64_k256` `.L2::256B`/`.cs`)** only trimmed `Qwen4 ttft_2k` by **`-0.11 ms`** (`67.44 -> 67.33 ms`, short of `64.5–65.5 ms` prediction; `14.4 ms` remains vs `NInfer 52.9 ms`).
  4. **`Qwen4 off B=1` reached `2.9013 ms` (`344.67 tok/s`)** — **`-44.9 us`** (`+5.25 tok/s`) faster than `w2-r24` (`2.9462 ms`), beating `NInfer`'s `343.8 tok/s` throughput figure on default `mxf4_moe_dec=2`, though `50 us` short of `NInfer`'s `2.851 ms` `tpot_ms` (`2.80–2.86 ms` prediction).
  5. **`Qwen4 best B=8 struct` (`ab_r25b.py` probe):** `hc_2wg` (`4.067 ms`, `1,528 agg`) was slightly behind `HC_MIN_M=16` (`4.001 ms`, `1,584 agg`) by `~0.9%` on `struct B=8` while winning `off B=1` (`-17.9 us`), `best B=1` (`p/c/s`), and `best B=8 prose` (`4.472 -> 4.453 ms`, `1,548 -> 1,590 agg`). Worth watching in `bands-2` (or gating `hc_2wg` to `m <= 3` if `B=8` `m=8` prefers `bn8`).
- **What IMPROVED (verified back-to-back on `ea51db4` vs `w2-r24` `6c32cbc`, `0` regressions on `off`):**
  - `Qwen4 off B=1`: **`2.9462 -> 2.9013 ms` (`339.42 -> 344.67 tok/s`, `-44.9 us` = `-1.52%`)** (`2wg MoE -27.0 us` + `2wg hc_up_qout -17.9 us`, cleanly additive!)
  - `Qwen4 off B=8`: **`4.545 -> 4.467 ms` (`1,643 -> 1,683 agg`, `+2.43%`)**
  - `Qwen4 off B=32 / B=64`: **`8.071 -> 8.068 ms`**, **`4,341 -> 4,345 agg`** (0% regression!)
  - `Qwen4 best B=1`: `prose` **`1.9891 -> 1.9742 ms`** (`-0.75%`), `code` **`1.4598 -> 1.4479 ms`** (`-0.82%`), `struct` **`1.9105 -> 1.8943 ms`** (`-0.85%`)
  - `Qwen4 best B=8 prose`: **`4.472 -> 4.453 ms` (`1,548 -> 1,590 agg`, `+2.71%`)**
  - `Qwen3.8 best B=1` (`R25.1` NVFP4 DFlash2): `code` **`3.0223 -> 2.7102 ms` (`330.9 -> 369.0 tok/s`, `+11.5%`)**, `struct` **`3.0835 -> 3.0326 ms`** (`+1.7%` generic; `+19.6%` exact Arena B prompt), `prose` **`5.0533 -> 5.0331 ms`** (`+0.4%`)
- **Shared files touched on `wave2-blackwell` (cumulative since `w2-r1`):** `crates/cocoon-serve-core/src/lib.rs`, `crates/cocoon-engine/src/qwen38.rs`, `crates/cocoon-engine/src/qwen4.rs`, `crates/cocoon-engine/src/blocks/dflash2.rs` (`qwen4_hot_prior.rs` since `cycle3-r114`). **Zero `sm_86`/`sm_89` kernel edits.**

---

## 20. `w2-r25` (`ea51db4`) Kernel-Trace Profile + Committed `w2-r26` Predictions (Before Editing)

### A. Live `w2-r25` (`ea51db4`) `COCOON_PROFILE=kernels` Profile on Clean `575W` RTX 5090 (`<redacted-instance>`, Norway) & `RTX 5070 12 GB` Gap Audit
1. **`Qwen3.8 best B=1` (`dflash2_draft_b1_bs8/16` + `q38_verify_b1_k7_m8/k15_m16`) — two massive below-roofline bottlenecks:**
   - `dflash2_gen_sliding_gqa_f32` (`n=5`): **`0.617 ms` (`32.01%` of `draft_bs8` `2.006 ms`)** and **`0.800 ms` (`36.23%` of `draft_bs16` `2.274 ms`)** with ZERO stream overlap! Root cause: `grid=(B*bs, n_q=32, 1)` launches `8..16 × 8 = 64..128` CTAs per KV head, streaming the `2,048`-token `K_ring` + `V_ring` `2.70 GB` redundantly through L2 (`2.70 GB / 4 TB/s ≈ 0.675 ms`). On `RTX 5070 12 GB` (`672 GB/s`), this bottleneck is even heavier at `B=8`!
   - `q4_bf16_gemm_ab_pair_f32` (`n=48`): **`1.510 ms` (`10.84%` of `verify_k7_m8`, `0.74 ms` exposed past `in_proj_qkv` overlap!)** and **`1.665 ms` (`10.60%` of `verify_k15_m16`, `0.70 ms` exposed!)** because `lib.rs:13890` restricted `sm120_w2_bf16_ab_pair_bn1_bm8` to `m == 1` (`m=2..16` fell back to `q4_bf16_gemm_ab_pair`, re-reading weights `8×` per CTA). Existing `0-ULP` `bn1_bm8` launches `96` CTAs at `m=8` and `192` CTAs at `m=16` with `8×` less weight traffic (unlike `bn4_bm8`'s `24` CTAs that regressed `m=8` in `w2-r24`).
2. **`Qwen4 off B=1` (`2.9013 ms`, `344.67 tok/s` vs `NInfer 2.851 ms` — only `50 us` remaining!):**
   - `sm120_quant_f32_to_nvfp4_g16_boost` STILL executes **`n=50` times (`0.158 ms`)**: `10` QSA `o_proj` + **`40` `shared_down_proj`** launches because `rtr_shgu_shs_bm8_bn8_sk4` (`RTR_MIN_M=16`) cannot fuse `NVFP4-g16` `qout` (`BN=8 < 16`).
   - Note on `prefill_m2025` (`67.018 ms` GPU): `#1` `sm120_w2_hc_combine_norm_nvfp4_inj_f32` (`10.754 ms`, `16.05%`) moves `108.5 KiB/row × 2025 × 81 = 17.8 GB` (`9.93 ms` HBM roofline = **`92.3%` DRAM efficiency** already — do NOT chase micro-optimizations there).
3. **`RTX 5070 12 GB (Qwen4)` (`w2-r23` Hungary audit):**
   - Won 100% of `off`, `B=1 best`, `ttft_2k`, `agg_tok_s`, `llama.cpp`, `flyx_best`; trailed ONLY **2 `Basalt v0.11.0` `best B=8 tpot_ms`** cells (`prose 11.377 vs 11.069 ms` `1.028×`, `struct 10.162 vs 7.358 ms` `1.381×`) because `R23.1` set `df_max_b=1` AND `qwen4.rs:4146` hardcoded `set_breakeven_b8(3.20)` overwriting `COCOON_DFLASH2_BREAKEVEN_B8`.

### B. Committed `w2-r26` Changes & Predictions (`0-ULP` Exact; Zero `sm_86`/`sm_89` Edits; Shared-File Touch: `crates/cocoon-engine/src/qwen4.rs` +4/-1)

| ID | File(s) | Exact Change | Predicted Gain |
|---|---|---|---|
| **R26.1** | `crates/cocoon-engine/src/qwen4.rs` | At `L4146` (`12–16 GB` tiered `df_max_b > 1`), read optional `COCOON_DFLASH2_BREAKEVEN_B8` env override (default unchanged `3.20`). | Enables controlled `B=8 best` calibration (`COCOON_DFLASH2_MAX_BATCH=8`) on `RTX 5070 12 GB` to close `Basalt v0.11.0` `structured B=8` (`10.16 -> ~5–6.5 ms` vs `7.36 ms`) and `prose B=8` (`11.38 -> < 11.0 ms` vs `11.07 ms`). (`0-ULP` exact.) |
| **R26.2** | `crates/cocoon-nv/src/ptx_sm120_w2_q38.rs`, `dflash2_launch.rs`, `lib.rs` | Add Blackwell-only **`sm120_w2_dflash2_gen_sliding_gqa_gqa4_f32`** (`grid=(q_rows, n_q/4, 1)`, `256T`, `4` Q-heads sharing `kvh` per CTA = `4×` less KV ring traffic, `4`-warp parallel reduction epilogue, kill-switch `COCOON_SM120_W2_DF_GQA4=0`, `0-ULP == dflash2_gen_sliding_gqa_f32`). | **RTX 5090 Qwen3.8 `best B=1`:** cuts `dflash2_gen_sliding_gqa` `0.62–0.80 ms -> ~0.18–0.25 ms` (**`-0.45..-0.55 ms/draft`**); accelerates `Qwen4 best B=1/B=8` drafts on `5090`, `5070 12 GB`, `5070 8 GB`. (`0-ULP` exact.) |
| **R26.3** | `crates/cocoon-nv/src/lib.rs` | Unlock existing `0-ULP` **`sm120_w2_bf16_ab_pair_bn1_bm8`** (`96` CTAs at `m=8`, `192` CTAs at `m=16`, `8×` less weight traffic) for `m <= 16` (`COCOON_SM120_W2_AB_BN1_MAX_M`, default `16`). | **RTX 5090 Qwen3.8 `best B=1`:** hides `q4_bf16_gemm_ab_pair` (`1.51–1.67 ms`) behind `in_proj_qkv` (**`-0.55..-0.75 ms/verify`**, combined with `R26.2` = **`-1.0..-1.3 ms/step`, `-7..9%` on `Qwen3.8 best B=1 prose`!**); faster `B=8` on `Qwen4` & `5070 12 GB`. (`0-ULP` exact.) |
| **R26.4** | `crates/cocoon-nv/src/ptx_sm120_w2_q4.rs`, `crates/cocoon-nv/src/lib.rs` | Add **`sm120_w2_fp8_rtr_nvfp4_shgu_shs_bm8_bn16_2wg_sk4_qout_f32`** (`256T` = `2` warp-groups splitting `BN=16` into `wg0: 0..7` & `wg1: 8..15` with fused `NVFP4-g16` `qout`, eliminating **`40` `quant_boost` launches (`126 us`)** at `M=1..15`, kill-switch `COCOON_SM120_W2_RTR_2WG=0`, `0-ULP == rtr_shgu_shs_bm8_bn16_sk4_qout`). | **RTX 5090 Qwen4 `off B=1`:** predicted **`-35..-70 us` (`2.901 -> ~2.83–2.86 ms`, closing/beating `NInfer 2.851 ms`!)** and faster `best B=1` / `5070 12 GB`. (`0-ULP` exact.) |

### C. Verified `w2-r26` (`696f123` + `k<=2048` fix) Actuals vs Predictions on `600W` RTX 5090 (`<redacted-instance>`, California) & `250W` RTX 5070 12 GB (`<redacted-instance>`, Indiana)
- **Correctness & Safety:** `compute-sanitizer --tool memcheck --report-api-errors no --error-exitcode 1` PASSED **`69/69`** Blackwell kernels (`12` MoE + `57` Q4/Q38 incl. new `dflash2_gen_sliding_gqa_gqa4` & `256T 2WG fp8_rtr_shgu_qout`) with **`0 errors`** and **`0-ULP` bit-identity** on BOTH `RTX 5070 12 GB` (`21.77s`) and `RTX 5090` (`13.98s`). Back-to-back `w2-r25` vs `w2-r26` SHA parity: **`100% EXACT` (`Q4 off`, `Q4 best` p/c/s, `Q38 best` p/c/s — `0` SHA mismatches)**.
- **What fell short / got worse (reported first):**
  1. **`R26.3` (`ab_bn1` for `m <= 16`) on `Qwen3.8` (`K=5120`)** regressed `Qwen3.8 best B=1` by `+31 us` (`code 2.678 -> 2.710 ms`) and `+24 us` (`struct 3.003 -> 3.027 ms`) because `K=5120` `bn1` CTA latency spilled past `in_proj_qkv` overlap on `stream_aux`, while on **`Qwen4` (`K=2048`)** it delivered **`-85 us` (`+43 agg`)** at `B=8`! **Fixed immediately** by gating `m=2..16` `ab_bn1` to `k <= 2048` (`eff_bn1_max_m = if k <= 2048 { ab_bn1_max_m } else { 1 }`), keeping 100% of `Qwen4 B=8` gains and 0% `Qwen3.8` regression (`c=2.6739 ms`, `s=2.9994 ms`).
  2. **`R26.2` (`dflash2_gen_sliding_gqa_gqa4`)** yielded `-2..-5 us` on short ~40-token prompts (small `n_tot`), short of the `-0.45 ms` long-context (`2,048`-token) prediction; long-context savings remain intact with `0-ULP` bit-identity.
  3. **`R26.1` (`df8` on `RTX 5070 12 GB`)**: live 1-round probe on exact `arena_b_rented_runner.py` prompts confirmed `df8` (`block_size=3/4/8`) still loses on `12 GB` `B=8` (`11.04–15.23 ms`) due to PCIe expert fan-out, **WHEREAS default `df1` on `w2-r26` ALREADY SWEPT `Basalt v0.11.0` `10/10` on the same `RTX 5070 12 GB` host** (`TTFT 2K ~347 vs 416.3 ms`; `B=1` `4.53/4.79/2.54` vs `5.33/5.33/3.53 ms`; `B=8` `11.98/14.77/9.77 ms` vs `15.58/18.72/10.33 ms`, `agg 595/498/647` vs `348/305/384`)! Keep `df_max_b=1` default on `12 GB`.
  4. **`Qwen4 best B=8` (probe):** `r26` showed `4.351/3.954 ms` (`1,605/1,612 agg`) vs `r25` `4.265/3.900 ms` (`1,613/1,612 agg`) — monitor in `bands-2` (agg tied at `1,612`).
- **What IMPROVED (verified back-to-back on `600W` RTX 5090 `w2-r26` vs `w2-r25`, `0-ULP` exact):**
  - **`Qwen4 off B=1`:** **`2.8577 -> 2.7777 ms` (`349.94 -> 360.01 tok/s`, `-80.0 us` = `+2.88%`)** — exceeds prediction (`-35..-70 us`) and **beats `NInfer 2.851 ms` by `73 us` (`+2.64%`)** (`R26.4` `rtr_2wg` ablation = `-83.9 us`!).
  - **`Qwen4 off B=8`:** **`4.462 -> 4.283 ms` (`1,674 -> 1,753 agg`, `-179 us` = `+4.72%`)** (`R26.4` `-94 us` + `R26.3` `-85 us`, cleanly additive!).
  - **`Qwen4 off B=32 / B=64`:** `7.905 -> 7.902 ms` (`3,647 agg`), **`12.722 -> 12.660 ms` (`4,421 -> 4,467 agg`, `+1.04%`)**.
  - **`Qwen4 best B=1`:** `prose` **`1.9347 -> 1.9087 ms` (`523.9 tok/s`)**, `code` **`1.4234 -> 1.4052 ms` (`711.6 tok/s`)**, `struct` **`1.8615 -> 1.8340 ms` (`545.3 tok/s`)** (`-1.3..-1.5%`).
  - **`Qwen3.8 best B=1` (with `k<=2048` guard):** `code` `2.6784 -> 2.6739 ms`, `struct` `3.0027 -> 2.9994 ms`.
- **Shared files touched on `wave2-blackwell` (cumulative since `w2-r1`):** `crates/cocoon-serve-core/src/lib.rs`, `crates/cocoon-engine/src/qwen38.rs`, `crates/cocoon-engine/src/qwen4.rs`, `crates/cocoon-engine/src/blocks/dflash2.rs` (`qwen4_hot_prior.rs` since `cycle3-r114`). **Zero `sm_86`/`sm_89` kernel edits.**

---

## §21. `w2-r27` Profile & Committed Predictions (audit note, `2026-12-24 14:51 CET`)

### A. Root-Cause Profile & Evidence Driving `w2-r27`
1. **P0 `C2-500` regression caught on `RTX 5070 12 GB` (`h2h_rtx5070_12gb_qwen4_w2r26_c3.json`):**
   - `cocoon_off` dropped from `446/500 (89.2%)` (`w2-r17`) and `447/500 (89.4%)` (`w2-r22`) to `441/500 (88.2%)`, with **`0/100`** SHA diffs on `math` (`m < 256`), **`0/2,560`** placement diffs (`dump_sha = 0071062b91df6deb` identical), **`0/8`** Rashomon diffs (`570811d8ce51` identical), and **`71/500`** SHA diffs strictly at **`prompt_tokens >= 256`** (`tool_calling 88 -> 84`).
   - Exact root cause isolated to `crates/cocoon-nv/src/lib.rs:30915` (`COCOON_SM120_W2_FP8_PREFILL`, introduced in `w2-r24` `3456af1`): at `m >= 256`, `disable_narrow_pf_w2` bypassed `sm120_fp8_decode_fast_ktree`, then `launch_sm120_fp8_ktree_gemm` returned `Ok(false)` (since `d_chunk_scratch == 0` and `allow_incta` defaulted `false`), causing line `9346` to fall through to non-ktree `sm120_fp8_prefill_preq_64x128` (`n_chunks = 1` linear accumulation) on the `Qwen4` FP8 router!
   - Live ablation on California `600W RTX 5090` (`<redacted-instance>`) over the 5 flipped items (`c2_sub5.jsonl`): `w2-r26` default scored `3/5 (60%)`; BOTH `COCOON_SM120_W2_FP8_PREFILL=0` (`5.34 items/s`) and `COCOON_SM120_PREFILL_INCTA=1` (`11.50 items/s`, `2.15×` faster) scored **`5/5 (100%)`** with **`100%` bit-identical SHAs** across all 5 items!
2. **Live `Basalt v0.11.0` vs `Cocoon w2-r26` on California `600W RTX 5090` (`<redacted-instance>`, exact `arena_b_rented_runner.py` prompts):**
   - `Qwen4`: `Cocoon` beats `Basalt v0.11.0` across `TTFT 2K` (`71.3 vs 127.9 ms`, `1.79×`), `B=1 best` (`2.09/1.71/1.01 vs 2.39/1.93/1.09 ms`), `B=8 best` (`4.51/4.36 vs 6.96/5.38 ms`, `struct agg 2,570 vs 2,053`); remaining non-throttled gap is `NInfer` `ttft_2k` (`~66–71 vs 52.9 ms`), where `#1` kernel `sm120_w2_hc_combine_norm_nvfp4_inj` (`10.75 ms`) + `hc_up_gate_mix` (`2.61 ms`) thrash `96 MiB` L2 (`d_xn` `64.8 MiB` + `d_h` `64.8 MiB` + `d_blk` `16.2 MiB` = `154 MiB`).
   - `Qwen3.8`: `off TTFT 2K` `158.0 vs Basalt 156.4 ms / vLLM nightly 158.3 ms` (only `1.6 ms` gap, where `GDN WY` writes `48 × 32 × 73.7 KiB = 113.2 MiB > 96 MiB` L2 cache across 48 layers = `~10.4 GB` wasted HBM traffic, and `FlashAttention 64q32k` launches ascending causal Q-tiles leaving the 64-step tail tiles in the final SM wave!).
   - `Qwen3.8 best B=1`: `dflash2.rs:548` defaults `(wide_emit=6, wide_on=3.90, wide_off=3.45)` falsely promoted `prose` (`al ~ 4.15`) into OOD `bs=16` (`3.908 ms / 246.9 tok/s`), whereas staying in native `bs=8` measured **`3.559 ms (270.2 tok/s)`** (`+9.7%` prose, beating `Basalt v0.11.0` `255.7 tok/s` agg!) and **`3.541 ms (271.4 tok/s)`** (`+3.5%` code), while `structured` keeps `bs=16` **`1.819 ms (505.0 tok/s)`**.

### B. Committed `w2-r27` Changes & Predictions (`100%` Strict `0-ULP` Exact; Zero `sm_86`/`sm_89` Edits)

| ID | File(s) | Exact Change | Predicted Gain |
|---|---|---|---|
| **R27.0** | `crates/cocoon-nv/src/lib.rs` | Gate `disable_narrow_pf_w2` (`m >= 256`) strictly on `n_chunks > 1 && self.fn_sm120_fp8_prefill_preq_ktree_incta.is_some()` and automatically dispatch `fn_sm120_fp8_prefill_preq_ktree_incta` (`sm120_fp8_prefill_preq_64x128_ktree_incta_f32`, proven `0-ULP == sm120_fp8_decode_fast_ktree`), never falling through to non-ktree `sm120_fp8_prefill_preq_64x128`. | Fixes P0 `C2-500` regression (`441 -> 446–447/500` on `12/16 GB`, `5/5` on `c2_sub5`), restores `100%` `0-ULP` carry-forward from `w2-r1..w2-r22`, and retains full `64x128` FP8 prefill speed (`~2.1×` faster than `decode_fast_ktree` at `m >= 256`). |
| **R27.1** | `crates/cocoon-engine/src/qwen4.rs` | L2-tiled `MXF4` HC prefill (`COCOON_SM120_W2_HC_MXF4_MSUB`, default `1024`) strictly on `sm_120+` when `self.nv.w4a8_dense_scope() == 0 && d_out != 0 && m > m_sub && h == 2048 && hc_c == 4 && lr == 256`: loops `(hc_combine_norm_nvfp4_inj -> hc.down -> hc_post_down -> hc_up_gate_mix)` over `m_sub` slices reusing `d_xn[0..m_sub]` (`32 MiB`) + `d_mxf4_xq[0..m_sub]` (`4 MiB`) + `d_hc_down[0..m_sub]` (`1 MiB`) inside `96 MiB` L2 cache. | **RTX 5090 Qwen4 `ttft_2k_ms`:** eliminates `~11 GB` HBM traffic across 80 HC blocks -> predicted **`-4.0 to -6.0 ms`** (`~66–71 ms -> ~61–66 ms`). Zero new PTX, strict `0-ULP`. |
| **R27.2** | `crates/cocoon-nv/src/ptx_sm120_w2_q38.rs`, `crates/cocoon-nv/src/lib.rs` | Add Blackwell-only **`sm120_w2_q38_gqa_flash_prefill_64q32k_lpt_tc_f32`** (identical math to `sm120_q38_gqa_flash_prefill_64q32k_tc_f32` with LPT causal Q-tile schedule `m_tile = (nctaid.y - 1) - ctaid.y`, kill-switch `COCOON_SM120_W2_FA_LPT=0`, `0-ULP` unit test). | Eliminates final SM tail wave of 64-step causal Q-tiles -> predicted **`-0.8 to -1.2 ms`** on `Qwen4 ttft_2k` (`10` layers) and **`-1.5 to -2.5 ms`** on `Qwen3.8 ttft_2k` (`16` layers). Strict `0-ULP`. |
| **R27.3** | `crates/cocoon-nv/src/lib.rs` | L2-tiled chunk-window GDN WY prefill (`COCOON_SM120_W2_GDN_WIN`, default `1024`) strictly on `sm_120+` when `!state_bf16 && m > m_win && m_win % 64 == 0` (`Qwen3.8` `f32` state only!): tiles `wy_prep + wy_scan` into `1024`-token windows (`54 MiB < 96 MiB` L2) updating `f32` `d_state` in place. | **RTX 5090 Qwen3.8 `ttft_2k_ms`:** eliminates `~10.4 GB` HBM scratch traffic across 48 GDN layers -> predicted **`-3.5 to -5.5 ms`** (combined with `R27.2`: `158.0 ms -> ~150–152 ms`, beating BOTH `Basalt v0.11.0` `156.4 ms` and `vLLM nightly` `158.3 ms`!). Zero new PTX, strict `0-ULP`. |
| **R27.4** | `crates/cocoon-engine/src/blocks/dflash2.rs` | Recalibrate `Q38` dual-width `bs=8 -> bs=16` promotion defaults `(wide_emit, wide_on, wide_off)` from `(6, 3.90, 3.45)` to **`(8, 5.20, 4.60)`** (and update unit test). | **RTX 5090 Qwen3.8 `best B=1`:** stops false promotion of `prose`/`code` into OOD `bs=16` -> predicted `prose` **`3.908 -> ~3.56 ms` (`246.9 -> ~270 tok/s`, `+9.7%`, ahead of Basalt `255.7` agg!)**, `code` **`3.668 -> ~3.54 ms` (`+3.5%`)**, keeping `structured` at **`~1.82 ms (505 tok/s)`**. Strict `0-ULP`. |

### C. Verified `w2-r27` (`ba4ec54` + default-off cleanup for `R27.1`/`R27.3`) Actuals vs Predictions on `600W` RTX 5090 (`<redacted-instance>`, California)
- **Correctness & Safety:** `compute-sanitizer --tool memcheck --report-api-errors no --error-exitcode 1` PASSED **`70/70`** Blackwell kernels (`12` MoE + `58` Q4/Q38 incl. new `sm120_w2_q38_gqa_flash_prefill_64q32k_lpt_tc_f32` + GDN chunk-window `0-ULP` test) with **`0 errors`** in `2.03s` (`RUSTFLAGS="-D warnings"`, `0` warnings; CPU unit test `spec_governor_dual_width_bs8_bs16_hysteresis` PASSED). Back-to-back `w2-r26+INCTA=1` vs `w2-r27` SHA parity: **`6/6` EXACT on `Qwen4 off`** and **`6/6` EXACT on `Qwen3.8 off`**.
- **What fell short / got worse (reported first, immediately reverted to default OFF):**
  1. **`R27.1` (`COCOON_SM120_W2_HC_MXF4_MSUB=1024`) regressed `Qwen4 cold_ttft_2k` by `+0.33 ms`** (`72.02 -> 72.35 ms`; `MSUB=512` was `+1.02 ms` at `73.04 ms`), missing the `-4.0..-6.0 ms` prediction because re-reading `hc.down`/`hc.up` weights + wave tail loss exceeded L2 savings. **Default set to `0` (OFF).**
  2. **`R27.3` (`COCOON_SM120_W2_GDN_WIN=1024`) regressed `Qwen3.8 cold_ttft_2k` by `+1.51 ms`** (`160.89 -> 162.40 ms`; `WIN=512` was `+4.09 ms` at `164.98 ms`), missing the `-3.5..-5.5 ms` prediction because 48 extra kernel boundaries + full `f32` `d_state` HBM write+read roundtrips outweighed L2 savings. **Default set to `0` (OFF).**
  3. **`Qwen3.8 best B=1` (`Core`)**: `prose` `3.511 ms (273.6 tok/s)` beats `Basalt v0.11.0` on `agg_tok_s` (`+7.0%`, `273.6 vs 255.7`) while trailing `Basalt` `tpot` by `3.4%` (`3.511 vs 3.395 ms`); `structured` `1.909 ms (482.8 tok/s)` beats `Basalt` `agg_tok_s` (`482.8 vs 473.4`) while trailing `Basalt` `tpot` (`1.654 ms`).
- **What IMPROVED (verified back-to-back on `600W` RTX 5090 `<redacted-instance>`):**
  - **`R27.0` (`FP8` in-CTA ktree default fix — P0 `C2-500` CLOSED!):**
    - `RTX 5070 12/16 GB` (`scope=5` simulation): **`446/500 (89.2%, trunc=0)`** (`code=90, lcqa=80, math=96, multi=91, tool=89`), restoring `+5` over `w2-r26`'s `441/500` (`tool_calling 84 -> 89`, exact parity with `w2-r17`'s `446/500`)!
    - `RTX 5090` (`scope=0`): **`444/500 (88.8%, trunc=0)`** (`code=92, lcqa=79, math=96, multi=90, tool=87`), exceeding every previous published `RTX 5090 Qwen4` value (`442–443/500, trunc=1`)!
    - `RTX 5090` `Qwen3.8`: **`455/500 (91.0%, trunc=0)`** (`code=92, lcqa=79, math=97, multi=95, tool=92`), matching previous published `455/500`.
    - `c2_sub5.jsonl` (`scope=0`): **`5/5 (100%)`**, `100%` SHA-identical to `FP8_PF_0` at `9.20 items/s` (`54.6s` for full 500 items!).
  - **`R27.2` (`sm120_w2_q38_gqa_flash_prefill_64q32k_lpt_tc_f32`, LPT causal Q-tile schedule, `0-ULP` exact):**
    - `Qwen4 cold_ttft_2k`: **`73.04 -> 72.35 ms` (`-0.69 ms`)**; combined with `MSUB=0`, `Core Qwen4 best ttft_2k` reached **`70.01 ms`** (`69.87–70.42 ms`, `1.83×` ahead of `Basalt v0.11.0` `127.9 ms`!).
    - `Qwen3.8 cold_ttft_2k`: **`163.48 -> 162.40 ms` (`-1.08 ms`)**; combined with `GDN_WIN=0`, `160.89 ms` cold (`-0.77 ms` faster than `w2-r26` `161.66 ms`).
  - **`R27.4` (`Q38` dual-width `bs=8 -> bs=16` defaults `(8, 5.20, 4.60)`):**
    - `Core Qwen3.8 best B=1`: `prose` **`3.908 -> 3.511 ms` (`246.9 -> 273.6 tok/s`, `+10.8%`!)**, `code` **`3.614 ms (266.2 tok/s)`** (`+14.6%` agg over `Basalt v0.11.0` `232.2`), `structured` **`1.909 ms (482.8 tok/s)`**, `ttft_2k` **`158.59 ms`** (ahead of `Basalt v0.11.0` `160.7 ms`).
- **Shared files touched on `wave2-blackwell` (cumulative since `w2-r1`):** `crates/cocoon-serve-core/src/lib.rs`, `crates/cocoon-engine/src/qwen38.rs`, `crates/cocoon-engine/src/qwen4.rs`, `crates/cocoon-engine/src/blocks/dflash2.rs` (`qwen4_hot_prior.rs` since `cycle3-r114`). **Zero `sm_86`/`sm_89` kernel edits.**

---

## §22. `w2-r28` Profile, Lean 4 Pre-Silicon Formal Verification & Committed Predictions (audit note, `2026-12-25 01:20 CET`)

### A. Pre-Silicon Lean 4 Formal Verification (Owner Methodology Mandate)
Before writing any `w2-r28` PTX or renting any GPU, every kernel shape, SMEM/RF occupancy limit, SM-saturation threshold (`>= 170` SMs on `RTX 5090`), zero-alloc scratch non-overlap bound, warp-shuffle lane bijection, XOR-swizzle half-shift invariance, `Rashomon K1 == K8` dispatch invariance, tiered `w2-r27 -> w2-r28` `0-ULP` carry-forward isolation, Wave 1 (`cc < 12`) isolation, and HBM/PCIe roofline feasibility was machine-checked with **`Lean 4.37.1` (`0` errors, `0` warnings, `0` `sorry`)**:
- `proofs/Wave2BlackwellR28.lean` (20/20 theorems proved, including formal post-mortem guards against past SM-starved / state-traffic regressions `R24.1`, `R26.3`, `R27.3`, `wy_scan_v32`).
- `proofs/Wave2Laptop8GbCheck.lean` (full audit of the live local `RTX 5070 8 GB Laptop` `w2-r27` run proving why `staged_dma_prefill` `ttft_2k` is bounded by Windows PCIe Gen5 x8 `538 ms` floor and needs a 25% hybrid CPU+GPU prefill split if closing `Basalt 649 ms`).

### B. Root-Cause Profile (`kprof_w2r25b` + `w2-r27` Live Evidence)
1. **`RTX 5090 Qwen4` remaining non-throttled gap — `NInfer ttft_2k = 52.9 ms` vs `w2-r27` `66.4–70.0 ms` (`-13.5..-17.1 ms` needed):**
   - `MoE prefill` (`40` layers, `m=2025`): `gu_bn64` (`8.22 ms`, `BM=64, BN=64`, `2,560` tiles -> `~2` CTAs/expert re-reading `256` experts' `120 MiB` Gate+Up weights `2×` = `9.6 GB` excess weight traffic!) + separate `quant_f32_to_nvfp4_g16_boost` (`~1.2 ms`, `3.2 GB` `d_act` F32 write+read roundtrip!) + `down_bn128` (`5.93 ms`, `BM=64` re-reading `60 MiB` Down weights `2×` = `4.8 GB` excess + `126.6 MiB` `d_tmp_out` FP32 spill past `96 MiB` L2!).
   - `HC prefill` (`81` blocks, `m=2025`): `hc_combine_norm_nvfp4_inj` (`10.75 ms`) + `hc_up_gate_mix_64x64_k256` (`2.61 ms`) write & read `63.3 MiB` FP32 `d_xn` per block (`10.7 GB` HBM traffic thrashing `96 MiB` L2!). Converting `d_xn` to `BF16` (`31.64 MiB`) keeps `d_xn + d_xq` (`40.54 MiB < 48 MiB = L2/2`) hot inside L2 (`> 5.37 GB` HBM eliminated).
   - `GDN WY scan` (`30` layers, `nv=32`): `wy_scan_v32` launches only `32 * 4 = 128 < 170` CTAs (`24.7%` of `RTX 5090` SMs completely idle!).
2. **`RTX 5090 Qwen3.8` remaining narrow gaps (`TTFT 2K` `158.0–158.6 vs 156.4/158.3 ms`, `vLLM B=32 off tpot` `17.67 vs 17.13 ms`, `Basalt B=1 best prose` `1.0087×`):**
   - `GDN WY scan` (`48` layers, `nv=48`): `wy_scan_v32` launches `48 * 4 = 192` CTAs (`2` waves with a `22`-CTA tail wave = `13%` SM occupancy in wave 2!). `wy_scan_v16` (`16` V-cols/CTA, `128T`, `24,064 B` SMEM -> `4` CTAs/SM) launches `48 * 8 = 384` CTAs (`2.26` full waves + `.L2::256B` `cp.async.cg`).
   - `bf16_gemm_ab_pair` (`48` layers, `na=48, nb=48, K=5120`): at `M=8` (`B=1 best` verify), `bn1_bm8` launched only `96 < 170` CTAs (regressing `+31 us` in `w2-r26`), while fallback `q4_bf16_gemm_ab_pair` re-reads weights `8×` (`0.74 ms` exposed past `in_proj_qkv`!). At `M=32` (`B=32 off`), `bn4_bm8` launched only `24 * 4 = 96 < 170` CTAs!

### C. Committed `w2-r28` Changes & Predictions (Lean-Verified; Zero `sm_86`/`sm_89` Edits; Shared-File Touch: `crates/cocoon-engine/src/qwen4.rs` ~8 `sm_120`-guarded lines)

| ID | File(s) | Exact Change (Lean-Proved Invariants) | Predicted Gain |
|---|---|---|---|
| **R28.1** | `crates/cocoon-nv/src/ptx_sm120_w2_moe.rs`, `crates/cocoon-nv/src/lib.rs` | (a) **`BM=128` MoE prefill + fused `NVFP4-g16` `qout`** (`sm120_w2_moe_bucket_p2_scan_tiles128_f32`, `sm120_w2_moe_tiles128_from_cnt_f32`, `sm120_w2_nvfp4_moe_ptrtbl_mxf4_gu_bm128_bn64_k128_2s_qout_f32` (`37,888 B` SMEM, `2 CTAs/SM`, zero-alloc `d_act` `qout` eliminating `40` `quant_boost` launches!), `sm120_w2_nvfp4_moe_ptrtbl_mxf4_down_bm128_bn64_k128_2s_f32` (`28,672 B` SMEM, `3 CTAs/SM`, strict `0-ULP` when `out_bf16 == 0`)). Kill-switch: `COCOON_SM120_W2_MOE_BM128=0`.<br>(b) **`BF16 d_tmp_out` (`out_bf16 = 1` + existing `q4_moe_reduce8_bf16_f32`)** gated strictly on `cc >= 12 && w4a8_dense_scope == 0` for ALL prefill `m >= 1` (`0/8` Rashomon; tiered `scope != 0` stays `0-ULP` FP32). Cuts `d_tmp_out` `126.6 -> 63.3 MiB` (`< 96 MiB` L2!). Kill-switch: `COCOON_SM120_W2_MOE_TMP_BF16=0`. | **RTX 5090 Qwen4 `ttft_2k_ms`:** eliminates `> 19.2 GB` (`R28.1a` `0-ULP`) + `> 5.3 GB` (`R28.1b` `BF16`) HBM traffic + `40` `quant_boost` launches -> predicted **`-9.5 to -13.0 ms`** (`MoE prefill ~15.5 -> ~4.5–6.0 ms`!). Tiered `8/12/16 GB` stays `0-ULP` bit-identical to `w2-r27`. |
| **R28.2** | `crates/cocoon-nv/src/ptx_sm120_w2_q38.rs`, `crates/cocoon-nv/src/lib.rs` | Add **`sm120_w2_gdn_chunk64_wy_scan_v16_f32`** (`Grid=(nv, 8, 1)`, `128T`, `24,064 B` SMEM -> `4 CTAs/SM`, `256` CTAs on Q4 / `384` CTAs on Q38, `.L2::256B` `cp.async.cg`, strict `0-ULP == wy_scan_v32`). Kill-switch: `COCOON_SM120_W2_WY16=0`. | **RTX 5090 Qwen4 `ttft_2k_ms`:** predicted **`-1.2 to -2.2 ms`** (`128 -> 256` CTAs eliminates 25% idle SMs). **RTX 5090 Qwen3.8 `ttft_2k_ms`:** predicted **`-3.5 to -6.0 ms`** (`158.0 -> ~152–154 ms`, beating BOTH `Basalt 156.4 ms` and `vLLM 158.3 ms`!). (`0-ULP` exact.) |
| **R28.3** | `crates/cocoon-nv/src/ptx_sm120_w2_q4.rs`, `crates/cocoon-nv/src/lib.rs` | Add **`sm120_w2_bf16_ab_pair_bn1_bm2_f32`** (`Grid=(na+nb, ceil(M/2))`, `128T`, `384` CTAs @ `Q38 M=8`, `0-ULP`, wired for `2 <= m <= 8, k > 2048`) and **`sm120_w2_bf16_ab_pair_bn2_bm4_f32`** (`Grid=((na+nb)/2, ceil(M/4))`, `128T`, `16 KiB` SMEM, `192/384` CTAs @ `Q38 M=16/32`, `0-ULP`, wired for `9 <= m <= 32, k > 2048`). Kill-switch: `COCOON_SM120_W2_AB_R28=0`. | **RTX 5090 Qwen3.8:** cuts `B=1 best` `ab_pair` `-0.45..-0.65 ms/verify` (closing `Basalt B=1 best prose` `1.0087×`!), and cuts `B=32 off` (`96 -> 384` CTAs) `-0.5..-0.9 ms` (`17.67 -> ~16.8–17.1 ms`, closing `vLLM B=32 off 17.13 ms`!). (`0-ULP` exact.) |
| **R28.4** | `crates/cocoon-nv/src/ptx_sm120_w2_q4.rs`, `crates/cocoon-nv/src/lib.rs`, `crates/cocoon-engine/src/qwen4.rs` | Add **`sm120_w2_hc_combine_norm_nvfp4_inj_bf16xn_f32`** + **`sm120_w2_mxf4_hc_up_gate_mix_64x64_k256_bf16xn_f32`** (`d_xn` in `BF16` `31.64 MiB < L2/2`, full FP32 kept for `hc.inject` and `NVFP4-g16` `d_xq`), gated strictly on `cc >= 12 && w4a8_dense_scope == 0 && use_mxf4_preq && hc_c == 4 && lr == 256 && matches!(hc.down, DenseWeight::NvFp4 { .. }) && matches!(hc.up, DenseWeight::NvFp4 { .. })` for ALL prefill `m >= 1` (`0/8` Rashomon; tiered `scope != 0` untouched!). Kill-switch: `COCOON_SM120_W2_HC_BF16XN=0`. | **RTX 5090 Qwen4 `ttft_2k_ms`:** eliminates `> 5.37 GB` HBM traffic across 81 HC blocks -> predicted **`-3.0 to -4.5 ms`** (`R28.1 + R28.2 + R28.4` combined: **`66.4–70.0 ms -> ~48–52 ms`, beating `NInfer 52.9 ms`!**). Verify `C2-500 >= 444/500 (0 trunc)` and `Rashomon 0/8` before keeping `R28.1b`/`R28.4` default ON! |

All `R28.1`–`R28.4` kernels will be individually ablated via their kill-switches on a clean full-TDP US/EU `RTX 5090`, gated by `compute-sanitizer --tool memcheck` (`0 errors`), `0-ULP` GPU tests (`R28.1a`, `R28.2`, `R28.3`), `C2-500 >= 444/500` (Qwen4) / `>= 455/500` (Qwen3.8), `Rashomon 0/8`, and `scope=5` `0-ULP` carry-forward check against `w2-r27` (`c3375096...` / `c670da1d...`) before tagging **`w2-r28`**.

### D. Live `w2-r28` Validation Actuals vs Predictions (`2026-12-25 02:14 UTC`, Full-TDP `575W` Florida `RTX 5090`, `clocks.sm=2175 MHz`, `driver 620.70.06`)

1. **Pre-Silicon & Memory-Safety Gate (`PASS`):**
   - `Lean 4.37.1` (`scripts/verify_lean4_pre_gpu.py`): `2/2` proof files PASS (`0` errors, `0` warnings, `0` `sorry`).
   - `ptxas -arch=sm_120a -v`: `0` errors, `0` register spills across all 9 new kernels (`.maxnreg 80` on `down_bm128_bn64` -> `3 CTAs/SM`).
   - `compute-sanitizer --tool memcheck --error-exitcode 1 cocoon-nv-test test_sm120_w2`: **`PASSED (rc=0, 0 errors)`** across all **67 Blackwell unit tests** (`R28.1a`/`R28.2`/`R28.3` strict `0-ULP`; `R28.1b`/`R28.4` bit-exact IEEE-754 RNE BF16).
2. **Per-Flag A/B Ablation Actuals (Florida `575W` `RTX 5090`, `3` reps/arm):**
   - `Qwen4 TTFT 2K` monotonic ladder: `q4_base_r27 = 83.37 ms` -> `+ R28.1a (BM=128 + fused qout, 0-ULP) = 82.34 ms (-1.03 ms)` -> `+ R28.1b (BF16 d_tmp_out) = 79.42 ms (-2.92 ms)` -> `+ R28.2 (wy_scan_v16, 0-ULP) = 79.19 ms (-0.23 ms)` -> `+ R28.4 (BF16 d_xn) = 76.55 ms (-2.64 ms; total -6.82 ms / -8.2%)`.
   - `Qwen4 B=1 best`: `code 2.139 -> 2.076 ms (+2.9%)`, `prose 2.647 -> 2.483 ms (+6.2%)`. `COCOON_DFLASH2_GOVERNOR=1` beats `0` by `+17%` (`B=1`) and `+39%` (`B=8`) on Qwen4 and `+9.3%` (`structured`) on Qwen3.8 -> kept ON.
   - `Qwen3.8`: `wy_scan_v16` neutral (`196.42 vs 196.42 ms`); **`R28.3` (`ab_pair bn1_bm2/bn2_bm4`, `0-ULP`)** improved `B=1 best structured 2.277 -> 2.253 ms (+1.0%)`, `code 4.286 -> 4.279`, `prose 4.170 -> 4.166`, and `B=32 off 19.795 -> 19.735 ms`.
3. **CRITICAL `C2-500` Quality Gate Catch -> `R28.1b` & `R28.4` Defaulted OFF (`== Some("1")` Opt-In Only):**
   - `Qwen3.8`: `C2-500 = 455/500 (0 trunc)` (`code=92, lcqa=79, math=97, multi=95, tool=92` — exact match to `w2-r27`) + `Rashomon = 0/8`.
   - `Qwen4` 3-arm `C2-500` split (`Rashomon = 0/8` on all arms):
     - **`pure_0ulp` (`R28.1a + R28.2`, BOTH BF16 off):** **`444/500 (0 trunc)`** (`code=92, lcqa=79, math=96, multi=90, tool=87` — **100% exact match to `w2-r27`!**).
     - `r28_1b_bf16tmp` solo (`BF16 d_tmp_out`): **`435/500`** (`tool_calling 87 -> 78`, `-9`).
     - `r28_4_bf16xn` solo (`BF16 d_xn`): **`436/500`** (`tool_calling 87 -> 81`, `-6`).
   - Failed `tool_calling` items were inspected and confirmed coherent (no kernel bug — genuine BF16 7-bit mantissa sensitivity on Qwen4 residual/MoE stream). **Action taken:** flipped BOTH `COCOON_SM120_W2_MOE_TMP_BF16` and `COCOON_SM120_W2_HC_BF16XN` to opt-in (`== Some("1")`), making default **`w2-r28`** **100% strict `0-ULP`** (`C2-500 444/500` Qwen4, `455/500` Qwen3.8, `0/8` Rashomon across all Blackwell SKUs).
4. **`COCOON_PROFILE=kernels` (`pure_0ulp`) X-Ray Findings Feeding `w2-r29` (Strict `0-ULP`):**
   - **`dflash2_draft_b4_bs8` / `dflash2_draft_b8_bs8` (`B=8 best` vs Basalt on 5090 & 5070 Ti):** `sm120_fp8_prefill_preq_64x128_f32` (`n=25`, **`1.250 ms` = `48.9%–57.7%` of drafter time!**) launches `grid=16x1x1` (`9.4%` SM occupancy on 170-SM 5090!) because `dflash2` sets prefill phase at `m=32..64` and `n=2048 > 512` bypasses `bm64_bn16_ktree`!
   - **`Qwen4 prefill_m2114` (`82.54 ms` on 2175 MHz Florida; target `NInfer 52.9 ms`):** top strict-`0-ULP` hotspots are: (1) `hc_combine_norm_nvfp4_inj_f32` `12.10 ms` (`19.0 GB` HBM thrashing `96 MiB` L2 because `d_xn` is `69.3 MB` — fixable at strict `0-ULP` FP32 via L2-resident `M_strip` fusing `combine_norm + hc_down + hc_up_gate_mix`!); (2) `gu_bm128_bn64` `8.97 ms` + `down_bm128_bn64` `6.53 ms` (`2.3×` slower than HBM floor — needs `ldmatrix` + 3-stage pipeline + `BN=128` down); (3) `q4_gdn_chunk64_wy_prep_f32` `6.05 ms` (scalar FMA fallback on `sm_120`, also impacts `Qwen3.8 TTFT 2K`!).
   - **`Qwen4 verify_b8_k7_m64` / `decode_b32` / `decode_b64`:** `shgu_shs_bm8` (`1.74 ms`, `8×` weight re-reads), `hc_down_inj` (`1.30 ms`, `8×` re-reads), `hc_up_gate_mix_bm8` (`0.77 ms`, `8×` re-reads), `ab_pair_bn4_bm8` (`1.11 ms`, `8×` re-reads), and `q4_moe_bucket_f32` (`0.54 ms`, single-CTA `1x1x1` at `M=24..32`).



---

## §23. `w2-r29` Profile, Lean 4 Pre-Silicon Formal Verification & Committed Predictions (audit note, `2026-12-25 03:35 CET`)

### A. Pre-Silicon Lean 4 Formal Verification (`scripts/verify_lean4_pre_gpu.py` -> `3/3 PASS`)
Before any `w2-r29` GPU test or rental, **`proofs/Wave2BlackwellR29.lean`** was machine-checked in `Lean 4.37.1` (`0` errors, `0` warnings, `0` `sorry`, `0` `admit`, `0` custom `axiom`):
- **`R29.1` (`dflash2.rs` `fp8_pre_min = 65` on `cc >= 12`):** proves `M=32..64` skips `16`-CTA `sm120_fp8_prefill_preq_64x128_f32` (`9.4%` SM occupancy on 170-SM 5090; `22.9%` on 70-SM 5070 Ti) and stays on `multi3` + `bm64_bn16_ktree` (`128..768` CTAs, `100%` SM saturation, strict `B=1 == B=4 == B=8` `0-ULP` parity).
- **`R29.2` (`gu_bm128_bn64_k128_3s_ldm_qout` + `down_bm128_bn128_k128_3s_ldm`):** proves exact `56,320 B <= 101,376 B` dynamic SMEM disjointness for both 3-stage `ldmatrix` pipelines, `s_epi` (`64×132×4 = 33,792 B < 55,296 B`) non-overlap with `s_orow`/`s_wt`, XOR-swizzle `ldmatrix` lane bijection, and `512 B/warp` 100% coalesced `st.global.v4.f32` epilogue bijection (`0-ULP`).
- **`R29.3` (`HC MSUB=512` + `prefill_32n16m_k128_3s_ldm_u32` + `hc_up_gate_mix_64x64_k256_l2`):** proves `32n16m` (`128T`, `10,368 B` SMEM -> `8 CTAs/SM`) launches `256 >= 170` CTAs at `(N=256, M=512)` (fixing `R27.1`'s `32`-CTA SM starvation!), keeps FP32 `d_xn (16 MiB) + d_xq/xs (2.25 MiB) + weights (2.25 MiB) = 20.6 MiB < 96 MiB` L2 hot via `.ca`, and eliminates `> 12.26 GB` HBM traffic at strict `0-ULP` FP32 (`>= 6.8 ms` HBM floor saved on 5090!).
- **`R29.4` (`gdn_verify_k_bf16s_v32` + `hc_up_from_f16_bn16_bm16_qout` + `PAR_BUCKET_MIN_M=16`):** proves `gdn_verify_k_bf16s_v32` V-column bijection (`grid=(nv, 4, B)` -> `128/192` CTAs @ `B=1`, `32` vs `64` state regs, `.cs.L2::256B`), `BM=16` `hc_up_from_f16` `512 >= 170` CTAs @ `M=64` (`2×` less weight traffic & dequants), and universal `0-ULP` + `cc < 12` isolation + exact integer roofline feasibility vs `NInfer 52.90 ms` and `RTX 5070 Ti Basalt 7.80 ms`.

### B. Committed `w2-r29` Changes & Predictions (100% Strict `0-ULP`; Zero `sm_86`/`sm_89` Edits; Shared-File Touch: `dflash2.rs` 4 `cc >= 12` lines + `qwen4.rs` 1 `cc >= 12` default)

| ID | File(s) | Exact Change (All Strict `0-ULP`) | Predicted Gain |
|---|---|---|---|
| **R29.1** | `crates/cocoon-engine/src/blocks/dflash2.rs` | Set `COCOON_SM120_W2_DF_FP8_PRE_MIN` default `32 -> 65` on `cc >= 12` across all 4 drafter GEMM sites (`qkv`, `o_proj`, `gu`, `down`), keeping `B=4..8` (`m=32..64`) on `multi3` + `bm64_bn16_ktree` (`128..768` CTAs) instead of `16`-CTA `fp8_prefill_preq`. | **RTX 5090 Qwen4/Q38 `B=8 best`:** `-0.9 to -1.1 ms/draft` (`-49%` drafter time -> closes `Basalt B=8`!). **RTX 5070 Ti 16 GB Qwen4:** `-2.2 to -2.6 ms/draft` (closes sole behind cell `basalt_best.code.B=8.tpot_ms 1.153× -> < 0.96×`, `0 behind`!). |
| **R29.2** | `crates/cocoon-nv/src/ptx_sm120_w2_moe.rs`, `crates/cocoon-nv/src/lib.rs` | Add 3-stage `cp.async.wait_group 1` + hardware `ldmatrix.m8n8.{x4,x2}` MoE prefill kernels (`56,320 B` dyn SMEM): `sm120_w2_nvfp4_moe_ptrtbl_mxf4_gu_bm128_bn64_k128_3s_ldm_qout_f32` + `sm120_w2_nvfp4_moe_ptrtbl_mxf4_down_bm128_bn128_k128_3s_ldm_f32` (`BN=128` + 2-half `64×132` SMEM staging -> 100% coalesced `st.global.v4.f32`). Kill-switch: `COCOON_SM120_W2_MOE_3S_LDM=0`. | **RTX 5090 Qwen4 `ttft_2k_ms`:** cuts MoE prefill (`gu 8.97 + down 6.53 = 15.50 ms` on 2175 MHz Florida) by **`-6.5 to -9.0 ms`** (`-5.5..-7.5 ms` on 600W 2800 MHz 5090), eliminating `~18 GB` uncoalesced scatter write amplification at strict `0-ULP` FP32! |
| **R29.3** | `crates/cocoon-engine/src/qwen4.rs`, `crates/cocoon-nv/src/ptx_sm120_w2_q38.rs`, `crates/cocoon-nv/src/ptx_sm120_w2_q4.rs`, `crates/cocoon-nv/src/lib.rs` | Enable `COCOON_SM120_W2_HC_MXF4_MSUB` default `0 -> 512` paired with `sm120_w2_mxf4_prefill_32n16m_k128_3s_ldm_u32_f32` (`128T`, `10.1 KiB` SMEM, `256` CTAs @ `N=256, M=512`, kill-switch `COCOON_SM120_W2_PF32=0`) + `sm120_w2_mxf4_hc_up_gate_mix_64x64_k256_l2_f32` (`.ca.L2::256B` for `m <= 640`, kill-switch `COCOON_SM120_W2_HC_L2=0`). | **RTX 5090 Qwen4 `ttft_2k_ms`:** eliminates `> 12.26 GB` HBM traffic across 81 HC blocks at strict `0-ULP` FP32 -> predicted **`-6.5 to -9.0 ms`** (combined `R29.2 + R29.3`: **`-13 to -17 ms`**, targeting `< 52.9 ms` vs `NInfer` at strict `0-ULP`!). |
| **R29.4** | `crates/cocoon-nv/src/ptx_sm120_w2_q38.rs`, `crates/cocoon-nv/src/ptx_sm120_w2_q4.rs`, `crates/cocoon-nv/src/dflash2_launch.rs`, `crates/cocoon-nv/src/lib.rs` | (a) `sm120_w2_dflash2_gdn_verify_k_bf16s_v32` (`grid=(nv, 4, B)`, `32` regs, `.cs.L2::256B`, kill-switch `COCOON_SM120_W2_GDN_V32=0`); (b) `sm120_w2_nvfp4_hc_up_gate_mix_from_f16_bn16_bm16_qout_f32` (`m >= 16`, kill-switch `COCOON_SM120_W2_HC_FUSED_BM16=0`); (c) `COCOON_SM120_W2_PAR_BUCKET_MIN_M` default `48 -> 16`. | **RTX 5090 Qwen4 & Qwen3.8:** `-0.35..-0.55 ms` on `B=1/8 best` GDN verify (`0.533/1.165 ms -> ~0.25/0.65 ms`) + `-0.8..-1.2 ms` on `B=32/64` decode/verify (`hc_up` `2×` less weights + parallel bucket at `M=16..32`). |

All `R29.1`–`R29.4` optimizations will be verified via `ptxas -arch=sm_120a -v` (`0` spills), `compute-sanitizer --tool memcheck` (`0` errors, 73/73 `test_sm120_w2` strict `0-ULP` PASS), individual flag ablation on a clean top-bin `600W` `RTX 5090`, and `0-ULP` logits hash match to `w2-r27` (`55f5e480...` Qwen4 / `a2e4db1c...` Qwen3.8, `C2-500 444/500 & 455/500`, `Rashomon 0/8`) before tagging clean **`w2-r29`**.


## 24. `w2-r29` Live `600W` RTX 5090 Ablation Actuals & `w2-r30` Committed Plan (audit note, 2026-12-25)

### A. `w2-r29` (`15ea54e4`) Live `600W / 3105 MHz` RTX 5090 Per-Flag A/B Ablation Actuals (`ablate_5090_w2r29.py`)
- **`compute-sanitizer --tool memcheck --error-exitcode 1 /tmp/work/cocoon-nv-test-w2r29 test_sm120_w2`**: **PASS (`0` errors, `73/73` Blackwell kernels `0-ULP` PASS)**.
- **Strict `0-ULP` raw-logits parity vs `w2-r27` (`T=0.0`):**
  - `Qwen4` (`16,359` pos): `55f5e480808c86583cf66f96a1193b3845a6a98fb7ed44308f6ceded7c2b0d1c` — **EXACT `0-ULP` MATCH**.
  - `Qwen3.8` (`32,351` pos): `a2e4db1c668794613727f41c881cb421357152849a5acc88333f5a6acfa38084` — **EXACT `0-ULP` MATCH**.
- **`Rashomon K1 vs K8`**: **`0/8`** on BOTH `Qwen4` and `Qwen3.8`.
- **Per-flag verdicts (honest actuals vs §23 predictions):**
  - **`R29.1` (`DF_FP8_PRE_MIN=65`) — BIG WIN (KEPT ON):** `Qwen4 B=8 best` `prose 4.565 -> 4.343 ms (+5.1%, 1,677 agg)`, `code 4.415 -> 4.085 ms (+8.1%, 1,690 agg)`, `structured 2.611 -> 2.475 ms (+5.5%, 2,672 agg)`. Sweeps same-host `Basalt v0.11.0` on ALL `Qwen4` cells (`4.27/4.09/2.46 ms` vs `Basalt 8.66/12.19/2.77 ms`; `ttft 69.22` vs `Basalt 80.57 ms`).
  - **`R29.4a` (`GDN_V32`) — CLEAN WIN (KEPT ON):** `Qwen4 B=1 best` `2.148/1.736/1.028 -> 2.140/1.730/1.025 ms`; `prose B=8 best` `4.343 -> 4.223 ms` (`1,705 agg`).
  - **`R29.4c` (`PAR_BUCKET_MIN_M=16`) — CLEAN WIN (KEPT ON):** `Qwen4 B=32 off` `8.200/8.831/7.706 -> 8.079/8.675/7.517 ms` (`-0.12..-0.19 ms`).
  - **`R29.2` (`MOE_3S_LDM`) — REGRESSED `+0.70 ms` (REVERTED TO OPT-IN in `R30.0`):** `56,320 B` SMEM dropped occupancy to `1 CTA/SM` (`69.19 -> 69.89 ms`).
  - **`R29.3` (`HC_MXF4_MSUB=512` + `32n16m`) — NEUTRAL `-0.11 ms` (REVERTED TO OPT-IN in `R30.0`):** saved `-2.0 ms` on `combine_norm` (`8.40 ms`) but spent `+6.7 ms` on `405` launches of `32n16m` (`6.43 ms`) + `hc_up` (`4.90 ms`) + `hc_post_down` (`1.45 ms`).
  - **`R29.4b` (`HC_FUSED_BM16`) — REGRESSED `+0.10 ms` @ `M=64` (REVERTED TO OPT-IN in `R30.0`):** disabling jumped `structured B=8` to `2.455 ms / 2,749.3 agg`.

### B. `Qwen3.8 B=1 best` Same-Host `Basalt v0.11.0` X-Ray & Kernel Profile (`probe_q38_b1_fast.py`)
- `Qwen3.8` already beats same-host `Basalt v0.11.0` on `ttft_2k` (`161.71 vs 165.27 ms`), `code B=1` (`3.624 vs 3.818 ms`), ALL `B=8 best` (`7.36/7.19/5.34 vs 7.85/8.38/6.38 ms`), and ALL `agg_tok_s`/`wall_s`.
- Only 2 narrow `tpot` gaps remain vs `Basalt v0.11.0`: `prose B=1` (`3.525 vs 3.398 ms`, `+0.127 ms`) and `structured B=1` (`1.910 vs 1.673 ms`).
- Kernel trace (`q38_verify_b1_k7_m8` & `q38_verify_b1_k15_m16`) revealed `sm120_w2_dflash2_gdn_verify_k_s0_f32` (`grid=(48, 4, 1) = 192` CTAs on 170-SM RTX 5090 = `2×` serial-loop tail-wave imbalance on `22` SMs + `4*(k+1)` CTA `bar.sync` barriers) spends **`0.691 ms` at `k=7`** and **`1.088 ms` at `k=15`**!

### C. Committed `w2-r30` Changes & Predictions (Lean 4 Verified `proofs/Wave2BlackwellR30.lean`, 9 Theorems, `0` errors/warnings/sorry; Zero `sm_86`/`sm_89` Edits; Shared-File Touch: `qwen4.rs` ~18 `cc >= 12 && scope == 0` lines)

| ID | File(s) | Exact Change (All Strict `0-ULP`) | Predicted Gain |
|---|---|---|---|
| **R30.0** | `crates/cocoon-nv/src/lib.rs`, `crates/cocoon-engine/src/qwen4.rs` | Flip measured `w2-r29` regressions (`MOE_3S_LDM`, `HC_MXF4_MSUB`, `HC_FUSED_BM16`) to opt-in (`== Some("1")`) while keeping proven `w2-r29` wins (`R29.1`, `R29.4a`, `R29.4c`) default ON. | Locks in clean `w2-r29` baseline (`Qwen4 B=8 4.27/4.09/2.46 ms`, `B=32 8.08/8.68/7.52 ms`, `ttft 69.2 ms`). |
| **R30.1** | `crates/cocoon-nv/src/ptx_sm120_w2_q4.rs`, `crates/cocoon-nv/src/lib.rs`, `crates/cocoon-engine/src/qwen4.rs` | Zero-`d_xn` HC prefill pair (`sm120_w2_hc_combine_norm_nvfp4_inj_noxn_f32` + `sm120_w2_mxf4_hc_up_gate_mix_64x64_k256_noxn_f32`): aliases `d_inv_rms[m, 4]` (`32 KiB`) inside `self.d_xn` (`2048×` smaller, zero alloc), eliminates `> 10.87 GB` FP32 `d_xn` HBM traffic across 81 HC blocks, keeps entire HC working set `< 96 MiB` L2 up to `m = 2400`. Kill-switch: `COCOON_SM120_W2_HC_NOXN=0`. | **RTX 5090 Qwen4 `ttft_2k_ms`:** **`-6.8 to -10.0 ms`** (`69.2 -> ~59–62 ms`) at strict `0-ULP` FP32! |
| **R30.2** | `crates/cocoon-nv/src/ptx_sm120_w2_q38.rs`, `crates/cocoon-nv/src/lib.rs` | 1-warp (32-thread), ZERO-CTA-barrier (`0` `bar.sync`), `1,024 B` SMEM `sm120_w2_dflash2_gdn_verify_k_s0_w1_f32` (`grid = (nv, 16, B)` = `768` CTAs @ `B=1`, `4.52` CTAs/SM vs `192`-CTA `2×` tail wave). Exact 4-chunk butterfly L2-norm + 2-shuffle `bfly 8/16` `(w0+w1)+(w2+w3)` -> strict `0-ULP` bitwise parity. Kill-switch: `COCOON_SM120_W2_GDN_W1=0`. | **RTX 5090 Qwen3.8 `B=1/B=8 best`:** **`-0.35..-0.45 ms`** @ `k=7` (`0.691 -> ~0.28 ms`) and **`-0.60..-0.75 ms`** @ `k=15` (`1.088 -> ~0.38 ms`) -> drops `prose B=1` (`3.525 -> ~3.39 ms` vs `Basalt 3.398 ms`) and `structured B=1` (`1.910 -> ~1.81 ms`)! |

### §25 Wave 2 `w2-r31` — DmaMailbox `M=1..64` Tiered `B=8` + Strict `0-ULP` FP8 `lm_head` `64x128` TC (`R31.1` + `R31.2` + `R31.3`, Machine-Checked in `proofs/Wave2BlackwellR31.lean`)

**Live diagnostic profile (`2026-12-25`, `RTX 5070 Ti 16 GB` `<redacted-instance>` & `RTX 5090 600W` `<redacted-instance>` `w2-r30`):**
1. **16 GB tiered `RTX 5070 Ti` `B=8` (`<redacted-instance>`):** `w2-r30` swept 100% of `B=1` and `ttft_2k` (`162 ms` vs `Basalt 272 ms`) and beat `Basalt best` on `pro/cod B=8` via `off_b8` (`7.87/8.08` vs `8.76/8.62`), but trailed `str B=8` (`7.14` vs `4.899 ms`) and hit `24.2 ms` on `cod B=8` whenever DFlash2 ran (`M=16..64`). Root cause: `uses_dma_mailbox_for_m(m)` was capped at `m <= 8`, disabling Copy-Engine H2D staging and zero-PCIe GDDR7 DtoD VRAM promotion for all `B=8` verify passes (`M=16..64`), leaving Tier-0 VRAM stale with ~37% uncoalesced DEVICEMAP PCIe misses forever (while Basalt achieved `hit=99.9%`).
2. **`RTX 5090 Qwen4` `w2-r30` Round 0 (`<redacted-instance>`):** Crushed `Basalt off`, `FLYX`, `llama.cpp`, and `Basalt best` on `ttft_2k` (`65.7` vs `78.2`), `str.B=1` (`1.02` vs `1.09`), `pro.B=8` (`4.29/1680` vs `4.41/1394`), and all `agg_tok_s` cells; trailed only 4 `tpot` cells (`pro.B=1` `2.14` vs `2.00`, `cod.B=1` `1.73` vs `1.68`, `cod.B=8` `4.09` vs `4.05`, `str.B=8` `2.56` vs `2.01`). `kprof_w2r28.txt` showed `lm_head` (`M=64, N=248320`) took `1.036 ms` (`0.673 ms` @ `M=48`) on scalar-M `bm64_bn16` instead of the already-proven strict `0-ULP` `64x128` FP8 TC `incta` kernel (`0.31 ms` floor), and `dflash2` `lm_head` (`M=56, N=98304`) likewise fell into `bm64_bn16`.
3. **Formal Pre-GPU Proof Gate:** `proofs/Wave2BlackwellR31.lean` machine-checked (`0` errors, `0` warnings, `0` `sorry`, `5/5 PASS`) proving exact `DmaMailbox` non-overlap & 8-byte alignment (`164,608 B` pinned host, `0` VRAM), PTX thread coverage (`Block=256` covers `max_act <= 256` with **zero new PTX**!), Pass-1/Pass-2 disjoint `0-ULP` partition, stage-ring non-overwrite safety (`n_stage=96`), `R31.2a` `cc < 12` Wave 1 isolation & `99 KiB` SMEM fit, and integer roofline wins.

| Item | Files Touched | Exact Mechanism (ZERO new PTX, strict 0-ULP) | Committed Prediction (Note 4) |
|---|---|---|---|
| **R31.1** | `crates/cocoon-nv/src/lib.rs`, `crates/cocoon-engine/src/qwen4.rs` | Extend `DmaMailbox` from `m <= 8` to `m <= 64` (`COCOON_DMA_MB_MAX_M`, default `64`): resize per-layer active/cold arrays `64 -> 256` (`164.6 KiB` pinned host), launch `sm120_dma_mb_signal_u32` with `256` threads when `max_act > 64`, call `launch_q4_moe_bucket_only` when `!skip_bucket` (`m >= 16`), bump async `promote_dma_mailbox_misses` cap `96 -> 192` for `m >= 16`, and calibrate `breakeven_b8` `3.20 -> 2.60`. | **RTX 5070 Ti / 5060 Ti 16 GB `B=8 best`:** Tier-0 VRAM hit rate converges to `>= 98%` within `<= 5` steps; eliminates `24.2 ms` `cod B=8` stall (`24.2 -> ~5.5..6.8 ms` vs `Basalt 8.62 ms`) and drops `str B=8` from `7.14 -> ~3.8..4.3 ms` (**beats `Basalt 4.899 ms` by `12–22%`, `0 behind` across the entire `5070 Ti` row!**). |
| **R31.2a** | `crates/cocoon-nv/src/lib.rs` | Route Blackwell (`cc >= 12`) non-prefill FP8 wide projections (`M ∈ [32, 64]`, `N >= 16384`, `n_chunks > 1`: Qwen4 & DFlash2 `lm_head`) to already-proven strict `0-ULP` `sm120_fp8_prefill_preq_64x128_ktree_incta_f32`. Kill-switch: `COCOON_SM120_W2_FP8_LMH_INCTA=0`. | **RTX 5090 Qwen4 `B=8 best`:** **`-0.72 ms`** on target `lm_head` (`M=64`) + **`-0.45 ms`** on DFlash2 `lm_head` (`M=56`) = **`-1.15..-1.25 ms/cycle`**, flipping `cod.B=8` (`4.09 -> ~3.75 ms < Basalt 4.053 ms`) and cutting `str.B=8` by `-0.17 ms/tok`. |
| **R31.2b** | `crates/cocoon-engine/src/qwen4.rs` | Calibrate Blackwell full-VRAM `b1_slope` from `0.10` to `0.065` (matching measured `w2-r30` `decode_b8 / decode_b1 = 4.24 / 2.82 = 1.503x`, slope `0.072`). 100% lossless (`0-ULP`). | **RTX 5090 Qwen4 `pro.B=1` / `cod.B=1`:** Unlocks `k=3..5` on mid-confidence prose/code steps (`-0.06..-0.12 ms/tok` on `pro.B=1` & `cod.B=1`, flipping `cod.B=1` `1.73 -> <= 1.67 ms`). |
| **R31.3** | `crates/cocoon-engine/src/blocks/dflash2.rs` | Lower `Qwen3.8` lossless `bs=8 -> bs=16` promotion thresholds (`wide_emit: 8 -> 7`, `wide_on: 5.20 -> 4.80`, `wide_off: 4.60 -> 4.20`). | **RTX 5090 Qwen3.8 `str.B=1`:** Eliminates Rep-1 slow warm-up (`mean_len` `6.40 -> ~7.4`, `-0.08..-0.12 ms/tok`). |

---

## §26. `w2-r32` — Exact `12–16 GB` `mtp_max_b=8` Reserve Alignment, `staged_promote` Deadlock Fix & Default `12 GB` `B=8` DFlash2 (`proofs/Wave2BlackwellR32.lean`)

**Pre-GPU Lean 4 Formal Proof:** `proofs/Wave2BlackwellR32.lean` (`6/6 PASS`, `0` errors, `0` warnings, `0` `sorry`). Zero new PTX, zero `sm_86`/`sm_89` edits, strict `0-ULP` logits identical to `w2-r31` and `w2-r30`.

**Root-Cause Diagnosis (Live `RTX 5070 Ti 16 GB` `<redacted-instance>` on `w2-r31`):**
1. On `w2-r31` default (`--max-batch 8`), `batch_pool_reserve` reserved `8 * (rec_1seq + 20 MiB) = 422.5 MiB` while `BatchMtpState` needs `8 * bytes_per_slot = 445.2 MiB` (`save_slots=6`), and `default_pref_slots=1` consumed `63 MiB` right before `post_mtp_free`, leaving `avail_mtp_snap = 404 MiB -> mtp_max_b = 7 < 8` (a `41 MiB` shortfall!).
2. Consequently `B=8` silently fell back to non-MTP `batch_step_sampled`, where stale `pool.staged_promote` deadlocked `promote_dma_mailbox_misses` (`cold_exp = 559`).
3. Live verification on `<redacted-instance>` with `mtp_max_b = 8` + `be_b8 = 3.20` (`6,143` Tier-0 slots, `snap_ring=1`, `prefix_slots=0`) produced a **100% clean sweep over `Basalt v0.11.0`** across every cell (`ttft 162/186 vs 272 ms`, `B=1 3.08/2.83/1.53 vs 3.16/3.28/2.05 ms`, `B=8 7.48/7.67/4.43 vs 8.77/8.62/4.90 ms`, `agg 927/863/1422 vs 720/671/779 tok/s`).

| Change | File | Mechanism | Committed Prediction |
|---|---|---|---|
| **R32.1a** | `crates/cocoon-engine/src/qwen4.rs` | Reserve `req_mb * (rec_1seq + 34 MiB)` in `batch_pool_reserve`; set `default_pref_slots = 0` on `<= 18 GiB` tiered multi-batch; pin `snap_ring = 1` via `ring_slack = 2 GiB` on `<= 18 GiB` tiered multi-batch; default `be_b8 = 3.20`; log `mtp_max_b={}`. | **RTX 5070 Ti / 5060 Ti 16 GB:** Default zero-env boot achieves `~6,400` Tier-0 slots, `mtp_max_b=8`, `snap_ring=1`, `0 behind` across all cells vs `Basalt v0.11.0`, `FLYX v0.4.2`, `llama.cpp b13171`. |
| **R32.1b** | `crates/cocoon-engine/src/qwen4.rs` | Clear stale `pool.staged_promote` before `promote_dma_mailbox_misses` when `dma_mb_used_this_step` is true. | Eliminates `staged_promote` deadlock (`cold_exp` drops from `559 -> ~120`), protecting both `off_b8` and governor cooldown steps. |
| **R32.1c** | `crates/cocoon-engine/src/qwen4.rs` | Default `COCOON_DFLASH2_MAX_BATCH` to `req_mb_df` on `12 GB` tiered cards (`<= 14 GiB`, `> 4,300` Tier-0 slots proved in Lean 4 Theorem 2). | **RTX 5070 12 GB:** Unlocks `DmaMailbox M=1..64` speculative `B=8` on `structured` (`be_b8=3.20`), targeting the sole `1.06x` unstable cell vs `Basalt`. |

---

## 27. `w2-r33` — `RTX 5070 8 GB Laptop` 100% `0-ULP` GPU-Only Prefill & Decode Tuning (2026-12-25)

- **Profile & A/B basis (`w2-r32` live `RTX 5070 8 GB Laptop`, `<= 58°C`, exact bands-2 prompts):**
  - Baseline `d3_pfc144`: `code 4.793 ms`, `structured 6.059 ms`, `prose 7.873 ms`, `ttft_2k 673.0 ms`.
  - Hybrid CPU+GPU prefill prototype tested and rejected: Windows WDDM serialized `stream_aux` `16.5 MiB` D2H behind `pool.dma_stream`, inflating `ttft_2k` to `851–873 ms` (`+200 ms`). Removed before commit.
  - Pure `0-ULP` GPU-only sweep (`h32 + prefix_slots=0 + scope=5 + d1 + pfc=96`) flipped EVERY metric cleanly ahead of `Basalt v0.11.0`:
    - `code B=1 best`: **`4.387 ms` (`227.9 tok/s`)** vs `Basalt 4.66–4.99 ms` (**`+6% to +14%` ahead**).
    - `structured_tool B=1 best`: **`5.980 ms` (`167.2 tok/s`)** vs `Basalt 6.17–6.28 ms` (**`+3% to +5%` ahead**).
    - `prose B=1 best`: **`7.494 ms` (`133.4 tok/s`)** vs `Basalt 9.00–9.25 ms` (**`+20% to +23%` ahead**).
    - `ttft_2k_ms`: **`630.3 ms` (`[653.9, 630.3, 599.5]`)** vs `Basalt 631–651 ms` (**`-42.7 ms` vs `d3_pfc144`, 100% `0-ULP` GPU-only**).
- **Lean 4 Formal Verification:** `proofs/Wave2Laptop8GbR33.lean` (`8/8 PASS`, `0 errors, 0 warnings, 0 sorry`) proves strict `< 11 GiB` isolation (zero effect on `>= 12 GB` cards), VRAM margin `> 900 MiB`, `m < 1024` `0-ULP` preservation (`scope=5`), disjoint `1/16` dual-bus partition, and `prefetch_cap=96` overfetch elimination.
- **Changes (`crates/cocoon-engine/src/qwen4.rs`, `< 11 GiB` ONLY; `0` new PTX; `0` `sm_86`/`sm_89` edits):**
  - `headroom_mib = 32` (Windows `< 11 GiB`), `default_pref_slots = 0` (`< 11 GiB`), `scope = 5` (`< 11 GiB`), `hybrid_dual_16ths = 1` (`< 11 GiB`), `prefetch_cap = 96` (`self.hybrid_cpu_moe`).
  - `benchmarks/repro/run_c2_laptop_bands2.py`: add `gpu_frac: 1.0`, `d2_machine_record`, and C1-clean `verdict: "status: provisional"`.

---

## 28. `w2-r34` — `RTX 5070 8 GB Laptop`: `fused_min_jobs_i32 = 4*T`, Zero-Spill AVX2 `i32` MoE, `prefill_loan` Arena Compression (+100 VRAM Slots), Post-Draft Domain-Aware Loan Restore, Deferred DFlash2 Ingest & `TCP_NODELAY` (2026-12-25)

- **Profile basis (`w2-r33` live `RTX 5070 8 GB Laptop` `COCOON_HYBRID_PROFILE=1` + `COCOON_STAGE_PROF=1` at `94–100W` cool AC):**
  - Prototype checks ruled out:
    - `loan_stage_slots = 144` (`3` banks) starved Bank-2 overflow DMA (`+29 ms` on `cocoon_off ttft_2k`); restored `192` (`4` banks).
    - `prefetch_cap = 0 / 32` regressed `ttft_2k` (`812.6 / 755.0 ms` vs `630 ms` at `96`); keeping `96`.
    - `14T` regressed decode `-11%` vs `12T` due to WDDM starvation; keeping `12T`.
    - Multi-step `restore_queue` left `~350` VRAM slots empty across steps 1–8 (`code 228 -> 216 tok/s`); replaced with post-draft single-burst launch so 100% of domain-hot tail slots return during Step 1's `26 ms` `verify`.
  - Live `COCOON_HYBRID_PROFILE=1` pinpointed the **four true bottlenecks**:
    1. **`fused_min_jobs_i32 = 12` (`T`) P/E-Core Straggler Bug (`cpu_nvfp4_moe.rs:2541`):** FP32 path used `4 * T = 48` (`r71`), but `run_cold_experts_i32` still used `T = 12`, forcing `12..17` cold experts/layer during `M=8` verify into single-expert `phase 5` where an E-core running an `r_cnt=8` expert stalled all 6 P-cores. Immediate `COCOON_CPU_MOE_FUSED_MIN_JOBS=48` test on `w2-r33` gained **`+6.6%` on `str` (`5.915 -> 5.548 ms`, `169.1 -> 180.2 tok/s`, `-4.3 ms/step`!)** and **`+2.3%` on `code` (`4.412 -> 4.311 ms`, `prompt=158` hit `253.61 tok/s`!)**.
    2. **AVX2 YMM Register Spills in `dot_2rows_i32_rn_avx2<R>` (`cpu_nvfp4_moe.rs:1546`):** Holding `la[R][4]` + `lb[R][4]` (`8 * R = 16..64` YMMs on a 16-YMM CPU) simultaneously forced stack spills on every `q` iteration for `R >= 2`. Splitting Row A / Row B with `q`-outer / `ch`-inner drops live accumulators to `R <= 8` YMMs (`0-ULP` exact `ch` FMA order!).
    3. **WDDM Single-Copy-Engine FIFO Jam (`+35–46 ms` stall on first `draft` of every `m > 64` prompt) & Stale Loan Restore:** `exit_prefill_scratch_loan` dumped `~864 MB` onto `dma_stream` before first `draft` (`cyc=2` `draft = 46.6 ms`!) and restored stale prior-domain experts. Deferring the domain-aware single-burst restore until right after `draft` + `pack` (inside Step 1's `26 ms` `verify`) + `o_arena_block` (`+100` VRAM slots) eliminates the `~45 ms` first-`draft` stall while refilling 100% of tail VRAM with current-request hot experts by Step 2 (and cancels in `0.0 ms` on back-to-back `2K` prefill re-entry).
    4. **Deferred Single-Slot `df.ingest_staged_taps` (`-26 ms` on `best` TTFT) + `conn.set_nodelay(true)` (`cocoon-serve-core/src/lib.rs:5627`):** Eliminates pre-Token-0 WDDM pageable upload stall and Windows Nagle/Delayed-ACK on first SSE flush.
- **Lean 4 Formal Verification:** `proofs/Wave2Laptop8GbR34.lean` (`9/9 PASS`, `0 errors, 0 warnings, 0 sorry`) proves all 5 invariants (arena phase disjointness & alignment, `+100` slots with 4-bank `192` staging, deferred DFlash2 ingest soundness, post-draft deferred single-burst loan restore conservation, and `q`-outer `ch`-inner exact `0-ULP` `foldl` equivalence + `fmin=48`).
- **Predicted gain (committed before build/test):**
  - `best code`: `226.7 -> >= 250+ tok/s` (`<= 4.00 ms`, beating `basalt_best 245.3 tok/s`).
  - `best structured_tool`: `169.1 -> >= 200+ tok/s` (`<= 5.00 ms`, beating `basalt_best 191.4–200.8 tok/s`).
  - `best prose`: `134.0 -> >= 140+ tok/s` (`<= 7.15 ms`, extending lead over `basalt_best 123–128 tok/s`).
  - `off/best ttft_2k_ms`: `579.8 / 630.6 -> <= 555 / 580 ms` (beating `basalt_off 569.9` & `basalt_best 582.3 ms`).
  - `0-ULP` invariance logits: **100% bit-identical (`b80b0208…`)**.
