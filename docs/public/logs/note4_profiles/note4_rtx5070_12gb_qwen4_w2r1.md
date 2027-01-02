# audit note Profile — RTX 5070 12 GB (`Qwen4-35B-A3B-NVFP4`, `w2-r1` -> `w2-r2`)

- **Baseline evidence:** `h2h_rtx5070_12gb_qwen4_rented_c3.json` (`r102`, `7 behind + 4 trailing unstable`, 100% vs `Basalt`).
  - `off`: `ttft_2k = 335.69 ms` (`1.168×`), `structured B=8 agg = 420.05` (`1.036×`).
  - `best`: `prose B=1 = 5.947 ms` (`1.325×`, `agg 161.0` `1.098×`), `code B=1 = 5.044 ms` (`unstable 1.164×`), `structured B=1 = 3.192 ms` (`unstable 1.230×`), `B=8` `prose/code/struct` `agg = 364/343/406` (`1.25–1.37×`), `ttft_2k = 330.15 ms` (`1.056×`).

## 1. Root-Cause Audit in `w2-r1` (`qwen4.rs`)

Two hard-coded thresholds completely excluded `RTX 5070 12 GB` from our `w2-r1` `DmaMailbox v2` + wide-tiered `DFlash2` path that just won `RTX 5060 Ti 16 GB` (`14/14` strict ahead vs `Basalt v0.11.0`, `0 behind / 0 trailing unstable`):
1. **`qwen4.rs:3715` (`loan_vram_cap = 14 GiB`):** On `12 GB`, `eff_tot_vram < 14 GiB` evaluates `want_loaned_prefill = true`, which sets `scratch_vram_slots = 0` at `qwen4.rs:4507`, **disabling `DmaMailbox v2` (`pool.scratch_vram_slots >= 96` at `qwen4.rs:4776`)** AND evicting VRAM slots during every `m > 64` prefill!
2. **`qwen4.rs:20826` (`cache_vram_slots >= 5500`):** On `12 GB` (`~4,400–4,600` VRAM slots), `is_wide_devicemap` evaluates `false`, dropping `12 GB` into the `8 GB` laptop hybrid curve instead of `select_confidence_verify_k_wide_tiered`.

## 2. Hypotheses & Committed Predictions (`w2-r2`)

| Lever | Mechanism | Predicted Gain on `RTX 5070 12 GB` | 0-ULP / Placement Impact |
|---|---|---:|---|
| **T1. Lower `loan_vram_cap` from `14 GiB -> 10 GiB` (`qwen4.rs:3715`)** | Preserves `8 GB` laptop (`<= 10 GiB`) untouched while giving `12 GB` `scratch_vram_slots = 96` + **Direct-Promote `DmaMailbox v2`** + `10,240`-expert held-out prior (`w2-r1`) + zero prefill slot eviction | `B=1 best prose`: `5.95 -> ~3.9–4.3 ms` (`-28–34%`), `code`: `5.04 -> ~3.4–3.8 ms`, `struct`: `3.19 -> ~2.1–2.4 ms`; `ttft_2k`: `-30–45 ms` | Exact `0-ULP` (`0/2,560` placement invariance) |
| **T2. Lower `is_wide_devicemap` floor from `5500 -> 3500` (`qwen4.rs:20826`)** | Enables `select_confidence_verify_k_wide_tiered` (`k=1..7` convex curve) on `12 GB` | Cuts low-confidence PCIe fanout on prose/code (`-0.3 to -0.5 ms`) | Lossless (`0-ULP`) |
| **T3. Shared `w2-r2` `sm_120` `Qwen4` prefill (`M_SUB=512` HC + wide-grid `hc.down`) & `M=16..64` `B=8` kernels** | Direct speedup on `12 GB` `ttft_2k` and `B=8` `agg_tok_s` | `ttft_2k`: `335 -> ~265–275 ms` (beats `Basalt 287 ms`), `B=8 agg`: `+25–40%` | Exact `0-ULP` |

*(Will be empirically validated on a clean `gpu_frac=1.0` Gen4/Gen5 x16 `RTX 5070 12 GB` host as soon as a non-CN `<$0.35/h` offer appears, plus `COCOON_VRAM_BUDGET_MIB=11264` smoke test on `RTX 5090`.)*
