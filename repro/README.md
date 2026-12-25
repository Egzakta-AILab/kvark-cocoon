# Kvark Cocoon — Independent Single-H200 Reproduction Kit (`repro/`)

Every headline claim in `README.md`, `docs/public/BENCHMARKS.md`, and `docs/public/FIDELITY_AND_CAPACITY.md`
is reproducible by an independent party on a single rented NVIDIA H200 (141 GiB) in under 1 hour.

## Pinned Inputs & Comparator Digests

| Artifact | Identifier / Digest |
|---|---|
| Target checkpoint | `Kvark-Sparkle-2.0-35B-A3B-FP8` (`Qwen4-35B-A3B` hybrid GDN + QSA FP8) |
| Comparator vLLM image | `vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286` |
| Frozen input manifest | [`benchmarks/inputs/manifest.json`](../benchmarks/inputs/manifest.json) |
| Pre-registered gates | [`benchmarks/gates_v3.toml`](../benchmarks/gates_v3.toml) |
| Evidence audit script | [`scripts/verify_evidence_claims.py`](../scripts/verify_evidence_claims.py) |

## Scripts

| Script | Claim Covered | Est. Time (1× H200) |
|---|---|---:|
| [`repro_h2h_h200.sh`](repro_h2h_h200.sh) | S0 step anatomy + H2H (`B=1,8,32,64` decode, `2K/8K/32K` prefill, `64x2K` burst, `MTP=0..2`) vs vLLM stock | ~12 min |
| [`repro_invariance_i1_i2.sh`](repro_invariance_i1_i2.sh) | I1 live HTTP open-loop invariance (`>=10,000` pairs, 9 axes) + I2 restart/cross-GPU (`>=1,000` reqs) | ~18 min |
| [`repro_fidelity_f1_f5.sh`](repro_fidelity_f1_f5.sh) | F1 teacher-forced layer parity, F2 1,000-prompt noise floor, F3 8K–128K real docs, F4 needles, F5 tasks | ~20 min |
| [`repro_ledger_replay.sh`](repro_ledger_replay.sh) | Tier 1 `cocoon-record/3` write, strict offline audit (`--pubkey` + `--anchor-series`), cross-GPU replay, GDPR shred | ~2 min |
| [`repro_footprint_d4.sh`](repro_footprint_d4.sh) | Binary size, zero external crates, cold start to first token, host RSS, idle VRAM vs vLLM & `llama.cpp` | ~5 min |

## Prerequisites

```bash
export MODEL_DIR=/models/kvark-data/2.0/release-2.0/Kvark-Sparkle-2.0-35B-A3B-FP8
export GPU_ID=0
cargo build --release -p cocoon-serve -p cocoon-verify -p cocoon-rashomon
```

Verify any published evidence JSON offline against the release ECDSA P-256 public key:

```bash
./target/release/cocoon-verify evidence docs/public/benchmarks/cocoon_h2h_h200_v3.json --pubkey docs/public/cocoon_release_p256.pub.pem
python3 scripts/verify_evidence_claims.py
```
