## Summary

<!-- Describe what this PR adds or fixes in 2-4 concise sentences. -->

## Contribution Track

- [ ] **Track A — L1 Model Spec / Config / Docs** (no PTX or Lean 4 required — `< 45 min` via `scripts/factory.py`)
- [ ] **Track B — L2 New Block / PTX Kernel / Runtime** (includes Lean 4 proof under `proofs/*.lean` + `ptxas` 0-spill check)
- [ ] **Backend Port** (`BlockDeviceBackend` for AMD ROCm / Intel SYCL / Apple Metal / other)
- [ ] **Bug Fix / Tooling / Tests**

## Verification Checklist

- [ ] **Zero external Rust crates** added to any `Cargo.toml` (pure Rust `std` + workspace crates only)
- [ ] `RUSTFLAGS="-D warnings" cargo test --workspace --exclude cocoon-nv` passes
- [ ] `cargo clippy --workspace --all-targets -- -A warnings -D clippy::correctness -D clippy::suspicious` passes
- [ ] `python3 scripts/test_export_audit.py` passes (0 leaks, Apache-2.0 clean)
- [ ] `python3 scripts/generate_support_matrix.py --check` passes (if models/benchmarks changed)
- [ ] **Track B only:** `python3 scripts/verify_lean4_pre_gpu.py` (`0` errors, `0` warnings, `0` `sorry`) and `python3 scripts/check_ptxas_all.py .` (`0` spills) pass
- [ ] Any unexecuted GPU stage is explicitly marked `not_run` (never imply unrun tests passed)

## Evidence / Factory Bundle (if applicable)

<!-- Paste `factory.py inspect` output, `layer_diff.py` cosine/RMSE summary, or link to evidence JSON. -->
