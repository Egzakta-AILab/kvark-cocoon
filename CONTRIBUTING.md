# Contributing to Kvark Cocoon

Thank you for contributing to Kvark Cocoon. The entire workspace is licensed under the **Apache License 2.0** (`LICENSE`, with trademark attributions in `NOTICE`).

## Core Invariants

Every pull request must uphold these repository invariants:

1. **Zero external Rust crates:** Every crate under `crates/*/Cargo.toml` may depend only on Rust `std` and sibling workspace crates (`workspace = true` or `path = ...`). CI enforces this fail-closed.
2. **Pure Apache-2.0 licensing:** New workspace crates must inherit `license.workspace = true` (`Apache-2.0`) and contain only original or properly Apache-2.0-compatible code.
3. **Strict ASCII PTX:** Embedded PTX kernel code under `crates/cocoon-nv/src/ptx*.rs` must contain strictly ASCII bytes (`0x00..=0x7F`) on all non-comment lines so CUDA `ptxas` compiles cleanly on every platform.
4. **No leaked host paths, secrets, or internal identifiers:** Never commit user-profile paths, private network IPs (use RFC 5737 documentation ranges `192.0.2.0/24`, `198.51.100.0/24`, `203.0.113.0/24` or loopback `127.0.0.1` / `::1` in tests and docs), tokens, or personal data.
5. **Determinism & numerical honesty:** Do not weaken `0-ULP` batch-invariance checks, alter existing benchmark JSON evidence files, or broaden `NumericProfile::is_batch_invariant()` without matching raw-logits proof.
6. **Lean 4 pre-GPU verification:** New GPU kernels, buffer layouts, or block primitives include a machine-checked Lean 4 proof under `proofs/*.lean` (`0` errors, `0` warnings, `0` `sorry`).

## Local Development & Verification

### Build and test

```bash
# Build the unified server binary (zero extra flags required)
cargo build --release -p cocoon-serve

# Optional Linux InfiniBand / RoCE v2 RDMA transport (requires libibverbs headers)
cargo build --release -p cocoon-serve --features rdma

# Run all non-GPU unit tests with warnings denied
RUSTFLAGS="-D warnings" cargo test --workspace --exclude cocoon-nv

# Run full workspace tests (includes GPU tests when an NVIDIA GPU is present)
RUSTFLAGS="-D warnings" cargo test --workspace

# Run clippy checks
cargo clippy --workspace --all-targets -- -A warnings -D clippy::correctness -D clippy::suspicious
```

### PTX / GPU kernel changes

Before opening a PR that modifies PTX or CUDA launch code:

1. Verify offline assembly across all supported target architectures:
   ```bash
   python3 scripts/check_ptxas_all.py .
   python3 scripts/check_pdl_safety.py
   ```
2. Verify `0` register spills (`0 bytes spill stores, 0 bytes spill loads`) with `ptxas -arch=<target> -v`.
3. Include GPU unit test output (`COCOON_REQUIRE_GPU=1`) and `0-ULP` parity verification against the reference implementation.

## Pull Request Checklist

- [ ] New behavior and security fixes include unit tests (failing before the fix, passing after).
- [ ] `RUSTFLAGS="-D warnings" cargo check --workspace` passes with 0 warnings.
- [ ] All relevant unit tests, Model Factory tests, and `python3 scripts/test_export_audit.py` pass.
- [ ] No external crates added to any `Cargo.toml`.
- [ ] Any unsupported API parameter returns HTTP `400 Bad Request` explicitly rather than being silently ignored.
- [ ] Docs (`README.md`, `KNOWN_ISSUES.md`, `docs/public/FACTORY.md`, `docs/public/ARCHITECTURE.md`) updated if behavior or caveats changed.

## License

By contributing to Kvark Cocoon, you agree that your contributions will be licensed under the Apache License 2.0 (see [LICENSE](LICENSE)).
