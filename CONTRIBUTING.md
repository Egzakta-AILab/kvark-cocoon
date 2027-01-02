# Contributing to Kvark Cocoon

Thank you for contributing! The entire workspace is licensed under the **Apache License 2.0** (`LICENSE`, with trademark attributions in `NOTICE`).

We organize contributions into **two fast, crystal-clear tracks** so adding a new model takes **under 45 minutes** without touching CUDA or Lean 4, while kernel and backend contributors get rock-solid formal verification templates.

---

## Track A — Add a New Model (`L0` / `L1` ModelSpec, `< 45 min`, 0 PTX, 0 Lean 4)

If a model is composed of blocks we already support (GQA/MQA/MLA attention, GDN/KDA/Mamba-2 recurrent layers, Dense SwiGLU/GeGLU/ReLU², Routed/Shared MoE, Hyper-Connections, RoPE, RMSNorm), you do **not** need CUDA, PTX, or Lean 4.

### 3-Minute Quickstart (`Qwen3-0.6B` or any Hugging Face model)

```bash
# 1. Check your environment (binary, GPU, Python)
python3 scripts/factory.py doctor

# 2. Classify ANY Hugging Face repo in ~2 seconds (downloads ~20 KB of config metadata, 0 weights!)
python3 scripts/factory.py inspect --hf-repo Qwen/Qwen3-0.6B
# Or use the zero-Python native binary subcommand on a local model dir:
# ./cocoon-serve inspect /path/to/model

# 3. Scaffold a starter ModelSpec + PR checklist (for L1 models)
python3 scripts/factory.py init --model-dir /path/to/model

# 4. Validate offline (schema, registry, export hygiene)
python3 scripts/factory.py validate --offline

# 5. (Optional) Verify live on your own local GPU (never auto-rents cloud GPUs)
python3 scripts/factory.py run --model-dir /path/to/model --target sm_120 --local-gpu 0 --bin ./target/release/cocoon-serve

# 6. Generate your ready-to-open PR checklist
python3 scripts/factory.py contribute --run-id <run_id>
```

> **Tip:** Factory run state defaults to `~/.cache/cocoon/factory_runs` (outside the git working tree) so your `git status` always stays clean.

---

## Track B — Add a New `L2` Block, PTX Kernel, or Hardware Backend

For new `L2` primitives, PTX kernels under `crates/cocoon-nv/src/ptx*.rs`, or non-NVIDIA accelerator ports (`docs/public/PORTING_BACKENDS.md`):

1. **Formalize before GPU execution (Lean 4):**
   Copy [`proofs/TEMPLATE_block_safety.lean`](proofs/TEMPLATE_block_safety.lean) to `proofs/<your_block>_safety.lean`, instantiate your exact tile/SMEM/buffer bounds, and verify:
   ```bash
   python3 scripts/verify_lean4_pre_gpu.py
   ```
   (`0` errors, `0` warnings, `0` `sorry`, `0` `admit`, `0` custom `axiom`.)
2. **Pre-silicon `ptxas` assembly (`0` spills):**
   ```bash
   python3 scripts/check_ptxas_all.py .
   python3 scripts/check_pdl_safety.py
   ```
   Every PTX file must be strictly ASCII (`0x00..=0x7F`) with `0 bytes spill stores, 0 bytes spill loads`.
3. **Never mutate frozen baseline files:**
   Add new kernels in versioned files (`ptx_*_v2.rs` / `ptx_*_v3.rs`) so `python3 scripts/verify_frozen_hashes.py` stays green.
4. **Porting AMD ROCm / Intel SYCL / Apple Metal:**
   Implement `trait BlockDeviceBackend` in `crates/cocoon-core/src/lib.rs` (14 primitives with automatic fallback to `CpuBlockDeviceBackend`). See [`docs/public/PORTING_BACKENDS.md`](docs/public/PORTING_BACKENDS.md) and open a `[Backend Port]` issue to coordinate with maintainers.

---

## Core Repository Invariants

Every pull request must uphold these invariants:

1. **Zero external Rust crates:** Every crate under `crates/*/Cargo.toml` may depend only on Rust `std` and sibling workspace crates (`workspace = true` or `path = ...`). CI enforces this fail-closed.
2. **Pure Apache-2.0 licensing:** New workspace crates inherit `license.workspace = true` (`Apache-2.0`).
3. **Zero leaks:** Never commit personal paths, private network IPs (use RFC 5737 documentation ranges `192.0.2.0/24`, `198.51.100.0/24`, `203.0.113.0/24` or loopback `127.0.0.1`/`::1`), tokens, or rented host IDs.
4. **Determinism & numerical honesty:** Never weaken `0-ULP` batch-invariance checks, never edit verified benchmark JSON evidence files, and mark any unexecuted GPU check as `not_run`.

---

## Local Build & Verification

```bash
# Build unified server binary (zero extra flags)
cargo build --release -p cocoon-serve

# Non-GPU unit tests with warnings denied
RUSTFLAGS="-D warnings" cargo test --workspace --exclude cocoon-nv

# Clippy correctness & suspicious lints
cargo clippy --workspace --all-targets -- -A warnings -D clippy::correctness -D clippy::suspicious

# Factory, export audit, and support matrix sync
python3 scripts/test_factory_inspect.py
python3 scripts/test_export_audit.py
python3 scripts/generate_support_matrix.py --check
```

## License

By contributing, you agree that your contributions will be licensed under the Apache License 2.0 (see [LICENSE](LICENSE)).
