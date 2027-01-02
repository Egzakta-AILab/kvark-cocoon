# Porting Backends: AMD ROCm, Intel SYCL, and Apple Metal

Today, our production GPU engine covers the **entire modern NVIDIA spectrum** (`sm_80` Ampere through `sm_120` Blackwell — from 8 GB laptops to 8x H200 / 8x RTX PRO 6000 nodes) with `0` external Rust crates, machine-checked Lean 4 proofs, and `0-ULP` batch invariance.

Our next major frontier is bringing the exact same deterministic `BlockEngine` architecture to **AMD ROCm (`cocoon-amd`)**, **Apple Silicon Metal (`cocoon-uni`)**, and **Intel SYCL / Vulkan** — **together with the open-source community**.

This guide specifies the exact Hardware Abstraction Layer (`trait BlockDeviceBackend` in `crates/cocoon-core/src/lib.rs`) so you can port a new accelerator **incrementally, primitive by primitive**, with automatic CPU fallback and strict numerical verification at every step.

---

## 1. Architecture: One `BlockEngine`, Pluggable `BlockDeviceBackend`

Every model added through the Model Factory (`L0`/`L1`/`L2`) compiles down to a declarative `ModelSpec` graph executed by `BlockEngine`. Model orchestration, paged KV allocation, continuous batching, OpenAI HTTP serving, grammar constraints, and tokenizers are **100% hardware-agnostic pure Rust**.

A new hardware backend only implements **`BlockDeviceBackend`** (`crates/cocoon-core/src/lib.rs`), consisting of **14 compact primitives**:

| # | Primitive Method | Role in `BlockEngine` | Default Fallback |
|---|---|---|---|
| 1 | `device_info()` | Reports `ProductLine`, device name, VRAM bytes, compute capability, FP8/FP4 support | Required |
| 2 | `alloc_buffer(bytes)` / `free_buffer(handle)` | Device memory allocation for weights, KV pages, and scratch | Required |
| 3 | `copy_h2d(dst, src)` / `copy_d2h(dst, src)` | Host ↔ Device transfers (synchronous or stream-ordered) | Required |
| 4 | `synchronize()` | Stream / queue completion barrier | Required |
| 5 | `rms_norm(out, x, weight, eps, offset)` | Standard (`w * x`) and Gemma-style (`(1 + w) * x`) RMSNorm | CPU `f64` reference |
| 6 | `rope_apply(q, k, positions, dim, theta, layout)` | Interleaved & half-split Rotary Positional Embeddings | CPU `f64` reference |
| 7 | `gemv_dense(out, w, x, m, k, quant)` | Decode (`B=1` / small-M) matrix-vector projection (BF16/FP16/FP8/Q4_K/Q6_K/Q8_0/NVFP4) | CPU `f64` reference |
| 8 | `gemm_prefill(out, w, x, m, n, k, quant)` | Prefill / batched verify GEMM (`M > 1`) | Calls `gemv_dense` per row |
| 9 | `paged_attention_decode(...)` | GQA / MQA / MLA attention over 64-token `PagedKvPool` pages | CPU `f64` reference |
| 10 | `paged_attention_prefill(...)` | Causal chunked prefill attention writing K/V pages | CPU `f64` reference |
| 11 | `activation_gated(out, gate, up, kind)` | SwiGLU, GeGLU, Clamped ReLU² elementwise activation | CPU `f64` reference |
| 12 | `residual_add(dst, src, scale)` | In-place residual accumulation (including Hyper-Connections / AttnRes) | CPU `f64` reference |
| 13 | `moe_route_topk(scores, top_k, norm_kind)` | Softmax / Sigmoid / Grouped Top-K MoE router | CPU `f64` reference |
| 14 | `recurrent_step_gdn_or_ssm(...)` | Optional hybrid recurrent step (Gated DeltaNet / KDA / Mamba-2 + Conv1D) | CPU `f64` reference |

> **Incremental Porting Guarantee:** `CpuBlockDeviceBackend` (`crates/cocoon-core/src/lib.rs`) provides a complete, zero-dependency, exact `f64`-accumulated reference implementation of all 14 primitives. A new backend crate can delegate unimplemented primitives to `CpuBlockDeviceBackend` on Day 1, boot real models immediately, and replace primitives one by one with native HIP / Metal / SYCL kernels while proving `layer_diff.py` parity after every single kernel!

---

## 2. Zero-External-Crate ABI Pattern (How `cocoon-nv` Does It)

Just like `cocoon-nv` dynamically loads `libcuda.so.1` / `nvcuda.dll` via `dlopen`/`LoadLibrary` with **zero Rust crate dependencies**, non-NVIDIA backends follow the exact same zero-dependency FFI pattern:

- **AMD ROCm (`crates/cocoon-amd`):** Dynamic load `libamdhip64.so` (`hipInit`, `hipDeviceGet`, `hipMalloc`, `hipModuleLoadData`, `hipModuleLaunchKernel`) loading compiled HSACO code objects (or HIP-RTC / LLVM AMDGPU IR).
- **Apple Metal (`crates/cocoon-uni`):** Objective-C runtime FFI to `Metal.framework` (`MTLCreateSystemDefaultDevice`, `newLibraryWithSource`, `newComputePipelineStateWithFunction`) exploiting unified memory (`MTLStorageModeShared`) for zero-copy Tier-0/Tier-1 residency.
- **Intel SYCL / Level Zero:** Dynamic load `libze_loader.so.1` (`zeInit`, `zeModuleCreate` with SPIR-V binaries, `zeCommandListAppendLaunchKernel`).

---

## 3. Conformance Bar for a First-Class Backend

To graduate a backend from **Experimental** to **Supported** in `docs/public/SUPPORT_MATRIX.md`:

1. **Pure Rust `std` + workspace crates only** (`0` external Rust crates, `Apache-2.0` license).
2. **CPU Reference Conformance:** All 14 `BlockDeviceBackend` unit tests pass against `CpuBlockDeviceBackend` within declared tolerance (`bf16`: `cos >= 0.999`, `rmse <= 0.01`).
3. **Live Real-Weight Verification (`L0`/`L1`):** At least one dense model (e.g., `Qwen3-0.6B` / `Llama-3.2-1B`) and one MoE/hybrid model (e.g., `Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF`) pass `scripts/layer_diff.py` and `C2-500` coherence.
4. **Determinism Honesty:**
   - If the backend passes `B=1 == B=4 == B=8` `0-ULP` raw logprob equivalence (fixed canonical reduction order independent of batch size), it earns the `attested` `0-ULP` badge.
   - Until proven, `NumericProfile::is_batch_invariant()` MUST return `false` (fail-closed honesty).
5. **Pre-GPU Formal Verification:** New device memory layouts, shared-memory tiles, and reduction bounds include a machine-checked Lean 4 proof based on `proofs/TEMPLATE_block_safety.lean` (`0` errors, `0` warnings, `0` `sorry`).

---

## 4. How to Get Started Today

1. Open a **[Backend Port]** issue using `.github/ISSUE_TEMPLATE/backend_port.yml` describing your target platform and test hardware.
2. Run the CPU reference conformance suite locally:
   ```bash
   RUSTFLAGS="-D warnings" cargo test -p cocoon-core block_device_backend
   ```
3. Implement primitives 1–7 first (`alloc`, `copy`, `rms_norm`, `rope`, `gemv_dense`), verify against `CpuBlockDeviceBackend`, and open a draft PR early — maintainers review backend port PRs as top priority!
