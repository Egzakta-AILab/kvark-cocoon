# Kvark Cocoon `0.9.0` architecture

Kvark Cocoon is licensed under the Apache License 2.0 across all 18 workspace crates. It compiles directly from Rust `std` into a ~19.7 MiB native binary (~19.2 MiB with `--no-default-features`) with built-in GPU kernels for NVIDIA Ampere, Ada, Hopper, and Blackwell cards. At runtime on Linux, it loads the host NVIDIA driver (`libcuda.so.1`) and system TLS/crypto libraries directly (host OS and driver CVEs depend on your host image).

## Workspace layout

- `cocoon-nv`: Runtime bindings to the NVIDIA driver (`libcuda.so.1` on Linux, `nvcuda.dll` on Windows) plus embedded NVIDIA GPU assembly (`PTX`) kernels JIT-compiled for the host GPU, covering BF16, FP8, NVFP4, MXFP8, native GGUF (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`F16`/`BF16`/`F32`), and 3-bit quantized (`EXL3`) formats.
- `cocoon-format`: Zero-copy SafeTensors and GGUF v2/v3 (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ4_NL`/`F16`/`BF16`/`F32`) weight loaders with optional direct disk I/O (`COCOON_NVME_DIRECT=1`, using `O_DIRECT` on Linux and `FILE_FLAG_NO_BUFFERING` on Windows), `.ccn` packed tensor reader, depth-capped JSON parser (max depth 128), SHA-256, HMAC-SHA256, AES-256-GCM, and the encrypted audit log (`cocoon-record/3`).
- `cocoon-tok`: Pure-Rust tokenizers covering GPT-2, Qwen4 (including zero-external-file embedded GGUF BPE), Qwen3.8, DeepSeek, SentencePiece BPE (`Gemma-4`), and `o200k_base` (`Inkling-2`), dual-format tool-call parsing (declared tool-name normalization is on by default in `0.9.0` with `--no-normalize-tool-names` opt-out), and streaming UTF-8 decoding.
- `cocoon-spec`: Multi-token prediction (MTP) self-speculative verification and lookahead expert prefetching.
- `cocoon-engine`: Execution engines for six model families: `Qwen4` / [`Kvark-Sparkle-2.1-35B-A3B-FP8`](https://huggingface.co/Egzakta/Kvark-Sparkle-2.1-35B-A3B-FP8) & native single-file [`Kvark-Sparkle-2.2-35B-A3B-GGUF`](https://huggingface.co/Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF) (35B-A3B mixture-of-experts with 30 Gated Delta Network layers, 10 sparse attention layers, zero-VRAM `IQ4_NL`/`Q8_0` & FP8 per-layer embeddings, paged KV cache, shared prompt cache, built-in `blk.40` MTP-3, companion `DFlash2-F16/Q8_0.gguf`, and `0-ULP` Full-VRAM / Mapped-RAM / 3-tier NVMe offload), `Qwen3.8` / `Kvark-Sparkle-1.x` (dense 64-layer hybrid), `Gemma-4-31B-IT` (60-layer sliding and global attention), `Inkling-2-Mini` (looped mixture-of-experts), `DeepSeek-V4.1-Flash` (EXL3 with multi-head latent attention and NVMe tables), and `OLMoE`.
- `cocoon-serve`: Single binary exposing OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages` + SSE) HTTP APIs, `doctor`, `setup`, `--pull hf://org/repo[:QUANT][@rev]`, `--dflash2 <path|hf://...>`, strict `Content-Length` and query-stripped routing, constant-time `--api-key` and `--admin-key` authentication, auth-gated Prometheus `GET /metrics` and `GET /v1/spec_stats`, `SIGTERM`/`SIGINT` graceful shutdown, and `--eval-prompts` accuracy export.
- Standalone Apache-2.0 CLIs: `cocoon-rashomon` (tests whether any OpenAI-compatible server changes answers under concurrent load), `cocoon-verify` (offline `cocoon-record/3` ledger verifier and replay), and `cocoon-horizon-calib` (thinking-budget calibrator).

## How repeatability works

Standard GPU inference servers change matrix tile shapes, reduction splits, or atomic accumulation order whenever the active batch size changes. Even with `temperature=0.0`, those small floating-point differences flip near-tied tokens and cascade through recurrent layers and long reasoning chains.

Cocoon enforces four rules in its GPU kernels so outputs stay identical within one NVIDIA GPU architecture family (Ampere, Ada, Hopper, or Blackwell):

1. Fixed addition order: dense matrix multiplies, grouped mixture-of-experts layers, attention (`16`-way split reduction), and Gated Delta Network recurrence (fixed 64-token chunked recurrence) accumulate along the same order regardless of batch size, avoiding non-deterministic global atomics.
2. Fixed 64-token prompt chunks: prefill segments align on 64-token boundaries independent of concurrent batch composition.
3. Consistent speculative decoding: default 3-token draft verification matches the matrix-multiply reduction structure of non-speculative single-token decode. Opt-in Hopper warp-group matrix (`WGMMA`) sparse-attention verification kernels remain off by default because 1-bit rounding differences caused `195/509` mismatches against non-speculative decode.
4. Isolated per-request randomness: sampling uses `SplitMix64` keyed per `(request seed, step)` instead of a shared batch generator, so sampled runs (`temperature > 0`) with a fixed seed stay repeatable across batch sizes.

Important scope note: our bit-level raw-probability test (`0/2,029` diffs from batch 1 to 448) ran with speculative decoding off over short prompts (`18` to `384` tokens). `NumericProfile::is_batch_invariant()` still returns `false` whenever speculative decoding or a drafter is active, and a matching speculative-on raw-probability test is pending. Exact equality holds within one GPU architecture family, not across different generations or against PyTorch/vLLM. See [KNOWN_ISSUES.md](../../KNOWN_ISSUES.md).

## Memory and concurrency caps

- Default full builds (Apache-2.0) on desktop and workstation GPUs use paged KV caching (`64`-token blocks), shared prefix caching (recurrent state, convolutions, embeddings, and KV blocks), and continuous batching up to `64` concurrent sessions.
- The H200 `Sparkle 2.1` preview raises the cap to `448` concurrent sessions with double-buffered BF16 recurrent state rollback and host-RAM embedding offloading (`5.70 million` FP8 KV tokens with speculative decoding on; `7.87 million` with it off).
- Minimal single-user builds (`--no-default-features`) run one request at a time (`B=1`).

## Multi-GPU architecture status

The default Apache-2.0 workspace includes two multi-GPU code paths:

- Expert parallelism (`cocoon-enterprise-ep`, re-exported as `ep_rdma`): lock-free POSIX `/dev/shm` shared-memory rings for single-node multi-GPU and `libibverbs` 200GbE RoCE v2 RDMA across nodes (with automatic TCP fallback when RDMA headers are absent), combining worker partials in fixed rank order.
- Tensor-parallel NVLink peer-to-peer (`tp_nvlink.rs`) and a prefix-aware HTTP router (`dp_router.rs`): implemented using CUDA driver P2P/IPC calls and a fixed 8-chunk binary-tree AllReduce.

Current status: tensor-parallel (`TP=2/4`) and data-parallel (`DP=2`) checks ran on a single H200 with emulated topology (`topology_emulated: true`) and make no multi-GPU performance claims. Real multi-GPU hardware coverage so far is an early `8x RTX 5090` PCIe `TP=8` run in [BENCHMARKS.md](BENCHMARKS.md); NVLink qualification remains pending.

## Related docs

- License and attribution: [LICENSE](../../LICENSE) and [NOTICE](../../NOTICE)
- Benchmark tables and JSON links: [BENCHMARKS.md](BENCHMARKS.md)
- Accuracy checks, invariance tests, and memory: [FIDELITY_AND_CAPACITY.md](FIDELITY_AND_CAPACITY.md)
- Encrypted audit log specification: [LEDGER_V3_MIGRATION.md](LEDGER_V3_MIGRATION.md)
- Open gaps and caveats: [KNOWN_ISSUES.md](../../KNOWN_ISSUES.md)
