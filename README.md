<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/public/assets/kvark_cocoon_banner_dark.png">
    <img src="docs/public/assets/kvark_cocoon_banner.png" alt="Kvark Cocoon" width="520">
  </picture>
</p>

<p align="center">
  <strong>Release 0.9.1</strong> · Native Single-File <code>Kvark-Sparkle-2.2-35B-A3B-GGUF</code> Across All NVIDIA GPUs (8 GB–141 GB) · Apache-2.0
</p>

Kvark Cocoon is a ~19.7 MiB native Rust inference binary (Apache-2.0) with built-in NVIDIA GPU kernels designed to produce repeatable outputs within one GPU architecture family, from single-user desktop cards to multi-user batched serving.

## Why repeatable answers matter

Standard GPU inference servers change the order of floating-point additions whenever concurrency shifts. Even with `temperature=0` and a fixed seed, tiny rounding differences flip near-tied tokens and send long reasoning chains down different paths.

On a side-by-side H200 evaluation of [`Kvark-Sparkle-2.1-35B-A3B-FP8`](https://huggingface.co/Egzakta/Kvark-Sparkle-2.1-35B-A3B-FP8) across 192 math and science problems (up to 16,384 tokens each, speculative decoding on), changing concurrency from 12 to 64 requests at a time made tuned vLLM rewrite all 192 answers and flip 31 pass/fail verdicts, swinging the score from `67.19%` to `71.88%` (+4.7 points). Kvark Cocoon (batched) changed 0 answers and flipped 0 verdicts (`72.92%` at both settings).

![H200 concurrency check across 192 math and science problems](docs/public/assets/determinism_hard192_h200.png)
*`temperature=0`; overall accuracy matches tuned vLLM at 64 concurrent users within statistical noise (`p = 0.8318`).*

![Multi-model overview showing zero drift across six open-weight models and H200 64-user decode speed](docs/public/assets/multi_model_overview.png)
*Upstream open-weight models tested on H200 (`Qwen4-35B-A3B`, `Qwen3.8-27B`, `Inkling-2-Mini`, `DeepSeek-V4.1-Flash`, `Gemma-4-31B-IT`) alongside `Sparkle 2.1`.*

## How it works

Cocoon enforces four rules across its built-in kernels for NVIDIA Ampere, Ada, Hopper, and Blackwell GPUs so outputs hold steady within one GPU generation:

1. Fixed 64-token prompt chunks so requests split the same way regardless of what else is running.
2. Fixed GPU addition order across matrix multiplies, attention, and recurrent layers, avoiding non-deterministic atomics.
3. Consistent speculative decoding so draft-token verification matches single-token decode arithmetic.
4. Isolated per-request randomness keyed by each request's seed and step, keeping sampled runs (`temperature > 0`) repeatable across batch sizes.

![Runtime pipeline diagram showing the Rust binary, four determinism rules, NVIDIA driver loading, and included Apache-2.0 capabilities.](docs/public/assets/architecture_pipeline.png)
*All 18 workspace crates ship under Apache-2.0: single-user and multi-user batching (up to 64 concurrent sessions on desktop/workstation cards; up to 448 in the H200 preview), paged KV cache, shared prompt cache, `/metrics`, and standalone repeatability tools.*

Read [docs/public/ARCHITECTURE.md](docs/public/ARCHITECTURE.md) for workspace layout and kernel details. Licensed under the [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE)).

## Speed on desktop and workstation GPUs (`24 to 48 GB`)

Release `0.9.0` targets four Ampere and Ada configurations: `RTX 3090 24 GB` (`Qwen4`), `RTX 4090 24 GB` (`Qwen4` and `Qwen3.8`), and `RTX 6000 Ada 48 GB` (`Qwen4`). Across these four targets, Cocoon had `0` behind results across `503` scored benchmark comparisons (`369` ahead, `133` within competitor noise, `1` unresolved; full tables in [BENCHMARKS.md](docs/public/BENCHMARKS.md)). `FLYX v0.4.2` also matched `0/8` concurrency drift on `RTX 4090` when tested on 8 concurrent sessions.

![Single-user Qwen4-35B-A3B and Qwen3.8-27B decode throughput on RTX 3090, RTX 4090, and RTX 6000 Ada.](docs/public/assets/desktop_rtx_throughput.png)
*Single-user prose generation (`NVFP4`, speculative decoding off). RTX 50-series Blackwell and larger workstation configs still trail and are outside `0.9.0` scope ([KNOWN_ISSUES.md](KNOWN_ISSUES.md)).*

For early H200 multi-user preview numbers on `Sparkle 2.1` (including the serving throughput chart, batch-cap caveats, and accuracy checks), see [docs/public/BENCHMARKS.md](docs/public/BENCHMARKS.md) and [docs/public/FIDELITY_AND_CAPACITY.md](docs/public/FIDELITY_AND_CAPACITY.md).

## What's new in `0.9.1` — Native single-file `Kvark-Sparkle-2.2-35B-A3B-GGUF` (6/6 GPU classes)

Release `0.9.1` adds portable `sm_80..sm_121` native GGUF v2/v3 execution (`ptx_qwen4_gguf` + `ptx_qwen4_gguf_v2` `Q8_0_SOA` `dp4a` Split-K), zero-external-file embedded GGUF tokenizer, zero-VRAM `IQ4_NL`/`Q8_0` PLE, built-in `blk.40` `MTP-3`, companion `DFlash2-{F16,Q8_0}.gguf` drafters, `32 GB` Full-VRAM `UD-Q6_K_XL` fit, and `24 GB` VMM-aligned `WeightArena` + contiguous slabs + total `0-ULP` lazy CUDA Graph OOM fallback — winning **all 6/6 tested NVIDIA GPU classes** (`RTX PRO 6000 WS 96 GB`, `H200 SXM 141 GB`, `RTX 6000 Ada 48 GB`, `RTX 5090 32 GB` Q4 & Q6, `RTX 4090 24 GB`, `RTX 3090 24 GB`) against `llama.cpp b13866` with `100% 0-ULP` `B=1 == B=4 == B=8` invariance vs `25%–75%` SHA drift and `24 GB` `MTP-3` OOM on `llama.cpp` ([BENCHMARKS.md §9](docs/public/BENCHMARKS.md#9-live-6-card-egzaktakvark-sparkle-22-35b-a3b-gguf-h2h-sweep-vs-llamacpp-b13866)).

## What to know before deploying

- The raw probability bit-exactness test (`0/2,029` diffs up to batch 448) ran with speculative decoding off over short prompts (`18` to `384` tokens). A matching raw-probability test with speculative decoding on is pending, and the runtime profile guard still marks speculative mode unattested.
- Function-calling tool-name normalization is on by default in `0.9.0` (`73.91%` on the 92-task function-calling suite). Pass `--no-normalize-tool-names` to inspect raw unnormalized model output (`39.13%`).
- The signed audit log (`cocoon-record/3`) and offline replay verifier (`cocoon-verify`) are experimental previews undergoing GPU re-verification. Multi-GPU NVLink, data-parallel, and expert-parallel paths have only been emulated on a single H200; real multi-GPU hardware coverage so far is an early `8x RTX 5090` PCIe `TP=8` run in [BENCHMARKS.md](docs/public/BENCHMARKS.md).
- See [KNOWN_ISSUES.md](KNOWN_ISSUES.md) for the complete list of open gaps, hardware limits, and benchmark caveats.

## Quick start

Step-by-step instructions for Linux, Windows, and coding agents live in [AGENT_INSTALL.md](AGENT_INSTALL.md).

```bash
# 1. Clone and install (Apache-2.0)
git clone https://github.com/Egzakta-AILab/kvark-cocoon.git
cd kvark-cocoon
bash scripts/install.sh

# 2. Check GPU, memory, PCIe link width, and recommended models
cocoon-serve doctor

# 3. Download weights and start in deterministic mode
cocoon-serve --pull hf://RadixArk/Qwen4-35B-A3B-NVFP4 \
  --profile attested --host 127.0.0.1 --port 8080

# Or run single-file Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF on ANY NVIDIA GPU (8 GB..141 GB, sm_80..sm_121)
# with zero external tokenizer files, zero-VRAM IQ4_NL/Q8_0 PLE, built-in MTP-3, or companion DFlash2 GGUF:
cocoon-serve --pull hf://Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF:UD-Q4_K_XL \
  --dflash2 hf://Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF:DFlash2-Q8_0 \
  --profile attested --host 127.0.0.1 --port 8080

# 4. Configure OpenAI-compatible clients:
export OPENAI_BASE_URL=http://127.0.0.1:8080/v1
export OPENAI_API_KEY=local-cocoon

# Or Anthropic Messages API clients:
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_API_KEY=local-cocoon
```

To measure whether an existing OpenAI-compatible server (vLLM, SGLang, Ollama, or `llama.cpp`) changes answers under concurrent load, build the standalone probe:

```bash
cargo build --release -p cocoon-rashomon
./target/release/cocoon-rashomon --help
```

To build a minimal single-user binary without multi-user batching or audit-log hooks: `cargo build --release --no-default-features -p cocoon-serve`.

## Documentation

- Install and agent quickstart: [AGENT_INSTALL.md](AGENT_INSTALL.md)
- Known issues and open gaps: [KNOWN_ISSUES.md](KNOWN_ISSUES.md)
- Release notes: [CHANGELOG.md](CHANGELOG.md)
- License and attribution: [LICENSE](LICENSE) and [NOTICE](NOTICE)
- Architecture and kernel rules: [docs/public/ARCHITECTURE.md](docs/public/ARCHITECTURE.md)
- Full benchmark tables: [docs/public/BENCHMARKS.md](docs/public/BENCHMARKS.md)
- Accuracy, invariance, and memory: [docs/public/FIDELITY_AND_CAPACITY.md](docs/public/FIDELITY_AND_CAPACITY.md)
- Model support matrix: [docs/public/SUPPORT_MATRIX.md](docs/public/SUPPORT_MATRIX.md)
- Signed audit log format (`cocoon-record/3`): [docs/public/LEDGER_V3_MIGRATION.md](docs/public/LEDGER_V3_MIGRATION.md)

Egzakta AI Lab, Belgrade. Contact: [hello@kvark.ai](mailto:hello@kvark.ai).
