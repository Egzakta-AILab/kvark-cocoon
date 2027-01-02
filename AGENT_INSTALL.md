# Kvark Cocoon install guide

Follow this guide to install, start, and verify `cocoon-serve` on a Linux or Windows machine with an NVIDIA GPU.

Jump to the path you need:
- Running from any terminal coding agent: go to [Agent prompt](#agent-prompt).
- Installing the default Apache-2.0 build: follow steps 1 to 4.
- Using Model Factory on a new checkpoint: see [docs/public/FACTORY.md](docs/public/FACTORY.md).
- Building from source: see [Build from source](#build-from-source).
- Reviewing open caveats before production use: see [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

## Agent prompt

Paste this into a terminal-capable coding agent on a host with an NVIDIA GPU:

> Inspect this machine with `cocoon-serve doctor --json` (if missing, run `cargo build --release -p cocoon-serve`). Pull the top recommended checkpoint for the detected GPU memory and start `cocoon-serve --profile attested --host 127.0.0.1 --port 8080`. Verify `GET /health` returns HTTP 200, send one deterministic `POST /v1/chat/completions` request with `temperature: 0`, and report the GPU model, PCIe link width, driver version, and `numeric_profile_sha256`.

Done when the agent reports all four hardware/profile fields and a successful `POST /v1/chat/completions` response.

## 1. Install or build

Linux (builds from source, or downloads and SHA-256-verifies a `.tar.gz` GitHub Release archive via `SHA256SUMS.txt` when `COCOON_RELEASE_URL` is set):

```bash
bash scripts/install.sh
```

Windows PowerShell (builds from source, or downloads and SHA-256-verifies a `.zip` GitHub Release archive via `SHA256SUMS.txt` when `$env:COCOON_RELEASE_URL` is set):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install.ps1
```

Done when `cocoon-serve --version` prints the version (or `target/release/cocoon-serve` exists after a source build).

## 2. Inspect hardware and pick a model

Check GPU generation, memory, PCIe link width (flags slow x1 risers and power-capped cards), host RAM, and driver version before downloading weights:

```bash
cocoon-serve doctor
cocoon-serve doctor --json
cocoon-serve setup
```

Done when `doctor --json` outputs your GPU model, available VRAM, driver version, and recommended Hugging Face model IDs.

## 3. Download weights and start the server

`--pull` downloads Hugging Face checkpoints into `~/.cache/hive/models/` (override with `COCOON_MODEL_CACHE`), verifies all weight shards before marking the cache complete, and supports pinning an exact revision via `@<commit-sha>` or `--revision <commit-sha>`.

```bash
# RTX 3090 / RTX 4090 (24 GB VRAM) and RTX 6000 Ada (48 GB VRAM)
cocoon-serve --pull hf://RadixArk/Qwen4-35B-A3B-NVFP4 \
  --profile attested --host 127.0.0.1 --port 8080

# RTX 4090 (24 GB VRAM) dense 27B
cocoon-serve --pull hf://nvidia/Qwen3.8-27B-NVFP4 \
  --profile attested --host 127.0.0.1 --port 8080
```

Authentication: pass `--api-key <secret>` (or set `COCOON_API_KEY`) whenever binding beyond loopback. Put TLS termination in front of the server with nginx, Envoy, or Caddy.

Done when `curl -s http://127.0.0.1:8080/health` returns JSON with HTTP 200 and a non-empty `numeric_profile_sha256`.

## 4. Verify endpoints and connect any coding agent

```bash
curl -sf http://127.0.0.1:8080/health | jq .

curl -sf http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4",
    "max_tokens": 64,
    "temperature": 0,
    "messages": [{"role": "user", "content": "Reply with exactly: OK"}]
  }' | jq .

curl -sf http://127.0.0.1:8080/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: local-cocoon" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "qwen4",
    "max_tokens": 64,
    "temperature": 0,
    "messages": [{"role": "user", "content": "Reply with exactly: OK"}]
  }' | jq .
```

Client configuration:

```bash
# OpenAI-compatible clients
export OPENAI_BASE_URL=http://127.0.0.1:8080/v1
export OPENAI_API_KEY=local-cocoon

# Anthropic Messages API clients
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_API_KEY=local-cocoon
```

## Build from source

```bash
# Unified Apache-2.0 build (single-user and multi-user batching, prompt cache, Model Factory BlockEngine, /metrics)
cargo build --release -p cocoon-serve

# Optional Linux InfiniBand / RoCE v2 RDMA transport (requires libibverbs headers)
cargo build --release -p cocoon-serve --features rdma
```

Done when `target/release/cocoon-serve` (or `target\release\cocoon-serve.exe` on Windows) exists and exits 0 on `--help`.
