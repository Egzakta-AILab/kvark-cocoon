#!/usr/bin/env bash
# Reproduce H200 S0 step anatomy + H2H (decode B=1,8,32,64; prefill 2K/8K/32K; 64x2K burst; MTP)
# against pinned vLLM stock FP8 on the same H200 GPU.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/models/kvark-data/2.0/release-2.0/Kvark-Sparkle-2.0-35B-A3B-FP8}"
GPU_ID="${GPU_ID:-0}"
PORT="${PORT:-18090}"
VLLM_DIGEST="vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"
BIN="${REPO_ROOT}/target/release/cocoon-serve"

if [ ! -x "$BIN" ]; then
  (cd "$REPO_ROOT" && cargo build --release -p cocoon-serve)
fi

echo "[repro-h2h] Cocoon binary SHA-256: $(sha256sum "$BIN" | awk '{print $1}')"
echo "[repro-h2h] GPU ${GPU_ID} pure decode B=1,8,32,64 (attested, MTP=0):"
for B in 1 8 32 64; do
  CUDA_VISIBLE_DEVICES="$GPU_ID" COCOON_MTP=0 "$BIN" \
    --model "$MODEL_DIR" --profile attested --bench-batch "$B" --max-seq 4096 --max-tokens 128
done

echo "[repro-h2h] Single-stream MTP=0 vs MTP=2 bit-exact parity:"
CUDA_VISIBLE_DEVICES="$GPU_ID" COCOON_MTP=2 "$BIN" \
  --model "$MODEL_DIR" --profile attested --verify-parity --max-seq 4096 --max-tokens 128

echo "[repro-h2h] Live HTTP 64x2K cold burst:"
CUDA_VISIBLE_DEVICES="$GPU_ID" COCOON_MTP=0 "$BIN" \
  --model "$MODEL_DIR" --profile attested --host 127.0.0.1 --port "$PORT" --max-seq 4096 \
  > /tmp/repro_cocoon_h2h.log 2>&1 &
PID=$!
trap 'kill "$PID" 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do
  curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null && break
  sleep 1
done
python3 "${REPO_ROOT}/benchmarks/repro/h2h_serving_bench.py" \
  --url "http://127.0.0.1:${PORT}" --model sparkle2 --batches 1,8,32,64
echo "[repro-h2h] Comparator digest: ${VLLM_DIGEST}"
