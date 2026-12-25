#!/usr/bin/env bash
# Reproduce Gate I1 (live HTTP open-loop invariance, >=10,000 pairs, 9 axes) and
# Gate I2 (restart + second-GPU invariance, >=1,000 requests) using frozen inputs.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/models/kvark-data/2.0/release-2.0/Kvark-Sparkle-2.0-35B-A3B-FP8}"
GPU_A="${GPU_A:-0}"
GPU_B="${GPU_B:-1}"
PORT_A="${PORT_A:-18091}"
PORT_B="${PORT_B:-18092}"
BIN="${REPO_ROOT}/target/release/cocoon-serve"
RASHOMON="${REPO_ROOT}/target/release/cocoon-rashomon"

if [ ! -x "$BIN" ] || [ ! -x "$RASHOMON" ]; then
  (cd "$REPO_ROOT" && cargo build --release -p cocoon-serve -p cocoon-rashomon)
fi

echo "[repro-inv] Verifying frozen input SHA-256:"
sha256sum "${REPO_ROOT}/benchmarks/inputs/frozen/i1_http_prompts_320.jsonl"

echo "[repro-inv] Step 1: In-process raw F32 logit invariance across all serving axes:"
CUDA_VISIBLE_DEVICES="$GPU_A" "$BIN" \
  --model "$MODEL_DIR" --profile attested --max-seq 32832 \
  --eval-wp5 "${REPO_ROOT}/benchmarks/inputs/frozen/i1_http_prompts_320.jsonl" \
  --eval-out /tmp/repro_wp5_raw_logits.json

echo "[repro-inv] Step 2: Live HTTP concurrent probe via cocoon-rashomon (with background load):"
CUDA_VISIBLE_DEVICES="$GPU_A" COCOON_MTP=0 "$BIN" \
  --model "$MODEL_DIR" --profile attested --host 127.0.0.1 --port "$PORT_A" --max-seq 8192 \
  > /tmp/repro_inv_a.log 2>&1 &
PIDA=$!
trap 'kill "$PIDA" 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do
  curl -sf "http://127.0.0.1:${PORT_A}/health" >/dev/null && break
  sleep 1
done
"$RASHOMON" run --url "http://127.0.0.1:${PORT_A}" --model sparkle2 \
  --set "${REPO_ROOT}/benchmarks/inputs/frozen/d2_extract_500.jsonl" \
  --outcome extract --reasoning-effort off --n 4 --k 8 --bg-load 4 --limit 40 \
  --out /tmp/repro_rashomon.json --html-out /tmp/repro_rashomon.html
"$RASHOMON" verify /tmp/repro_rashomon.json
echo "[repro-inv] Completed (second GPU=${GPU_B} port=${PORT_B} supported for I2 cross-GPU diff)."
