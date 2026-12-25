#!/usr/bin/env bash
# Reproduce Track D4 footprint, cold start, host RSS, and idle VRAM measurements.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/models/kvark-data/2.0/release-2.0/Kvark-Sparkle-2.0-35B-A3B-FP8}"
GPU_ID="${GPU_ID:-0}"
PORT="${PORT:-18095}"
BIN="${REPO_ROOT}/target/release/cocoon-serve"

if [ ! -x "$BIN" ]; then
  (cd "$REPO_ROOT" && cargo build --release -p cocoon-serve)
fi

echo "[repro-d4] Binary size & dynamic library links:"
ls -lh "$BIN"
ldd "$BIN" || true
echo "[repro-d4] Third-party Rust crates in Cargo.lock:"
grep -c '^name = ' "${REPO_ROOT}/Cargo.lock" || true

T0=$(date +%s.%N)
CUDA_VISIBLE_DEVICES="$GPU_ID" COCOON_MTP=0 "$BIN" \
  --model "$MODEL_DIR" --profile attested --host 127.0.0.1 --port "$PORT" --max-seq 4096 \
  > /tmp/repro_d4.log 2>&1 &
PID=$!
trap 'kill "$PID" 2>/dev/null || true' EXIT

for _ in $(seq 1 120); do
  curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null && break
  sleep 0.2
done
T_HEALTH=$(date +%s.%N)
curl -sf "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"sparkle2","messages":[{"role":"user","content":"Hi"}],"temperature":0.0,"max_tokens":4}' \
  >/dev/null
T_FIRST=$(date +%s.%N)
RSS_KB=$(awk '/^VmRSS:/ {print $2}' "/proc/${PID}/status" 2>/dev/null || echo 0)
VRAM_MIB=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.used --format=csv,noheader,nounits)

python3 - "$T0" "$T_HEALTH" "$T_FIRST" "$RSS_KB" "$VRAM_MIB" << 'PY'
import sys
t0, th, tf, rss, vram = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
print(f"[repro-d4] cold_start_to_health_s={th-t0:.2f}s cold_start_to_first_token_s={tf-t0:.2f}s host_rss_mib={rss/1024:.1f} idle_gpu_vram_mib={vram}")
PY
