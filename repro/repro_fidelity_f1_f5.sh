#!/usr/bin/env bash
# Reproduce Fidelity Gates F1–F5 against frozen inputs in benchmarks/inputs/manifest.json.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/models/kvark-data/2.0/release-2.0/Kvark-Sparkle-2.0-35B-A3B-FP8}"
GPU_ID="${GPU_ID:-0}"
BIN="${REPO_ROOT}/target/release/cocoon-serve"

if [ ! -x "$BIN" ]; then
  (cd "$REPO_ROOT" && cargo build --release -p cocoon-serve)
fi

echo "[repro-fid] Checking frozen input manifest SHA-256 digests:"
cat "${REPO_ROOT}/benchmarks/inputs/manifest.json"

echo "[repro-fid] Running F2 (1,000 held-out natural-language prompts) raw logits:"
CUDA_VISIBLE_DEVICES="$GPU_ID" COCOON_MTP=0 "$BIN" \
  --model "$MODEL_DIR" --profile attested --max-seq 4096 \
  --eval-logits "${REPO_ROOT}/benchmarks/inputs/frozen/f2_heldout_1000.jsonl" \
  --eval-out /tmp/repro_f2_logits1000.f32

echo "[repro-fid] To reproduce F3 (8K/32K/128K real docs) and F4 (200 needles each + 1M smoke):"
echo "  python3 benchmarks/inputs/build_real_docs_f3.py --tokenizer ${MODEL_DIR} --out-dir /tmp/f3_real_docs"
echo "  python3 benchmarks/inputs/build_needles_f4.py --tokenizer ${MODEL_DIR} --f3-dir /tmp/f3_real_docs --out-dir /tmp/f4_needles --include-1m"
echo "  CUDA_VISIBLE_DEVICES=${GPU_ID} ${BIN} --model ${MODEL_DIR} --profile attested --max-seq 32832 --eval-logits /tmp/f3_real_docs/f3_real_docs_32768.jsonl --eval-all-positions --eval-out /tmp/repro_f3_32k.json"
