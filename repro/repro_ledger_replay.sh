#!/usr/bin/env bash
# Reproduce Tier 1 cocoon-record/3 cryptographic receipt -> strict offline audit
# (--pubkey + --anchor-series) -> cross-GPU replay -> GDPR Art. 17 crypto-shredding.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/models/kvark-data/2.0/release-2.0/Kvark-Sparkle-2.0-35B-A3B-FP8}"
GPU_A="${GPU_A:-0}"
GPU_B="${GPU_B:-1}"
PORT_A="${PORT_A:-18093}"
PORT_B="${PORT_B:-18094}"
WORK="/tmp/repro_ledger_replay_$$"
mkdir -p "${WORK}/ext" "${WORK}/ledger"
SERVE="${REPO_ROOT}/target/release/cocoon-serve"
VERIFY="${REPO_ROOT}/target/release/cocoon-verify"

if [ ! -x "$SERVE" ] || [ ! -x "$VERIFY" ]; then
  (cd "$REPO_ROOT" && cargo build --release -p cocoon-serve -p cocoon-verify)
fi

"$VERIFY" keygen --out-priv "${WORK}/ext/audit.priv" --out-pub "${WORK}/ext/audit.pub.pem"

CUDA_VISIBLE_DEVICES="$GPU_A" COCOON_MTP=0 "$SERVE" \
  --model "$MODEL_DIR" --profile attested --host 127.0.0.1 --port "$PORT_A" --max-seq 4096 \
  --record-dir "${WORK}/ledger" \
  --record-signing-key "${WORK}/ext/audit.priv" \
  --record-anchor-log "${WORK}/ext/anchors.jsonl" \
  > "${WORK}/srv_a.log" 2>&1 &
PIDA=$!

CUDA_VISIBLE_DEVICES="$GPU_B" COCOON_MTP=0 "$SERVE" \
  --model "$MODEL_DIR" --profile attested --host 127.0.0.1 --port "$PORT_B" --max-seq 4096 \
  > "${WORK}/srv_b.log" 2>&1 &
PIDB=$!
trap 'kill "$PIDA" "$PIDB" 2>/dev/null || true' EXIT

for P in "$PORT_A" "$PORT_B"; do
  for _ in $(seq 1 120); do
    curl -sf "http://127.0.0.1:${P}/health" >/dev/null && break
    sleep 1
  done
done

echo "[repro-ledger] Issuing audited request to GPU ${GPU_A}:"
curl -sf "http://127.0.0.1:${PORT_A}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "X-Cocoon-Subject: auditor-demo@example.eu" \
  -d '{"model":"sparkle2","messages":[{"role":"user","content":"Loan application 4471: reply with APPROVED or REJECTED."}],"temperature":0.0,"max_tokens":32,"seed":42,"logprobs":true}' \
  > "${WORK}/resp_a.json"

echo "[repro-ledger] Step 1: Strict offline audit (chain + ECDSA P-256 --pubkey + external --anchor-series):"
"$VERIFY" verify "${WORK}/ledger" \
  --pubkey "${WORK}/ext/audit.pub.pem" \
  --anchor-series "${WORK}/ext/anchors.jsonl"

echo "[repro-ledger] Step 2: Cross-GPU replay on GPU ${GPU_B}:"
"$VERIFY" replay "${WORK}/ledger" --seq 0 \
  --endpoint "http://127.0.0.1:${PORT_B}" \
  --out "${WORK}/replay_proof.json" \
  --sign-key "${WORK}/ext/audit.priv"
"$VERIFY" evidence "${WORK}/replay_proof.json" --pubkey "${WORK}/ext/audit.pub.pem"

echo "[repro-ledger] Step 3: GDPR Art. 17 crypto-shred + verify chain stays intact:"
"$VERIFY" shred --keys-dir "${WORK}/ledger/keys" --subject "auditor-demo@example.eu"
"$VERIFY" verify "${WORK}/ledger" \
  --pubkey "${WORK}/ext/audit.pub.pem" \
  --anchor-series "${WORK}/ext/anchors.jsonl"
echo "[repro-ledger] ALL STEPS PASSED. Artifacts in ${WORK}"
