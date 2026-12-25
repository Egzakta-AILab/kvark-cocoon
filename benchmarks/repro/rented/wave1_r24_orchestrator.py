#!/usr/bin/env python3
"""Pull completed Wave 1 baseline stage, deploy clean stripped cycle3-r24 binary,
capture COCOON_PROFILE_DETAIL=1 breakdown, run cycle3-r24 Qwen4 (+ Qwen3.8 on 3090),
and pull all new evidence cleanly to scratch/rented_evidence.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

KEY = str(pathlib.Path.home() / ".ssh" / "cocoon_rented")
SCRATCH = pathlib.Path(os.environ.get("COCOON_SCRATCH_DIR", "./scratch"))
KIT = SCRATCH / "rented_kit"
BIN_R24 = SCRATCH / "cocoon-serve-r24-stripped"

sys.path.insert(0, str(KIT))
from pull_stage import pull_dir


def ssh_cmd(meta: dict) -> list[str]:
    return ["ssh", "-i", KEY, "-o", "BatchMode=yes", "-p", str(meta["ssh_port"]), f"root@{meta['ssh_host']}"]


def run_remote(meta: dict, script: str, timeout: int = 3600) -> None:
    p = subprocess.Popen(ssh_cmd(meta) + ["bash -s"], stdin=subprocess.PIPE)
    p.communicate(script.replace("\r\n", "\n").encode("utf-8"), timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"remote command failed rc={p.returncode}")


def upload_bytes(meta: dict, data: bytes, remote_path: str, chmod_x: bool = False) -> None:
    cmd = f"cat > {remote_path}" + (f" && chmod +x {remote_path}" if chmod_x else "")
    subprocess.run(ssh_cmd(meta) + [cmd], input=data, check=True, timeout=300)
    print(f"[UPLOADED] {len(data):,} bytes -> {meta.get('label', meta.get('instance_id'))}:{remote_path}", flush=True)


def run_profile_probe(meta: dict, out_remote: str) -> None:
    sh = f"""
set -euo pipefail
pkill -9 -x infer-bin 2>/dev/null || true
pkill -9 -x llama-server 2>/dev/null || true
pkill -9 -x flyx 2>/dev/null || true
sleep 2
CUDA_VISIBLE_DEVICES=0 COCOON_PROFILE=decode COCOON_QWEN4_MTP=0 \
  /tmp/work/infer-bin --model /tmp/models/qwen4-35b-a3b-nvfp4 --profile attested \
  --max-batch 8 --max-seq 4096 --host 127.0.0.1 --port 18198 --no-ledger \
  > {out_remote} 2>&1 &
PID=$!
trap 'kill -9 $PID 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do
  if curl -sf http://127.0.0.1:18198/health >/dev/null; then break; fi
  if ! kill -0 $PID 2>/dev/null; then cat {out_remote}; exit 1; fi
  sleep 1
done
curl -sf http://127.0.0.1:18198/health
echo ""
curl -sf http://127.0.0.1:18198/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{{"model":"qwen4","messages":[{{"role":"user","content":"Write a short 30-word explanation of TCP congestion control."}}],"temperature":0.0,"max_tokens":48,"chat_template_kwargs":{{"enable_thinking":false}}}}' >/dev/null
curl -sf http://127.0.0.1:18198/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{{"model":"qwen4","messages":[{{"role":"user","content":"Write a Python function to compute Fibonacci numbers iteratively."}}],"temperature":0.0,"max_tokens":64,"chat_template_kwargs":{{"enable_thinking":false}}}}' >/dev/null
kill $PID 2>/dev/null || true
wait $PID 2>/dev/null || true
sleep 2
echo "=== PROFILE LOG TAIL ==="
tail -n 35 {out_remote}
"""
    run_remote(meta, sh, timeout=300)


def main() -> int:
    card = sys.argv[1]  # "4090" or "3090"
    meta_name = f"meta_{card}.json"
    meta = json.loads((KIT / meta_name).read_text(encoding="utf-8"))
    if not BIN_R24.is_file():
        raise FileNotFoundError(BIN_R24)

    if card == "4090":
        # 1. Pull completed Stage 2 (Qwen3.8 r23) + root metadata/manifests
        pull_dir(meta_name, "/tmp/out", "wave1_4090")
        # 2. Deploy cycle3-r24 binary + run profile probe
        upload_bytes(meta, BIN_R24.read_bytes(), "/tmp/work/infer-bin", chmod_x=True)
        run_profile_probe(meta, "/tmp/out/qwen4_r24_profile.log")
        # 3. Backup old r19 qwen4 results and run clean cycle3-r24 Qwen4 (placement + 5-round H2H + D3 drift)
        run_remote(
            meta,
            """
set -euo pipefail
rm -rf /tmp/out/qwen4_r19_bak
mv /tmp/out/qwen4 /tmp/out/qwen4_r19_bak
mkdir -p /tmp/out/qwen4
exec python3 /tmp/work/run_wave1_qwen4.py
""",
            timeout=3600,
        )
        # 4. Pull fresh cycle3-r24 Qwen4 results + root manifests/d2
        pull_dir(meta_name, "/tmp/out/qwen4", "wave1_4090_r24/qwen4")
        pull_dir(meta_name, "/tmp/out", "wave1_4090_r24_root")
        print("[4090 R24 COMPLETE] Ready for local verification, remote wipe & destroy!", flush=True)
    elif card == "3090":
        # 1. Pull completed Stage 1 (Qwen4 r22) + root metadata/manifests
        pull_dir(meta_name, "/tmp/out", "wave1_3090")
        # 2. Deploy cycle3-r24 binary + updated run_wave1_qwen38.py (max_tokens=512)
        upload_bytes(meta, BIN_R24.read_bytes(), "/tmp/work/infer-bin", chmod_x=True)
        upload_bytes(meta, (KIT / "run_wave1_qwen38.py").read_bytes().replace(b"\r\n", b"\n"), "/tmp/work/run_wave1_qwen38.py")
        run_profile_probe(meta, "/tmp/out/qwen4_r24_profile.log")
        # 3. Run Stage 2 (Qwen3.8-27B 4-bit, cycle3-r24)
        run_remote(meta, "set -euo pipefail\nrm -rf /tmp/out/qwen38\nexec python3 /tmp/work/run_wave1_qwen38.py\n", timeout=3600)
        pull_dir(meta_name, "/tmp/out/qwen38", "wave1_3090/qwen38")
        # 4. Backup old r22 qwen4 results and run clean cycle3-r24 Qwen4 (proves 0/2560 placement invariance + SM80 HMMA + compact MoE!)
        run_remote(
            meta,
            """
set -euo pipefail
rm -rf /tmp/out/qwen4_r22_bak
mv /tmp/out/qwen4 /tmp/out/qwen4_r22_bak
mkdir -p /tmp/out/qwen4
exec python3 /tmp/work/run_wave1_qwen4.py
""",
            timeout=3600,
        )
        pull_dir(meta_name, "/tmp/out/qwen4", "wave1_3090_r24/qwen4")
        pull_dir(meta_name, "/tmp/out", "wave1_3090_r24_root")
        print("[3090 R24 + STAGE2 COMPLETE] Ready for local verification, remote wipe & destroy!", flush=True)
    else:
        raise ValueError(f"Unknown card: {card}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
