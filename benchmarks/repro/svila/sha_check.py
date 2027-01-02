#!/usr/bin/env python3
"""Compares SHA-256 of raw f32 logits at every generated position between two or more builds.

Usage:
  SVILA_MODEL_DIR=/path/to/model python3 sha_check.py \\
    <tag> <kinds> <lens> <max_new> name=exe[,ENV=VAL...] [name=exe[,ENV=VAL...] ...]

The first build is the reference.

Optional env vars:
  SVILA_MODEL_DIR / HIVE_MODEL_DIR  Path to model checkpoint (required)
  SVILA_PROMPTS_DIR                 Prompt directory (default: <script_dir>/prompts)
  SVILA_RESULTS_DIR                 Results directory (default: <script_dir>/results)
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import time


def main() -> int:
    if len(sys.argv) < 6:
        print(__doc__, file=sys.stderr)
        return 2
    model = os.environ.get("SVILA_MODEL_DIR") or os.environ.get("HIVE_MODEL_DIR")
    if not model:
        print("ERROR: set SVILA_MODEL_DIR or HIVE_MODEL_DIR to the local model directory.", file=sys.stderr)
        return 2

    here = pathlib.Path(__file__).resolve().parent
    prompts_dir = pathlib.Path(os.environ.get("SVILA_PROMPTS_DIR") or (here / "prompts"))
    results_root = pathlib.Path(os.environ.get("SVILA_RESULTS_DIR") or (here / "results"))

    tag = sys.argv[1]
    kinds = sys.argv[2].split(",")
    lens = [int(x) for x in sys.argv[3].split(",")]
    max_new = sys.argv[4]
    res = results_root / tag
    res.mkdir(parents=True, exist_ok=True)

    for seq_len in lens:
        for kind in kinds:
            ref = None
            for spec in sys.argv[5:]:
                head, *envs = spec.split(",")
                name, exe = head.split("=", 1)
                env = dict(os.environ, COCOON_ALLOW_UNATTESTED_DEV="1")
                for item in envs:
                    k, v = item.split("=", 1)
                    env[k] = v
                out = res / f"{kind}_{seq_len}_{name}.json"
                log = res / f"{kind}_{seq_len}_{name}.log"
                t0 = time.time()
                with open(log, "w", encoding="utf-8") as f:
                    rc = subprocess.run(
                        [
                            exe,
                            "--model", model,
                            "--profile", "attested",
                            "--ram-slots", "10240",
                            "--max-seq", str(seq_len + 1024),
                            "--no-ledger",
                            "--eval-gen-logits-sha", str(prompts_dir / f"{kind}_{seq_len}.jsonl"),
                            "--eval-out", str(out),
                            "--max-tokens", max_new,
                            "--eval-trajectory-batch", "1",
                        ],
                        env=env,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                    ).returncode
                if rc or not out.exists():
                    err_tail = log.read_text(encoding="utf-8", errors="replace")[-300:]
                    print(json.dumps({"kind": kind, "L": seq_len, "build": name, "rc": rc, "err": err_tail}), flush=True)
                    continue
                doc = json.loads(out.read_text(encoding="utf-8"))
                item0 = (doc.get("items") or doc.get("results"))[0]
                hashes = item0.get("pos_logits_sha256") or item0.get("position_logits_sha256") or [item0["logits_sha256"]]
                row: dict[str, object] = {
                    "kind": kind,
                    "L": seq_len,
                    "build": name,
                    "positions": len(hashes),
                    "sha": item0["logits_sha256"][:16],
                    "wall_s": round(time.time() - t0, 1),
                }
                if ref is None:
                    ref = hashes
                else:
                    same = sum(a == b for a, b in zip(ref, hashes))
                    row["identical_positions"] = f"{same}/{max(len(ref), len(hashes))}"
                print(json.dumps(row), flush=True)
                with open(res / "rows.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
