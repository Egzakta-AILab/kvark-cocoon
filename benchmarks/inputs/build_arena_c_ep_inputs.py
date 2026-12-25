#!/usr/bin/env python3
"""Deterministic generator for the frozen Arena C multi-GPU EP invariance input set (Rule A7).

Derives 256 distinct prompts from `benchmarks/inputs/frozen/i1_http_prompts_320.jsonl` and attaches
3 deterministic `teacher_tokens` per prompt so each GPU count (`EP=1, 2, 4`) evaluates 1 prefill +
3 teacher-forced decode steps = 1,024 raw F32 logit vectors per GPU count (2,048 vector pairs across
EP=2 vs EP=1 and EP=4 vs EP=1).
"""
from __future__ import annotations

import hashlib
import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
SRC = REPO / "benchmarks/inputs/frozen/i1_http_prompts_320.jsonl"
OUT = REPO / "benchmarks/inputs/frozen/arena_c_ep_256.jsonl"


def main() -> int:
    rows = [json.loads(ln) for ln in SRC.read_text(encoding="utf-8").splitlines() if ln.strip()][:256]
    out_lines: list[str] = []
    for idx, row in enumerate(rows):
        # 3 deterministic ASCII-safe vocabulary token IDs per prompt (valid across all Cocoon tokenizers >= 128K)
        t0 = 1000 + ((idx * 97 + 13) % 30000)
        t1 = 1000 + ((idx * 131 + 41) % 30000)
        t2 = 1000 + ((idx * 173 + 79) % 30000)
        item = {
            "id": f"ep256_{idx:03d}",
            "source_id": row.get("id", f"i1_{idx:03d}"),
            "category": row.get("category", "mixed"),
            "messages": row["messages"],
            "teacher_tokens": [t0, t1, t2],
        }
        out_lines.append(json.dumps(item, ensure_ascii=False))
    data = ("\n".join(out_lines) + "\n").encode("utf-8")
    OUT.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    print(f"Wrote {OUT} ({len(out_lines)} prompts x 4 steps = {len(out_lines)*4} vectors/config) sha256={sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
