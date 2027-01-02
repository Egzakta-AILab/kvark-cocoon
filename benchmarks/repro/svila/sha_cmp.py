#!/usr/bin/env python3
"""Compares stored per-position logit SHA-256 hashes between two `--eval-gen-logits-sha` JSONs.

Usage:
  python3 sha_cmp.py <reference.json> <other.json>
"""
from __future__ import annotations

import json
import sys


def load_hashes(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    item0 = (doc.get("items") or doc.get("results"))[0]
    return list(item0.get("pos_logits_sha256") or item0.get("position_logits_sha256") or [item0["logits_sha256"]])


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    a, b = load_hashes(sys.argv[1]), load_hashes(sys.argv[2])
    same = sum(x == y for x, y in zip(a, b))
    total = max(len(a), len(b))
    print(f"{same}/{total} positions identical")
    return 0 if same == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
