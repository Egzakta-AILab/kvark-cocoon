#!/usr/bin/env python3
"""Fail-closed CI Zero-Regression Freeze Gate.

Verifies that every frozen baseline PTX kernel file (`crates/cocoon-nv/src/ptx_*.rs`)
and frozen Lean 4 proof file (`proofs/*.lean`) listed in
`scripts/frozen_baseline_hashes.json` still exists and matches its exact LF-normalized
SHA-256 digest.

New B6+ PTX modules (`ptx_blocks_b6_*.rs`) and new Lean 4 proofs may be added freely,
but frozen L0 / B1-B5 baselines cannot be mutated or deleted without an explicit
manifest refresh (`--generate`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO / "scripts" / "frozen_baseline_hashes.json"


def lf_sha256(path: pathlib.Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def is_b6_or_newer(name: str) -> bool:
    return (
        name.startswith("ptx_blocks_b6")
        or name.startswith("frontier_b6_")
        or name.startswith("block_engine_b6")
    )


def collect_baseline_files(repo: pathlib.Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    ptx_dir = repo / "crates" / "cocoon-nv" / "src"
    if ptx_dir.is_dir():
        for p in sorted(ptx_dir.glob("ptx_*.rs")):
            if is_b6_or_newer(p.name):
                continue
            rel = p.relative_to(repo).as_posix()
            entries[rel] = lf_sha256(p)
    proofs_dir = repo / "proofs"
    if proofs_dir.is_dir():
        for p in sorted(proofs_dir.glob("*.lean")):
            if is_b6_or_newer(p.name):
                continue
            rel = p.relative_to(repo).as_posix()
            entries[rel] = lf_sha256(p)
    return entries


def verify_manifest(repo: pathlib.Path, manifest_path: pathlib.Path) -> tuple[bool, list[str], int]:
    if not manifest_path.is_file():
        return False, [f"frozen baseline manifest not found: {manifest_path}"], 0
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = doc.get("files")
    if not isinstance(files, dict) or not files:
        return False, [f"invalid or empty 'files' map in {manifest_path}"], 0
    public_redacted = doc.get("public_redacted_files")
    if not isinstance(public_redacted, dict):
        public_redacted = {}

    errors: list[str] = []
    for rel, expected in sorted(files.items()):
        target = repo / rel
        if not target.is_file():
            errors.append(f"MISSING frozen baseline file: {rel}")
            continue
        actual = lf_sha256(target)
        alt = public_redacted.get(rel)
        if actual != expected and (alt is None or actual != alt):
            errors.append(
                f"MUTATED frozen baseline file: {rel} "
                f"(expected {expected[:16]}..., got {actual[:16]}...)"
            )
    return (len(errors) == 0), errors, len(files)


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify frozen L0/B1-B5 PTX & Lean 4 baseline hashes.")
    ap.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--generate", action="store_true", help="Write/refresh the frozen manifest from current tree.")
    args = ap.parse_args()

    if args.generate:
        files = collect_baseline_files(REPO)
        ptx_cnt = sum(1 for k in files if k.startswith("crates/cocoon-nv/src/"))
        lean_cnt = sum(1 for k in files if k.startswith("proofs/"))
        doc = {
            "schema": "frozen-baseline-hashes/1",
            "policy": "Zero mutations permitted to frozen L0 and B1-B5 PTX modules and baseline Lean 4 proofs.",
            "counts": {"ptx_files": ptx_cnt, "lean_proofs": lean_cnt, "total": len(files)},
            "files": files,
        }
        args.manifest.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[FREEZE-GATE] generated {args.manifest.name}: {ptx_cnt} PTX + {lean_cnt} Lean 4 = {len(files)} files")
        return 0

    ok, errors, total = verify_manifest(REPO, args.manifest)
    if not ok:
        print(f"[FREEZE-GATE FAIL] {len(errors)} violation(s) across {total} frozen baseline files:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print(f"[FREEZE-GATE PASS] {total}/{total} frozen L0/B1-B5 PTX and Lean 4 baseline files intact (0 mutations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
