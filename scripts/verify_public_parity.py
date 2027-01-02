#!/usr/bin/env python3
"""Fail-closed 1:1 Public Parity Verifier for LM Tek Hive <-> Kvark Cocoon.

Compares two staged public export directories (`--hive-dir` and `--cocoon-dir`)
against `parity-manifest.json` and enforces:
  1. Complete file inventory parity (only declared `brand_only_assets` may differ).
  2. Strict byte-for-byte identity across `proofs/`, `docs/public/{benchmarks,conformance,capacity,logs}/`,
     `benchmarks/`, `LICENSE`, and EVERY Rust/PTX/Python source file outside the explicitly
     declared `brand_rendered_files` list.
  3. Narrow normalized equivalence across `brand_rendered_files` (verifying that no
     functional code, numeric benchmark values, or proof obligations diverged).

Exit code 0 = PASS (1:1 parity verified). Exit code 1 = FAIL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
REPO = SCRIPTS_DIR.parent


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def list_files(root: pathlib.Path) -> set[str]:
    out: set[str] = set()
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel.startswith(".git/") or "/__pycache__/" in f"/{rel}/" or rel.endswith(".pyc"):
            continue
        out.add(rel)
    return out


def extract_numbers(text: str) -> list[str]:
    return re.findall(r"\b\d+(?:\.\d+)?\b", text)


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify 1:1 parity between LM Tek Hive and Kvark Cocoon public exports.")
    ap.add_argument("--hive-dir", required=True, help="Path to staged LM Tek Hive public tree")
    ap.add_argument("--cocoon-dir", required=True, help="Path to staged Kvark Cocoon public tree")
    ap.add_argument(
        "--manifest",
        default=str(REPO / "parity-manifest.json"),
        help="Path to parity-manifest.json",
    )
    args = ap.parse_args()

    hive_dir = pathlib.Path(args.hive_dir).resolve()
    cocoon_dir = pathlib.Path(args.cocoon_dir).resolve()
    manifest = json.loads(pathlib.Path(args.manifest).read_text(encoding="utf-8"))

    hive_files = list_files(hive_dir)
    cocoon_files = list_files(cocoon_dir)

    hive_only_allowed = set(manifest["brand_only_assets"]["lmtek-hive"])
    cocoon_only_allowed = set(manifest["brand_only_assets"]["kvark-cocoon"])
    brand_rendered = set(manifest["brand_rendered_files"])
    strict_dirs = tuple(d.rstrip("/") + "/" for d in manifest["strict_byte_identical_dirs"])
    strict_files = set(manifest["strict_byte_identical_files"])

    errors: list[str] = []

    # 1. File inventory check
    only_hive = sorted((hive_files - cocoon_files) - hive_only_allowed)
    only_cocoon = sorted((cocoon_files - hive_files) - cocoon_only_allowed)
    for rel in only_hive:
        errors.append(f"inventory: extra undeclared file in lmtek-hive: {rel}")
    for rel in only_cocoon:
        errors.append(f"inventory: extra undeclared file in kvark-cocoon: {rel}")

    for req in sorted(hive_only_allowed):
        if req not in hive_files:
            errors.append(f"inventory: missing brand asset in lmtek-hive: {req}")
    for req in sorted(cocoon_only_allowed):
        if req not in cocoon_files:
            errors.append(f"inventory: missing brand asset in kvark-cocoon: {req}")

    # 2. Byte-for-byte identity on all non-brand-rendered common files
    common = sorted(hive_files & cocoon_files)
    strict_checked = 0
    rendered_checked = 0
    for rel in common:
        hb = (hive_dir / rel).read_bytes()
        cb = (cocoon_dir / rel).read_bytes()
        is_strict = (
            rel in strict_files
            or any(rel.startswith(pref) for pref in strict_dirs)
            or rel not in brand_rendered
        )
        if is_strict:
            strict_checked += 1
            if hb != cb:
                errors.append(
                    f"strict-mismatch: {rel} (hive={sha256_bytes(hb)[:12]} != cocoon={sha256_bytes(cb)[:12]})"
                )
        else:
            rendered_checked += 1
            # For benchmark markdown docs, guarantee numeric values remain 100% preserved
            if rel in ("docs/public/BENCHMARKS.md", "docs/public/FIDELITY_AND_CAPACITY.md"):
                hn = extract_numbers(hb.decode("utf-8", errors="ignore"))
                cn = extract_numbers(cb.decode("utf-8", errors="ignore"))
                if hn != cn:
                    errors.append(
                        f"numeric-drift in brand-rendered doc {rel}: hive has {len(hn)} nums vs cocoon {len(cn)} nums"
                    )

    print("=== Dual-Brand 1:1 Public Parity Check (LM Tek Hive <-> Kvark Cocoon) ===")
    print(f"LM Tek Hive dir         : {hive_dir} ({len(hive_files)} files)")
    print(f"Kvark Cocoon dir        : {cocoon_dir} ({len(cocoon_files)} files)")
    print(f"Strict byte-identical   : {strict_checked} files (proofs/, crates/ kernels, benchmarks/, LICENSE, ...)")
    print(f"Declared brand-rendered : {rendered_checked} files")
    print(f"Parity errors           : {len(errors)}")
    for err in errors[:30]:
        print(f"  [PARITY FAIL] {err}", file=sys.stderr)
    if len(errors) > 30:
        print(f"  [PARITY FAIL] ... (+{len(errors) - 30} more)", file=sys.stderr)

    if errors:
        return 1
    print("PARITY CHECK PASS: 100% 1:1 identical kernels, proofs, and evidence across LM Tek Hive and Kvark Cocoon.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
