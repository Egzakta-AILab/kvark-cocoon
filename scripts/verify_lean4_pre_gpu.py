#!/usr/bin/env python3
"""Fail-closed Pre-GPU Lean 4 formal verification gate.

Runs Lean 4 over every `.lean` file in `proofs/` (or specified paths) and verifies:
  1. Zero `sorry`, `admit`, or custom `axiom` declarations outside comments.
  2. `lean` exits with return code 0 and zero errors/warnings.

Exit code 0 = PASS (cleared for pre-silicon ptxas / GPU execution).
Exit code 1 = FAIL (blocked; fix Lean 4 proofs before touching GPU hardware).
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
PROOFS_DIR = REPO / "proofs"

FORBIDDEN_RE = re.compile(r"\b(sorry|admit)\b|^\s*axiom\b", re.MULTILINE)


def find_lean_binary() -> str:
    env_bin = os.environ.get("LEAN_BIN")
    if env_bin and pathlib.Path(env_bin).is_file():
        return env_bin
    on_path = shutil.which("lean")
    if on_path:
        return on_path
    home = pathlib.Path.home()
    elan_bins = sorted(
        list((home / ".elan" / "toolchains").glob("*/bin/lean.exe"))
        + list((home / ".elan" / "toolchains").glob("*/bin/lean")),
        reverse=True,
    )
    if elan_bins:
        return str(elan_bins[0])
    raise FileNotFoundError(
        "Lean 4 binary not found on PATH or under ~/.elan/toolchains/*/bin/. "
        "Install Lean 4 (elan) or set LEAN_BIN."
    )


def strip_lean_comments(src: str) -> str:
    out: list[str] = []
    i = 0
    n = len(src)
    depth = 0
    while i < n:
        if depth == 0 and src[i : i + 2] == "--":
            j = src.find("\n", i)
            if j == -1:
                break
            out.append("\n")
            i = j + 1
            continue
        if src[i : i + 2] == "/-":
            depth += 1
            i += 2
            continue
        if depth > 0 and src[i : i + 2] == "-/":
            depth -= 1
            i += 2
            continue
        if depth == 0:
            out.append(src[i])
        elif src[i] == "\n":
            out.append("\n")
        i += 1
    return "".join(out)


def check_file(lean_bin: str, path: pathlib.Path) -> tuple[bool, str]:
    raw = path.read_text(encoding="utf-8")
    code_only = strip_lean_comments(raw)
    bad = FORBIDDEN_RE.findall(code_only)
    if bad:
        return False, f"forbidden token(s) outside comments: {sorted(set(bad))}"
    proc = subprocess.run(
        [lean_bin, str(path)],
        capture_output=True,
        text=True,
        cwd=str(REPO),
    )
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    if proc.returncode != 0:
        return False, f"lean rc={proc.returncode}:\n{combined}"
    if combined:
        return False, f"lean emitted warnings/output (must be completely clean):\n{combined}"
    return True, "0 errors, 0 warnings, 0 sorry"


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify all Lean 4 proofs before GPU tests.")
    ap.add_argument("files", nargs="*", help="Optional specific .lean files (default: all proofs/*.lean)")
    args = ap.parse_args()

    try:
        lean_bin = find_lean_binary()
    except FileNotFoundError as exc:
        print(f"[LEAN4-GATE FAIL] {exc}", file=sys.stderr)
        return 1

    ver = subprocess.run([lean_bin, "--version"], capture_output=True, text=True).stdout.strip()
    targets = [pathlib.Path(f) for f in args.files] if args.files else sorted(PROOFS_DIR.glob("*.lean"))
    if not targets:
        print(f"[LEAN4-GATE FAIL] No .lean proof files found under {PROOFS_DIR}", file=sys.stderr)
        return 1

    print(f"[LEAN4-GATE] toolchain={ver} | files={len(targets)}", flush=True)
    failed = 0
    for p in targets:
        rp = p if p.is_absolute() else (REPO / p)
        if not rp.is_file():
            print(f"  FAIL  {p}: file not found", file=sys.stderr)
            failed += 1
            continue
        ok, msg = check_file(lean_bin, rp)
        rel = rp.relative_to(REPO).as_posix() if rp.is_relative_to(REPO) else str(rp)
        if ok:
            print(f"  PASS  {rel} ({msg})", flush=True)
        else:
            print(f"  FAIL  {rel}: {msg}", file=sys.stderr)
            failed += 1

    if failed:
        print(f"[LEAN4-GATE FAIL] {failed}/{len(targets)} proof file(s) failed — DO NOT RUN GPU TESTS.", file=sys.stderr)
        return 1
    print(f"[LEAN4-GATE PASS] {len(targets)}/{len(targets)} proof files verified cleanly — cleared for GPU.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
