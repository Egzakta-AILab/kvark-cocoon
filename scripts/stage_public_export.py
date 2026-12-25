#!/usr/bin/env python3
"""Cross-platform staging helper for the full Apache-2.0 0.9.0 public export.

Reuses `scripts/w5_hardening_and_export_audit.py` so deny lists and the
11-category C1 leak audit stay in a single source of truth.

What it does:
  1. Stages git-tracked Apache-2.0 public files (all 18 crates) into `--out-dir`
     via `w5_hardening_and_export_audit.stage_tracked_public_tree` (excludes
     `docs/internal/`, `docs/public/_superseded/`, `reports/`, old commercial
     license docs, and internal-only scripts).
  2. Unless `--tracked-only` is passed, copies root `LICENSE`, `NOTICE`,
     `KNOWN_ISSUES.md`, and `docs/public/assets/*.png` from the working tree
     when present (never copies `docs/internal/` or `reports/ENT_STATUS.md`).
  3. Runs the fail-closed 11-category leak + Apache-2.0 export invariant audit
     on `--out-dir`.

Never modifies the source repository, never commits, and never pushes.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import shutil
import sys

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
REPO = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

import w5_hardening_and_export_audit as w5  # noqa: E402

WORKING_TREE_ROOT_EXTRAS = (
    "LICENSE",
    "NOTICE",
    "KNOWN_ISSUES.md",
)

FORBIDDEN_STAGE_PATHS = (
    "docs/internal",
    "reports/ENT_STATUS.md",
    "reports",
    "LICENSE-ENTERPRISE.md",
    "PUBLIC_VS_ENTERPRISE.md",
)


def prepare_out_dir(out_dir: pathlib.Path, clean: bool) -> None:
    if out_dir.exists():
        if not out_dir.is_dir():
            raise SystemExit(f"ERROR: --out-dir exists and is not a directory: {out_dir}")
        if clean:
            for entry in list(out_dir.iterdir()):
                if entry.name == ".git":
                    continue
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
        elif any(e.name != ".git" for e in out_dir.iterdir()):
            raise SystemExit(
                f"ERROR: --out-dir is not empty: {out_dir} (pass --clean to refresh it, preserving .git)"
            )
    else:
        out_dir.mkdir(parents=True, exist_ok=True)


def copy_release_extras(out_dir: pathlib.Path) -> tuple[list[str], list[str]]:
    copied: list[str] = []
    missing: list[str] = []
    for rel in WORKING_TREE_ROOT_EXTRAS:
        src = REPO / rel
        if src.is_file():
            dst = out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(rel)
        else:
            missing.append(rel)

    assets_src = REPO / "docs/public/assets"
    if assets_src.is_dir():
        for png in sorted(assets_src.glob("*.png")):
            if png.is_file():
                rel = png.relative_to(REPO).as_posix()
                dst = out_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(png, dst)
                copied.append(rel)
    return copied, missing


def verify_apache_export_invariants(out_dir: pathlib.Path) -> list[str]:
    problems: list[str] = []
    for rel in FORBIDDEN_STAGE_PATHS:
        if (out_dir / rel).exists():
            problems.append(f"forbidden path present in export: {rel}")

    for req in ("LICENSE", "NOTICE"):
        if not (out_dir / req).is_file():
            problems.append(f"missing required license file: {req}")

    for req_dir in ("crates/cocoon-enterprise", "crates/cocoon-enterprise-ep"):
        if not (out_dir / req_dir).is_dir():
            problems.append(f"missing Apache-2.0 workspace crate: {req_dir}")

    for cargo_toml in sorted((out_dir / "crates").glob("*/Cargo.toml")):
        txt = cargo_toml.read_text(encoding="utf-8")
        if "LicenseRef-Kvark-Cocoon-Enterprise" in txt:
            rel = cargo_toml.relative_to(out_dir).as_posix()
            problems.append(f"{rel} still references LicenseRef-Kvark-Cocoon-Enterprise")

    return problems


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Stage a full Apache-2.0 0.9.0 public export tree and run the 11-category leak audit."
    )
    ap.add_argument("--out-dir", required=True, help="Target directory for the staged public export tree")
    ap.add_argument(
        "--clean",
        action="store_true",
        help="Remove existing contents of --out-dir (preserving .git) before staging",
    )
    ap.add_argument(
        "--tracked-only",
        action="store_true",
        help="Copy only git-tracked files (skip uncommitted working-tree LICENSE/KNOWN_ISSUES.md/assets PNGs)",
    )
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir).resolve()
    if out_dir == REPO or REPO in out_dir.parents:
        raise SystemExit(f"ERROR: refusing to stage inside source repository: {out_dir}")

    prepare_out_dir(out_dir, clean=args.clean)
    stripped = w5.stage_tracked_public_tree(out_dir)

    copied_extras: list[str] = []
    missing_extras: list[str] = []
    if not args.tracked_only:
        copied_extras, missing_extras = copy_release_extras(out_dir)

    invariant_problems = verify_apache_export_invariants(out_dir)
    scan = w5.audit_directory(out_dir)

    print("=== Kvark Cocoon 0.9.0 Public Export Stage (Apache-2.0) ===")
    print(f"Source repo         : {REPO}")
    print(f"Staged out-dir      : {out_dir}")
    print(f"Staged files        : {scan['exported_files']}")
    print(f"Stripped paths      : {', '.join(stripped) if stripped else '(none)'}")
    if not args.tracked_only:
        print(f"Release extras ok   : {', '.join(copied_extras) if copied_extras else '(none)'}")
        if missing_extras:
            print(f"Release extras miss : {', '.join(missing_extras)}")
    print(f"Apache-2.0 checks   : {'PASS' if not invariant_problems else 'FAIL'}")
    for prob in invariant_problems:
        print(f"  [INVARIANT] {prob}")
    print(f"Total content leaks : {scan['total_content_leaks']}")
    for cat in w5.C1_CATEGORIES:
        cnt = scan["category_counts"][cat]
        print(f"  {cat:28s}: {cnt}")
        for hit in scan["by_category"][cat][:3]:
            print(f"      - {hit}")

    if invariant_problems or scan["total_content_leaks"] > 0:
        print("STAGE AUDIT FAIL: resolve invariant or leak findings before publishing.", file=sys.stderr)
        return 1

    print("STAGE AUDIT PASS: 0 leaks across all 11 categories, full Apache-2.0 invariants OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
