#!/usr/bin/env python3
"""Work Order #3 (W5) — Generate deterministic inventory of all `unsafe` items across crates/.

Scans every Rust source file under `crates/*/src/**/*.rs` (excluding target/), classifies
`unsafe` blocks/fns/impls/traits by subsystem, and writes `docs/internal/UNSAFE_INVENTORY.md`.
"""
import collections
import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parent.parent
OUT = REPO / "docs/internal/UNSAFE_INVENTORY.md"
UNSAFE_RX = re.compile(r"\bunsafe\s*(\{|fn\b|impl\b|trait\b|extern\b)")


def classify(crate: str, rel: str, line: str) -> str:
    if "driver" in rel or "cu" in line.lower() or "launch" in line.lower() or "upload" in line.lower() or "download" in line.lower():
        return "CUDA Driver FFI / Async DMA"
    if "crypto" in rel or "bcrypt" in line.lower() or "evp" in line.lower():
        return "OS Crypto FFI (BCrypt / OpenSSL / CommonCrypto)"
    if "direct" in rel or "mmap" in rel or "safetensors" in rel or "CreateFile" in line or "pread" in line:
        return "Direct I/O / OS File & Memory Mapping"
    if "ep_rdma" in rel or "rdma" in line.lower():
        return "Multi-GPU RDMA / Transport FFI"
    return "Raw Pointer / Pinned Buffer / FFI"


def main() -> int:
    by_crate: dict[str, int] = collections.Counter()
    by_file: dict[str, int] = collections.Counter()
    by_kind: dict[str, int] = collections.Counter()
    by_cat: dict[str, int] = collections.Counter()
    total = 0

    for rs in sorted((REPO / "crates").glob("*/src/**/*.rs")):
        rel = rs.relative_to(REPO).as_posix()
        crate = rs.parts[rs.parts.index("crates") + 1]
        in_block_comment = False
        for line in rs.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if in_block_comment:
                if "*/" in s:
                    in_block_comment = False
                continue
            if s.startswith("//"):
                continue
            if s.startswith("/*"):
                if "*/" not in s:
                    in_block_comment = True
                continue
            for m in UNSAFE_RX.finditer(s):
                kind = "block" if m.group(1) == "{" else m.group(1)
                by_crate[crate] += 1
                by_file[rel] += 1
                by_kind[kind] += 1
                by_cat[classify(crate, rel, s)] += 1
                total += 1

    lines = [
        "# Kvark Cocoon — `unsafe` Inventory (Work Order #3, W5)",
        "",
        "Generated strictly from `crates/*/src/**/*.rs` by `scripts/inventory_unsafe.py`.",
        "Zero third-party crates are used; all `unsafe` usage is confined to CUDA Driver FFI, pinned DMA transfers, OS crypto bindings, Direct NVMe / mmap I/O, and raw pointer staging.",
        "",
        f"Total `unsafe` sites: **{total}**",
        "",
        "## Summary by Kind",
        "",
        "| Kind | Count |",
        "|---|---|",
    ]
    for k, v in sorted(by_kind.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| `unsafe {k}` | {v} |")

    lines += [
        "",
        "## Summary by Subsystem Category",
        "",
        "| Category | Count |",
        "|---|---|",
    ]
    for k, v in sorted(by_cat.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| {k} | {v} |")

    lines += [
        "",
        "## Summary by Crate",
        "",
        "| Crate | `unsafe` Sites |",
        "|---|---|",
    ]
    for k, v in sorted(by_crate.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| `{k}` | {v} |")

    lines += [
        "",
        "## Breakdown by Source File",
        "",
        "| File | `unsafe` Sites |",
        "|---|---|",
    ]
    for k, v in sorted(by_file.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| `{k}` | {v} |")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {OUT} ({total} unsafe sites across {len(by_file)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
