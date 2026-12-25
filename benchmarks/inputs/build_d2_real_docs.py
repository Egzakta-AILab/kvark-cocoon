#!/usr/bin/env python3
"""
Work Order #3 (W0.5 / D2 Real Documents): Deterministic 200-item real-document
extraction & classification benchmark for measuring concurrency-induced decision
instability (20 reps per item at temp=0 under mixed concurrent load).

Built exclusively from real repository source code and technical documentation
(zero synthetic templates), asking structured classification / extraction tasks
that exercise real long-form technical comprehension under concurrent serving.
"""
import argparse
import hashlib
import json
import pathlib
import random


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def collect_passages(root: pathlib.Path, seed: int, n_items: int) -> list[dict]:
    exts = {".rs", ".py", ".md", ".toml"}
    skip = {"_superseded", ".git", "target", "__pycache__", "node_modules", "frozen"}
    files = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        if any(part in skip for part in p.parts):
            continue
        try:
            sz = p.stat().st_size
        except OSError:
            continue
        if 1500 <= sz <= 2_500_000:
            files.append(p)

    # Extract distinct ~1,600-2,400 char excerpts from real files
    excerpts = []
    seen = set()
    for fp in files:
        try:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = fp.relative_to(root).as_posix()
        step = 2400
        for off in range(0, max(1, len(txt) - 1200), step):
            chunk = txt[off : off + 2000].strip()
            if len(chunk) < 900:
                continue
            h = hashlib.sha256(chunk.encode("utf-8")).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            excerpts.append((rel, off, chunk))

    rng = random.Random(seed)
    rng.shuffle(excerpts)
    if len(excerpts) < n_items:
        raise RuntimeError(f"Only {len(excerpts)} real excerpts found, need {n_items}")

    items = []
    for i in range(n_items):
        rel, off, chunk = excerpts[i]
        kind = i % 4
        if kind == 0:
            fam = "doc_component_class"
            prompt = (
                f"Real technical excerpt from `{rel}` (byte offset {off}):\n"
                f"---\n{chunk}\n---\n"
                f"Classify the primary engineering responsibility of this excerpt in 2 sentences, "
                f"then end with a final line strictly formatted as:\n"
                f"DECISION: KERNEL_COMPUTE | SERVING_HTTP | CRYPTO_AUDIT | BENCHMARK_EVAL | DOCS_SPEC"
            )
        elif kind == 1:
            fam = "doc_risk_audit"
            prompt = (
                f"Security & reliability review excerpt from `{rel}` (byte offset {off}):\n"
                f"---\n{chunk}\n---\n"
                f"Assess whether this excerpt touches memory-unsafe operations, network/auth boundaries, "
                f"cryptographic verification, or pure logic/documentation (2 sentences), then end strictly with:\n"
                f"DECISION: HIGH | MEDIUM | LOW"
            )
        elif kind == 2:
            fam = "doc_change_impact"
            prompt = (
                f"Numerical & behavioral change-impact review excerpt from `{rel}` (byte offset {off}):\n"
                f"---\n{chunk}\n---\n"
                f"Determine whether modifying this excerpt can change floating-point model outputs, "
                f"only runtime scheduling/IO, or only tests/documentation (2 sentences), then end strictly with:\n"
                f"DECISION: NUMERICS_CRITICAL | RUNTIME_OPS | TEST_OR_DOC"
            )
        else:
            fam = "doc_struct_extract"
            prompt = (
                f"Extract structured metadata from this real file excerpt (`{rel}`, offset {off}):\n"
                f"---\n{chunk}\n---\n"
                f"Write a 1-sentence summary and then end with a JSON line:\n"
                f"EXTRACTED: {{\"language\":\"rust|python|markdown|toml\",\"has_unsafe\":false,\"has_gpu_ref\":false,\"category\":\"compute|serving|audit|eval|docs\"}}"
            )
        items.append({
            "id": f"d2doc-{i:04d}",
            "family": fam,
            "source_file": rel,
            "source_offset": off,
            "messages": [
                {"role": "system", "content": "You are a deterministic technical reviewer. Follow the requested output format exactly."},
                {"role": "user", "content": prompt},
            ],
        })
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026121002)
    ap.add_argument("--out", default="benchmarks/inputs/frozen/d2_real_docs_200.jsonl")
    args = ap.parse_args()

    items = collect_passages(pathlib.Path(args.root).resolve(), args.seed, args.n)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    h = sha256_file(out)
    print(f"[d2-real-docs] wrote {len(items)} items -> {out} (sha256={h})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
