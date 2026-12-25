#!/usr/bin/env python3
"""
Work Order #2 (A7 / B3 / B4): Real long-document and needle-in-a-haystack builder.

Builds genuine, non-repetitive real document buckets at 8K, 32K, and 128K tokens
(>=30 distinct real documents per bucket, zero synthetic filler blocks) from
permissive-licensed real source code, documentation, RFCs, or user-supplied
document directories, and writes frozen SHA-256 manifests before any Gate F3/F4 run.

Usage:
  python3 benchmarks/inputs/build_real_docs_f3.py \
      --tokenizer /path/to/Qwen4-35B-A3B-FP8 \
      --corpus-dir /path/to/real_texts_or_repos \
      --out-dir benchmarks/inputs/frozen/f3_real_docs
"""

import argparse
import hashlib
import json
import pathlib
import random
import sys


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collect_real_files(dirs: list[pathlib.Path]) -> list[pathlib.Path]:
    exts = {".rs", ".py", ".c", ".h", ".cc", ".cpp", ".hpp", ".cu", ".cuh", ".md", ".txt", ".rst", ".tex"}
    skip_names = ("license", "copying", "copyright", "changelog", "notice", "authors", "credits", "package-lock")
    out = []
    for d in dirs:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix.lower() not in exts:
                continue
            lname = p.name.lower()
            if any(sn in lname for sn in skip_names):
                continue
            if any(part in (".git", "target", "__pycache__", "node_modules", "_superseded") for part in p.parts):
                continue
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if 2048 <= sz <= 4_000_000:
                out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="HF tokenizer dir (Qwen4 / Sparkle-2.0)")
    ap.add_argument("--corpus-dir", action="append", required=True, help="Real document / source directory (repeatable)")
    ap.add_argument("--out-dir", default="benchmarks/inputs/frozen/f3_real_docs")
    ap.add_argument("--docs-per-bucket", type=int, default=30)
    ap.add_argument("--seed", type=int, default=2026120804)
    args = ap.parse_args()

    from transformers import AutoTokenizer  # local GPU host only

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    files = collect_real_files([pathlib.Path(x) for x in args.corpus_dir])
    if not files:
        print("ERROR: no eligible real files found in --corpus-dir", file=sys.stderr)
        return 2

    rng = random.Random(args.seed)
    rng.shuffle(files)

    # Read and tokenize unique non-repeating source texts once
    chunks: list[tuple[str, list[int]]] = []
    seen_hashes: set[str] = set()
    for fp in files:
        try:
            txt = fp.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        if len(txt) < 1500:
            continue
        h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        ids = tok.encode(txt, add_special_tokens=False)
        if len(ids) >= 256:
            f_ngrams = {tuple(ids[k : k + 8]) for k in range(0, len(ids) - 8, 8)}
            f_uniq = len(f_ngrams) / max(1, (len(ids) - 8) // 8)
            if f_uniq >= 0.78:
                chunks.append((fp.name, ids))

    total_tokens = sum(len(x[1]) for x in chunks)
    print(f"Loaded {len(chunks)} unique real source files totaling {total_tokens:,} tokens")

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    buckets = [8192, 32768, 131072]
    summary = {"schema": "cocoon-f3-real-docs/1", "seed": args.seed, "buckets": {}}

    cursor = 0
    for b_len in buckets:
        b_path = out_dir / f"f3_real_docs_{b_len}.jsonl"
        docs = []
        for d_idx in range(args.docs_per_bucket):
            # Assemble a contiguous non-repeating multi-document stream of exact token length b_len
            acc: list[int] = []
            sources: list[str] = []
            used_in_doc: set[int] = set()
            while len(acc) < b_len:
                ci = cursor % len(chunks)
                cursor += 1
                if ci in used_in_doc and len(used_in_doc) < len(chunks):
                    continue
                used_in_doc.add(ci)
                name, ids = chunks[ci]
                need = b_len - len(acc)
                acc.extend(ids[:need])
                sources.append(name)
            # Verify non-repetition: count distinct 8-grams
            ngrams = {tuple(acc[k : k + 8]) for k in range(0, len(acc) - 8, 8)}
            uniq_ratio = len(ngrams) / max(1, (len(acc) - 8) // 8)
            assert uniq_ratio > 0.70, f"document {d_idx} in bucket {b_len} too repetitive ({uniq_ratio:.3f})"
            docs.append({
                "id": f"f3_{b_len}_{d_idx:02d}",
                "bucket": b_len,
                "n_tokens": len(acc),
                "unique_8gram_ratio": round(uniq_ratio, 4),
                "source_count": len(sources),
                "token_ids": acc,
            })
        with b_path.open("w", encoding="utf-8", newline="\n") as f:
            for d in docs:
                f.write(json.dumps(d) + "\n")
        summary["buckets"][str(b_len)] = {
            "path": b_path.as_posix(),
            "count": len(docs),
            "sha256": sha256_file(b_path),
            "min_unique_8gram_ratio": min(d["unique_8gram_ratio"] for d in docs),
        }

    manifest_out = out_dir / "manifest.json"
    manifest_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
