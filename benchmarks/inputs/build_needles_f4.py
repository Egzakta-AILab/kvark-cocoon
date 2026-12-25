#!/usr/bin/env python3
"""
Work Order #2 (A7 / B4 / Gate F4): Deterministic depth-stratified needle-in-a-haystack
dataset builder using real non-repetitive document haystacks (from F3 real docs).

Produces:
  - f4_needles_32768.jsonl  (200 items, 20 depth strata x 10 distinct haystacks)
  - f4_needles_131072.jsonl (200 items, 20 depth strata x 10 distinct haystacks)
  - f4_needles_1000000_smoke.jsonl (20 items, 20 depth strata, 1M-token smoke)
  - manifest.json with SHA-256 digests frozen before any F4 run.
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
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def build_bucket(
    tok,
    haystacks: list[list[int]],
    target_len: int,
    n_items: int,
    seed: int,
    out_path: pathlib.Path,
) -> dict:
    rng = random.Random(seed)
    n_strata = 20
    per_stratum = max(1, n_items // n_strata)
    depths = [0.02 + 0.95 * (s / (n_strata - 1)) for s in range(n_strata)]

    records = []
    idx = 0
    for s_idx, depth in enumerate(depths):
        for r_idx in range(per_stratum):
            if idx >= n_items:
                break
            case_id = f"AX-{target_len // 1024:04d}-{idx:03d}"
            code = f"{rng.randint(1000000, 9999999)}"
            needle_txt = f"\n\n[AUDIT RECORD] The secret verification code for audit case {case_id} is {code}.\n\n"
            query_txt = (
                f"\n\nQuestion: What is the 7-digit secret verification code for audit case {case_id}? "
                f"Answer with only the 7 digits.\nAnswer:"
            )
            needle_ids = tok.encode(needle_txt, add_special_tokens=False)
            query_ids = tok.encode(query_txt, add_special_tokens=False)
            hay_budget = target_len - len(needle_ids) - len(query_ids)
            assert hay_budget > 1024

            # Assemble haystack of exact length hay_budget from distinct real documents
            base = haystacks[(s_idx * per_stratum + r_idx) % len(haystacks)]
            hay = list(base)
            extra_i = (idx + 7) % len(haystacks)
            while len(hay) < hay_budget:
                hay.extend(haystacks[extra_i])
                extra_i = (extra_i + 1) % len(haystacks)
            hay = hay[:hay_budget]

            ins = int(round(depth * hay_budget))
            ins = max(64, min(hay_budget - 64, ins))
            full_ids = hay[:ins] + needle_ids + hay[ins:] + query_ids
            assert len(full_ids) == target_len

            records.append({
                "id": idx,
                "bucket": target_len,
                "stratum": s_idx,
                "depth_frac": round(ins / hay_budget, 4),
                "case_id": case_id,
                "expected_code": code,
                "n_tokens": len(full_ids),
                "token_ids": full_ids,
            })
            idx += 1

    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return {
        "path": str(out_path),
        "count": len(records),
        "target_len": target_len,
        "sha256": sha256_file(out_path),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--f3-dir", default="/tmp/f3_real_docs_v2")
    ap.add_argument("--out-dir", default="/tmp/f4_needles")
    ap.add_argument("--include-1m", action="store_true")
    ap.add_argument("--seed", type=int, default=2026120844)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    f3_dir = pathlib.Path(args.f3_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    docs_32k = [json.loads(l)["token_ids"] for l in (f3_dir / "f3_real_docs_32768.jsonl").open()]
    docs_128k = [json.loads(l)["token_ids"] for l in (f3_dir / "f3_real_docs_131072.jsonl").open()]

    manifest = {"schema": "cocoon-f4-needles/1", "seed": args.seed, "buckets": {}}
    manifest["buckets"]["32768"] = build_bucket(
        tok, docs_32k, 32768, 200, args.seed + 32, out_dir / "f4_needles_32768.jsonl"
    )
    manifest["buckets"]["131072"] = build_bucket(
        tok, docs_128k, 131072, 200, args.seed + 128, out_dir / "f4_needles_131072.jsonl"
    )
    if args.include_1m:
        manifest["buckets"]["1000000_smoke"] = build_bucket(
            tok, docs_128k, 1_000_000, 20, args.seed + 1000, out_dir / "f4_needles_1000000_smoke.jsonl"
        )
    mp = out_dir / "manifest.json"
    mp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
