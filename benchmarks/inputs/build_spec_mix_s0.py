#!/usr/bin/env python3
"""
Work Order #3, Amendment 2 (S0.1): Registered Speculation Benchmark Mix Builder.

Builds a frozen 800-prompt evaluation mix (200 prompts x 4 task types, max_tokens=256,
evaluated greedy T=0.0 and seeded T=0.7) strictly from public Apache-2.0 F5c datasets
and the F3 real-documents corpus (zero synthetic filler blocks):

  1. code (200):            evalplus/humanevalplus (164) + evalplus/mbppplus (36)
  2. structured_tool (200): gorilla-llm/Berkeley-Function-Calling-Leaderboard
                            (BFCL_v3_simple 100 + BFCL_v3_multiple 100)
  3. prose (200):           HuggingFaceH4/mt_bench_prompts (80) + google/IFEval (120)
  4. long_context (200):    >= 32,768-token real non-repetitive document prompts built
                            from F3 real-documents (32K + 128K non-overlapping windows)
                            plus additional unique real-doc streams (>= 0.78 unique 8-gram).

Usage:
  python3 benchmarks/inputs/build_spec_mix_s0.py \
      --tokenizer /models/kvark-data/2.0/qwen4-35b-a3b/base-fp8 \
      --f3-dir /tmp/f3_real_docs_v2 \
      --extra-corpus /models/llama.cpp \
      --extra-corpus /tmp/cocoon-cycle3-build \
      --out-dir /tmp/spec_mix_s0
"""

import argparse
import hashlib
import json
import pathlib
import random
import sys


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def collect_extra_real_docs(dirs: list[pathlib.Path], tok, needed: int, target_tokens: int, seed: int) -> list[dict]:
    exts = {".rs", ".py", ".c", ".h", ".cc", ".cpp", ".hpp", ".cu", ".cuh", ".md", ".txt", ".rst"}
    skip_names = ("license", "copying", "copyright", "changelog", "notice", "authors", "credits", "package-lock")
    files = []
    for d in dirs:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in exts:
                continue
            lname = p.name.lower()
            if any(sn in lname for sn in skip_names):
                continue
            if any(part in (".git", "target", "__pycache__", "node_modules", "_superseded", "build") for part in p.parts):
                continue
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if 2048 <= sz <= 2_000_000:
                files.append(p)
    rng = random.Random(seed)
    rng.shuffle(files)
    chunks: list[tuple[str, list[int]]] = []
    seen: set[str] = set()
    for fp in files:
        try:
            txt = fp.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        if len(txt) < 1500:
            continue
        h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        ids = tok.encode(txt).ids
        if len(ids) >= 256:
            ng = {tuple(ids[k : k + 8]) for k in range(0, len(ids) - 8, 8)}
            u8 = len(ng) / max(1, (len(ids) - 8) // 8)
            if u8 >= 0.78:
                chunks.append((fp.name, ids))
        if sum(len(x[1]) for x in chunks) >= needed * target_tokens * 2:
            break

    docs = []
    cursor = 0
    for idx in range(needed):
        acc: list[int] = []
        used: set[int] = set()
        srcs: list[str] = []
        while len(acc) < target_tokens:
            if not chunks:
                raise RuntimeError("Insufficient real source files for extra long_context docs")
            c_idx = cursor % len(chunks)
            cursor += 1
            if c_idx in used and len(used) < len(chunks):
                continue
            used.add(c_idx)
            name, c_ids = chunks[c_idx]
            acc.extend(c_ids)
            srcs.append(name)
        acc = acc[:target_tokens]
        docs.append({"token_ids": acc, "sources": srcs[:6], "id": f"extra_real_doc_{idx:03d}"})
    return docs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--f3-dir", default="/tmp/f3_real_docs_v2")
    ap.add_argument("--extra-corpus", action="append", default=[])
    ap.add_argument("--out-dir", default="/tmp/spec_mix_s0")
    ap.add_argument("--per-type", type=int, default=200)
    ap.add_argument("--long-tokens", type=int, default=32768)
    ap.add_argument("--seed", type=int, default=2026121101)
    args = ap.parse_args()

    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_download
    from tokenizers import Tokenizer

    tok_base = pathlib.Path(args.tokenizer)
    tok_json = tok_base / "tokenizer.json"
    if not tok_json.exists():
        tok_json = tok_base / "tokenizer-compat" / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_json))
    api = HfApi()
    revisions = {}
    for ds_id in [
        "evalplus/humanevalplus",
        "evalplus/mbppplus",
        "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "HuggingFaceH4/mt_bench_prompts",
        "google/IFEval",
    ]:
        info = api.dataset_info(ds_id)
        revisions[ds_id] = {
            "sha": info.sha,
            "license": getattr(info.card_data, "license", "apache-2.0") if info.card_data else "apache-2.0",
        }

    items = []

    # 1. CODE (200): HumanEval+ (164) + MBPP+ (36)
    he = load_dataset("evalplus/humanevalplus", split="test")
    for i in range(min(164, args.per_type)):
        row = he[i]
        prompt = (
            "Complete the following Python function cleanly with edge-case handling and type-safe logic. "
            "Output complete Python code.\n\n"
            + row["prompt"].strip()
        )
        items.append({
            "id": f"code_he_{i:03d}",
            "task_type": "code",
            "source": "evalplus/humanevalplus",
            "source_id": str(row["task_id"]),
            "license": "apache-2.0",
            "prompt": prompt,
            "max_tokens": 256,
        })
    mbpp = load_dataset("evalplus/mbppplus", split="test")
    need_mbpp = max(0, args.per_type - len(items))
    for i in range(need_mbpp):
        row = mbpp[i]
        tests_preview = "\n".join(row["test_list"][:2])
        prompt = (
            f"Write a clean, complete Python function solving the following task and explain its complexity briefly.\n\n"
            f"Task: {row['prompt'].strip()}\n\nExample assertions:\n{tests_preview}"
        )
        items.append({
            "id": f"code_mbpp_{i:03d}",
            "task_type": "code",
            "source": "evalplus/mbppplus",
            "source_id": str(row["task_id"]),
            "license": "apache-2.0",
            "prompt": prompt,
            "max_tokens": 256,
        })

    # 2. STRUCTURED OUTPUT & TOOL CALLS (200): BFCL v3 simple (100) + multiple (100)
    bfcl_counts = [("BFCL_v3_simple.json", args.per_type // 2, "simple"), ("BFCL_v3_multiple.json", args.per_type - args.per_type // 2, "multiple")]
    for fname, take_n, tag in bfcl_counts:
        p = hf_hub_download("gorilla-llm/Berkeley-Function-Calling-Leaderboard", fname, repo_type="dataset")
        with open(p, "r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        for i in range(take_n):
            row = rows[i]
            user_msg = row["question"][0][0]["content"]
            funcs_json = json.dumps(row["function"], ensure_ascii=False, indent=2)
            prompt = (
                "You are a tool-calling assistant. Given the user request and available function definitions, "
                "return a strict JSON object with keys `tool_calls` (list of `{name, arguments}`), "
                "`validation_checks` (list of parameter constraints checked), and `expected_response_schema`.\n\n"
                f"Available tools:\n{funcs_json}\n\nUser request:\n{user_msg}"
            )
            items.append({
                "id": f"struct_bfcl_{tag}_{i:03d}",
                "task_type": "structured_tool",
                "source": f"gorilla-llm/Berkeley-Function-Calling-Leaderboard:{fname}",
                "source_id": str(row["id"]),
                "license": "apache-2.0",
                "prompt": prompt,
                "max_tokens": 256,
            })

    # 3. PROSE (200): MT-Bench (80) + IFEval (120)
    mt = load_dataset("HuggingFaceH4/mt_bench_prompts", split="train")
    for i in range(min(len(mt), args.per_type)):
        row = mt[i]
        p_txt = row["prompt"][0] if isinstance(row["prompt"], list) else str(row["prompt"])
        items.append({
            "id": f"prose_mt_{i:03d}",
            "task_type": "prose",
            "source": "HuggingFaceH4/mt_bench_prompts",
            "source_id": f"{row['category']}:{row['prompt_id']}",
            "license": "apache-2.0",
            "prompt": p_txt.strip(),
            "max_tokens": 256,
        })
    ife = load_dataset("google/IFEval", split="train")
    need_ife = max(0, args.per_type - min(len(mt), args.per_type))
    for i in range(need_ife):
        row = ife[i]
        items.append({
            "id": f"prose_ifeval_{i:03d}",
            "task_type": "prose",
            "source": "google/IFEval",
            "source_id": str(row["key"]),
            "license": "apache-2.0",
            "prompt": row["prompt"].strip(),
            "max_tokens": 256,
        })

    # 4. LONG CONTEXT >= 32,768 tokens (200): F3 real docs (30 x 32K + 120 x 32K slices from 30 x 128K) + 50 extra real docs
    f3_dir = pathlib.Path(args.f3_dir)
    long_docs: list[tuple[str, str, list[int]]] = []
    p32 = f3_dir / "f3_real_docs_32768.jsonl"
    if p32.exists():
        with p32.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                tids = row["token_ids"][: args.long_tokens]
                if len(tids) >= args.long_tokens:
                    long_docs.append(("f3_real_docs_32768", str(row["id"]), tids))
    p128 = f3_dir / "f3_real_docs_131072.jsonl"
    if p128.exists():
        with p128.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                tids = row["token_ids"]
                for w in range(4):
                    sl = tids[w * args.long_tokens : (w + 1) * args.long_tokens]
                    if len(sl) >= args.long_tokens:
                        long_docs.append(("f3_real_docs_131072", f"{row['id']}_w{w}", sl))
    if len(long_docs) < args.per_type:
        extra_dirs = [pathlib.Path(x) for x in args.extra_corpus]
        extra = collect_extra_real_docs(extra_dirs, tok, args.per_type - len(long_docs), args.long_tokens, args.seed)
        for d in extra:
            long_docs.append(("extra_real_docs", d["id"], d["token_ids"]))

    questions = [
        "Summarize the primary technical components, interfaces, and control flow described in the excerpt above in structured prose.",
        "List the five most important technical mechanisms or functions appearing in the document above and explain how they interact.",
        "Identify key invariants, edge cases, or constraints mentioned in the text above and explain their engineering impact.",
        "Provide a concise architectural review of the material above, focusing on data structures, execution order, and error handling.",
    ]
    for i in range(args.per_type):
        src, sid, tids = long_docs[i]
        body = tok.decode(tids, skip_special_tokens=True)
        q = questions[i % len(questions)]
        prompt = f"Review the following technical document carefully:\n\n{body}\n\nQuestion: {q}"
        # Guarantee prompt token count >= 32,768 after decode+re-encode
        enc = tok.encode(prompt).ids
        if len(enc) < args.long_tokens:
            pad_needed = args.long_tokens - len(enc) + 64
            extra_txt = tok.decode(tids[:pad_needed], skip_special_tokens=True)
            prompt = f"Review the following technical document carefully:\n\n{body}\n{extra_txt}\n\nQuestion: {q}"
            enc = tok.encode(prompt).ids
        items.append({
            "id": f"long32k_{i:03d}",
            "task_type": "long_context",
            "source": src,
            "source_id": sid,
            "license": "internal-and-permissive-source-corpus",
            "prompt": prompt,
            "prompt_tokens": len(enc),
            "max_tokens": 256,
        })

    # Compute exact Qwen4 prompt_tokens for all short items too
    for it in items:
        if "prompt_tokens" not in it:
            it["prompt_tokens"] = len(tok.encode(it["prompt"]).ids)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    full_path = out_dir / "spec_mix_s0_800.jsonl"
    short_path = out_dir / "spec_mix_s0_short600.jsonl"
    with full_path.open("w", encoding="utf-8", newline="\n") as ff, short_path.open("w", encoding="utf-8", newline="\n") as sf:
        for it in items:
            line = json.dumps(it, ensure_ascii=False) + "\n"
            ff.write(line)
            if it["task_type"] != "long_context":
                sf.write(line)

    by_type = {}
    for tt in ("code", "structured_tool", "prose", "long_context"):
        sub = [x for x in items if x["task_type"] == tt]
        lens = sorted(x["prompt_tokens"] for x in sub)
        by_type[tt] = {
            "count": len(sub),
            "min_prompt_tokens": lens[0],
            "median_prompt_tokens": lens[len(lens) // 2],
            "max_prompt_tokens": lens[-1],
        }

    meta = {
        "schema": "cocoon-spec-mix-s0/1",
        "seed": args.seed,
        "total_prompts": len(items),
        "max_tokens": 256,
        "modes": ["greedy_t0", "seeded_t0.7_seed42"],
        "full_file": str(full_path),
        "full_sha256": sha256_file(full_path),
        "short600_file": str(short_path),
        "short600_sha256": sha256_file(short_path),
        "by_type": by_type,
        "source_revisions": revisions,
    }
    meta_path = out_dir / "spec_mix_s0_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
