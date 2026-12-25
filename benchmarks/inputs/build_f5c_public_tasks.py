#!/usr/bin/env python3
"""
Work Order #3, Amendment 3 (B2): Frozen Public F5c Task Equivalence Input Builder.

Builds the frozen public benchmark set across all 5 categories specified in
`benchmarks/gates_f5c.toml`:
  - math            : MATH-500 (500) + GSM8K test (500)                 = 1,000 items
  - code            : HumanEval+ (164) + MBPP+ (378)                    =   542 items
  - tool_calling    : BFCL v3 simple/multiple/parallel/parallel_mult/live_simple (~750 items)
  - long_context_qa : LongBench EN QA (200) + SQuAD v1.1 val (500)      =   700 items
  - multilingual    : Belebele (12 languages x 50 items)                =   600 items

Every dataset is fetched from an exact pinned 40-char HuggingFace commit SHA,
and every item carries its `dataset`, `family` (for family-clustered bootstrap),
exact ground truth / unit tests, and dataset license.
"""
import argparse
import hashlib
import io
import json
import pathlib
import random
import ssl
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone

PINNED_DATASETS = {
    "MATH-500": {
        "repo": "HuggingFaceH4/MATH-500",
        "revision": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        "license": "mit",
        "category": "math",
        "file": "test.jsonl",
    },
    "GSM8K": {
        "repo": "openai/gsm8k",
        "revision": "740312add88f781978c0658806c59bc2815b9866",
        "license": "mit",
        "category": "math",
        "file": "main/test-00000-of-00001.parquet",
    },
    "HumanEval+": {
        "repo": "evalplus/humanevalplus",
        "revision": "d32357cf319e50e9c8d8dab5ea876c72b0fd321b",
        "license": "apache-2.0",
        "category": "code",
        "file": "data/test-00000-of-00001-5973903632b82d40.parquet",
    },
    "MBPP+": {
        "repo": "evalplus/mbppplus",
        "revision": "b2d74c91837c3f2a20c1299ae98133cbe7cfa077",
        "license": "apache-2.0",
        "category": "code",
        "file": "data/test-00000-of-00001-d5781c9c51e02795.parquet",
    },
    "BFCL": {
        "repo": "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "revision": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "license": "apache-2.0",
        "category": "tool_calling",
        "splits": [
            ("BFCL_v3_simple.json", "possible_answer/BFCL_v3_simple.json"),
            ("BFCL_v3_multiple.json", "possible_answer/BFCL_v3_multiple.json"),
            ("BFCL_v3_parallel.json", "possible_answer/BFCL_v3_parallel.json"),
            ("BFCL_v3_parallel_multiple.json", "possible_answer/BFCL_v3_parallel_multiple.json"),
            ("BFCL_v3_live_simple.json", "possible_answer/BFCL_v3_live_simple.json"),
        ],
    },
    "LongBench": {
        "repo": "THUDM/LongBench",
        "revision": "5e628be450b7e67fb7ae6e201bd6d8f7056f7672",
        "license": "mit",
        "category": "long_context_qa",
        "file": "data.zip",
        "subsets": ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique"],
    },
    "SQuAD": {
        "repo": "rajpurkar/squad",
        "revision": "7b6d24c440a36b6815f21b70d25016731768db1f",
        "license": "cc-by-sa-4.0",
        "category": "long_context_qa",
        "file": "plain_text/validation-00000-of-00001.parquet",
    },
    "Belebele": {
        "repo": "facebook/belebele",
        "revision": "c8e56b6fb6e58e7000e648ffb8828375ac7c059b",
        "license": "cc-by-sa-4.0",
        "category": "multilingual",
        "file": "data.zip",
        "langs": [
            "eng_Latn", "deu_Latn", "fra_Latn", "spa_Latn",
            "srp_Cyrl", "rus_Cyrl", "zho_Hans", "jpn_Jpan",
            "kor_Hang", "arb_Arab", "hin_Deva", "por_Latn",
        ],
    },
}


def fetch_bytes(repo: str, rev: str, path: str, cache_dir: pathlib.Path) -> bytes:
    safe = f"{repo.replace('/', '__')}__{rev[:12]}__{path.replace('/', '__')}"
    cached = cache_dir / safe
    if cached.exists() and cached.stat().st_size > 0:
        return cached.read_bytes()
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
    ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers={"User-Agent": "cocoon-f5c-builder/1.0"})
    with urllib.request.urlopen(req, context=ctx, timeout=180) as r:
        data = r.read()
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(data)
    return data


def read_parquet_rows(raw: bytes) -> list[dict]:
    import pyarrow.parquet as pq
    tbl = pq.read_table(io.BytesIO(raw))
    return tbl.to_pylist()


def resolve_full_sha(repo: str) -> str:
    ctx = ssl.create_default_context()
    url = f"https://huggingface.co/api/datasets/{repo}"
    req = urllib.request.Request(url, headers={"User-Agent": "cocoon-f5c-builder/1.0"})
    with urllib.request.urlopen(req, context=ctx, timeout=30) as r:
        return json.loads(r.read().decode())["sha"]


def build_math(cache_dir: pathlib.Path, rng: random.Random) -> tuple[list[dict], list[dict]]:
    items = []
    meta = []

    # 1. MATH-500 (all 500 items)
    spec = PINNED_DATASETS["MATH-500"]
    raw = fetch_bytes(spec["repo"], spec["revision"], spec["file"], cache_dir)
    rows = [json.loads(ln) for ln in raw.decode("utf-8").splitlines() if ln.strip()]
    fams = set()
    for idx, r in enumerate(rows):
        fam = f"math500:{r.get('subject', 'unknown')}:L{r.get('level', 0)}"
        fams.add(fam)
        prompt = (
            "Solve the following math problem step by step. "
            "Put your final answer inside \\boxed{...}.\n\n"
            f"{r['problem']}"
        )
        items.append({
            "id": f"math500_{idx:04d}",
            "category": "math",
            "dataset": "MATH-500",
            "family": fam,
            "prompt": prompt,
            "answer": str(r["answer"]).strip(),
            "grading": "math_boxed",
        })
    meta.append({
        "dataset_name": "MATH-500",
        "hf_repo": spec["repo"],
        "hf_revision_or_commit": spec["revision"],
        "license": spec["license"],
        "category": "math",
        "n_items": len(rows),
        "n_families": len(fams),
    })

    # 2. GSM8K test (500 deterministically sampled items)
    spec = PINNED_DATASETS["GSM8K"]
    raw = fetch_bytes(spec["repo"], spec["revision"], spec["file"], cache_dir)
    rows = read_parquet_rows(raw)
    idxs = list(range(len(rows)))
    rng.shuffle(idxs)
    picked = sorted(idxs[:500])
    fams = set()
    for k, idx in enumerate(picked):
        r = rows[idx]
        ans = r["answer"].split("####")[-1].strip()
        fam = f"gsm8k:item_{idx}"
        fams.add(fam)
        prompt = (
            "Solve the following grade-school math word problem step by step. "
            "End your response with the final numeric answer on the last line in the format: #### <number>\n\n"
            f"{r['question']}"
        )
        items.append({
            "id": f"gsm8k_{idx:04d}",
            "category": "math",
            "dataset": "GSM8K",
            "family": fam,
            "prompt": prompt,
            "answer": ans,
            "grading": "gsm8k_number",
        })
    meta.append({
        "dataset_name": "GSM8K",
        "hf_repo": spec["repo"],
        "hf_revision_or_commit": spec["revision"],
        "license": spec["license"],
        "category": "math",
        "n_items": len(picked),
        "n_families": len(fams),
    })
    return items, meta


def build_code(cache_dir: pathlib.Path) -> tuple[list[dict], list[dict]]:
    items = []
    meta = []

    # 1. HumanEval+ (all 164 items)
    spec = PINNED_DATASETS["HumanEval+"]
    raw = fetch_bytes(spec["repo"], spec["revision"], spec["file"], cache_dir)
    rows = read_parquet_rows(raw)
    fams = set()
    for r in rows:
        tid = r["task_id"]
        fam = f"humanevalplus:{tid}"
        fams.add(fam)
        prompt = (
            "Complete the following Python function. Return ONLY valid Python code "
            "inside a single ```python ... ``` code block containing the complete function definition "
            "(including any required imports).\n\n"
            f"```python\n{r['prompt']}\n```"
        )
        items.append({
            "id": f"heplus_{tid.replace('/', '_')}",
            "category": "code",
            "dataset": "HumanEval+",
            "family": fam,
            "prompt": prompt,
            "entry_point": r["entry_point"],
            "stub_prompt": r["prompt"],
            "test_code": r["test"],
            "grading": "python_exec_humaneval",
        })
    meta.append({
        "dataset_name": "HumanEval+",
        "hf_repo": spec["repo"],
        "hf_revision_or_commit": spec["revision"],
        "license": spec["license"],
        "category": "code",
        "n_items": len(rows),
        "n_families": len(fams),
    })

    # 2. MBPP+ (all 378 items)
    spec = PINNED_DATASETS["MBPP+"]
    raw = fetch_bytes(spec["repo"], spec["revision"], spec["file"], cache_dir)
    rows = read_parquet_rows(raw)
    fams = set()
    for r in rows:
        tid = str(r["task_id"])
        fam = f"mbppplus:{tid}"
        fams.add(fam)
        first_assert = (r.get("test_list") or [""])[0]
        prompt = (
            "Write a Python function to solve the following task. Return ONLY valid Python code "
            "inside a single ```python ... ``` code block.\n\n"
            f"Task: {r['prompt']}\n"
            f"Example assertion: {first_assert}"
        )
        items.append({
            "id": f"mbppplus_{tid}",
            "category": "code",
            "dataset": "MBPP+",
            "family": fam,
            "prompt": prompt,
            "test_code": r["test"],
            "test_list": list(r.get("test_list") or []),
            "grading": "python_exec_mbpp",
        })
    meta.append({
        "dataset_name": "MBPP+",
        "hf_repo": spec["repo"],
        "hf_revision_or_commit": spec["revision"],
        "license": spec["license"],
        "category": "code",
        "n_items": len(rows),
        "n_families": len(fams),
    })
    return items, meta


def build_tool_calling(cache_dir: pathlib.Path, rng: random.Random) -> tuple[list[dict], list[dict]]:
    spec = PINNED_DATASETS["BFCL"]
    items = []
    fams = set()
    for q_file, a_file in spec["splits"]:
        split_name = pathlib.Path(q_file).stem
        q_raw = fetch_bytes(spec["repo"], spec["revision"], q_file, cache_dir).decode("utf-8")
        a_raw = fetch_bytes(spec["repo"], spec["revision"], a_file, cache_dir).decode("utf-8")
        q_rows = [json.loads(ln) for ln in q_raw.splitlines() if ln.strip()]
        a_map = {}
        for ln in a_raw.splitlines():
            if ln.strip():
                o = json.loads(ln)
                a_map[o["id"]] = o["ground_truth"]
        # Cap each split at 160 so total BFCL is ~750 items balanced across splits
        if len(q_rows) > 160:
            idxs = list(range(len(q_rows)))
            rng.shuffle(idxs)
            q_rows = [q_rows[i] for i in sorted(idxs[:160])]
        for r in q_rows:
            rid = r["id"]
            if rid not in a_map:
                continue
            fam = f"bfcl:{split_name}:{rid}"
            fams.add(fam)
            funcs = r.get("function") or []
            q_turns = r.get("question") or []
            user_msgs = []
            for turn in q_turns:
                if isinstance(turn, list):
                    for m in turn:
                        if isinstance(m, dict):
                            user_msgs.append(f"{m.get('role', 'user')}: {m.get('content', '')}")
                elif isinstance(turn, dict):
                    user_msgs.append(f"{turn.get('role', 'user')}: {turn.get('content', '')}")
            prompt = (
                "You are a precise function-calling assistant. Given the available tool definitions "
                "and the user request below, output ONLY a JSON array of tool calls in the exact format:\n"
                '[{"name": "<function_name>", "arguments": {<param>: <value>, ...}}]\n'
                "Do not output any prose or markdown outside the JSON array.\n\n"
                f"Available tools:\n{json.dumps(funcs, ensure_ascii=False)}\n\n"
                f"User request:\n" + "\n".join(user_msgs)
            )
            items.append({
                "id": f"bfcl_{rid}",
                "category": "tool_calling",
                "dataset": "BFCL",
                "family": fam,
                "split": split_name,
                "prompt": prompt,
                "ground_truth": a_map[rid],
                "grading": "bfcl_ast",
            })
    meta = [{
        "dataset_name": "BFCL",
        "hf_repo": spec["repo"],
        "hf_revision_or_commit": spec["revision"],
        "license": spec["license"],
        "category": "tool_calling",
        "n_items": len(items),
        "n_families": len(fams),
    }]
    return items, meta


def build_long_context_qa(cache_dir: pathlib.Path, rng: random.Random) -> tuple[list[dict], list[dict]]:
    items = []
    meta = []

    # 1. LongBench (200 items across 6 English QA subsets from data.zip, context capped to 28K chars ~7K tokens)
    spec = PINNED_DATASETS["LongBench"]
    zbytes = fetch_bytes(spec["repo"], spec["revision"], spec["file"], cache_dir)
    zf = zipfile.ZipFile(io.BytesIO(zbytes))
    lb_items = []
    lb_fams = set()
    per_sub = 34  # 6 * 34 = 204 -> trim to 200
    for sub in spec["subsets"]:
        cand = [n for n in zf.namelist() if n.endswith(f"/{sub}.jsonl") or n == f"{sub}.jsonl"]
        if not cand:
            continue
        rows = [json.loads(ln) for ln in zf.read(cand[0]).decode("utf-8").splitlines() if ln.strip()]
        # Keep items whose context fits cleanly inside 32K tokens (~100K chars)
        rows = [r for r in rows if 4000 <= len(r.get("context", "")) <= 96000]
        idxs = list(range(len(rows)))
        rng.shuffle(idxs)
        for idx in sorted(idxs[:per_sub]):
            r = rows[idx]
            fam = f"longbench:{sub}:{r.get('_id', idx)}"
            lb_fams.add(fam)
            prompt = (
                "Read the document carefully and answer the question concisely with ONLY the direct answer.\n\n"
                f"Document:\n{r['context']}\n\n"
                f"Question: {r['input']}\n"
                "Answer:"
            )
            lb_items.append({
                "id": f"lb_{sub}_{idx:04d}",
                "category": "long_context_qa",
                "dataset": "LongBench",
                "family": fam,
                "subset": sub,
                "prompt": prompt,
                "answers": list(r.get("answers") or []),
                "grading": "qa_f1_or_exact",
            })
    lb_items = lb_items[:200]
    items.extend(lb_items)
    meta.append({
        "dataset_name": "LongBench",
        "hf_repo": spec["repo"],
        "hf_revision_or_commit": spec["revision"],
        "license": spec["license"],
        "category": "long_context_qa",
        "n_items": len(lb_items),
        "n_families": len({x["family"] for x in lb_items}),
    })

    # 2. SQuAD v1.1 validation (500 items clustered by Wikipedia article title)
    spec = PINNED_DATASETS["SQuAD"]
    raw = fetch_bytes(spec["repo"], spec["revision"], spec["file"], cache_dir)
    rows = read_parquet_rows(raw)
    idxs = list(range(len(rows)))
    rng.shuffle(idxs)
    picked = sorted(idxs[:500])
    sq_fams = set()
    for idx in picked:
        r = rows[idx]
        fam = f"squad:{r.get('title', 'unknown')}"
        sq_fams.add(fam)
        ans_texts = list((r.get("answers") or {}).get("text") or [])
        prompt = (
            "Answer the question using ONLY a short exact span from the passage below. "
            "Output ONLY the answer span.\n\n"
            f"Passage:\n{r['context']}\n\n"
            f"Question: {r['question']}\n"
            "Answer:"
        )
        items.append({
            "id": f"squad_{r['id']}",
            "category": "long_context_qa",
            "dataset": "SQuAD",
            "family": fam,
            "prompt": prompt,
            "answers": ans_texts,
            "grading": "qa_exact",
        })
    meta.append({
        "dataset_name": "SQuAD",
        "hf_repo": spec["repo"],
        "hf_revision_or_commit": spec["revision"],
        "license": spec["license"],
        "category": "long_context_qa",
        "n_items": len(picked),
        "n_families": len(sq_fams),
    })
    return items, meta


def build_multilingual(cache_dir: pathlib.Path, rng: random.Random) -> tuple[list[dict], list[dict]]:
    spec = PINNED_DATASETS["Belebele"]
    items = []
    fams = set()
    letters = ["A", "B", "C", "D"]
    for lang in spec["langs"]:
        raw = fetch_bytes(spec["repo"], spec["revision"], f"data/{lang}.jsonl", cache_dir)
        rows = [json.loads(ln) for ln in raw.decode("utf-8").splitlines() if ln.strip()]
        idxs = list(range(len(rows)))
        rng.shuffle(idxs)
        for idx in sorted(idxs[:50]):
            r = rows[idx]
            ans_idx = int(r["correct_answer_num"]) - 1
            ans_letter = letters[ans_idx]
            fam = f"belebele:{lang}:q{r.get('question_number', idx)}"
            fams.add(fam)
            prompt = (
                "Read the passage and choose the single best answer (A, B, C, or D). "
                "Output ONLY the single capital letter A, B, C, or D.\n\n"
                f"Passage:\n{r['flores_passage']}\n\n"
                f"Question: {r['question']}\n"
                f"A. {r['mc_answer1']}\n"
                f"B. {r['mc_answer2']}\n"
                f"C. {r['mc_answer3']}\n"
                f"D. {r['mc_answer4']}\n\n"
                "Answer:"
            )
            items.append({
                "id": f"belebele_{lang}_{idx:04d}",
                "category": "multilingual",
                "dataset": "Belebele",
                "family": fam,
                "lang": lang,
                "prompt": prompt,
                "answer": ans_letter,
                "grading": "mcq_abcd",
            })
    meta = [{
        "dataset_name": "Belebele",
        "hf_repo": spec["repo"],
        "hf_revision_or_commit": spec["revision"],
        "license": spec["license"],
        "category": "multilingual",
        "n_items": len(items),
        "n_families": len(fams),
    }]
    return items, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-jsonl", default="benchmarks/inputs/frozen/f5c_public_tasks.jsonl")
    ap.add_argument("--out-meta", default="benchmarks/inputs/frozen/f5c_public_tasks_meta.json")
    ap.add_argument("--cache-dir", default="/tmp/f5c_hf_cache")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--verify-shas", action="store_true")
    args = ap.parse_args()

    if args.verify_shas:
        for name, spec in PINNED_DATASETS.items():
            live = resolve_full_sha(spec["repo"])
            print(f"  {name:12s} pinned={spec['revision']} live={live} match={live == spec['revision']}")

    cache_dir = pathlib.Path(args.cache_dir)
    rng = random.Random(args.seed)

    all_items = []
    all_meta = []
    for fn_name, fn in [
        ("math", lambda: build_math(cache_dir, rng)),
        ("code", lambda: build_code(cache_dir)),
        ("tool_calling", lambda: build_tool_calling(cache_dir, rng)),
        ("long_context_qa", lambda: build_long_context_qa(cache_dir, rng)),
        ("multilingual", lambda: build_multilingual(cache_dir, rng)),
    ]:
        print(f"[build_f5c] Building {fn_name}...", flush=True)
        its, ms = fn()
        all_items.extend(its)
        all_meta.extend(ms)
        print(f"  -> {fn_name}: {len(its)} items", flush=True)

    out_p = pathlib.Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8", newline="\n") as f:
        for it in all_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    h = hashlib.sha256(out_p.read_bytes()).hexdigest()
    by_cat = {}
    for it in all_items:
        by_cat[it["category"]] = by_cat.get(it["category"], 0) + 1

    meta_doc = {
        "schema": "cocoon-input-meta/1",
        "gate_file": "benchmarks/gates_f5c.toml",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": args.seed,
        "jsonl_path": out_p.as_posix(),
        "input_set_sha256": h,
        "total_items": len(all_items),
        "counts_by_category": by_cat,
        "datasets": all_meta,
    }
    meta_p = pathlib.Path(args.out_meta)
    meta_p.write_text(json.dumps(meta_doc, indent=2) + "\n", encoding="utf-8")
    print(f"[build_f5c] DONE total={len(all_items)} sha256={h} by_cat={by_cat}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
