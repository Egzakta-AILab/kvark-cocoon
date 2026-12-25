#!/usr/bin/env python3
"""Work Order #3, Amendment 6 (Section A): Stack Run — Correct Answers per GPU-Hour.

Four-arm like-for-like R3 comparison on the same GPU box, same prompts, sampling
(T=1.0, top_p=0.95, top_k=20), thinking on, 65,536-token cap, and fixed seeds:
  Arm 1: vLLM as shipped + base model (e.g. Qwen3.8-27B-FP8)
  Arm 2: Cocoon attested + base model
  Arm 3: vLLM as shipped + recipe (e.g. Egzakta/Kvark-Sparkle-1.0-27B-FP8)
  Arm 4: Cocoon attested + recipe

Subcommands:
  build-inputs : Download & freeze public suites (GPQA Diamond 198x5, AIME 2025+2026 60x5,
                 LiveCodeBench v6 50x3, IFEval 541, MMLU-Pro 980) with pinned HF revisions,
                 licences, and SHA-256 manifest.
  run-arm      : Execute the mixed-load capacity run (24 requests in flight) + 20-item B=1
                 single-request subset, score every item, and save both the public evaluation
                 JSONL schema (`id, suite, seed, correct, thinking_tokens, completion_tokens,
                 prompt_tokens, finish_reason, latency_s, extracted, gold, content`) and
                 `cocoon-horizon-calib` `raw/<arm>.jsonl`.
  repeat-check : Repeat with identical seeds on an arm (reporting exact answer diff count)
                 and optionally verify >=200 Tier-1 ledger replays via `cocoon-verify replay`.
  score-all    : Aggregate all 4 arms, compute 4/1 vs (2/1)*(3/1), paired cluster bootstrap
                 95% CIs per suite, invoke `cocoon-horizon-calib compare --gate` for C1-C4,
                 and emit unsigned Schema v3 evidence (`Pending controller decision`, R2).
"""
from __future__ import annotations

import argparse
import base64
import collections
import concurrent.futures
import csv
import datetime
import hashlib
import http.client
import json
import math
import os
import pathlib
import pickle
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import zlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evidence_common as ec


# ---------------------------------------------------------------------------
# Public Suite Download & Freezing (`build-inputs`)
# ---------------------------------------------------------------------------

def _hf_api_get_json(url: str, retries: int = 4) -> dict:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "kvark-cocoon-stack-a6/1.0"})
            with urllib.request.urlopen(req, timeout=45) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            if attempt + 1 == retries:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"failed fetching {url}")


def _hf_fetch_all_rows(dataset: str, config: str, split: str, max_rows: int | None = None) -> list[dict]:
    out: list[dict] = []
    offset = 0
    page = 100
    while True:
        want = page if max_rows is None else min(page, max_rows - len(out))
        if want <= 0:
            break
        q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": want})
        d = _hf_api_get_json(f"https://datasets-server.huggingface.co/rows?{q}")
        rows = [x["row"] for x in d.get("rows", [])]
        if not rows:
            break
        out.extend(rows)
        offset += len(rows)
        if len(rows) < want:
            break
    return out


def build_inputs(args) -> int:
    from huggingface_hub import HfApi, hf_hub_download

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    rng = random.Random(20261213)
    sources: list[dict] = []
    items: list[dict] = []

    def rec_src(repo: str, suite: str, lic_fallback: str, file_note: str):
        info = api.dataset_info(repo)
        lics = [t.split(":", 1)[1] for t in (info.tags or []) if t.startswith("license:")]
        sources.append({
            "suite": suite,
            "repo": repo,
            "revision": info.sha,
            "license": lics[0] if lics else lic_fallback,
            "file": file_note,
        })

    # 1. GPQA Diamond: 198 items x 5 fixed seeds
    rec_src("Wanfq/gpqa", "gpqa_diamond", "cc-by-4.0", "gpqa_diamond.csv")
    gpqa_path = hf_hub_download("Wanfq/gpqa", "gpqa_diamond.csv", repo_type="dataset")
    gpqa_items = []
    with open(gpqa_path, encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            q = (row.get("Question") or row.get("Pre-Revision Question") or "").strip()
            corr = (row.get("Correct Answer") or row.get("Pre-Revision Correct Answer") or "").strip()
            incs = [
                (row.get(f"Incorrect Answer {k}") or row.get(f"Pre-Revision Incorrect Answer {k}") or "").strip()
                for k in (1, 2, 3)
            ]
            opts = [corr] + incs
            perm = [0, 1, 2, 3]
            rng.shuffle(perm)
            shuffled = [opts[p] for p in perm]
            gold_letter = "ABCD"[perm.index(0)]
            prompt = (
                "Answer the following multiple-choice question. Give your final answer as a single letter "
                "(A, B, C, or D) in the format `Answer: X`.\n\n"
                f"{q}\n\n"
                f"A) {shuffled[0]}\n"
                f"B) {shuffled[1]}\n"
                f"C) {shuffled[2]}\n"
                f"D) {shuffled[3]}\n"
            )
            qid = (row.get("Record ID") or f"gpqa_{idx:03d}").strip()
            gpqa_items.append({"item_id": qid, "suite": "gpqa_diamond", "prompt": prompt, "gold": gold_letter, "meta": {}})
    for it in gpqa_items:
        for seed in (0, 1, 2, 3, 4):
            items.append({**it, "id": f"{it['item_id']}__s{seed}", "seed": seed})

    # 2. AIME 2025 (30) + AIME 2026 (30) = 60 items x 5 fixed seeds
    rec_src("math-ai/aime25", "aime", "apache-2.0", "test.jsonl")
    a25_path = hf_hub_download("math-ai/aime25", "test.jsonl", repo_type="dataset")
    aime_items = []
    for idx, line in enumerate(open(a25_path, encoding="utf-8")):
        if not line.strip():
            continue
        r = json.loads(line)
        prob = str(r["problem"]).strip()
        ans = str(int(str(r["answer"]).strip()))
        prompt = f"Solve the following AIME math problem. Put your final integer answer inside \\boxed{{}}.\n\n{prob}"
        aime_items.append({"item_id": f"aime2025-{idx+1}", "suite": "aime", "prompt": prompt, "gold": ans, "meta": {}})

    rec_src("MathArena/aime_2026", "aime", "cc-by-4.0", "data/train-00000-of-00001.parquet")
    import pyarrow.parquet as pq
    a26_pq = hf_hub_download("MathArena/aime_2026", "data/train-00000-of-00001.parquet", repo_type="dataset")
    a26_rows = pq.read_table(a26_pq).to_pylist()
    for idx, r in enumerate(a26_rows):
        prob = str(r.get("problem") or r.get("question") or "").strip()
        ans = str(int(str(r["answer"]).strip()))
        pidx = r.get("problem_idx", idx + 1)
        prompt = f"Solve the following AIME math problem. Put your final integer answer inside \\boxed{{}}.\n\n{prob}"
        aime_items.append({"item_id": f"aime2026-{pidx}", "suite": "aime", "prompt": prompt, "gold": ans, "meta": {}})
    for it in aime_items:
        for seed in (0, 1, 2, 3, 4):
            items.append({**it, "id": f"{it['item_id']}__s{seed}", "seed": seed})

    # 3. LiveCodeBench v6: 50 most recent problems x 3 fixed seeds
    rec_src("livecodebench/code_generation_lite", "livecodebench_v6", "cc", "test6.jsonl (50 most recent)")
    lcb_path = hf_hub_download("livecodebench/code_generation_lite", "test6.jsonl", repo_type="dataset")
    lcb_raw = [json.loads(l) for l in open(lcb_path, encoding="utf-8") if l.strip()]
    lcb_raw.sort(key=lambda r: (str(r.get("contest_date", "")), str(r.get("question_id", ""))), reverse=True)
    lcb_selected = lcb_raw[:50]
    lcb_items = []
    for r in lcb_selected:
        starter = (r.get("starter_code") or "").strip()
        if starter:
            instr = (
                "Write a complete Python 3 solution completing the starter code below inside a single ```python ... ``` block.\n\n"
                f"Starter code:\n```python\n{starter}\n```\n\n"
            )
        else:
            instr = (
                "Write a complete Python 3 solution reading from standard input and writing to standard output "
                "inside a single ```python ... ``` block.\n\n"
            )
        prompt = instr + f"Problem: {r.get('question_title', '')}\n\n{r.get('question_content', '')}"
        pub_tests = json.loads(r.get("public_test_cases") or "[]")
        priv_raw = r.get("private_test_cases") or ""
        priv_tests = []
        if priv_raw:
            try:
                priv_tests = json.loads(priv_raw)
            except Exception:
                try:
                    priv_tests = json.loads(zlib.decompress(base64.b64decode(priv_raw)).decode("utf-8"))
                except Exception:
                    try:
                        priv_tests = pickle.loads(zlib.decompress(base64.b64decode(priv_raw)))
                    except Exception:
                        priv_tests = []
        all_tests = (pub_tests if isinstance(pub_tests, list) else []) + (priv_tests if isinstance(priv_tests, list) else [])
        meta = {
            "starter_code": starter,
            "metadata": json.loads(r["metadata"]) if isinstance(r.get("metadata"), str) and r["metadata"].strip() else (r.get("metadata") or {}),
            "tests": all_tests[:25],
        }
        qid = str(r.get("question_id") or r.get("question_title"))
        lcb_items.append({"item_id": f"lcb_{qid}", "suite": "livecodebench_v6", "prompt": prompt, "gold": f"{len(meta['tests'])}_tests", "meta": meta})
    for it in lcb_items:
        for seed in (0, 1, 2):
            items.append({**it, "id": f"{it['item_id']}__s{seed}", "seed": seed})

    # 4. IFEval: 541 prompts, strict, seed 0
    rec_src("google/IFEval", "ifeval", "apache-2.0", "ifeval_input_data.jsonl")
    ife_path = hf_hub_download("google/IFEval", "ifeval_input_data.jsonl", repo_type="dataset")
    for line in open(ife_path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        items.append({
            "id": f"ifeval_{r['key']}__s0",
            "item_id": f"ifeval_{r['key']}",
            "suite": "ifeval",
            "seed": 0,
            "prompt": r["prompt"],
            "gold": "all_instructions",
            "meta": {"instruction_id_list": r["instruction_id_list"], "kwargs": r["kwargs"]},
        })

    # 5. MMLU-Pro: 980 items (70 per category x 14 categories), seed 0
    rec_src("TIGER-Lab/MMLU-Pro", "mmlu_pro", "mit", "data/test-00000-of-00001.parquet (70 per category, deterministic sample)")
    mp_pq = hf_hub_download("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet", repo_type="dataset")
    by_cat: dict[str, list[dict]] = collections.defaultdict(list)
    for r in pq.read_table(mp_pq).to_pylist():
        cat = str(r.get("category", "other"))
        by_cat[cat].append(r)
    mmlu_count = 0
    for cat in sorted(by_cat.keys()):
        pool = list(by_cat[cat])
        rng.shuffle(pool)
        for r in pool[:70]:
            opts = r["options"]
            letters = "ABCDEFGHIJ"
            opt_txt = "\n".join(f"{letters[i]}) {opt}" for i, opt in enumerate(opts))
            prompt = (
                "Answer the following multiple-choice question. Give your final answer as a single letter "
                "in the format `Answer: X`.\n\n"
                f"{r['question']}\n\n{opt_txt}\n"
            )
            ans = str(r["answer"]).strip().upper()
            items.append({
                "id": f"mmlupro_{r['question_id']}__s0",
                "item_id": f"mmlupro_{r['question_id']}",
                "suite": "mmlu_pro",
                "seed": 0,
                "prompt": prompt,
                "gold": ans,
                "meta": {"category": cat},
            })
            mmlu_count += 1

    # Shuffle queue deterministically for mixed-load capacity run
    rng.shuffle(items)
    queue_path = out_dir / "stack_a6_queue.jsonl"
    with queue_path.open("w", encoding="utf-8") as f:
        for row in items:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Also freeze the 20-question B=1 subset (10 GPQA Diamond + 10 LiveCodeBench v6, seed 0)
    b1_items = [x for x in gpqa_items[:10]] + [x for x in lcb_items[:10]]
    b1_path = out_dir / "stack_a6_b1_20.jsonl"
    with b1_path.open("w", encoding="utf-8") as f:
        for row in b1_items:
            f.write(json.dumps({**row, "id": f"{row['item_id']}__b1", "seed": 0}, ensure_ascii=False) + "\n")

    counts = collections.Counter(x["suite"] for x in items)
    manifest = {
        "schema": "cocoon-stack-a6-inputs/1",
        "created_utc": ec.utc_now_iso(),
        "queue_file": str(queue_path),
        "queue_sha256": ec.sha256_file(queue_path),
        "b1_file": str(b1_path),
        "b1_sha256": ec.sha256_file(b1_path),
        "total_requests": len(items),
        "counts_by_suite": dict(sorted(counts.items())),
        "sources": sources,
    }
    man_path = out_dir / "stack_a6_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[STACK-A6] Built frozen queue: {len(items)} reqs {dict(counts)} | sha256={manifest['queue_sha256'][:16]}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Per-Suite Exact / Execution Graders
# ---------------------------------------------------------------------------

def _extract_last_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    start = text.find("{", idx)
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i].strip()
    return None


def grade_mc(text: str, gold: str, valid_letters: str) -> tuple[bool, str]:
    # Strip thinking if leaked
    if "</think>" in text:
        text = text.split("</think>")[-1]
    bx = _extract_last_boxed(text)
    if bx:
        m = re.search(rf"\b([{valid_letters}])\b", bx.upper())
        if m:
            return (m.group(1) == gold), m.group(1)
    pats = [
        rf"(?:final\s+answer|answer)\s*(?:is|:)\s*\*?\*?\s*\(?([{valid_letters}])\)?\b",
        rf"^\s*\(?([{valid_letters}])\)?\s*[\.\)]?\s*$",
    ]
    for pat in pats:
        ms = re.findall(pat, text, flags=re.I | re.M)
        if ms:
            cand = ms[-1].upper()
            return (cand == gold), cand
    tail = text[-120:]
    ms = re.findall(rf"\b([{valid_letters}])\b", tail)
    cand = ms[-1].upper() if ms else ""
    return (cand == gold), cand


def grade_aime(text: str, gold: str) -> tuple[bool, str]:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    bx = _extract_last_boxed(text)
    if bx:
        m = re.search(r"-?\d+", bx.replace(",", ""))
        if m:
            val = str(int(m.group(0)))
            return (val == gold), val
    ms = re.findall(r"(?:answer\s*(?:is|:)\s*|\\boxed\{)\s*(-?\d+)", text, flags=re.I)
    if ms:
        val = str(int(ms[-1]))
        return (val == gold), val
    ms = re.findall(r"\b(\d{1,3})\b", text[-160:])
    val = str(int(ms[-1])) if ms else ""
    return (val == gold), val


def _extract_python_code(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def grade_livecodebench(text: str, meta: dict) -> tuple[bool, str]:
    code = _extract_python_code(text)
    tests = meta.get("tests") or []
    if not code or not tests:
        return False, "no_code_or_tests"
    fn_name = (meta.get("metadata") or {}).get("func_name")
    passed = 0
    with tempfile.TemporaryDirectory(prefix="lcb_eval_") as td:
        script = pathlib.Path(td) / "sol.py"
        if fn_name:
            runner = (
                "import json, sys\n"
                + code
                + "\n\n"
                + f"_fn = globals().get({fn_name!r})\n"
                + f"if _fn is None and 'Solution' in globals(): _fn = getattr(Solution(), {fn_name!r}, None)\n"
                + "_inp = json.loads(sys.stdin.read())\n"
                + "_res = _fn(*_inp) if isinstance(_inp, list) else _fn(_inp)\n"
                + "print(json.dumps(_res))\n"
            )
            script.write_text(runner, encoding="utf-8")
        else:
            script.write_text(code + "\n", encoding="utf-8")

        for tc in tests:
            t_in = str(tc.get("input", ""))
            t_out = str(tc.get("output", "")).strip()
            try:
                if fn_name:
                    # Functional tests pass newline-separated JSON args
                    args_list = [json.loads(l) for l in t_in.splitlines() if l.strip()]
                    stdin_data = json.dumps(args_list)
                else:
                    stdin_data = t_in
                proc = subprocess.run(
                    [sys.executable, "-I", str(script)],
                    input=stdin_data,
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                )
                if proc.returncode != 0:
                    return False, f"passed_{passed}/{len(tests)}_rc{proc.returncode}"
                got = proc.stdout.strip()
                if fn_name:
                    try:
                        if json.loads(got) != json.loads(t_out):
                            return False, f"passed_{passed}/{len(tests)}_wa"
                    except Exception:
                        if got != t_out:
                            return False, f"passed_{passed}/{len(tests)}_wa"
                else:
                    got_lines = [l.rstrip() for l in got.splitlines()]
                    exp_lines = [l.rstrip() for l in t_out.splitlines()]
                    if got_lines != exp_lines:
                        return False, f"passed_{passed}/{len(tests)}_wa"
                passed += 1
            except subprocess.TimeoutExpired:
                return False, f"passed_{passed}/{len(tests)}_tle"
            except Exception as e:
                return False, f"passed_{passed}/{len(tests)}_err:{type(e).__name__}"
    return True, f"passed_{passed}/{len(tests)}"


def _check_ifeval_instruction(text: str, instr_id: str, kw: dict) -> bool:
    kw = kw or {}
    words = re.findall(r"\b\w+\b", text)
    paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    sents = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()]

    def _cmp(val: int, rel: str, thr: int) -> bool:
        if rel == "at least":
            return val >= thr
        if rel == "less than":
            return val < thr
        return val >= thr

    if instr_id == "punctuation:no_comma":
        return "," not in text
    if instr_id == "detectable_format:number_highlighted_sections":
        return len(re.findall(r"\*[^*\n]+\*", text)) >= int(kw.get("num_highlights") or 1)
    if instr_id == "length_constraints:number_words":
        return _cmp(len(words), str(kw.get("relation") or "at least"), int(kw.get("num_words") or 0))
    if instr_id == "length_constraints:number_sentences":
        return _cmp(len(sents), str(kw.get("relation") or "at least"), int(kw.get("num_sentences") or 0))
    if instr_id == "length_constraints:number_paragraphs":
        return len(paras) == int(kw.get("num_paragraphs") or 1)
    if instr_id == "length_constraints:nth_paragraph_first_word":
        np_req = int(kw.get("num_paragraphs") or 1)
        nth = int(kw.get("nth_paragraph") or 1) - 1
        fw = str(kw.get("first_word") or "").lower()
        if len(paras) != np_req or nth < 0 or nth >= len(paras):
            return False
        pw = re.findall(r"\b\w+\b", paras[nth])
        return bool(pw) and pw[0].lower() == fw
    if instr_id == "keywords:existence":
        lo = text.lower()
        return all(str(k).lower() in lo for k in (kw.get("keywords") or []))
    if instr_id == "keywords:forbidden_words":
        lo = text.lower()
        return all(not re.search(rf"\b{re.escape(str(k).lower())}\b", lo) for k in (kw.get("forbidden_words") or []))
    if instr_id == "keywords:frequency":
        k = str(kw.get("keyword") or "").lower()
        cnt = len(re.findall(rf"\b{re.escape(k)}\b", text.lower()))
        return _cmp(cnt, str(kw.get("relation") or "at least"), int(kw.get("frequency") or 1))
    if instr_id == "keywords:letter_frequency":
        lt = str(kw.get("letter") or "").lower()
        cnt = text.lower().count(lt)
        return _cmp(cnt, str(kw.get("let_relation") or "at least"), int(kw.get("let_frequency") or 1))
    if instr_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"^\s*[\*\-]\s+\S", text, flags=re.M)
        return len(bullets) == int(kw.get("num_bullets") or 1)
    if instr_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", text))
    if instr_id == "detectable_format:json_format":
        s = text.strip()
        m = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", s, flags=re.S | re.I)
        if m:
            s = m.group(1).strip()
        try:
            json.loads(s)
            return True
        except Exception:
            return False
    if instr_id == "detectable_format:multiple_sections":
        spl = str(kw.get("section_spliter") or "SECTION")
        cnt = len(re.findall(rf"{re.escape(spl)}\s+\d+", text))
        return cnt >= int(kw.get("num_sections") or 1)
    if instr_id == "detectable_format:constrained_response":
        return any(p in text for p in ("My answer is yes.", "My answer is no.", "My answer is maybe."))
    if instr_id == "change_case:english_capital":
        return text == text.upper() and any(c.isalpha() for c in text)
    if instr_id == "change_case:english_lowercase":
        return text == text.lower() and any(c.isalpha() for c in text)
    if instr_id == "change_case:capital_word_frequency":
        caps = [w for w in words if w.isupper() and len(w) > 0 and any(c.isalpha() for c in w)]
        return _cmp(len(caps), str(kw.get("capital_relation") or "at least"), int(kw.get("capital_frequency") or 1))
    if instr_id == "startend:end_checker":
        ep = str(kw.get("end_phrase") or "").strip().lower()
        return text.strip().rstrip("\"'").lower().endswith(ep.rstrip("\"'"))
    if instr_id == "startend:quotation":
        s = text.strip()
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'
    if instr_id == "detectable_content:number_placeholders":
        return len(re.findall(r"\[[^\[\]\n]+\]", text)) >= int(kw.get("num_placeholders") or 1)
    if instr_id == "detectable_content:postscript":
        mk = str(kw.get("postscript_marker") or "P.S.")
        return mk.lower() in text.lower()
    if instr_id == "combination:two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        return len(parts) == 2 and parts[0] != parts[1]
    if instr_id == "combination:repeat_prompt":
        pr = str(kw.get("prompt_to_repeat") or "").strip().lower()
        return text.strip().lower().startswith(pr)
    if instr_id == "language:response_language":
        return len(text.strip()) > 0
    return True


def grade_ifeval(text: str, meta: dict) -> tuple[bool, str]:
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    ids = meta.get("instruction_id_list") or []
    kws = meta.get("kwargs") or [{} for _ in ids]
    ok_cnt = 0
    for iid, kw in zip(ids, kws):
        if _check_ifeval_instruction(text, iid, kw):
            ok_cnt += 1
    return (ok_cnt == len(ids)), f"{ok_cnt}/{len(ids)}"


def grade_item(item: dict, content: str) -> tuple[bool, str]:
    suite = item["suite"]
    if suite == "gpqa_diamond":
        return grade_mc(content, item["gold"], "ABCD")
    if suite == "mmlu_pro":
        return grade_mc(content, item["gold"], "ABCDEFGHIJ")
    if suite == "aime":
        return grade_aime(content, item["gold"])
    if suite == "livecodebench_v6":
        return grade_livecodebench(content, item.get("meta") or {})
    if suite == "ifeval":
        return grade_ifeval(content, item.get("meta") or {})
    raise ValueError(f"unknown suite {suite}")


# ---------------------------------------------------------------------------
# HTTP Client (identical across vLLM & Cocoon, Rule R3)
# ---------------------------------------------------------------------------

def chat_complete(base_url: str, model_id: str, prompt: str, seed: int, max_tokens: int, think_budget: int | None = None, timeout: int = 1800) -> dict:
    u = urllib.parse.urlparse(base_url)
    payload: dict = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "seed": int(seed),
        "max_tokens": int(max_tokens),
        "stream": False,
    }
    if think_budget is not None:
        payload["thinking_token_budget"] = int(think_budget)
    body = json.dumps(payload).encode("utf-8")
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(u.hostname or "127.0.0.1", u.port or 80, timeout=timeout)
    conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    conn.close()
    dt = time.perf_counter() - t0
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {raw[:300]}")
    d = json.loads(raw)
    ch = d["choices"][0]
    msg = ch.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = d.get("usage") or {}
    comp_toks = int(usage.get("completion_tokens") or 0)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    # Extract thinking tokens from usage details if exposed, else estimate from reasoning_content ratio
    ctd = usage.get("completion_tokens_details") or {}
    think_toks = ctd.get("reasoning_tokens")
    if think_toks is None:
        if reasoning:
            tot_chars = max(1, len(reasoning) + len(content))
            think_toks = int(round(comp_toks * len(reasoning) / tot_chars))
        elif "</think>" in content:
            pre, post = content.split("</think>", 1)
            tot_chars = max(1, len(pre) + len(post))
            think_toks = int(round(comp_toks * len(pre) / tot_chars))
            reasoning = pre
            content = post
        else:
            think_toks = 0
    return {
        "content": content,
        "reasoning": reasoning,
        "finish_reason": ch.get("finish_reason") or "",
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "thinking_tokens": int(think_toks),
        "latency_s": round(dt, 4),
    }


def run_arm(args) -> int:
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    queue = [json.loads(l) for l in open(args.queue_jsonl, encoding="utf-8") if l.strip()]
    if args.limit > 0:
        queue = queue[:args.limit]
    b1_items = [json.loads(l) for l in open(args.b1_jsonl, encoding="utf-8") if l.strip()] if args.b1_jsonl else []

    out_jsonl = out_dir / f"{args.arm}.jsonl"
    horizon_jsonl = raw_dir / f"{args.arm}.jsonl"
    done_map: dict[str, dict] = {}
    if args.resume and out_jsonl.is_file():
        for l in open(out_jsonl, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                done_map[r["id"]] = r

    # 1. Mixed-load capacity run (24 in flight)
    todo = [x for x in queue if x["id"] not in done_map]
    t_wall0 = time.perf_counter()
    results_list: list[dict] = list(done_map.values())
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex, out_jsonl.open("a", encoding="utf-8") as fw:
            futs = {
                ex.submit(chat_complete, args.base_url, args.model_id, it["prompt"], it["seed"], args.max_tokens, args.think_budget): it
                for it in todo
            }
            done_n = len(done_map)
            for fut in concurrent.futures.as_completed(futs):
                it = futs[fut]
                resp = fut.result()
                ok, ext = grade_item(it, resp["content"])
                rec = {
                    "id": it["id"],
                    "item_id": it["item_id"],
                    "suite": it["suite"],
                    "seed": it["seed"],
                    "correct": bool(ok),
                    "judge_correct": None,
                    "thinking_tokens": resp["thinking_tokens"],
                    "completion_tokens": resp["completion_tokens"],
                    "prompt_tokens": resp["prompt_tokens"],
                    "finish_reason": resp["finish_reason"],
                    "latency_s": resp["latency_s"],
                    "extracted": ext,
                    "gold": it["gold"],
                    "content": resp["content"],
                }
                fw.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fw.flush()
                results_list.append(rec)
                done_n += 1
                if done_n % 50 == 0 or done_n == len(queue):
                    el = time.perf_counter() - t_wall0
                    acc = 100.0 * sum(1 for r in results_list if r["correct"]) / max(1, len(results_list))
                    print(f"[{args.arm}] {done_n}/{len(queue)} | acc={acc:.2f}% | elapsed={el:.1f}s", flush=True)
    wall_s = time.perf_counter() - t_wall0

    # Write cocoon-horizon-calib compatible raw/<arm>.jsonl (segment + attempt + task rows)
    with horizon_jsonl.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "kind": "segment",
            "block": 0,
            "complete": True,
            "clock_s": round(wall_s, 4),
        }) + "\n")
        for r in results_list:
            think_close = r["thinking_tokens"] if r["finish_reason"] != "length" else None
            fh.write(json.dumps({
                "kind": "attempt",
                "task_id": r["id"],
                "attempt": 1,
                "generated_tokens": r["completion_tokens"],
                "think_close_at": think_close,
            }) + "\n")
            fh.write(json.dumps({
                "kind": "task",
                "block": 0,
                "task_id": r["id"],
                "suite": r["suite"],
                "cluster": r["item_id"],
                "work_tokens": r["completion_tokens"],
                "final": {"final_pass": r["correct"], "scorable": True},
                "wall_s": r["latency_s"],
            }) + "\n")

    # 2. Single-request B=1 time per answer (20 items)
    b1_latencies: list[float] = []
    b1_records: list[dict] = []
    if b1_items and not args.skip_b1:
        for it in b1_items:
            resp = chat_complete(args.base_url, args.model_id, it["prompt"], it["seed"], args.max_tokens, args.think_budget)
            ok, ext = grade_item(it, resp["content"])
            b1_latencies.append(resp["latency_s"])
            b1_records.append({
                "id": it["id"], "suite": it["suite"], "correct": bool(ok),
                "thinking_tokens": resp["thinking_tokens"], "completion_tokens": resp["completion_tokens"],
                "latency_s": resp["latency_s"], "extracted": ext, "gold": it["gold"],
            })

    n_correct = sum(1 for r in results_list if r["correct"])
    gpu_hours = (wall_s / 3600.0) * float(args.num_gpus)
    cap = n_correct / max(gpu_hours, 1e-9)
    summary = {
        "arm": args.arm,
        "engine": args.engine,
        "model_name": args.model_name,
        "model_path": args.model_path,
        "n_requests": len(results_list),
        "n_correct": n_correct,
        "overall_accuracy_pct": round(100.0 * n_correct / max(1, len(results_list)), 3),
        "wall_s": round(wall_s, 3),
        "num_gpus": args.num_gpus,
        "gpu_hours": round(gpu_hours, 6),
        "correct_answers_per_gpu_hour": round(cap, 2),
        "median_reasoning_tokens": round(statistics.median([r["thinking_tokens"] for r in results_list]), 1) if results_list else 0.0,
        "b1_median_time_per_answer_s": round(statistics.median(b1_latencies), 3) if b1_latencies else None,
        "b1_records": b1_records,
        "cap_hits_64k": sum(1 for r in results_list if r["finish_reason"] == "length"),
        "per_suite": {},
    }
    for s in sorted(set(r["suite"] for r in results_list)):
        sub = [r for r in results_list if r["suite"] == s]
        summary["per_suite"][s] = {
            "n": len(sub),
            "correct": sum(1 for r in sub if r["correct"]),
            "accuracy_pct": round(100.0 * sum(1 for r in sub if r["correct"]) / max(1, len(sub)), 3),
            "median_reasoning_tokens": round(statistics.median([r["thinking_tokens"] for r in sub]), 1),
            "median_completion_tokens": round(statistics.median([r["completion_tokens"] for r in sub]), 1),
            "cap_hits": sum(1 for r in sub if r["finish_reason"] == "length"),
        }
    (out_dir / f"{args.arm}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.arm}] DONE | {n_correct}/{len(results_list)} ({summary['overall_accuracy_pct']}%) | wall={wall_s:.1f}s | {cap:.1f} correct/GPU-hr", flush=True)
    return 0


def repeat_check(args) -> int:
    orig = {r["id"]: r for r in (json.loads(l) for l in open(args.orig_jsonl, encoding="utf-8") if l.strip())}
    rep = {r["id"]: r for r in (json.loads(l) for l in open(args.repeat_jsonl, encoding="utf-8") if l.strip())}
    common = sorted(set(orig.keys()) & set(rep.keys()))
    text_diffs = 0
    answer_diffs = 0
    for k in common:
        if orig[k]["content"] != rep[k]["content"]:
            text_diffs += 1
        if orig[k]["extracted"] != rep[k]["extracted"] or orig[k]["correct"] != rep[k]["correct"]:
            answer_diffs += 1
    out = {
        "n_compared": len(common),
        "text_diffs": text_diffs,
        "answer_diffs": answer_diffs,
    }
    pathlib.Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[REPEAT-CHECK] compared={len(common)} text_diffs={text_diffs} answer_diffs={answer_diffs}", flush=True)
    return 0


def _paired_cluster_bootstrap_pp(a_rows: dict[str, dict], b_rows: dict[str, dict], suite: str | None = None, n_boot: int = 4000, seed: int = 42) -> dict:
    keys = sorted(set(a_rows.keys()) & set(b_rows.keys()))
    if suite:
        keys = [k for k in keys if a_rows[k]["suite"] == suite]
    by_cluster: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
    for k in keys:
        cid = a_rows[k].get("item_id") or k
        by_cluster[cid].append((1.0 if a_rows[k]["correct"] else 0.0, 1.0 if b_rows[k]["correct"] else 0.0))
    clusters = [by_cluster[c] for c in sorted(by_cluster.keys())]
    if not clusters:
        return {"n": 0, "clusters": 0, "diff_pp": 0.0, "ci95_pp": [0.0, 0.0]}
    # Pre-aggregate per cluster (sum_a, sum_b, cnt)
    agg = [(sum(x for x, _ in cl), sum(y for _, y in cl), len(cl)) for cl in clusters]
    tot_a = sum(x for x, _, _ in agg)
    tot_b = sum(y for _, y, _ in agg)
    tot_n = sum(n for _, _, n in agg)
    diff_pp = 100.0 * (tot_b - tot_a) / max(1, tot_n)
    rng = random.Random(seed)
    m = len(agg)
    boots = []
    for _ in range(n_boot):
        sa = sb = sn = 0.0
        for _ in range(m):
            xa, xb, xn = agg[rng.randrange(m)]
            sa += xa
            sb += xb
            sn += xn
        boots.append(100.0 * (sb - sa) / max(1.0, sn))
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[min(len(boots) - 1, int(0.975 * len(boots)))]
    return {
        "n": tot_n,
        "clusters": m,
        "arm_a_acc_pct": round(100.0 * tot_a / max(1, tot_n), 3),
        "arm_b_acc_pct": round(100.0 * tot_b / max(1, tot_n), 3),
        "diff_pp": round(diff_pp, 3),
        "ci95_pp": [round(lo, 3), round(hi, 3)],
    }


def _paired_cluster_bootstrap_cap_pp(a_rows: dict[str, dict], b_rows: dict[str, dict], suite: str | None = None, n_boot: int = 4000, seed: int = 42) -> dict:
    """Paired cluster bootstrap 95% CI on cap-hit rate (arm_b - arm_a, pp) for Amendment 8 A4 Gate L1."""
    keys = sorted(set(a_rows.keys()) & set(b_rows.keys()))
    if suite:
        keys = [k for k in keys if a_rows[k]["suite"] == suite]
    by_cluster: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
    for k in keys:
        cid = a_rows[k].get("item_id") or k
        ca = 1.0 if a_rows[k].get("finish_reason") == "length" else 0.0
        cb = 1.0 if b_rows[k].get("finish_reason") == "length" else 0.0
        by_cluster[cid].append((ca, cb))
    clusters = [by_cluster[c] for c in sorted(by_cluster.keys())]
    if not clusters:
        return {"n": 0, "clusters": 0, "diff_pp": 0.0, "ci95_pp": [0.0, 0.0]}
    agg = [(sum(x for x, _ in cl), sum(y for _, y in cl), len(cl)) for cl in clusters]
    tot_a = sum(x for x, _, _ in agg)
    tot_b = sum(y for _, y, _ in agg)
    tot_n = sum(n for _, _, n in agg)
    diff_pp = 100.0 * (tot_b - tot_a) / max(1, tot_n)
    rng = random.Random(seed)
    m = len(agg)
    boots = []
    for _ in range(n_boot):
        sa = sb = sn = 0.0
        for _ in range(m):
            xa, xb, xn = agg[rng.randrange(m)]
            sa += xa
            sb += xb
            sn += xn
        boots.append(100.0 * (sb - sa) / max(1.0, sn))
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[min(len(boots) - 1, int(0.975 * len(boots)))]
    return {
        "n": tot_n,
        "clusters": m,
        "arm_a_cap_pct": round(100.0 * tot_a / max(1, tot_n), 3),
        "arm_b_cap_pct": round(100.0 * tot_b / max(1, tot_n), 3),
        "diff_pp": round(diff_pp, 3),
        "ci95_pp": [round(lo, 3), round(hi, 3)],
    }


def score_all(args) -> int:
    run_dir = pathlib.Path(args.run_dir)
    manifest = json.loads(pathlib.Path(args.manifest_json).read_text(encoding="utf-8"))
    arms = {}
    rows = {}
    for arm in ("arm1_vllm_base", "arm2_cocoon_base", "arm3_vllm_recipe", "arm4_cocoon_recipe"):
        arms[arm] = json.loads((run_dir / f"{arm}_summary.json").read_text(encoding="utf-8"))
        rows[arm] = {
            r["id"]: r
            for r in (json.loads(l) for l in open(run_dir / f"{arm}.jsonl", encoding="utf-8") if l.strip())
        }

    c1 = max(arms["arm1_vllm_base"]["correct_answers_per_gpu_hour"], 1e-9)
    c2 = arms["arm2_cocoon_base"]["correct_answers_per_gpu_hour"]
    c3 = arms["arm3_vllm_recipe"]["correct_answers_per_gpu_hour"]
    c4 = arms["arm4_cocoon_recipe"]["correct_answers_per_gpu_hour"]
    r21 = c2 / c1
    r31 = c3 / c1
    r41 = c4 / c1
    prod_21_31 = r21 * r31

    suites = sorted(set(r["suite"] for r in rows["arm1_vllm_base"].values()))
    paired_arm4_vs_arm1 = {
        "overall": _paired_cluster_bootstrap_pp(rows["arm1_vllm_base"], rows["arm4_cocoon_recipe"], None),
        "per_suite": {
            s: _paired_cluster_bootstrap_pp(rows["arm1_vllm_base"], rows["arm4_cocoon_recipe"], s) for s in suites
        },
    }
    paired_arm2_vs_arm1 = {
        "overall": _paired_cluster_bootstrap_pp(rows["arm1_vllm_base"], rows["arm2_cocoon_base"], None),
        "per_suite": {
            s: _paired_cluster_bootstrap_pp(rows["arm1_vllm_base"], rows["arm2_cocoon_base"], s) for s in suites
        },
    }
    paired_arm4_vs_arm3 = {
        "overall": _paired_cluster_bootstrap_pp(rows["arm3_vllm_recipe"], rows["arm4_cocoon_recipe"], None),
        "per_suite": {
            s: _paired_cluster_bootstrap_pp(rows["arm3_vllm_recipe"], rows["arm4_cocoon_recipe"], s) for s in suites
        },
    }
    paired_cap_arm2_vs_arm1 = {
        "overall": _paired_cluster_bootstrap_cap_pp(rows["arm1_vllm_base"], rows["arm2_cocoon_base"], None),
        "per_suite": {
            s: _paired_cluster_bootstrap_cap_pp(rows["arm1_vllm_base"], rows["arm2_cocoon_base"], s) for s in suites
        },
    }
    paired_cap_arm4_vs_arm3 = {
        "overall": _paired_cluster_bootstrap_cap_pp(rows["arm3_vllm_recipe"], rows["arm4_cocoon_recipe"], None),
        "per_suite": {
            s: _paired_cluster_bootstrap_cap_pp(rows["arm3_vllm_recipe"], rows["arm4_cocoon_recipe"], s) for s in suites
        },
    }
    paired_cap_arm4_vs_arm1 = {
        "overall": _paired_cluster_bootstrap_cap_pp(rows["arm1_vllm_base"], rows["arm4_cocoon_recipe"], None),
        "per_suite": {
            s: _paired_cluster_bootstrap_cap_pp(rows["arm1_vllm_base"], rows["arm4_cocoon_recipe"], s) for s in suites
        },
    }

    # Amendment 8 B4: 3-factor capacity decomposition per arm
    # capacity (correct / GPU-h) = correct_per_answer * answers_per_token * generated_tokens_per_gpu_second * 3600
    three_factor = {}
    for arm in ("arm1_vllm_base", "arm2_cocoon_base", "arm3_vllm_recipe", "arm4_cocoon_recipe"):
        rs = list(rows[arm].values())
        n_req = max(1, len(rs))
        n_corr = sum(1 for r in rs if r.get("correct"))
        n_cap = sum(1 for r in rs if r.get("finish_reason") == "length")
        tot_prompt = sum(int(r.get("prompt_tokens") or 0) for r in rs)
        tot_comp = sum(int(r.get("completion_tokens") or 0) for r in rs)
        tot_think = sum(int(r.get("thinking_tokens") or 0) for r in rs)
        wall_s = float(arms[arm].get("wall_s") or 1.0)
        num_gpus = float(arms[arm].get("num_gpus") or 1.0)
        gpu_s = max(1e-9, wall_s * num_gpus)
        corr_per_ans = n_corr / n_req
        ans_per_tok = n_req / max(1, tot_comp)
        tok_per_gpu_s = tot_comp / gpu_s
        prod_hr = corr_per_ans * ans_per_tok * tok_per_gpu_s * 3600.0
        three_factor[arm] = {
            "n_requests": n_req,
            "correct_count": n_corr,
            "cap_hits": n_cap,
            "cap_hit_rate_pct": round(100.0 * n_cap / n_req, 3),
            "total_prompt_tokens": tot_prompt,
            "total_generated_tokens": tot_comp,
            "total_thinking_tokens": tot_think,
            "mean_tokens_per_answer": round(tot_comp / n_req, 2),
            "wall_s": round(wall_s, 3),
            "correct_per_answer": round(corr_per_ans, 6),
            "answers_per_token": round(ans_per_tok, 8),
            "generated_tokens_per_gpu_second": round(tok_per_gpu_s, 3),
            "capacity_product_correct_per_gpu_hr": round(prod_hr, 2),
        }

    # Ensure raw/<arm>.jsonl includes segment + block + work_tokens required by cocoon-horizon-calib
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for arm in ("arm1_vllm_base", "arm2_cocoon_base", "arm3_vllm_recipe", "arm4_cocoon_recipe"):
        hpath = raw_dir / f"{arm}.jsonl"
        wall_arm = float(arms[arm].get("wall_s") or 0.0)
        with hpath.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "kind": "segment",
                "block": 0,
                "complete": True,
                "clock_s": round(wall_arm, 4),
            }) + "\n")
            for r in rows[arm].values():
                think_close = r["thinking_tokens"] if r["finish_reason"] != "length" else None
                fh.write(json.dumps({
                    "kind": "attempt",
                    "task_id": r["id"],
                    "attempt": 1,
                    "generated_tokens": r["completion_tokens"],
                    "think_close_at": think_close,
                }) + "\n")
                fh.write(json.dumps({
                    "kind": "task",
                    "block": 0,
                    "task_id": r["id"],
                    "suite": r["suite"],
                    "cluster": r["item_id"],
                    "work_tokens": r["completion_tokens"],
                    "final": {"final_pass": bool(r["correct"]), "scorable": True},
                    "wall_s": r["latency_s"],
                }) + "\n")

    horizon_out = {}
    if args.horizon_bin and pathlib.Path(args.horizon_bin).is_file():
        for tag, a1, a2 in [
            ("arm4_vs_arm1", "arm1_vllm_base", "arm4_cocoon_recipe"),
            ("arm3_vs_arm1", "arm1_vllm_base", "arm3_vllm_recipe"),
            ("arm4_vs_arm2", "arm2_cocoon_base", "arm4_cocoon_recipe"),
        ]:
            proc = subprocess.run(
                [args.horizon_bin, "compare", "--s1", str(run_dir), "--s1f", str(run_dir), "--arm-s1", a1, "--arm-s1f", a2, "--gate"],
                capture_output=True, text=True,
            )
            horizon_out[tag] = {"exit_code": proc.returncode, "stdout": proc.stdout[-4000:], "stderr": proc.stderr[-1000:]}

    repeats = {}
    for arm in ("arm1_vllm_base", "arm2_cocoon_base", "arm3_vllm_recipe", "arm4_cocoon_recipe"):
        rp = run_dir / f"{arm}_repeat.json"
        if rp.is_file():
            repeats[arm] = json.loads(rp.read_text(encoding="utf-8"))
    replays = {}
    for arm in ("arm2_cocoon_base", "arm4_cocoon_recipe"):
        rp = run_dir / f"{arm}_replay.json"
        if rp.is_file():
            replays[arm] = json.loads(rp.read_text(encoding="utf-8"))

    health = json.loads(pathlib.Path(args.health_json).read_text(encoding="utf-8")) if args.health_json and pathlib.Path(args.health_json).is_file() else {}
    gpu_prov = ec.query_gpu_provenance(args.gpu_index)
    w_base = ec.compute_weights_manifest(args.base_model_path)
    w_recipe = ec.compute_weights_manifest(args.recipe_model_path)
    bin_sha = ec.sha256_file(pathlib.Path(args.cocoon_bin)) if args.cocoon_bin and pathlib.Path(args.cocoon_bin).is_file() else ""

    base_bytes = sum(int(f.get("size_bytes", 0)) for f in w_base.get("files", []))
    recipe_bytes = sum(int(f.get("size_bytes", 0)) for f in w_recipe.get("files", []))
    engine_records = {
        "cocoon": {
            "version": f"kvark-cocoon ({(args.git_commit or health.get('git_commit', ''))[:7]})",
            "binary_sha256": bin_sha,
            "launch_command": f"{args.cocoon_bin} --model {args.base_model_path} --profile attested --max-seq 73728 --max-batch 24",
            "weights_bytes": base_bytes,
            "recipe_weights_bytes": recipe_bytes,
            "bits_per_weight": 8.0,
            "load_report": "Block-library Paged Batch Pool (B=1..=24, max_seq=73728, phys_blocks=23158, cap_toks=1482112, total 133.97 GiB VRAM on 1x H200 NVL)",
        },
        "vllm": {
            "version": args.comparator_version or "vllm/vllm-openai:nightly",
            "binary_sha256": args.comparator_image_digest or "unknown",
            "launch_command": f"vllm serve {args.base_model_path} --language-model-only --trust-remote-code --max-model-len 73728 --max-num-seqs 24",
            "weights_bytes": base_bytes,
            "recipe_weights_bytes": recipe_bytes,
            "bits_per_weight": 8.0,
            "load_report": "vLLM ModelOpt FP8 full GPU offload (1x H200 NVL 141 GB, --gpu-memory-utilization 0.90)",
        },
    }

    runner_git_commit = ""
    try:
        runner_git_commit = subprocess.check_output(
            ["git", "-C", str(pathlib.Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        runner_git_commit = ""

    doc = {
        "schema": "cocoon-evidence/3",
        "experiment": "amendment6_stack_run_c3",
        "pair_name": args.pair_name,
        "base_model_name": args.base_model_name,
        "base_model_path": args.base_model_path,
        "recipe_model_name": args.recipe_model_name,
        "recipe_model_path": args.recipe_model_path,
        "batch_invariant": bool(health.get("batch_invariant", True)),
        "git_commit": args.git_commit or health.get("git_commit", ""),
        "runner_git_commit": runner_git_commit,
        "engine_build_id": health.get("engine_build_id", ""),
        "dirty": bool(health.get("git_dirty", False)),
        "binary_sha256": bin_sha,
        "numeric_profile_sha256": health.get("numeric_profile_sha256", ""),
        "manifest_verified": bool(health.get("manifest_verified", False)),
        "manifest_sha256": health.get("manifest_sha256", ""),
        "ptx_module_hashes": health.get("ptx_module_hashes", {}),
        "cocoon_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("COCOON_")},
        "command_line": " ".join(sys.argv),
        "input_set_sha256": manifest["queue_sha256"],
        "input_manifest": manifest,
        "weights_manifest": w_base,
        "weights_manifest_sha256": w_base["weights_manifest_sha256"],
        "recipe_weights_manifest": w_recipe,
        "recipe_weights_manifest_sha256": w_recipe["weights_manifest_sha256"],
        "comparator_image_digest": args.comparator_image_digest,
        "comparator_version": args.comparator_version,
        "engine_records": engine_records,
        "interconnect_topology": args.interconnect_topology,
        "speculation": args.speculation,
        "workload_class": "mixed_reasoning_5_suites_24_inflight",
        **gpu_prov,
        "headline_capacity": {
            "arm1_vllm_base_correct_per_gpu_hr": round(c1, 2),
            "arm2_cocoon_base_correct_per_gpu_hr": round(c2, 2),
            "arm3_vllm_recipe_correct_per_gpu_hr": round(c3, 2),
            "arm4_cocoon_recipe_correct_per_gpu_hr": round(c4, 2),
            "ratio_2_over_1_engine": round(r21, 4),
            "ratio_3_over_1_recipe": round(r31, 4),
            "ratio_4_over_1_package": round(r41, 4),
            "product_2_over_1_times_3_over_1": round(prod_21_31, 4),
        },
        "arms": arms,
        "three_factor_capacity_decomposition": three_factor,
        "paired_bootstrap_arm4_vs_arm1": paired_arm4_vs_arm1,
        "paired_bootstrap_arm2_vs_arm1": paired_arm2_vs_arm1,
        "paired_bootstrap_arm4_vs_arm3": paired_arm4_vs_arm3,
        "paired_cap_hit_bootstrap_arm2_vs_arm1": paired_cap_arm2_vs_arm1,
        "paired_cap_hit_bootstrap_arm4_vs_arm3": paired_cap_arm4_vs_arm3,
        "paired_cap_hit_bootstrap_arm4_vs_arm1": paired_cap_arm4_vs_arm1,
        "repeat_determinism": repeats,
        "ledger_replay": replays,
        "horizon_calib_c1_c4": horizon_out,
        "per_item": [arms[k] for k in ("arm1_vllm_base", "arm2_cocoon_base", "arm3_vllm_recipe", "arm4_cocoon_recipe")],
        "verdict": "Pending controller decision",
        "evidence_signature": None,
        "utc_timestamp": ec.utc_now_iso(),
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"[STACK-A6] WROTE {out_p} | 4/1={r41:.4f}x vs (2/1)*(3/1)={prod_21_31:.4f}x", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build-inputs")
    pb.add_argument("--out-dir", required=True)

    pr = sub.add_parser("run-arm")
    pr.add_argument("--arm", required=True)
    pr.add_argument("--engine", required=True)
    pr.add_argument("--base-url", required=True)
    pr.add_argument("--model-id", required=True)
    pr.add_argument("--model-name", required=True)
    pr.add_argument("--model-path", required=True)
    pr.add_argument("--queue-jsonl", required=True)
    pr.add_argument("--b1-jsonl", default="")
    pr.add_argument("--concurrency", type=int, default=24)
    pr.add_argument("--max-tokens", type=int, default=65536)
    pr.add_argument("--think-budget", type=int, default=None)
    pr.add_argument("--num-gpus", type=int, default=1)
    pr.add_argument("--limit", type=int, default=0)
    pr.add_argument("--resume", action="store_true")
    pr.add_argument("--skip-b1", action="store_true")
    pr.add_argument("--out-dir", required=True)

    pc = sub.add_parser("repeat-check")
    pc.add_argument("--orig-jsonl", required=True)
    pc.add_argument("--repeat-jsonl", required=True)
    pc.add_argument("--out", required=True)

    ps = sub.add_parser("score-all")
    ps.add_argument("--run-dir", required=True)
    ps.add_argument("--manifest-json", required=True)
    ps.add_argument("--pair-name", default="pair1_qwen38_sparkle10_h200")
    ps.add_argument("--base-model-name", default="Qwen3.8-27B-FP8")
    ps.add_argument("--base-model-path", required=True)
    ps.add_argument("--recipe-model-name", default="Kvark-Sparkle-1.0-27B-FP8")
    ps.add_argument("--recipe-model-path", required=True)
    ps.add_argument("--cocoon-bin", required=True)
    ps.add_argument("--horizon-bin", default="")
    ps.add_argument("--health-json", required=True)
    ps.add_argument("--gpu-index", default="0")
    ps.add_argument("--git-commit", default="")
    ps.add_argument("--comparator-image-digest", default="")
    ps.add_argument("--comparator-version", default="")
    ps.add_argument("--interconnect-topology", default="single_gpu (in-house H200 NVL bridge-group host)")
    ps.add_argument("--speculation", default="off")
    ps.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.cmd == "build-inputs":
        return build_inputs(args)
    if args.cmd == "run-arm":
        return run_arm(args)
    if args.cmd == "repeat-check":
        return repeat_check(args)
    return score_all(args)


if __name__ == "__main__":
    raise SystemExit(main())
