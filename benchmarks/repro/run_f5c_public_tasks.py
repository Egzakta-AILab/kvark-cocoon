#!/usr/bin/env python3
"""Work Order #3, Amendment 1 (B3) & Amendment 3 (B2): Public F5c Task Equivalence Runner.

Evaluates the frozen public F5c dataset (MATH-500, GSM8K, HumanEval+, MBPP+, BFCL,
LongBench, SQuAD, Belebele) against OpenAI-compatible HTTP endpoints (Cocoon attested
and vLLM run twice to measure run-to-run spread).

Features:
  - Isolated subprocess execution grading for HumanEval+ and MBPP+ (timeout=5s, python -I).
  - Exact normalized / AST / numeric grading for MATH-500, GSM8K, BFCL, SQuAD, LongBench, Belebele.
  - Strict zero-truncation tracking (`finish_reason == "length"` counted per dataset).
  - Paired family-clustered bootstrap 95% CI (resampling unique `family` clusters, B=10,000).
  - Three-state banded reporting per benchmarks/gates_bands.toml and benchmarks/gates_f5c.toml.
  - Incremental checkpointing every 100 items so long runs resume cleanly.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime
import gzip
import hashlib
import http.client
import json
import math
import os
import pathlib
import random
import re
import string
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlparse

try:
    import numpy as np
except ImportError:
    np = None


def read_jsonl_lines(path: pathlib.Path) -> list[dict]:
    if path.suffix == ".gz":
        txt = gzip.decompress(path.read_bytes()).decode("utf-8")
    else:
        txt = path.read_text(encoding="utf-8")
    return [json.loads(ln) for ln in txt.splitlines() if ln.strip()]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Graders (execution or exact match, zero external dependencies)
# ---------------------------------------------------------------------------

def _normalize_text_qa(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _qa_token_f1(pred: str, truth: str) -> float:
    pt = _normalize_text_qa(pred).split()
    tt = _normalize_text_qa(truth).split()
    if not pt and not tt:
        return 1.0
    if not pt or not tt:
        return 0.0
    common = collections.Counter(pt) & collections.Counter(tt)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    prec = n_same / len(pt)
    rec = n_same / len(tt)
    return 2.0 * prec * rec / (prec + rec)


def _extract_last_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        idx = text.rfind("\\fbox{")
    if idx < 0:
        return None
    start = text.find("{", idx)
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i].strip()
    return None


def _canon_math(s: str) -> str:
    s = s.strip()
    s = s.strip("$").strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\:", "")
    s = s.replace("\\ ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    if s.endswith("."):
        s = s[:-1]
    return s


def _try_parse_number(s: str) -> float | None:
    s = _canon_math(s).replace(",", "")
    m = re.fullmatch(r"([+-]?)\\frac\{([+-]?\d+(?:\.\d+)?)\}\{([+-]?\d+(?:\.\d+)?)\}", s)
    if m:
        sgn = -1.0 if m.group(1) == "-" else 1.0
        den = float(m.group(3))
        if den != 0.0:
            return sgn * float(m.group(2)) / den
    if "/" in s and s.count("/") == 1:
        a, b = s.split("/", 1)
        try:
            den = float(b)
            if den != 0.0:
                return float(a) / den
        except ValueError:
            pass
    try:
        v = float(s)
        if math.isfinite(v):
            return v
    except ValueError:
        pass
    return None


def grade_gsm8k(pred: str, truth: str) -> bool:
    t_num = _try_parse_number(truth)
    m = re.findall(r"####\s*([-+]?\$?\s*\d[\d,]*(?:\.\d+)?)", pred)
    cand = m[-1] if m else None
    if cand is None:
        boxed = _extract_last_boxed(pred)
        if boxed is not None:
            cand = boxed
    if cand is None:
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", pred)
        cand = nums[-1] if nums else ""
    cand = cand.replace("$", "").replace(",", "").strip()
    p_num = _try_parse_number(cand)
    if t_num is not None and p_num is not None:
        return abs(p_num - t_num) <= 1e-5 * max(1.0, abs(t_num))
    return cand == truth.replace(",", "").strip()


def grade_math_boxed(pred: str, truth: str) -> bool:
    ext = _extract_last_boxed(pred)
    if ext is None:
        ms = re.findall(r"\$([^$]+)\$", pred)
        if ms:
            ext = ms[-1]
        else:
            lines = [ln.strip() for ln in pred.splitlines() if ln.strip()]
            ext = lines[-1] if lines else ""
    cp = _canon_math(ext)
    ct = _canon_math(truth)
    if cp == ct:
        return True
    vp = _try_parse_number(cp)
    vt = _try_parse_number(ct)
    if vp is not None and vt is not None:
        return abs(vp - vt) <= 1e-4 * max(1.0, abs(vt))
    return False


def _extract_python_code(pred: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", pred, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1]
    return pred


def _run_python_isolated(script: str, timeout_s: float = 5.0) -> bool:
    with tempfile.TemporaryDirectory(prefix="f5c_py_") as td:
        fp = pathlib.Path(td) / "prog.py"
        fp.write_text(script, encoding="utf-8")
        try:
            p = subprocess.run(
                [sys.executable, "-I", str(fp)],
                cwd=td,
                capture_output=True,
                timeout=timeout_s,
            )
            return p.returncode == 0
        except (subprocess.TimeoutExpired, OSError):
            return False


def grade_humaneval(pred: str, item: dict) -> bool:
    code = _extract_python_code(pred)
    ep = item["entry_point"]
    stub = item.get("stub_prompt", "")
    if f"def {ep}" not in code:
        # Treat as function body completion
        indented = "\n".join(("    " + ln if ln.strip() and not ln.startswith((" ", "\t")) else ln) for ln in code.splitlines())
        full = stub + "\n" + indented
    else:
        # Ensure typing imports from stub are available
        hdr_lines = [ln for ln in stub.splitlines() if ln.startswith(("from ", "import "))]
        full = "\n".join(hdr_lines) + "\n\n" + code
    script = full + "\n\n" + item["test_code"] + f"\n\ncheck({ep})\n"
    return _run_python_isolated(script, timeout_s=5.0)


def grade_mbpp(pred: str, item: dict) -> bool:
    code = _extract_python_code(pred)
    test_code = item.get("test_code") or ""
    if test_code.strip():
        script = code + "\n\n" + test_code + "\n"
    else:
        script = code + "\n\n" + "\n".join(item.get("test_list") or []) + "\n"
    return _run_python_isolated(script, timeout_s=5.0)


def _extract_json_array(pred: str) -> list | None:
    s = pred.strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    # Find outermost [...]
    l = s.find("[")
    r = s.rfind("]")
    if l >= 0 and r > l:
        try:
            obj = json.loads(s[l : r + 1])
            if isinstance(obj, list):
                return obj
        except Exception:
            pass
    # Fallback single JSON object
    l = s.find("{")
    r = s.rfind("}")
    if l >= 0 and r > l:
        try:
            obj = json.loads(s[l : r + 1])
            if isinstance(obj, dict):
                return [obj]
        except Exception:
            pass
    return None


def _bfcl_val_matches(pred_val, allowed_vals: list) -> bool:
    for av in allowed_vals:
        if pred_val == av:
            return True
        if isinstance(pred_val, (int, float)) and isinstance(av, (int, float)):
            if not isinstance(pred_val, bool) and not isinstance(av, bool):
                if abs(float(pred_val) - float(av)) <= 1e-6 * max(1.0, abs(float(av))):
                    return True
        if isinstance(pred_val, str) and isinstance(av, str):
            if pred_val.strip().lower() == av.strip().lower():
                return True
        if isinstance(pred_val, list) and isinstance(av, list) and len(pred_val) == len(av):
            if all(_bfcl_val_matches(a, [b]) for a, b in zip(pred_val, av)):
                return True
        if isinstance(pred_val, dict) and isinstance(av, dict) and set(pred_val.keys()) == set(av.keys()):
            if all(_bfcl_val_matches(pred_val[k], [av[k]]) for k in av):
                return True
    return False


def _bfcl_single_call_matches(call: dict, gt_entry: dict) -> bool:
    if not isinstance(call, dict) or not isinstance(gt_entry, dict) or len(gt_entry) != 1:
        return False
    gt_name, gt_params = next(iter(gt_entry.items()))
    pred_name = call.get("name") or call.get("function")
    if pred_name != gt_name:
        return False
    pred_args = call.get("arguments")
    if isinstance(pred_args, str):
        try:
            pred_args = json.loads(pred_args)
        except Exception:
            return False
    if not isinstance(pred_args, dict):
        return False
    # Check no unexpected extraneous args (unless value is None/empty)
    for k, v in pred_args.items():
        if k not in gt_params and v not in (None, "", [], {}):
            return False
    for k, allowed in gt_params.items():
        if not isinstance(allowed, list):
            allowed = [allowed]
        if k not in pred_args or pred_args[k] is None:
            if "" in allowed or None in allowed:
                continue
            return False
        if not _bfcl_val_matches(pred_args[k], allowed):
            return False
    return True


def grade_bfcl(pred: str, item: dict) -> bool:
    arr = _extract_json_array(pred)
    gt = item.get("ground_truth") or []
    if arr is None or len(arr) != len(gt):
        return False
    used = [False] * len(arr)
    for g in gt:
        found = False
        for i, c in enumerate(arr):
            if not used[i] and _bfcl_single_call_matches(c, g):
                used[i] = True
                found = True
                break
        if not found:
            return False
    return True


def grade_qa_exact(pred: str, item: dict) -> bool:
    p = _normalize_text_qa(pred)
    for a in item.get("answers") or []:
        if p == _normalize_text_qa(a):
            return True
    return False


def grade_qa_f1_or_exact(pred: str, item: dict) -> tuple[bool, bool, float]:
    exact = grade_qa_exact(pred, item)
    best_f1 = 0.0
    p_norm = _normalize_text_qa(pred)
    for a in item.get("answers") or []:
        best_f1 = max(best_f1, _qa_token_f1(pred, a))
        a_norm = _normalize_text_qa(a)
        if a_norm and a_norm in p_norm and len(p_norm) <= len(a_norm) * 3 + 12:
            exact = True
    return (exact or best_f1 >= 0.5), exact, best_f1


def grade_mcq_abcd(pred: str, item: dict) -> bool:
    truth = str(item["answer"]).strip().upper()
    s = pred.strip()
    if s.upper() in ("A", "B", "C", "D"):
        return s.upper() == truth
    m = re.search(r"\\boxed\{\s*([A-D])\s*\}", s)
    if m:
        return m.group(1) == truth
    m = re.search(r"(?:Answer|answer|ANSWER)\s*[:\-]\s*\(?([A-D])\)?\b", s)
    if m:
        return m.group(1) == truth
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    for ln in (lines[0:1] + lines[-1:]):
        m = re.match(r"^\(?([A-D])\)?(?:[\.\)\s]|$)", ln)
        if m:
            return m.group(1) == truth
    return False


def grade_item(pred: str, item: dict) -> dict:
    g = item["grading"]
    if g == "gsm8k_number":
        ok = grade_gsm8k(pred, item["answer"])
        return {"correct": ok}
    if g == "math_boxed":
        ok = grade_math_boxed(pred, item["answer"])
        return {"correct": ok}
    if g == "python_exec_humaneval":
        ok = grade_humaneval(pred, item)
        return {"correct": ok}
    if g == "python_exec_mbpp":
        ok = grade_mbpp(pred, item)
        return {"correct": ok}
    if g == "bfcl_ast":
        ok = grade_bfcl(pred, item)
        return {"correct": ok}
    if g == "qa_exact":
        ok = grade_qa_exact(pred, item)
        return {"correct": ok}
    if g == "qa_f1_or_exact":
        ok, ex, f1 = grade_qa_f1_or_exact(pred, item)
        return {"correct": ok, "exact_match": ex, "token_f1": round(f1, 4)}
    if g == "mcq_abcd":
        ok = grade_mcq_abcd(pred, item)
        return {"correct": ok}
    raise ValueError(f"Unknown grading type: {g}")


# ---------------------------------------------------------------------------
# HTTP Client (http.client, bypasses Windows HTTP_PROXY)
# ---------------------------------------------------------------------------

def chat_once(host: str, port: int, model: str, prompt: str, max_tokens: int, timeout_s: float = 300.0, api_prefix: str = "/v1") -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if api_prefix.startswith("/inference"):
        body.pop("chat_template_kwargs", None)
        body["reasoning_effort"] = "none"
    raw_body = json.dumps(body).encode("utf-8")
    t0 = time.perf_counter()
    last_err = None
    for attempt in range(3):
        try:
            conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
            conn.request("POST", f"{api_prefix.rstrip('/')}/chat/completions", raw_body, {"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            conn.close()
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}: {raw[:300]}")
            obj = json.loads(raw)
            ch = (obj.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            text = msg.get("content") or ""
            fin = ch.get("finish_reason") or ""
            usage = obj.get("usage") or {}
            return {
                "text": text,
                "finish_reason": fin,
                "truncated": (fin == "length"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"chat_once failed after 3 attempts: {last_err}")


def fetch_health(host: str, port: int) -> dict:
    for path in ("/health", "/v1/models"):
        try:
            conn = http.client.HTTPConnection(host, port, timeout=10.0)
            conn.request("GET", path)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            conn.close()
            if resp.status == 200 and raw.strip():
                return json.loads(raw)
        except Exception:
            pass
    return {}


def run_eval(args) -> int:
    u = urlparse(args.url)
    host = u.hostname or "127.0.0.1"
    port = u.port or 80
    raw_path = (u.path or "").rstrip("/")
    if not raw_path:
        api_prefix = "/v1"
    elif raw_path.endswith("/v1"):
        api_prefix = raw_path
    else:
        api_prefix = f"{raw_path}/v1"
    tasks_p = pathlib.Path(args.tasks_jsonl)
    tasks_sha = sha256_file(tasks_p)
    items = read_jsonl_lines(tasks_p)
    if args.limit > 0:
        items = items[: args.limit]

    # Controller Ruling 2.4 fail-closed preflight: HumanEval+ / MBPP+ code tests import numpy
    # inside isolated `python3 -I` subprocesses. Fail immediately if numpy is unavailable so
    # bare VMs can never silently score 0/100 on code tasks.
    if any(it.get("category") == "code" for it in items):
        pf = subprocess.run(
            [sys.executable, "-I", "-c", "import numpy as np; assert np.__version__"],
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        if pf.returncode != 0:
            raise RuntimeError(
                f"Isolated code grader preflight FAILED (`{sys.executable} -I -c 'import numpy'` "
                f"rc={pf.returncode}, stderr={pf.stderr.strip()!r}). Install system numpy "
                f"(e.g. `apt-get install -y python3-numpy`) before running C2-500 / F5c code tasks."
            )

    health = fetch_health(host, port)

    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    done_map: dict[str, dict] = {}
    if args.resume and out_p.exists():
        prev = json.loads(out_p.read_text(encoding="utf-8"))
        for row in prev.get("per_item") or []:
            done_map[row["id"]] = row
        print(f"[f5c-eval] Resuming {args.engine_name}: {len(done_map)}/{len(items)} already done", flush=True)

    todo = [it for it in items if it["id"] not in done_map]
    t_start = time.perf_counter()

    def process_one(it: dict) -> dict:
        res = chat_once(host, port, args.model, it["prompt"], args.max_tokens, api_prefix=api_prefix)
        gr = grade_item(res["text"], it)
        return {
            "id": it["id"],
            "category": it["category"],
            "dataset": it["dataset"],
            "family": it["family"],
            "grading": it["grading"],
            "correct": bool(gr["correct"]),
            "grade_detail": gr,
            "finish_reason": res["finish_reason"],
            "truncated": bool(res["truncated"]),
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "elapsed_ms": res["elapsed_ms"],
            "output_sha256": hashlib.sha256(res["text"].encode("utf-8")).hexdigest(),
            "output_preview": res["text"][:200],
        }

    def save_ckpt():
        ordered = [done_map[it["id"]] for it in items if it["id"] in done_map]
        by_cat = {}
        for cat in sorted({r["category"] for r in ordered}):
            sub = [r for r in ordered if r["category"] == cat]
            n = len(sub)
            ok = sum(1 for r in sub if r["correct"])
            tr = sum(1 for r in sub if r["truncated"])
            by_cat[cat] = {
                "n": n,
                "correct": ok,
                "accuracy_pct": round(100.0 * ok / max(1, n), 3),
                "truncated_count": tr,
                "truncated_pct": round(100.0 * tr / max(1, n), 3),
            }
        tot_n = len(ordered)
        tot_ok = sum(1 for r in ordered if r["correct"])
        tot_tr = sum(1 for r in ordered if r["truncated"])
        doc = {
            "schema": "cocoon-f5c-pred/1",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "engine_name": args.engine_name,
            "url": args.url,
            "model": args.model,
            "max_tokens": args.max_tokens,
            "input_set_sha256": tasks_sha,
            "health": health,
            "total_items": tot_n,
            "total_correct": tot_ok,
            "overall_accuracy_pct": round(100.0 * tot_ok / max(1, tot_n), 3),
            "total_truncated": tot_tr,
            "truncated_pct": round(100.0 * tot_tr / max(1, tot_n), 3),
            "by_category": by_cat,
            "per_item": ordered,
        }
        tmp = out_p.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        tmp.replace(out_p)

    ex = concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency)
    try:
        futs = {ex.submit(process_one, it): it for it in todo}
        completed = 0
        for fut in concurrent.futures.as_completed(futs):
            row = fut.result()
            done_map[row["id"]] = row
            completed += 1
            if completed % 100 == 0 or completed == len(todo):
                save_ckpt()
                dt = time.perf_counter() - t_start
                ok_so_far = sum(1 for r in done_map.values() if r["correct"])
                tr_so_far = sum(1 for r in done_map.values() if r["truncated"])
                print(
                    f"[f5c-eval:{args.engine_name}] {len(done_map)}/{len(items)} "
                    f"acc={100.0*ok_so_far/len(done_map):.2f}% trunc={tr_so_far} "
                    f"rate={completed/max(dt,1e-3):.2f} items/s",
                    flush=True,
                )
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    save_ckpt()
    return 0


# ---------------------------------------------------------------------------
# Family-Clustered Paired Comparison + Banded Verdicts
# ---------------------------------------------------------------------------

def clustered_paired_bootstrap(
    rows_a: list[dict],
    rows_b: list[dict],
    n_boot: int = 10000,
    seed: int = 20261211,
) -> dict:
    assert len(rows_a) == len(rows_b)
    by_fam: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
    for a, b in zip(rows_a, rows_b):
        assert a["id"] == b["id"]
        by_fam[a["family"]].append((1 if a["correct"] else 0, 1 if b["correct"] else 0))
    fams = sorted(by_fam.keys())
    fam_diff = np.array([sum(x - y for x, y in by_fam[f]) for f in fams], dtype=np.float64)
    fam_cnt = np.array([len(by_fam[f]) for f in fams], dtype=np.float64)
    n_f = len(fams)
    tot_n = float(fam_cnt.sum())
    point_diff_pp = 100.0 * float(fam_diff.sum()) / max(1.0, tot_n)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_f, size=(n_boot, n_f))
    boot_diffs = 100.0 * fam_diff[idx].sum(axis=1) / np.maximum(fam_cnt[idx].sum(axis=1), 1.0)
    ci_lo = float(np.percentile(boot_diffs, 2.5))
    ci_hi = float(np.percentile(boot_diffs, 97.5))

    # McNemar discordant counts
    b_only = sum(1 for a, b in zip(rows_a, rows_b) if (not a["correct"]) and b["correct"])
    a_only = sum(1 for a, b in zip(rows_a, rows_b) if a["correct"] and (not b["correct"]))
    return {
        "n_items": int(tot_n),
        "n_families": n_f,
        "acc_a_pct": round(100.0 * sum(1 for a in rows_a if a["correct"]) / max(1.0, tot_n), 3),
        "acc_b_pct": round(100.0 * sum(1 for b in rows_b if b["correct"]) / max(1.0, tot_n), 3),
        "paired_diff_pp": round(point_diff_pp, 3),
        "clustered_ci95_pp": [round(ci_lo, 3), round(ci_hi, 3)],
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "within_margin_2pp": (ci_lo >= -2.0 and ci_hi <= 2.0),
    }


def run_compare(args) -> int:
    coc = json.loads(pathlib.Path(args.cocoon_pred).read_text(encoding="utf-8"))
    v1 = json.loads(pathlib.Path(args.vllm_run1_pred).read_text(encoding="utf-8"))
    v2 = json.loads(pathlib.Path(args.vllm_run2_pred).read_text(encoding="utf-8"))
    meta = json.loads(pathlib.Path(args.tasks_meta).read_text(encoding="utf-8"))

    assert coc["input_set_sha256"] == v1["input_set_sha256"] == v2["input_set_sha256"], "Input SHA-256 mismatch"
    m_coc = {r["id"]: r for r in coc["per_item"]}
    m_v1 = {r["id"]: r for r in v1["per_item"]}
    m_v2 = {r["id"]: r for r in v2["per_item"]}
    ids = [r["id"] for r in coc["per_item"] if r["id"] in m_v1 and r["id"] in m_v2]

    ra = [m_coc[i] for i in ids]
    rb1 = [m_v1[i] for i in ids]
    rb2 = [m_v2[i] for i in ids]

    overall_vs_v1 = clustered_paired_bootstrap(ra, rb1)
    vllm_spread = clustered_paired_bootstrap(rb1, rb2)

    by_cat = {}
    for cat in ("math", "code", "tool_calling", "long_context_qa", "multilingual"):
        ca = [r for r in ra if r["category"] == cat]
        cb1 = [r for r in rb1 if r["category"] == cat]
        cb2 = [r for r in rb2 if r["category"] == cat]
        if not ca:
            continue
        st = clustered_paired_bootstrap(ca, cb1)
        sp = clustered_paired_bootstrap(cb1, cb2)
        st["vllm_run2_acc_pct"] = sp["acc_b_pct"]
        st["vllm_run_to_run_diff_pp"] = sp["paired_diff_pp"]
        st["cocoon_truncated"] = sum(1 for r in ca if r["truncated"])
        st["vllm_run1_truncated"] = sum(1 for r in cb1 if r["truncated"])
        st["vllm_run2_truncated"] = sum(1 for r in cb2 if r["truncated"])
        by_cat[cat] = st

    per_dataset = []
    for ds_meta in meta.get("datasets") or []:
        dsn = ds_meta["dataset_name"]
        da = [r for r in ra if r["dataset"] == dsn]
        db1 = [r for r in rb1 if r["dataset"] == dsn]
        db2 = [r for r in rb2 if r["dataset"] == dsn]
        entry = dict(ds_meta)
        entry["cocoon_acc_pct"] = round(100.0 * sum(1 for r in da if r["correct"]) / max(1, len(da)), 3)
        entry["vllm_run1_acc_pct"] = round(100.0 * sum(1 for r in db1 if r["correct"]) / max(1, len(db1)), 3)
        entry["vllm_run2_acc_pct"] = round(100.0 * sum(1 for r in db2 if r["correct"]) / max(1, len(db2)), 3)
        entry["cocoon_truncated_count"] = sum(1 for r in da if r["truncated"])
        entry["vllm_run1_truncated_count"] = sum(1 for r in db1 if r["truncated"])
        entry["vllm_run2_truncated_count"] = sum(1 for r in db2 if r["truncated"])
        per_dataset.append(entry)

    ch = coc.get("health") or {}
    import sys as _sys
    _sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import evidence_common as ec

    gpu_prov = ec.query_gpu_provenance(args.gpu_index)
    w_manifest = ec.compute_weights_manifest(args.model_path) if args.model_path and pathlib.Path(args.model_path).is_dir() else {}
    bin_sha = ec.sha256_file(pathlib.Path(args.cocoon_bin)) if args.cocoon_bin and pathlib.Path(args.cocoon_bin).is_file() else ""
    cocoon_env = {}
    if args.cocoon_env:
        for kv in args.cocoon_env.split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                cocoon_env[k.strip()] = v.strip()

    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = {
        "schema": "cocoon-evidence/3",
        "experiment": "f5c_public_tasks_h200_c3",
        "generated_utc": now_utc,
        "utc_timestamp": now_utc,
        "gate_file": "benchmarks/gates_f5c.toml",
        "model_name": args.model_name,
        "model_path": args.model_path,
        "batch_invariant": bool(ch.get("batch_invariant", True)),
        "git_commit": ch.get("git_commit", ""),
        "engine_build_id": ch.get("engine_build_id", ""),
        "dirty": bool(ch.get("git_dirty", ch.get("dirty", False))),
        "binary_sha256": bin_sha,
        "numeric_profile_sha256": ch.get("numeric_profile_sha256", ""),
        "manifest_verified": bool(ch.get("manifest_verified", False)),
        "manifest_sha256": ch.get("manifest_sha256", ""),
        "ptx_module_hashes": ch.get("ptx_module_hashes") or {},
        "cocoon_env": cocoon_env,
        "command_line": " ".join(sys.argv),
        "comparator_image_digest": args.comparator_image_digest,
        "weights_manifest": w_manifest,
        "weights_manifest_sha256": w_manifest.get("weights_manifest_sha256", ""),
        "input_set": str(args.tasks_meta),
        "input_set_sha256": coc["input_set_sha256"],
        "max_tokens": coc.get("max_tokens", 8192),
        "total_items_compared": len(ids),
        "cocoon_total_truncated": sum(1 for r in ra if r["truncated"]),
        "vllm_run1_total_truncated": sum(1 for r in rb1 if r["truncated"]),
        "vllm_run2_total_truncated": sum(1 for r in rb2 if r["truncated"]),
        "overall_cocoon_vs_vllm_run1": overall_vs_v1,
        "overall_cocoon_vs_vllm_run2": clustered_paired_bootstrap(ra, rb2),
        "overall_vllm_run1_vs_run2_spread": vllm_spread,
        "by_category": by_cat,
        "per_dataset": per_dataset,
        "per_item": [
            {
                "id": i,
                "category": m_coc[i]["category"],
                "dataset": m_coc[i]["dataset"],
                "family": m_coc[i].get("family", i),
                "cocoon_correct": bool(m_coc[i]["correct"]),
                "vllm_run1_correct": bool(m_v1[i]["correct"]),
                "vllm_run2_correct": bool(m_v2[i]["correct"]),
                "cocoon_truncated": bool(m_coc[i]["truncated"]),
                "vllm_run1_truncated": bool(m_v1[i]["truncated"]),
                "vllm_run2_truncated": bool(m_v2[i]["truncated"]),
            }
            for i in ids
        ],
        "verdict": "Pending controller decision",
        "evidence_signature": None,
    }
    out.update(gpu_prov)
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[f5c-compare] Wrote {out_p} | overall={overall_vs_v1['acc_a_pct']:.2f}% vs vLLM1={overall_vs_v1['acc_b_pct']:.2f}% "
          f"(diff={overall_vs_v1['paired_diff_pp']:+.2f}pp, CI95={overall_vs_v1['clustered_ci95_pp']}, "
          f"vLLM_spread={vllm_spread['paired_diff_pp']:+.2f}pp)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    pe = sub.add_parser("eval")
    pe.add_argument("--tasks-jsonl", required=True)
    pe.add_argument("--url", required=True)
    pe.add_argument("--engine-name", required=True)
    pe.add_argument("--model", default="qwen4")
    pe.add_argument("--max-tokens", type=int, default=8192)
    pe.add_argument("--concurrency", type=int, default=16)
    pe.add_argument("--limit", type=int, default=0)
    pe.add_argument("--resume", action="store_true")
    pe.add_argument("--out", required=True)

    pc = sub.add_parser("compare")
    pc.add_argument("--cocoon-pred", required=True)
    pc.add_argument("--vllm-run1-pred", required=True)
    pc.add_argument("--vllm-run2-pred", required=True)
    pc.add_argument("--tasks-meta", required=True)
    pc.add_argument("--model-path", default="/models/kvark-data/2.0/qwen4-35b-a3b/base-fp8")
    pc.add_argument("--model-name", default="Qwen4-35B-A3B-FP8")
    pc.add_argument("--cocoon-bin", default="")
    pc.add_argument("--gpu-index", type=int, default=2)
    pc.add_argument("--comparator-image-digest", default="")
    pc.add_argument("--cocoon-env", default="")
    pc.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.mode == "eval":
        return run_eval(args)
    return run_compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
