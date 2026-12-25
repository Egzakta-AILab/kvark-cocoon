#!/usr/bin/env python3
"""
Work Order #3 (W0.5 / D2 Extended): Batch-Composition Non-Determinism ("Rashomon") Probe
========================================================================================
Runs a frozen JSONL prompt set across N trials (default 20) under varied concurrent batch
sizes (B in {1, 2, 4, 8, 16}) at temperature=0, measuring BOTH:
  - Prompt-level flip rate: fraction of prompts producing >= 2 distinct answers across trials.
  - Per-request disagreement with mode: fraction of all trial responses != prompt's mode answer.
  - Per-request pairwise flip rate: mean P(trial_i != trial_j) over all (20 choose 2) pairs per prompt.

Supports both `benchmarks/inputs/frozen/d2_extract_500.jsonl` and
`benchmarks/inputs/frozen/d2_real_docs_200.jsonl`.
Strictly unsigned Schema v3 provenance (`evidence_signature: null`).
"""
import argparse
import collections
import concurrent.futures
import hashlib
import http.client
import json
import os
import pathlib
import random
import re
import sys
import urllib.parse

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evidence_common as ec


def extract_outcome_key(text: str) -> str:
    """Extract canonical outcome-level decision/value (Amendment 3 Section E).

    Prioritizes structured JSON decisions (verdict/status/decision/answer/action),
    then explicit binary/categorical verdicts (APPROVE/REJECT/PASS/FAIL/YES/NO),
    then final numeric values, falling back to normalized first non-empty line.
    """
    t = text.strip()
    if not t:
        return "empty"
    # 1. Try JSON object parsing (either whole output or fenced JSON block)
    m_json = re.search(r"\{[^{}]*\}", t, flags=re.S)
    if m_json:
        try:
            obj = json.loads(m_json.group(0))
            if isinstance(obj, dict):
                for k in ("decision", "verdict", "status", "outcome", "action", "answer", "result", "classification", "label"):
                    if k in obj and obj[k] is not None:
                        return f"json:{k}={str(obj[k]).strip().lower()}"
                return "json:" + json.dumps(obj, sort_keys=True, separators=(",", ":")).lower()
        except Exception:
            pass
    # 2. Explicit uppercase/keyword decision tokens
    m_dec = re.search(r"\b(APPROVED|REJECTED|APPROVE|REJECT|DENIED|DENY|PASS|FAIL|TRUE|FALSE|YES|NO|HIGH|MEDIUM|LOW)\b", t.upper())
    if m_dec:
        return f"verdict:{m_dec.group(1)}"
    # 3. Numeric outcome
    nums = re.findall(r"-?\d+(?:\.\d+)?", t)
    if nums:
        return f"num:{nums[-1]}"
    # 4. Normalized first non-empty line
    for ln in t.splitlines():
        s = re.sub(r"\s+", " ", ln.strip()).lower()
        if s:
            return f"line:{s[:96]}"
    return "empty"


def row_messages(row: dict) -> list[dict]:
    if "messages" in row and isinstance(row["messages"], list):
        return row["messages"]
    return [{"role": "user", "content": row["prompt"]}]


def query_one(base_url: str, model_id: str, messages: list[dict], max_tokens: int, timeout: float = 180.0) -> str:
    u = urllib.parse.urlparse(base_url)
    payload = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
        "enable_thinking": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    raw = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    try:
        conn.request("POST", "/v1/chat/completions", body=raw, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {body[:400]}")
        obj = json.loads(body)
        return (obj["choices"][0]["message"].get("content") or "").strip()
    finally:
        conn.close()


def reset_cache(base_url: str) -> None:
    u = urllib.parse.urlparse(base_url)
    for ep in ("/reset_prefix_cache", "/flush_cache"):
        conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=15.0)
        try:
            conn.request("POST", ep)
            resp = conn.getresponse()
            resp.read()
            if resp.status < 400:
                return
        except Exception:
            pass
        finally:
            conn.close()


def run_d2_dataset(
    base_url: str,
    model_id: str,
    rows: list[dict],
    trials: int,
    max_tokens: int,
    seed: int = 20261210,
) -> dict:
    rng = random.Random(seed)
    n = len(rows)
    answers: list[list[str]] = [[] for _ in range(n)]
    batch_schedule = [1, 2, 4, 8, 16]

    for t in range(trials):
        reset_cache(base_url)
        order = list(range(n))
        rng.shuffle(order)
        bs = batch_schedule[t % len(batch_schedule)]
        idx = 0
        while idx < n:
            wave = order[idx : idx + bs]
            idx += bs
            if len(wave) == 1:
                i = wave[0]
                answers[i].append(query_one(base_url, model_id, row_messages(rows[i]), max_tokens))
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(wave)) as ex:
                    futs = [(i, ex.submit(query_one, base_url, model_id, row_messages(rows[i]), max_tokens)) for i in wave]
                    for i, fut in futs:
                        answers[i].append(fut.result())
        if (t + 1) % 5 == 0 or t == trials - 1:
            flips_so_far = sum(1 for a in answers if len(set(a)) > 1)
            print(f"  [D2] trial {t+1:2d}/{trials} (B={bs:2d}) | prompts_with_flip={flips_so_far}/{n}", flush=True)

    per_item = []
    # Amendment 3 Section E: report outcome-level flips beside text-level ones and lead with outcome-level.
    outcome_prompts_flipped = 0
    outcome_disagree_mode = 0
    outcome_pair_flips = 0
    prompts_flipped = 0
    total_reqs = 0
    total_disagree_mode = 0
    total_pairs = 0
    total_pair_flips = 0

    for i, row in enumerate(rows):
        ans_list = answers[i]
        out_list = [extract_outcome_key(a) for a in ans_list]
        ctr = collections.Counter(ans_list)
        octr = collections.Counter(out_list)
        mode_count = ctr.most_common(1)[0][1]
        omode_count = octr.most_common(1)[0][1]
        n_distinct = len(ctr)
        on_distinct = len(octr)
        disagree_mode = len(ans_list) - mode_count
        odisagree_mode = len(out_list) - omode_count
        pairs = len(ans_list) * (len(ans_list) - 1) // 2
        same_pairs = sum(c * (c - 1) // 2 for c in ctr.values())
        diff_pairs = pairs - same_pairs
        osame_pairs = sum(c * (c - 1) // 2 for c in octr.values())
        odiff_pairs = pairs - osame_pairs

        if on_distinct > 1:
            outcome_prompts_flipped += 1
        if n_distinct > 1:
            prompts_flipped += 1
        total_reqs += len(ans_list)
        outcome_disagree_mode += odisagree_mode
        total_disagree_mode += disagree_mode
        total_pairs += pairs
        outcome_pair_flips += odiff_pairs
        total_pair_flips += diff_pairs

        per_item.append({
            "id": row.get("id", f"item_{i:04d}"),
            "distinct_outcomes": on_distinct,
            "outcome_mode_count": omode_count,
            "outcome_disagree_with_mode_count": odisagree_mode,
            "outcome_pairwise_flip_rate": round(odiff_pairs / max(pairs, 1), 6),
            "outcome_counts": dict(octr.most_common()),
            "distinct_answers": n_distinct,
            "mode_count": mode_count,
            "trials": len(ans_list),
            "disagree_with_mode_count": disagree_mode,
            "pairwise_flip_rate": round(diff_pairs / max(pairs, 1), 6),
            "answer_hashes": {hashlib.sha256(k.encode("utf-8")).hexdigest()[:12]: v for k, v in ctr.most_common()},
        })

    return {
        "n_prompts": n,
        "trials_per_prompt": trials,
        "total_requests": total_reqs,
        # Outcome-level metrics lead (Amendment 3 Section E)
        "outcome_prompts_with_flip": outcome_prompts_flipped,
        "outcome_prompt_flip_rate_pct": round(100.0 * outcome_prompts_flipped / max(n, 1), 4),
        "outcome_per_request_disagree_with_mode_count": outcome_disagree_mode,
        "outcome_per_request_disagree_with_mode_rate_pct": round(100.0 * outcome_disagree_mode / max(total_reqs, 1), 4),
        "outcome_per_request_pairwise_flip_rate_pct": round(100.0 * outcome_pair_flips / max(total_pairs, 1), 4),
        # Text-level metrics reported beside outcome-level
        "prompts_with_flip": prompts_flipped,
        "prompt_flip_rate_pct": round(100.0 * prompts_flipped / max(n, 1), 4),
        "per_request_disagree_with_mode_count": total_disagree_mode,
        "per_request_disagree_with_mode_rate_pct": round(100.0 * total_disagree_mode / max(total_reqs, 1), 4),
        "per_request_pairwise_flip_rate_pct": round(100.0 * total_pair_flips / max(total_pairs, 1), 4),
        "per_item": per_item,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["cocoon", "vllm"], required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-name", default="Qwen4-35B-A3B-FP8")
    ap.add_argument("--input-jsonl", required=True)
    ap.add_argument("--dataset-label", required=True)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--gpu-index", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cocoon-bin", default="")
    ap.add_argument("--git-commit", default="")
    ap.add_argument("--comparator-image-digest", default="")
    args = ap.parse_args()

    inp = pathlib.Path(args.input_jsonl)
    rows = [json.loads(l) for l in inp.read_text(encoding="utf-8").splitlines() if l.strip()]
    out_path = pathlib.Path(args.out)
    doc = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}

    gpu_prov = ec.query_gpu_provenance(args.gpu_index)
    if doc.get("model_path") == args.model_path and doc.get("weights_manifest"):
        w_manifest = doc["weights_manifest"]
    else:
        w_manifest = ec.compute_weights_manifest(args.model_path)

    print(f"=== D2 Rashomon ({args.dataset_label}) on {args.engine} | n={len(rows)} x {args.trials} trials ===", flush=True)
    res = run_d2_dataset(args.base_url, args.model_id, rows, args.trials, args.max_tokens)

    doc["schema"] = "cocoon-evidence/3"
    doc["experiment"] = f"d2_rashomon_{args.dataset_label}_c3"
    doc["dataset_label"] = args.dataset_label
    doc["input_set"] = str(inp)
    doc["input_set_sha256"] = ec.sha256_file(inp)
    doc["model_name"] = args.model_name
    doc["model_path"] = args.model_path
    doc["weights_manifest"] = w_manifest
    doc["weights_manifest_sha256"] = w_manifest["weights_manifest_sha256"]
    doc["evidence_signature"] = None
    doc["verdict"] = "Pending controller decision"
    doc.update(gpu_prov)

    if args.engine == "cocoon":
        u = urllib.parse.urlparse(args.base_url)
        conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=15.0)
        conn.request("GET", "/health")
        health = json.loads(conn.getresponse().read().decode("utf-8"))
        conn.close()
        doc["batch_invariant"] = bool(health.get("batch_invariant", True))
        doc["git_commit"] = args.git_commit or health.get("git_commit", "")
        doc["engine_build_id"] = health.get("engine_build_id", "")
        doc["dirty"] = bool(health.get("git_dirty", health.get("dirty", False)))
        doc["binary_sha256"] = ec.sha256_file(pathlib.Path(args.cocoon_bin)) if args.cocoon_bin and pathlib.Path(args.cocoon_bin).is_file() else ""
        doc["numeric_profile_sha256"] = health.get("numeric_profile_sha256", "")
        doc["ptx_module_hashes"] = health.get("ptx_module_hashes", {})
        doc["cocoon_env"] = {k: v for k, v in sorted(os.environ.items()) if k.startswith("COCOON_")}
        doc["command_line"] = " ".join(sys.argv)
        doc["cocoon_attested"] = res
        doc["per_item"] = [{"engine": "cocoon", "per_prompt": res["per_item"]}]
    else:
        doc["comparator_image_digest"] = args.comparator_image_digest
        doc["vllm_stock_fp8"] = res
        prev_pi = [x for x in (doc.get("per_item") or []) if x.get("engine") != "vllm"]
        prev_pi.append({"engine": "vllm", "per_prompt": res["per_item"]})
        doc["per_item"] = prev_pi

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {out_path} | {args.engine}: prompt_flip={res['prompt_flip_rate_pct']}% "
        f"req_mode_disagree={res['per_request_disagree_with_mode_rate_pct']}% "
        f"pairwise_flip={res['per_request_pairwise_flip_rate_pct']}%",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
