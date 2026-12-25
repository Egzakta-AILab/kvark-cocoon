#!/usr/bin/env python3
"""Amendment 8 A3.2: Classify Cocoon-only capped answers from Stack A6 Pair 1.

Runs a stratified slice (48 items across all 5 suites, including 100% of LiveCodeBench,
AIME, MMLU-Pro, and IFEval Cocoon-only cap hits + 17 GPQA Diamond) through the exact Pair 1
Cocoon binary with identical Pair 1 sampling (T=1.0, top_p=0.95, top_k=20, max_tokens=65536,
enable_thinking=True), capturing full reasoning_content + content, and classifies each capped
answer as exact_loop, line_loop, near_loop, or long_progressing with approximate onset token.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import re
import subprocess
import time
from collections import Counter


def detect_loop(text: str) -> dict:
    """Detect exact, line-level, or near-exact repetition loops in long reasoning text."""
    n = len(text)
    if n < 800:
        return {"cls": "short", "onset_char": None, "onset_frac": None, "period_chars": None, "tail_unique_ratio": 1.0, "sample": ""}
    tail = text[int(n * 0.6):]
    chunks = [tail[i:i + 160] for i in range(0, len(tail) - 160, 160)]
    uniq_ratio = len(set(chunks)) / max(1, len(chunks))

    wins: dict[str, list[int]] = {}
    for pos in range(0, n - 80, 40):
        w = text[pos:pos + 80]
        wins.setdefault(w, []).append(pos)
    best_w = ""
    best_pos: list[int] = []
    for w, ps in wins.items():
        if len(ps) > len(best_pos):
            best_w, best_pos = w, ps

    if len(best_pos) >= 5 and best_pos[-1] >= int(n * 0.85):
        diffs = [best_pos[i + 1] - best_pos[i] for i in range(len(best_pos) - 1)]
        med_period = sorted(diffs)[len(diffs) // 2]
        tail_hits = [p for p in best_pos if p >= int(n * 0.7)]
        if len(tail_hits) >= 4:
            return {
                "cls": "exact_loop",
                "onset_char": best_pos[0],
                "onset_frac": round(best_pos[0] / max(1, n), 4),
                "repeat_count": len(best_pos),
                "period_chars": med_period,
                "tail_unique_ratio": round(uniq_ratio, 4),
                "sample": best_w[:120].replace("\n", "\\n"),
            }

    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 30]
    if len(lines) >= 20:
        tail_lines = lines[len(lines) // 2:]
        c_lines = Counter(tail_lines)
        top_ln, top_cnt = c_lines.most_common(1)[0]
        if top_cnt >= 5:
            first_idx = text.find(top_ln)
            return {
                "cls": "line_loop",
                "onset_char": first_idx,
                "onset_frac": round(first_idx / max(1, n), 4),
                "repeat_count": top_cnt,
                "period_chars": None,
                "tail_unique_ratio": round(uniq_ratio, 4),
                "sample": top_ln[:120],
            }

    toks = re.findall(r"\S+", tail[-12000:])
    if len(toks) >= 200:
        ngrams = [" ".join(toks[i:i + 12]) for i in range(len(toks) - 12)]
        ng_uniq = len(set(ngrams)) / max(1, len(ngrams))
        if ng_uniq < 0.35:
            return {
                "cls": "near_loop",
                "onset_char": int(n * 0.6),
                "onset_frac": 0.6,
                "repeat_count": len(ngrams) - len(set(ngrams)),
                "period_chars": None,
                "tail_unique_ratio": round(ng_uniq, 4),
                "sample": Counter(ngrams).most_common(1)[0][0][:120],
            }

    return {
        "cls": "long_progressing",
        "onset_char": None,
        "onset_frac": None,
        "repeat_count": len(best_pos),
        "period_chars": None,
        "tail_unique_ratio": round(uniq_ratio, 4),
        "sample": text[-200:].replace("\n", "\\n"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-index", type=int, default=3)
    ap.add_argument("--port", type=int, default=18983)
    ap.add_argument("--bin", default="/tmp/stack_a6_pair1/cocoon-serve-30c9220")
    ap.add_argument("--model", default="/models/qwen38-27b-fp8")
    ap.add_argument("--queue", default="/tmp/stack_a6_inputs/stack_a6_queue.jsonl")
    ap.add_argument("--arm1", default="/tmp/stack_a6_pair1/arm1_vllm_base.jsonl")
    ap.add_argument("--arm2", default="/tmp/stack_a6_pair1/arm2_cocoon_base.jsonl")
    ap.add_argument("--out", default="/tmp/a3_diag/a3_2_cocoon_capped_48.jsonl")
    ap.add_argument("--summary-out", default="/tmp/a3_diag/a3_2_classification_summary.json")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--gpqa-limit", type=int, default=17)
    args = ap.parse_args()

    q_by_id = {json.loads(l)["item_id"]: json.loads(l) for l in open(args.queue, encoding="utf-8")}
    v_by_id = {json.loads(l)["id"]: json.loads(l) for l in open(args.arm1, encoding="utf-8")}
    c_by_id = {json.loads(l)["id"]: json.loads(l) for l in open(args.arm2, encoding="utf-8")}

    co_cap = [
        c_by_id[k]
        for k in c_by_id
        if c_by_id[k]["finish_reason"] == "length" and v_by_id[k]["finish_reason"] != "length"
    ]
    by_suite: dict[str, list[dict]] = {}
    for x in co_cap:
        by_suite.setdefault(x["suite"], []).append(x)
    for s in by_suite:
        by_suite[s].sort(key=lambda r: r["id"])

    selected = (
        by_suite.get("livecodebench_v6", [])
        + by_suite.get("aime", [])
        + by_suite.get("mmlu_pro", [])
        + by_suite.get("ifeval", [])
        + by_suite.get("gpqa_diamond", [])[: args.gpqa_limit]
    )
    print(f"Selected {len(selected)} cocoon_only cap items:", Counter(x["suite"] for x in selected), flush=True)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu_index)
    env["COCOON_MAX_BATCH"] = "32"
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    log_path = os.path.join(os.path.dirname(args.out), f"a3_2_cocoon_gpu{args.gpu_index}.log")
    logf = open(log_path, "w", encoding="utf-8")
    srv = subprocess.Popen(
        [args.bin, "--model", args.model, "--host", "127.0.0.1", "--port", str(args.port), "--max-seq", "67584", "--profile", "attested"],
        env=env,
        stdout=logf,
        stderr=subprocess.STDOUT,
    )

    def wait_ready():
        for _ in range(300):
            try:
                c = http.client.HTTPConnection("127.0.0.1", args.port, timeout=3)
                c.request("GET", "/health")
                r = c.getresponse()
                body = r.read()
                c.close()
                if r.status == 200:
                    return json.loads(body)
            except Exception:
                pass
            if srv.poll() is not None:
                raise RuntimeError(f"Server exited early rc={srv.returncode}")
            time.sleep(1)
        raise RuntimeError("Server startup timeout")

    def run_one(item: dict) -> dict:
        q = q_by_id[item["item_id"]]
        body = json.dumps({
            "model": "qwen38-27b-fp8",
            "messages": [{"role": "user", "content": q["prompt"]}],
            "max_tokens": 65536,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "seed": int(item["seed"]),
            "chat_template_kwargs": {"enable_thinking": True},
        }).encode()
        t0 = time.time()
        c = http.client.HTTPConnection("127.0.0.1", args.port, timeout=7200)
        c.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        r = c.getresponse()
        raw = r.read()
        c.close()
        dt = time.time() - t0
        if r.status != 200:
            return {"id": item["id"], "suite": item["suite"], "error": f"HTTP {r.status}: {raw[:200]!r}"}
        j = json.loads(raw)
        ch = j["choices"][0]
        msg = ch["message"]
        rc = msg.get("reasoning_content") or ""
        ct = msg.get("content") or ""
        full = rc + ("\n</think>\n" + ct if ct else "")
        usage = j.get("usage") or {}
        diag = detect_loop(full)
        comp_toks = int(usage.get("completion_tokens", 0))
        onset_tok = int(diag["onset_char"] / max(1, len(full)) * comp_toks) if diag["onset_char"] is not None else None
        diag["onset_tok_approx"] = onset_tok
        return {
            "id": item["id"],
            "item_id": item["item_id"],
            "suite": item["suite"],
            "seed": int(item["seed"]),
            "finish_reason": ch.get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": comp_toks,
            "vllm_pair1_comp_tokens": v_by_id[item["id"]]["completion_tokens"],
            "has_close_think": bool(ct) or ("</think>" in full),
            "reasoning_chars": len(rc),
            "content_chars": len(ct),
            "latency_s": round(dt, 2),
            "diag": diag,
            "tail_400": full[-400:],
        }

    try:
        h = wait_ready()
        print("Cocoon ready:", h.get("git_commit"), h.get("numeric_profile_sha256"), flush=True)
        results = []
        with open(args.out, "w", encoding="utf-8") as outf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                futs = [ex.submit(run_one, it) for it in selected]
                for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
                    res = f.result()
                    results.append(res)
                    outf.write(json.dumps(res) + "\n")
                    outf.flush()
                    d = res.get("diag", {})
                    print(
                        f"[{i}/{len(selected)}] {res['suite']} {res['id']} fin={res.get('finish_reason')} "
                        f"toks={res.get('completion_tokens')} close_think={res.get('has_close_think')} "
                        f"cls={d.get('cls')} onset_tok={d.get('onset_tok_approx')} uniq={d.get('tail_unique_ratio')}",
                        flush=True,
                    )
        summary: dict = {
            "total": len(results),
            "cocoon_git_commit": h.get("git_commit"),
            "numeric_profile_sha256": h.get("numeric_profile_sha256"),
            "gdn_state_env": os.environ.get("COCOON_GDN_STATE_F32", "0"),
            "still_capped_total": sum(1 for r in results if r.get("finish_reason") == "length"),
            "overall_cls": dict(Counter(r.get("diag", {}).get("cls", "err") for r in results)),
            "by_suite": {},
        }
        for s in sorted(set(r["suite"] for r in results)):
            sub = [r for r in results if r["suite"] == s]
            onsets = sorted(
                r["diag"]["onset_tok_approx"]
                for r in sub
                if r.get("diag", {}).get("onset_tok_approx") is not None
            )
            summary["by_suite"][s] = {
                "n": len(sub),
                "still_capped": sum(1 for r in sub if r.get("finish_reason") == "length"),
                "has_close_think": sum(1 for r in sub if r.get("has_close_think")),
                "cls_counts": dict(Counter(r.get("diag", {}).get("cls", "err") for r in sub)),
                "onset_tok_median": onsets[len(onsets) // 2] if onsets else None,
                "onset_tok_min": onsets[0] if onsets else None,
                "onset_tok_max": onsets[-1] if onsets else None,
            }
        with open(args.summary_out, "w", encoding="utf-8") as sf:
            json.dump(summary, sf, indent=2)
        print("A3.2 SUMMARY:", json.dumps(summary, indent=2), flush=True)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=15)
        except Exception:
            srv.kill()
        logf.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
