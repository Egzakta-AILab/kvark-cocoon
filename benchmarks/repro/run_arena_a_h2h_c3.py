#!/usr/bin/env python3
"""
Work Order #3 + Amendment 1: Arena A Like-for-Like HTTP Head-to-Head Harness (Schema v3)
========================================================================================
Measures Cocoon (attested profile) and vLLM (stock FP8) on the SAME GPU, SAME DAY,
using the EXACT SAME unbuffered `http.client` + `resp.readline()` SSE client (Amendment 1 B2),
identical frozen prompts, identical token limits, greedy decoding, MTP off on both sides,
and 5 repetitions with median and [min, max] range (Rule R3).

Workloads (all keys match `scripts/generate_scoreboard.py`):
  1. Pure decode at B = 1, 8, 32, 64 (128 output tokens, short 64-tok prompts, 5 runs)
  2. Single-request HTTP TTFT at 2K, 8K, 32K (max_tokens=1, cold prefix cache, 5 runs)
  3. 64x2K cold burst (64 unique ~2K prompts, max_tokens=64, cold prefix cache, 5 runs)
  4. 29x39K production-shape multi-turn (29 unique ~39K prompts Cold T1 + Warm T2, max_tokens=64)

Strictly unsigned (`evidence_signature: null`, Rule R2).
"""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
import pathlib
import statistics
import sys
import time
import urllib.parse

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evidence_common as ec


WORDS = [
    "pipeline", "scheduler", "memory", "kernel", "bandwidth", "latency", "throughput",
    "quantization", "attention", "routing", "expert", "network", "protocol", "register",
    "vector", "tensor", "matrix", "stream", "buffer", "cache", "compiler", "ledger",
    "barrier", "warpgroup", "swizzle", "prefetch", "paged", "radix", "sparse", "dense",
]


def make_unique_prompt(tag: str, idx: int, n_lines: int) -> str:
    parts = [f"[{tag}-{idx:04d}-SEED-{(idx * 7919 + 104729) % 1000003}] Technical engineering dossier #{idx}.\n"]
    for j in range(max(1, n_lines)):
        w0 = WORDS[(idx * 5 + j * 3) % len(WORDS)]
        w1 = WORDS[(idx * 7 + j * 11 + 2) % len(WORDS)]
        w2 = WORDS[(idx * 13 + j * 17 + 5) % len(WORDS)]
        v = (idx * 97 + j * 31 + 13) % 9973
        parts.append(f"Row {j:05d}: module={w0} stage={w1} target={w2} reading={v}.\n")
    parts.append(f"Provide a concise technical summary of dossier #{idx}.")
    return "".join(parts)


def http_json(base_url: str, method: str, path: str, body: dict | None = None, timeout: float = 30.0) -> tuple[int, dict]:
    u = urllib.parse.urlparse(base_url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    try:
        headers = {"Content-Type": "application/json"} if body is not None else {}
        data = json.dumps(body).encode("utf-8") if body is not None else None
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        try:
            parsed = json.loads(raw.decode("utf-8", errors="replace")) if raw else {}
        except Exception:
            parsed = {"raw": raw.decode("utf-8", errors="replace")[:500]}
        return resp.status, parsed
    finally:
        conn.close()


def reset_prefix_cache(base_url: str) -> None:
    for ep in ("/reset_prefix_cache", "/flush_cache"):
        try:
            st, _ = http_json(base_url, "POST", ep, timeout=30.0)
            if st < 400:
                return
        except Exception:
            pass


def sse_chat_request(
    base_url: str,
    model_id: str,
    messages: list[dict],
    max_tokens: int,
    timeout: float = 900.0,
) -> dict:
    """Identical unbuffered http.client + resp.readline() SSE client used for ALL engines."""
    u = urllib.parse.urlparse(base_url)
    payload = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "enable_thinking": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    raw_body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    out_text = []
    usage = None
    try:
        conn.request("POST", "/v1/chat/completions", body=raw_body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            err_txt = resp.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"HTTP {resp.status}: {err_txt}")
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body_s = line[5:].strip()
            if body_s == "[DONE]":
                break
            obj = json.loads(body_s)
            if obj.get("error"):
                raise RuntimeError(f"SSE error: {obj['error']}")
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                tok_s = delta.get("content") or delta.get("reasoning_content") or ""
                if tok_s:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    chunks += 1
                    out_text.append(tok_s)
    finally:
        conn.close()
    t_end = time.perf_counter()
    gen_toks = int((usage or {}).get("completion_tokens") or chunks)
    prompt_toks = int((usage or {}).get("prompt_tokens") or 0)
    ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else ((t_end - t0) * 1000.0)
    dec_s = max(t_end - (t_first if t_first is not None else t_end), 1e-6)
    tpot_ms = (dec_s * 1000.0 / max(gen_toks - 1, 1)) if gen_toks > 1 else 0.0
    return {
        "t0": t0,
        "t_first": t_first if t_first is not None else t_end,
        "t_end": t_end,
        "ttft_ms": ttft_ms,
        "dec_s": dec_s,
        "tpot_ms": tpot_ms,
        "prompt_tokens": prompt_toks,
        "gen_tokens": gen_toks,
        "text_sha256": hashlib.sha256("".join(out_text).encode("utf-8")).hexdigest()[:16],
        "text": "".join(out_text),
    }


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def run_concurrent_batch(
    base_url: str,
    model_id: str,
    messages_list: list[list[dict]],
    max_tokens: int,
    reset_before: bool = True,
) -> dict:
    if reset_before:
        reset_prefix_cache(base_url)
    t_wall0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(messages_list)) as ex:
        futs = [ex.submit(sse_chat_request, base_url, model_id, m, max_tokens) for m in messages_list]
        rows = [f.result() for f in futs]
    t_wall1 = time.perf_counter()
    wall_s = t_wall1 - t_wall0
    ttfts = [r["ttft_ms"] for r in rows]
    tpots = [r["tpot_ms"] for r in rows if r["gen_tokens"] > 1]
    total_prompt = sum(r["prompt_tokens"] for r in rows)
    total_gen = sum(r["gen_tokens"] for r in rows)
    first_t = min(r["t_first"] for r in rows)
    last_first_t = max(r["t_first"] for r in rows)
    last_end_t = max(r["t_end"] for r in rows)
    agg_dec_tok_s = total_gen / max(last_end_t - first_t, 1e-6)
    per_user_tok_s = statistics.median([r["gen_tokens"] / max(r["dec_s"], 1e-6) for r in rows])
    return {
        "wall_s": round(wall_s, 4),
        "ttft_p50_ms": round(percentile(ttfts, 50), 2),
        "ttft_p95_ms": round(percentile(ttfts, 95), 2),
        "ttft_max_ms": round(max(ttfts), 2),
        "tpot_p50_ms": round(percentile(tpots, 50), 3) if tpots else 0.0,
        "tpot_p95_ms": round(percentile(tpots, 95), 3) if tpots else 0.0,
        "step_ms": round(percentile(tpots, 50), 3) if tpots else 0.0,
        "agg_decode_tok_s": round(agg_dec_tok_s, 2),
        "per_user_decode_tok_s": round(per_user_tok_s, 2),
        "total_prompt_tokens": total_prompt,
        "total_gen_tokens": total_gen,
        "n_ok": len(rows),
        "pure_decode_window_s": round(max(last_end_t - last_first_t, 0.0), 4),
        "text_hashes": [r["text_sha256"] for r in rows],
        "texts": [r["text"] for r in rows],
    }


def run_suite_for_engine(base_url: str, model_id: str, reps: int, prod_reps: int) -> tuple[dict, str]:
    # Build deterministic frozen prompt sets and hash them
    decode_prompts = {
        b: [[{"role": "user", "content": make_unique_prompt(f"DEC-B{b}", i, 3)}] for i in range(b)]
        for b in (1, 8, 32, 64)
    }
    # Target ~2K, ~8K, ~32K, ~39K tokens (measured 25.88 tokens/line in Qwen4 BPE -> 78 / 315 / 1264 / 1505 lines)
    ttft_prompts = {
        "2K": [[{"role": "user", "content": make_unique_prompt("TTFT-2K", r, 78)}] for r in range(reps)],
        "8K": [[{"role": "user", "content": make_unique_prompt("TTFT-8K", r, 315)}] for r in range(reps)],
        "32K": [[{"role": "user", "content": make_unique_prompt("TTFT-32K", r, 1264)}] for r in range(reps)],
    }
    burst_64x2k_runs = [
        [[{"role": "user", "content": make_unique_prompt(f"BURST64-R{r}", i, 78)}] for i in range(64)]
        for r in range(reps)
    ]
    prod_29x39k_t1 = [
        [{"role": "user", "content": make_unique_prompt("PROD29-T1", i, 1505)}]
        for i in range(29)
    ]
    prod_followup = "List the top three numerical anomalies from the dossier above in one bulleted paragraph with exact row numbers."

    input_hasher = hashlib.sha256()
    input_hasher.update(json.dumps({
        "decode": decode_prompts,
        "ttft": ttft_prompts,
        "burst_64x2k": burst_64x2k_runs,
        "prod_29x39k_t1": prod_29x39k_t1,
        "prod_followup": prod_followup,
    }, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    input_sha256 = input_hasher.hexdigest()

    # Warmup 2 short requests (not recorded)
    for w in range(2):
        sse_chat_request(base_url, model_id, [{"role": "user", "content": f"Warmup ping {w}."}], 8)

    # 1. Pure decode B = 1, 8, 32, 64 (5 runs, median & range)
    pure_decode = {}
    for b in (1, 8, 32, 64):
        runs = []
        for r in range(reps):
            res = run_concurrent_batch(base_url, model_id, decode_prompts[b], max_tokens=128, reset_before=True)
            res.pop("texts", None)
            runs.append(res)
        tpots = [x["tpot_p50_ms"] for x in runs]
        med_tpot = round(statistics.median(tpots), 3)
        pure_decode[f"B={b}"] = {
            "step_ms": med_tpot,
            "tpot_p50_ms": med_tpot,
            "tpot_range_ms": [round(min(tpots), 3), round(max(tpots), 3)],
            "agg_decode_tok_s_median": round(statistics.median([x["agg_decode_tok_s"] for x in runs]), 2),
            "per_user_decode_tok_s_median": round(statistics.median([x["per_user_decode_tok_s"] for x in runs]), 2),
            "wall_s_median": round(statistics.median([x["wall_s"] for x in runs]), 4),
            "runs": runs,
        }
        print(f"  [decode] B={b:2d}: median={med_tpot:.3f} ms range=[{min(tpots):.3f}, {max(tpots):.3f}] agg={pure_decode[f'B={b}']['agg_decode_tok_s_median']:.1f} tok/s", flush=True)

    # 2. Single-request HTTP TTFT at 2K, 8K, 32K (5 runs, median & range)
    http_ttft = {}
    for label in ("2K", "8K", "32K"):
        runs = []
        for r in range(reps):
            reset_prefix_cache(base_url)
            res = sse_chat_request(base_url, model_id, ttft_prompts[label][r], max_tokens=1)
            runs.append({
                "run": r,
                "ttft_ms": round(res["ttft_ms"], 2),
                "prompt_tokens": res["prompt_tokens"],
                "gen_tokens": res["gen_tokens"],
                "text_sha256": res["text_sha256"],
            })
        vals = [x["ttft_ms"] for x in runs]
        med = round(statistics.median(vals), 2)
        http_ttft[label] = {
            "ttft_median_ms": med,
            "ttft_range_ms": [round(min(vals), 2), round(max(vals), 2)],
            "prompt_tokens": runs[0]["prompt_tokens"],
            "runs": runs,
        }
        print(f"  [ttft]   {label:3s} ({runs[0]['prompt_tokens']} tok): median={med:.2f} ms range=[{min(vals):.2f}, {max(vals):.2f}]", flush=True)

    # 3. 64x2K cold burst (5 runs, median & range, max_tokens=128 matching Cycle 2 64x2K spec)
    b64_runs = []
    for r in range(reps):
        res = run_concurrent_batch(base_url, model_id, burst_64x2k_runs[r], max_tokens=128, reset_before=True)
        res.pop("texts", None)
        b64_runs.append(res)
    b64_walls = [x["wall_s"] for x in b64_runs]
    b64_ttfts = [x["ttft_p50_ms"] for x in b64_runs]
    burst_64x2k = {
        "wall_median_s": round(statistics.median(b64_walls), 3),
        "wall_range_s": [round(min(b64_walls), 3), round(max(b64_walls), 3)],
        "ttft_p50_median_ms": round(statistics.median(b64_ttfts), 2),
        "ttft_p50_range_ms": [round(min(b64_ttfts), 2), round(max(b64_ttfts), 2)],
        "ttft_p95_median_ms": round(statistics.median([x["ttft_p95_ms"] for x in b64_runs]), 2),
        "tpot_p50_median_ms": round(statistics.median([x["tpot_p50_ms"] for x in b64_runs]), 3),
        "per_user_decode_tok_s_median": round(statistics.median([x["per_user_decode_tok_s"] for x in b64_runs]), 2),
        "agg_decode_tok_s_median": round(statistics.median([x["agg_decode_tok_s"] for x in b64_runs]), 2),
        "runs": b64_runs,
    }
    print(f"  [64x2K]  wall={burst_64x2k['wall_median_s']:.3f}s range=[{min(b64_walls):.3f},{max(b64_walls):.3f}] ttft_p50={burst_64x2k['ttft_p50_median_ms']:.1f}ms", flush=True)

    # 4. 29x39K production-shape multi-turn (Cold T1 + Warm T2)
    # Give each cold rep a distinct 1-token nonce at index 0 so BOTH Cocoon and vLLM
    # experience a genuine cold prefill on every rep (vLLM has no /reset_prefix_cache by default).
    cold_runs = []
    warm_runs = []
    for r in range(prod_reps):
        t1_rep = [
            [{"role": "user", "content": f"[REP-{r}] " + prod_29x39k_t1[i][0]["content"]}]
            for i in range(29)
        ]
        c_res = run_concurrent_batch(base_url, model_id, t1_rep, max_tokens=64, reset_before=True)
        t1_texts = c_res.pop("texts")
        t2_msgs = [
            t1_rep[i] + [
                {"role": "assistant", "content": t1_texts[i]},
                {"role": "user", "content": prod_followup},
            ]
            for i in range(29)
        ]
        w_res = run_concurrent_batch(base_url, model_id, t2_msgs, max_tokens=64, reset_before=False)
        w_res.pop("texts", None)
        cold_runs.append(c_res)
        warm_runs.append(w_res)
    prod_29x39k = {}
    if prod_reps > 0:
        c_walls = [x["wall_s"] for x in cold_runs]
        w_walls = [x["wall_s"] for x in warm_runs]
        prod_29x39k = {
            "cold_wall_s": round(statistics.median(c_walls), 3),
            "cold_wall_range_s": [round(min(c_walls), 3), round(max(c_walls), 3)],
            "cold_ttft_p50_ms": round(statistics.median([x["ttft_p50_ms"] for x in cold_runs]), 2),
            "cold_ttft_p95_ms": round(statistics.median([x["ttft_p95_ms"] for x in cold_runs]), 2),
            "cold_goodput": min(x["n_ok"] for x in cold_runs),
            "cold_per_user_decode_tok_s": round(statistics.median([x["per_user_decode_tok_s"] for x in cold_runs]), 2),
            "warm_wall_s": round(statistics.median(w_walls), 3),
            "warm_wall_range_s": [round(min(w_walls), 3), round(max(w_walls), 3)],
            "warm_ttft_p50_ms": round(statistics.median([x["ttft_p50_ms"] for x in warm_runs]), 2),
            "warm_ttft_p95_ms": round(statistics.median([x["ttft_p95_ms"] for x in warm_runs]), 2),
            "warm_goodput": min(x["n_ok"] for x in warm_runs),
            "warm_per_user_decode_tok_s": round(statistics.median([x["per_user_decode_tok_s"] for x in warm_runs]), 2),
            "cold_runs": cold_runs,
            "warm_runs": warm_runs,
        }
        print(f"  [29x39K] cold={prod_29x39k['cold_wall_s']:.2f}s (ttft_p50={prod_29x39k['cold_ttft_p50_ms']:.0f}ms) | warm={prod_29x39k['warm_wall_s']:.2f}s (ttft_p50={prod_29x39k['warm_ttft_p50_ms']:.0f}ms)", flush=True)

    return {
        "pure_decode": pure_decode,
        "http_ttft": http_ttft,
        "burst_64x2k": burst_64x2k,
        "prod_29x39k": prod_29x39k,
    }, input_sha256


def compute_ratios(doc: dict) -> dict:
    ratios = {}
    dc = doc.get("cocoon_attested_pure_decode", {})
    dv = doc.get("vllm_stock_pure_decode", {})
    for b, k in (("B=1", "decode_b1_tpot_vs_vllm"), ("B=8", "decode_b8_tpot_vs_vllm"),
                 ("B=32", "decode_b32_tpot_vs_vllm"), ("B=64", "decode_b64_tpot_vs_vllm")):
        if dc.get(b, {}).get("step_ms") and dv.get(b, {}).get("tpot_p50_ms"):
            ratios[k] = round(dc[b]["step_ms"] / dv[b]["tpot_p50_ms"], 4)
    tc = doc.get("cocoon_attested_http_ttft", {})
    tv = doc.get("vllm_stock_http_ttft", {})
    for lbl, k in (("2K", "ttft_2k_vs_vllm"), ("8K", "ttft_8k_vs_vllm"), ("32K", "ttft_32k_vs_vllm")):
        if tc.get(lbl, {}).get("ttft_median_ms") and tv.get(lbl, {}).get("ttft_median_ms"):
            ratios[k] = round(tc[lbl]["ttft_median_ms"] / tv[lbl]["ttft_median_ms"], 4)
    bc = doc.get("cocoon_attested_burst_64x2k", {})
    bv = doc.get("vllm_stock_burst_64x2k", {})
    if bc.get("wall_median_s") and bv.get("wall_median_s"):
        ratios["burst_64x2k_wall_vs_vllm"] = round(bc["wall_median_s"] / bv["wall_median_s"], 4)
    if bc.get("ttft_p50_median_ms") and bv.get("ttft_p50_median_ms"):
        ratios["ttft_p50_b64_vs_vllm"] = round(bc["ttft_p50_median_ms"] / bv["ttft_p50_median_ms"], 4)
    pc = doc.get("cocoon_attested_prod_29x39k", {})
    pv = doc.get("vllm_stock_prod_29x39k", {})
    if pc.get("cold_wall_s") and pv.get("cold_wall_s"):
        ratios["prod_29x39k_cold_wall_vs_vllm"] = round(pc["cold_wall_s"] / pv["cold_wall_s"], 4)
        ratios["prod_29x39k_cold_goodput_ratio"] = round(pv["cold_wall_s"] / pc["cold_wall_s"], 4)
    if pc.get("warm_wall_s") and pv.get("warm_wall_s"):
        ratios["prod_29x39k_warm_wall_vs_vllm"] = round(pc["warm_wall_s"] / pv["warm_wall_s"], 4)
        ratios["prod_29x39k_warm_goodput_ratio"] = round(pv["warm_wall_s"] / pc["warm_wall_s"], 4)
    return ratios


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["cocoon", "vllm"], required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-name", default="Qwen4-35B-A3B-FP8")
    ap.add_argument("--gpu-index", type=int, default=2)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--prod-reps", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cocoon-bin", default="")
    ap.add_argument("--git-commit", default="")
    ap.add_argument("--comparator-image-digest", default="")
    ap.add_argument("--comparator-version", default="")
    ap.add_argument("--comparator-cmd", default="")
    ap.add_argument("--quantization-class", default="FP8 weights (W8A8 MoE + FP8 KV cache on both engines)")
    ap.add_argument("--model-license", default="")
    ap.add_argument("--model-revision", default="")
    ap.add_argument("--interconnect-topology", default="single_gpu (in-house H200 NVL bridge-group host)")
    ap.add_argument("--workload-class", default="prose_synthetic_dossier")
    args = ap.parse_args()

    out_path = pathlib.Path(args.out)
    doc = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}

    gpu_prov = ec.query_gpu_provenance(args.gpu_index)
    # Note: the server under test is the single allowed compute process on this GPU!
    apps_non_self = len(gpu_prov["gpu_compute_apps_before"])
    if apps_non_self > 1:
        print(f"WARNING: {apps_non_self} compute apps detected on GPU {args.gpu_index}: {gpu_prov['gpu_compute_apps_before']}", file=sys.stderr)
    if doc.get("model_path") == args.model_path and doc.get("weights_manifest"):
        w_manifest = doc["weights_manifest"]
    else:
        w_manifest = ec.compute_weights_manifest(args.model_path)

    print(f"=== Running Arena A Cycle 3 H2H for {args.engine} at {args.base_url} (reps={args.reps}, prod_reps={args.prod_reps}) ===", flush=True)
    res, input_sha256 = run_suite_for_engine(args.base_url, args.model_id, args.reps, args.prod_reps)

    doc["schema"] = "cocoon-evidence/3"
    doc["experiment"] = "h2h_arena_a_c3"
    doc["model_name"] = args.model_name
    doc["model_path"] = args.model_path
    doc["input_set_sha256"] = input_sha256
    doc["weights_manifest"] = w_manifest
    doc["weights_manifest_sha256"] = w_manifest["weights_manifest_sha256"]
    doc["http_client"] = "python3 http.client.HTTPConnection + resp.readline() (identical for Cocoon and vLLM)"
    doc["speculative_decoding"] = "off (MTP=0 on both engines)"
    doc["speculation"] = "off"
    doc["workload_class"] = args.workload_class
    doc["interconnect_topology"] = args.interconnect_topology
    doc["quantization_class"] = args.quantization_class
    if args.model_license:
        doc["model_license"] = args.model_license
    if args.model_revision:
        doc["model_revision"] = args.model_revision
    doc["reps"] = args.reps
    doc["prod_reps"] = args.prod_reps
    doc["evidence_signature"] = None
    doc["verdict"] = "Pending controller decision"
    doc["utc_timestamp"] = ec.utc_now_iso()

    # Exclusive check: 1 process = only the server under test on this GPU!
    exclusive_ok = (apps_non_self <= 1)
    gpu_prov["scoreboard_eligible"] = (not gpu_prov["power_limited"]) and (not gpu_prov["x1_link"]) and exclusive_ok
    if exclusive_ok and "shared_gpu_non_exclusive" in gpu_prov["eligibility_labels"]:
        gpu_prov["eligibility_labels"].remove("shared_gpu_non_exclusive")
    doc.update(gpu_prov)

    if args.engine == "cocoon":
        _, health = http_json(args.base_url, "GET", "/health", timeout=15.0)
        doc["batch_invariant"] = bool(health.get("batch_invariant", True))
        doc["git_commit"] = args.git_commit or health.get("git_commit", "")
        doc["engine_build_id"] = health.get("engine_build_id", "")
        doc["dirty"] = bool(health.get("git_dirty", health.get("dirty", False)))
        doc["binary_sha256"] = ec.sha256_file(pathlib.Path(args.cocoon_bin)) if args.cocoon_bin and pathlib.Path(args.cocoon_bin).is_file() else ""
        doc["numeric_profile_sha256"] = health.get("numeric_profile_sha256", "")
        doc["ptx_module_hashes"] = health.get("ptx_module_hashes", {})
        doc["manifest_verified"] = health.get("manifest_verified", False)
        doc["manifest_sha256"] = health.get("manifest_sha256", "")
        doc["cocoon_env"] = {k: v for k, v in sorted(os.environ.items()) if k.startswith("COCOON_")}
        doc["command_line"] = " ".join(sys.argv)
        doc["cocoon_health"] = health
        doc["cocoon_attested_pure_decode"] = res["pure_decode"]
        doc["cocoon_attested_http_ttft"] = res["http_ttft"]
        doc["cocoon_attested_burst_64x2k"] = res["burst_64x2k"]
        doc["cocoon_attested_prod_29x39k"] = res["prod_29x39k"]
        doc["per_item"] = [{"engine": "cocoon", **res}]
    else:
        doc["comparator_image_digest"] = args.comparator_image_digest
        doc["comparator_version"] = args.comparator_version
        doc["comparator_command"] = args.comparator_cmd
        doc["vllm_stock_pure_decode"] = res["pure_decode"]
        doc["vllm_stock_http_ttft"] = res["http_ttft"]
        doc["vllm_stock_burst_64x2k"] = res["burst_64x2k"]
        doc["vllm_stock_prod_29x39k"] = res["prod_29x39k"]
        prev_pi = [x for x in (doc.get("per_item") or []) if x.get("engine") != "vllm"]
        prev_pi.append({"engine": "vllm", **res})
        doc["per_item"] = prev_pi

    doc["gate_ratios"] = compute_ratios(doc)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} | gate_ratios={doc['gate_ratios']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
