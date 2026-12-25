#!/usr/bin/env python3
"""
Kvark Cocoon Pillar 2 Reproducible Head-to-Head Serving Benchmark
================================================================
Runs the EXACT SAME workload against any OpenAI-compatible inference server
(Kvark Cocoon, vLLM, SGLang, llama-server) on identical hardware, quantization
class, and speculative-decoding configuration.

Measures for each concurrency level B in --batches (e.g., 1,8,32,64):
  - TTFT (p50, p95, max ms)
  - TPOT (median ms/tok)
  - Aggregate decode throughput (tok/s) & per-user decode throughput (tok/s)
  - Total end-to-end throughput ((prompt + gen) / wall_s)
  - Optional prefix-cache reset between runs for apples-to-apples cold comparison

Stdlib-only Python 3 (zero third-party pip dependencies).
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import statistics
import time
import urllib.request


def reset_cache(base_url: str) -> None:
    for ep in ("/reset_prefix_cache", "/flush_cache"):
        try:
            req = urllib.request.Request(f"{base_url}{ep}", method="POST")
            with urllib.request.urlopen(req, timeout=15.0):
                return
        except Exception:
            pass


def stream_one(
    base_url: str,
    model: str,
    prompt_text: str,
    max_tokens: int,
    temperature: float,
    timeout: float = 900.0,
) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "enable_thinking": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("error"):
                raise RuntimeError(f"server error: {obj['error']}")
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    chunks += 1
    t_end = time.perf_counter()
    gen_toks = (usage or {}).get("completion_tokens", chunks)
    prompt_toks = (usage or {}).get("prompt_tokens", 0)
    ttft_ms = ((t_first - t0) * 1000.0) if t_first else ((t_end - t0) * 1000.0)
    dec_s = max(t_end - (t_first or t_end), 1e-6)
    return {
        "t0": t0,
        "t_first": t_first or t_end,
        "t_end": t_end,
        "ttft_ms": ttft_ms,
        "dec_s": dec_s,
        "tpot_ms": (dec_s * 1000.0 / max(gen_toks - 1, 1)) if gen_toks > 1 else 0.0,
        "prompt_tokens": prompt_toks,
        "gen_tokens": gen_toks,
    }


def make_prompt(idx: int, n_lines: int) -> str:
    header = f"[BENCH-REQ-{idx:04d}-ID-{idx * 3571 + 19}] Technical report analysis request #{idx}.\n"
    words = [
        "pipeline", "scheduler", "memory", "kernel", "bandwidth", "latency", "throughput",
        "quantization", "attention", "routing", "expert", "network", "protocol", "register",
        "vector", "tensor", "matrix", "stream", "buffer", "cache",
    ]
    lines = [header]
    for j in range(max(1, n_lines)):
        w0 = words[(idx * 5 + j * 3) % len(words)]
        w1 = words[(idx * 7 + j * 11 + 2) % len(words)]
        lines.append(f"Record {j:04d}: subsystem={w0} metric={w1} value={(idx * 41 + j * 17) % 1000}.\n")
    lines.append(f"Write a detailed multi-paragraph engineering summary of report #{idx}.")
    return "".join(lines)


def calibrate_lines(base_url: str, model: str, target_ctx: int) -> tuple[int, int]:
    if target_ctx <= 128:
        p = stream_one(base_url, model, make_prompt(9000, 2), max_tokens=2, temperature=0.0)
        return 2, p["prompt_tokens"]
    probe_lines = 40
    p = stream_one(base_url, model, make_prompt(9000, probe_lines), max_tokens=2, temperature=0.0)
    tpl = max((p["prompt_tokens"] - 40) / probe_lines, 1.0)
    n_lines = max(1, int((target_ctx - 64) / tpl))
    v = stream_one(base_url, model, make_prompt(9001, n_lines), max_tokens=2, temperature=0.0)
    return n_lines, v["prompt_tokens"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--engine-label", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--quant-class", required=True)
    ap.add_argument("--mtp", default="0")
    ap.add_argument("--context-tokens", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--batches", default="1,8,32,64")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    batch_list = [int(x.strip()) for x in args.batches.split(",") if x.strip()]
    n_lines, verified_ctx = calibrate_lines(args.url, args.model, args.context_tokens)
    print(f"[{args.engine_label}] Calibrated n_lines={n_lines} -> prompt_tokens={verified_ctx}", flush=True)

    # Warmup
    for w in range(args.warmup):
        _ = stream_one(args.url, args.model, make_prompt(8000 + w, min(n_lines, 16)), max_tokens=16, temperature=0.0)

    results = {}
    for b in batch_list:
        reset_cache(args.url)
        prompts = [make_prompt(b * 1000 + i, n_lines) for i in range(b)]
        t_wall0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=b) as ex:
            futs = [
                ex.submit(stream_one, args.url, args.model, prompts[i], args.max_tokens, 0.0)
                for i in range(b)
            ]
            rows = [f.result() for f in futs]
        wall_s = time.perf_counter() - t_wall0

        ttfts = sorted(r["ttft_ms"] for r in rows)
        tpots = sorted(r["tpot_ms"] for r in rows if r["tpot_ms"] > 0)
        tot_p = sum(r["prompt_tokens"] for r in rows)
        tot_g = sum(r["gen_tokens"] for r in rows)
        dec_win_s = max(max(r["t_end"] for r in rows) - min(r["t_first"] for r in rows), 1e-6)
        # Pure per-user decode rate after first token
        per_user_tps = statistics.median(
            [max(r["gen_tokens"] - 1, 1) / r["dec_s"] for r in rows]
        )
        entry = {
            "batch": b,
            "prompt_tokens_mean": round(tot_p / b, 1),
            "gen_tokens_total": tot_g,
            "wall_s": round(wall_s, 3),
            "decode_window_s": round(dec_win_s, 3),
            "ttft_p50_ms": round(statistics.median(ttfts), 2),
            "ttft_p95_ms": round(ttfts[int(0.95 * (len(ttfts) - 1))], 2),
            "tpot_p50_ms": round(statistics.median(tpots), 2) if tpots else 0.0,
            "per_user_decode_tok_s": round(per_user_tps, 2),
            "agg_decode_tok_s": round(tot_g / dec_win_s, 2),
            "total_tok_s": round((tot_p + tot_g) / max(wall_s, 1e-6), 2),
        }
        results[f"B={b}"] = entry
        print(
            f"[{args.engine_label}] B={b:2d} ctx={entry['prompt_tokens_mean']:6.0f} | "
            f"agg_dec={entry['agg_decode_tok_s']:7.1f} tok/s | per_user={entry['per_user_decode_tok_s']:6.1f} tok/s | "
            f"ttft_p50={entry['ttft_p50_ms']:7.1f}ms | tpot_p50={entry['tpot_p50_ms']:5.2f}ms | wall={entry['wall_s']:.2f}s",
            flush=True,
        )

    report = {
        "engine": args.engine_label,
        "model": args.model,
        "quant_class": args.quant_class,
        "mtp": args.mtp,
        "target_context_tokens": args.context_tokens,
        "verified_prompt_tokens": verified_ctx,
        "max_tokens": args.max_tokens,
        "results": results,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    report["report_sha256"] = hashlib.sha256(
        json.dumps(report, sort_keys=True).encode("utf-8")
    ).hexdigest()
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"[saved] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
