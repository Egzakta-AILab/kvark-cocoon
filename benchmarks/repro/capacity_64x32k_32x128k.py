#!/usr/bin/env python3
"""
Kvark Cocoon Pillar 3 Reproducible Verification Suite
=====================================================
Stdlib-only Python 3 benchmark & verifier for:
  1. stress      -- 64 concurrent sessions @ 32K context, or 32 sessions @ 128K context
                    (unique non-overlapping prompts so zero prefix-cache shortcutting).
  2. prefix      -- Real Prefix Cache TTFT speedup + output bit-exactness + genuine
                    POST /reset_prefix_cache eviction & KV block reclamation proof.
  3. invariance  -- Live OpenAI HTTP B=1 vs B=8 vs B=32 vs B=64 token & logprob parity.

Works against any OpenAI-compatible server (Kvark Cocoon, vLLM, SGLang).
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request


def http_json(url: str, payload: dict | None = None, method: str | None = None, timeout: float = 600.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method or ("POST" if data is not None else "GET"),
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_text(url: str, timeout: float = 30.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def parse_metrics(base_url: str) -> dict:
    out = {}
    try:
        txt = http_text(f"{base_url}/metrics", timeout=10.0)
    except Exception:
        return out
    for line in txt.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.strip().split()
        if len(parts) == 2:
            k, v = parts
            try:
                out[k] = float(v)
            except ValueError:
                pass
    return out


def stream_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float = 0.0,
    logprobs: bool = False,
    top_logprobs: int = 0,
    timeout: float = 900.0,
) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "enable_thinking": False,
    }
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = top_logprobs
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok_t = None
    chunks = 0
    content_parts = []
    reasoning_parts = []
    lp_seq = []
    usage = None
    finish_reason = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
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
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            txt = delta.get("content")
            rc = delta.get("reasoning_content")
            if txt or rc:
                now = time.perf_counter()
                if first_tok_t is None:
                    first_tok_t = now
                chunks += 1
                if txt:
                    content_parts.append(txt)
                if rc:
                    reasoning_parts.append(rc)
            lps = c0.get("logprobs")
            if lps and isinstance(lps, dict) and lps.get("content"):
                for item in lps["content"]:
                    lp_seq.append((item.get("token"), round(float(item.get("logprob", 0.0)), 4)))
    t_end = time.perf_counter()
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else ((t_end - t0) * 1000.0)
    decode_s = max(t_end - (first_tok_t or t_end), 1e-6)
    gen_tokens = (usage or {}).get("completion_tokens", chunks)
    prompt_tokens = (usage or {}).get("prompt_tokens", 0)
    return {
        "ok": True,
        "ttft_ms": ttft_ms,
        "wall_ms": (t_end - t0) * 1000.0,
        "decode_s": decode_s,
        "t_start": t0,
        "t_first": first_tok_t or t_end,
        "t_end": t_end,
        "prompt_tokens": prompt_tokens,
        "gen_tokens": gen_tokens,
        "finish_reason": finish_reason,
        "text": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "logprobs": lp_seq,
    }


def make_unique_filler_prompt(session_id: int, n_lines: int) -> list[dict]:
    """Generate a unique deterministic prompt with `n_lines` rows and ZERO shared prefix across sessions."""
    header = f"[SESSION-{session_id:04d}-SEED-{session_id * 7919 + 104729}] Unique telemetry document #{session_id}.\n"
    lines = [header]
    words = [
        "telemetry", "reactor", "turbine", "manifold", "harmonic", "voltage", "pressure",
        "catalyst", "gradient", "spectrum", "acoustic", "thermal", "kinetics", "boundary",
        "velocity", "magnetic", "integral", "matrix", "topology", "protocol",
    ]
    for j in range(max(1, n_lines)):
        w0 = words[(session_id * 7 + j * 3) % len(words)]
        w1 = words[(session_id * 11 + j * 5 + 1) % len(words)]
        w2 = words[(session_id * 13 + j * 7 + 2) % len(words)]
        val = ((session_id + 1) * 97 + j * 31) % 9973
        lines.append(f"Row {j:05d}: {w0} {w1} sensor={val} delta={j % 89} status={w2}.\n")
    lines.append(f"Summarize session {session_id} telemetry in three short numbered bullets.")
    return [{"role": "user", "content": "".join(lines)}]


def run_stress(args) -> dict:
    # Calibrate exact tokens/line using a safe small 100-line probe (always fits inside any max_seq!)
    probe_lines = 100
    probe_msg = make_unique_filler_prompt(9999, probe_lines)
    print(f"[stress] Calibrating tokens/line with {probe_lines}-line probe for target={args.context_tokens}...", flush=True)
    probe = stream_chat_completion(args.url, args.model, probe_msg, max_tokens=1, timeout=600.0)
    actual_probe_toks = probe["prompt_tokens"]
    if actual_probe_toks <= 0:
        raise RuntimeError(f"Calibration probe returned prompt_tokens={actual_probe_toks}")
    toks_per_line = max((actual_probe_toks - 48) / probe_lines, 1.0)
    # Aim slightly below target (target - 64) so generated tokens + margin stay comfortably inside max_seq
    n_lines = max(1, int((args.context_tokens - 96) / toks_per_line))
    # Verify exact calibrated length with 1 quick probe!
    verify_probe = stream_chat_completion(args.url, args.model, make_unique_filler_prompt(9998, n_lines), max_tokens=1, timeout=600.0)
    print(
        f"[stress] Probe: {actual_probe_toks} toks ({toks_per_line:.2f} tok/line) -> n_lines={n_lines} -> verified {verify_probe['prompt_tokens']} prompt tokens",
        flush=True,
    )

    # Flush prefix cache before stress run
    try:
        http_json(f"{args.url}/reset_prefix_cache", method="POST")
    except Exception:
        pass

    prompts = [make_unique_filler_prompt(i, n_lines) for i in range(args.sessions)]
    m_before = parse_metrics(args.url)
    print(f"[stress] Launching {args.sessions} CONCURRENT sessions ({verify_probe['prompt_tokens']} tok ctx, max_tokens={args.max_tokens})...", flush=True)

    t_wall0 = time.perf_counter()
    peak_blocks_used = 0
    stop_poll = False

    def poll_metrics():
        nonlocal peak_blocks_used
        while not stop_poll:
            mm = parse_metrics(args.url)
            tot = mm.get("cocoon_kv_blocks_total", 0)
            free = mm.get("cocoon_kv_blocks_free", tot)
            used = int(tot - free)
            if used > peak_blocks_used:
                peak_blocks_used = used
            time.sleep(0.25)

    results = []
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.sessions + 1) as ex:
        poll_fut = ex.submit(poll_metrics)
        futs = [
            ex.submit(
                stream_chat_completion,
                args.url,
                args.model,
                prompts[i],
                args.max_tokens,
                0.0,
                False,
                0,
                args.timeout,
            )
            for i in range(args.sessions)
        ]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs)):
            try:
                results.append(fut.result())
            except Exception as e:
                errors.append({"idx": idx, "error": str(e)})
        stop_poll = True
        poll_fut.result()

    t_wall_s = time.perf_counter() - t_wall0
    m_after = parse_metrics(args.url)

    ttfts = sorted(r["ttft_ms"] for r in results)
    p_toks = [r["prompt_tokens"] for r in results]
    g_toks = [r["gen_tokens"] for r in results]
    t_first_min = min((r["t_first"] for r in results), default=t_wall0)
    t_end_max = max((r["t_end"] for r in results), default=t_wall0)
    decode_window_s = max(t_end_max - t_first_min, 1e-6)
    per_user_dec_tps = [
        (r["gen_tokens"] / r["decode_s"]) for r in results if r["gen_tokens"] > 1 and r["decode_s"] > 0
    ]

    summary = {
        "mode": "stress",
        "model": args.model,
        "sessions_requested": args.sessions,
        "sessions_succeeded": len(results),
        "sessions_failed": len(errors),
        "errors": errors[:5],
        "target_context_tokens": args.context_tokens,
        "prompt_tokens_min": min(p_toks) if p_toks else 0,
        "prompt_tokens_mean": round(statistics.mean(p_toks), 1) if p_toks else 0.0,
        "prompt_tokens_max": max(p_toks) if p_toks else 0,
        "total_prompt_tokens": sum(p_toks),
        "total_gen_tokens": sum(g_toks),
        "wall_seconds": round(t_wall_s, 3),
        "decode_window_seconds": round(decode_window_s, 3),
        "ttft_p50_ms": round(statistics.median(ttfts), 2) if ttfts else 0.0,
        "ttft_p95_ms": round(ttfts[int(0.95 * (len(ttfts) - 1))], 2) if ttfts else 0.0,
        "ttft_max_ms": round(max(ttfts), 2) if ttfts else 0.0,
        "agg_decode_tok_s": round(sum(g_toks) / decode_window_s, 2),
        "total_prompt_plus_gen_tok_s": round((sum(p_toks) + sum(g_toks)) / max(t_wall_s, 1e-6), 2),
        "per_user_decode_tok_s_median": round(statistics.median(per_user_dec_tps), 2) if per_user_dec_tps else 0.0,
        "kv_blocks_total": int(m_after.get("cocoon_kv_blocks_total", 0)),
        "kv_blocks_peak_used": peak_blocks_used,
        "kv_tokens_peak_resident": peak_blocks_used * 64,
        "kv_blocks_free_after": int(m_after.get("cocoon_kv_blocks_free", 0)),
        "vram_allocated_gib": round(m_after.get("cocoon_vram_allocated_gib", 0.0), 3),
        "max_batch_configured": int(m_after.get("cocoon_max_batch", 0)),
        "active_b_steps": {
            k: int(v - m_before.get(k, 0))
            for k, v in m_after.items()
            if k.startswith("cocoon_batch_size_steps_total") and (v - m_before.get(k, 0)) > 0
        },
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def run_prefix(args) -> dict:
    # 1. Clean reset
    rst0 = http_json(f"{args.url}/reset_prefix_cache", method="POST")
    m0 = parse_metrics(args.url)
    # Build a ~4,096-token shared system prompt
    sys_lines = ["You are Kvark Enterprise Architectural Assistant. Follow every specification below verbatim.\n"]
    for i in range(260):
        sys_lines.append(
            f"Policy-{i:03d}: All deterministic audit streams must preserve canonical byte ordering, "
            f"zero-atomic floating-point reductions, and RFC-2104 HMAC verification across node shard {i % 16}.\n"
        )
    shared_sys = "".join(sys_lines)

    # 2. Cold request #0 (populates prefix cache!)
    q0 = [{"role": "system", "content": shared_sys}, {"role": "user", "content": "State Policy-042 in one sentence."}]
    cold = stream_chat_completion(args.url, args.model, q0, max_tokens=32)
    m_after_cold = parse_metrics(args.url)

    # 3. Repeat exact q0 to verify BIT-EXACT output on prefix hit!
    warm_same = stream_chat_completion(args.url, args.model, q0, max_tokens=32)
    exact_match_on_hit = (cold["text"] == warm_same["text"]) and (cold["reasoning"] == warm_same["reasoning"])

    # 4. Run 16 distinct user questions sharing the exact same 4K system prompt
    warm_ttfts = []
    for k in range(16):
        qk = [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": f"Summarize Policy-{k * 10 + 3:03d} in one short sentence."},
        ]
        rk = stream_chat_completion(args.url, args.model, qk, max_tokens=24)
        warm_ttfts.append(rk["ttft_ms"])

    m_before_reset = parse_metrics(args.url)

    # 5. Call POST /reset_prefix_cache and verify genuine eviction + block reclamation!
    rst1 = http_json(f"{args.url}/reset_prefix_cache", method="POST")
    m_after_reset = parse_metrics(args.url)

    hits_delta = int(m_before_reset.get("cocoon_prefix_cache_hits_total", 0) - m0.get("cocoon_prefix_cache_hits_total", 0))
    toks_saved = int(m_before_reset.get("cocoon_prefix_cache_tokens_saved_total", 0) - m0.get("cocoon_prefix_cache_tokens_saved_total", 0))
    warm_med = statistics.median(warm_ttfts)
    summary = {
        "mode": "prefix",
        "model": args.model,
        "initial_reset": rst0,
        "shared_prompt_tokens": cold["prompt_tokens"],
        "cold_ttft_ms": round(cold["ttft_ms"], 2),
        "warm_same_ttft_ms": round(warm_same["ttft_ms"], 2),
        "warm_16_ttft_median_ms": round(warm_med, 2),
        "warm_16_ttft_p95_ms": round(sorted(warm_ttfts)[15], 2),
        "ttft_speedup_x": round(cold["ttft_ms"] / max(warm_med, 0.01), 2),
        "exact_output_match_cold_vs_warm": exact_match_on_hit,
        "prefix_hits_observed": hits_delta,
        "prefix_tokens_saved": toks_saved,
        "entries_before_reset": int(m_before_reset.get("cocoon_prefix_cache_entries", 0)),
        "reset_response": rst1,
        "entries_after_reset": int(m_after_reset.get("cocoon_prefix_cache_entries", 0)),
        "kv_blocks_free_before_reset": int(m_before_reset.get("cocoon_kv_blocks_free", 0)),
        "kv_blocks_free_after_reset": int(m_after_reset.get("cocoon_kv_blocks_free", 0)),
        "pass": bool(
            exact_match_on_hit
            and hits_delta >= 17
            and rst1.get("prefix_cache_enabled") is True
            and rst1.get("evicted_entries", 0) >= 1
            and rst1.get("freed_kv_blocks", 0) >= 32
            and int(m_after_reset.get("cocoon_prefix_cache_entries", 0)) == 0
        ),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def run_invariance(args) -> dict:
    try:
        http_json(f"{args.url}/reset_prefix_cache", method="POST")
    except Exception:
        pass
    base_prompts = [
        "Explain how Mixture-of-Experts routing works in three short bullet points.",
        "Compute 17 * 23 + 41 step by step and end with the integer answer.",
        "Write a 5-line Rust function that computes Fibonacci numbers iteratively.",
        "Compare RDMA RoCE v2 and TCP for distributed tensor all-to-all communication.",
    ]
    # 1. Capture B=1 sequential ground truth (tokens + logprobs)
    refs = []
    for p in base_prompts:
        r = stream_chat_completion(
            args.url,
            args.model,
            [{"role": "user", "content": p}],
            max_tokens=args.max_tokens,
            temperature=0.0,
            logprobs=True,
            top_logprobs=3,
        )
        refs.append(r)

    batch_results = {}
    all_pass = True
    for b in [8, 32, 64]:
        if b > args.sessions:
            continue
        try:
            http_json(f"{args.url}/reset_prefix_cache", method="POST")
        except Exception:
            pass
        with concurrent.futures.ThreadPoolExecutor(max_workers=b) as ex:
            futs = [
                ex.submit(
                    stream_chat_completion,
                    args.url,
                    args.model,
                    [{"role": "user", "content": base_prompts[i % 4]}],
                    args.max_tokens,
                    0.0,
                    True,
                    3,
                )
                for i in range(b)
            ]
            outs = [f.result() for f in futs]
        text_matches = 0
        lp_matches = 0
        for i, o in enumerate(outs):
            ref = refs[i % 4]
            if o["text"] == ref["text"] and o["reasoning"] == ref["reasoning"]:
                text_matches += 1
            if o["logprobs"] == ref["logprobs"]:
                lp_matches += 1
        ok = (text_matches == b) and (lp_matches == b)
        if not ok:
            all_pass = False
        batch_results[f"B={b}"] = {
            "exact_text_matches": f"{text_matches}/{b}",
            "exact_logprob_matches": f"{lp_matches}/{b}",
            "pass": ok,
        }
    summary = {
        "mode": "invariance",
        "model": args.model,
        "max_tokens": args.max_tokens,
        "batches": batch_results,
        "all_pass": all_pass,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["stress", "prefix", "invariance"], required=True)
    ap.add_argument("--sessions", type=int, default=64)
    ap.add_argument("--context-tokens", type=int, default=32768)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--timeout", type=float, default=5400.0)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    if args.mode == "stress":
        res = run_stress(args)
    elif args.mode == "prefix":
        res = run_prefix(args)
    else:
        res = run_invariance(args)

    res["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    raw = json.dumps(res, sort_keys=True).encode("utf-8")
    res["report_sha256"] = hashlib.sha256(raw).hexdigest()
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"[saved] {args.out_json} (sha256={res['report_sha256'][:16]}...)", flush=True)


if __name__ == "__main__":
    main()
