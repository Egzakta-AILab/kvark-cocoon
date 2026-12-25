#!/usr/bin/env python3
"""
Work Order #3, Amendment 2 (S0.4 / S0.5 / B1): Like-for-like HTTP Speculation Harness.

Uses http.client.HTTPConnection + resp.readline() SSE (identical client for Cocoon,
vLLM stock, vLLM MTP, vLLM + DFlash2, and SGLang). Measures per task type
(code, structured_tool, prose, long_context), per mode (greedy T=0.0, seeded T=0.7
with top_p=0.95, top_k=20, seed=42), and per batch concurrency (B=1, B=8):
  - TTFT (p50, p95), TPOT (p50, mean), aggregate tok/s, wall time
  - Prometheus /metrics speculation counters (mean accepted length AL, per-position
    acceptance rates when exposed)
  - Optional context-length acceptance curve (2K, 8K, 32K, 128K) for S0.5.
"""

import argparse
import concurrent.futures as cf
import hashlib
import http.client
import json
import os
import re
import statistics
import time
import urllib.parse
from datetime import datetime, timezone


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def parse_url(url: str) -> tuple[str, int]:
    u = urllib.parse.urlparse(url)
    return u.hostname or "127.0.0.1", u.port or (443 if u.scheme == "https" else 80)


def fetch_metrics(host: str, port: int) -> dict:
    try:
        c = http.client.HTTPConnection(host, port, timeout=15)
        c.request("GET", "/metrics")
        r = c.getresponse()
        txt = r.read().decode("utf-8", "replace")
        c.close()
    except Exception:
        return {}
    out = {"accepted": 0.0, "drafts": 0.0, "draft_tokens": 0.0, "per_pos": {}}
    for line in txt.splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(
            r"^(vllm:spec_decode_num_accepted_tokens_per_pos)(?:_total)?\{([^}]*)\}\s+([0-9.eE+-]+)",
            line,
        )
        if m:
            lbls = m.group(2)
            val = float(m.group(3))
            pm = re.search(r'position="(\d+)"', lbls)
            if pm:
                pos = int(pm.group(1))
                out["per_pos"][pos] = out["per_pos"].get(pos, 0.0) + val
            continue
        m2 = re.match(
            r"^(vllm:spec_decode_num_(?:accepted_tokens|draft_tokens|drafts))(?:_total)?(?:\{[^}]*\})?\s+([0-9.eE+-]+)",
            line,
        )
        if m2:
            name = m2.group(1)
            val = float(m2.group(2))
            if name.endswith("accepted_tokens"):
                out["accepted"] += val
            elif name.endswith("draft_tokens"):
                out["draft_tokens"] += val
            elif name.endswith("drafts"):
                out["drafts"] += val
    return out


def diff_metrics(b: dict, a: dict) -> dict:
    if not b or not a:
        return {}
    acc = a.get("accepted", 0.0) - b.get("accepted", 0.0)
    drf = a.get("drafts", 0.0) - b.get("drafts", 0.0)
    dtok = a.get("draft_tokens", 0.0) - b.get("draft_tokens", 0.0)
    al = (1.0 + acc / drf) if drf > 0 else None
    per_pos = {}
    for pos, val_a in sorted(a.get("per_pos", {}).items()):
        d = val_a - b.get("per_pos", {}).get(pos, 0.0)
        per_pos[str(pos)] = {
            "accepted": round(d, 1),
            "rate": round(d / drf, 4) if drf > 0 else None,
        }
    return {
        "accepted_tokens": round(acc, 1),
        "drafts": round(drf, 1),
        "draft_tokens": round(dtok, 1),
        "mean_acceptance_len": round(al, 4) if al is not None else None,
        "per_pos": per_pos,
    }


def stream_one(
    host: str,
    port: int,
    model_id: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    ignore_eos: bool = False,
    timeout: int = 300,
) -> dict:
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature > 0.0:
        body["top_p"] = 0.95
        body["top_k"] = 20
        body["seed"] = seed
    if ignore_eos:
        body["ignore_eos"] = True
    payload = json.dumps(body).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", "replace")[:400]
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {err}")
    t_first = None
    chunks_with_text = 0
    usage = None
    cocoon_stats = None
    while True:
        line = resp.readline()
        if not line:
            break
        s = line.decode("utf-8", "replace").strip()
        if not s.startswith("data:"):
            continue
        data_s = s[5:].strip()
        if data_s == "[DONE]":
            break
        try:
            obj = json.loads(data_s)
        except Exception:
            continue
        if obj.get("usage"):
            usage = obj["usage"]
        if obj.get("cocoon_stats"):
            cocoon_stats = obj["cocoon_stats"]
        choices = obj.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            has_tok = bool(delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or delta.get("tool_calls"))
            if has_tok:
                if t_first is None:
                    t_first = time.perf_counter()
                chunks_with_text += 1
    t_end = time.perf_counter()
    conn.close()
    wall_ms = (t_end - t0) * 1000.0
    ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else wall_ms
    comp_toks = (usage.get("completion_tokens") if isinstance(usage, dict) else None) or chunks_with_text
    prompt_toks = (usage.get("prompt_tokens") if isinstance(usage, dict) else None) or 0
    dec_ms = max(0.0, wall_ms - ttft_ms)
    tpot_ms = (dec_ms / (comp_toks - 1)) if comp_toks > 1 else None
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": round(ttft_ms, 3),
        "wall_ms": round(wall_ms, 3),
        "decode_ms": round(dec_ms, 3),
        "tpot_ms": round(tpot_ms, 4) if tpot_ms is not None else None,
        "cocoon_stats": cocoon_stats,
    }


def pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 4)


def run_block(
    host: str,
    port: int,
    model_id: str,
    items: list[dict],
    batch_size: int,
    temperature: float,
    seed: int,
    max_tokens: int,
) -> dict:
    m_before = fetch_metrics(host, port)
    t_wall0 = time.perf_counter()
    recs = []
    if batch_size == 1:
        for idx, it in enumerate(items):
            r = stream_one(host, port, model_id, it["prompt"], max_tokens, temperature, seed)
            r["id"] = it["id"]
            recs.append(r)
            if (idx + 1) % 25 == 0 or (idx + 1) == len(items):
                print(
                    f"    progress {idx+1}/{len(items)} B=1 T={temperature} last_tok={r['completion_tokens']} tpot={r['tpot_ms']}ms ttft={r['ttft_ms']:.1f}ms",
                    flush=True,
                )
    else:
        for w0 in range(0, len(items), batch_size):
            wave = items[w0 : w0 + batch_size]
            with cf.ThreadPoolExecutor(max_workers=len(wave)) as ex:
                futs = [
                    (it["id"], ex.submit(stream_one, host, port, model_id, it["prompt"], max_tokens, temperature, seed))
                    for it in wave
                ]
                for iid, fut in futs:
                    r = fut.result()
                    r["id"] = iid
                    recs.append(r)
            if (w0 + len(wave)) % 40 == 0 or (w0 + len(wave)) >= len(items):
                print(f"    progress {min(w0+len(wave), len(items))}/{len(items)} B={batch_size} T={temperature}", flush=True)
    wall_s = time.perf_counter() - t_wall0
    m_after = fetch_metrics(host, port)
    spec = diff_metrics(m_before, m_after)

    tpots = [r["tpot_ms"] for r in recs if r["tpot_ms"] is not None]
    ttfts = [r["ttft_ms"] for r in recs]
    tot_comp = sum(r["completion_tokens"] for r in recs)
    tot_dec_ms = sum(r["decode_ms"] for r in recs)
    tot_dec_steps = sum(max(0, r["completion_tokens"] - 1) for r in recs)
    agg_tpot_ms = (tot_dec_ms / tot_dec_steps) if tot_dec_steps > 0 else None
    return {
        "n_prompts": len(recs),
        "batch_size": batch_size,
        "temperature": temperature,
        "seed": seed if temperature > 0.0 else None,
        "max_tokens": max_tokens,
        "wall_s": round(wall_s, 3),
        "total_completion_tokens": tot_comp,
        "wall_tok_s": round(tot_comp / wall_s, 2) if wall_s > 0 else 0.0,
        "ttft_p50_ms": pct(ttfts, 50),
        "ttft_p95_ms": pct(ttfts, 95),
        "tpot_p50_ms": pct(tpots, 50),
        "tpot_mean_ms": round(statistics.mean(tpots), 4) if tpots else None,
        "agg_tpot_ms": round(agg_tpot_ms, 4) if agg_tpot_ms is not None else None,
        "agg_decode_tok_s": round(1000.0 / agg_tpot_ms, 2) if agg_tpot_ms and agg_tpot_ms > 0 else None,
        "spec_metrics": spec,
        "records": recs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model-id", default="qwen4")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--drafter-label", required=True)
    ap.add_argument("--mix-file", required=True)
    ap.add_argument("--task-types", default="code,structured_tool,prose,long_context")
    ap.add_argument("--batch-sizes", default="1,8")
    ap.add_argument("--modes", default="greedy,seeded")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--n-per-type", type=int, default=200)
    ap.add_argument("--long-n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--context-curve-dir", default="")
    ap.add_argument("--context-curve-n", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    host, port = parse_url(args.base_url)
    # Warmup 2 short requests
    for _ in range(2):
        stream_one(host, port, args.model_id, "Say ok.", 16, 0.0, args.seed)

    by_type: dict[str, list[dict]] = {}
    with open(args.mix_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            it = json.loads(line)
            by_type.setdefault(it["task_type"], []).append(it)

    task_types = [x.strip() for x in args.task_types.split(",") if x.strip()]
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    modes = [x.strip() for x in args.modes.split(",") if x.strip()]

    results = {}
    for mode in modes:
        temp = 0.0 if mode == "greedy" else 0.7
        results[mode] = {}
        for bs in batch_sizes:
            bkey = f"B{bs}"
            results[mode][bkey] = {}
            for tt in task_types:
                lim = args.long_n if tt == "long_context" else args.n_per_type
                subset = by_type.get(tt, [])[:lim]
                print(f"[{args.engine}/{args.drafter_label}] mode={mode} {bkey} task={tt} n={len(subset)}", flush=True)
                res = run_block(host, port, args.model_id, subset, bs, temp, args.seed, args.max_tokens)
                results[mode][bkey][tt] = res
                sm = res["spec_metrics"]
                print(
                    f"  => tpot_p50={res['tpot_p50_ms']}ms agg_dec={res['agg_decode_tok_s']}tok/s wall={res['wall_s']}s AL={sm.get('mean_acceptance_len')} per_pos={sm.get('per_pos')}",
                    flush=True,
                )

    context_curve = {}
    if args.context_curve_dir:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file("/models/kvark-data/2.0/qwen4-35b-a3b/base-fp8/tokenizer-compat/tokenizer.json")
        f3_8k = os.path.join(args.context_curve_dir, "f3_real_docs_8192.jsonl")
        f3_32k = os.path.join(args.context_curve_dir, "f3_real_docs_32768.jsonl")
        f3_128k = os.path.join(args.context_curve_dir, "f3_real_docs_131072.jsonl")
        curve_specs = [
            ("2k", f3_8k, 2048),
            ("8k", f3_8k, 8192),
            ("32k", f3_32k, 32768),
            ("128k", f3_128k, 126000),
        ]
        for label, src_p, cut_n in curve_specs:
            if not os.path.exists(src_p):
                continue
            c_items = []
            with open(src_p, "r", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    if idx >= args.context_curve_n:
                        break
                    row = json.loads(line)
                    body = tok.decode(row["token_ids"][:cut_n], skip_special_tokens=True)
                    c_items.append({
                        "id": f"ctx_{label}_{idx}",
                        "prompt": f"Analyze the technical content below and summarize its architecture and invariants:\n\n{body}\n\nSummary:",
                    })
            print(f"[{args.engine}/{args.drafter_label}] context_curve={label} n={len(c_items)}", flush=True)
            context_curve[label] = run_block(host, port, args.model_id, c_items, 1, 0.0, args.seed, args.max_tokens)
            sm = context_curve[label]["spec_metrics"]
            print(f"  => ctx={label} tpot_p50={context_curve[label]['tpot_p50_ms']}ms AL={sm.get('mean_acceptance_len')}", flush=True)

    out_obj = {
        "schema": "cocoon-spec-s0-http/1",
        "utc_time": datetime.now(timezone.utc).isoformat(),
        "engine": args.engine,
        "drafter_label": args.drafter_label,
        "base_url": args.base_url,
        "mix_file": args.mix_file,
        "mix_sha256": sha256_file(args.mix_file),
        "results": results,
        "context_curve": context_curve,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[saved] {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
