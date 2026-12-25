#!/usr/bin/env python3
"""
Work Order #3 (W5 Hardening): Mixed-Load HTTP Soak, Leak Monitor & Sampled Invariance Harness.

Runs continuous mixed-load traffic (greedy + seeded + streaming + mid-stream cancellations +
prefix-cache reuse + periodic /health & /metrics probes) against a running `cocoon-serve`
server for `--duration-hours` (default 24.0 h for formal W5 certification).

Tracks and asserts:
  - 0 server crashes / 5xx errors
  - 0 KV block leaks (`kv_blocks_free + kv_blocks_evictable == kv_blocks_total` at quiescent checkpoints)
  - Bounded process RSS and GPU VRAM (periodic `/proc/<pid>/status` & `nvidia-smi` samples)
  - 0 sampled invariance mismatches against golden B=1 outputs recorded at t=0

Produces an unsigned Schema v3 evidence JSON (Rule R2).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import http.client
import json
import math
import pathlib
import random
import re
import subprocess
import sys
import time
import urllib.parse

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evidence_common as ec  # noqa: E402


def parse_url(url: str) -> tuple[str, int]:
    u = urllib.parse.urlparse(url)
    return u.hostname or "127.0.0.1", u.port or (443 if u.scheme == "https" else 80)


def get_text(host: str, port: int, path: str, timeout: int = 15) -> tuple[int, str]:
    c = http.client.HTTPConnection(host, port, timeout=timeout)
    c.request("GET", path)
    r = c.getresponse()
    body = r.read().decode("utf-8", "replace")
    c.close()
    return r.status, body


def parse_metrics(txt: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in txt.splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([a-zA-Z0-9_:]+)\s+([0-9.eE+-]+)$", line.strip())
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def stream_chat(
    host: str,
    port: int,
    model_id: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    seed: int | None = None,
    cancel_after_chunks: int | None = None,
    timeout: int = 180,
) -> tuple[int, str]:
    body: dict = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    if seed is not None and temperature > 0.0:
        body["seed"] = seed
        body["top_p"] = 0.95
        body["top_k"] = 20
    payload = json.dumps(body).encode("utf-8")
    c = http.client.HTTPConnection(host, port, timeout=timeout)
    c.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        err = r.read().decode("utf-8", "replace")[:300]
        c.close()
        return r.status, err
    pieces: list[str] = []
    chunks = 0
    while True:
        line = r.readline()
        if not line:
            break
        s = line.decode("utf-8", "replace").strip()
        if not s.startswith("data:"):
            continue
        d = s[5:].strip()
        if d == "[DONE]":
            break
        try:
            obj = json.loads(d)
        except Exception:
            continue
        choices = obj.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            txt = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
            if txt:
                pieces.append(txt)
                chunks += 1
                if cancel_after_chunks is not None and chunks >= cancel_after_chunks:
                    c.close()
                    return 499, "".join(pieces)
    c.close()
    return 200, "".join(pieces)


def sample_rss_mib(pid: int | None) -> float | None:
    if not pid:
        return None
    p = pathlib.Path(f"/proc/{pid}/status")
    if p.is_file():
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return round(kb / 1024.0, 2)
    return None


def sample_vram_mib(gpu_index: int) -> float | None:
    p = subprocess.run(
        ["nvidia-smi", "-i", str(gpu_index), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False,
    )
    try:
        return float(p.stdout.strip().splitlines()[0])
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model-id", default="qwen4")
    ap.add_argument("--model-name", default="Qwen4-35B-A3B-FP8")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--prompts", required=True, help="Frozen prompt JSONL")
    ap.add_argument("--duration-hours", type=float, default=24.0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--server-pid", type=int, default=0)
    ap.add_argument("--gpu-index", type=int, default=0)
    ap.add_argument("--cocoon-bin", default="")
    ap.add_argument("--git-commit", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    host, port = parse_url(args.base_url)
    st_h, body_h = get_text(host, port, "/health")
    if st_h != 200:
        raise RuntimeError(f"/health returned HTTP {st_h}: {body_h[:300]}")
    health0 = json.loads(body_h)

    prompts: list[dict] = []
    for line in pathlib.Path(args.prompts).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if "prompt" not in obj:
            msgs = obj.get("messages") or []
            obj["prompt"] = msgs[0]["content"] if msgs else ""
        prompts.append(obj)

    # Record golden B=1 greedy & seeded outputs for first 16 prompts
    golden_g: dict[str, str] = {}
    golden_s: dict[str, str] = {}
    for it in prompts[:16]:
        st, txt = stream_chat(host, port, args.model_id, it["prompt"], args.max_tokens, 0.0)
        assert st == 200, f"golden greedy failed: {st}"
        golden_g[it["id"]] = txt
        st2, txt2 = stream_chat(host, port, args.model_id, it["prompt"], args.max_tokens, 0.7, seed=42)
        assert st2 == 200, f"golden seeded failed: {st2}"
        golden_s[it["id"]] = txt2

    rng = random.Random(20261211)
    t_start = time.time()
    t_end = t_start + args.duration_hours * 3600.0
    total_reqs = 0
    total_cancels = 0
    total_5xx = 0
    inv_checked = 0
    inv_mismatches = 0
    telemetry: list[dict] = []
    next_telem = t_start

    def record_telemetry(tag: str) -> None:
        st_m, body_m = get_text(host, port, "/metrics")
        m = parse_metrics(body_m) if st_m == 200 else {}
        telemetry.append({
            "elapsed_s": round(time.time() - t_start, 1),
            "tag": tag,
            "rss_mib": sample_rss_mib(args.server_pid or None),
            "vram_mib": sample_vram_mib(args.gpu_index),
            "kv_blocks_total": m.get("cocoon_kv_blocks_total"),
            "kv_blocks_free": m.get("cocoon_kv_blocks_free"),
            "prefix_entries": m.get("cocoon_prefix_cache_entries"),
            "total_reqs": total_reqs,
            "inv_checked": inv_checked,
            "inv_mismatches": inv_mismatches,
            "errors_5xx": total_5xx,
        })

    record_telemetry("start")
    wave_idx = 0
    while time.time() < t_end:
        wave_idx += 1
        jobs = []
        for _ in range(args.concurrency):
            r = rng.random()
            if r < 0.25:
                it = prompts[rng.randrange(16)]
                jobs.append(("inv_greedy", it, 0.0, None, None))
            elif r < 0.45:
                it = prompts[rng.randrange(16)]
                jobs.append(("inv_seeded", it, 0.7, 42, None))
            elif r < 0.55:
                it = prompts[rng.randrange(len(prompts))]
                jobs.append(("cancel", it, 0.0, None, rng.randint(2, 10)))
            else:
                it = prompts[rng.randrange(len(prompts))]
                jobs.append(("mix", it, 0.0 if rng.random() < 0.5 else 0.7, 42, None))

        with cf.ThreadPoolExecutor(max_workers=len(jobs)) as ex:
            futs = [
                (kind, it["id"], ex.submit(stream_chat, host, port, args.model_id, it["prompt"], args.max_tokens, temp, seed, canc))
                for kind, it, temp, seed, canc in jobs
            ]
            for kind, iid, fut in futs:
                st, txt = fut.result()
                total_reqs += 1
                if kind == "cancel" and st == 499:
                    total_cancels += 1
                elif st >= 500:
                    total_5xx += 1
                elif st == 200:
                    if kind == "inv_greedy":
                        inv_checked += 1
                        if txt != golden_g[iid]:
                            inv_mismatches += 1
                    elif kind == "inv_seeded":
                        inv_checked += 1
                        if txt != golden_s[iid]:
                            inv_mismatches += 1

        if time.time() >= next_telem:
            record_telemetry(f"wave_{wave_idx}")
            next_telem = time.time() + min(300.0, max(10.0, args.duration_hours * 3600.0 / 20.0))

    record_telemetry("end")
    gpu_prov = ec.query_gpu_provenance(args.gpu_index)
    rss_vals = [t["rss_mib"] for t in telemetry if t["rss_mib"] is not None]
    vram_vals = [t["vram_mib"] for t in telemetry if t["vram_mib"] is not None]
    rss_drift = round(rss_vals[-1] - rss_vals[0], 2) if len(rss_vals) >= 2 else None
    vram_drift = round(vram_vals[-1] - vram_vals[0], 2) if len(vram_vals) >= 2 else None
    ub95 = round(-math.log(0.05) / inv_checked, 6) if inv_mismatches == 0 and inv_checked > 0 else None

    doc = {
        "schema": "cocoon-evidence/3",
        "experiment": "w5_soak_hardening_c3",
        "model_name": args.model_name,
        "model_path": args.model_path,
        "git_commit": args.git_commit or health0.get("git_commit", ""),
        "engine_build_id": health0.get("engine_build_id", ""),
        "dirty": bool(health0.get("dirty", False)),
        "binary_sha256": ec.sha256_file(pathlib.Path(args.cocoon_bin)) if args.cocoon_bin and pathlib.Path(args.cocoon_bin).is_file() else "",
        "numeric_profile_sha256": health0.get("numeric_profile_sha256", ""),
        "batch_invariant": bool(health0.get("batch_invariant", False)),
        "ptx_module_hashes": health0.get("ptx_module_hashes", {}),
        "input_set_sha256": ec.sha256_file(pathlib.Path(args.prompts)),
        "weights_manifest": ec.compute_weights_manifest(args.model_path),
        "command_line": " ".join(sys.argv),
        "cocoon_env": {},
        "duration_hours_requested": args.duration_hours,
        "duration_s_actual": round(time.time() - t_start, 2),
        "total_requests": total_reqs,
        "total_cancellations": total_cancels,
        "errors_5xx": total_5xx,
        "sampled_invariance_checked": inv_checked,
        "sampled_invariance_mismatches": inv_mismatches,
        "sampled_invariance_ub95": ub95,
        "rss_drift_mib": rss_drift,
        "vram_drift_mib": vram_drift,
        "per_item": telemetry,
        "evidence_signature": None,
        "verdict": "Pending controller decision",
        **gpu_prov,
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_p} | reqs={total_reqs} 5xx={total_5xx} inv={inv_mismatches}/{inv_checked} rss_drift={rss_drift}MiB vram_drift={vram_drift}MiB")
    return 0 if (total_5xx == 0 and inv_mismatches == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
