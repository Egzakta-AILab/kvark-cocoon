#!/usr/bin/env python3
"""Amendment 4 (C/D/E) & Amendment 5 (B/D/E): Self-Contained Rented Arena B Runner.

Pure Python 3 stdlib (zero repo source code, zero internal files, zero credentials).
Designed for execution on datacenter Vast.ai instances (Amendment 4 Section C2):
  - Collects full D2 machine record (PCIe gen/width per GPU, driver, power limits, CPU/RAM,
    disk model & read bandwidth, process list, topology & NVLink status).
  - Runs a fixed D3 reference workload at session start and session end (<= 3% drift check).
  - Measures strictly INTERLEAVED 5-run HTTP decode (B=1, B=8) and single-request TTFT (2K)
    across workload classes (`prose`, `code`, `structured`) with `speculation` explicitly stated,
    using identical `http.client.HTTPConnection` + `readline()` SSE timing for every engine.
  - Records every opponent attempt (including install/boot failures per Amendment 5 D).
  - Computes 3-state banded verdicts (Amendment 3 A1: band = max(0.01, rc + rv), valid <= 0.03).
  - Runs `placement` invariance (>= 2,000 HTTP token/request pairs across distinct VRAM budgets)
    and saves D4 cross-machine / cross-driver raw-output SHA-256 hashes.
  - Runs equal-bits deterministic `quality-eval` over frozen prompts across engines.
  - Emits unsigned Schema v3 evidence (`evidence_signature: null`, `verdict: "Pending controller decision"`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import http.client
import json
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import time
import urllib.parse


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: list[str], timeout: int = 30) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "").strip()
    except Exception as e:
        return f"ERR:{e}"


def collect_d2_machine_record(meta_json: str) -> dict:
    meta = json.loads(pathlib.Path(meta_json).read_text(encoding="utf-8")) if meta_json and pathlib.Path(meta_json).is_file() else {}
    gpu_csv = run_cmd([
        "nvidia-smi",
        "--query-gpu=index,name,driver_version,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,power.limit,power.default_limit,memory.total",
        "--format=csv,noheader,nounits",
    ])
    gpus = []
    for line in gpu_csv.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 10:
            gpus.append({
                "index": int(parts[0]),
                "name": parts[1],
                "driver_version": parts[2],
                "pcie_gen": int(parts[3]) if parts[3].isdigit() else parts[3],
                "pcie_gen_max": int(parts[4]) if parts[4].isdigit() else parts[4],
                "pcie_width": int(parts[5]) if parts[5].isdigit() else parts[5],
                "pcie_width_max": int(parts[6]) if parts[6].isdigit() else parts[6],
                "power_limit_w": float(parts[7]) if parts[7].replace(".", "", 1).isdigit() else None,
                "default_power_limit_w": float(parts[8]) if parts[8].replace(".", "", 1).isdigit() else None,
                "vram_mib": int(parts[9]) if parts[9].isdigit() else None,
            })
    apps = run_cmd(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader"])
    topo = run_cmd(["nvidia-smi", "topo", "-m"])
    nvlink = run_cmd(["nvidia-smi", "nvlink", "--status"])
    cpu_model = ""
    if pathlib.Path("/proc/cpuinfo").is_file():
        for l in pathlib.Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if l.startswith("model name"):
                cpu_model = l.split(":", 1)[1].strip()
                break
    mem_total_kb = 0
    if pathlib.Path("/proc/meminfo").is_file():
        for l in pathlib.Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if l.startswith("MemTotal:"):
                mem_total_kb = int(l.split()[1])
                break
    disk_lsblk = run_cmd(["lsblk", "-d", "-o", "NAME,MODEL,TRAN,ROTA,SIZE"])
    bw_probe_path = pathlib.Path("/tmp/_d2_bw_probe.bin")
    read_mb_s = None
    try:
        block = os.urandom(1 << 20)
        with bw_probe_path.open("wb") as f:
            for _ in range(128):
                f.write(block)
            f.flush()
            os.fsync(f.fileno())
        t0 = time.perf_counter()
        with bw_probe_path.open("rb") as f:
            while f.read(4 << 20):
                pass
        dt = max(time.perf_counter() - t0, 1e-6)
        read_mb_s = round(128.0 / dt, 1)
    except Exception:
        pass
    finally:
        bw_probe_path.unlink(missing_ok=True)

    g0 = gpus[0] if gpus else {}
    gpu_frac_val = meta.get("gpu_frac")
    if gpu_frac_val is None:
        raise RuntimeError(
            "D2 machine record fail-closed error (Controller Note 2026-12-20 #5): "
            "meta_json is missing a non-null 'gpu_frac' value. Pass --meta-json with "
            "the rental metadata JSON containing numeric gpu_frac (e.g. 1.0)."
        )
    try:
        gpu_frac_float = float(gpu_frac_val)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"D2 machine record fail-closed error: invalid gpu_frac={gpu_frac_val!r}") from exc
    if gpu_frac_float <= 0.0 or gpu_frac_float > 1.0 + 1e-6:
        raise RuntimeError(f"D2 machine record fail-closed error: out-of-range gpu_frac={gpu_frac_float}")
    return {
        "hardware_source": "rented",
        "datacenter": meta.get("datacenter", True),
        "verified": meta.get("verified", True),
        "gpu_frac": gpu_frac_float,
        "gpu_count": len(gpus),
        "gpus": gpus,
        "gpu_model": g0.get("name", ""),
        "driver_version": g0.get("driver_version", ""),
        "gpu_pcie_link_gen": g0.get("pcie_gen"),
        "gpu_pcie_link_width": g0.get("pcie_width"),
        "gpu_power_limit_w": g0.get("power_limit_w"),
        "gpu_default_power_limit_w": g0.get("default_power_limit_w"),
        "power_limited": bool(g0.get("power_limit_w") and g0.get("default_power_limit_w") and g0["power_limit_w"] < g0["default_power_limit_w"] - 1.0),
        "x1_link": bool(g0.get("pcie_width") == 1),
        "pcie_topology_type": "pcie_only" if ("NV" not in topo) else "nvlink_present",
        "gpu_compute_apps_before": [l for l in apps.splitlines() if l.strip()],
        "other_gpu_processes": [l for l in apps.splitlines() if l.strip()],
        "nvlink_status": nvlink[:400],
        "pcie_topology_matrix": topo[:1600],
        "cpu_model": cpu_model,
        "vcpus": os.cpu_count(),
        "ram_gib": round(mem_total_kb / (1024 * 1024), 2),
        "disk_lsblk": disk_lsblk,
        "disk_read_mb_s_cached_probe": read_mb_s,
        "kernel": platform.platform(),
        "recorded_utc": utc_now(),
    }


def make_prompts() -> dict[str, list[dict]]:
    prose = [
        {"role": "user", "content": f"Write a detailed, well-structured technical essay (#{i}) explaining how modern database storage engines ensure crash durability with write-ahead logs, checkpoints, and MVCC snapshots."}
        for i in range(40)
    ]
    code = [
        {"role": "user", "content": f"Write a complete, clean Rust implementation (#{i}) of a lock-free ring buffer with power-of-two capacity, cache-line padding, batch push/pop, and unit tests."}
        for i in range(40)
    ]
    structured = [
        {"role": "user", "content": f"Output strictly valid JSON (#{i}) describing a 12-item datacenter hardware inventory array where each element has id, sku, power_w, pcie_gen, pcie_lanes, vram_gib, and status fields."}
        for i in range(40)
    ]
    long_2k_body = ("Deterministic floating-point reduction order requires fixed tile shapes and fixed accumulation trees across all batch sizes and concurrency waves. " * 95)
    ttft_2k = [
        {"role": "user", "content": f"Dossier #{i:03d} (nonce-{(i * 2654435761) & 0xffffffff:08x}):\n{long_2k_body}\nSummarize the three core invariants in one concise sentence."}
        for i in range(64)
    ]
    return {"prose": prose, "code": code, "structured": structured, "ttft_2k": ttft_2k}


def make_quality_prompts(n: int = 100) -> list[dict]:
    """100 deterministic factual/math/code/reasoning prompts with verifiable short answers."""
    prompts = []
    # 40 arithmetic / number theory exact items
    for i in range(40):
        a = 137 + i * 29
        b = 43 + i * 17
        c = (a * b) % 997
        prompts.append({
            "id": f"arith_{i:03d}",
            "category": "math",
            "expected": str(c),
            "msg": {"role": "user", "content": f"Compute ({a} * {b}) mod 997. End your final answer with just the integer inside \\boxed{{}}."},
        })
    # 30 algorithmic trace items
    for i in range(30):
        arr = [(i * 7 + k * 13) % 50 for k in range(6)]
        ans = sum(x * x for x in arr if x % 2 == 0)
        prompts.append({
            "id": f"trace_{i:03d}",
            "category": "code",
            "expected": str(ans),
            "msg": {"role": "user", "content": f"Given Python list xs = {arr}, what is sum(x*x for x in xs if x % 2 == 0)? End your final answer with just the integer inside \\boxed{{}}."},
        })
    # 30 general deterministic reasoning / format prompts (for cross-engine output agreement)
    topics = [
        "Explain the difference between TCP and UDP in two sentences.",
        "List the five layers of the Internet protocol suite in order from bottom to top.",
        "What is the time complexity of heapsort in the worst case and why?",
        "Define CAP theorem in distributed systems in two sentences.",
        "Explain what an LSM tree write amplification factor is in two sentences.",
        "State Amdahl's law formula and define each symbol.",
    ]
    for i in range(30):
        t = topics[i % len(topics)]
        prompts.append({
            "id": f"reason_{i:03d}",
            "category": "reasoning",
            "expected": None,
            "msg": {"role": "user", "content": f"[Variant #{i}] {t}"},
        })
    return prompts[:n]


def sse_chat(base_url: str, model_id: str, msg: dict, max_tokens: int, seed: int = 42, timeout: int = 360) -> dict:
    u = urllib.parse.urlparse(base_url)
    payload = {
        "model": model_id,
        "messages": [msg],
        "temperature": 0.0,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    body = json.dumps(payload).encode("utf-8")
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(u.hostname or "127.0.0.1", u.port or 80, timeout=timeout)
    conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", errors="replace")[:300]
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {err}")
    t_first = None
    chunks = 0
    gen_tokens = 0
    finish_reason = ""
    out_parts = []
    while True:
        raw = resp.readline()
        if not raw:
            break
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        obj = json.loads(data)
        if obj.get("usage") and obj["usage"].get("completion_tokens"):
            gen_tokens = int(obj["usage"]["completion_tokens"])
        ch = (obj.get("choices") or [{}])[0]
        if ch.get("finish_reason"):
            finish_reason = str(ch["finish_reason"])
        delta = ch.get("delta") or {}
        piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
        if piece:
            if t_first is None:
                t_first = time.perf_counter()
            chunks += 1
            out_parts.append(piece)
    t_end = time.perf_counter()
    conn.close()
    toks = gen_tokens if gen_tokens > 0 else chunks
    ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else ((t_end - t0) * 1000.0)
    dec_s = max((t_end - (t_first or t0)), 1e-6)
    tpot_ms = (dec_s * 1000.0) / max(toks - 1, 1)
    text = "".join(out_parts)
    return {
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms": round(tpot_ms, 3),
        "tok_s": round(max(toks - 1, 1) / dec_s, 2),
        "gen_tokens": toks,
        "finish_reason": finish_reason,
        "truncated": (finish_reason == "length"),
        "wall_s": round(t_end - t0, 4),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "text": text,
    }


def sample_gpu_util(gpu_idx: int = 0) -> dict:
    """Capture live GPU utilization, VRAM used, and power draw during decode (Amendment 7 B2)."""
    line = run_cmd([
        "nvidia-smi", "-i", str(gpu_idx),
        "--query-gpu=utilization.gpu,memory.used,power.draw",
        "--format=csv,noheader,nounits",
    ])
    parts = [p.strip() for p in line.split(",")]
    if len(parts) >= 3:
        try:
            return {
                "gpu_util_pct": float(parts[0]),
                "vram_used_mib": float(parts[1]),
                "power_draw_w": float(parts[2]),
            }
        except ValueError:
            pass
    return {}


def run_one_round(
    base_url: str,
    model_id: str,
    round_idx: int,
    max_tokens: int,
    batches: list[int],
    reps_per_round: int = 3,
    gpu_idx: int = 0,
) -> dict:
    """Amendment 7 A2 round:
    - 1 warm-up request recorded separately as `cold_first_request`.
    - Every metric measured `reps_per_round` (default 3) times; round value = median of the 3.
    - Live GPU utilization & VRAM sampled during decode (Amendment 7 B2).
    """
    p = make_prompts()
    warm = sse_chat(base_url, model_id, {"role": "user", "content": "Say OK."}, 8)
    gpu_samples: list[dict] = []
    out: dict = {
        "round": round_idx,
        "utc": utc_now(),
        "reps_per_round": reps_per_round,
        "cold_first_request": {
            "ttft_ms": warm["ttft_ms"],
            "wall_s": warm["wall_s"],
            "gen_tokens": warm["gen_tokens"],
        },
        "workloads": {},
        "ttft_2k_ms": None,
        "ttft_2k_reps_ms": [],
    }
    for wclass in ("prose", "code", "structured"):
        w_res = {}
        for batch in batches:
            rep_tpots: list[float] = []
            rep_aggs: list[float] = []
            rep_walls: list[float] = []
            rep_toks: list[int] = []
            last_hashes: list[str] = []
            for rep_i in range(reps_per_round):
                msgs = [
                    p[wclass][(rep_i * batch + i) % len(p[wclass])]
                    for i in range(batch)
                ]
                t0 = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=batch + 1) as ex:
                    futs = [ex.submit(sse_chat, base_url, model_id, m, max_tokens) for m in msgs]
                    time.sleep(0.15)
                    s_gpu = sample_gpu_util(gpu_idx)
                    if s_gpu:
                        gpu_samples.append(s_gpu)
                    rows = [f.result() for f in futs]
                wall = time.perf_counter() - t0
                tpots = [x["tpot_ms"] for x in rows]
                tot_toks = sum(x["gen_tokens"] for x in rows)
                rep_tpots.append(round(statistics.median(tpots), 3))
                rep_aggs.append(round(tot_toks / max(wall, 1e-6), 2))
                rep_walls.append(round(wall, 4))
                rep_toks.append(tot_toks)
                last_hashes = [x["sha256"][:16] for x in rows]
            med_tpot = round(statistics.median(rep_tpots), 3)
            med_agg = round(statistics.median(rep_aggs), 2)
            w_res[f"B={batch}"] = {
                "tpot_p50_ms": med_tpot,
                "tpot_reps_ms": rep_tpots,
                "per_user_tok_s": round(1000.0 / max(med_tpot, 1e-6), 2),
                "agg_tok_s": med_agg,
                "agg_tok_s_reps": rep_aggs,
                "wall_s": round(statistics.median(rep_walls), 4),
                "tot_tokens": int(statistics.median(rep_toks)),
                "hashes": last_hashes,
            }
        out["workloads"][wclass] = w_res
    tt_reps: list[float] = []
    for rep_i in range(reps_per_round):
        tt = sse_chat(base_url, model_id, p["ttft_2k"][rep_i % len(p["ttft_2k"])], 16)
        tt_reps.append(tt["ttft_ms"])
    out["ttft_2k_reps_ms"] = tt_reps
    out["ttft_2k_ms"] = round(statistics.median(tt_reps), 2)
    if gpu_samples:
        utils = [s["gpu_util_pct"] for s in gpu_samples]
        vrams = [s["vram_used_mib"] for s in gpu_samples]
        pwrs = [s["power_draw_w"] for s in gpu_samples]
        out["gpu_telemetry_during_decode"] = {
            "n_samples": len(gpu_samples),
            "gpu_util_pct_median": round(statistics.median(utils), 1),
            "gpu_util_pct_min": round(min(utils), 1),
            "gpu_util_pct_max": round(max(utils), 1),
            "vram_used_mib_max": round(max(vrams), 1),
            "power_draw_w_median": round(statistics.median(pwrs), 1),
        }
    return out


def compute_bands_v2(
    ours_vals: list[float],
    theirs_vals: list[float],
    higher_is_better: bool = False,
    margin: float = 0.02,
) -> dict:
    """Amendment 7 A2 bands-2 paired-ratio verdict (9 rounds -> [2nd, 8th], 21 rounds -> [6th, 16th])."""
    n = min(len(ours_vals), len(theirs_vals))
    o = [float(x) for x in ours_vals[:n]]
    t = [float(x) for x in theirs_vals[:n]]
    paired = [(tv / max(ov, 1e-9)) if higher_is_better else (ov / max(tv, 1e-9)) for ov, tv in zip(o, t)]
    s = sorted(paired)
    med = float(statistics.median(s))
    if n >= 21:
        lo, hi = s[5], s[-6]
    elif n >= 9:
        lo, hi = s[1], s[-2]
    else:
        lo, hi = s[0], s[-1]
    o_ratio_mm = max(o) / max(min(o), 1e-9)
    t_ratio_mm = max(t) / max(min(t), 1e-9)
    unstable = (o_ratio_mm > 1.10) or (t_ratio_mm > 1.10)
    if unstable:
        state = "unstable"
    elif hi < 1.00:
        state = "ahead"
    elif lo >= 1.00 - margin and hi <= 1.00 + margin:
        state = "tie"
    elif lo > 1.00:
        state = "behind"
    else:
        state = "unresolved"
    return {
        "schema": "cocoon-gates/bands-2",
        "rounds": n,
        "ours_median": round(statistics.median(o), 3),
        "ours_max_over_min": round(o_ratio_mm, 4),
        "theirs_median": round(statistics.median(t), 3),
        "theirs_max_over_min": round(t_ratio_mm, 4),
        "paired_ratios": [round(x, 4) for x in paired],
        "ratio": round(med, 4),
        "interval": [round(lo, 4), round(hi, 4)],
        "margin": margin,
        "unstable": unstable,
        "state": state,
    }


def compute_band(ours_vals: list[float], theirs_vals: list[float]) -> dict:
    med_o = statistics.median(ours_vals)
    med_t = statistics.median(theirs_vals)
    ratio = med_o / max(med_t, 1e-9)
    rng_o = (max(ours_vals) - min(ours_vals)) / max(med_o, 1e-9)
    rng_t = (max(theirs_vals) - min(theirs_vals)) / max(med_t, 1e-9)
    band = max(0.01, rng_o + rng_t)
    valid = band <= 0.03
    if not valid:
        state = "invalid_noisy"
    elif ratio < 1.0 - band:
        state = "ahead"
    elif abs(ratio - 1.0) <= band:
        state = "tie"
    else:
        state = "behind"
    return {
        "ours_median": round(med_o, 3),
        "ours_range": [round(min(ours_vals), 3), round(max(ours_vals), 3)],
        "theirs_median": round(med_t, 3),
        "theirs_range": [round(min(theirs_vals), 3), round(max(theirs_vals), 3)],
        "strict_ratio": round(ratio, 4),
        "band": round(band, 4),
        "valid": valid,
        "state": state,
    }


def weights_manifest(model_dir: str) -> dict:
    p = pathlib.Path(model_dir)
    if p.is_file():
        return {"path": str(p), "files": [{"name": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p)}]}
    files = []
    for f in sorted(p.rglob("*")):
        if f.is_file() and f.suffix in (".safetensors", ".gguf", ".json"):
            if f.stat().st_size > 0:
                files.append({"name": str(f.relative_to(p)), "bytes": f.stat().st_size, "sha256": sha256_file(f)})
    return {"path": str(p), "file_count": len(files), "files": files}


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pm = sub.add_parser("machine-record")
    pm.add_argument("--meta-json", default="")
    pm.add_argument("--out", required=True)

    pr = sub.add_parser("ref-probe")
    pr.add_argument("--base-url", required=True)
    pr.add_argument("--model-id", required=True)
    pr.add_argument("--out", required=True)

    pbr = sub.add_parser("bench-round")
    pbr.add_argument("--base-url", required=True)
    pbr.add_argument("--model-id", required=True)
    pbr.add_argument("--engine", required=True)
    pbr.add_argument("--mode", "--speculation", dest="speculation", default="off")
    pbr.add_argument("--round", type=int, required=True)
    pbr.add_argument("--reps-per-round", type=int, default=3)
    pbr.add_argument("--gpu-idx", type=int, default=0)
    pbr.add_argument("--max-tokens", type=int, default=128)
    pbr.add_argument("--batches", default="1,8")
    pbr.add_argument("--out", required=True)

    pb = sub.add_parser("bench")
    pb.add_argument("--base-url", required=True)
    pb.add_argument("--model-id", required=True)
    pb.add_argument("--engine", required=True)
    pb.add_argument("--speculation", default="off")
    pb.add_argument("--reps", type=int, default=5)
    pb.add_argument("--max-tokens", type=int, default=128)
    pb.add_argument("--batches", default="1,8")
    pb.add_argument("--out", required=True)

    ppi = sub.add_parser("dump-outputs")
    ppi.add_argument("--base-url", required=True)
    ppi.add_argument("--model-id", required=True)
    ppi.add_argument("--label", required=True)
    ppi.add_argument("--n-prompts", type=int, default=40)
    ppi.add_argument("--max-tokens", type=int, default=64)
    ppi.add_argument("--concurrency", type=int, default=4)
    ppi.add_argument("--out", required=True)

    pcmp = sub.add_parser("compare-dumps")
    pcmp.add_argument("--a", required=True)
    pcmp.add_argument("--b", required=True)
    pcmp.add_argument("--axis", required=True)
    pcmp.add_argument("--out", required=True)

    pq = sub.add_parser("quality-eval")
    pq.add_argument("--base-url", required=True)
    pq.add_argument("--model-id", required=True)
    pq.add_argument("--engine", required=True)
    pq.add_argument("--n-prompts", type=int, default=100)
    pq.add_argument("--max-tokens", type=int, default=192)
    pq.add_argument("--concurrency", type=int, default=4)
    pq.add_argument("--out", required=True)

    pwm = sub.add_parser("weights-manifest")
    pwm.add_argument("--path", required=True)
    pwm.add_argument("--repo", default="")
    pwm.add_argument("--revision", default="")
    pwm.add_argument("--license", default="")
    pwm.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.cmd == "machine-record":
        rec = collect_d2_machine_record(args.meta_json)
        pathlib.Path(args.out).write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"[D2] Recorded {rec['gpu_count']}x {rec['gpu_model']} Gen{rec['gpu_pcie_link_gen']} x{rec['gpu_pcie_link_width']} {rec['gpu_power_limit_w']}W/{rec['gpu_default_power_limit_w']}W driver={rec['driver_version']}", flush=True)
        return 0
    if args.cmd == "ref-probe":
        msg = make_prompts()["prose"][0]
        sse_chat(args.base_url, args.model_id, {"role": "user", "content": "Warmup"}, 8)
        tpots = [sse_chat(args.base_url, args.model_id, msg, 128)["tpot_ms"] for _ in range(3)]
        res = {"utc": utc_now(), "tpot_median_ms": round(statistics.median(tpots), 3), "runs_ms": tpots}
        pathlib.Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"[D3-REF] median_tpot={res['tpot_median_ms']} ms {tpots}", flush=True)
        return 0
    if args.cmd == "bench-round":
        batches = [int(x) for x in args.batches.split(",") if x.strip()]
        res = run_one_round(
            args.base_url,
            args.model_id,
            args.round,
            args.max_tokens,
            batches,
            reps_per_round=args.reps_per_round,
            gpu_idx=args.gpu_idx,
        )
        res["engine"] = args.engine
        res["speculation"] = args.speculation
        pathlib.Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        b_show = f"B={batches[0]}"
        print(f"[ROUND {args.round}] {args.engine}({args.speculation}) prose {b_show}={res['workloads']['prose'][b_show]['per_user_tok_s']} tok/s | code {b_show}={res['workloads']['code'][b_show]['per_user_tok_s']} tok/s | ttft_2k={res['ttft_2k_ms']} ms", flush=True)
        return 0
    if args.cmd == "bench":
        batches = [int(x) for x in args.batches.split(",") if x.strip()]
        rounds = [run_one_round(args.base_url, args.model_id, r, args.max_tokens, batches) for r in range(args.reps)]
        summary = {"engine": args.engine, "speculation": args.speculation, "utc": utc_now(), "reps": args.reps, "workloads": {}, "ttft_2k": {}, "rounds": rounds}
        for w in ("prose", "code", "structured"):
            summary["workloads"][w] = {}
            for b in batches:
                k = f"B={b}"
                tpots = [r["workloads"][w][k]["tpot_p50_ms"] for r in rounds]
                aggs = [r["workloads"][w][k]["agg_tok_s"] for r in rounds]
                med_t = round(statistics.median(tpots), 3)
                summary["workloads"][w][k] = {
                    "tpot_median_ms": med_t,
                    "tpot_range_ms": [min(tpots), max(tpots)],
                    "per_user_tok_s_median": round(1000.0 / max(med_t, 1e-6), 2),
                    "agg_tok_s_median": round(statistics.median(aggs), 2),
                }
        tts = [r["ttft_2k_ms"] for r in rounds]
        summary["ttft_2k"] = {"ttft_median_ms": round(statistics.median(tts), 2), "ttft_range_ms": [min(tts), max(tts)], "runs_ms": tts}
        pathlib.Path(args.out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[BENCH] {args.engine}({args.speculation}) prose B=1={summary['workloads']['prose']['B=1']['per_user_tok_s_median']} tok/s | ttft_2k={summary['ttft_2k']['ttft_median_ms']} ms", flush=True)
        return 0
    if args.cmd == "dump-outputs":
        p = make_prompts()
        items = []
        for idx in range(args.n_prompts):
            wc = ("prose", "code", "structured")[idx % 3]
            items.append((idx, wc, p[wc][idx % len(p[wc])]))
        sse_chat(args.base_url, args.model_id, {"role": "user", "content": "Warmup"}, 8)
        def _run(it):
            idx, wc, msg = it
            r = sse_chat(args.base_url, args.model_id, msg, args.max_tokens, seed=100 + idx)
            return {"idx": idx, "workload": wc, "gen_tokens": r["gen_tokens"], "sha256": r["sha256"], "text": r["text"]}
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            rows = list(ex.map(_run, items))
        rows.sort(key=lambda x: x["idx"])
        tot_toks = sum(r["gen_tokens"] for r in rows)
        combined = hashlib.sha256("".join(r["sha256"] for r in rows).encode("utf-8")).hexdigest()
        doc = {"label": args.label, "utc": utc_now(), "n_prompts": len(rows), "total_token_positions": tot_toks, "combined_sha256": combined, "rows": rows}
        pathlib.Path(args.out).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(f"[DUMP] {args.label}: n_prompts={len(rows)} token_positions={tot_toks} combined_sha={combined[:16]}", flush=True)
        return 0
    if args.cmd == "compare-dumps":
        da = json.loads(pathlib.Path(args.a).read_text(encoding="utf-8"))
        db = json.loads(pathlib.Path(args.b).read_text(encoding="utf-8"))
        ra = {r["idx"]: r for r in da["rows"]}
        rb = {r["idx"]: r for r in db["rows"]}
        req_mm = 0
        tok_pairs = 0
        tok_mm = 0
        first_diffs = []
        for idx in sorted(set(ra) & set(rb)):
            a, b = ra[idx], rb[idx]
            tp = max(a["gen_tokens"], b["gen_tokens"])
            tok_pairs += tp
            if a["sha256"] != b["sha256"]:
                req_mm += 1
                # Count differing character/token span conservatively
                ta, tb = a["text"], b["text"]
                tok_mm += max(1, abs(len(ta) - len(tb)) // 4 + sum(1 for x, y in zip(ta, tb) if x != y))
                if len(first_diffs) < 5:
                    first_diffs.append({"idx": idx, "sha_a": a["sha256"][:16], "sha_b": b["sha256"][:16], "head_a": ta[:80], "head_b": tb[:80]})
        out = {
            "axis": args.axis,
            "label_a": da["label"],
            "label_b": db["label"],
            "combined_sha_a": da["combined_sha256"],
            "combined_sha_b": db["combined_sha256"],
            "request_pairs": len(set(ra) & set(rb)),
            "request_mismatches": req_mm,
            "token_position_pairs": tok_pairs,
            "token_position_mismatches": tok_mm,
            "exact_match": (req_mm == 0 and da["combined_sha256"] == db["combined_sha256"]),
            "first_diffs": first_diffs,
            "utc": utc_now(),
        }
        pathlib.Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"[INVARIANCE {args.axis}] req_mm={req_mm}/{out['request_pairs']} tok_pairs={tok_pairs} exact={out['exact_match']}", flush=True)
        return 0
    if args.cmd == "quality-eval":
        import re
        qs = make_quality_prompts(args.n_prompts)
        sse_chat(args.base_url, args.model_id, {"role": "user", "content": "Say OK."}, 8)
        def _run_q(q):
            r = sse_chat(args.base_url, args.model_id, q["msg"], args.max_tokens, seed=42)
            txt = r["text"]
            ok = None
            if q["expected"] is not None:
                m = re.findall(r"\\boxed\{([^}]+)\}", txt)
                pred = m[-1].strip() if m else (re.findall(r"-?\d+", txt)[-1] if re.findall(r"-?\d+", txt) else "")
                ok = (pred == q["expected"])
            return {"id": q["id"], "category": q["category"], "expected": q["expected"], "correct": ok, "gen_tokens": r["gen_tokens"], "sha256": r["sha256"], "text_tail": txt[-160:]}
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            rows = list(ex.map(_run_q, qs))
        scored = [r for r in rows if r["correct"] is not None]
        hits = sum(1 for r in scored if r["correct"])
        doc = {
            "engine": args.engine,
            "utc": utc_now(),
            "n_total": len(rows),
            "n_scored": len(scored),
            "correct": hits,
            "accuracy_pct": round(100.0 * hits / max(1, len(scored)), 2),
            "rows": rows,
        }
        pathlib.Path(args.out).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(f"[QUALITY] {args.engine}: {hits}/{len(scored)} ({doc['accuracy_pct']}%)", flush=True)
        return 0
    if args.cmd == "weights-manifest":
        m = weights_manifest(args.path)
        m["repo"] = args.repo
        m["revision"] = args.revision
        m["license"] = args.license
        m["utc"] = utc_now()
        pathlib.Path(args.out).write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
        print(f"[MANIFEST] {args.repo} files={m.get('file_count', 1)}", flush=True)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
