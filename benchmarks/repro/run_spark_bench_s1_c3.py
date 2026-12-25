#!/usr/bin/env python3
"""DGX Spark Bench S1 Runner (Work Order #3 Amendment 1 S1, Amendment 5 D, Amendment 7 bands-2, Amendment 9 C4).

Diagnostic measurement bench on a single DGX Spark (NVIDIA GB10 sm_121, Arm64, 128 GB unified memory).
Never carried to RTX 50 or RTX PRO 6000 cells (Amendment 1 A4).
Gates pre-registered in benchmarks/gates_spark_s1_s2.toml (Rule R1).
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
import signal
import statistics
import subprocess
import sys
import threading
import time

PORT = 18975

WORKLOAD_PROMPTS = {
    "code": [
        "Write a clean Python implementation of a red-black tree with insert and search.",
        "Implement Dijkstra shortest path in Rust using BinaryHeap with comments.",
        "Write a SQL query with window functions to compute 7-day rolling revenue.",
        "Implement a lock-free ring buffer in C++20 with acquire-release atomics.",
    ],
    "structured": [
        "Return a JSON schema for a distributed rate limiter with token bucket fields.",
        "Output a valid JSON array of 5 Kubernetes Pod specs with resource limits and probes.",
        "Produce a JSON object mapping 6 HTTP status codes to retry policies and backoff bounds.",
        "Emit a strict JSON OpenAPI 3.1 path item for an idempotent payment capture endpoint.",
    ],
    "prose": [
        "Explain the physics of superconducting Josephson junctions in clear prose.",
        "Summarize the architectural trade-offs between PCIe Gen5 and NVLink fabrics.",
        "Explain how Byzantine fault tolerance differs from crash fault tolerance in consensus.",
        "Describe the historical evolution of double-entry bookkeeping in Renaissance banking.",
    ],
}

PROMPT_2K = (
    " ".join(
        ["Analyze the following technical specification section carefully:"]
        + [
            f"Section {i}: deterministic execution requires fixed reduction trees across all batch sizes and devices."
            for i in range(115)
        ]
    )
    + " Summarize the key requirement in two sentences."
)


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_sh(cmd: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def build_weights_manifest(model_dir: pathlib.Path, repo: str, rev: str, lic: str) -> dict:
    files = []
    tot = 0
    for p in sorted(model_dir.rglob("*")):
        if not p.is_file() or ".cache" in p.parts:
            continue
        sz = p.stat().st_size
        tot += sz
        files.append({"rel_path": p.relative_to(model_dir).as_posix(), "size_bytes": sz, "sha256": sha256_file(p)})
    msha = hashlib.sha256(json.dumps(files, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "model_path": str(model_dir),
        "repo": repo,
        "revision": rev,
        "license": lic,
        "file_count": len(files),
        "total_bytes": tot,
        "weights_manifest_sha256": msha,
        "files": files,
    }


def http_get_json(port: int, path: str, timeout: float = 3.0) -> dict:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("GET", path)
    r = c.getresponse()
    raw = r.read().decode("utf-8", errors="replace")
    c.close()
    if r.status >= 400:
        raise RuntimeError(f"HTTP {r.status}")
    return json.loads(raw) if raw.strip() else {}


def http_chat_stream(port: int, model_id: str, prompt: str, max_tokens: int) -> dict:
    body = json.dumps(
        {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    t0 = time.perf_counter()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    c.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    resp = c.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", errors="replace")[:300]
        c.close()
        raise RuntimeError(f"HTTP {resp.status}: {err}")
    ttft = None
    chunks = 0
    comp_toks = None
    while True:
        ln = resp.readline()
        if not ln:
            break
        s = ln.decode("utf-8", errors="replace").strip()
        if not s.startswith("data:"):
            continue
        payload = s[5:].strip()
        if payload == "[DONE]":
            break
        try:
            obj = json.loads(payload)
        except Exception:
            continue
        if obj.get("usage") and obj["usage"].get("completion_tokens"):
            comp_toks = int(obj["usage"]["completion_tokens"])
        chs = obj.get("choices") or []
        if chs:
            delta = chs[0].get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                if ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000.0
                chunks += 1
    total_ms = (time.perf_counter() - t0) * 1000.0
    c.close()
    toks = comp_toks if (comp_toks and comp_toks > 0) else max(chunks, 1)
    ttft_ms = ttft if ttft is not None else total_ms
    dec_ms = max(total_ms - ttft_ms, 0.001)
    tpot_ms = dec_ms / max(toks - 1, 1)
    return {
        "ttft_ms": round(ttft_ms, 3),
        "total_ms": round(total_ms, 3),
        "tokens": toks,
        "tpot_ms": round(tpot_ms, 3),
    }


def measure_batch(port: int, model_id: str, prompts: list[str], batch_size: int, max_tokens: int) -> dict:
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as ex:
        futs = [
            ex.submit(http_chat_stream, port, model_id, prompts[i % len(prompts)], max_tokens)
            for i in range(batch_size)
        ]
        res = [f.result() for f in futs]
    wall_ms = (time.perf_counter() - t0) * 1000.0
    tpots = [r["tpot_ms"] for r in res]
    ttfts = [r["ttft_ms"] for r in res]
    tot_tok = sum(r["tokens"] for r in res)
    return {
        "batch": batch_size,
        "median_tpot_ms": round(statistics.median(tpots), 3),
        "median_ttft_ms": round(statistics.median(ttfts), 3),
        "wall_ms": round(wall_ms, 3),
        "agg_tok_s": round(tot_tok / max(wall_ms / 1000.0, 1e-6), 2),
    }


def stop_srv(proc: subprocess.Popen, docker_name: str = "") -> None:
    if docker_name:
        run_sh(f"docker rm -f {docker_name} 2>/dev/null || true")
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=15)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    if docker_name:
        run_sh(f"docker rm -f {docker_name} 2>/dev/null || true")
    time.sleep(3.0)


def start_srv(name: str, cmd: list[str], env_extra: dict[str, str], log_path: pathlib.Path, docker_name: str = "", timeout_s: float = 600.0):
    if docker_name:
        run_sh(f"docker rm -f {docker_name} 2>/dev/null || true")
    env = os.environ.copy()
    env.update(env_extra)
    lf = log_path.open("w", encoding="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            lf.close()
            raise RuntimeError(f"{name} exited rc={proc.returncode}:\n{log_path.read_text(errors='replace')[-1500:]}")
        for ep in ("/health", "/v1/models"):
            try:
                j = http_get_json(PORT, ep, timeout=3.0)
                if ep == "/health" and (j.get("status") in ("ok", "ready") or j.get("loaded") is True or "numeric_profile_sha256" in j):
                    mid = "model"
                    try:
                        mj = http_get_json(PORT, "/v1/models", timeout=3.0)
                        mid = ((mj.get("data") or [{}])[0].get("id")) or "model"
                    except Exception:
                        pass
                    return proc, j, mid, round(time.perf_counter() - t0, 2)
                if ep == "/v1/models" and isinstance(j.get("data"), list) and j["data"]:
                    return proc, j, j["data"][0].get("id", "model"), round(time.perf_counter() - t0, 2)
            except Exception:
                pass
        time.sleep(1.5)
    stop_srv(proc, docker_name)
    raise RuntimeError(f"{name} timeout:\n{log_path.read_text(errors='replace')[-1500:]}")


def score_bands2(ours: list[float], theirs: list[float], margin: float = 0.02) -> dict:
    n = len(ours)
    paired = [o / t for o, t in zip(ours, theirs)]
    sp = sorted(paired)
    ratio = statistics.median(sp)
    lo, hi = (sp[5], sp[-6]) if n >= 21 else ((sp[1], sp[-2]) if n >= 9 else (sp[0], sp[-1]))
    o_st = max(ours) / max(min(ours), 1e-12)
    t_st = max(theirs) / max(min(theirs), 1e-12)
    if o_st > 1.10 or t_st > 1.10:
        state = "unstable"
    elif hi < 1.0:
        state = "ahead"
    elif lo >= (1.0 - margin) and hi <= (1.0 + margin):
        state = "tie"
    elif lo > 1.0:
        state = "behind"
    else:
        state = "unresolved"
    return {
        "schema": "cocoon-gates/bands-2",
        "rounds": n,
        "ours_median_ms": round(statistics.median(ours), 3),
        "theirs_median_ms": round(statistics.median(theirs), 3),
        "ratio": round(ratio, 4),
        "interval": [round(lo, 4), round(hi, 4)],
        "state": state,
        "ours_max_min": round(o_st, 4),
        "theirs_max_min": round(t_st, 4),
        "ours_rounds_ms": [round(x, 3) for x in ours],
        "theirs_rounds_ms": [round(x, 3) for x in theirs],
        "paired_ratios": [round(x, 4) for x in paired],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cocoon-core", required=True)
    ap.add_argument("--cocoon-ent", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--model-name", default="Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--model-repo", default="RadixArk/Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--model-rev", default="b5e5f103d0413640b83981af5b9cb932fd0e6d53")
    ap.add_argument("--vllm-image", default="vllm/vllm-openai:qwen4")
    ap.add_argument("--mode", choices=["off", "best"], default="off")
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir = out_path.parent / (out_path.stem + "_rounds")
    work_dir.mkdir(parents=True, exist_ok=True)

    man_path = out_path.parent / f"{args.model_name}_manifest.json"
    if man_path.is_file():
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
    else:
        manifest = build_weights_manifest(pathlib.Path(args.model_dir), args.model_repo, args.model_rev, "Apache-2.0")
        man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    vllm_digest = run_sh(f"docker inspect --format='{{{{index .RepoDigests 0}}}}' {args.vllm_image}").stdout.strip()
    vllm_ver = run_sh(f"docker inspect --format='{{{{index .Config.Labels \"org.opencontainers.image.revision\"}}}}' {args.vllm_image}").stdout.strip()
    gpu_line = run_sh("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader").stdout.strip()
    gpu_name, drv_ver = [x.strip() for x in gpu_line.split(",")] if "," in gpu_line else (gpu_line, "unknown")

    base_env = {"COCOON_VRAM_HEADROOM_MIB": "14336"}
    ours_b1_cmd = [
        args.cocoon_core, "--model", args.model_dir, "--host", "127.0.0.1", "--port", str(PORT),
        "--max-seq", "8192", "--profile", "attested", "--no-ledger",
    ]
    ours_b8_cmd = [
        args.cocoon_ent, "--model", args.model_dir, "--host", "127.0.0.1", "--port", str(PORT),
        "--max-seq", "8192", "--profile", "attested", "--no-ledger",
    ]
    if args.mode == "best":
        ours_b1_cmd += ["--mtp-depth", "2"]
        ours_b8_cmd += ["--mtp-depth", "2"]
    ours_b8_env = {**base_env, "COCOON_MAX_BATCH": "8"}

    # Exact copy of Spark Prod (.153) context.sh / serve.env launch configuration (Amendment 1)
    cname = f"spark_s1_vllm_{args.mode}"
    vllm_cmd = [
        "docker", "run", "--rm", "--name", cname,
        "--gpus", "all", "--ipc=host", "--ulimit", "memlock=-1", "--ulimit", "stack=67108864",
        "-p", f"127.0.0.1:{PORT}:8000",
        "-v", f"{args.model_dir}:/models/qwen4:ro",
        "-e", "VLLM_USE_RUST_FRONTEND=1", "-e", "HF_HUB_OFFLINE=1",
        args.vllm_image, "/models/qwen4",
        "--served-model-name", "qwen4-35b-a3b",
        "--host", "0.0.0.0", "--port", "8000",
        "--trust-remote-code",
        "--enable-prefix-caching",
        "--tensor-parallel-size", "1",
        "--max-model-len", "262144",
        "--gpu-memory-utilization", "0.62",
        "--max-num-seqs", "8",
        "--disable-flashinfer-autotune",
        "--kv-cache-dtype", "fp8",
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen4",
        "--reasoning-parser", "qwen4",
        "--engram-config", '{"disk_offload":true}',
    ]
    if args.mode == "best":
        vllm_cmd += [
            "--speculative-config",
            '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}',
        ]

    rounds_data = []
    ours_health_core = {}
    ours_health_ent = {}
    for rnd in range(args.rounds):
        rf = work_dir / f"round_{rnd:02d}.json"
        if rf.is_file():
            rounds_data.append(json.loads(rf.read_text(encoding="utf-8")))
            print(f"[RESUME] {out_path.name} round {rnd+1}/{args.rounds}", flush=True)
            continue
        order = ["ours", "theirs"] if (rnd % 2 == 0) else ["theirs", "ours"]
        rd = {"round": rnd, "order": order, "utc": utc_now(), "results": {}}
        for side in order:
            if side == "ours":
                cells = {}
                # B=1 on Core + TTFT 2K
                proc, h_core, mid, boot_core = start_srv("cocoon_core", ours_b1_cmd, base_env, work_dir / f"r{rnd:02d}_core.log")
                if not ours_health_core:
                    ours_health_core = h_core
                try:
                    cold_req = http_chat_stream(PORT, mid, WORKLOAD_PROMPTS["code"][0], 32)
                    for wl, wps in WORKLOAD_PROMPTS.items():
                        rv = [measure_batch(PORT, mid, wps, 1, 128) for _ in range(args.reps)]
                        cells[f"{wl}_b1_tpot_ms"] = {
                            "median_ms": round(statistics.median([x["median_tpot_ms"] for x in rv]), 3),
                            "agg_tok_s_median": round(statistics.median([x["agg_tok_s"] for x in rv]), 2),
                            "reps": rv,
                        }
                    _ = http_chat_stream(PORT, mid, f"[warm-r{rnd}] " + PROMPT_2K, 4)
                    tt_rv = [http_chat_stream(PORT, mid, f"[cold-r{rnd}-k{i}-s{rnd*97+i*31}] " + PROMPT_2K, 16) for i in range(args.reps)]
                    cells["ttft_2k_ms"] = {"median_ms": round(statistics.median([x["ttft_ms"] for x in tt_rv]), 3), "reps": tt_rv}
                finally:
                    stop_srv(proc)
                # B=8 on Enterprise
                proc, h_ent, mid, boot_ent = start_srv("cocoon_ent", ours_b8_cmd, ours_b8_env, work_dir / f"r{rnd:02d}_ent.log")
                if not ours_health_ent:
                    ours_health_ent = h_ent
                try:
                    _ = http_chat_stream(PORT, mid, WORKLOAD_PROMPTS["code"][0], 16)
                    for wl, wps in WORKLOAD_PROMPTS.items():
                        rv = [measure_batch(PORT, mid, wps, 8, 128) for _ in range(args.reps)]
                        cells[f"{wl}_b8_tpot_ms"] = {
                            "median_ms": round(statistics.median([x["median_tpot_ms"] for x in rv]), 3),
                            "agg_tok_s_median": round(statistics.median([x["agg_tok_s"] for x in rv]), 2),
                            "reps": rv,
                        }
                finally:
                    stop_srv(proc)
                rd["results"]["ours"] = {
                    "boot_core_s": boot_core, "boot_ent_s": boot_ent, "cold_first_request": cold_req, "cells": cells
                }
                c_str = " | ".join(f"{k}={v['median_ms']}" for k, v in cells.items())
                print(f"  [R{rnd+1}/{args.rounds} cocoon_{args.mode:4s}] {c_str} | boot={boot_core}/{boot_ent}s", flush=True)
            else:
                cells = {}
                proc, _, mid, boot_v = start_srv("vllm_prod", vllm_cmd, {}, work_dir / f"r{rnd:02d}_vllm.log", docker_name=cname, timeout_s=600.0)
                try:
                    cold_req = http_chat_stream(PORT, mid, WORKLOAD_PROMPTS["code"][0], 32)
                    for wl, wps in WORKLOAD_PROMPTS.items():
                        for b in (1, 8):
                            rv = [measure_batch(PORT, mid, wps, b, 128) for _ in range(args.reps)]
                            cells[f"{wl}_b{b}_tpot_ms"] = {
                                "median_ms": round(statistics.median([x["median_tpot_ms"] for x in rv]), 3),
                                "agg_tok_s_median": round(statistics.median([x["agg_tok_s"] for x in rv]), 2),
                                "reps": rv,
                            }
                    _ = http_chat_stream(PORT, mid, f"[warm-r{rnd}] " + PROMPT_2K, 4)
                    tt_rv = [http_chat_stream(PORT, mid, f"[cold-r{rnd}-k{i}-s{rnd*97+i*31}] " + PROMPT_2K, 16) for i in range(args.reps)]
                    cells["ttft_2k_ms"] = {"median_ms": round(statistics.median([x["ttft_ms"] for x in tt_rv]), 3), "reps": tt_rv}
                finally:
                    stop_srv(proc, cname)
                rd["results"]["theirs"] = {"boot_s": boot_v, "cold_first_request": cold_req, "cells": cells}
                c_str = " | ".join(f"{k}={v['median_ms']}" for k, v in cells.items())
                print(f"  [R{rnd+1}/{args.rounds} vllm_{args.mode:6s}] {c_str} | boot={boot_v}s", flush=True)
        rf.write_text(json.dumps(rd, indent=2) + "\n", encoding="utf-8")
        rounds_data.append(rd)

    metric_keys = [f"{wl}_b{b}_tpot_ms" for wl in WORKLOAD_PROMPTS.keys() for b in (1, 8)] + ["ttft_2k_ms"]
    bands = {}
    state_counts = {"ahead": 0, "tie": 0, "behind": 0, "unresolved": 0, "unstable": 0}
    for mk in metric_keys:
        o_v = [r["results"]["ours"]["cells"][mk]["median_ms"] for r in rounds_data]
        t_v = [r["results"]["theirs"]["cells"][mk]["median_ms"] for r in rounds_data]
        sc = score_bands2(o_v, t_v)
        bands[mk] = sc
        state_counts[sc["state"]] = state_counts.get(sc["state"], 0) + 1

    doc = {
        "schema": "cocoon-evidence/3",
        "experiment": out_path.stem,
        "tier_scope": "diagnostic_measurement_bench (Amendment 1 A4/S1 & Amendment 9 C4; never carried to RTX 50 or RTX PRO 6000)",
        "gate_file": "benchmarks/gates_spark_s1_s2.toml",
        "bands_schema": "cocoon-gates/bands-2",
        "bands_gate_file": "benchmarks/gates_bands_v2.toml",
        "window_ref": "window: DGX Spark Dev 2026-12-14 12:00 - 2026-12-15 12:00 CET",
        "spec_mode": args.mode,
        "rounds": args.rounds,
        "reps_per_round": args.reps,
        "model_name": args.model_name,
        "model_path": args.model_dir,
        "edition": "core (B=1, TTFT) + enterprise (B=8)",
        "git_commit": ours_health_core.get("git_commit", ""),
        "engine_build_id": ours_health_core.get("engine_build_id", ""),
        "dirty": bool(ours_health_core.get("git_dirty", False)),
        "binary_sha256": sha256_file(pathlib.Path(args.cocoon_core)),
        "enterprise_binary_sha256": sha256_file(pathlib.Path(args.cocoon_ent)),
        "numeric_profile_sha256": ours_health_core.get("numeric_profile_sha256", ""),
        "ptx_module_hashes": ours_health_core.get("ptx_module_hashes", {}),
        "batch_invariant": bool(ours_health_core.get("batch_invariant", False)),
        "cocoon_env": base_env,
        "command_line": " ".join(sys.argv),
        "weights_manifest": manifest,
        "weights_manifest_sha256": manifest["weights_manifest_sha256"],
        "gpu_model": gpu_name,
        "driver_version": drv_ver,
        "gpu_pcie_link_gen": 0,
        "gpu_pcie_link_width": 0,
        "gpu_power_limit_w": None,
        "gpu_default_power_limit_w": None,
        "power_limited": False,
        "other_gpu_processes": [],
        "input_set_sha256": hashlib.sha256(json.dumps({"workloads": WORKLOAD_PROMPTS, "prompt_2k": PROMPT_2K}, sort_keys=True).encode("utf-8")).hexdigest(),
        "cpu_arch": "aarch64",
        "memory_architecture": "128 GB unified LPDDR5X (placement axis not exercised per A4)",
        "scoreboard_eligible": False,
        "eligibility_labels": ["dgx_spark_diagnostic_s1"],
        "engine_records": {
            "ours_core": {"engine": "cocoon-core", "binary_sha256": sha256_file(pathlib.Path(args.cocoon_core)), "launch_command": " ".join(ours_b1_cmd)},
            "ours_ent": {"engine": "cocoon-enterprise", "binary_sha256": sha256_file(pathlib.Path(args.cocoon_ent)), "launch_command": " ".join(ours_b8_cmd)},
            "theirs": {"engine": "vllm_prod_config", "image": args.vllm_image, "digest": vllm_digest, "commit": vllm_ver, "launch_command": " ".join(vllm_cmd)},
        },
        "bands_v2": bands,
        "bands_v2_state_counts": state_counts,
        "per_item": rounds_data,
        "evidence_signature": None,
        "verdict": "Pending controller decision",
        "utc_timestamp": utc_now(),
    }
    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"[SAVED BENCH S1] {out_path} states={state_counts}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
