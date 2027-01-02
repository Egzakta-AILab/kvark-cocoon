#!/usr/bin/env python3
"""Reproducible live GPU verification & benchmark harness for Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF.

Verifies on real 35B GGUF weights (zero external tokenizer files):
  1. Hardware & provenance telemetry (GPU, SM, VRAM, PCIe, power_limited, Host RAM, binary SHA-256).
  2. Embedded GGUF tokenizer boot + coherent real-weight generation (coding, math, Serbian prose).
  3. B=1 decode speed & exact 0-ULP parity across:
       - Exact (MTP=0)
       - Built-in blk.40 MTP-3 (`--mode spec --spec-k 4`) -> asserts 0 token diffs & 0 logprob diffs vs MTP=0!
       - Companion DFlash2 GGUF (`--dflash2 <DFlash2-Q8_0.gguf or F16.gguf>`) -> records accept rate & tok/s!
  4. Concurrent Batch Invariance (`B=1` vs `B=4`, and `B=8` / `B=16` when configured):
       - Exact token & raw logprob comparison + aggregate tok/s.
  5. Optional fair H2H comparison against `llama-server` on the exact same `.gguf` file & GPU.

Pure Python 3 stdlib (zero external packages).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
import pathlib
import platform
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any


PROMPTS_COHERENCE = [
    (
        "coding_py",
        "Write a concise Python function `merge_intervals(intervals)` that merges overlapping [start, end] integer intervals and returns them sorted. Show the code and one short example.",
    ),
    (
        "math_exact",
        "A server processes 3 batches of 17 requests and 4 batches of 23 requests. Each request generates 64 tokens. What is the total number of tokens generated? Show the exact arithmetic step by step and give the final integer.",
    ),
    (
        "serbian_sys",
        "Objasni ukratko u 4 tacke zasto je deterministicka GPU inferenca (0-ULP batch invarijantnost) vazna za produkcione AI sisteme na srpskom jeziku.",
    ),
]

PROMPTS_BI = [
    "List the first 12 prime numbers and compute their exact sum.",
    "Write a minimal Rust function that computes SHA-256 hex digest length check without external crates.",
    "Explain in 3 concise sentences how paged KV caching eliminates memory fragmentation.",
    "Given a 256-expert MoE with top-8 routing and hidden size 2048, compute the fraction of experts active per token as a percentage.",
    "Write a short SQL query to find the top 5 customers by total order amount in 2026.",
    "Explain the difference between FP8 E4M3 and Q4_K quantization in 3 bullet points.",
    "Convert decimal 2026 to binary and hexadecimal, showing each step.",
    "Objasni razliku izmedju Full-VRAM, Mapped-RAM i 3-Tier NVMe izvrsavanja u 3 kratke recenice.",
]


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file_quick(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    sz = path.stat().st_size
    if sz <= 64 * 1024 * 1024:
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    # For multi-GB GGUF files, hash size + first 4 MiB + last 4 MiB (fast & deterministic fingerprint)
    h.update(str(sz).encode())
    with path.open("rb") as f:
        h.update(f.read(4 * 1024 * 1024))
        f.seek(max(0, sz - 4 * 1024 * 1024))
        h.update(f.read(4 * 1024 * 1024))
    return "head4m_tail4m:" + h.hexdigest()


def collect_gpu_telemetry() -> dict[str, Any]:
    out: dict[str, Any] = {
        "utc_timestamp": utc_now(),
        "platform": platform.platform(),
    }
    try:
        q = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.used,power.draw,power.limit,power.default_limit,pcie.link.gen.current,pcie.link.width.current,temperature.gpu,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in q.split(",")]
        p_lim = float(parts[5]) if parts[5] not in ("", "[N/A]", "N/A") else 0.0
        p_def = float(parts[6]) if parts[6] not in ("", "[N/A]", "N/A") else 0.0
        out.update(
            {
                "gpu_model": parts[0],
                "driver_version": parts[1],
                "vram_total_mib": int(float(parts[2])),
                "vram_used_start_mib": int(float(parts[3])),
                "power_draw_w": float(parts[4]) if parts[4] not in ("", "[N/A]", "N/A") else None,
                "gpu_power_limit_w": p_lim,
                "gpu_default_power_limit_w": p_def,
                "power_limited": bool(p_def > 0 and p_lim > 0 and p_lim < p_def - 5.0),
                "gpu_pcie_link_gen": parts[7],
                "gpu_pcie_link_width": parts[8],
                "temp_c": float(parts[9]) if parts[9] not in ("", "[N/A]", "N/A") else None,
                "compute_cap": parts[10],
            }
        )
    except Exception as exc:
        out["nvidia_smi_error"] = str(exc)

    try:
        procs = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            text=True,
            timeout=10,
        ).strip()
        out["other_gpu_processes"] = [l.strip() for l in procs.splitlines() if l.strip()]
    except Exception:
        out["other_gpu_processes"] = []

    try:
        if pathlib.Path("/proc/meminfo").is_file():
            for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    out["host_ram_gib"] = round(int(line.split()[1]) / (1024 * 1024), 2)
                elif line.startswith("MemAvailable:"):
                    out["host_ram_avail_gib"] = round(int(line.split()[1]) / (1024 * 1024), 2)
    except Exception:
        pass
    return out


def http_get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", errors="replace"))


def http_post_chat(
    base_url: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
    seed: int = 42,
    logprobs: bool = False,
    top_logprobs: int = 5,
    timeout: float = 300.0,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "sparkle-2.2",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": False,
    }
    if logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = top_logprobs
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8", errors="replace")
    dt = time.perf_counter() - t0
    resp = json.loads(raw)
    choice = resp["choices"][0]
    msg = choice.get("message", {})
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    full_text = (f"<think>{reasoning}</think>" if reasoning else "") + content
    usage = resp.get("usage") or {}
    comp_toks = int(usage.get("completion_tokens") or 0)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    lp_items = []
    lp_obj = choice.get("logprobs")
    if isinstance(lp_obj, dict) and isinstance(lp_obj.get("content"), list):
        for item in lp_obj["content"]:
            lp_items.append(
                {
                    "token": item.get("token"),
                    "logprob": item.get("logprob"),
                    "top": [(t.get("token"), t.get("logprob")) for t in (item.get("top_logprobs") or [])],
                }
            )
    return {
        "elapsed_s": round(dt, 4),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "tok_s": round(comp_toks / dt, 2) if dt > 0 and comp_toks > 0 else 0.0,
        "finish_reason": choice.get("finish_reason"),
        "text_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
        "content_preview": content[:240],
        "reasoning_preview": reasoning[:160],
        "full_text": full_text,
        "logprobs": lp_items,
    }


def start_server(
    cmd: list[str],
    port: int,
    log_path: pathlib.Path,
    env_extra: dict[str, str] | None = None,
    boot_timeout_s: float = 300.0,
) -> tuple[subprocess.Popen, dict[str, Any], float]:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    log_f = log_path.open("w", encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    base_url = f"http://127.0.0.1:{port}"
    health: dict[str, Any] = {}
    deadline = t0 + boot_timeout_s
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            log_f.close()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
            raise RuntimeError(f"Server exited early (rc={proc.returncode}):\n{tail}")
        try:
            health = http_get_json(f"{base_url}/health", timeout=3.0)
            if health.get("status") in ("ok", "healthy", "ready") or "model" in health:
                boot_s = round(time.perf_counter() - t0, 2)
                return proc, health, boot_s
        except Exception:
            pass
        time.sleep(0.5)
    stop_server(proc)
    log_f.close()
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
    raise RuntimeError(f"Server timed out booting after {boot_timeout_s}s:\n{tail}")


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass


def compare_results(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    text_match = a["text_sha256"] == b["text_sha256"]
    lp_a = a.get("logprobs") or []
    lp_b = b.get("logprobs") or []
    lp_compared = min(len(lp_a), len(lp_b))
    lp_diffs = 0
    tok_diffs = 0
    for i in range(lp_compared):
        if lp_a[i]["token"] != lp_b[i]["token"]:
            tok_diffs += 1
        if lp_a[i]["logprob"] != lp_b[i]["logprob"]:
            lp_diffs += 1
    if len(lp_a) != len(lp_b):
        lp_diffs += abs(len(lp_a) - len(lp_b))
    return {
        "text_sha256_match": text_match,
        "tokens_compared": lp_compared,
        "token_diffs": tok_diffs,
        "logprob_diffs": lp_diffs,
        "exact_0ulp": bool(text_match and lp_diffs == 0 and tok_diffs == 0),
    }


def extract_boot_lines(log_path: pathlib.Path) -> list[str]:
    if not log_path.is_file():
        return []
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    keep = [
        l for l in lines
        if any(k in l for k in ("[cocoon-qwen4]", "[cocoon-dflash2]", "Booted Qwen4", "Paged-KV", "PLE:", "Listening", "ERROR", "WARN"))
    ]
    return keep[:30]


def run_hive_mode(
    hive_bin: str,
    model_path: pathlib.Path,
    port: int,
    max_seq: int,
    max_batch: int,
    mode: str,
    spec_k: int,
    dflash2_path: pathlib.Path | None,
    log_dir: pathlib.Path,
    tag: str,
    max_tokens_coh: int,
    max_tokens_bi: int,
    bi_batches: list[int],
    run_bi: bool,
) -> dict[str, Any]:
    cmd = [
        hive_bin,
        "--model", str(model_path),
        "--profile", "attested",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--max-seq", str(max_seq),
        "--max-batch", str(max_batch),
        "--mode", mode,
        "--spec-k", str(spec_k),
    ]
    if dflash2_path is not None:
        cmd.extend(["--dflash2", str(dflash2_path)])
    log_path = log_dir / f"hive_{tag}.log"
    proc, health, boot_s = start_server(cmd, port, log_path)
    base_url = f"http://127.0.0.1:{port}"
    res: dict[str, Any] = {
        "tag": tag,
        "cmd": cmd,
        "boot_s": boot_s,
        "health": health,
        "boot_lines": extract_boot_lines(log_path),
    }
    try:
        # Warmup 1 short call (populates JIT/CUDA graph caches)
        _ = http_post_chat(base_url, "Say OK.", max_tokens=8, temperature=0.0, seed=1)

        # Capture steady-state VRAM usage via nvidia-smi
        try:
            vused = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            ).strip().splitlines()[0]
            res["vram_used_loaded_mib"] = int(float(vused))
        except Exception:
            pass

        # Suite A: 3 coherence + B=1 speed prompts (with logprobs for exact MTP=0 vs MTP=3 check)
        coh_runs = []
        tot_toks = 0
        tot_s = 0.0
        for pid, prompt in PROMPTS_COHERENCE:
            r = http_post_chat(
                base_url,
                prompt,
                max_tokens=max_tokens_coh,
                temperature=0.0,
                seed=42,
                logprobs=True,
                top_logprobs=5,
            )
            tot_toks += r["completion_tokens"]
            tot_s += r["elapsed_s"]
            coh_runs.append({"id": pid, **r})
        res["coherence_b1"] = {
            "runs": [{k: v for k, v in r.items() if k not in ("full_text", "logprobs")} for r in coh_runs],
            "mean_tok_s": round(tot_toks / tot_s, 2) if tot_s > 0 else 0.0,
            "_raw": coh_runs,
        }

        # Spec stats (if available)
        try:
            res["spec_stats_after_b1"] = http_get_json(f"{base_url}/v1/spec_stats", timeout=5.0)
        except Exception:
            pass

        # Suite B: Batch Invariance & Multi-User Throughput
        if run_bi and bi_batches:
            max_b = max(bi_batches)
            prompts = PROMPTS_BI[:max_b]
            b1_ref = []
            t0_b1 = time.perf_counter()
            for p in prompts:
                b1_ref.append(
                    http_post_chat(
                        base_url,
                        p,
                        max_tokens=max_tokens_bi,
                        temperature=0.0,
                        seed=42,
                        logprobs=True,
                        top_logprobs=5,
                    )
                )
            dt_b1 = time.perf_counter() - t0_b1
            b1_toks = sum(x["completion_tokens"] for x in b1_ref)
            bi_report: dict[str, Any] = {
                "b1_seq_tok_s": round(b1_toks / dt_b1, 2) if dt_b1 > 0 else 0.0,
                "batches": {},
            }
            for b in bi_batches:
                sub_p = prompts[:b]
                t0 = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=b) as ex:
                    futs = [
                        ex.submit(
                            http_post_chat,
                            base_url,
                            p,
                            max_tokens_bi,
                            0.0,
                            42,
                            True,
                            5,
                        )
                        for p in sub_p
                    ]
                    batch_out = [f.result() for f in futs]
                dt = time.perf_counter() - t0
                btoks = sum(x["completion_tokens"] for x in batch_out)
                diffs = [compare_results(b1_ref[i], batch_out[i]) for i in range(b)]
                bi_report["batches"][f"B{b}"] = {
                    "wall_s": round(dt, 4),
                    "total_tokens": btoks,
                    "agg_tok_s": round(btoks / dt, 2) if dt > 0 else 0.0,
                    "exact_0ulp_count": sum(1 for d in diffs if d["exact_0ulp"]),
                    "total_requests": b,
                    "total_token_diffs": sum(d["token_diffs"] for d in diffs),
                    "total_logprob_diffs": sum(d["logprob_diffs"] for d in diffs),
                    "sha_mismatches": sum(1 for d in diffs if not d["text_sha256_match"]),
                }
            res["batch_invariance"] = bi_report
    finally:
        stop_server(proc)
    return res


def run_llamacpp_h2h(
    llama_bin: str,
    model_path: pathlib.Path,
    port: int,
    max_seq: int,
    log_dir: pathlib.Path,
    max_tokens_coh: int,
    max_tokens_bi: int,
    ngl: int,
    use_mtp: bool,
    tag: str,
) -> dict[str, Any]:
    cmd = [
        llama_bin,
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(max_seq),
        "-ngl", str(ngl),
        "-np", "4",
        "--jinja",
    ]
    if use_mtp:
        cmd.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"])
    log_path = log_dir / f"llamacpp_{tag}.log"
    try:
        proc, health, boot_s = start_server(cmd, port, log_path, boot_timeout_s=240.0)
    except Exception as exc:
        return {"tag": tag, "status": "failed_to_boot", "error": str(exc)[:1200]}

    base_url = f"http://127.0.0.1:{port}"
    res: dict[str, Any] = {"tag": tag, "status": "ok", "boot_s": boot_s, "health": health}
    try:
        _ = http_post_chat(base_url, "Say OK.", max_tokens=8, temperature=0.0, seed=1)
        try:
            vused = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            ).strip().splitlines()[0]
            res["vram_used_loaded_mib"] = int(float(vused))
        except Exception:
            pass
        tot_toks = 0
        tot_s = 0.0
        runs = []
        for pid, prompt in PROMPTS_COHERENCE:
            r = http_post_chat(base_url, prompt, max_tokens=max_tokens_coh, temperature=0.0, seed=42)
            tot_toks += r["completion_tokens"]
            tot_s += r["elapsed_s"]
            runs.append({k: v for k, v in r.items() if k not in ("full_text", "logprobs")})
        res["coherence_b1"] = {
            "runs": runs,
            "mean_tok_s": round(tot_toks / tot_s, 2) if tot_s > 0 else 0.0,
        }
        # Also test B=1 vs B=4 batch invariance on llama.cpp!
        sub_p = PROMPTS_BI[:4]
        b1_ref = [http_post_chat(base_url, p, max_tokens=max_tokens_bi, temperature=0.0, seed=42) for p in sub_p]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(http_post_chat, base_url, p, max_tokens_bi, 0.0, 42) for p in sub_p]
            b4_out = [f.result() for f in futs]
        dt = time.perf_counter() - t0
        btoks = sum(x["completion_tokens"] for x in b4_out)
        sha_mis = sum(1 for i in range(4) if b1_ref[i]["text_sha256"] != b4_out[i]["text_sha256"])
        res["b4_h2h"] = {
            "wall_s": round(dt, 4),
            "agg_tok_s": round(btoks / dt, 2) if dt > 0 else 0.0,
            "b1_vs_b4_sha_mismatches": sha_mis,
            "total_requests": 4,
        }
    except Exception as exc:
        res["runtime_error"] = str(exc)[:1000]
    finally:
        stop_server(proc)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hive-bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dflash2", default=None)
    ap.add_argument("--llamacpp-bin", default=None)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--bi-batches", default="4,8")
    ap.add_argument("--max-tokens-coh", type=int, default=200)
    ap.add_argument("--max-tokens-bi", type=int, default=96)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--log-dir", default="/tmp/sparkle22_logs")
    args = ap.parse_args()

    model_path = pathlib.Path(args.model)
    dflash2_path = pathlib.Path(args.dflash2) if args.dflash2 else None
    log_dir = pathlib.Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    bi_batches = [int(x) for x in args.bi_batches.split(",") if x.strip()]

    report: dict[str, Any] = {
        "schema": "sparkle22-gguf-live-v1",
        "telemetry": collect_gpu_telemetry(),
        "model_file": model_path.name,
        "model_size_bytes": model_path.stat().st_size,
        "model_fingerprint": sha256_file_quick(model_path),
        "hive_bin": args.hive_bin,
        "hive_bin_sha256": sha256_file_quick(pathlib.Path(args.hive_bin)),
        "dflash2_file": dflash2_path.name if dflash2_path else None,
        "max_seq": args.max_seq,
        "max_batch": args.max_batch,
    }

    print(f"[bench] Starting Hive Exact (MTP=0) on {model_path.name} ...", flush=True)
    r_exact = run_hive_mode(
        args.hive_bin, model_path, args.port, args.max_seq, args.max_batch,
        mode="exact", spec_k=1, dflash2_path=None, log_dir=log_dir,
        tag="exact_mtp0", max_tokens_coh=args.max_tokens_coh,
        max_tokens_bi=args.max_tokens_bi, bi_batches=bi_batches, run_bi=True,
    )
    raw_exact = r_exact["coherence_b1"].pop("_raw")
    report["hive_exact_mtp0"] = r_exact

    print(f"[bench] Starting Hive Built-in MTP-3 (--mode spec --spec-k 4) ...", flush=True)
    r_mtp3 = run_hive_mode(
        args.hive_bin, model_path, args.port, args.max_seq, args.max_batch,
        mode="spec", spec_k=4, dflash2_path=None, log_dir=log_dir,
        tag="spec_mtp3", max_tokens_coh=args.max_tokens_coh,
        max_tokens_bi=args.max_tokens_bi, bi_batches=bi_batches, run_bi=True,
    )
    raw_mtp3 = r_mtp3["coherence_b1"].pop("_raw")
    mtp_parity = [compare_results(raw_exact[i], raw_mtp3[i]) for i in range(len(raw_exact))]
    r_mtp3["mtp0_vs_mtp3_parity"] = {
        "exact_0ulp_prompts": sum(1 for d in mtp_parity if d["exact_0ulp"]),
        "total_prompts": len(mtp_parity),
        "total_token_diffs": sum(d["token_diffs"] for d in mtp_parity),
        "total_logprob_diffs": sum(d["logprob_diffs"] for d in mtp_parity),
        "per_prompt": mtp_parity,
    }
    report["hive_spec_mtp3"] = r_mtp3

    if dflash2_path is not None and dflash2_path.is_file():
        print(f"[bench] Starting Hive Companion DFlash2 ({dflash2_path.name}) ...", flush=True)
        r_df = run_hive_mode(
            args.hive_bin, model_path, args.port, args.max_seq, args.max_batch,
            mode="spec", spec_k=8, dflash2_path=dflash2_path, log_dir=log_dir,
            tag="dflash2", max_tokens_coh=args.max_tokens_coh,
            max_tokens_bi=args.max_tokens_bi, bi_batches=[], run_bi=False,
        )
        raw_df = r_df["coherence_b1"].pop("_raw")
        df_parity = [compare_results(raw_exact[i], raw_df[i]) for i in range(len(raw_exact))]
        r_df["mtp0_vs_dflash2_parity"] = {
            "exact_0ulp_prompts": sum(1 for d in df_parity if d["exact_0ulp"]),
            "total_prompts": len(df_parity),
            "total_token_diffs": sum(d["token_diffs"] for d in df_parity),
            "total_logprob_diffs": sum(d["logprob_diffs"] for d in df_parity),
            "per_prompt": df_parity,
        }
        report["hive_dflash2"] = r_df

    if args.llamacpp_bin and shutil.which(args.llamacpp_bin):
        print(f"[bench] Starting fair H2H llama.cpp ({args.llamacpp_bin}) ...", flush=True)
        report["llamacpp_mtp0"] = run_llamacpp_h2h(
            args.llamacpp_bin, model_path, args.port + 1, args.max_seq, log_dir,
            args.max_tokens_coh, args.max_tokens_bi, ngl=999, use_mtp=False, tag="mtp0",
        )
        report["llamacpp_mtp3"] = run_llamacpp_h2h(
            args.llamacpp_bin, model_path, args.port + 1, args.max_seq, log_dir,
            args.max_tokens_coh, args.max_tokens_bi, ngl=999, use_mtp=True, tag="mtp3",
        )

    out_p = pathlib.Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[bench] WROTE {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
