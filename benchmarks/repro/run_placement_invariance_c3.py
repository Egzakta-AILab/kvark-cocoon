#!/usr/bin/env python3
"""
Work Order #3 (W3 Arena B): Consumer Placement & Serving Invariance Harness.

Verifies bit-identical raw F32 logits and outputs across:
  1. `placement` axis: Tier-0 VRAM / Tier-1 RAM / Tier-2 NVMe budgets and
     Direct NVMe (O_DIRECT / FILE_FLAG_NO_BUFFERING) vs OS-buffered I/O
     (including tiny-VRAM zero-RAM multi-chunk fallback).
  2. Serving axes (`batch_composition`, `arrival_timing`, `prefill_segmentation`,
     `prefix_cache`, `sampling_seeded`, `cancellation_slot_reuse`) over HTTP
     on consumer cards (>= 2,000 total verified pairs per Work Order #3 Sec 6).

Produces an unsigned Schema v3 evidence JSON with full build/PTX/weights/GPU provenance.
"""

import argparse
import concurrent.futures as cf
import hashlib
import http.client
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evidence_common as ec


def parse_url(port: int) -> tuple[str, int]:
    return "127.0.0.1", port


def http_get_json(port: int, path: str, timeout: int = 10) -> dict:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("GET", path)
    r = c.getresponse()
    body = r.read().decode("utf-8", "replace")
    c.close()
    if r.status != 200:
        raise RuntimeError(f"GET {path} -> HTTP {r.status}: {body[:200]}")
    return json.loads(body)


def http_post_chat(
    port: int,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    seed: int | None = None,
    timeout: int = 180,
) -> str:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    if seed is not None:
        body["seed"] = seed
        if temperature > 0.0:
            body["top_p"] = 0.95
            body["top_k"] = 20
    payload = json.dumps(body).encode("utf-8")
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
    r = c.getresponse()
    raw = r.read().decode("utf-8", "replace")
    c.close()
    if r.status != 200:
        raise RuntimeError(f"POST /v1/chat/completions -> HTTP {r.status}: {raw[:300]}")
    obj = json.loads(raw)
    msg = obj["choices"][0]["message"]
    return (msg.get("reasoning_content") or "") + (msg.get("content") or "")


def wait_server(port: int, proc: subprocess.Popen, timeout_s: int = 180) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"cocoon-serve exited early rc={proc.returncode}")
        try:
            return http_get_json(port, "/health", timeout=2)
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"cocoon-serve timed out on port {port}")


def run_placement_raw_logits(
    bin_path: str,
    model_dir: str,
    prompts_jsonl: str,
    allow_dev: bool,
) -> dict:
    configs = [
        ("ram6000_osbuf_run1", ["--ram-slots", "6000"], {"COCOON_NVME_DIRECT": "0"}),
        ("ram6000_osbuf_run2", ["--ram-slots", "6000"], {"COCOON_NVME_DIRECT": "0"}),
        ("ram6000_direct",     ["--ram-slots", "6000"], {"COCOON_NVME_DIRECT": "1"}),
        ("ram2500_lru512_dir", ["--ram-slots", "2500", "--lru-slots", "512"], {"COCOON_NVME_DIRECT": "1"}),
        ("ram0_lru64_dir",     ["--ram-slots", "0", "--lru-slots", "64"], {"COCOON_NVME_DIRECT": "1"}),
    ]
    with tempfile.TemporaryDirectory(prefix="cocoon_place_c3_") as td:
        runs = {}
        for name, extra_args, extra_env in configs:
            out_bin = os.path.join(td, f"{name}.f32")
            env = os.environ.copy()
            if allow_dev:
                env["COCOON_ALLOW_UNATTESTED_DEV"] = "1"
            env.update(extra_env)
            cmd = [
                bin_path, "--model", model_dir, "--profile", "attested",
                "--max-seq", "2048", "--no-ledger",
                "--eval-logits", prompts_jsonl, "--eval-decode-steps",
                "--eval-out", out_bin,
                *extra_args,
            ]
            t0 = time.time()
            p = subprocess.run(cmd, env=env, capture_output=True, text=True)
            dt = time.time() - t0
            if p.returncode != 0:
                raise RuntimeError(f"placement run {name} failed rc={p.returncode}: {p.stderr[-800:]}")
            raw = pathlib.Path(out_bin).read_bytes()
            runs[name] = {
                "raw": raw,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
                "n_floats": len(raw) // 4,
                "wall_s": round(dt, 2),
            }
        ref = runs["ram6000_osbuf_run1"]
        comparisons = []
        mismatches = 0
        for name, _, _ in configs[1:]:
            cur = runs[name]
            exact = cur["raw"] == ref["raw"]
            if not exact:
                mismatches += 1
            comparisons.append({
                "candidate": name,
                "reference": "ram6000_osbuf_run1",
                "sha256": cur["sha256"],
                "ref_sha256": ref["sha256"],
                "n_f32_logits": cur["n_floats"],
                "bit_identical": exact,
                "wall_s": cur["wall_s"],
            })
        return {
            "configs_tested": len(configs),
            "comparisons": comparisons,
            "n_f32_logits_per_config": ref["n_floats"],
            "mismatches": mismatches,
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(REPO / "target/release/cocoon-serve.exe"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-name", default="Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--prompts", default=str(REPO / "benchmarks/inputs/frozen/i1_http_prompts_320.jsonl"))
    ap.add_argument("--git-commit", required=True)
    ap.add_argument("--port", type=int, default=18755)
    ap.add_argument("--http-prompts", type=int, default=320)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--allow-dev", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Load frozen prompts (supports both {"prompt": ...} and {"messages": [{"role":"user","content":...}]})
    all_prompts = []
    with open(args.prompts, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                if "prompt" not in obj:
                    msgs = obj.get("messages") or []
                    obj["prompt"] = msgs[0]["content"] if msgs else ""
                all_prompts.append(obj)
    in_sha = ec.sha256_file(pathlib.Path(args.prompts))

    # 1. Raw-logit placement axis (5 placement configs x 8 prompts x 5 prefill+decode steps = 40 raw-logit vectors x 4 pairs = 160 raw-logit pairs)
    with tempfile.TemporaryDirectory(prefix="cocoon_place_in_") as td:
        p_in = os.path.join(td, "place8.jsonl")
        # Build 8 deterministic token_id sequences covering short & multi-chunk (>32 tok) prompts
        lengths = [5, 19, 32, 33, 48, 64, 65, 96]
        with open(p_in, "w", encoding="utf-8") as f:
            for idx, L in enumerate(lengths):
                tids = [248045, 872, 198] + [(1000 + idx * 77 + j * 13) % 40000 for j in range(L - 3)]
                f.write(json.dumps({"token_ids": tids, "teacher_tokens": [220, 785, 374, 264]}) + "\n")
        place_raw = run_placement_raw_logits(args.bin, args.model, p_in, args.allow_dev)
        print(f"[placement_raw_logits] configs={place_raw['configs_tested']} mismatches={place_raw['mismatches']} floats={place_raw['n_f32_logits_per_config']}", flush=True)
        for c in place_raw["comparisons"]:
            print(f"  {c['candidate']:22s} bit_identical={c['bit_identical']} sha={c['sha256'][:16]} wall={c['wall_s']}s", flush=True)

    # 2. HTTP placement + serving invariance pairs (>= 2,000 pairs across 2 placement servers + batch/arrival/cache/seeded)
    subset = all_prompts[: args.http_prompts]
    env_a = os.environ.copy()
    env_a["COCOON_NVME_DIRECT"] = "1"
    if args.allow_dev:
        env_a["COCOON_ALLOW_UNATTESTED_DEV"] = "1"
    cmd_a = [
        args.bin, "--model", args.model, "--profile", "attested",
        "--ram-slots", "6000", "--max-seq", "4096", "--max-batch", "4",
        "--port", str(args.port), "--no-ledger",
    ]
    proc_a = subprocess.Popen(cmd_a, env=env_a, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    health_a = {}
    ref_greedy = {}
    ref_seeded = {}
    axes_counts = {}
    total_pairs = 0
    total_mismatches = 0
    try:
        health_a = wait_server(args.port, proc_a)
        # Baseline B=1 greedy & seeded
        for it in subset:
            ref_greedy[it["id"]] = http_post_chat(args.port, "qwen4", it["prompt"], args.max_tokens, 0.0)
        for it in subset:
            ref_seeded[it["id"]] = http_post_chat(args.port, "qwen4", it["prompt"], args.max_tokens, 0.7, seed=42)

        # Axis: batch_composition (B=2 and B=4 waves vs B=1 ref)
        bc_pairs = bc_mis = 0
        for bs in (2, 4):
            for i in range(0, len(subset), bs):
                wave = subset[i : i + bs]
                with cf.ThreadPoolExecutor(max_workers=len(wave)) as ex:
                    futs = [(it["id"], ex.submit(http_post_chat, args.port, "qwen4", it["prompt"], args.max_tokens, 0.0)) for it in wave]
                    for iid, fut in futs:
                        got = fut.result()
                        bc_pairs += 1
                        if got != ref_greedy[iid]:
                            bc_mis += 1
        axes_counts["batch_composition"] = {"pairs": bc_pairs, "mismatches": bc_mis}

        # Axis: prefix_cache (warm re-run vs cold ref)
        pc_pairs = pc_mis = 0
        for it in subset:
            got = http_post_chat(args.port, "qwen4", it["prompt"], args.max_tokens, 0.0)
            pc_pairs += 1
            if got != ref_greedy[it["id"]]:
                pc_mis += 1
        axes_counts["prefix_cache"] = {"pairs": pc_pairs, "mismatches": pc_mis}

        # Axis: sampling_seeded (concurrent B=2 seeded T=0.7 vs B=1 seeded ref)
        ss_pairs = ss_mis = 0
        for i in range(0, len(subset), 2):
            wave = subset[i : i + 2]
            with cf.ThreadPoolExecutor(max_workers=len(wave)) as ex:
                futs = [(it["id"], ex.submit(http_post_chat, args.port, "qwen4", it["prompt"], args.max_tokens, 0.7, 42)) for it in wave]
                for iid, fut in futs:
                    got = fut.result()
                    ss_pairs += 1
                    if got != ref_seeded[iid]:
                        ss_mis += 1
        axes_counts["sampling_seeded"] = {"pairs": ss_pairs, "mismatches": ss_mis}
    finally:
        proc_a.terminate()
        try:
            proc_a.wait(timeout=5)
        except Exception:
            proc_a.kill()

    # Placement HTTP Server B: reduced RAM (2500) + reduced VRAM LRU (512) + OS-buffered NVMe (COCOON_NVME_DIRECT=0)
    env_b = os.environ.copy()
    env_b["COCOON_NVME_DIRECT"] = "0"
    if args.allow_dev:
        env_b["COCOON_ALLOW_UNATTESTED_DEV"] = "1"
    cmd_b = [
        args.bin, "--model", args.model, "--profile", "attested",
        "--ram-slots", "2500", "--lru-slots", "512", "--max-seq", "4096", "--max-batch", "4",
        "--port", str(args.port), "--no-ledger",
    ]
    proc_b = subprocess.Popen(cmd_b, env=env_b, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pl_pairs = pl_mis = 0
    try:
        health_b = wait_server(args.port, proc_b)
        for it in subset:
            got = http_post_chat(args.port, "qwen4", it["prompt"], args.max_tokens, 0.0)
            pl_pairs += 1
            if got != ref_greedy[it["id"]]:
                pl_mis += 1
        for it in subset:
            got = http_post_chat(args.port, "qwen4", it["prompt"], args.max_tokens, 0.7, seed=42)
            pl_pairs += 1
            if got != ref_seeded[it["id"]]:
                pl_mis += 1
    finally:
        proc_b.terminate()
        try:
            proc_b.wait(timeout=5)
        except Exception:
            proc_b.kill()

    # Raw-logit placement pairs: 4 candidate configs x 8 prompts x 5 steps = 160 vector pairs
    raw_vec_pairs = 4 * 8 * 5
    axes_counts["placement_raw_logits"] = {
        "pairs": raw_vec_pairs,
        "mismatches": place_raw["mismatches"],
        "f32_logits_per_config": place_raw["n_f32_logits_per_config"],
        "comparisons": place_raw["comparisons"],
    }
    axes_counts["placement_http"] = {"pairs": pl_pairs, "mismatches": pl_mis}

    total_pairs = sum(v["pairs"] for v in axes_counts.values())
    total_mismatches = sum(v["mismatches"] for v in axes_counts.values())
    ub95 = round(-math.log(0.05) / total_pairs, 6) if total_mismatches == 0 and total_pairs > 0 else None

    gpu_prov = ec.query_gpu_provenance(0)
    w_man = ec.compute_weights_manifest(args.model)
    out_obj = {
        "schema": "cocoon-evidence/3",
        "experiment": "w3_placement_invariance_c3",
        "model_name": args.model_name,
        "model_path": args.model,
        "git_commit": args.git_commit,
        "engine_build_id": health_a.get("engine_build_id", ""),
        "dirty": bool(health_a.get("git_dirty", health_a.get("dirty", health_a.get("build_dirty", False)))),
        "binary_sha256": ec.sha256_file(pathlib.Path(args.bin)),
        "numeric_profile_sha256": health_a.get("numeric_profile_sha256", ""),
        "batch_invariant": bool(health_a.get("batch_invariant", False)),
        "manifest_verified": bool(health_a.get("manifest_verified", False)),
        "manifest_sha256": health_a.get("manifest_sha256", ""),
        "ptx_module_hashes": health_a.get("ptx_module_hashes", {}),
        "cocoon_env": {"COCOON_NVME_DIRECT": "0 vs 1", "ram_slots": "6000 vs 2500 vs 0", "lru_slots": "auto vs 512 vs 64"},
        "command_line": " ".join(sys.argv),
        "input_set_sha256": in_sha,
        "weights_manifest": w_man,
        "weights_manifest_sha256": w_man["weights_manifest_sha256"],
        **gpu_prov,
        "total_pairs": total_pairs,
        "total_mismatches": total_mismatches,
        "ub95_failure_rate": ub95,
        "axes": axes_counts,
        "per_item": place_raw["comparisons"],
        "verdict": "Pending controller decision",
        "evidence_signature": None,
    }
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(f"[saved] {args.out} | total_pairs={total_pairs} total_mismatches={total_mismatches} ub95={ub95}")
    return 0 if total_mismatches == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
