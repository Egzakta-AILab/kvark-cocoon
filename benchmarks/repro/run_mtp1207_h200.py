#!/usr/bin/env python3
"""Work Order #3, Amendment 2 & 3: Qwen4-35B-A3B-FP8 Updated 1207 MTP Head-to-Head.

Evaluates the updated HuggingFace 2026-12-07/08 MTP weights (revision 96ea0a8503,
shards model-00031..00033-of-00033.safetensors) across:
  - cocoon_mtp1, cocoon_mtp2, cocoon_mtp3
  - cocoon_gov_df2_mtp2 (DFlash2 + new 1207 MTP2 multi-drafter governor)
  - vllm_mtp3_1207 (vllm/vllm-openai:qwen4)
  - sglang_nextn3_1207 (lmsysorg/sglang:qwen4)

Measures 5 repeated runs per (dec_mode, task_type, batch_size) cell for valid
Amendment 3 A1 three-state verdict bands (`runs_min = 5`, `band <= 0.03`).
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
import re
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evidence_common as ec


def docker_image_digest(image: str) -> str:
    try:
        out = subprocess.check_output(
            ["docker", "inspect", "--format", "{{index .RepoDigests 0}}", image],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    try:
        return subprocess.check_output(
            ["docker", "inspect", "--format", "{{.Id}}", image],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def nvidia_smi_info(gpu: int) -> dict:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={gpu}",
            "--query-gpu=name,driver_version,pcie.link.gen.current,pcie.link.width.current,power.limit,power.default_limit",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip().splitlines()[0]
    p = [x.strip() for x in out.split(",")]
    procs = subprocess.check_output(
        ["nvidia-smi", f"--id={gpu}", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    return {
        "gpu_index": gpu,
        "gpu_model": p[0],
        "driver_version": p[1],
        "gpu_pcie_link_gen": int(p[2]),
        "gpu_pcie_link_width": int(p[3]),
        "gpu_power_limit_w": float(p[4]),
        "gpu_default_power_limit_w": float(p[5]),
        "other_gpu_processes": procs or "none",
    }


def http_get_text(port: int, path: str, timeout: float = 10.0) -> str:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("GET", path)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    conn.close()
    if resp.status >= 400:
        raise RuntimeError(f"GET {path} -> {resp.status}")
    return raw


def http_post_empty(port: int, path: str, timeout: float = 30.0) -> None:
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        conn.request("POST", path)
        resp = conn.getresponse()
        resp.read()
        conn.close()
    except Exception:
        pass


def sse_chat(port: int, model: str, prompt: str, max_tokens: int, temp: float, seed: int, timeout: float = 240.0) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "enable_thinking": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    raw = json.dumps(body).encode("utf-8")
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("POST", "/v1/chat/completions", raw, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", errors="replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {err[:300]}")
    ttft_ms = None
    n_chunks = 0
    completion_tokens = 0
    while True:
        ln = resp.readline()
        if not ln:
            break
        s = ln.decode("utf-8", errors="replace").strip()
        if not s.startswith("data:"):
            continue
        pl = s[5:].strip()
        if pl == "[DONE]":
            break
        try:
            obj = json.loads(pl)
        except Exception:
            continue
        u = obj.get("usage")
        if isinstance(u, dict) and u.get("completion_tokens"):
            completion_tokens = int(u["completion_tokens"])
        chs = obj.get("choices") or []
        if not chs:
            continue
        delta = chs[0].get("delta") or {}
        if delta.get("content") or delta.get("reasoning_content"):
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            n_chunks += 1
    conn.close()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if ttft_ms is None:
        ttft_ms = wall_ms
    n_tok = completion_tokens if completion_tokens > 0 else n_chunks
    dec_ms = max(0.0, wall_ms - ttft_ms)
    tpot_ms = dec_ms / max(1, n_tok - 1) if n_tok > 1 else dec_ms
    return {"ttft_ms": ttft_ms, "wall_ms": wall_ms, "tpot_ms": tpot_ms, "n_tok": n_tok, "n_chunks": n_chunks}


def parse_spec_metrics(port: int, engine_kind: str) -> dict:
    if engine_kind == "cocoon":
        try:
            return json.loads(http_get_text(port, "/v1/spec_stats", timeout=5.0))
        except Exception:
            return {}
    try:
        txt = http_get_text(port, "/metrics", timeout=5.0)
    except Exception:
        return {}
    out = {}
    for pat, key in [
        (r"vllm:spec_decode_num_drafts\{[^}]*\}\s+([0-9.eE+-]+)", "drafts"),
        (r"vllm:spec_decode_num_accepted_tokens\{[^}]*\}\s+([0-9.eE+-]+)", "accepted"),
        (r"vllm:spec_decode_num_draft_tokens\{[^}]*\}\s+([0-9.eE+-]+)", "draft_tokens"),
        (r"sglang:spec_accept_length\{[^}]*\}\s+([0-9.eE+-]+)", "sglang_al"),
    ]:
        m = re.search(pat, txt)
        if m:
            out[key] = float(m.group(1))
    return out


def bench_endpoint(port: int, engine_kind: str, model: str, prompts_by_cat: dict, reps: int, max_new: int) -> dict:
    # Warmup
    _ = sse_chat(port, model, "Write a short function to compute factorial.", 16, 0.0, 42)
    cells = {}
    for dec, temp in (("greedy", 0.0), ("seeded", 0.7)):
        for cat in ("code", "structured_tool", "prose", "long_context"):
            n_b1 = 8 if cat == "long_context" else 16
            n_b8 = 8 if cat == "long_context" else 16
            prs = prompts_by_cat[cat]
            for b, n_req in ((1, n_b1), (8, n_b8)):
                rep_tpots = []
                rep_aggs = []
                rep_als = []
                for r in range(reps):
                    if engine_kind == "cocoon":
                        http_post_empty(port, "/reset_prefix_cache")
                    elif engine_kind == "vllm":
                        http_post_empty(port, "/reset_prefix_cache")
                    elif engine_kind == "sglang":
                        http_post_empty(port, "/flush_cache")
                    st0 = parse_spec_metrics(port, engine_kind)
                    sub = prs[:n_req]
                    t0 = time.perf_counter()
                    if b == 1:
                        outs = [sse_chat(port, model, p, max_new, temp, 42 + r * 100 + i) for i, p in enumerate(sub)]
                    else:
                        with concurrent.futures.ThreadPoolExecutor(max_workers=b) as ex:
                            futs = [ex.submit(sse_chat, port, model, p, max_new, temp, 42 + r * 100 + i) for i, p in enumerate(sub)]
                            outs = [f.result() for f in futs]
                    wall_s = time.perf_counter() - t0
                    st1 = parse_spec_metrics(port, engine_kind)
                    tot_tok = sum(o["n_tok"] for o in outs)
                    rep_tpots.append(statistics.median([o["tpot_ms"] for o in outs]))
                    rep_aggs.append(tot_tok / max(wall_s, 1e-6))
                    # Compute accepted length delta
                    al = None
                    if engine_kind == "cocoon":
                        d_cyc = (st1.get("total_cycles", 0) or 0) - (st0.get("total_cycles", 0) or 0)
                        d_tok = (st1.get("total_emitted_tokens", 0) or 0) - (st0.get("total_emitted_tokens", 0) or 0)
                        if d_cyc > 0:
                            al = d_tok / d_cyc
                        else:
                            d_mc = (st1.get("mtp_cycles", 0) or 0) - (st0.get("mtp_cycles", 0) or 0)
                            d_mt = (st1.get("mtp_accepted_tokens", 0) or 0) - (st0.get("mtp_accepted_tokens", 0) or 0)
                            if d_mc > 0:
                                al = 1.0 + d_mt / d_mc
                    elif engine_kind == "vllm":
                        dd = (st1.get("drafts", 0) or 0) - (st0.get("drafts", 0) or 0)
                        da = (st1.get("accepted", 0) or 0) - (st0.get("accepted", 0) or 0)
                        if dd > 0:
                            al = 1.0 + da / dd
                    elif engine_kind == "sglang":
                        al = st1.get("sglang_al")
                    if al is not None:
                        rep_als.append(al)

                med = statistics.median(rep_tpots)
                rng = max(rep_tpots) - min(rep_tpots)
                al_m = statistics.median(rep_als) if rep_als else None
                ck = f"{dec}:{cat}:B{b}"
                cells[ck] = {
                    "median_tpot_ms": round(med, 3),
                    "range_ms": round(rng, 3),
                    "rel_range": round(rng / max(med, 1e-6), 4),
                    "reps_tpot_ms": [round(x, 3) for x in rep_tpots],
                    "median_agg_tok_s": round(statistics.median(rep_aggs), 1),
                    "accepted_len": round(al_m, 3) if al_m is not None else None,
                    "n_prompts_per_rep": n_req,
                    "reps": reps,
                }
                al_s = f"AL={al_m:.3f}" if al_m is not None else "AL=n/a"
                print(
                    f"  [{ck:26s}] med={med:.3f}ms rng={rng:.3f}ms ({rng/max(med,1e-6)*100:.1f}%) "
                    f"agg={statistics.median(rep_aggs):.1f} tok/s {al_s}",
                    flush=True,
                )
    final_stats = parse_spec_metrics(port, engine_kind)
    return {"cells": cells, "final_spec_stats": final_stats}


def wait_ready(port: int, timeout_s: float = 300.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            txt = http_get_text(port, "/health", timeout=3.0)
            return json.loads(txt) if txt.strip().startswith("{") else {"status": "ok"}
        except Exception:
            time.sleep(1.0)
    raise RuntimeError(f"Endpoint on port {port} timed out after {timeout_s}s")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cocoon-bin", required=True)
    ap.add_argument("--model-dir", default="/models/kvark-data/2.0/qwen4-35b-a3b/base-fp8-mtp1207")
    ap.add_argument("--dflash2-dir", default="/models/dflash2-qwen4-35b-a3b")
    ap.add_argument("--mix-jsonl", default="/tmp/spec_mix_s0/spec_mix_s0_800.jsonl")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--port", type=int, default=18940)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--act-gran", default="b32", help="COCOON_FP8_ACT_GRAN value (e.g. b32 or b128)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    prompts_by_cat = {"code": [], "structured_tool": [], "prose": [], "long_context": []}
    mix_p = pathlib.Path(args.mix_jsonl)
    for ln in mix_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        c = obj.get("task_type") or obj.get("category")
        if c in prompts_by_cat:
            prompts_by_cat[c].append(obj["prompt"])

    gpu_prov = ec.query_gpu_provenance(args.gpu)
    gpu_prov["scoreboard_eligible"] = (not gpu_prov["power_limited"]) and (not gpu_prov["x1_link"])
    w_manifest = ec.compute_weights_manifest(args.model_dir)
    dflash_manifest = ec.compute_weights_manifest(args.dflash2_dir) if pathlib.Path(args.dflash2_dir).exists() else None
    vllm_digest = docker_image_digest("vllm/vllm-openai:qwen4")
    sglang_digest = docker_image_digest("lmsysorg/sglang:qwen4")
    bin_sha = sha256_file(pathlib.Path(args.cocoon_bin))
    mix_sha = sha256_file(mix_p)
    mtp_shards = {}
    for s in ("model-00031-of-00033.safetensors", "model-00032-of-00033.safetensors", "model-00033-of-00033.safetensors"):
        sp = pathlib.Path(args.model_dir) / s
        if sp.exists():
            mtp_shards[s] = sha256_file(sp)

    modes_out = {}
    first_health = {}

    def save_ckpt():
        doc = {
            "schema": "cocoon-evidence/3",
            "experiment": "spec_mtp1207_h2h_h200_c3",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "utc_timestamp": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model_name": "Qwen4-35B-A3B-FP8 (HF rev 96ea0a8503, 2026-12-07 MTP update)",
            "model_path": args.model_dir,
            "weights_manifest": w_manifest,
            "weights_manifest_sha256": w_manifest["weights_manifest_sha256"],
            "dflash2_weights_manifest_sha256": dflash_manifest["weights_manifest_sha256"] if dflash_manifest else None,
            "mtp_1207_shard_sha256": mtp_shards,
            "http_client": "python3 http.client.HTTPConnection + resp.readline() + stream_options.include_usage (completion_tokens)",
            "comparator_image_digest": vllm_digest,
            "comparator_image_digests": {
                "vllm/vllm-openai:qwen4": vllm_digest,
                "lmsysorg/sglang:qwen4": sglang_digest,
            },
            "git_commit": first_health.get("git_commit", ""),
            "engine_build_id": first_health.get("engine_build_id", ""),
            "dirty": first_health.get("dirty", first_health.get("git_dirty", False)),
            "binary_sha256": bin_sha,
            "numeric_profile_sha256": first_health.get("numeric_profile_sha256", ""),
            "ptx_module_hashes": first_health.get("ptx_module_hashes", {}),
            "cocoon_env": {
                "COCOON_FP8_ACT_GRAN": args.act_gran,
                "model_dir": args.model_dir,
                "mtp_update": "2026-12-07-96ea0a8503",
            },
            "command_line": " ".join(sys.argv),
            "input_set_sha256": mix_sha,
            **gpu_prov,
            "modes": modes_out,
            "per_item": [{"mode": k, "cells": v["cells"]} for k, v in modes_out.items()],
            "verdict": "Pending controller decision",
            "evidence_signature": None,
        }
        pathlib.Path(args.out).write_text(json.dumps(doc, indent=2), encoding="utf-8")

    # 1. Cocoon modes on updated 1207 MTP weights
    base_env = {"COCOON_FP8_ACT_GRAN": args.act_gran} if args.act_gran else {}
    cocoon_specs = [
        ("cocoon_mtp1_1207", {**base_env, "COCOON_QWEN4_MTP": "1"}),
        ("cocoon_mtp2_1207", {**base_env, "COCOON_QWEN4_MTP": "2"}),
        ("cocoon_mtp3_1207", {**base_env, "COCOON_QWEN4_MTP": "3"}),
        ("cocoon_gov_df2_mtp2_1207", {
            **base_env,
            "COCOON_QWEN4_MTP": "2",
            "COCOON_DFLASH2_DIR": args.dflash2_dir,
            "COCOON_DFLASH2_GOVERNOR": "1",
        }),
    ]
    for mname, extra_env in cocoon_specs:
        print(f"\n=== [{mname}] Starting Cocoon on GPU {args.gpu} port {args.port} ===", flush=True)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        env.pop("COCOON_DFLASH2_DIR", None)
        env.pop("COCOON_DFLASH2_GOVERNOR", None)
        env.update(extra_env)
        cmd = [
            args.cocoon_bin,
            "--model", args.model_dir,
            "--profile", "attested",
            "--max-batch", "64",
            "--max-seq", "40960",
            "--port", str(args.port),
            "--no-ledger",
        ]
        logp = pathlib.Path(f"/tmp/mtp1207_{mname}.log")
        with logp.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            try:
                t0 = time.perf_counter()
                h = wait_ready(args.port, timeout_s=180.0)
                boot_s = time.perf_counter() - t0
                if not first_health:
                    first_health = h
                print(f"  [{mname}] READY in {boot_s:.1f}s | profile={h.get('numeric_profile_sha256','')[:12]}", flush=True)
                res = bench_endpoint(args.port, "cocoon", "qwen4", prompts_by_cat, args.reps, args.max_new)
                res["boot_s"] = round(boot_s, 2)
                res["health"] = h
                modes_out[mname] = res
                save_ckpt()
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
                time.sleep(2)

    # 2. vLLM MTP-3 on updated 1207 MTP weights
    cname_v = f"cocoon_mtp1207_vllm_g{args.gpu}"
    subprocess.run(["docker", "rm", "-f", cname_v], capture_output=True)
    vcmd = [
        "docker", "run", "-d", "--name", cname_v,
        "--gpus", f"device={args.gpu}", "--shm-size", "32g", "--ipc=host",
        "-p", f"127.0.0.1:{args.port}:{args.port}",
        "-v", "/model<local-models>/models:ro",
        "vllm/vllm-openai:qwen4",
        "--model", args.model_dir, "--served-model-name", "qwen4",
        "--host", "0.0.0.0", "--port", str(args.port),
        "--kv-cache-dtype", "fp8_e4m3", "--gpu-memory-utilization", "0.88",
        "--max-model-len", "40960", "--trust-remote-code",
        "--speculative-config", '{"method":"mtp","num_speculative_tokens":3}',
    ]
    print(f"\n=== [vllm_mtp3_1207] Starting vLLM MTP-3 on GPU {args.gpu} ===", flush=True)
    try:
        t0 = time.perf_counter()
        subprocess.check_call(vcmd)
        wait_ready(args.port, timeout_s=300.0)
        boot_s = time.perf_counter() - t0
        print(f"  [vllm_mtp3_1207] READY in {boot_s:.1f}s", flush=True)
        res = bench_endpoint(args.port, "vllm", "qwen4", prompts_by_cat, args.reps, args.max_new)
        res["boot_s"] = round(boot_s, 2)
        modes_out["vllm_mtp3_1207"] = res
        save_ckpt()
    finally:
        subprocess.run(["docker", "rm", "-f", cname_v], capture_output=True)
        time.sleep(3)

    # 3. SGLang NEXTN-3 on updated 1207 MTP weights
    cname_s = f"cocoon_mtp1207_sglang_g{args.gpu}"
    subprocess.run(["docker", "rm", "-f", cname_s], capture_output=True)
    scmd = [
        "docker", "run", "-d", "--name", cname_s,
        "--gpus", f"device={args.gpu}", "--shm-size", "32g", "--ipc=host",
        "-p", f"127.0.0.1:{args.port}:{args.port}",
        "-v", "/model<local-models>/models:ro",
        "lmsysorg/sglang:qwen4",
        "python3", "-m", "sglang.launch_server",
        "--model-path", args.model_dir, "--served-model-name", "qwen4",
        "--host", "0.0.0.0", "--port", str(args.port),
        "--kv-cache-dtype", "fp8_e4m3", "--mem-fraction-static", "0.86",
        "--context-length", "40960", "--enable-metrics", "--trust-remote-code",
        "--speculative-algorithm", "NEXTN", "--speculative-num-steps", "3",
        "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "4",
    ]
    print(f"\n=== [sglang_nextn3_1207] Starting SGLang NEXTN-3 on GPU {args.gpu} ===", flush=True)
    try:
        t0 = time.perf_counter()
        subprocess.check_call(scmd)
        wait_ready(args.port, timeout_s=360.0)
        boot_s = time.perf_counter() - t0
        print(f"  [sglang_nextn3_1207] READY in {boot_s:.1f}s", flush=True)
        res = bench_endpoint(args.port, "sglang", "qwen4", prompts_by_cat, args.reps, args.max_new)
        res["boot_s"] = round(boot_s, 2)
        modes_out["sglang_nextn3_1207"] = res
        save_ckpt()
    finally:
        subprocess.run(["docker", "rm", "-f", cname_s], capture_output=True)

    print(f"\n=== MTP1207 H2H COMPLETE -> {args.out} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
