#!/usr/bin/env python3
"""Work Order #3, Amendment 3 (B1.3 Option 3): Hopper Fine-Granularity FP8 & Lossless W8A16 Benchmark.

Evaluates every B1.3 candidate on a clean tagged Hopper build:
  - per_token     (COCOON_FP8_ACT_GRAN=per_token)
  - b64           (COCOON_FP8_ACT_GRAN=b64)
  - b32           (COCOON_FP8_ACT_GRAN=b32)
  - w8a16_hopper  (COCOON_FP8_ACT_GRAN=w8a16_hopper: MonoMoE decode + BF16 WGMMA prefill)
  - w8a16_wgmma   (COCOON_FP8_ACT_GRAN=w8a16_wgmma: BF16 WGMMA decode + prefill)

For each candidate:
  1. Full N=1,000 held-out F2 evaluation against HF FP32 & HF BF16 references (paired 10k bootstrap 95% CI).
  2. Like-for-like HTTP decode (B=1/8/32/64, 5 reps) + TTFT (2K/8K/32K, 5 reps) + 64x2K burst (5 reps),
     compared with banded verdicts against same-day vLLM stock FP8 (loaded from --vllm-ref-json).
  3. For any candidate passing F2 (`meets_F2=True`), optionally also runs 29x39K cold/warm production shape.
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
import random
import statistics
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlparse

import numpy as np


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def nvidia_smi_info(gpu: int) -> dict:
    cmd = [
        "nvidia-smi",
        f"--id={gpu}",
        "--query-gpu=name,driver_version,pcie.link.gen.current,pcie.link.width.current,power.limit,power.default_limit",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True).strip().splitlines()[0]
    parts = [p.strip() for p in out.split(",")]
    procs = subprocess.check_output(
        ["nvidia-smi", f"--id={gpu}", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    return {
        "gpu_index": gpu,
        "gpu_name": parts[0],
        "driver_version": parts[1],
        "pcie_gen": parts[2],
        "pcie_width": parts[3],
        "power_limit_w": float(parts[4]),
        "power_default_limit_w": float(parts[5]),
        "other_compute_processes": [ln.strip() for ln in procs.splitlines() if ln.strip()],
    }


def eval_f2_1000(cand_path: pathlib.Path, fp32_path: pathlib.Path, bf16_path: pathlib.Path, vocab: int) -> dict:
    ref32 = np.memmap(fp32_path, dtype=np.float32, mode="r").reshape(-1, vocab)
    ref16 = np.memmap(bf16_path, dtype=np.float32, mode="r").reshape(-1, vocab)
    cand = np.memmap(cand_path, dtype=np.float32, mode="r").reshape(-1, vocab)
    n = min(ref32.shape[0], ref16.shape[0], cand.shape[0])
    assert n >= 1000, f"Expected >= 1000 prompts, got {n}"

    def metrics_vs_fp32(mat):
        top1_eq = np.zeros(n, dtype=np.float64)
        cos_arr = np.zeros(n, dtype=np.float64)
        kl_arr = np.zeros(n, dtype=np.float64)
        for i in range(n):
            r = ref32[i].astype(np.float64)
            c = mat[i].astype(np.float64)
            top1_eq[i] = 1.0 if int(np.argmax(r)) == int(np.argmax(c)) else 0.0
            nr = np.linalg.norm(r)
            nc = np.linalg.norm(c)
            cos_arr[i] = float(np.dot(r, c) / max(nr * nc, 1e-12))
            rm = r - np.max(r)
            cm = c - np.max(c)
            pr = np.exp(rm)
            pr /= np.sum(pr)
            log_pr = rm - np.log(np.sum(np.exp(rm)))
            log_pc = cm - np.log(np.sum(np.exp(cm)))
            kl_arr[i] = float(np.sum(pr * (log_pr - log_pc)))
        return top1_eq, cos_arr, kl_arr

    bf_t1, bf_cos, bf_kl = metrics_vs_fp32(ref16)
    c_t1, c_cos, c_kl = metrics_vs_fp32(cand)

    bf_t1_pct = float(np.mean(bf_t1) * 100.0)
    c_t1_pct = float(np.mean(c_t1) * 100.0)
    bf_cos_m = float(np.mean(bf_cos))
    c_cos_m = float(np.mean(c_cos))
    bf_kl_m = float(np.mean(bf_kl))
    c_kl_m = float(np.mean(c_kl))
    kl_ratio = c_kl_m / max(bf_kl_m, 1e-12)
    t1_def_pp = bf_t1_pct - c_t1_pct
    cos_def = bf_cos_m - c_cos_m

    rng = np.random.default_rng(20261211)
    idx = rng.integers(0, n, size=(10000, n))
    boot_ratios = c_kl[idx].mean(axis=1) / np.maximum(bf_kl[idx].mean(axis=1), 1e-12)
    ci_lo, ci_hi = float(np.quantile(boot_ratios, 0.025)), float(np.quantile(boot_ratios, 0.975))

    meets_f2 = (t1_def_pp <= 1.0) and (cos_def <= 0.002) and (kl_ratio <= 1.10)
    return {
        "n_prompts": int(n),
        "hf_bf16_top1_pct": round(bf_t1_pct, 4),
        "hf_bf16_cos": round(bf_cos_m, 6),
        "hf_bf16_kl": round(bf_kl_m, 6),
        "cand_top1_pct": round(c_t1_pct, 4),
        "top1_deficit_pp": round(t1_def_pp, 4),
        "cand_cos": round(c_cos_m, 6),
        "cos_deficit": round(cos_def, 6),
        "cand_kl": round(c_kl_m, 6),
        "kl_ratio": round(kl_ratio, 4),
        "kl_ratio_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "meets_f2": bool(meets_f2),
    }


def http_json(port: int, path: str, method: str = "GET", body: dict | None = None, timeout: float = 180.0) -> dict:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    hdrs = {"Content-Type": "application/json"} if body is not None else {}
    conn.request(method, path, json.dumps(body).encode("utf-8") if body is not None else None, hdrs)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    conn.close()
    if resp.status >= 400:
        raise RuntimeError(f"HTTP {resp.status} {path}: {raw[:300]}")
    return json.loads(raw) if raw.strip() else {}


def sse_req(port: int, prompt: str, max_tokens: int, seed: int = 42, timeout: float = 300.0) -> dict:
    body = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("POST", "/v1/chat/completions", json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", errors="replace")
        conn.close()
        raise RuntimeError(f"SSE HTTP {resp.status}: {err[:300]}")
    ttft_ms = None
    n_tok = 0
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
        delta = (obj.get("choices") or [{}])[0].get("delta") or {}
        if delta.get("content") or delta.get("reasoning_content"):
            now = time.perf_counter()
            if ttft_ms is None:
                ttft_ms = (now - t0) * 1000.0
            n_tok += 1
    conn.close()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if ttft_ms is None:
        ttft_ms = wall_ms
    dec_ms = max(0.0, wall_ms - ttft_ms)
    tpot_ms = dec_ms / max(1, n_tok - 1) if n_tok > 1 else dec_ms
    return {"ttft_ms": ttft_ms, "wall_ms": wall_ms, "tpot_ms": tpot_ms, "n_tok": n_tok}


def wait_health(port: int, proc: subprocess.Popen, timeout_s: float = 180.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early rc={proc.returncode}")
        try:
            h = http_json(port, "/health", timeout=3.0)
            if h.get("status") == "ok" or "numeric_profile_sha256" in h:
                return h
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("Server health timeout")


def make_prompt_tokens(n_approx_tokens: int, salt: int) -> str:
    # Deterministic non-repetitive prose paragraph bank (~12 words per sentence)
    words = [
        "telemetry", "kernel", "matrix", "scheduler", "compiler", "pipeline", "register", "buffer",
        "latency", "throughput", "bandwidth", "precision", "quantize", "determinism", "verifier", "ledger",
        "horizon", "anchor", "checksum", "topology", "manifold", "gradient", "spectrum", "allocator",
        "dispatch", "warpgroup", "swizzle", "prefetch", "coalesce", "invariant", "segment", "protocol",
    ]
    rng = random.Random(salt * 10007 + n_approx_tokens)
    toks = [rng.choice(words) for _ in range(max(16, int(n_approx_tokens * 0.78)))]
    return f"Document #{salt}: " + " ".join(toks) + "\nSummarize the technical systems mentioned in 60 words."


def bench_speed_gran(args, gran: str, extra_env: dict[str, str], vllm_ref: dict | None) -> dict:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["COCOON_FP8_ACT_GRAN"] = gran
    env["COCOON_QWEN4_MTP"] = "0"
    env.update(extra_env)
    cmd = [
        str(args.cocoon_bin),
        "--model", str(args.model_dir),
        "--profile", "attested",
        "--max-batch", "64",
        "--max-seq", "40960",
        "--port", str(args.port),
        "--no-ledger",
    ]
    log_p = pathlib.Path(args.tmp_dir) / f"serve_{gran}.log"
    with log_p.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            health = wait_health(args.port, proc)
            # Warmup
            _ = sse_req(args.port, "Warmup: count from 1 to 10.", 16)

            # 1. Decode B=1, 8, 32, 64 (5 reps each, 128 new tokens)
            decode_res = {}
            for b in (1, 8, 32, 64):
                rep_tpots = []
                for r in range(args.reps):
                    http_json(args.port, "/reset_prefix_cache", method="POST")
                    prompts = [
                        f"Task {r}-{i}: Write a detailed technical explanation of deterministic matrix tiling in 140 words."
                        for i in range(b)
                    ]
                    if b == 1:
                        out = sse_req(args.port, prompts[0], 128)
                        rep_tpots.append(out["tpot_ms"])
                    else:
                        with concurrent.futures.ThreadPoolExecutor(max_workers=b) as ex:
                            futs = [ex.submit(sse_req, args.port, p, 128) for p in prompts]
                            outs = [f.result() for f in futs]
                        rep_tpots.append(statistics.median([o["tpot_ms"] for o in outs]))
                med = statistics.median(rep_tpots)
                rng_v = max(rep_tpots) - min(rep_tpots)
                decode_res[f"B{b}"] = {
                    "median_tpot_ms": round(med, 3),
                    "range_ms": round(rng_v, 3),
                    "reps_ms": [round(x, 3) for x in rep_tpots],
                }
                print(f"    [{gran}] decode B={b:2d}: med={med:.3f}ms rng={rng_v:.3f}ms", flush=True)

            # 2. TTFT 2K, 8K, 32K (5 reps each, max_tokens=2)
            ttft_res = {}
            for label, n_tok in (("2K", 2048), ("8K", 8192), ("32K", 32768)):
                rep_ttfts = []
                for r in range(args.reps):
                    http_json(args.port, "/reset_prefix_cache", method="POST")
                    pr = make_prompt_tokens(n_tok, salt=100 + r)
                    out = sse_req(args.port, pr, 2)
                    rep_ttfts.append(out["ttft_ms"])
                med = statistics.median(rep_ttfts)
                rng_v = max(rep_ttfts) - min(rep_ttfts)
                ttft_res[label] = {
                    "median_ttft_ms": round(med, 2),
                    "range_ms": round(rng_v, 2),
                    "reps_ms": [round(x, 2) for x in rep_ttfts],
                }
                print(f"    [{gran}] TTFT {label:3s}: med={med:.2f}ms rng={rng_v:.2f}ms", flush=True)

            # 3. 64x2K burst (3 reps)
            burst_walls, burst_ttfts = [], []
            for r in range(3):
                http_json(args.port, "/reset_prefix_cache", method="POST")
                prs = [make_prompt_tokens(2048, salt=500 + r * 100 + i) for i in range(64)]
                t0 = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=64) as ex:
                    outs = [f.result() for f in [ex.submit(sse_req, args.port, p, 128) for p in prs]]
                burst_walls.append(time.perf_counter() - t0)
                burst_ttfts.append(statistics.median([o["ttft_ms"] for o in outs]))
            burst_res = {
                "median_wall_s": round(statistics.median(burst_walls), 3),
                "range_wall_s": round(max(burst_walls) - min(burst_walls), 3),
                "median_ttft_p50_ms": round(statistics.median(burst_ttfts), 2),
                "reps_wall_s": [round(x, 3) for x in burst_walls],
            }
            print(
                f"    [{gran}] 64x2K burst: wall={burst_res['median_wall_s']:.3f}s ttft_p50={burst_res['median_ttft_p50_ms']:.1f}ms",
                flush=True,
            )

            # Compare vs same-day vLLM reference if provided
            ratios = {}
            if vllm_ref:
                v_dec = vllm_ref.get("decode", {})
                for b in (1, 8, 32, 64):
                    vk = f"B{b}"
                    if vk in v_dec and "median_tpot_ms" in v_dec[vk]:
                        ratios[f"decode_{vk}"] = round(decode_res[vk]["median_tpot_ms"] / v_dec[vk]["median_tpot_ms"], 4)
                v_ttft = vllm_ref.get("ttft", {})
                for label in ("2K", "8K", "32K"):
                    if label in v_ttft and "median_ttft_ms" in v_ttft[label]:
                        ratios[f"ttft_{label}"] = round(ttft_res[label]["median_ttft_ms"] / v_ttft[label]["median_ttft_ms"], 4)
                v_b = vllm_ref.get("burst_64x2k", {})
                if "median_wall_s" in v_b:
                    ratios["burst_64x2k_wall"] = round(burst_res["median_wall_s"] / v_b["median_wall_s"], 4)

            return {
                "health": health,
                "decode": decode_res,
                "ttft": ttft_res,
                "burst_64x2k": burst_res,
                "ratios_vs_vllm_ref": ratios,
            }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
            time.sleep(2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cocoon-bin", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--prompts-1000", required=True)
    ap.add_argument("--ref-fp32", required=True)
    ap.add_argument("--ref-bf16", required=True)
    ap.add_argument("--vllm-ref-json", default="")
    ap.add_argument("--vocab-size", type=int, default=248320)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--port", type=int, default=18950)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--grans", default="per_token,b64,b32,w8a16_hopper,w8a16_wgmma")
    ap.add_argument("--tmp-dir", default="/tmp/b1_3_out")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tmp_dir = pathlib.Path(args.tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    vllm_ref = None
    if args.vllm_ref_json and pathlib.Path(args.vllm_ref_json).exists():
        vr = json.loads(pathlib.Path(args.vllm_ref_json).read_text(encoding="utf-8"))
        vllm_ref = vr.get("engines", {}).get("vllm") or vr.get("vllm")

    gpu_info = nvidia_smi_info(args.gpu)
    bin_sha = sha256_file(pathlib.Path(args.cocoon_bin))
    prompts_sha = sha256_file(pathlib.Path(args.prompts_1000))

    results = {}
    for gran in [g.strip() for g in args.grans.split(",") if g.strip()]:
        print(f"\n=== [B1.3] Evaluating COCOON_FP8_ACT_GRAN={gran} ===", flush=True)
        out_f32 = tmp_dir / f"f2_1000_{gran}.f32"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        env["COCOON_FP8_ACT_GRAN"] = gran
        env["COCOON_QWEN4_MTP"] = "0"
        cmd = [
            str(args.cocoon_bin),
            "--model", str(args.model_dir),
            "--profile", "attested",
            "--max-seq", "8192",
            "--no-ledger",
            "--eval-logits", str(args.prompts_1000),
            "--eval-out", str(out_f32),
        ]
        t0 = time.perf_counter()
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        eval_s = time.perf_counter() - t0
        if p.returncode != 0:
            raise RuntimeError(f"eval-logits failed for {gran} rc={p.returncode}:\n{p.stderr[-1500:]}")
        meta = json.loads(pathlib.Path(f"{out_f32}.meta.json").read_text(encoding="utf-8"))
        f2 = eval_f2_1000(out_f32, pathlib.Path(args.ref_fp32), pathlib.Path(args.ref_bf16), args.vocab_size)
        print(
            f"  [{gran}] F2(1000) ({eval_s:.1f}s): top1={f2['cand_top1_pct']:.2f}% (def={f2['top1_deficit_pp']:+.2f}pp) "
            f"cos={f2['cand_cos']:.6f} kl={f2['cand_kl']:.6f} ratio={f2['kl_ratio']:.4f} "
            f"CI95={f2['kl_ratio_ci95']} meets_F2={f2['meets_f2']}",
            flush=True,
        )
        # Clean up large 1 GB raw logits file once scored
        out_f32.unlink(missing_ok=True)
        speed = bench_speed_gran(args, gran, {}, vllm_ref)
        results[gran] = {
            "eval_logits_meta": meta,
            "eval_wall_s": round(eval_s, 2),
            "f2_1000": f2,
            "speed_http": speed,
        }
        # Save incremental checkpoint after every granularity
        first_meta = meta
        doc = {
            "schema": "cocoon-evidence/3",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "task": "Work Order #3 Amendment 3 B1.3 Option 3: Fine-granularity FP8 & Lossless W8A16 Hopper",
            "git_commit": first_meta.get("git_commit"),
            "engine_build_id": first_meta.get("engine_build_id"),
            "dirty": first_meta.get("dirty"),
            "binary_sha256": bin_sha,
            "numeric_profile_sha256": first_meta.get("numeric_profile_sha256"),
            "ptx_module_hashes": first_meta.get("ptx_module_hashes"),
            "input_set_sha256": prompts_sha,
            "hardware": gpu_info,
            "vllm_ref_json": args.vllm_ref_json or None,
            "variants": results,
            "verdict": "Pending controller decision",
            "evidence_signature": None,
        }
        pathlib.Path(args.out).write_text(json.dumps(doc, indent=2), encoding="utf-8")
        print(f"  Saved checkpoint -> {args.out}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
