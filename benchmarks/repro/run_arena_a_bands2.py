#!/usr/bin/env python3
"""Amendment 7 (A2/B1/B2/B4/H1/H2) Arena A bands-2 Alternating Fresh-Start H2H Runner (Schema v3).

Runs strictly alternating fresh-start rounds (default 9 rounds x 3 reps/metric, order flips
each round) comparing Kvark Cocoon (Core edition for B=1/TTFT, Enterprise edition for B=8/32/64
and 64x2K burst) against stock vLLM (and/or SGLang) on the same H200/H100 GPU.

Records per-engine B1 records (version/commit, binary/image digest, launch command, weights size
and bits per weight, VRAM used, GPU utilization during decode), `cold_first_request` per round,
and exact `cocoon-gates/bands-2` paired intervals and states.

Strictly unsigned (`evidence_signature: null`, `verdict: "Pending controller decision"`, Rule R2).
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
import urllib.parse

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evidence_common as ec
import run_arena_a_h2h_c3 as a3


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_sh(cmd: str, check: bool = False, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, check=check, timeout=timeout)


def query_gpu_mem_mib(gpu_index: int) -> int:
    r = run_sh(f"nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i {gpu_index}")
    try:
        return int(r.stdout.strip().splitlines()[0].strip())
    except Exception:
        return -1


def snapshot_host_state(own_gpu_index: int) -> dict:
    """Amendment 8 D4: Record utilization and power of all GPUs plus host CPU load at round start/end."""
    gpus = []
    foreign_active = False
    r = run_sh(
        "nvidia-smi --query-gpu=index,utilization.gpu,power.draw,memory.used --format=csv,noheader,nounits",
        timeout=15,
    )
    for ln in r.stdout.strip().splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 4:
            try:
                idx = int(parts[0])
                util = int(float(parts[1]))
                pwr = round(float(parts[2]), 1)
                mem = int(float(parts[3]))
                gpus.append({"index": idx, "util_pct": util, "power_w": pwr, "mem_mib": mem})
                if idx != own_gpu_index and (util >= 5 or mem >= 1024):
                    foreign_active = True
            except Exception:
                pass
    loadavg = list(os.getloadavg()) if hasattr(os, "getloadavg") else []
    cpu_util_pct = None
    try:
        def _read_stat():
            with open("/proc/stat", "r", encoding="utf-8") as f:
                toks = [int(x) for x in f.readline().split()[1:]]
            idle = toks[3] + (toks[4] if len(toks) > 4 else 0)
            return idle, sum(toks)
        i0, t0 = _read_stat()
        time.sleep(0.2)
        i1, t1 = _read_stat()
        dt = max(1, t1 - t0)
        cpu_util_pct = round(100.0 * (1.0 - (i1 - i0) / dt), 1)
    except Exception:
        pass
    return {
        "utc": utc_now(),
        "gpus": gpus,
        "other_gpu_active": foreign_active,
        "host_loadavg_1_5_15": [round(x, 2) for x in loadavg],
        "host_cpu_util_pct": cpu_util_pct,
    }


def parse_prompt_lengths_arg(spec: str, skip_32k: bool) -> list[tuple[str, int]]:
    """Amendment 8 E: Parse --prompt-lengths (e.g. '2K,8K,32K' or '3000,11000,24000') into (label, n_lines)."""
    if not spec:
        return [("2K", 78), ("8K", 315)] + ([] if skip_32k else [("32K", 1264)])
    out: list[tuple[str, int]] = []
    # Empirically make_unique_prompt produces ~25.7 tokens per dossier line
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        up = tok.upper()
        if up == "2K":
            out.append(("2K", 78))
        elif up == "8K":
            out.append(("8K", 315))
        elif up == "32K":
            out.append(("32K", 1264))
        else:
            if up.endswith("K"):
                n_toks = int(round(float(up[:-1]) * 1024))
                lbl = up
            else:
                n_toks = int(tok)
                lbl = f"{n_toks}t"
            n_lines = max(1, int(round(n_toks / 25.7)))
            out.append((lbl, n_lines))
    return out


def sample_gpu_util(gpu_index: int, stop_ev: threading.Event, out_samples: list[int]) -> None:
    while not stop_ev.is_set():
        r = run_sh(f"nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i {gpu_index}", timeout=10)
        try:
            out_samples.append(int(r.stdout.strip().splitlines()[0].strip()))
        except Exception:
            pass
        stop_ev.wait(0.25)


def wait_health(port: int, timeout_s: float = 300.0) -> tuple[bool, dict]:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            st, body = a3.http_json(f"http://127.0.0.1:{port}", "GET", "/health", timeout=5.0)
            if st == 200:
                return True, body if isinstance(body, dict) else {}
        except Exception:
            pass
        time.sleep(1.5)
    return False, {}


def get_first_model_id(port: int, fallback: str) -> str:
    try:
        st, body = a3.http_json(f"http://127.0.0.1:{port}", "GET", "/v1/models", timeout=10.0)
        if st == 200 and isinstance(body, dict) and body.get("data"):
            return str(body["data"][0]["id"])
    except Exception:
        pass
    return fallback


def stop_proc_and_container(proc: subprocess.Popen | None, container_name: str | None) -> None:
    if container_name:
        run_sh(f"docker rm -f {container_name} >/dev/null 2>&1 || true", timeout=60)
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.wait(timeout=5)
    time.sleep(2.0)


def measure_cold_first_request(base_url: str, model_id: str) -> dict:
    r = a3.sse_chat_request(
        base_url,
        model_id,
        [{"role": "user", "content": "Reply with one word: ready."}],
        max_tokens=8,
        timeout=180.0,
    )
    return {
        "ttft_ms": round(float(r["ttft_ms"]), 3),
        "wall_ms": round((float(r["t_end"]) - float(r["t0"])) * 1000.0, 3),
        "completion_tokens": int(r.get("gen_tokens", 0)),
    }


def measure_subset(
    base_url: str,
    model_id: str,
    gpu_index: int,
    reps: int,
    batches: list[int],
    ttft_lens: list[tuple[str, int]],
    do_burst_64x2k: bool,
    round_idx: int,
    engine_tag: str,
) -> dict:
    res: dict = {"decode": {}, "ttft": {}, "burst_64x2k": None, "gpu_util_samples": []}
    stop_ev = threading.Event()
    util_samples: list[int] = []
    th = threading.Thread(target=sample_gpu_util, args=(gpu_index, stop_ev, util_samples), daemon=True)
    th.start()
    try:
        for b in batches:
            step_vals = []
            for rep in range(reps):
                a3.reset_prefix_cache(base_url)
                prompts = [
                    [{"role": "user", "content": a3.make_unique_prompt(f"DEC-R{round_idx}-{engine_tag}-B{b}-P{rep}", i, 3)}]
                    for i in range(b)
                ]
                if b == 1:
                    r = a3.sse_chat_request(base_url, model_id, prompts[0], max_tokens=128)
                    step_vals.append(float(r["tpot_ms"]))
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=b) as ex:
                        futs = [ex.submit(a3.sse_chat_request, base_url, model_id, p, 128) for p in prompts]
                        outs = [f.result() for f in futs]
                    step_vals.append(statistics.median([float(x["tpot_ms"]) for x in outs]))
            res["decode"][f"B={b}"] = {
                "round_median_ms": round(statistics.median(step_vals), 4),
                "reps_ms": [round(x, 4) for x in step_vals],
            }

        for lbl, n_lines in ttft_lens:
            vals = []
            for rep in range(reps):
                a3.reset_prefix_cache(base_url)
                msg = [{"role": "user", "content": a3.make_unique_prompt(f"TTFT-R{round_idx}-{engine_tag}-{lbl}-P{rep}", rep, n_lines)}]
                r = a3.sse_chat_request(base_url, model_id, msg, max_tokens=1)
                vals.append(float(r["ttft_ms"]))
            res["ttft"][lbl] = {
                "round_median_ms": round(statistics.median(vals), 3),
                "reps_ms": [round(x, 3) for x in vals],
            }

        if do_burst_64x2k:
            walls = []
            p50s = []
            for rep in range(reps):
                a3.reset_prefix_cache(base_url)
                prompts = [
                    [{"role": "user", "content": a3.make_unique_prompt(f"BURST-R{round_idx}-{engine_tag}-P{rep}", i, 78)}]
                    for i in range(64)
                ]
                t0 = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=64) as ex:
                    futs = [ex.submit(a3.sse_chat_request, base_url, model_id, p, 64) for p in prompts]
                    outs = [f.result() for f in futs]
                walls.append(time.perf_counter() - t0)
                p50s.append(statistics.median([float(x["ttft_ms"]) for x in outs]))
            res["burst_64x2k"] = {
                "wall_median_s": round(statistics.median(walls), 4),
                "wall_reps_s": [round(x, 4) for x in walls],
                "ttft_p50_median_ms": round(statistics.median(p50s), 3),
                "ttft_p50_reps_ms": [round(x, 3) for x in p50s],
            }
    finally:
        stop_ev.set()
        th.join(timeout=5.0)
    res["gpu_util_samples"] = util_samples
    res["gpu_util_median_pct"] = round(statistics.median(util_samples), 1) if util_samples else None
    return res


def score_bands_v2(ours: list[float], theirs: list[float], margin: float = 0.02) -> dict:
    assert len(ours) == len(theirs) and len(ours) >= 5
    n = len(ours)
    paired = [o / t for o, t in zip(ours, theirs)]
    sp = sorted(paired)
    ratio = statistics.median(sp)
    if n >= 21:
        lo, hi = sp[5], sp[-6]
    elif n >= 9:
        lo, hi = sp[1], sp[-2]
    else:
        lo, hi = sp[0], sp[-1]
    ours_stab = max(ours) / max(min(ours), 1e-12)
    theirs_stab = max(theirs) / max(min(theirs), 1e-12)
    unstable = (ours_stab > 1.10) or (theirs_stab > 1.10)
    if unstable:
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
        "rounds": n,
        "ours_median": round(statistics.median(ours), 4),
        "theirs_median": round(statistics.median(theirs), 4),
        "ratio": round(ratio, 4),
        "interval": [round(lo, 4), round(hi, 4)],
        "state": state,
        "ours_max_min": round(ours_stab, 4),
        "theirs_max_min": round(theirs_stab, 4),
        "ours_rounds": [round(x, 4) for x in ours],
        "theirs_rounds": [round(x, 4) for x in theirs],
        "paired_ratios": [round(x, 4) for x in paired],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-license", default="Apache-2.0")
    ap.add_argument("--model-revision", default="")
    ap.add_argument("--gpu-index", type=int, required=True)
    ap.add_argument("--port", type=int, default=18951)
    ap.add_argument("--cocoon-core-bin", required=True)
    ap.add_argument("--cocoon-ent-bin", required=True)
    ap.add_argument("--comparator", choices=("vllm", "sglang"), default="vllm")
    ap.add_argument("--vllm-image", default="vllm/vllm-openai:nightly")
    ap.add_argument("--vllm-extra-args", default="")
    ap.add_argument("--max-seq", type=int, default=40960)
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--reps-per-round", type=int, default=3)
    ap.add_argument("--startup-timeout", type=float, default=420.0)
    ap.add_argument("--skip-burst", action="store_true")
    ap.add_argument("--skip-32k", action="store_true")
    ap.add_argument("--prompt-lengths", default="", help="Amendment 8 E: comma-separated prompt lengths (e.g. '2K,8K,32K' or '3000,11500,24000')")
    ap.add_argument("--batch-sizes", default="1,8,32,64", help="Amendment 8 E: comma-separated decode batch sizes (e.g. '1,8,32,64' or '3,19,48')")
    ap.add_argument("--quantization-class", default="FP8 weights (BF16 dense + FP8 MoE/linear, FP8 KV)")
    ap.add_argument("--bits-per-weight", type=float, default=8.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir = out_path.parent / (out_path.stem + "_rounds")
    work_dir.mkdir(parents=True, exist_ok=True)

    # Check GPU is free before starting
    mem0 = query_gpu_mem_mib(args.gpu_index)
    if mem0 > 150:
        raise RuntimeError(f"ABORT: GPU {args.gpu_index} is busy ({mem0} MiB used)")

    gpu_prov = ec.query_gpu_provenance(args.gpu_index)
    w_manifest = ec.compute_weights_manifest(args.model_path)
    w_bytes = int(w_manifest.get("total_bytes") or sum(int(f.get("bytes", 0)) for f in w_manifest.get("files", [])))

    # Inspect comparator image digest and version
    comp = args.comparator
    img_dig = run_sh(f"docker image inspect --format '{{{{index .RepoDigests 0}}}}' {args.vllm_image}").stdout.strip()
    if not img_dig:
        img_dig = run_sh(f"docker image inspect --format '{{{{.Id}}}}' {args.vllm_image}").stdout.strip()
    ver_mod = "sglang" if comp == "sglang" else "vllm"
    vllm_ver = run_sh(
        f"docker run --rm --entrypoint python3 {args.vllm_image} -c 'import {ver_mod}; print({ver_mod}.__version__)'"
    ).stdout.strip()

    ttft_lens = parse_prompt_lengths_arg(args.prompt_lengths, args.skip_32k)
    decode_batches = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    core_batches = [b for b in decode_batches if b == 1]
    ent_batches = [b for b in decode_batches if b != 1]
    base_url = f"http://127.0.0.1:{args.port}"
    cname = f"arena_a_b2_{comp}_g{args.gpu_index}_{args.port}"
    jit_cache = pathlib.Path("/tmp/vllm_jit_cache")
    jit_cache.mkdir(parents=True, exist_ok=True)

    core_cmd = [
        args.cocoon_core_bin, "--model", args.model_path, "--profile", "attested",
        "--host", "127.0.0.1", "--port", str(args.port),
        "--max-seq", str(args.max_seq), "--no-ledger",
    ]
    ent_cmd = [
        args.cocoon_ent_bin, "--model", args.model_path, "--profile", "attested",
        "--host", "127.0.0.1", "--port", str(args.port),
        "--max-seq", str(args.max_seq), "--max-batch", str(args.max_batch), "--no-ledger",
    ]
    mount_root = "/models" if str(args.model_path).startswith("/models/") else str(pathlib.Path(args.model_path).parent)
    extra_toks = [x for x in args.vllm_extra_args.split() if x] if args.vllm_extra_args else []
    if comp == "sglang":
        vllm_cmd = [
            "docker", "run", "--rm", "--name", cname, "--network", "host",
            "--gpus", f"device={args.gpu_index}", "--ipc=host",
            "-v", f"{mount_root}:{mount_root}:ro",
            "-v", f"{jit_cache}:/root/.cache",
            args.vllm_image,
            "python3", "-m", "sglang.launch_server",
            "--model-path", args.model_path,
            "--host", "127.0.0.1", "--port", str(args.port),
            "--context-length", str(args.max_seq),
            "--max-running-requests", str(args.max_batch),
            "--mem-fraction-static", "0.88",
        ] + extra_toks
    else:
        vllm_cmd = [
            "docker", "run", "--rm", "--name", cname, "--network", "host",
            "--gpus", f"device={args.gpu_index}", "--ipc=host",
            "-v", f"{mount_root}:{mount_root}:ro",
            "-v", f"{jit_cache}:/root/.cache",
            args.vllm_image,
            "--model", args.model_path,
            "--host", "127.0.0.1", "--port", str(args.port),
            "--max-model-len", str(args.max_seq),
            "--max-num-seqs", str(args.max_batch),
            "--enable-prefix-caching",
            "--gpu-memory-utilization", "0.90",
        ] + extra_toks

    rounds_data = []
    cocoon_core_health: dict = {}
    cocoon_ent_health: dict = {}
    vram_records = {"cocoon_core": [], "cocoon_ent": [], "vllm": []}
    util_records = {"cocoon_core": [], "cocoon_ent": [], "vllm": []}

    for rnd in range(args.rounds):
        rfile = work_dir / f"round_{rnd:02d}.json"
        if rfile.is_file():
            rd = json.loads(rfile.read_text(encoding="utf-8"))
            rounds_data.append(rd)
            if rd.get("cocoon_core_health"):
                cocoon_core_health = rd["cocoon_core_health"]
            if rd.get("cocoon_ent_health"):
                cocoon_ent_health = rd["cocoon_ent_health"]
            if rd.get("cocoon", {}).get("core_vram_mib") is not None:
                vram_records["cocoon_core"].append(rd["cocoon"]["core_vram_mib"])
            if rd.get("cocoon", {}).get("ent_vram_mib") is not None:
                vram_records["cocoon_ent"].append(rd["cocoon"]["ent_vram_mib"])
            if rd.get("vllm", {}).get("vram_mib") is not None:
                vram_records["vllm"].append(rd["vllm"]["vram_mib"])
            if rd.get("cocoon", {}).get("core_gpu_util_pct") is not None:
                util_records["cocoon_core"].append(rd["cocoon"]["core_gpu_util_pct"])
            if rd.get("cocoon", {}).get("ent_gpu_util_pct") is not None:
                util_records["cocoon_ent"].append(rd["cocoon"]["ent_gpu_util_pct"])
            if rd.get("vllm", {}).get("gpu_util_pct") is not None:
                util_records["vllm"].append(rd["vllm"]["gpu_util_pct"])
            print(f"[RESUME] round {rnd + 1}/{args.rounds} loaded from {rfile.name}", flush=True)
            continue

        order = ["cocoon", "vllm"] if (rnd % 2 == 0) else ["vllm", "cocoon"]
        print(f"\n=== bands-2 Round {rnd + 1}/{args.rounds} order={order} (GPU {args.gpu_index}) ===", flush=True)
        rd: dict = {
            "round": rnd,
            "order": order,
            "utc": utc_now(),
            "host_start": snapshot_host_state(args.gpu_index),
            "cocoon": {},
            "vllm": {},
        }

        for eng in order:
            if eng == "cocoon":
                # Part 1: Core binary for B=1 + TTFT 2K/8K/32K (Amendment 7 H1/H2)
                env_c = os.environ.copy()
                env_c["CUDA_VISIBLE_DEVICES"] = str(args.gpu_index)
                log_c = (work_dir / f"r{rnd:02d}_cocoon_core.log").open("w", encoding="utf-8")
                proc = subprocess.Popen(core_cmd, env=env_c, stdout=log_c, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    ok, h_core = wait_health(args.port, 300.0)
                    if not ok:
                        raise RuntimeError(f"cocoon_core failed health on round {rnd}")
                    cocoon_core_health = h_core
                    rd["cocoon_core_health"] = h_core
                    vram_c = query_gpu_mem_mib(args.gpu_index)
                    vram_records["cocoon_core"].append(vram_c)
                    mid = get_first_model_id(args.port, args.model_name)
                    cold_c = measure_cold_first_request(base_url, mid)
                    sub_core = measure_subset(
                        base_url, mid, args.gpu_index, args.reps_per_round,
                        core_batches, ttft_lens, False, rnd, "cocoon_core",
                    )
                    if sub_core["gpu_util_median_pct"] is not None:
                        util_records["cocoon_core"].append(sub_core["gpu_util_median_pct"])
                    rd["cocoon"]["core_cold_first_request"] = cold_c
                    rd["cocoon"]["core_vram_mib"] = vram_c
                    rd["cocoon"]["core_gpu_util_pct"] = sub_core["gpu_util_median_pct"]
                    rd["cocoon"]["decode"] = dict(sub_core["decode"])
                    rd["cocoon"]["ttft"] = dict(sub_core["ttft"])
                finally:
                    stop_proc_and_container(proc, None)
                    log_c.close()

                # Part 2: Enterprise binary for B=8/32/64 + 64x2K burst (Amendment 7 H1/H2)
                log_e = (work_dir / f"r{rnd:02d}_cocoon_ent.log").open("w", encoding="utf-8")
                proc = subprocess.Popen(ent_cmd, env=env_c, stdout=log_e, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    ok, h_ent = wait_health(args.port, 300.0)
                    if not ok:
                        raise RuntimeError(f"cocoon_ent failed health on round {rnd}")
                    cocoon_ent_health = h_ent
                    rd["cocoon_ent_health"] = h_ent
                    vram_e = query_gpu_mem_mib(args.gpu_index)
                    vram_records["cocoon_ent"].append(vram_e)
                    mid = get_first_model_id(args.port, args.model_name)
                    cold_e = measure_cold_first_request(base_url, mid)
                    sub_ent = measure_subset(
                        base_url, mid, args.gpu_index, args.reps_per_round,
                        ent_batches, [], not args.skip_burst, rnd, "cocoon_ent",
                    )
                    if sub_ent["gpu_util_median_pct"] is not None:
                        util_records["cocoon_ent"].append(sub_ent["gpu_util_median_pct"])
                    rd["cocoon"]["ent_cold_first_request"] = cold_e
                    rd["cocoon"]["ent_vram_mib"] = vram_e
                    rd["cocoon"]["ent_gpu_util_pct"] = sub_ent["gpu_util_median_pct"]
                    rd["cocoon"]["decode"].update(sub_ent["decode"])
                    rd["cocoon"]["burst_64x2k"] = sub_ent["burst_64x2k"]
                finally:
                    stop_proc_and_container(proc, None)
                    log_e.close()
            else:
                run_sh(f"docker rm -f {cname} >/dev/null 2>&1 || true")
                log_v = (work_dir / f"r{rnd:02d}_vllm.log").open("w", encoding="utf-8")
                proc = subprocess.Popen(vllm_cmd, stdout=log_v, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    ok, _ = wait_health(args.port, args.startup_timeout)
                    if not ok:
                        raise RuntimeError(f"{comp} failed health on round {rnd} (timeout={args.startup_timeout}s)")
                    vram_v = query_gpu_mem_mib(args.gpu_index)
                    vram_records["vllm"].append(vram_v)
                    mid = get_first_model_id(args.port, args.model_path)
                    cold_v = measure_cold_first_request(base_url, mid)
                    sub_v = measure_subset(
                        base_url, mid, args.gpu_index, args.reps_per_round,
                        decode_batches, ttft_lens, not args.skip_burst, rnd, "vllm",
                    )
                    if sub_v["gpu_util_median_pct"] is not None:
                        util_records["vllm"].append(sub_v["gpu_util_median_pct"])
                    rd["vllm"]["cold_first_request"] = cold_v
                    rd["vllm"]["vram_mib"] = vram_v
                    rd["vllm"]["gpu_util_pct"] = sub_v["gpu_util_median_pct"]
                    rd["vllm"]["decode"] = sub_v["decode"]
                    rd["vllm"]["ttft"] = sub_v["ttft"]
                    rd["vllm"]["burst_64x2k"] = sub_v["burst_64x2k"]
                finally:
                    stop_proc_and_container(proc, cname)
                    log_v.close()

        rd["host_end"] = snapshot_host_state(args.gpu_index)
        rfile.write_text(json.dumps(rd, indent=2) + "\n", encoding="utf-8")
        rounds_data.append(rd)
        b_first = f"B={decode_batches[0]}" if decode_batches else None
        b_last = f"B={decode_batches[-1]}" if decode_batches else None
        t_first = ttft_lens[0][0] if ttft_lens else None
        summary_parts = []
        if b_first and b_first in rd["cocoon"]["decode"]:
            summary_parts.append(f"{b_first}={rd['cocoon']['decode'][b_first]['round_median_ms']:.2f} vs {rd['vllm']['decode'][b_first]['round_median_ms']:.2f} ms")
        if b_last and b_last != b_first and b_last in rd["cocoon"]["decode"]:
            summary_parts.append(f"{b_last}={rd['cocoon']['decode'][b_last]['round_median_ms']:.2f} vs {rd['vllm']['decode'][b_last]['round_median_ms']:.2f} ms")
        if t_first and t_first in rd["cocoon"]["ttft"]:
            summary_parts.append(f"TTFT_{t_first}={rd['cocoon']['ttft'][t_first]['round_median_ms']:.1f} vs {rd['vllm']['ttft'][t_first]['round_median_ms']:.1f} ms")
        print(f"[R{rnd + 1}] " + " | ".join(summary_parts), flush=True)

    # Aggregate bands-2 cells across all rounds
    bands_v2: dict = {}
    for b in decode_batches:
        k = f"B={b}"
        ours = [float(r["cocoon"]["decode"][k]["round_median_ms"]) for r in rounds_data]
        theirs = [float(r["vllm"]["decode"][k]["round_median_ms"]) for r in rounds_data]
        bands_v2[f"decode_b{b}_tpot_vs_{comp}"] = score_bands_v2(ours, theirs)
    for lbl, _ in ttft_lens:
        ours = [float(r["cocoon"]["ttft"][lbl]["round_median_ms"]) for r in rounds_data]
        theirs = [float(r["vllm"]["ttft"][lbl]["round_median_ms"]) for r in rounds_data]
        bands_v2[f"ttft_{lbl.lower()}_vs_{comp}"] = score_bands_v2(ours, theirs)
    if not args.skip_burst:
        ours_w = [float(r["cocoon"]["burst_64x2k"]["wall_median_s"]) for r in rounds_data]
        theirs_w = [float(r["vllm"]["burst_64x2k"]["wall_median_s"]) for r in rounds_data]
        bands_v2[f"burst_64x2k_wall_vs_{comp}"] = score_bands_v2(ours_w, theirs_w)
        ours_p = [float(r["cocoon"]["burst_64x2k"]["ttft_p50_median_ms"]) for r in rounds_data]
        theirs_p = [float(r["vllm"]["burst_64x2k"]["ttft_p50_median_ms"]) for r in rounds_data]
        bands_v2[f"ttft_p50_b64_vs_{comp}"] = score_bands_v2(ours_p, theirs_p)

    # Row-level summary counts
    states = [v["state"] for v in bands_v2.values()]
    state_counts = {s: states.count(s) for s in ("ahead", "tie", "behind", "unresolved", "unstable")}

    gate_ratios = {k: v["ratio"] for k, v in bands_v2.items()}
    core_sha = ec.sha256_file(pathlib.Path(args.cocoon_core_bin))
    ent_sha = ec.sha256_file(pathlib.Path(args.cocoon_ent_bin))

    core_vram = int(statistics.median(vram_records["cocoon_core"])) if vram_records["cocoon_core"] else None
    ent_vram = int(statistics.median(vram_records["cocoon_ent"])) if vram_records["cocoon_ent"] else None
    vllm_vram = int(statistics.median(vram_records["vllm"])) if vram_records["vllm"] else None
    core_util = round(statistics.median(util_records["cocoon_core"]), 1) if util_records["cocoon_core"] else None
    ent_util = round(statistics.median(util_records["cocoon_ent"]), 1) if util_records["cocoon_ent"] else None
    vllm_util = round(statistics.median(util_records["vllm"]), 1) if util_records["vllm"] else None

    engine_records = {
        "cocoon_core": {
            "engine": "cocoon",
            "edition": "core",
            "cargo_features": [],
            "version": cocoon_core_health.get("version", "0.9.0-beta"),
            "git_commit": cocoon_core_health.get("git_commit", ""),
            "binary_sha256": core_sha,
            "launch_command": " ".join(core_cmd),
            "weights_path": args.model_path,
            "weights_bytes": w_bytes,
            "weights_size_bytes": w_bytes,
            "bits_per_weight": args.bits_per_weight,
            "vram_used_mib": core_vram,
            "gpu_util_pct": core_util,
            "load_report": {
                "placement": "all_layers_vram",
                "vram_used_mib": core_vram,
                "gpu_util_median_pct": core_util,
                "edition": "core",
            },
        },
        "cocoon_ent": {
            "engine": "cocoon",
            "edition": "enterprise",
            "cargo_features": ["enterprise"],
            "version": cocoon_ent_health.get("version", "0.9.0-beta"),
            "git_commit": cocoon_ent_health.get("git_commit", ""),
            "binary_sha256": ent_sha,
            "launch_command": " ".join(ent_cmd),
            "weights_path": args.model_path,
            "weights_bytes": w_bytes,
            "weights_size_bytes": w_bytes,
            "bits_per_weight": args.bits_per_weight,
            "vram_used_mib": ent_vram,
            "gpu_util_pct": ent_util,
            "load_report": {
                "placement": "all_layers_vram",
                "vram_used_mib": ent_vram,
                "gpu_util_median_pct": ent_util,
                "edition": "enterprise",
            },
        },
        comp: {
            "engine": comp,
            "version": vllm_ver,
            "image": args.vllm_image,
            "image_digest": img_dig,
            "binary_sha256": img_dig,
            "launch_command": " ".join(vllm_cmd),
            "weights_path": args.model_path,
            "weights_bytes": w_bytes,
            "weights_size_bytes": w_bytes,
            "bits_per_weight": args.bits_per_weight,
            "vram_used_mib": vllm_vram,
            "gpu_util_pct": vllm_util,
            "load_report": {
                "placement": "all_layers_vram",
                "vram_used_mib": vllm_vram,
                "gpu_util_median_pct": vllm_util,
                "image_digest": img_dig,
            },
        },
    }

    input_spec_str = json.dumps(
        {
            "generator": "run_arena_a_h2h_c3.make_unique_prompt",
            "decode_batches": decode_batches,
            "decode_lines": 3,
            "decode_max_tokens": 128,
            "ttft_lens": ttft_lens,
            "burst_64x2k": not args.skip_burst,
            "rounds": args.rounds,
            "reps_per_round": args.reps_per_round,
        },
        sort_keys=True,
    )
    input_set_sha256 = hashlib.sha256(input_spec_str.encode("utf-8")).hexdigest()
    shared_host = any(
        bool((r.get("host_start") or {}).get("other_gpu_active"))
        or bool((r.get("host_end") or {}).get("other_gpu_active"))
        for r in rounds_data
    )

    doc = {
        "schema": "cocoon-evidence/3",
        "experiment": "h2h_arena_a_bands2_c3",
        "bands_schema": "cocoon-gates/bands-2",
        "bands_gate_file": "benchmarks/gates_bands_v2.toml",
        "rounds": args.rounds,
        "reps_per_round": args.reps_per_round,
        "model_name": args.model_name,
        "model_path": args.model_path,
        "model_license": args.model_license,
        "model_revision": args.model_revision,
        "input_set_sha256": input_set_sha256,
        "weights_manifest": w_manifest,
        "weights_manifest_sha256": w_manifest["weights_manifest_sha256"],
        "quantization_class": args.quantization_class,
        "speculation": "off",
        "speculative_decoding": "off (MTP=0 on both engines)",
        "workload_class": "prose_synthetic_dossier",
        "interconnect_topology": "single_gpu (in-house H200 NVL bridge-group host)",
        "http_client": "python3 http.client.HTTPConnection + resp.readline() (identical for Cocoon and vLLM)",
        "git_commit": cocoon_ent_health.get("git_commit", ""),
        "engine_build_id": cocoon_ent_health.get("engine_build_id", ""),
        "dirty": bool(cocoon_ent_health.get("git_dirty", False)),
        "binary_sha256": ent_sha,
        "core_binary_sha256": core_sha,
        "numeric_profile_sha256": cocoon_ent_health.get("numeric_profile_sha256", ""),
        "ptx_module_hashes": cocoon_ent_health.get("ptx_module_hashes", {}),
        "batch_invariant": bool(cocoon_ent_health.get("batch_invariant", False)),
        "manifest_verified": cocoon_ent_health.get("manifest_verified", False),
        "manifest_sha256": cocoon_ent_health.get("manifest_sha256", ""),
        "cocoon_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("COCOON_")},
        "command_line": "python3 benchmarks/repro/run_arena_a_bands2.py " + " ".join(sys.argv[1:]),
        "comparator": comp,
        "comparator_version": vllm_ver,
        "comparator_image_digest": img_dig,
        "comparator_command": " ".join(vllm_cmd),
        "engine_records": engine_records,
        "cocoon_core_health": cocoon_core_health,
        "cocoon_ent_health": cocoon_ent_health,
        "bands_v2": bands_v2,
        "bands_v2_state_counts": state_counts,
        "gate_ratios": gate_ratios,
        "per_round": rounds_data,
        "per_item": rounds_data,
        "evidence_signature": None,
        "verdict": "Pending controller decision",
        "utc_timestamp": utc_now(),
    }
    gpu_prov["scoreboard_eligible"] = (not gpu_prov["power_limited"]) and (not gpu_prov["x1_link"])
    if shared_host:
        gpu_prov.setdefault("eligibility_labels", [])
        if "shared_host" not in gpu_prov["eligibility_labels"]:
            gpu_prov["eligibility_labels"].append("shared_host")
    doc["shared_host"] = shared_host
    doc.update(gpu_prov)

    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== DONE bands-2 ({args.rounds} rounds): {out_path} ===", flush=True)
    print("STATE COUNTS:", state_counts, flush=True)
    for k, v in bands_v2.items():
        print(f"  {k:28s}: ratio={v['ratio']:.4f} interval={v['interval']} state={v['state']} (ours={v['ours_median']} vs theirs={v['theirs_median']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
