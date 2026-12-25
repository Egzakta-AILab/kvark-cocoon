#!/usr/bin/env python3
"""Arena A Gemma-4-31B-IT bands-2 (9 alternating rounds x 3 reps) + I1 on H200 GPU 0 solo.

Strictly uses GPU 0 only (Amendment 8 D solo rule; GPUs 1-7 untouched).
Measures Cocoon cycle3-r48 (attested BF16 Hopper 4-stage WGMMA) vs vLLM nightly BF16
and attempts SGLang latest BF16 (recording either full 9-round bands-2 or exact load error).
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
import statistics
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evidence_common as ec  # noqa: E402


MODEL_DIR = "/models/gemma-4-31b-it"
PORT_COCOON = 18931
PORT_COMP = 18932
SHORT_PROMPT = [
    {
        "role": "user",
        "content": (
            "Explain the mathematical intuition behind rotary positional embeddings and how "
            "proportional rotation works in long-context transformers."
        ),
    }
]
LONG_2K_PROMPT = [
    {
        "role": "user",
        "content": (
            "The quick brown fox jumps over the lazy dog while verifying deterministic attention "
            "matrices across floating-point pipelines. " * 110
            + "\nSummarize the main theme in one paragraph."
        ),
    }
]


def sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def gpu_meta(gpu_id: int) -> dict:
    q = sh(
        f"nvidia-smi -i {gpu_id} "
        "--query-gpu=name,driver_version,pcie.link.gen.current,pcie.link.gen.max,"
        "pcie.link.width.current,pcie.link.width.max,power.limit,power.default_limit "
        "--format=csv,noheader"
    )
    p = [x.strip() for x in q.split(",")]
    apps = sh(
        f"nvidia-smi -i {gpu_id} --query-compute-apps=pid,process_name,used_memory --format=csv,noheader"
    )
    pw = float(p[6].split()[0]) if len(p) > 6 and p[6][0].isdigit() else None
    pd = float(p[7].split()[0]) if len(p) > 7 and p[7][0].isdigit() else None
    return {
        "gpu_model": p[0] if len(p) > 0 else "unknown",
        "driver_version": p[1] if len(p) > 1 else "unknown",
        "gpu_pcie_link_gen": int(p[2]) if len(p) > 2 and p[2].isdigit() else None,
        "gpu_pcie_link_gen_max": int(p[3]) if len(p) > 3 and p[3].isdigit() else None,
        "gpu_pcie_link_width": int(p[4]) if len(p) > 4 and p[4].isdigit() else None,
        "gpu_pcie_link_width_max": int(p[5]) if len(p) > 5 and p[5].isdigit() else None,
        "gpu_power_limit_w": pw,
        "gpu_default_power_limit_w": pd,
        "power_limited": (pw is not None and pd is not None and pw + 1.0 < pd),
        "x1_link": (len(p) > 4 and p[4].isdigit() and int(p[4]) <= 1),
        "other_gpu_processes": [l for l in apps.splitlines() if l.strip()],
        "interconnect_topology": "nvlink_bridge_2gpu_groups_single_gpu_run",
    }


def weights_bytes(model_dir: str) -> int:
    tot = 0
    for f in pathlib.Path(model_dir).glob("*.safetensors"):
        tot += f.stat().st_size
    return tot


def wait_health(port: int, timeout: float = 360.0) -> tuple[dict, float]:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            c.request("GET", "/health")
            r = c.getresponse()
            body = r.read().decode("utf-8", errors="replace")
            c.close()
            if r.status == 200:
                try:
                    j = json.loads(body)
                except Exception:
                    j = {"status": "ok"}
                if j.get("status") in ("ok", "ready", None) or "numeric_profile_sha256" in j:
                    return j, time.perf_counter() - t0
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"port {port} health timeout after {timeout}s")


def post_chat(port: int, model_id: str, messages: list[dict], max_tokens: int, stream: bool = True) -> dict:
    body = json.dumps(
        {
            "model": model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": stream,
        }
    ).encode("utf-8")
    t0 = time.perf_counter()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    c.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        err = r.read().decode("utf-8", errors="replace")
        c.close()
        raise RuntimeError(f"HTTP {r.status}: {err[:400]}")
    if not stream:
        raw = json.loads(r.read().decode("utf-8", errors="replace"))
        c.close()
        dt = (time.perf_counter() - t0) * 1000.0
        txt = ((raw.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        return {"wall_ms": dt, "content": txt}
    t_first = None
    chunks = 0
    while True:
        ln = r.readline()
        if not ln:
            break
        s = ln.decode("utf-8", errors="replace").strip()
        if s.startswith("data: "):
            ds = s[6:]
            if ds == "[DONE]":
                break
            try:
                j = json.loads(ds)
                d = (j.get("choices") or [{}])[0].get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
            except Exception:
                pass
    t1 = time.perf_counter()
    c.close()
    if t_first is None:
        raise RuntimeError("no tokens received")
    return {
        "ttft_ms": (t_first - t0) * 1000.0,
        "tpot_ms": ((t1 - t_first) * 1000.0) / max(chunks - 1, 1),
        "chunks": chunks,
        "wall_ms": (t1 - t0) * 1000.0,
    }


def sample_util(gpu_id: int, stop_ev: threading.Event, out: list[int]) -> None:
    while not stop_ev.is_set():
        s = sh(f"nvidia-smi -i {gpu_id} --query-gpu=utilization.gpu --format=csv,noheader,nounits")
        if s.isdigit():
            out.append(int(s))
        stop_ev.wait(0.5)


def make_long_2k(tag: str) -> list[dict]:
    return [
        {
            "role": "user",
            "content": (
                f"[Bench {tag}] "
                + "The quick brown fox jumps over the lazy dog while verifying deterministic attention "
                "matrices across floating-point pipelines. " * 110
                + "\nSummarize the main theme in one paragraph."
            ),
        }
    ]


def measure_round(port: int, model_id: str, gpu_id: int, reps: int = 3, round_tag: str = "r0") -> dict:
    # Single warmup request recorded as cold_first_request (Amendment 7 A2)
    warm = post_chat(port, model_id, [{"role": "user", "content": "Hello"}], max_tokens=16, stream=True)
    vram_s = sh(f"nvidia-smi -i {gpu_id} --query-gpu=memory.used --format=csv,noheader,nounits")
    vram_mib = int(vram_s) if vram_s.isdigit() else 0

    stop_ev = threading.Event()
    utils: list[int] = []
    th = threading.Thread(target=sample_util, args=(gpu_id, stop_ev, utils), daemon=True)
    th.start()
    b1_vals, b8_vals, ttft_vals = [], [], []
    try:
        for i in range(reps):
            r1 = post_chat(port, model_id, SHORT_PROMPT, max_tokens=128, stream=True)
            b1_vals.append(r1["tpot_ms"])
        for i in range(reps):
            r2k = post_chat(port, model_id, make_long_2k(f"{round_tag}-rep{i}"), max_tokens=16, stream=True)
            ttft_vals.append(r2k["ttft_ms"])
        for i in range(reps):
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                futs = [ex.submit(post_chat, port, model_id, SHORT_PROMPT, 64, True) for _ in range(8)]
                rs = [f.result() for f in futs]
            b8_vals.append(statistics.median([x["tpot_ms"] for x in rs]))
    finally:
        stop_ev.set()
        th.join(timeout=2)

    return {
        "cold_first_request_ms": round(warm["wall_ms"], 2),
        "b1_tpot_ms": round(statistics.median(b1_vals), 3),
        "b8_tpot_ms": round(statistics.median(b8_vals), 3),
        "ttft_2k_ms": round(statistics.median(ttft_vals), 2),
        "b1_reps": [round(x, 3) for x in b1_vals],
        "b8_reps": [round(x, 3) for x in b8_vals],
        "ttft_2k_reps": [round(x, 2) for x in ttft_vals],
        "vram_used_mib": vram_mib,
        "gpu_util_median_pct": round(statistics.median(utils), 1) if utils else 0.0,
    }


def score_bands2(ours: list[float], theirs: list[float], margin: float = 0.02) -> dict:
    n = len(ours)
    paired = [o / t for o, t in zip(ours, theirs)]
    sp = sorted(paired)
    ratio = statistics.median(sp)
    lo, hi = (sp[5], sp[-6]) if n >= 21 else ((sp[1], sp[-2]) if n >= 9 else (sp[0], sp[-1]))
    omm = max(ours) / max(min(ours), 1e-12)
    tmm = max(theirs) / max(min(theirs), 1e-12)
    if omm > 1.10 or tmm > 1.10:
        state = "unstable"
    elif hi < 1.0:
        state = "ahead"
    elif lo >= 1.0 - margin and hi <= 1.0 + margin:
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
        "ours_median_tok_s": round(1000.0 / max(statistics.median(ours), 1e-9), 2),
        "theirs_median_tok_s": round(1000.0 / max(statistics.median(theirs), 1e-9), 2),
        "ratio": round(ratio, 4),
        "interval": [round(lo, 4), round(hi, 4)],
        "state": state,
        "ours_max_min": round(omm, 4),
        "theirs_max_min": round(tmm, 4),
        "ours_rounds_ms": [round(x, 3) for x in ours],
        "theirs_rounds_ms": [round(x, 3) for x in theirs],
        "paired_ratios": [round(x, 4) for x in paired],
    }


def start_cocoon(bin_path: str, gpu_id: int, port: int, log_p: pathlib.Path, max_batch: int = 8) -> tuple[subprocess.Popen, dict, float, list[str]]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["COCOON_PREFIX_SLOTS"] = "0"
    cmd = [
        bin_path, "--model", MODEL_DIR, "--profile", "attested",
        "--max-batch", str(max_batch), "--max-seq", "4096",
        "--host", "127.0.0.1", "--port", str(port), "--no-ledger",
    ]
    lf = log_p.open("w", encoding="utf-8")
    p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    try:
        h, boot_s = wait_health(port, 300.0)
        return p, h, boot_s, cmd
    except Exception:
        p.terminate()
        try:
            p.wait(timeout=10)
        except Exception:
            p.kill()
        lf.close()
        raise


def stop_proc(p: subprocess.Popen) -> None:
    p.terminate()
    try:
        p.wait(timeout=15)
    except Exception:
        p.kill()
    time.sleep(2.0)


def start_vllm(gpu_id: int, port: int, image: str, name: str) -> tuple[float, str]:
    subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cmd = [
        "docker", "run", "-d", "--name", name, "--gpus", f'"device={gpu_id}"',
        "--ipc=host", "--network=host", "-v", "/model<local-models>/models:ro", image,
        "--model", MODEL_DIR, "--served-model-name", "gemma4",
        "--host", "127.0.0.1", "--port", str(port),
        "--max-model-len", "4096", "--max-num-seqs", "8",
        "--gpu-memory-utilization", "0.90", "--trust-remote-code",
        "--language-model-only", "--no-enable-prefix-caching",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    _, boot_s = wait_health(port, 360.0)
    return boot_s, " ".join(cmd)


def stop_docker(name: str) -> None:
    subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2.5)


def probe_sglang(gpu_id: int, port: int, image: str) -> dict:
    name = "sglang_gemma4_probe"
    subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cmd = [
        "docker", "run", "-d", "--name", name, "--gpus", f'"device={gpu_id}"',
        "--ipc=host", "--network=host", "-v", "/model<local-models>/models:ro", image,
        "python3", "-m", "sglang.launch_server",
        "--model-path", MODEL_DIR, "--served-model-name", "gemma4",
        "--host", "127.0.0.1", "--port", str(port),
        "--context-length", "4096", "--mem-fraction-static", "0.88",
        "--trust-remote-code", "--disable-radix-cache",
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        _, boot_s = wait_health(port, 180.0)
        m = measure_round(port, "gemma4", gpu_id, reps=1)
        stop_docker(name)
        return {"ok": True, "boot_s": round(boot_s, 2), "cmd": " ".join(cmd), "probe": m}
    except Exception as e:
        logs = sh(f"docker logs --tail 40 {name} 2>&1")
        stop_docker(name)
        return {"ok": False, "cmd": " ".join(cmd), "error": str(e), "log_tail": logs[-1500:]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cocoon-ent", required=True)
    ap.add_argument("--cocoon-core", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--vllm-image", default="vllm/vllm-openai:nightly")
    ap.add_argument("--sglang-image", default="lmsysorg/sglang:latest")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    assert args.gpu in (0, 1), "Safety guard: only GPU 0 or 1 permitted"
    g0 = gpu_meta(args.gpu)
    assert not g0["other_gpu_processes"], f"GPU {args.gpu} not clean: {g0['other_gpu_processes']}"

    w_bytes = weights_bytes(MODEL_DIR)
    ent_sha = hashlib.sha256(pathlib.Path(args.cocoon_ent).read_bytes()).hexdigest()
    core_sha = hashlib.sha256(pathlib.Path(args.cocoon_core).read_bytes()).hexdigest()
    vllm_dig = sh(f"docker inspect --format='{{{{index .RepoDigests 0}}}}' {args.vllm_image}")
    sgl_dig = sh(f"docker inspect --format='{{{{index .RepoDigests 0}}}}' {args.sglang_image}")
    log_dir = pathlib.Path(args.out).parent / "gemma4_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # First probe SGLang support on Gemma-4-31B-IT
    print("[GEMMA4] Probing SGLang latest on Gemma-4-31B-IT...", flush=True)
    sgl_probe = probe_sglang(args.gpu, PORT_COMP, args.sglang_image)
    print(f"[GEMMA4] SGLang probe ok={sgl_probe['ok']}", flush=True)

    # Run 9 alternating rounds: Cocoon (Core B=1 / Ent B=8) vs vLLM nightly BF16
    cc_rounds, vl_rounds = [], []
    health_ent: dict = {}
    health_core: dict = {}
    vllm_cmd = ""
    cocoon_ent_cmd = ""
    cocoon_core_cmd = ""

    def run_cocoon_once(r_idx: int) -> dict:
        nonlocal health_ent, health_core, cocoon_ent_cmd, cocoon_core_cmd
        # Core for B=1 & TTFT 2K
        pc, hc, bc, cmdc = start_cocoon(args.cocoon_core, args.gpu, PORT_COCOON, log_dir / f"cc_core_r{r_idx}.log", max_batch=1)
        health_core = hc
        cocoon_core_cmd = " ".join(cmdc)
        try:
            warm_c = post_chat(PORT_COCOON, hc.get("model", "gemma-4-31b-it"), [{"role": "user", "content": "Hello"}], 16, True)
            vram_c = int(sh(f"nvidia-smi -i {args.gpu} --query-gpu=memory.used --format=csv,noheader,nounits") or 0)
            b1_vals, ttft_vals = [], []
            stop_ev = threading.Event()
            u_c: list[int] = []
            th = threading.Thread(target=sample_util, args=(args.gpu, stop_ev, u_c), daemon=True)
            th.start()
            try:
                for i in range(args.reps):
                    b1_vals.append(post_chat(PORT_COCOON, hc.get("model", "gemma-4-31b-it"), SHORT_PROMPT, 128, True)["tpot_ms"])
                for i in range(args.reps):
                    ttft_vals.append(post_chat(PORT_COCOON, hc.get("model", "gemma-4-31b-it"), make_long_2k(f"cc-r{r_idx}-rep{i}"), 16, True)["ttft_ms"])
            finally:
                stop_ev.set()
                th.join(timeout=2)
        finally:
            stop_proc(pc)

        # Enterprise for B=8
        pe, he, be, cmde = start_cocoon(args.cocoon_ent, args.gpu, PORT_COCOON, log_dir / f"cc_ent_r{r_idx}.log", max_batch=8)
        health_ent = he
        cocoon_ent_cmd = " ".join(cmde)
        try:
            _ = post_chat(PORT_COCOON, he.get("model", "gemma-4-31b-it"), [{"role": "user", "content": "Hello"}], 16, True)
            vram_e = int(sh(f"nvidia-smi -i {args.gpu} --query-gpu=memory.used --format=csv,noheader,nounits") or 0)
            b8_vals = []
            stop_ev = threading.Event()
            u_e: list[int] = []
            th = threading.Thread(target=sample_util, args=(args.gpu, stop_ev, u_e), daemon=True)
            th.start()
            try:
                for _ in range(args.reps):
                    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                        futs = [ex.submit(post_chat, PORT_COCOON, he.get("model", "gemma-4-31b-it"), SHORT_PROMPT, 64, True) for _ in range(8)]
                        rs = [f.result() for f in futs]
                    b8_vals.append(statistics.median([x["tpot_ms"] for x in rs]))
            finally:
                stop_ev.set()
                th.join(timeout=2)
        finally:
            stop_proc(pe)

        return {
            "cold_first_request_ms": round(warm_c["wall_ms"], 2),
            "b1_tpot_ms": round(statistics.median(b1_vals), 3),
            "b8_tpot_ms": round(statistics.median(b8_vals), 3),
            "ttft_2k_ms": round(statistics.median(ttft_vals), 2),
            "boot_core_s": round(bc, 2),
            "boot_ent_s": round(be, 2),
            "vram_core_mib": vram_c,
            "vram_ent_mib": vram_e,
            "gpu_util_core_pct": round(statistics.median(u_c), 1) if u_c else 0.0,
            "gpu_util_ent_pct": round(statistics.median(u_e), 1) if u_e else 0.0,
        }

    def run_vllm_once(r_idx: int) -> dict:
        nonlocal vllm_cmd
        boot_s, vllm_cmd = start_vllm(args.gpu, PORT_COMP, args.vllm_image, "vllm_gemma4_bands2")
        try:
            m = measure_round(PORT_COMP, "gemma4", args.gpu, reps=args.reps, round_tag=f"vl-r{r_idx}")
            m["boot_s"] = round(boot_s, 2)
            return m
        finally:
            stop_docker("vllm_gemma4_bands2")

    for r_idx in range(1, args.rounds + 1):
        if r_idx % 2 == 1:
            cr = run_cocoon_once(r_idx)
            vr = run_vllm_once(r_idx)
        else:
            vr = run_vllm_once(r_idx)
            cr = run_cocoon_once(r_idx)
        cc_rounds.append(cr)
        vl_rounds.append(vr)
        print(
            f"[R{r_idx}/{args.rounds}] Cocoon B1={cr['b1_tpot_ms']}ms B8={cr['b8_tpot_ms']}ms TTFT2K={cr['ttft_2k_ms']}ms "
            f"| vLLM B1={vr['b1_tpot_ms']}ms B8={vr['b8_tpot_ms']}ms TTFT2K={vr['ttft_2k_ms']}ms",
            flush=True,
        )

    bands_vllm = {
        "b1_tpot_ms": score_bands2([x["b1_tpot_ms"] for x in cc_rounds], [x["b1_tpot_ms"] for x in vl_rounds]),
        "b8_tpot_ms": score_bands2([x["b8_tpot_ms"] for x in cc_rounds], [x["b8_tpot_ms"] for x in vl_rounds]),
        "ttft_2k_ms": score_bands2([x["ttft_2k_ms"] for x in cc_rounds], [x["ttft_2k_ms"] for x in vl_rounds]),
    }

    # If SGLang worked in probe, run 9 alternating rounds vs SGLang too!
    bands_sgl = None
    sgl_rounds, cc_sgl_rounds = [], []
    if sgl_probe["ok"]:
        for r_idx in range(1, args.rounds + 1):
            def run_sgl_once() -> dict:
                name = "sglang_gemma4_bands2"
                subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                cmd = [
                    "docker", "run", "-d", "--name", name, "--gpus", f'"device={args.gpu}"',
                    "--ipc=host", "--network=host", "-v", "/model<local-models>/models:ro", args.sglang_image,
                    "python3", "-m", "sglang.launch_server",
                    "--model-path", MODEL_DIR, "--served-model-name", "gemma4",
                    "--host", "127.0.0.1", "--port", str(PORT_COMP),
                    "--context-length", "4096", "--mem-fraction-static", "0.88",
                    "--trust-remote-code", "--disable-radix-cache",
                ]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
                try:
                    _, bs = wait_health(PORT_COMP, 300.0)
                    m = measure_round(PORT_COMP, "gemma4", args.gpu, reps=args.reps, round_tag=f"sgl-r{r_idx}")
                    m["boot_s"] = round(bs, 2)
                    return m
                finally:
                    stop_docker(name)
            if r_idx % 2 == 1:
                cr = run_cocoon_once(100 + r_idx)
                sr = run_sgl_once()
            else:
                sr = run_sgl_once()
                cr = run_cocoon_once(100 + r_idx)
            cc_sgl_rounds.append(cr)
            sgl_rounds.append(sr)
            print(
                f"[SGL R{r_idx}/{args.rounds}] Cocoon B1={cr['b1_tpot_ms']}ms B8={cr['b8_tpot_ms']}ms TTFT2K={cr['ttft_2k_ms']}ms "
                f"| SGLang B1={sr['b1_tpot_ms']}ms B8={sr['b8_tpot_ms']}ms TTFT2K={sr['ttft_2k_ms']}ms",
                flush=True,
            )
        bands_sgl = {
            "b1_tpot_ms": score_bands2([x["b1_tpot_ms"] for x in cc_sgl_rounds], [x["b1_tpot_ms"] for x in sgl_rounds]),
            "b8_tpot_ms": score_bands2([x["b8_tpot_ms"] for x in cc_sgl_rounds], [x["b8_tpot_ms"] for x in sgl_rounds]),
            "ttft_2k_ms": score_bands2([x["ttft_2k_ms"] for x in cc_sgl_rounds], [x["ttft_2k_ms"] for x in sgl_rounds]),
        }

    doc = {
        "schema": "cocoon-evidence/v3",
        "experiment": "arena_a_gemma4_31b_it_h200_bands2_c3",
        "bands_schema": "cocoon-gates/bands-2",
        "bands_gate_file": "benchmarks/gates_bands_v2.toml",
        "model_name": "Gemma-4-31B-IT",
        "model_path": MODEL_DIR,
        "quant_mode": health_ent.get("quant_mode", "bf16"),
        "speculation": "off_both_sides",
        "workload_class": "prose_b1_b8_ttft2k",
        "solo_sweep": True,
        "gpu_index": args.gpu,
        "git_commit": health_ent.get("git_commit"),
        "runner_git_commit": health_ent.get("git_commit"),
        "dirty": bool(health_ent.get("dirty", False)),
        "engine_build_id": health_ent.get("engine_build_id"),
        "binary_sha256": ent_sha,
        "core_binary_sha256": core_sha,
        "numeric_profile_sha256": health_ent.get("numeric_profile_sha256"),
        "ptx_module_hashes": health_ent.get("ptx_module_hashes", {}),
        "batch_invariant": bool(health_ent.get("batch_invariant", False)),
        "manifest_verified": health_ent.get("manifest_verified"),
        "manifest_sha256": health_ent.get("manifest_sha256"),
        "cocoon_env": {},
        "command_line": " ".join(sys.argv),
        **g0,
        "scoreboard_eligible": True,
        "engine_records": {
            "cocoon_core": {
                "engine": "cocoon", "edition": "core", "mode": "off",
                "version": health_core.get("git_commit"), "binary_sha256": core_sha,
                "launch_command": cocoon_core_cmd, "weights_bytes": w_bytes, "bits_per_weight": 16.0,
                "vram_used_mib": int(statistics.median([x["vram_core_mib"] for x in cc_rounds])),
                "gpu_util_pct": round(statistics.median([x["gpu_util_core_pct"] for x in cc_rounds]), 1),
            },
            "cocoon_enterprise": {
                "engine": "cocoon", "edition": "enterprise", "mode": "off",
                "version": health_ent.get("git_commit"), "binary_sha256": ent_sha,
                "launch_command": cocoon_ent_cmd, "weights_bytes": w_bytes, "bits_per_weight": 16.0,
                "vram_used_mib": int(statistics.median([x["vram_ent_mib"] for x in cc_rounds])),
                "gpu_util_pct": round(statistics.median([x["gpu_util_ent_pct"] for x in cc_rounds]), 1),
            },
            "vllm_nightly": {
                "engine": "vllm", "edition": "shipped", "mode": "off",
                "version": args.vllm_image, "image_digest": vllm_dig,
                "launch_command": vllm_cmd, "weights_bytes": w_bytes, "bits_per_weight": 16.0,
                "vram_used_mib": int(statistics.median([x["vram_used_mib"] for x in vl_rounds])),
                "gpu_util_pct": round(statistics.median([x["gpu_util_median_pct"] for x in vl_rounds]), 1),
            },
            "sglang_latest": {
                "engine": "sglang", "edition": "shipped", "mode": "off",
                "version": args.sglang_image, "image_digest": sgl_dig,
                "probe": sgl_probe,
            },
        },
        "bands_v2": {"vllm_nightly": bands_vllm, **({"sglang_latest": bands_sgl} if bands_sgl else {})},
        "per_item": {
            "cocoon_vs_vllm_rounds": cc_rounds,
            "vllm_rounds": vl_rounds,
            **({"cocoon_vs_sglang_rounds": cc_sgl_rounds, "sglang_rounds": sgl_rounds} if bands_sgl else {}),
        },
        "utc_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "evidence_signature": None,
        "verdict": "Pending controller decision",
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"[GEMMA4 DONE] Wrote {out_p}", flush=True)
    for k, v in bands_vllm.items():
        print(f"  vLLM   {k:12s}: ours={v['ours_median_ms']}ms vs theirs={v['theirs_median_ms']}ms r={v['ratio']} {v['interval']} {v['state']}", flush=True)
    if bands_sgl:
        for k, v in bands_sgl.items():
            print(f"  SGLang {k:12s}: ours={v['ours_median_ms']}ms vs theirs={v['theirs_median_ms']}ms r={v['ratio']} {v['interval']} {v['state']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
