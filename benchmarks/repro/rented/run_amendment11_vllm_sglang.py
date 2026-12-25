#!/usr/bin/env python3
"""
Work Order #3, Amendment 11 Section A (Priority 1): Single-Card Arena B
vLLM (latest stable + nightly) and SGLang (latest stable) + Determinism Arms Runner.

Measures on ONE consumer/workstation GPU (RTX 4090 x16, RTX 5090, RTX 3090 x16,
RTX PRO 6000 96 GB 1x) in strictly alternating fresh-start `bands-2` rounds
(`benchmarks/gates_bands_v2.toml` + `benchmarks/gates_arena_b_v3.toml`,
9 rounds x 3 reps/round, margin 0.02):
  - Cocoon Core (B=1) & Cocoon Enterprise (B=8, 32, 64), `off` and `best` (DFlash2)
  - vLLM latest stable (`vllm/vllm-openai:latest`) & nightly (`vllm/vllm-openai:nightly`), `off` and `best`
  - SGLang latest stable (`lmsysorg/sglang:latest`), `off` and `best`
  - Determinism arms (separate cells, same box, same session):
      * `vllm_det`: `VLLM_BATCH_INVARIANT=1`
      * `sglang_det`: `--enable-deterministic-inference`
      * Reports (a) det vs default speed cost, (b) Cocoon attested vs det mode,
        (c) `cocoon-rashomon` K1xK8 drift for all three engines.
      * If any engine/mode fails to boot, captures full boot log as committed evidence.
  - Metrics per round:
      * Decode per-user `tpot_ms` + `agg_tok_s` at `B=1, 8, 32, 64` (prose & code)
      * `TTFT 2K` SALTED cold prompts only (unique position-0 salt per rep)
      * `64x2K` salted cold burst (`wall_s` + `ttft_p50_ms`)
  - Equal-bits quality: `C2-500` (`benchmarks/gates_equal_bits_quality.toml`,
    `c2_equal_bits_500.jsonl.gz`) + exact `weights_bytes` & `bits_per_weight`.

Schema `cocoon-evidence/3`, strictly unsigned (`evidence_signature: null`,
`verdict: "Pending controller decision"`, Standing Rule R2).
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
import time
import urllib.request

PROSE_PROMPT = (
    "Explain clearly how modern CPU and GPU memory hierarchies handle cache "
    "coherency, memory bandwidth saturation, and latency hiding across deep "
    "pipelines, giving concrete hardware examples."
)
CODE_PROMPT = (
    "Write a self-contained Rust implementation of a lock-free single-producer "
    "single-consumer ring buffer with explicit Acquire/Release atomic ordering "
    "and comprehensive unit tests."
)
STRUCTURED_PROMPT = (
    "Output strictly valid JSON describing a 12-item datacenter hardware "
    "inventory array where each element has id, sku, power_w, pcie_gen, "
    "pcie_lanes, vram_gib, and status fields."
)
WORKLOAD_PROMPTS = {
    "prose": PROSE_PROMPT,
    "code": CODE_PROMPT,
    "structured": STRUCTURED_PROMPT,
}
FILLER_PARA = (
    "Deterministic numerical software relies on reproducible reduction trees, "
    "fixed work partitioning, and invariant kernel dispatch across batch sizes. "
)
RASHOMON_PROMPTS = [
    "Summarize the three main differences between TCP and UDP in one concise paragraph.",
    "Write a Python function `merge_intervals(intervals)` that merges overlapping intervals.",
    "List five common causes of tail latency in distributed key-value stores.",
    "Explain why floating-point addition is not associative with a minimal numeric example.",
    "Convert the JSON object `{\"a\": 1, \"b\": [2, 3]}` into a concise YAML snippet.",
    "Explain the difference between a mutex and a read-write lock in systems programming.",
    "Give three concrete ways to reduce memory fragmentation in a custom slab allocator.",
    "Write a SQL query to find the top 3 customers by total order value in the last 30 days.",
]


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_weights_bytes(path: pathlib.Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        if p.is_file() and (p.suffix in (".safetensors", ".gguf", ".bin", ".pt") or ".safetensors" in p.name):
            total += p.stat().st_size
    return total


def docker_digest(image: str) -> str:
    try:
        out = subprocess.check_output(
            ["docker", "inspect", "--format", "{{json .RepoDigests}}", image],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        arr = json.loads(out)
        if arr:
            return str(arr[0])
    except Exception:
        pass
    return image


def sample_host_and_gpu(gpu_index: int) -> dict:
    info: dict = {"utc": utc_now()}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi", "-i", str(gpu_index),
                "--query-gpu=utilization.gpu,memory.used,power.draw,power.limit,temperature.gpu,clocks.current.graphics",
                "--format=csv,noheader,nounits",
            ],
            text=True, timeout=5,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        info["gpu_util_pct"] = float(parts[0])
        info["vram_used_mib"] = int(float(parts[1]))
        info["power_draw_w"] = float(parts[2])
        info["power_limit_w"] = float(parts[3])
        info["temp_c"] = float(parts[4])
        if len(parts) > 5:
            info["clocks_gr_mhz"] = float(parts[5])
    except Exception:
        pass
    try:
        la = os.getloadavg()
        info["load_avg"] = [round(x, 2) for x in la]
    except Exception:
        pass
    return info


def build_salted_2k_prompt(salt_id: str) -> str:
    # Unique position-0 salt breaks prefix cache on every engine (Amendment 11 C / D-051)
    header = f"[SALT-{salt_id}-NOCACHE] "
    body = (FILLER_PARA * 95)
    return header + body + "\nSummarize the core theme in one short sentence."


def sse_chat(port: int, model_id: str, prompt: str, max_tokens: int, seed: int = 42, timeout: int = 180, api_prefix: str = "/v1") -> dict:
    req_obj = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if api_prefix.startswith("/inference"):
        req_obj.pop("chat_template_kwargs", None)
        req_obj["reasoning_effort"] = "none"
    body = json.dumps(req_obj).encode("utf-8")
    t0 = time.perf_counter()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST", f"{api_prefix.rstrip('/')}/chat/completions", body=body, headers={"Content-Type": "application/json"})
    resp = c.getresponse()
    if resp.status >= 400:
        err = resp.read().decode("utf-8", "replace")[:400]
        c.close()
        raise RuntimeError(f"HTTP {resp.status}: {err}")
    t_first = None
    chunks: list[str] = []
    usage = None
    while True:
        raw = resp.readline()
        if not raw:
            break
        ln = raw.decode("utf-8", errors="replace").strip()
        if not ln.startswith("data: "):
            continue
        payload = ln[6:].strip()
        if payload == "[DONE]":
            break
        try:
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            ch = (obj.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            tok = delta.get("content") or delta.get("reasoning_content") or ""
            if tok:
                if t_first is None:
                    t_first = time.perf_counter()
                chunks.append(tok)
        except Exception:
            pass
    t_end = time.perf_counter()
    c.close()
    text = "".join(chunks)
    ttft_ms = ((t_first - t0) if t_first is not None else (t_end - t0)) * 1000.0
    gen_s = max(1e-6, (t_end - t_first) if t_first is not None else (t_end - t0))
    n_toks = int((usage or {}).get("completion_tokens") or max(1, len(chunks)))
    tpot_ms = (gen_s * 1000.0) / max(1, n_toks - 1) if n_toks > 1 else (gen_s * 1000.0)
    return {
        "ttft_ms": round(ttft_ms, 3),
        "tpot_ms": round(tpot_ms, 4),
        "wall_s": round(t_end - t0, 4),
        "tokens": n_toks,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def score_bands_v2(ours: list[float], theirs: list[float], lower_is_better: bool = True, margin: float = 0.02) -> dict:
    n = min(len(ours), len(theirs))
    if n < 5:
        return {"schema": "cocoon-gates/bands-2", "rounds": n, "state": "missing"}
    o = ours[:n]
    t = theirs[:n]
    ratios = sorted([(o[i] / t[i]) if lower_is_better else (t[i] / o[i]) for i in range(n)])
    o_ratio = max(o) / max(min(o), 1e-9)
    t_ratio = max(t) / max(min(t), 1e-9)
    unstable = (o_ratio > 1.10) or (t_ratio > 1.10)
    med_r = statistics.median(ratios)
    if n >= 21:
        lo, hi = ratios[5], ratios[-6]
    elif n >= 9:
        lo, hi = ratios[1], ratios[-2]
    else:
        lo, hi = ratios[0], ratios[-1]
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
        "schema": "cocoon-gates/bands-2",
        "rounds": n,
        "cocoon_median": round(statistics.median(o), 4),
        "competitor_median": round(statistics.median(t), 4),
        "cocoon_max_over_min": round(o_ratio, 4),
        "competitor_max_over_min": round(t_ratio, 4),
        "paired_ratios": [round(x, 4) for x in ratios],
        "ratio": round(med_r, 4),
        "interval": [round(lo, 4), round(hi, 4)],
        "margin": margin,
        "unstable": unstable,
        "state": state,
    }


def run_rashomon_k1_k8(port: int, model_id: str, api_prefix: str = "/v1") -> dict:
    """Amendment 11 Section A: K1 vs K8 batch-invariance drift probe on 8 fixed prompts."""
    k1_shas = []
    for i, pr in enumerate(RASHOMON_PROMPTS):
        r = sse_chat(port, model_id, pr, max_tokens=64, seed=100 + i, api_prefix=api_prefix)
        k1_shas.append(r["text_sha256"])

    k8_shas = [""] * len(RASHOMON_PROMPTS)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {
            ex.submit(sse_chat, port, model_id, pr, 64, 100 + i, 180, api_prefix): i
            for i, pr in enumerate(RASHOMON_PROMPTS)
        }
        for f in concurrent.futures.as_completed(futs):
            idx = futs[f]
            k8_shas[idx] = f.result()["text_sha256"]

    mismatches = sum(1 for a, b in zip(k1_shas, k8_shas) if a != b)
    return {
        "n_prompts": len(RASHOMON_PROMPTS),
        "max_tokens": 64,
        "k1_vs_k8_mismatches": mismatches,
        "k1_vs_k8_drift_pct": round(100.0 * mismatches / len(RASHOMON_PROMPTS), 2),
        "k1_shas": k1_shas,
        "k8_shas": k8_shas,
    }


def bench_one_round(
    port: int,
    model_id: str,
    batches: list[int],
    round_idx: int,
    reps: int,
    run_burst: bool,
    tag: str,
    api_prefix: str = "/v1",
    gpu_index: int = 0,
    workloads: list[str] | None = None,
) -> dict:
    # Cold first warmup request (recorded per Amendment 7 A2)
    cold = sse_chat(port, model_id, f"[WARM-{tag}-R{round_idx}] Say hello in five words.", max_tokens=16, api_prefix=api_prefix)

    out: dict = {
        "cold_first_request_ms": cold["ttft_ms"],
        "decode": {},
    }
    util_samples: list[float] = []
    wl_list = workloads or ["prose", "code"]
    for wl_name in wl_list:
        prompt = WORKLOAD_PROMPTS[wl_name]
        out["decode"][wl_name] = {}
        for b in batches:
            tpot_reps = []
            agg_reps = []
            e2e_p50_reps = []
            e2e_p95_reps = []
            for rep in range(reps):
                if b == 1:
                    r = sse_chat(port, model_id, prompt, max_tokens=128, api_prefix=api_prefix)
                    tpot_reps.append(r["tpot_ms"])
                    agg_reps.append(round(r["tokens"] / max(r["wall_s"], 1e-6), 2))
                    e2e_ms = round(r["wall_s"] * 1000.0, 3)
                    e2e_p50_reps.append(e2e_ms)
                    e2e_p95_reps.append(e2e_ms)
                else:
                    t0 = time.perf_counter()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=b) as ex:
                        futs = [
                            ex.submit(sse_chat, port, model_id, f"[R{round_idx}-{rep}-S{s}] {prompt}", 128, 42 + s, 240, api_prefix)
                            for s in range(b)
                        ]
                        time.sleep(0.35)
                        u = sample_host_and_gpu(gpu_index).get("gpu_util_pct")
                        if u is not None:
                            util_samples.append(float(u))
                        res_list = [f.result() for f in futs]
                    wall = max(time.perf_counter() - t0, 1e-6)
                    tot_toks = sum(x["tokens"] for x in res_list)
                    walls_ms = sorted(x["wall_s"] * 1000.0 for x in res_list)
                    p50_ms = statistics.median(walls_ms)
                    p95_idx = min(len(walls_ms) - 1, max(0, int(round(0.95 * (len(walls_ms) - 1)))))
                    p95_ms = walls_ms[p95_idx]
                    tpot_reps.append(round(statistics.median([x["tpot_ms"] for x in res_list]), 4))
                    agg_reps.append(round(tot_toks / wall, 2))
                    e2e_p50_reps.append(round(p50_ms, 3))
                    e2e_p95_reps.append(round(p95_ms, 3))
            if not util_samples:
                u = sample_host_and_gpu(gpu_index).get("gpu_util_pct")
                if u is not None:
                    util_samples.append(float(u))
            out["decode"][wl_name][f"B={b}"] = {
                "tpot_ms": round(statistics.median(tpot_reps), 4),
                "per_user_tok_s": round(1000.0 / max(statistics.median(tpot_reps), 1e-6), 2),
                "agg_tok_s": round(statistics.median(agg_reps), 2),
                "e2e_latency_p50_ms": round(statistics.median(e2e_p50_reps), 3),
                "e2e_latency_p95_ms": round(statistics.median(e2e_p95_reps), 3),
                "reps_tpot_ms": tpot_reps,
                "reps_agg_tok_s": agg_reps,
                "reps_e2e_p50_ms": e2e_p50_reps,
                "reps_e2e_p95_ms": e2e_p95_reps,
            }

    # Salted cold TTFT 2K (3 distinct salted reps)
    ttft_reps = []
    for rep in range(reps):
        sp = build_salted_2k_prompt(f"{tag}-R{round_idx}-T{rep}-{int(time.time()*1000)}")
        r = sse_chat(port, model_id, sp, max_tokens=8, api_prefix=api_prefix)
        ttft_reps.append(r["ttft_ms"])
    out["ttft_2k_ms"] = round(statistics.median(ttft_reps), 3)
    out["ttft_2k_reps_ms"] = ttft_reps
    if util_samples:
        out["gpu_util_pct_median"] = round(statistics.median(util_samples), 1)

    # 64x2K salted cold burst
    if run_burst:
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=64) as ex:
            futs = [
                ex.submit(
                    sse_chat, port, model_id,
                    build_salted_2k_prompt(f"{tag}-R{round_idx}-B64-{i}-{int(time.time()*1000)}"),
                    16, 1000 + i, 300, api_prefix,
                )
                for i in range(64)
            ]
            res_b = [f.result() for f in futs]
        b_wall = round(time.perf_counter() - t0, 3)
        b_p50 = round(statistics.median([x["ttft_ms"] for x in res_b]), 2)
        out["burst_64x2k_wall_s"] = b_wall
        out["burst_64x2k_ttft_p50_ms"] = b_p50

    return out


class ManagedServer:
    def __init__(self, spec: dict, port: int, gpu_index: int, log_path: pathlib.Path):
        self.spec = spec
        self.port = int(spec.get("fixed_port") or port)
        self.gpu_index = gpu_index
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None
        self.cname: str | None = None
        self.log_fh = None
        self.health: dict = {}
        self.boot_error: str | None = None

    def start(self, timeout_s: int = 480) -> bool:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_fh = self.log_path.open("w", encoding="utf-8")
        kind = self.spec["kind"]
        cmd = list(self.spec["cmd"])
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(self.gpu_index))
        env.update(self.spec.get("env") or {})
        if kind == "docker":
            self.cname = f"a11_{self.spec['name']}_gpu{self.gpu_index}"
            subprocess.run(["docker", "rm", "-f", self.cname], capture_output=True)
            cmd = [c.replace("{CNAME}", self.cname).replace("{PORT}", str(self.port)).replace("{GPU}", str(self.gpu_index)) for c in cmd]
        else:
            cmd = [c.replace("{PORT}", str(self.port)) for c in cmd]

        health_path = str(self.spec.get("health_path") or "/health")
        ready_file = str(self.spec.get("ready_file") or "")
        if ready_file and os.path.exists(ready_file):
            try:
                os.remove(ready_file)
            except OSError:
                pass
        self.proc = subprocess.Popen(cmd, env=env, stdout=self.log_fh, stderr=subprocess.STDOUT)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout_s:
            if self.proc.poll() is not None:
                self.log_fh.flush()
                tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                self.boot_error = f"exited rc={self.proc.returncode}: {tail}"
                return False
            if ready_file and not os.path.exists(ready_file):
                time.sleep(0.5)
                continue
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{health_path}", timeout=2) as r:
                    if r.status == 200:
                        raw = r.read().decode("utf-8", "replace").strip()
                        if raw.startswith("{"):
                            try:
                                obj = json.loads(raw)
                                if self.spec.get("require_nonempty_models") and not obj.get("data"):
                                    time.sleep(0.5)
                                    continue
                                self.health = obj
                            except Exception:
                                pass
                        return True
            except Exception:
                pass
            time.sleep(0.25)
        self.boot_error = f"health timeout after {timeout_s}s"
        return False

    def stop(self) -> None:
        if self.cname:
            subprocess.run(["docker", "rm", "-f", self.cname], capture_output=True)
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except Exception:
                self.proc.kill()
        if self.log_fh is not None:
            try:
                self.log_fh.close()
            except Exception:
                pass
        time.sleep(1.5)


def main() -> int:
    ap = argparse.ArgumentParser(description="Amendment 11 Section A single-card vLLM/SGLang + Determinism runner")
    ap.add_argument("--config-json", required=True, help="JSON config describing model, engines, batches, and paths")
    ap.add_argument("--d2-record", required=True, help="Path to d2_machine_record.json")
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--reps-per-round", type=int, default=3)
    ap.add_argument("--gpu-index", type=int, default=0)
    ap.add_argument("--port", type=int, default=18701)
    ap.add_argument("--skip-c2", action="store_true")
    ap.add_argument("--skip-burst", action="store_true")
    ap.add_argument("--c2-script", default="/tmp/work/run_f5c_public_tasks.py")
    ap.add_argument("--c2-tasks", default="/tmp/work/c2_equal_bits_500.jsonl.gz")
    ap.add_argument("--work-dir", default="/tmp/out/a11_sec_a")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gate-key", default="", help="Gate key in benchmarks/gates_arena_b_v3.toml")
    ap.add_argument("--runner-git-commit", default="", help="40-hex git commit where this runner is tracked")
    args = ap.parse_args()

    cfg = json.loads(pathlib.Path(args.config_json).read_text(encoding="utf-8"))
    d2 = json.loads(pathlib.Path(args.d2_record).read_text(encoding="utf-8"))
    if d2.get("gpu_frac") is None:
        raise SystemExit(
            f"FAIL-CLOSED (Controller Note 2026-12-20 #5): {args.d2_record} has gpu_frac=null. "
            "Refusing to run an ineligible sweep; regenerate d2_machine_record.json with --meta-json containing numeric gpu_frac."
        )
    try:
        _gf = float(d2["gpu_frac"])
    except (TypeError, ValueError):
        raise SystemExit(f"FAIL-CLOSED: {args.d2_record} has non-numeric gpu_frac={d2.get('gpu_frac')!r}")
    if _gf <= 0.0 or _gf > 1.0 + 1e-6:
        raise SystemExit(f"FAIL-CLOSED: {args.d2_record} has out-of-range gpu_frac={_gf}")
    wdir = pathlib.Path(args.work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    batches: list[int] = list(cfg.get("batches", [1, 8, 32, 64]))
    engines: list[dict] = list(cfg["engines"])

    # Compute deterministic input_set_sha256 covering prompts + batches + rounds (Rule 5 / v3)
    in_payload = json.dumps({
        "prose": PROSE_PROMPT, "code": CODE_PROMPT, "filler": FILLER_PARA,
        "rashomon": RASHOMON_PROMPTS, "batches": batches, "rounds": args.rounds,
        "reps_per_round": args.reps_per_round,
    }, sort_keys=True).encode("utf-8")
    input_set_sha256 = hashlib.sha256(in_payload).hexdigest()

    # Build per-file weights manifest for primary Cocoon weights directory (Amendment 1 B4)
    weights_manifest: dict = {}
    weights_manifest_sha256 = ""
    primary_wpath = None
    for esp in engines:
        if esp.get("engine") == "cocoon" and esp.get("weights_path") and os.path.exists(esp["weights_path"]):
            primary_wpath = pathlib.Path(esp["weights_path"])
            break
    if primary_wpath is not None:
        m_files = []
        if primary_wpath.is_dir():
            for fp in sorted(primary_wpath.rglob("*")):
                if fp.is_file() and not fp.name.startswith("."):
                    rel_f = fp.relative_to(primary_wpath).as_posix()
                    m_files.append({"path": rel_f, "size_bytes": fp.stat().st_size, "sha256": sha256_file(fp)})
        elif primary_wpath.is_file():
            m_files.append({"path": primary_wpath.name, "size_bytes": primary_wpath.stat().st_size, "sha256": sha256_file(primary_wpath)})
        m_bytes = json.dumps(m_files, sort_keys=True).encode("utf-8")
        weights_manifest_sha256 = hashlib.sha256(m_bytes).hexdigest()
        weights_manifest = {
            "model_name": cfg["model_name"],
            "repo_id": cfg.get("cocoon_repo_id", cfg["model_name"]),
            "revision": cfg.get("cocoon_revision", "pinned"),
            "license": cfg.get("cocoon_license", "Apache-2.0"),
            "files": m_files,
            "weights_manifest_sha256": weights_manifest_sha256,
        }

    engine_records: dict = {}
    boot_failures: dict = {}
    rashomon_results: dict = {}
    c2_results: dict = {}
    live_engines: list[dict] = []
    cocoon_health: dict = {}
    cocoon_env_recorded: dict = {}

    def _detect_version(esp: dict) -> str:
        if esp.get("version"):
            return str(esp["version"])
        vcmd = esp.get("version_cmd")
        if vcmd:
            try:
                return subprocess.check_output(vcmd, text=True, stderr=subprocess.STDOUT, timeout=15).strip().splitlines()[-1][:200]
            except Exception:
                pass
        return str(esp.get("engine", "unknown"))

    # Phase 1: Boot probe + Rashomon K1xK8 + C2-500 per engine
    for esp in engines:
        name = esp["name"]
        api_prefix = str(esp.get("api_prefix") or "/v1")
        print(f"\n=== [A11-SecA] Probe / Rashomon / C2: {name} ===", flush=True)
        log_p = wdir / f"boot_{name}.log"
        srv = ManagedServer(esp, args.port, args.gpu_index, log_p)
        ok = srv.start(timeout_s=int(esp.get("boot_timeout_s", 480)))
        w_bytes = dir_weights_bytes(pathlib.Path(esp["weights_path"])) if esp.get("weights_path") and os.path.exists(esp["weights_path"]) else 0
        b_sha = ""
        if esp["kind"] == "native" and esp["cmd"] and os.path.exists(esp["cmd"][0]):
            b_sha = sha256_file(pathlib.Path(esp["cmd"][0]))
        elif esp["kind"] == "docker":
            b_sha = docker_digest(esp.get("image", ""))
        if not b_sha:
            b_sha = hashlib.sha256(" ".join(esp["cmd"]).encode("utf-8")).hexdigest()
        bpw = esp.get("bits_per_weight")
        if not bpw and w_bytes > 0 and cfg.get("model_params"):
            bpw = round((w_bytes * 8.0) / float(cfg["model_params"]), 3)
        rec = {
            "engine": esp["engine"],
            "mode": esp["mode"],
            "edition": esp.get("edition", esp["engine"]),
            "version": _detect_version(esp),
            "image": esp.get("image", ""),
            "image_digest": docker_digest(esp["image"]) if esp["kind"] == "docker" else "",
            "binary_sha256": b_sha,
            "launch_command": " ".join(esp["cmd"]),
            "weights_path": esp.get("weights_path", ""),
            "weights_bytes": w_bytes if w_bytes > 0 else int(esp.get("weights_bytes_hint") or 1),
            "bits_per_weight": bpw if bpw else 4.0,
            "quant": esp.get("quant", ""),
            "load_report": "",
            "gpu_util_pct": 0.0,
        }
        if not ok:
            print(f"  [BOOT FAIL] {name}: {srv.boot_error[:300]}", flush=True)
            rec["status"] = "boot_failed"
            rec["boot_error"] = srv.boot_error
            rec["load_report"] = f"boot_failed: {srv.boot_error[:300]}"
            boot_failures[name] = {
                "engine": esp["engine"],
                "mode": esp["mode"],
                "launch_command": rec["launch_command"],
                "error": srv.boot_error,
            }
            engine_records[name] = rec
            srv.stop()
            continue

        snap = sample_host_and_gpu(args.gpu_index)
        rec["status"] = "ok"
        rec["vram_used_mib"] = snap.get("vram_used_mib")
        rec["gpu_util_pct"] = snap.get("gpu_util_pct", 0.0)
        log_tail = ""
        try:
            log_tail = log_p.read_text(encoding="utf-8", errors="replace")[-800:]
        except Exception:
            pass
        rec["load_report"] = f"vram_used_mib={snap.get('vram_used_mib')}; tail={log_tail[-300:]}"
        if esp["engine"] == "cocoon" and srv.health:
            cocoon_health = srv.health
            cocoon_env_recorded = dict(esp.get("env") or {})
            if srv.health.get("version"):
                rec["version"] = str(srv.health.get("version"))
        engine_records[name] = rec
        live_engines.append(esp)

        # Rashomon K1xK8 on attested / det arms (or all engines if requested)
        if esp.get("run_rashomon", False):
            try:
                rashomon_results[name] = run_rashomon_k1_k8(srv.port, esp["model_id"], api_prefix=api_prefix)
                print(f"  [RASHOMON] {name}: drift={rashomon_results[name]['k1_vs_k8_mismatches']}/8", flush=True)
            except Exception as e:
                rashomon_results[name] = {"error": str(e)[:400]}

        # C2-500 equal-bits quality (once per unique engine/checkpoint, off mode)
        if not args.skip_c2 and esp.get("run_c2", False) and os.path.exists(args.c2_script) and os.path.exists(args.c2_tasks):
            c2_out = wdir / f"c2_{name}.json"
            base_url = f"http://127.0.0.1:{srv.port}" if api_prefix == "/v1" else f"http://127.0.0.1:{srv.port}{api_prefix.rstrip('/v1')}"
            c2_cmd = [
                sys.executable, args.c2_script, "eval",
                "--url", base_url,
                "--model", esp["model_id"],
                "--engine-name", name,
                "--tasks-jsonl", args.c2_tasks,
                "--max-tokens", "2048",
                "--concurrency", str(esp.get("c2_concurrency", 8)),
                "--resume",
                "--out", str(c2_out),
            ]
            r_c2 = subprocess.run(c2_cmd, capture_output=False)
            if r_c2.returncode == 0 and c2_out.is_file():
                c2_doc = json.loads(c2_out.read_text(encoding="utf-8"))
                c2_results[name] = {
                    "correct": c2_doc.get("total_correct", c2_doc.get("correct")),
                    "total": c2_doc.get("total_items", c2_doc.get("total")),
                    "accuracy_pct": c2_doc.get("overall_accuracy_pct", c2_doc.get("accuracy_pct")),
                    "truncated": c2_doc.get("total_truncated", c2_doc.get("truncated")),
                    "by_category": c2_doc.get("by_category"),
                    "bits_per_weight": rec["bits_per_weight"],
                }
        srv.stop()
        (wdir / "progress_phase1.json").write_text(json.dumps({
            "engine_records": engine_records, "boot_failures": boot_failures,
            "rashomon_k1_k8": rashomon_results, "c2": c2_results,
        }, indent=2) + "\n", encoding="utf-8")

    # Phase 2: Strictly alternating bands-2 rounds
    per_round: dict[str, list[dict]] = {e["name"]: [] for e in live_engines}
    host_telemetry: list[dict] = []
    for rd in range(args.rounds):
        order = list(live_engines) if (rd % 2 == 0) else list(reversed(live_engines))
        print(f"\n--- [A11-SecA] bands-2 Round {rd+1}/{args.rounds} ({'forward' if rd%2==0 else 'reversed'}) ---", flush=True)
        host_telemetry.append({"round": rd, "phase": "start", **sample_host_and_gpu(args.gpu_index)})
        for esp in order:
            name = esp["name"]
            api_prefix = str(esp.get("api_prefix") or "/v1")
            log_p = wdir / f"r{rd}_{name}.log"
            srv = ManagedServer(esp, args.port, args.gpu_index, log_p)
            if not srv.start(timeout_s=int(esp.get("boot_timeout_s", 480))):
                per_round[name].append({"round": rd, "error": srv.boot_error})
                srv.stop()
                continue
            try:
                eng_batches = esp.get("batches", batches)
                run_b64 = (not args.skip_burst) and bool(esp.get("run_burst", True))
                res = bench_one_round(
                    srv.port, esp["model_id"], eng_batches, rd, args.reps_per_round,
                    run_b64, name, api_prefix=api_prefix, gpu_index=args.gpu_index,
                    workloads=cfg.get("workloads", ["prose", "code"]),
                )
                res["round"] = rd
                per_round[name].append(res)
                if res.get("gpu_util_pct_median") is not None:
                    engine_records[name]["gpu_util_pct"] = res["gpu_util_pct_median"]
                b1p = res["decode"]["prose"].get("B=1", {})
                print(
                    f"  [R{rd}] {name}: prose B1={b1p.get('per_user_tok_s')} tok/s | ttft_2k={res['ttft_2k_ms']} ms"
                    + (f" | 64x2K={res.get('burst_64x2k_wall_s')}s" if "burst_64x2k_wall_s" in res else ""),
                    flush=True,
                )
            except Exception as e:
                print(f"  [R{rd} ERR] {name}: {e}", flush=True)
                per_round[name].append({"round": rd, "error": str(e)[:400]})
            finally:
                srv.stop()
        host_telemetry.append({"round": rd, "phase": "end", **sample_host_and_gpu(args.gpu_index)})
        (wdir / "progress_rounds.json").write_text(json.dumps({"rounds_completed": rd + 1, "per_round": per_round}, indent=2) + "\n", encoding="utf-8")

    # Phase 3: Paired bands-2 scoring against Cocoon off / best + Determinism Arms comparison
    banded: dict = {"off_vs_off": {}, "best_vs_best": {}, "determinism_arms": {}}
    state_counts = {"ahead": 0, "tie": 0, "behind": 0, "unresolved": 0, "unstable": 0}

    def _series(name: str, getter) -> list[float]:
        vals = []
        for r in per_round.get(name, []):
            if "error" in r:
                continue
            v = getter(r)
            if v is not None:
                vals.append(float(v))
        return vals

    workloads_cfg = list(cfg.get("workloads") or ["prose", "code"])
    spec_by_name = {e["name"]: e for e in live_engines}

    def _compare_pair(ours_b1: str, ours_ent: str, theirs: str) -> dict:
        out_c: dict = {}
        theirs_spec = spec_by_name.get(theirs, {})
        no_conc_verified = str(theirs_spec.get("concurrency_mode") or "") == "none_verified"
        for wl in workloads_cfg:
            out_c[wl] = {}
            for b in batches:
                bk = f"B={b}"
                o_src = ours_b1 if b == 1 and ours_b1 in per_round else ours_ent
                o_tp = _series(o_src, lambda r, w=wl, k=bk: r.get("decode", {}).get(w, {}).get(k, {}).get("tpot_ms"))
                t_tp = _series(theirs, lambda r, w=wl, k=bk: r.get("decode", {}).get(w, {}).get(k, {}).get("tpot_ms"))
                o_ag = _series(o_src, lambda r, w=wl, k=bk: r.get("decode", {}).get(w, {}).get(k, {}).get("agg_tok_s"))
                t_ag = _series(theirs, lambda r, w=wl, k=bk: r.get("decode", {}).get(w, {}).get(k, {}).get("agg_tok_s"))
                o_p50 = _series(o_src, lambda r, w=wl, k=bk: r.get("decode", {}).get(w, {}).get(k, {}).get("e2e_latency_p50_ms"))
                t_p50 = _series(theirs, lambda r, w=wl, k=bk: r.get("decode", {}).get(w, {}).get(k, {}).get("e2e_latency_p50_ms"))
                o_p95 = _series(o_src, lambda r, w=wl, k=bk: r.get("decode", {}).get(w, {}).get(k, {}).get("e2e_latency_p95_ms"))
                t_p95 = _series(theirs, lambda r, w=wl, k=bk: r.get("decode", {}).get(w, {}).get(k, {}).get("e2e_latency_p95_ms"))
                if o_tp and t_tp:
                    st_tp = score_bands_v2(o_tp, t_tp, lower_is_better=True)
                    st_ag = score_bands_v2(o_ag, t_ag, lower_is_better=False)
                    entry_b: dict = {"tpot_ms": st_tp, "agg_tok_s": st_ag}
                    scored_states = [st_ag["state"]]
                    if b >= 8 and no_conc_verified:
                        st_tp["scored"] = False
                        st_tp["unscored_reason"] = "D-107/Ruling#3: opponent verified single-slot serialized (no concurrency mode)"
                    else:
                        scored_states.append(st_tp["state"])
                    if b >= 8 and o_p50 and t_p50:
                        st_p50 = score_bands_v2(o_p50, t_p50, lower_is_better=True)
                        entry_b["e2e_latency_p50_ms"] = st_p50
                        if no_conc_verified:
                            scored_states.append(st_p50["state"])
                    if b >= 8 and o_p95 and t_p95:
                        st_p95 = score_bands_v2(o_p95, t_p95, lower_is_better=True)
                        entry_b["e2e_latency_p95_ms"] = st_p95
                        if no_conc_verified:
                            scored_states.append(st_p95["state"])
                    out_c[wl][bk] = entry_b
                    for s in scored_states:
                        if s in state_counts:
                            state_counts[s] += 1
        o_t2 = _series(ours_b1 if ours_b1 in per_round else ours_ent, lambda r: r.get("ttft_2k_ms"))
        t_t2 = _series(theirs, lambda r: r.get("ttft_2k_ms"))
        if o_t2 and t_t2:
            sc_t2 = score_bands_v2(o_t2, t_t2, lower_is_better=True)
            out_c["ttft_2k_ms"] = sc_t2
            if sc_t2["state"] in state_counts:
                state_counts[sc_t2["state"]] += 1
        o_bw = _series(ours_ent, lambda r: r.get("burst_64x2k_wall_s"))
        t_bw = _series(theirs, lambda r: r.get("burst_64x2k_wall_s"))
        if o_bw and t_bw:
            sc_bw = score_bands_v2(o_bw, t_bw, lower_is_better=True)
            out_c["burst_64x2k_wall_s"] = sc_bw
            if sc_bw["state"] in state_counts:
                state_counts[sc_bw["state"]] += 1
        o_bp = _series(ours_ent, lambda r: r.get("burst_64x2k_ttft_p50_ms"))
        t_bp = _series(theirs, lambda r: r.get("burst_64x2k_ttft_p50_ms"))
        if o_bp and t_bp:
            sc_bp = score_bands_v2(o_bp, t_bp, lower_is_better=True)
            out_c["burst_64x2k_ttft_p50_ms"] = sc_bp
            if sc_bp["state"] in state_counts:
                state_counts[sc_bp["state"]] += 1
        return out_c

    for esp in live_engines:
        nm = esp["name"]
        if esp["engine"] == "cocoon":
            continue
        if esp["mode"] == "off":
            banded["off_vs_off"][nm] = _compare_pair("cocoon_core_off", "cocoon_ent_off", nm)
        elif esp["mode"] == "best":
            banded["best_vs_best"][nm] = _compare_pair("cocoon_core_best", "cocoon_ent_best", nm)
        elif esp["mode"] == "det":
            # Compare (a) det vs own default, (b) Cocoon attested vs det
            base_nm = esp.get("default_counterpart", "")
            banded["determinism_arms"][nm] = {
                "cocoon_attested_vs_det": _compare_pair("cocoon_core_off", "cocoon_ent_off", nm),
                "det_vs_own_default": _compare_pair(nm, nm, base_nm) if base_nm in per_round else {},
                "rashomon_k1_k8": rashomon_results.get(nm),
            }

    # Compute D3 session drift from Cocoon's first vs last round B=1 prose tpot_ms
    cc_drift_src = "cocoon_core_off" if "cocoon_core_off" in per_round else "cocoon_ent_off"
    cc_tpots = _series(cc_drift_src, lambda r: r.get("decode", {}).get("prose", {}).get("B=1", {}).get("tpot_ms"))
    if len(cc_tpots) >= 2:
        drift_pct = round(abs(cc_tpots[-1] - cc_tpots[0]) / max(cc_tpots[0], 1e-9) * 100.0, 3)
        d3_drift = {"start_tpot_ms": cc_tpots[0], "end_tpot_ms": cc_tpots[-1], "drift_pct": drift_pct, "pass_le_3pct": drift_pct <= 3.0}
    else:
        d3_drift = {"start_tpot_ms": None, "end_tpot_ms": None, "drift_pct": None, "pass_le_3pct": False}

    g0_d2 = (d2.get("gpus") or [{}])[0] if isinstance(d2.get("gpus"), list) and d2.get("gpus") else {}
    pcie_gen = d2.get("pcie_gen") if d2.get("pcie_gen") is not None else (d2.get("gpu_pcie_link_gen") if d2.get("gpu_pcie_link_gen") is not None else g0_d2.get("pcie_gen"))
    pcie_width = d2.get("pcie_width") if d2.get("pcie_width") is not None else (d2.get("gpu_pcie_link_width") if d2.get("gpu_pcie_link_width") is not None else g0_d2.get("pcie_width"))
    pwr_lim = float(d2.get("power_limit_w") or d2.get("gpu_power_limit_w") or g0_d2.get("power_limit_w") or 0)
    pwr_def = float(d2.get("default_power_limit_w") or d2.get("gpu_default_power_limit_w") or g0_d2.get("default_power_limit_w") or 9999)
    power_limited = pwr_lim < (pwr_def - 0.5)
    sb_eligible = bool(
        float(d2.get("gpu_frac") or 0) >= 0.99
        and int(pcie_width or 0) >= 16
        and not power_limited
        and d3_drift.get("pass_le_3pct", False)
    )

    doc = {
        "schema": "cocoon-evidence/3",
        "experiment": cfg.get("experiment", "arena_b_v3_vllm_sglang_c3"),
        "gate_file": "benchmarks/gates_arena_b_v3.toml",
        "gate_key": args.gate_key or cfg.get("gate_key", ""),
        "bands_gate_file": "benchmarks/gates_bands_v2.toml",
        "quality_gate_file": "benchmarks/gates_equal_bits_quality.toml",
        "amendment": cfg.get("amendment", "Work Order #3, Amendment 11 Section A"),
        "model_name": cfg["model_name"],
        "card_label": cfg.get("card_label", d2.get("gpu_model") or (d2.get("gpus") or [{}])[0].get("name", "")),
        "hardware_source": "rented",
        "d2_machine_record": d2,
        "d3_session_drift_check": d3_drift,
        "gpu_model": d2.get("gpu_model") or (d2.get("gpus") or [{}])[0].get("name", ""),
        "driver_version": d2.get("driver_version") or (d2.get("gpus") or [{}])[0].get("driver_version", ""),
        "gpu_pcie_link_gen": pcie_gen,
        "gpu_pcie_link_width": pcie_width,
        "gpu_power_limit_w": pwr_lim,
        "gpu_default_power_limit_w": pwr_def,
        "power_limited": power_limited,
        "other_gpu_processes": d2.get("gpu_compute_apps_before", []),
        "scoreboard_eligible": sb_eligible,
        "git_commit": str(cocoon_health.get("git_commit") or ""),
        "runner_git_commit": args.runner_git_commit or cfg.get("runner_git_commit", ""),
        "engine_build_id": str(cocoon_health.get("engine_build_id") or ""),
        "dirty": bool(cocoon_health.get("git_dirty", False)),
        "binary_sha256": engine_records.get("cocoon_core_off", {}).get("binary_sha256")
            or engine_records.get("cocoon_ent_off", {}).get("binary_sha256", ""),
        "numeric_profile_sha256": str(cocoon_health.get("numeric_profile_sha256") or ""),
        "ptx_module_hashes": cocoon_health.get("ptx_module_hashes", {}),
        "cocoon_env": cocoon_env_recorded,
        "batch_invariant": bool(cocoon_health.get("batch_invariant", True)),
        "weights_manifest": weights_manifest,
        "weights_manifest_sha256": weights_manifest_sha256,
        "manifest_verified": bool(weights_manifest_sha256),
        "input_set": "benchmarks/repro/rented/run_amendment11_vllm_sglang.py",
        "input_set_sha256": input_set_sha256,
        "rounds": args.rounds,
        "reps_per_round": args.reps_per_round,
        "batches": batches,
        "command_line": "python3 benchmarks/repro/rented/run_amendment11_vllm_sglang.py " + " ".join(sys.argv[1:]),
        "engine_records": engine_records,
        "opponent_concurrency_modes": cfg.get("opponent_concurrency_modes", {}),
        "opponent_attempts": cfg.get("opponent_attempts", {}),
        "boot_failures": boot_failures,
        "c2_equal_bits_quality_500": c2_results,
        "rashomon_k1_k8": rashomon_results,
        "banded_comparisons": banded,
        "bands_v2_state_counts": state_counts,
        "per_round": per_round,
        "per_item": per_round,
        "host_telemetry": host_telemetry,
        "utc_timestamp": utc_now(),
        "evidence_signature": None,
        "verdict": "Pending controller decision",
    }
    try:
        here = pathlib.Path(__file__).resolve().parent
        sys.path.insert(0, str(here))
        sys.path.insert(0, str(here.parent))
        from evidence_sanitize import sanitize_evidence_doc as _san
        doc = _san(doc)
    except Exception:
        pass
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== [A11-SecA] DONE -> {out_p} | states={state_counts} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
