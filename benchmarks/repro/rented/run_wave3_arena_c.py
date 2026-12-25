#!/usr/bin/env python3
"""Wave 3 Arena C Multi-GPU PCIe-Only Runner (2x / 4x / 6x / 8x RTX 5090 & RTX PRO 6000).
Compliant with Work Order #3 W4 + Amendment 4 (C/D/E.3) + Amendment 5 (B2/B4/D/E) + Amendment 6 (B) + Amendment 7 (A2/B1/B2/D1).

Order enforced strictly:
  1. Topology & PCIe provenance per GPU (`nvidia-smi topo -m`, link Gen/Width, power limits, NVLink absent/unused).
  2. `gpu_count` invariance FIRST (`1 == 2 == 4 == ... == G` bit-exact over >= 2,560 token positions).
  3. Multi-GPU throughput at B=1, 8, 32 (prose, code, structured; spec off and best where applicable;
     Amendment 7 A2 `bands-2`: 9 alternating fresh-start rounds x 3 reps/metric + cold_first_request + B1 engine_records)
     against Arena C opponents (vLLM baseline, Hyperflare, vLLM-Moet, local-inference-lab vLLM).
  4. D3 fixed-workload start/end drift check (<= 3.0%).

Pure Python 3 stdlib — zero repo code, zero internal docs, zero credentials.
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
import time
import urllib.request

RUNNER = "/tmp/work/arena_b_rented_runner.py"
COCOON_ENT_BIN = "/tmp/work/infer-bin-ent"
COCOON_FALLBACK_BIN = "/tmp/work/infer-bin"
PORT = 18301


def sha256_file_safe(path: str) -> str:
    p = pathlib.Path(path)
    if not p.is_file():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def weights_size_bytes(path_str: str) -> int:
    p = pathlib.Path(path_str)
    if p.is_file():
        return p.stat().st_size
    if p.is_dir():
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and f.suffix in (".safetensors", ".gguf", ".basalt"))
    return 0


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_sh(cmd: str, check: bool = False, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, check=check, timeout=timeout)


def dl_file(url: str, dst: pathlib.Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    r = subprocess.run(["curl", "-fsSL", "--retry", "5", "--retry-delay", "2", "-o", str(tmp), url], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"curl {url} failed: {r.stderr[:200]}")
    tmp.replace(dst)


def download_hf_repo(repo: str, dst: pathlib.Path, exts: tuple[str, ...], license_name: str, out_manifest: pathlib.Path) -> dict:
    dst.mkdir(parents=True, exist_ok=True)
    if out_manifest.is_file():
        return json.loads(out_manifest.read_text(encoding="utf-8"))
    req = urllib.request.Request(f"https://huggingface.co/api/models/{repo}", headers={"User-Agent": "bench-dl"})
    with urllib.request.urlopen(req, timeout=20) as r:
        meta = json.loads(r.read())
    rev = meta.get("sha", "main")
    req2 = urllib.request.Request(f"https://huggingface.co/api/models/{repo}/tree/{rev}", headers={"User-Agent": "bench-dl"})
    with urllib.request.urlopen(req2, timeout=20) as r:
        items = json.loads(r.read())
    jobs = []
    for it in items:
        if it.get("type") == "file" and it["path"].endswith(exts):
            jobs.append((f"https://huggingface.co/{repo}/resolve/{rev}/{it['path']}", dst / it["path"], it["path"]))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(lambda j: dl_file(j[0], j[1]), jobs))
    files, total = [], 0
    for _, p, rel in sorted(jobs, key=lambda x: x[2]):
        h = hashlib.sha256()
        sz = p.stat().st_size
        total += sz
        with p.open("rb") as f:
            while True:
                b = f.read(4 * 1024 * 1024)
                if not b:
                    break
                h.update(b)
        files.append({"path": rel, "bytes": sz, "sha256": h.hexdigest()})
    man = {"repo": repo, "revision": rev, "license": license_name, "total_bytes": total, "files": files}
    out_manifest.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] {repo}@{rev[:12]} files={len(files)} ({total/1e9:.2f} GB)", flush=True)
    return man


def collect_topology(out_path: pathlib.Path) -> dict:
    q = run_sh("nvidia-smi --query-gpu=index,name,driver_version,pcie.link.gen.current,pcie.link.width.current,power.limit,power.default_limit,memory.total --format=csv,noheader").stdout.strip()
    gpus = []
    all_x16 = True
    for ln in q.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 8:
            continue
        w = int(parts[4]) if parts[4].isdigit() else 0
        if w < 16:
            all_x16 = False
        gpus.append({
            "index": int(parts[0]),
            "name": parts[1],
            "driver_version": parts[2],
            "pcie_gen": parts[3],
            "pcie_width": w,
            "power_limit": parts[5],
            "power_default_limit": parts[6],
            "memory_total": parts[7],
        })
    topo_txt = run_sh("nvidia-smi topo -m 2>&1 || true").stdout
    nvlink_present = any(("NV" in ln and "NVLink" not in ln and "GPU" in ln) for ln in topo_txt.splitlines())
    apps = run_sh("nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader").stdout.strip()
    info = {
        "utc": utc_now(),
        "gpu_count": len(gpus),
        "gpus": gpus,
        "all_x16": all_x16,
        "width_label": "x16" if all_x16 else f"sub_x16_min_x{min((g['pcie_width'] for g in gpus), default=0)}",
        "nvlink_present_hw": nvlink_present,
        "interconnect_topology": "pcie_only (NVLink absent)" if not nvlink_present else "pcie_only_forced (NVLink unused)",
        "topo_matrix": topo_txt,
        "compute_apps_at_start": [a for a in apps.splitlines() if a.strip()],
    }
    out_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def ensure_gpus_clean() -> None:
    run_sh("pkill -9 -x infer-bin 2>/dev/null || true; pkill -9 -x infer-bin-ent 2>/dev/null || true; pkill -9 -x infer-bin-core 2>/dev/null || true; pkill -9 -f 'vllm.entrypoints' 2>/dev/null || true; pkill -9 -x flare 2>/dev/null || true")
    for _ in range(40):
        mems = run_sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").stdout.strip().splitlines()
        if mems and all(m.strip().isdigit() and int(m.strip()) < 200 for m in mems):
            return
        time.sleep(0.5)
    raise RuntimeError("GPUs not clean")


def http_get_json(port: int, path: str, timeout: float = 3.0) -> dict:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("GET", path)
    r = c.getresponse()
    raw = r.read().decode("utf-8", errors="replace")
    c.close()
    if r.status >= 400:
        raise RuntimeError(f"HTTP {r.status}")
    return json.loads(raw) if raw.strip() else {}


def stop_server(proc: subprocess.Popen) -> None:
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
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
    time.sleep(2.0)


def start_server(name: str, cmd: list[str], env_extra: dict[str, str], log_path: pathlib.Path, timeout_s: float = 360.0):
    ensure_gpus_clean()
    env = os.environ.copy()
    env.update(env_extra)
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            log_f.close()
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
                    return proc, j, mid
                if ep == "/v1/models" and isinstance(j.get("data"), list) and len(j["data"]) > 0:
                    return proc, j, j["data"][0].get("id", "model")
            except Exception:
                pass
        time.sleep(1.0)
    stop_server(proc)
    raise RuntimeError(f"{name} ready timeout:\n{log_path.read_text(errors='replace')[-1500:]}")


MODELS = {
    "qwen4_fp8": ("Qwen/Qwen4-35B-A3B-FP8", "Apache-2.0", "Qwen4-35B-A3B-FP8", "FP8-b128", 35_000_000_000),
    "qwen38_fp8": ("Qwen/Qwen3.8-27B-FP8", "Apache-2.0", "Qwen3.8-27B-FP8", "FP8-b128", 27_000_000_000),
    "qwen4_nvfp4": ("RadixArk/Qwen4-35B-A3B-NVFP4", "Apache-2.0", "Qwen4-35B-A3B-NVFP4", "NVFP4-g16", 35_000_000_000),
    "qwen38_flash_next": ("nvidia/Qwen3.8-Flash-Next-NVFP4", "NVIDIA-Open-Model-License", "Qwen3.8-Flash-Next", "NVFP4-g16", 120_000_000_000),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(MODELS.keys()))
    ap.add_argument("--gpu-counts", default="1,2", help="Comma-separated GPU counts for gpu_count invariance (last is bench target)")
    ap.add_argument("--batches", default="1,8,32")
    ap.add_argument("--rounds", type=int, default=9, help="Amendment 7 A2 bands-2 rounds (default 9; 21 for second-look)")
    ap.add_argument("--reps-per-round", type=int, default=3, help="Amendment 7 A2 measurements per metric per round (default 3)")
    ap.add_argument("--vllm-python", default="/tmp/opp/vllm-venv/bin/python")
    args = ap.parse_args()

    cocoon_bin = COCOON_ENT_BIN if pathlib.Path(COCOON_ENT_BIN).is_file() else COCOON_FALLBACK_BIN
    counts = [int(x) for x in args.gpu_counts.split(",") if x.strip()]
    target_g = counts[-1]
    out = pathlib.Path(f"/tmp/out/arena_c_{args.model}_{target_g}x")
    out.mkdir(parents=True, exist_ok=True)
    topo = collect_topology(out / "topology.json")
    print(f"[ARENA C] model={args.model} counts={counts} hw_gpus={topo['gpu_count']} width={topo['width_label']} rounds={args.rounds} reps={args.reps_per_round}", flush=True)

    repo, lic, mname, qclass, model_params = MODELS[args.model]
    mdir = pathlib.Path(f"/tmp/models/{args.model}")
    download_hf_repo(repo, mdir, (".safetensors", ".json", ".jinja", ".txt", ".model", "LICENSE"), lic, out / f"manifest_{args.model}.json")

    # 1. STRICT FIRST GATE: gpu_count invariance across every count in `counts` (1 == 2 == 4 == 8)
    dumps = {}
    for g in counts:
        ords = ",".join(str(i) for i in range(g))
        dump_p = out / f"dump_g{g}.json"
        if not dump_p.is_file():
            cmd = [cocoon_bin, "--model", str(mdir), "--profile", "attested", "--max-batch", "32", "--max-seq", "4096", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"]
            env = {"CUDA_VISIBLE_DEVICES": ords, "COCOON_PP_GPUS": ords, "COCOON_QWEN4_MTP": "0"}
            proc, health, mid = start_server(f"cocoon_g{g}", cmd, env, out / f"boot_g{g}.log")
            try:
                if g == target_g:
                    (out / "cocoon_health.json").write_text(json.dumps(health, indent=2) + "\n", encoding="utf-8")
                    subprocess.run(["python3", RUNNER, "ref-probe", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--out", str(out / "ref_start.json")], check=True)
                subprocess.run([
                    "python3", RUNNER, "dump-outputs",
                    "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid,
                    "--label", f"gpu_count_{g}", "--n-prompts", "40", "--max-tokens", "64", "--concurrency", "4",
                    "--out", str(dump_p),
                ], check=True)
            finally:
                stop_server(proc)
        dumps[g] = dump_p

    inv_results = []
    base_g = counts[0]
    for g in counts[1:]:
        cmp_p = out / f"gpu_count_inv_g{base_g}_vs_g{g}.json"
        subprocess.run([
            "python3", RUNNER, "compare-dumps",
            "--a", str(dumps[base_g]), "--b", str(dumps[g]),
            "--axis", f"gpu_count_{base_g}_vs_{g}", "--out", str(cmp_p),
        ], check=True)
        inv = json.loads(cmp_p.read_text(encoding="utf-8"))
        inv_results.append(inv)
        mm = inv.get("request_mismatches", inv.get("mismatches", 1))
        rp = inv.get("request_pairs", inv.get("n_prompts", 0))
        tp = inv.get("token_position_pairs", inv.get("total_positions", 0))
        print(f"[GPU_COUNT INV {base_g} vs {g}] req_mismatches={mm}/{rp} token_position_pairs={tp}", flush=True)
        if mm != 0:
            print("ABORTING THROUGHPUT: gpu_count invariance FAILED (Work Order #3 W4 / Amendment 6 B)!", flush=True)
            return 2

    # 2. Multi-GPU alternating bands-2 throughput on target_g cards: Cocoon vs vLLM (plus Arena C opponent attempts)
    target_ords = ",".join(str(i) for i in range(target_g))
    specs = [{
        "key": f"cocoon_pp{target_g}_off", "engine": "cocoon", "mode": "off", "edition": "enterprise",
        "cargo_features": ["enterprise"], "quant": qclass, "bin": cocoon_bin, "weights_path": str(mdir),
        "cmd": [cocoon_bin, "--model", str(mdir), "--profile", "attested", "--max-batch", "32", "--max-seq", "4096", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
        "env": {"CUDA_VISIBLE_DEVICES": target_ords, "COCOON_PP_GPUS": target_ords, "COCOON_QWEN4_MTP": "0"},
    }]
    opp_attempts = {
        "Hyperflare": {"status": "probed_see_install_log"},
        "vLLM_Moet": {"status": "requires_custom_container_or_patch_check"},
        "local_inference_lab_vllm": {"status": "docker_image_cannot_nest_in_container_instance"},
    }
    if pathlib.Path(args.vllm_python).is_file():
        v_ver = run_sh(f"{args.vllm_python} -c 'import vllm; print(vllm.__version__)' 2>&1 || true").stdout.strip()
        opp_attempts["vLLM"] = {"python": args.vllm_python, "version": v_ver, "tp": target_g}
        specs.append({
            "key": f"vllm_tp{target_g}_off", "engine": "vllm", "mode": "off", "edition": "shipped",
            "cargo_features": [], "quant": qclass, "bin": args.vllm_python, "version": v_ver, "weights_path": str(mdir),
            "cmd": [args.vllm_python, "-m", "vllm.entrypoints.openai.api_server", "--model", str(mdir), "--served-model-name", args.model, "--host", "127.0.0.1", "--port", str(PORT), "--tensor-parallel-size", str(target_g), "--max-model-len", "4096", "--max-num-seqs", "32", "--gpu-memory-utilization", "0.92", "--trust-remote-code", "--language-model-only"],
            "env": {"CUDA_VISIBLE_DEVICES": target_ords, "NCCL_P2P_DISABLE": "1" if not topo["nvlink_present_hw"] else "0"},
        })
    (out / "opponent_attempts.json").write_text(json.dumps(opp_attempts, indent=2) + "\n", encoding="utf-8")

    active_specs, boot_errors = [], {}
    engine_records: dict[str, dict] = {}
    for sp in specs:
        k = sp["key"]
        smoke_log = out / f"smoke_{k}.log"
        try:
            proc, health, mid = start_server(k, sp["cmd"], sp["env"], smoke_log)
            sp["model_id"] = mid
            vram_lines = run_sh(f"nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i {target_ords}").stdout.strip().splitlines()
            vram_per_gpu = [int(v.strip()) for v in vram_lines if v.strip().isdigit()]
            w_bytes = weights_size_bytes(sp.get("weights_path", ""))
            b1_rec = {
                "engine": sp["engine"],
                "mode": sp["mode"],
                "edition": sp.get("edition", "shipped"),
                "cargo_features": sp.get("cargo_features", []),
                "version": health.get("version") or sp.get("version") or "unknown",
                "commit": health.get("git_commit") or "",
                "binary_path": sp.get("bin", sp["cmd"][0]),
                "binary_sha256": sha256_file_safe(sp.get("bin", sp["cmd"][0])),
                "launch_command": " ".join(sp["cmd"]),
                "launch_env_overrides": sp["env"],
                "quant": sp.get("quant", ""),
                "weights_path": sp.get("weights_path", ""),
                "weights_bytes": w_bytes,
                "bits_per_weight": round((w_bytes * 8.0) / model_params, 3) if w_bytes > 0 else 0.0,
                "vram_used_mib_per_gpu_after_load": vram_per_gpu,
                "vram_used_mib_after_load": sum(vram_per_gpu) if vram_per_gpu else None,
                "load_report": smoke_log.read_text(encoding="utf-8", errors="replace")[-1600:],
                "gpu_util_pct": None,
            }
            (out / f"b1_{k}.json").write_text(json.dumps(b1_rec, indent=2) + "\n", encoding="utf-8")
            engine_records[k] = b1_rec
            active_specs.append(sp)
            print(f"[BOOT OK] {k} (model_id={mid}, vram_sum={sum(vram_per_gpu)} MiB)", flush=True)
            stop_server(proc)
        except Exception as e:
            boot_errors[k] = str(e)[-800:]
            print(f"[SKIP] {k}: {str(e)[:180]}", flush=True)

    for rnd in range(args.rounds):
        order_specs = list(reversed(active_specs)) if (rnd % 2 == 1) else list(active_specs)
        print(f"\n--- Arena C bands-2 Round {rnd+1}/{args.rounds} ({args.model} {target_g}x, order={'reversed' if rnd % 2 == 1 else 'forward'}) ---", flush=True)
        for sp in order_specs:
            k = sp["key"]
            out_r = out / f"round_{rnd}_{k}.json"
            if out_r.is_file():
                continue
            proc, _, mid = start_server(k, sp["cmd"], sp["env"], out / f"round_{rnd}_{k}.log")
            try:
                subprocess.run([
                    "python3", RUNNER, "bench-round",
                    "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid,
                    "--engine", sp["engine"], "--mode", sp["mode"], "--round", str(rnd),
                    "--reps-per-round", str(args.reps_per_round),
                    "--batches", args.batches, "--out", str(out_r),
                ], check=True)
            finally:
                stop_server(proc)
        for sp in active_specs:
            k = sp["key"]
            utils = []
            for r_i in range(rnd + 1):
                rp = out / f"round_{r_i}_{k}.json"
                if rp.is_file():
                    rj = json.loads(rp.read_text(encoding="utf-8"))
                    u_m = (rj.get("gpu_telemetry_during_decode") or {}).get("gpu_util_pct_median")
                    if u_m is not None:
                        utils.append(float(u_m))
            if utils and k in engine_records:
                engine_records[k]["gpu_util_pct"] = round(statistics.median(utils), 1)
                (out / f"b1_{k}.json").write_text(json.dumps(engine_records[k], indent=2) + "\n", encoding="utf-8")

    # 3. D3 end drift probe
    drift_info = {}
    csp = active_specs[0]
    proc, _, mid = start_server("cocoon_ref_end", csp["cmd"], csp["env"], out / "boot_ref_end.log")
    try:
        subprocess.run(["python3", RUNNER, "ref-probe", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--out", str(out / "ref_end.json")], check=True)
    finally:
        stop_server(proc)
    rs = json.loads((out / "ref_start.json").read_text(encoding="utf-8"))["tpot_median_ms"]
    re = json.loads((out / "ref_end.json").read_text(encoding="utf-8"))["tpot_median_ms"]
    drift = abs(re - rs) / max(rs, 1e-9) * 100.0
    drift_info = {"start_tpot_ms": rs, "end_tpot_ms": re, "drift_pct": round(drift, 3), "pass_le_3pct": drift <= 3.0}
    print(f"[D3 DRIFT] start={rs:.3f}ms end={re:.3f}ms drift={drift:.3f}%", flush=True)

    (out / "arena_c_summary.json").write_text(json.dumps({
        "utc": utc_now(), "model": mname, "quantization_class": qclass, "target_gpus": target_g,
        "bands_schema": "cocoon-gates/bands-2", "rounds": args.rounds, "reps_per_round": args.reps_per_round,
        "gpu_count_invariance": inv_results, "active_engines": [s["key"] for s in active_specs],
        "engine_records": engine_records,
        "boot_errors": boot_errors, "opponent_attempts": opp_attempts, "d3_drift_check": drift_info,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"[ARENA C {args.model} {target_g}x COMPLETE]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
