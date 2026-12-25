#!/usr/bin/env python3
"""Rented multi-GPU VM benchmark and per-position raw-F32-logits invariance harness (Schema v3 / bands-2).
Pure Python 3 stdlib, neutral runtime naming, incremental per-stage JSON output, Amendment 7 B1/D2 compliant.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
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
import urllib.request

BIN_CORE = pathlib.Path("/workspace/bin/infer_core")
BIN_ENT = pathlib.Path("/workspace/bin/infer_ent")
PORT = 18401


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_sh(cmd: str, check: bool = False, timeout: int = 1200) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, check=check, timeout=timeout)


def sha256_file(p: pathlib.Path) -> str:
    if not p.is_file():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(4 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def probe_io_uring() -> dict:
    """Test whether io_uring_setup syscall (x86_64 __NR_io_uring_setup = 425) succeeds inside VM."""
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        buf = (ctypes.c_uint8 * 120)()
        fd = libc.syscall(425, ctypes.c_uint(8), ctypes.byref(buf))
        if fd >= 0:
            os.close(fd)
            return {"io_uring_available": True, "errno": 0}
        err = ctypes.get_errno()
        return {"io_uring_available": False, "errno": err, "strerror": os.strerror(err)}
    except Exception as exc:
        return {"io_uring_available": False, "error": str(exc)}


def snapshot_host_gpus() -> dict:
    """Capture host CPU load and all-GPU telemetry (Amendment 8 D4)."""
    q = run_sh(
        "nvidia-smi --query-gpu=index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits"
    ).stdout.strip()
    gpus = []
    for ln in q.splitlines():
        pts = [x.strip() for x in ln.split(",")]
        if len(pts) >= 4:
            gpus.append({
                "index": int(pts[0]),
                "util_pct": float(pts[1]),
                "mem_used_mib": int(float(pts[2])),
                "power_w": float(pts[3]),
            })
    load1, load5, load15 = os.getloadavg()
    return {
        "utc": utc_now(),
        "loadavg": [round(load1, 2), round(load5, 2), round(load15, 2)],
        "gpus": gpus,
    }


def collect_machine_topo(out_path: pathlib.Path) -> dict:
    q = run_sh(
        "nvidia-smi --query-gpu=index,name,driver_version,pcie.link.gen.current,pcie.link.width.current,"
        "power.limit,power.default_limit,memory.total --format=csv,noheader,nounits"
    ).stdout.strip()
    gpus = []
    for ln in q.splitlines():
        pts = [x.strip() for x in ln.split(",")]
        if len(pts) < 8:
            continue
        gpus.append({
            "index": int(pts[0]),
            "name": pts[1],
            "driver_version": pts[2],
            "pcie_gen": int(pts[3]) if pts[3].isdigit() else 0,
            "pcie_width": int(pts[4]) if pts[4].isdigit() else 0,
            "power_limit_w": float(pts[5]),
            "power_default_limit_w": float(pts[6]),
            "memory_total_mib": int(float(pts[7])),
        })
    topo_txt = run_sh("nvidia-smi topo -m 2>&1 || true").stdout
    apps_raw = run_sh(
        "nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader"
    ).stdout.strip()
    apps = [a for a in apps_raw.splitlines() if a.strip()]
    uname = run_sh("uname -a").stdout.strip()
    cpu_model = run_sh("lscpu | awk -F: '/Model name/{print $2; exit}'").stdout.strip()
    vcpus = os.cpu_count() or 0
    mem_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3), 1)
    io_u = probe_io_uring()
    all_x16 = bool(gpus) and all(g["pcie_width"] >= 16 for g in gpus)
    power_limited = bool(gpus) and any(g["power_limit_w"] < g["power_default_limit_w"] - 0.5 for g in gpus)
    doc = {
        "utc": utc_now(),
        "uname": uname,
        "cpu_model": cpu_model,
        "vcpus": vcpus,
        "ram_gb": mem_gb,
        "io_uring_probe": io_u,
        "gpu_count": len(gpus),
        "gpus": gpus,
        "all_x16": all_x16,
        "power_limited": power_limited,
        "interconnect_topology": "pcie_only (NVLink absent)",
        "topo_matrix": topo_txt,
        "other_gpu_processes": apps,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def dl_file(url: str, dst: pathlib.Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    r = subprocess.run(
        ["curl", "-fsSL", "--retry", "5", "--retry-delay", "2", "-o", str(tmp), url],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"curl {url} failed: {r.stderr[:240]}")
    tmp.replace(dst)


def download_hf_repo(
    repo: str, dst: pathlib.Path, exts: tuple[str, ...], license_name: str, manifest_out: pathlib.Path
) -> dict:
    dst.mkdir(parents=True, exist_ok=True)
    if manifest_out.is_file():
        return json.loads(manifest_out.read_text(encoding="utf-8"))
    req = urllib.request.Request(f"https://huggingface.co/api/models/{repo}", headers={"User-Agent": "bench-dl"})
    with urllib.request.urlopen(req, timeout=30) as r:
        meta = json.loads(r.read())
    rev = meta.get("sha", "main")
    req2 = urllib.request.Request(
        f"https://huggingface.co/api/models/{repo}/tree/{rev}", headers={"User-Agent": "bench-dl"}
    )
    with urllib.request.urlopen(req2, timeout=30) as r:
        items = json.loads(r.read())
    jobs = []
    for it in items:
        if it.get("type") == "file" and it["path"].endswith(exts):
            jobs.append((f"https://huggingface.co/{repo}/resolve/{rev}/{it['path']}", dst / it["path"], it["path"]))
    print(f"[DL] {repo}@{rev[:12]} ({len(jobs)} files) -> {dst}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(lambda j: dl_file(j[0], j[1]), jobs))
    files, total = [], 0
    for _, p, rel in sorted(jobs, key=lambda x: x[2]):
        sz = p.stat().st_size
        total += sz
        files.append({"rel_path": rel, "size_bytes": sz, "sha256": sha256_file(p)})
    m_sha = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    man = {
        "model_path": str(dst),
        "repo": repo,
        "revision": rev,
        "license": license_name,
        "file_count": len(files),
        "total_bytes": total,
        "weights_manifest_sha256": m_sha,
        "files": files,
    }
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] {repo}@{rev[:12]} total={total/1e9:.2f} GB sha256={m_sha[:16]}", flush=True)
    return man


def ensure_gpus_clean() -> None:
    run_sh(
        "docker rm -f $(docker ps -aq --filter name=vllm_bench_) 2>/dev/null || true; "
        "pkill -9 -x infer_core 2>/dev/null || true; "
        "pkill -9 -x infer_ent 2>/dev/null || true; "
        "pkill -9 -f 'vllm.entrypoints' 2>/dev/null || true; "
        "pkill -9 -x flare 2>/dev/null || true; "
        "pkill -9 -x basalt 2>/dev/null || true; "
        "pkill -9 -x llama-server 2>/dev/null || true"
    )
    for _ in range(40):
        mems = run_sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").stdout.strip().splitlines()
        if mems and all(m.strip().isdigit() and int(m.strip()) < 250 for m in mems):
            return
        time.sleep(0.5)
    raise RuntimeError("GPUs did not clear < 250 MiB")


def run_logits_sha_pass(
    binary: pathlib.Path,
    model_dir: pathlib.Path,
    jsonl_path: pathlib.Path,
    out_json: pathlib.Path,
    gpu_ids: list[int],
    use_tp: bool,
    max_seq: int = 2048,
    extra_env: dict[str, str] | None = None,
) -> dict:
    ensure_gpus_clean()
    env = os.environ.copy()
    if use_tp and len(gpu_ids) > 1:
        env["COCOON_TP_GPUS"] = ",".join(str(g) for g in gpu_ids)
        env["COCOON_SM120_FP8_KTREE"] = "1"
        env.pop("CUDA_VISIBLE_DEVICES", None)
    elif len(gpu_ids) > 1:
        env["COCOON_PP_GPUS"] = ",".join(str(g) for g in gpu_ids)
        env.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[0])
        if use_tp:
            env["COCOON_SM120_FP8_KTREE"] = "1"
        env.pop("COCOON_TP_GPUS", None)
        env.pop("COCOON_PP_GPUS", None)
    if extra_env:
        env.update(extra_env)
    wave_b = 4 if len(gpu_ids) == 1 else 16
    cmd = [
        str(binary),
        "--model", str(model_dir),
        "--profile", "attested",
        "--max-seq", str(max_seq),
        "--eval-trajectory-batch", str(wave_b),
        "--eval-gen-logits-sha", str(jsonl_path),
        "--eval-out", str(out_json),
    ]
    log_p = out_json.with_suffix(".log")
    t0 = time.time()
    with log_p.open("w", encoding="utf-8") as lf:
        r = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=3600)
    dt = round(time.time() - t0, 2)
    if r.returncode != 0 or not out_json.is_file():
        tail = log_p.read_text(encoding="utf-8", errors="replace")[-2000:] if log_p.is_file() else ""
        raise RuntimeError(f"eval-gen-logits-sha failed rc={r.returncode} dt={dt}s:\n{tail}")
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    print(
        f"[LOGITS-SHA] {out_json.name} gpus={gpu_ids} tp={use_tp} done in {dt}s "
        f"pos={doc.get('total_positions_hashed')} sha={str(doc.get('combined_logits_sha256',''))[:16]}",
        flush=True,
    )
    return doc


def compare_logits_runs(ref_doc: dict, cand_doc: dict) -> dict:
    ref_map = {r["id"]: r for r in ref_doc["items"]}
    cand_map = {r["id"]: r for r in cand_doc["items"]}
    assert set(ref_map.keys()) == set(cand_map.keys())
    n_prompts = len(ref_map)
    text_mm, logits_mm, tok_mm, total_pos = 0, 0, 0, 0
    distinct_out = set()
    diffs = []
    for iid in sorted(ref_map.keys()):
        a, b = ref_map[iid], cand_map[iid]
        distinct_out.add(a["text_sha256"])
        total_pos += int(a.get("positions_hashed", len(a["token_ids"])))
        t_eq = (a["text_sha256"] == b["text_sha256"])
        tok_eq = (a["token_ids"] == b["token_ids"])
        l_eq = (a["logits_sha256"] == b["logits_sha256"])
        if not t_eq:
            text_mm += 1
        if not tok_eq:
            tok_mm += 1
        if not l_eq:
            logits_mm += 1
            first_pos = None
            for i, (ha, hb) in enumerate(zip(a.get("pos_logits_sha256", []), b.get("pos_logits_sha256", []))):
                if ha != hb:
                    first_pos = i
                    break
            diffs.append({
                "id": iid,
                "text_match": t_eq,
                "tokens_match": tok_eq,
                "first_logits_diff_pos": first_pos,
                "ref_sha": a["logits_sha256"][:16],
                "cand_sha": b["logits_sha256"][:16],
            })
    return {
        "n_prompts": n_prompts,
        "distinct_outputs": len(distinct_out),
        "total_positions_compared": total_pos,
        "ref_combined_logits_sha256": ref_doc.get("combined_logits_sha256", ""),
        "cand_combined_logits_sha256": cand_doc.get("combined_logits_sha256", ""),
        "ref_combined_text_sha256": ref_doc.get("combined_text_sha256", ""),
        "cand_combined_text_sha256": cand_doc.get("combined_text_sha256", ""),
        "text_mismatches": text_mm,
        "token_id_mismatches": tok_mm,
        "logits_sha_mismatches": logits_mm,
        "diffs_sample": diffs[:20],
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
    body = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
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
    time.sleep(2.0)


def start_srv(
    name: str, cmd: list[str], env_extra: dict[str, str], log_path: pathlib.Path,
    docker_name: str = "", timeout_s: float = 480.0
):
    ensure_gpus_clean()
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
                if ep == "/health" and (
                    j.get("status") in ("ok", "ready") or j.get("loaded") is True or "numeric_profile_sha256" in j
                ):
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
        time.sleep(1.0)
    stop_srv(proc, docker_name)
    raise RuntimeError(f"{name} timeout:\n{log_path.read_text(errors='replace')[-1500:]}")


def sample_gpu_util(gpu_ids: list[int], stop_ev: threading.Event, out_utils: list[float], out_vrams: list[int]) -> None:
    gstr = ",".join(str(g) for g in gpu_ids)
    while not stop_ev.is_set():
        try:
            r = run_sh(
                f"nvidia-smi -i {gstr} --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits"
            ).stdout.strip()
            us, vs = [], []
            for ln in r.splitlines():
                p = [x.strip() for x in ln.split(",")]
                if len(p) >= 2:
                    us.append(float(p[0]))
                    vs.append(int(float(p[1])))
            if us:
                out_utils.append(sum(us) / len(us))
            if vs:
                out_vrams.append(sum(vs))
        except Exception:
            pass
        stop_ev.wait(0.5)


def extract_load_report(log_path: pathlib.Path, vram_mib: int | None, gpu_count: int) -> str:
    txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    lines = [
        ln.strip() for ln in txt.splitlines()
        if any(k in ln.lower() for k in ("booted", "vram", "memory", "kv cache", "loaded", "tp=", "graph", "listening", "ready"))
    ]
    excerpt = " | ".join(lines[:4])[:320]
    return f"gpus={gpu_count} total_vram_mib={vram_mib} {excerpt}".strip()


def run_bands2_pair(
    out_path: pathlib.Path,
    topo: dict,
    model_name: str,
    model_dir: pathlib.Path,
    weights_manifest: dict,
    model_params_b: float,
    gpu_ids: list[int],
    ours_spec: dict,
    theirs_spec: dict,
    rounds: int,
    reps: int,
    batches: list[int],
    prompts: list[str],
    prompt_2k: str,
    meta_info: dict,
    spec_mode: str,
    runner_git_commit: str,
    workload_prompts: dict[str, list[str]] | None = None,
    boot_timeout_s: float = 600.0,
) -> dict:
    work_dir = out_path.parent / (out_path.stem + "_rounds")
    work_dir.mkdir(parents=True, exist_ok=True)
    rounds_data = []
    ours_health = {}
    ours_load_report = ""
    theirs_load_report = ""
    input_set_sha = hashlib.sha256(
        json.dumps(
            {"prompts": prompts, "workload_prompts": workload_prompts or {}, "prompt_2k": prompt_2k},
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    for rnd in range(rounds):
        rf = work_dir / f"round_{rnd:02d}.json"
        if rf.is_file():
            rd = json.loads(rf.read_text(encoding="utf-8"))
            rounds_data.append(rd)
            print(f"[RESUME] {out_path.name} round {rnd+1}/{rounds}", flush=True)
            continue
        order = ["ours", "theirs"] if (rnd % 2 == 0) else ["theirs", "ours"]
        rd = {"round": rnd, "order": order, "utc": utc_now(), "host_start": snapshot_host_gpus(), "results": {}}
        for side in order:
            sp = ours_spec if side == "ours" else theirs_spec
            logp = work_dir / f"r{rnd:02d}_{side}.log"
            proc, health, mid, boot_s = start_srv(
                sp["name"], sp["cmd"], sp["env"], logp, docker_name=sp.get("docker_name", ""), timeout_s=boot_timeout_s
            )
            if side == "ours" and not ours_health and isinstance(health, dict):
                ours_health = health
            utils, vrams = [], []
            stop_ev = threading.Event()
            th = threading.Thread(target=sample_gpu_util, args=(gpu_ids, stop_ev, utils, vrams), daemon=True)
            th.start()
            try:
                cold_req = http_chat_stream(PORT, mid, prompts[0], 32)
                cells = {}
                if workload_prompts:
                    for wname, wprompts in workload_prompts.items():
                        for b in batches:
                            rep_vals = [measure_batch(PORT, mid, wprompts, b, 128) for _ in range(reps)]
                            cells[f"{wname}_b{b}_tpot_ms"] = {
                                "median_ms": round(statistics.median([x["median_tpot_ms"] for x in rep_vals]), 3),
                                "agg_tok_s_median": round(statistics.median([x["agg_tok_s"] for x in rep_vals]), 2),
                                "reps": rep_vals,
                            }
                else:
                    for b in batches:
                        rep_vals = [measure_batch(PORT, mid, prompts, b, 128) for _ in range(reps)]
                        cells[f"decode_b{b}_tpot_ms"] = {
                            "median_ms": round(statistics.median([x["median_tpot_ms"] for x in rep_vals]), 3),
                            "agg_tok_s_median": round(statistics.median([x["agg_tok_s"] for x in rep_vals]), 2),
                            "reps": rep_vals,
                        }
                # Warm up 2K prefill once (compile/capture) then salt every timed rep at position 0
                # so no engine can serve cold ttft_2k_ms from prefix cache (Rule R3 fair cold prefill).
                _ = http_chat_stream(PORT, mid, f"[warmup-r{rnd}] " + prompt_2k, 4)
                ttft_reps = [
                    http_chat_stream(PORT, mid, f"[cold-r{rnd}-k{rep_i}-s{rnd*97+rep_i*31}] " + prompt_2k, 16)
                    for rep_i in range(reps)
                ]
                cells["ttft_2k_ms"] = {
                    "median_ms": round(statistics.median([x["ttft_ms"] for x in ttft_reps]), 3),
                    "reps": ttft_reps,
                }
                vram_med = int(statistics.median(vrams)) if vrams else None
                util_med = round(statistics.median(utils), 1) if utils else None
                rd["results"][side] = {
                    "status": "ok",
                    "boot_s": boot_s,
                    "cold_first_request": cold_req,
                    "gpu_util_median_pct": util_med,
                    "vram_used_mib": vram_med,
                    "cells": cells,
                }
                if side == "ours" and not ours_load_report:
                    ours_load_report = extract_load_report(logp, vram_med, len(gpu_ids))
                if side == "theirs" and not theirs_load_report:
                    theirs_load_report = extract_load_report(logp, vram_med, len(gpu_ids))
                c_str = " | ".join(f"{k}={v['median_ms']}" for k, v in cells.items())
                print(f"  [R{rnd+1}/{rounds} {sp['name']:16s}] {c_str} | boot={boot_s}s | util={util_med}%", flush=True)
            finally:
                stop_ev.set()
                th.join(timeout=2.0)
                stop_srv(proc, sp.get("docker_name", ""))
        rd["host_end"] = snapshot_host_gpus()
        rf.write_text(json.dumps(rd, indent=2) + "\n", encoding="utf-8")
        rounds_data.append(rd)

    if workload_prompts:
        metric_keys = [f"{w}_b{b}_tpot_ms" for w in workload_prompts.keys() for b in batches] + ["ttft_2k_ms"]
    else:
        metric_keys = [f"decode_b{b}_tpot_ms" for b in batches] + ["ttft_2k_ms"]
    bands = {}
    state_counts = {"ahead": 0, "tie": 0, "behind": 0, "unresolved": 0, "unstable": 0}
    for mk in metric_keys:
        o_vals = [r["results"]["ours"]["cells"][mk]["median_ms"] for r in rounds_data]
        t_vals = [r["results"]["theirs"]["cells"][mk]["median_ms"] for r in rounds_data]
        sc = score_bands2(o_vals, t_vals)
        bands[mk] = sc
        state_counts[sc["state"]] = state_counts.get(sc["state"], 0) + 1

    g0 = topo["gpus"][gpu_ids[0]]
    ours_bpw = round(weights_manifest["total_bytes"] * 8.0 / (model_params_b * 1e9), 2)
    theirs_bytes = theirs_spec.get("weights_bytes", weights_manifest["total_bytes"])
    theirs_bpw = round(theirs_bytes * 8.0 / (model_params_b * 1e9), 2)
    doc = {
        "schema": "cocoon-evidence/3",
        "experiment": out_path.stem,
        "bands_schema": "cocoon-gates/bands-2",
        "bands_gate_file": "benchmarks/gates_bands_v2.toml",
        "spec_mode": spec_mode,
        "rounds": rounds,
        "reps_per_round": reps,
        "model_name": model_name,
        "model_path": str(model_dir),
        "gpu_count": len(gpu_ids),
        "gpu_ids": gpu_ids,
        "interconnect_topology": topo["interconnect_topology"],
        "git_commit": ours_health.get("git_commit", ""),
        "runner_git_commit": runner_git_commit,
        "engine_build_id": ours_health.get("engine_build_id", ""),
        "dirty": bool(ours_health.get("git_dirty", False)),
        "binary_sha256": sha256_file(pathlib.Path(ours_spec["binary"])),
        "numeric_profile_sha256": ours_health.get("numeric_profile_sha256", ""),
        "ptx_module_hashes": ours_health.get("ptx_module_hashes", {}),
        "batch_invariant": bool(ours_health.get("batch_invariant", False)),
        "input_set_sha256": input_set_sha,
        "cocoon_env": ours_spec["env"],
        "command_line": " ".join(sys.argv),
        "weights_manifest": weights_manifest,
        "weights_manifest_sha256": weights_manifest["weights_manifest_sha256"],
        "gpu_model": g0["name"],
        "driver_version": g0["driver_version"],
        "gpu_pcie_link_gen": g0["pcie_gen"],
        "gpu_pcie_link_width": g0["pcie_width"],
        "gpu_power_limit_w": g0["power_limit_w"],
        "gpu_default_power_limit_w": g0["power_default_limit_w"],
        "power_limited": topo["power_limited"],
        "scoreboard_eligible": bool(topo["all_x16"] and not topo["power_limited"] and len(topo["other_gpu_processes"]) == 0),
        "other_gpu_processes": topo["other_gpu_processes"],
        "rented_machine": meta_info,
        "engine_records": {
            "ours": {
                "engine": "cocoon",
                "version": ours_spec["version"],
                "binary_sha256": sha256_file(pathlib.Path(ours_spec["binary"])),
                "launch_command": " ".join(ours_spec["cmd"]),
                "weights_bytes": weights_manifest["total_bytes"],
                "bits_per_weight": ours_bpw,
                "load_report": ours_load_report or f"gpus={len(gpu_ids)}",
                "vram_used_mib": int(statistics.median([r["results"]["ours"]["vram_used_mib"] for r in rounds_data if r["results"]["ours"]["vram_used_mib"]])),
                "gpu_util_pct": round(statistics.median([r["results"]["ours"]["gpu_util_median_pct"] for r in rounds_data if r["results"]["ours"]["gpu_util_median_pct"] is not None]), 1),
            },
            "theirs": {
                "engine": theirs_spec["name"],
                "version": theirs_spec["version"],
                "binary_sha256": theirs_spec.get("digest") or (sha256_file(pathlib.Path(theirs_spec["binary"])) if theirs_spec.get("binary") and pathlib.Path(theirs_spec["binary"]).is_file() else ""),
                "launch_command": " ".join(theirs_spec["cmd"]),
                "weights_bytes": theirs_bytes,
                "bits_per_weight": theirs_bpw,
                "load_report": theirs_load_report or f"gpus={len(gpu_ids)}",
                "vram_used_mib": int(statistics.median([r["results"]["theirs"]["vram_used_mib"] for r in rounds_data if r["results"]["theirs"]["vram_used_mib"]])),
                "gpu_util_pct": round(statistics.median([r["results"]["theirs"]["gpu_util_median_pct"] for r in rounds_data if r["results"]["theirs"]["gpu_util_median_pct"] is not None]), 1),
            },
        },
        "banded_comparisons": bands,
        "bands_v2": bands,
        "bands_v2_state_counts": state_counts,
        "per_item": rounds_data,
        "evidence_signature": None,
        "verdict": "Pending controller decision",
        "utc_timestamp": utc_now(),
    }
    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"[SAVED] {out_path} states={state_counts}", flush=True)
    return doc


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p0 = sub.add_parser("topo")
    p0.add_argument("--out", required=True)

    p1 = sub.add_parser("dl")
    p1.add_argument("--repo", required=True)
    p1.add_argument("--dst", required=True)
    p1.add_argument("--license", default="Apache-2.0")
    p1.add_argument("--manifest-out", required=True)

    p2 = sub.add_parser("logits-inv")
    p2.add_argument("--model-name", required=True)
    p2.add_argument("--model-dir", required=True)
    p2.add_argument("--manifest", required=True)
    p2.add_argument("--topo", required=True)
    p2.add_argument("--meta", required=True)
    p2.add_argument("--health-json", default="")
    p2.add_argument("--runner-git-commit", default="")
    p2.add_argument("--t0-jsonl", required=True)
    p2.add_argument("--t08-jsonl", required=True)
    p2.add_argument("--gpu-counts", default="2,4,8")
    p2.add_argument("--use-tp", action="store_true")
    p2.add_argument("--max-seq", type=int, default=2048)
    p2.add_argument("--out", required=True)

    p3 = sub.add_parser("bands2-tp")
    p3.add_argument("--model-name", required=True)
    p3.add_argument("--model-dir", required=True)
    p3.add_argument("--model-params-b", type=float, default=27.0)
    p3.add_argument("--manifest", required=True)
    p3.add_argument("--topo", required=True)
    p3.add_argument("--meta", required=True)
    p3.add_argument("--runner-git-commit", default="")
    p3.add_argument("--spec-mode", default="off")
    p3.add_argument("--num-gpus", type=int, required=True)
    p3.add_argument("--opponent", choices=["vllm", "hyperflare", "basalt"], required=True)
    p3.add_argument("--ours-version", default="cycle3-r45")
    p3.add_argument("--opponent-bin", required=True)
    p3.add_argument("--opponent-version", required=True)
    p3.add_argument("--opponent-digest", default="")
    p3.add_argument("--opponent-model-dir", default="")
    p3.add_argument("--opponent-weights-bytes", type=int, default=0)
    p3.add_argument("--opponent-extra-args", default="")
    p3.add_argument("--opponent-env", default="")
    p3.add_argument("--opponent-name", default="")
    p3.add_argument("--opponent-entrypoint", default="")
    p3.add_argument("--opponent-cache-dir", default="/workspace/vllm_cache")
    p3.add_argument("--boot-timeout", type=float, default=600.0)
    p3.add_argument("--ours-extra-args", default="")
    p3.add_argument("--ours-env", default="")
    p3.add_argument("--split-workloads", action="store_true")
    p3.add_argument("--rounds", type=int, default=9)
    p3.add_argument("--reps", type=int, default=3)
    p3.add_argument("--batches", default="1,8,32")
    p3.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.cmd == "topo":
        doc = collect_machine_topo(pathlib.Path(args.out))
        print(json.dumps({"gpu_count": doc["gpu_count"], "all_x16": doc["all_x16"], "io_uring": doc["io_uring_probe"], "other_apps": doc["other_gpu_processes"]}))
        return 0

    if args.cmd == "dl":
        download_hf_repo(args.repo, pathlib.Path(args.dst), (".safetensors", ".json", ".txt", ".model", ".tiktoken", ".jinja", ".py"), args.license, pathlib.Path(args.manifest_out))
        return 0

    if args.cmd == "logits-inv":
        topo = json.loads(pathlib.Path(args.topo).read_text())
        man = json.loads(pathlib.Path(args.manifest).read_text())
        meta = json.loads(pathlib.Path(args.meta).read_text())
        health_doc = json.loads(pathlib.Path(args.health_json).read_text()) if args.health_json and pathlib.Path(args.health_json).is_file() else {}
        counts = [int(x) for x in args.gpu_counts.split(",") if x.strip()]
        out_p = pathlib.Path(args.out)
        wdir = out_p.parent / (out_p.stem + "_raw")
        wdir.mkdir(parents=True, exist_ok=True)
        runs = {"t0": {}, "t08": {}}
        for temp_k, jpath in (("t0", pathlib.Path(args.t0_jsonl)), ("t08", pathlib.Path(args.t08_jsonl))):
            for g in counts:
                gids = list(range(g))
                raw_out = wdir / f"{temp_k}_g{g}.json"
                if raw_out.is_file():
                    runs[temp_k][str(g)] = json.loads(raw_out.read_text())
                else:
                    runs[temp_k][str(g)] = run_logits_sha_pass(
                        BIN_ENT, pathlib.Path(args.model_dir), jpath, raw_out, gids, args.use_tp, max_seq=args.max_seq
                    )
        comps = {"t0": {}, "t08": {}}
        base_g = str(counts[0])
        for temp_k in ("t0", "t08"):
            ref = runs[temp_k][base_g]
            for g in counts[1:]:
                comps[temp_k][f"g{base_g}_vs_g{g}"] = compare_logits_runs(ref, runs[temp_k][str(g)])
        ref0 = runs["t0"][base_g]
        g0 = topo["gpus"][0]
        per_item = []
        for temp_k in ("t0", "t08"):
            for r in runs[temp_k][base_g]["items"]:
                row = {
                    "temp_pass": temp_k,
                    "id": r["id"],
                    "n_tokens": len(r["token_ids"]),
                    "positions_hashed": int(r.get("positions_hashed", len(r["token_ids"]))),
                    f"g{base_g}_text_sha256": r["text_sha256"],
                    f"g{base_g}_logits_sha256": r["logits_sha256"],
                }
                for g in counts[1:]:
                    cand = next(x for x in runs[temp_k][str(g)]["items"] if x["id"] == r["id"])
                    row[f"g{g}_text_match"] = (cand["text_sha256"] == r["text_sha256"])
                    row[f"g{g}_logits_match"] = (cand["logits_sha256"] == r["logits_sha256"])
                per_item.append(row)
        pass_summary = {}
        for temp_k in ("t0", "t08"):
            pass_summary[temp_k] = {}
            for g in counts:
                rd = runs[temp_k][str(g)]
                pass_summary[temp_k][f"g{g}"] = {
                    "n_prompts": rd.get("n_prompts", len(rd["items"])),
                    "total_positions_hashed": rd.get("total_positions_hashed"),
                    "total_tokens_generated": rd.get("total_tokens_generated"),
                    "elapsed_s": rd.get("elapsed_s"),
                    "combined_logits_sha256": rd.get("combined_logits_sha256"),
                    "combined_text_sha256": rd.get("combined_text_sha256"),
                }
        t0_sha = sha256_file(pathlib.Path(args.t0_jsonl))
        t08_sha = sha256_file(pathlib.Path(args.t08_jsonl))
        in_sha = hashlib.sha256(f"{t0_sha}:{t08_sha}".encode("utf-8")).hexdigest()
        doc = {
            "schema": "cocoon-evidence/3",
            "experiment": out_p.stem,
            "hash_scope": "f32_logits_every_position",
            "controller_note_ref": "Controller note 2026-12-14 item 3",
            "model_name": args.model_name,
            "model_path": args.model_dir,
            "gpu_counts": counts,
            "parallel_mode": "TP" if (args.use_tp and counts[-1] > 1) else ("single_gpu" if counts == [1] else "PP"),
            "distinct_prompts": len(ref0["items"]),
            "tokens_per_prompt": 1024,
            "input_set_sha256": in_sha,
            "t0_input_sha256": t0_sha,
            "t08_input_sha256": t08_sha,
            "interconnect_topology": topo["interconnect_topology"],
            "git_commit": ref0.get("git_commit", "") or health_doc.get("git_commit", ""),
            "runner_git_commit": args.runner_git_commit,
            "engine_build_id": ref0.get("engine_build_id", "") or health_doc.get("engine_build_id", ""),
            "dirty": bool(ref0.get("git_dirty", ref0.get("dirty", False))),
            "binary_sha256": sha256_file(BIN_ENT),
            "numeric_profile_sha256": ref0.get("numeric_profile_sha256", "") or health_doc.get("numeric_profile_sha256", ""),
            "ptx_module_hashes": ref0.get("ptx_module_hashes") or health_doc.get("ptx_module_hashes", {}),
            "batch_invariant": bool(ref0.get("batch_invariant", False)),
            "cocoon_env": {"COCOON_TP_GPUS": f"0..{counts[-1]-1}", "COCOON_SM120_FP8_KTREE": "1"} if (args.use_tp and counts[-1] > 1) else {},
            "command_line": " ".join(sys.argv),
            "weights_manifest": man,
            "weights_manifest_sha256": man["weights_manifest_sha256"],
            "gpu_model": g0["name"],
            "driver_version": g0["driver_version"],
            "gpu_pcie_link_gen": g0["pcie_gen"],
            "gpu_pcie_link_width": g0["pcie_width"],
            "gpu_power_limit_w": g0["power_limit_w"],
            "gpu_default_power_limit_w": g0["power_default_limit_w"],
            "power_limited": topo["power_limited"],
            "scoreboard_eligible": bool(topo["all_x16"] and not topo["power_limited"]),
            "other_gpu_processes": topo["other_gpu_processes"],
            "rented_machine": meta,
            "pass_summary": pass_summary,
            "comparisons": comps,
            "per_item": per_item,
            "evidence_signature": None,
            "verdict": "Pending controller decision",
            "utc_timestamp": utc_now(),
        }
        out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(f"[SAVED LOGITS INV] {out_p} summary={json.dumps(comps)}", flush=True)
        return 0

    if args.cmd == "bands2-tp":
        topo = json.loads(pathlib.Path(args.topo).read_text())
        man = json.loads(pathlib.Path(args.manifest).read_text())
        meta = json.loads(pathlib.Path(args.meta).read_text())
        gids = list(range(args.num_gpus))
        gstr = ",".join(str(g) for g in gids)
        batches = [int(x) for x in args.batches.split(",") if x.strip()]
        prompts = [
            "Write a clean Python implementation of a red-black tree with insert and search.",
            "Explain the physics of superconducting Josephson junctions in clear prose.",
            "Return a JSON schema for a distributed rate limiter with token bucket fields.",
            "Implement Dijkstra shortest path in Rust using BinaryHeap with comments.",
            "Summarize the architectural trade-offs between PCIe Gen5 and NVLink fabrics.",
            "Write a SQL query with window functions to compute 7-day rolling revenue.",
            "Derive the closed-form solution to the one-dimensional heat equation.",
            "Implement a lock-free ring buffer in C++20 with acquire-release atomics.",
        ]
        prompt_2k = " ".join(
            ["Analyze the following technical specification section carefully:"]
            + [f"Section {i}: deterministic execution requires fixed reduction trees across all batch sizes and devices." for i in range(115)]
        ) + " Summarize the key requirement in two sentences."
        ours_env = {"COCOON_MAX_BATCH": "64"}
        if args.num_gpus > 1:
            ours_env["COCOON_TP_GPUS"] = gstr
            ours_env["COCOON_SM120_FP8_KTREE"] = "1"
        else:
            ours_env["CUDA_VISIBLE_DEVICES"] = "0"
            ours_env["COCOON_SM120_FP8_KTREE"] = "1"
        for kv in [x for x in args.ours_env.split(",") if "=" in x]:
            k, v = kv.split("=", 1)
            ours_env[k.strip()] = v.strip()
        opp_env = {}
        for kv in [x for x in args.opponent_env.split(",") if "=" in x]:
            k, v = kv.split("=", 1)
            opp_env[k.strip()] = v.strip()
        ours_extra = [x for x in args.ours_extra_args.split() if x]
        opp_extra = [x for x in args.opponent_extra_args.split() if x]
        ours_spec = {
            "name": f"cocoon_tp{args.num_gpus}",
            "version": args.ours_version,
            "binary": str(BIN_ENT),
            "cmd": [str(BIN_ENT), "--model", args.model_dir, "--host", "127.0.0.1", "--port", str(PORT), "--max-seq", "8192", "--profile", "attested", "--no-ledger"] + ours_extra,
            "env": ours_env,
        }
        if args.opponent == "vllm":
            opp_name = args.opponent_name or f"vllm_tp{args.num_gpus}"
            cname = f"{opp_name}_bench"
            model_rel = pathlib.Path(args.model_dir).name
            vllm_cmd = [
                "docker", "run", "--rm", "--name", cname,
                "--gpus", f'"device={gstr}"', "-e", "NVIDIA_DISABLE_REQUIRE=1",
                "--ipc=host", "--network=host",
                "-v", "/workspace/model<local-models>/models:ro",
                "-v", f"{args.opponent_cache_dir}:/root/.cache",
            ]
            if args.opponent_entrypoint:
                vllm_cmd += ["--entrypoint", args.opponent_entrypoint]
            vllm_cmd.append(args.opponent_bin)
            if args.opponent_entrypoint == "vllm":
                vllm_cmd += ["serve", f"/models/{model_rel}"]
            else:
                vllm_cmd += ["--model", f"/models/{model_rel}"]
            vllm_cmd += [
                "--served-model-name", "model",
                "--host", "127.0.0.1", "--port", str(PORT),
                "--tensor-parallel-size", str(args.num_gpus),
                "--max-model-len", "8192",
                "--gpu-memory-utilization", "0.90",
                "--kv-cache-dtype", "fp8",
                "--trust-remote-code",
            ] + opp_extra
            theirs_spec = {
                "name": opp_name,
                "version": args.opponent_version,
                "binary": args.opponent_bin,
                "digest": args.opponent_digest,
                "docker_name": cname,
                "cmd": vllm_cmd,
                "env": opp_env,
            }
        elif args.opponent == "basalt":
            b_dir = args.opponent_model_dir or args.model_dir
            theirs_spec = {
                "name": f"basalt_g{args.num_gpus}",
                "version": args.opponent_version,
                "binary": args.opponent_bin,
                "digest": args.opponent_digest,
                "cmd": [
                    args.opponent_bin, "serve", b_dir,
                    "--host", "127.0.0.1", "--port", str(PORT),
                ] + opp_extra,
                "env": {**{"CUDA_VISIBLE_DEVICES": gstr}, **opp_env},
            }
        else:
            hf_dir = args.opponent_model_dir or args.model_dir
            theirs_spec = {
                "name": f"hyperflare_g{args.num_gpus}",
                "version": args.opponent_version,
                "binary": args.opponent_bin,
                "digest": args.opponent_digest,
                "cmd": [
                    args.opponent_bin, "run", hf_dir,
                    "--gpus", gstr,
                    "--host", "127.0.0.1", "--port", str(PORT),
                    "--served-model-name", "model",
                    "--bypass-performance-check",
                ] + opp_extra,
                "env": opp_env,
            }
        if args.opponent_weights_bytes > 0:
            theirs_spec["weights_bytes"] = args.opponent_weights_bytes
        workload_prompts = None
        if args.split_workloads:
            workload_prompts = {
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
        run_bands2_pair(
            pathlib.Path(args.out), topo, args.model_name, pathlib.Path(args.model_dir), man, args.model_params_b,
            gids, ours_spec, theirs_spec, args.rounds, args.reps, batches, prompts, prompt_2k, meta,
            args.spec_mode, args.runner_git_commit, workload_prompts=workload_prompts, boot_timeout_s=args.boot_timeout,
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
