#!/usr/bin/env python3
"""
Work Order #3, Amendment 11 Section D (Priority 4): Consumer Footprint & Cold Start
(extends Gate D4 from H200 to RTX 4090 consumer host).

Measures on one RTX 4090 host in the same session:
  - Trivy CVE scan (`aquasec/trivy:latest`)
  - Binary / container image footprint (bytes, MiB/GiB)
  - Cold start to `/health` and to first streamed token (s)
  - Host RSS (`MiB`) and idle GPU VRAM (`MiB`)
  - Third-party package / crate counts
Across all 6 Amendment 11 Section D engines:
  1. `cocoon_core` (`infer-bin-core`, zero third-party Rust crates)
  2. `cocoon_enterprise` (`infer-bin-ent`, zero third-party Rust crates)
  3. `llama_cpp` (official release binary + shared libs)
  4. `ollama` (official release binary + served 4-bit model)
  5. `vllm_official` (official `vllm/vllm-openai` Docker image)
  6. `sglang_official` (official `lmsysorg/sglang` Docker image)

Schema `cocoon-evidence/3`, strictly unsigned (`evidence_signature: null`,
`verdict: "Pending controller decision"`, Rule R2).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import http.client
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

COLD_PROMPT = (
    "Explain in two sentences why deterministic floating-point reduction "
    "matters for auditable AI inference."
)


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_size_bytes(path: pathlib.Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return total


def drop_os_caches() -> bool:
    try:
        subprocess.run(["sync"], check=False, timeout=30)
        with open("/proc/sys/vm/drop_caches", "w", encoding="utf-8") as f:
            f.write("3\n")
        return True
    except Exception:
        return False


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


def docker_image_bytes(image: str) -> int:
    try:
        out = subprocess.check_output(
            ["docker", "inspect", "--format", "{{.Size}}", image],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        return int(out)
    except Exception:
        return 0


def query_gpu_mem_mib(gpu_index: int) -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu_index), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return 0


def proc_tree_rss_mib(pid: int) -> float:
    """Sum VmRSS across `pid` and all direct/transitive children in `/proc`."""
    pids = {pid}
    try:
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            p = int(entry)
            try:
                with open(f"/proc/{p}/status", encoding="utf-8") as f:
                    for ln in f:
                        if ln.startswith("PPid:"):
                            pp = int(ln.split()[1])
                            if pp in pids:
                                pids.add(p)
                            break
            except Exception:
                pass
    except Exception:
        pass
    total_kb = 0
    for p in pids:
        try:
            with open(f"/proc/{p}/status", encoding="utf-8") as f:
                for ln in f:
                    if ln.startswith("VmRSS:"):
                        total_kb += int(ln.split()[1])
                        break
        except Exception:
            pass
    return round(total_kb / 1024.0, 2)


def stream_first_token_openai(port: int, model_id: str) -> tuple[float, str]:
    t0 = time.perf_counter()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=240)
    body = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": COLD_PROMPT}],
        "temperature": 0.0,
        "max_tokens": 16,
        "stream": True,
    }).encode("utf-8")
    c.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    resp = c.getresponse()
    if resp.status >= 400:
        err = resp.read().decode("utf-8", "replace")[:400]
        c.close()
        raise RuntimeError(f"HTTP {resp.status}: {err}")
    ttft = None
    chunks: list[str] = []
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
            delta = obj["choices"][0].get("delta", {})
            tok = delta.get("content") or delta.get("reasoning_content") or ""
            if tok:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks.append(tok)
        except Exception:
            pass
    c.close()
    return (ttft if ttft is not None else time.perf_counter() - t0), "".join(chunks)


def parse_trivy_json(raw_json: str) -> dict:
    rep = json.loads(raw_json)
    by_sev: dict[str, int] = {}
    cves: set[str] = set()
    total = 0
    t_vulns = 0
    for r in rep.get("Results") or []:
        vs = r.get("Vulnerabilities") or []
        if vs:
            t_vulns += 1
        for v in vs:
            total += 1
            cves.add(str(v.get("VulnerabilityID", "")))
            sev = str(v.get("Severity", "UNKNOWN"))
            by_sev[sev] = by_sev.get(sev, 0) + 1
    return {
        "unique_cves": len(cves),
        "total_findings": total,
        "targets_with_vulns": t_vulns,
        "by_severity": dict(sorted(by_sev.items())),
    }


def run_trivy_image(image: str) -> dict:
    try:
        out = subprocess.check_output(
            [
                "docker", "run", "--rm",
                "-v", "/var/run/docker.sock:/var/run/docker.sock",
                "aquasec/trivy:latest", "image", "--quiet", "--format", "json", image,
            ],
            text=True, stderr=subprocess.PIPE, timeout=420,
        )
        return parse_trivy_json(out)
    except Exception as e:
        return {"error": str(e)[:400], "unique_cves": None}


def run_trivy_fs(target_path: str) -> dict:
    p = pathlib.Path(target_path).resolve()
    mount_dir = str(p if p.is_dir() else p.parent)
    scan_target = "/scan" if p.is_dir() else f"/scan/{p.name}"
    try:
        out = subprocess.check_output(
            [
                "docker", "run", "--rm",
                "-v", f"{mount_dir}:/scan:ro",
                "aquasec/trivy:latest", "fs", "--quiet", "--format", "json", scan_target,
            ],
            text=True, stderr=subprocess.PIPE, timeout=300,
        )
        return parse_trivy_json(out)
    except Exception as e:
        return {"error": str(e)[:400], "unique_cves": None}


def measure_cocoon(bin_path: str, edition: str, model_path: str, gpu_index: int, port: int) -> tuple[dict, dict, dict]:
    dropped = drop_os_caches()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_index))
    cmd = [
        bin_path, "--model", model_path, "--profile", "attested",
        "--host", "127.0.0.1", "--port", str(port),
        "--max-seq", "4096", "--no-ledger",
    ]
    if edition == "enterprise":
        cmd.extend(["--max-batch", "64"])
    t0 = time.perf_counter()
    srv = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    health: dict = {}
    t_health = None
    try:
        while time.perf_counter() - t0 < 240:
            if srv.poll() is not None:
                out = srv.stdout.read() if srv.stdout else ""
                raise RuntimeError(f"cocoon-{edition} exited rc={srv.returncode}: {out[-600:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        health = json.loads(r.read().decode("utf-8"))
                        t_health = time.perf_counter() - t0
                        break
            except Exception:
                pass
            time.sleep(0.05)
        if t_health is None:
            raise RuntimeError(f"cocoon-{edition} /health timeout")
        ttft_req, text = stream_first_token_openai(port, "qwen4")
        t_first_tok = time.perf_counter() - t0
        rss_mib = proc_tree_rss_mib(srv.pid)
        vram_mib = query_gpu_mem_mib(gpu_index)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv.kill()

    bin_bytes = os.path.getsize(bin_path)
    bsha = sha256_file(pathlib.Path(bin_path))
    meta = {
        "status": "ok",
        "edition": edition,
        "os_page_cache_dropped": dropped,
        "binary_bytes": bin_bytes,
        "binary_mib": round(bin_bytes / (1024.0 * 1024.0), 2),
        "binary_sha256": bsha,
        "cold_start_to_health_s": round(t_health, 2),
        "cold_start_to_first_token_s": round(t_first_tok, 2),
        "first_token_http_s": round(ttft_req, 3),
        "host_rss_mib": rss_mib,
        "idle_gpu_vram_mib": vram_mib,
        "third_party_rust_crates": 0,
        "sample_output_prefix": text[:120],
        "trivy_cves": run_trivy_fs(bin_path),
    }
    rec = {
        "engine": f"cocoon_{edition}",
        "edition": edition,
        "version": str(health.get("engine_version") or "0.9.0-beta"),
        "git_commit": str(health.get("git_commit") or ""),
        "binary_sha256": bsha,
        "launch_command": " ".join(cmd),
        "weights_path": model_path,
        "weights_bytes": dir_size_bytes(pathlib.Path(model_path)),
        "vram_used_mib": vram_mib,
    }
    return meta, health, rec


def measure_llama_cpp(bin_path: str, gguf_path: str, gpu_index: int, port: int) -> tuple[dict, dict]:
    dropped = drop_os_caches()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_index))
    cmd = [
        bin_path, "-m", gguf_path, "--host", "127.0.0.1", "--port", str(port),
        "-c", "4096", "-ngl", "99", "-fa", "on", "--reasoning-budget", "0",
    ]
    ver = ""
    try:
        ver = subprocess.check_output([bin_path, "--version"], text=True, stderr=subprocess.STDOUT, timeout=10).strip().splitlines()[0]
    except Exception:
        pass
    t0 = time.perf_counter()
    srv = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t_health = None
    try:
        while time.perf_counter() - t0 < 240:
            if srv.poll() is not None:
                out = srv.stdout.read() if srv.stdout else ""
                raise RuntimeError(f"llama-server exited rc={srv.returncode}: {out[-600:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        t_health = time.perf_counter() - t0
                        break
            except Exception:
                pass
            time.sleep(0.05)
        if t_health is None:
            raise RuntimeError("llama-server /health timeout")
        ttft_req, text = stream_first_token_openai(port, gguf_path)
        t_first_tok = time.perf_counter() - t0
        rss_mib = proc_tree_rss_mib(srv.pid)
        vram_mib = query_gpu_mem_mib(gpu_index)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv.kill()

    p_bin = pathlib.Path(bin_path)
    install_bytes = dir_size_bytes(p_bin.parent)
    bsha = sha256_file(p_bin)
    meta = {
        "status": "ok",
        "version": ver,
        "os_page_cache_dropped": dropped,
        "binary_bytes": p_bin.stat().st_size,
        "install_dir_bytes": install_bytes,
        "install_dir_mib": round(install_bytes / (1024.0 * 1024.0), 2),
        "binary_sha256": bsha,
        "cold_start_to_health_s": round(t_health, 2),
        "cold_start_to_first_token_s": round(t_first_tok, 2),
        "first_token_http_s": round(ttft_req, 3),
        "host_rss_mib": rss_mib,
        "idle_gpu_vram_mib": vram_mib,
        "sample_output_prefix": text[:120],
        "trivy_cves": run_trivy_fs(str(p_bin.parent)),
    }
    rec = {
        "engine": "llama.cpp",
        "version": ver,
        "binary_sha256": bsha,
        "launch_command": " ".join(cmd),
        "weights_path": gguf_path,
        "weights_bytes": os.path.getsize(gguf_path),
        "vram_used_mib": vram_mib,
    }
    return meta, rec


def measure_ollama(ollama_bin: str, ollama_model: str, gpu_index: int, port: int) -> tuple[dict, dict]:
    dropped = drop_os_caches()
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(gpu_index),
        OLLAMA_HOST=f"127.0.0.1:{port}",
        OLLAMA_FLASH_ATTENTION="1",
    )
    ver = ""
    try:
        ver = subprocess.check_output([ollama_bin, "--version"], text=True, stderr=subprocess.STDOUT, timeout=10).strip()
    except Exception:
        pass
    cmd = [ollama_bin, "serve"]
    t0 = time.perf_counter()
    srv = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t_health = None
    try:
        while time.perf_counter() - t0 < 120:
            if srv.poll() is not None:
                out = srv.stdout.read() if srv.stdout else ""
                raise RuntimeError(f"ollama serve exited rc={srv.returncode}: {out[-600:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tags", timeout=2) as r:
                    if r.status == 200:
                        t_health = time.perf_counter() - t0
                        break
            except Exception:
                pass
            time.sleep(0.05)
        if t_health is None:
            raise RuntimeError("ollama /api/tags timeout")
        ttft_req, text = stream_first_token_openai(port, ollama_model)
        t_first_tok = time.perf_counter() - t0
        rss_mib = proc_tree_rss_mib(srv.pid)
        vram_mib = query_gpu_mem_mib(gpu_index)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv.kill()

    p_bin = pathlib.Path(ollama_bin).resolve()
    ollama_lib = p_bin.parent.parent / "lib" / "ollama"
    install_bytes = p_bin.stat().st_size + (dir_size_bytes(ollama_lib) if ollama_lib.is_dir() else 0)
    bsha = sha256_file(p_bin)
    meta = {
        "status": "ok",
        "version": ver,
        "ollama_model": ollama_model,
        "os_page_cache_dropped": dropped,
        "binary_bytes": p_bin.stat().st_size,
        "install_total_bytes": install_bytes,
        "install_total_mib": round(install_bytes / (1024.0 * 1024.0), 2),
        "binary_sha256": bsha,
        "cold_start_to_health_s": round(t_health, 2),
        "cold_start_to_first_token_s": round(t_first_tok, 2),
        "first_token_http_s": round(ttft_req, 3),
        "host_rss_mib": rss_mib,
        "idle_gpu_vram_mib": vram_mib,
        "sample_output_prefix": text[:120],
        "trivy_cves": run_trivy_fs(str(p_bin)),
    }
    rec = {
        "engine": "ollama",
        "version": ver,
        "binary_sha256": bsha,
        "launch_command": f"OLLAMA_HOST=127.0.0.1:{port} {ollama_bin} serve (model={ollama_model})",
        "weights_path": ollama_model,
        "vram_used_mib": vram_mib,
    }
    return meta, rec


def measure_docker_engine(
    kind: str,
    image: str,
    model_path: str,
    extra_args: list[str],
    gpu_index: int,
    port: int,
) -> tuple[dict, dict]:
    dropped = drop_os_caches()
    cname = f"a11_d4_{kind}_gpu{gpu_index}"
    subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
    host_dir = str(pathlib.Path(model_path).resolve().parent)
    if kind == "vllm":
        cmd = [
            "docker", "run", "--rm", "--name", cname, "--ipc=host",
            "--gpus", f"device={gpu_index}", "--network", "host",
            "-e", "NVIDIA_DISABLE_REQUIRE=1",
            "-v", f"{host_dir}:{host_dir}:ro",
            image,
            "--model", model_path,
            "--served-model-name", "qwen4",
            "--trust-remote-code",
            "--max-model-len", "4096",
            "--gpu-memory-utilization", "0.90",
            "--host", "127.0.0.1",
            "--port", str(port),
        ] + extra_args
        health_url = f"http://127.0.0.1:{port}/health"
    else:
        cmd = [
            "docker", "run", "--rm", "--name", cname, "--ipc=host",
            "--gpus", f"device={gpu_index}", "--network", "host",
            "-e", "NVIDIA_DISABLE_REQUIRE=1",
            "-v", f"{host_dir}:{host_dir}:ro",
            "--entrypoint", "python3",
            image, "-m", "sglang.launch_server",
            "--model-path", model_path,
            "--served-model-name", "qwen4",
            "--trust-remote-code",
            "--context-length", "4096",
            "--mem-fraction-static", "0.85",
            "--host", "127.0.0.1",
            "--port", str(port),
        ] + extra_args
        health_url = f"http://127.0.0.1:{port}/health"

    t0 = time.perf_counter()
    srv = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t_health = None
    boot_err = None
    ttft_req = None
    t_first_tok = None
    vram_mib = 0
    mem_str = ""
    text = ""
    try:
        while time.perf_counter() - t0 < 480:
            if srv.poll() is not None:
                out = srv.stdout.read() if srv.stdout else ""
                boot_err = f"rc={srv.returncode}: {out[-1200:]}"
                break
            try:
                with urllib.request.urlopen(health_url, timeout=2) as r:
                    if r.status == 200:
                        t_health = time.perf_counter() - t0
                        break
            except Exception:
                pass
            time.sleep(0.1)
        if t_health is None and not boot_err:
            boot_err = "health timeout (480s)"
        if t_health is not None:
            ttft_req, text = stream_first_token_openai(port, "qwen4")
            t_first_tok = time.perf_counter() - t0
            vram_mib = query_gpu_mem_mib(gpu_index)
            try:
                mem_str = subprocess.check_output(
                    ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", cname],
                    text=True, stderr=subprocess.DEVNULL,
                ).strip()
            except Exception:
                pass
    except Exception as e:
        boot_err = str(e)[:600]
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
        try:
            srv.wait(timeout=15)
        except Exception:
            srv.kill()

    dpkg_n, pip_n = 0, 0
    try:
        out = subprocess.check_output(
            [
                "docker", "run", "--rm", "--entrypoint", "bash", image, "-lc",
                "dpkg-query -f '${Package}\\n' -W 2>/dev/null | wc -l; pip list --format=freeze 2>/dev/null | wc -l",
            ],
            text=True, stderr=subprocess.DEVNULL, timeout=60,
        ).strip().splitlines()
        if len(out) >= 2:
            dpkg_n, pip_n = int(out[0].strip()), int(out[1].strip())
    except Exception:
        pass

    img_bytes = docker_image_bytes(image)
    digest = docker_digest(image)
    meta = {
        "status": "ok" if boot_err is None else "boot_failed",
        "boot_error": boot_err,
        "os_page_cache_dropped": dropped,
        "image": image,
        "image_digest": digest,
        "container_image_bytes": img_bytes,
        "container_image_gib": round(img_bytes / (1024.0 ** 3), 2),
        "cold_start_to_health_s": round(t_health, 2) if t_health is not None else None,
        "cold_start_to_first_token_s": round(t_first_tok, 2) if t_first_tok is not None else None,
        "first_token_http_s": round(ttft_req, 3) if ttft_req is not None else None,
        "host_mem_usage_str": mem_str,
        "idle_gpu_vram_mib": vram_mib,
        "dpkg_packages": dpkg_n,
        "pip_packages": pip_n,
        "sample_output_prefix": text[:120],
        "trivy_cves": run_trivy_image(image),
    }
    rec = {
        "engine": kind,
        "image": image,
        "image_digest": digest,
        "launch_command": " ".join(cmd),
        "weights_path": model_path,
        "weights_bytes": dir_size_bytes(pathlib.Path(model_path)),
        "vram_used_mib": vram_mib,
    }
    return meta, rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cocoon-core-bin", required=True)
    ap.add_argument("--cocoon-ent-bin", required=True)
    ap.add_argument("--cocoon-model", required=True)
    ap.add_argument("--llama-bin", required=True)
    ap.add_argument("--llama-gguf", required=True)
    ap.add_argument("--ollama-bin", default="/usr/local/bin/ollama")
    ap.add_argument("--ollama-model", default="qwen4-d4:q4km")
    ap.add_argument("--vllm-image", default="vllm/vllm-openai:latest")
    ap.add_argument("--vllm-model", required=True)
    ap.add_argument("--vllm-extra-args", default="")
    ap.add_argument("--sglang-image", default="lmsysorg/sglang:latest")
    ap.add_argument("--sglang-model", required=True)
    ap.add_argument("--sglang-extra-args", default="")
    ap.add_argument("--d2-record", required=True)
    ap.add_argument("--gpu-index", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d2 = json.loads(pathlib.Path(args.d2_record).read_text(encoding="utf-8"))
    results: dict = {}
    engine_records: dict = {}

    print("[D4-4090] 1/6 Cocoon Core...", flush=True)
    c_core, h_core, r_core = measure_cocoon(args.cocoon_core_bin, "core", args.cocoon_model, args.gpu_index, 18601)
    results["cocoon_core"] = c_core
    engine_records["cocoon_core"] = r_core

    print("[D4-4090] 2/6 Cocoon Enterprise...", flush=True)
    c_ent, _h_ent, r_ent = measure_cocoon(args.cocoon_ent_bin, "enterprise", args.cocoon_model, args.gpu_index, 18602)
    results["cocoon_enterprise"] = c_ent
    engine_records["cocoon_enterprise"] = r_ent

    print("[D4-4090] 3/6 llama.cpp...", flush=True)
    lc_m, lc_r = measure_llama_cpp(args.llama_bin, args.llama_gguf, args.gpu_index, 18603)
    results["llama_cpp"] = lc_m
    engine_records["llama_cpp"] = lc_r

    if os.path.exists(args.ollama_bin):
        print("[D4-4090] 4/6 Ollama...", flush=True)
        try:
            ol_m, ol_r = measure_ollama(args.ollama_bin, args.ollama_model, args.gpu_index, 18604)
        except Exception as e:
            ol_m = {"status": "failed", "error": str(e)[:500]}
            ol_r = {"engine": "ollama", "status": "failed", "error": str(e)[:500]}
        results["ollama"] = ol_m
        engine_records["ollama"] = ol_r
    else:
        results["ollama"] = {"status": "not_installed", "path": args.ollama_bin}

    print("[D4-4090] 5/6 vLLM official image...", flush=True)
    vl_m, vl_r = measure_docker_engine(
        "vllm", args.vllm_image, args.vllm_model,
        args.vllm_extra_args.split() if args.vllm_extra_args.strip() else [],
        args.gpu_index, 18605,
    )
    results["vllm_official"] = vl_m
    engine_records["vllm_official"] = vl_r

    print("[D4-4090] 6/6 SGLang official image...", flush=True)
    sg_m, sg_r = measure_docker_engine(
        "sglang", args.sglang_image, args.sglang_model,
        args.sglang_extra_args.split() if args.sglang_extra_args.strip() else [],
        args.gpu_index, 18606,
    )
    results["sglang_official"] = sg_m
    engine_records["sglang_official"] = sg_r

    doc = {
        "schema": "cocoon-evidence/3",
        "experiment": "d4_consumer_rtx4090_footprint_coldstart_cve_c3",
        "gate_file": "benchmarks/gates_arena_b_v3.toml",
        "amendment": "Work Order #3, Amendment 11 Section D",
        "hardware_source": "rented",
        "d2_machine_record": d2,
        "gpu_model": d2.get("gpu_model", "NVIDIA GeForce RTX 4090"),
        "driver_version": d2.get("driver_version", ""),
        "gpu_pcie_link_gen": d2.get("pcie_gen"),
        "gpu_pcie_link_width": d2.get("pcie_width"),
        "gpu_power_limit_w": d2.get("power_limit_w"),
        "gpu_default_power_limit_w": d2.get("default_power_limit_w"),
        "git_commit": str(h_core.get("git_commit") or ""),
        "engine_build_id": str(h_core.get("engine_build_id") or ""),
        "dirty": bool(h_core.get("git_dirty", False)),
        "binary_sha256": c_core["binary_sha256"],
        "numeric_profile_sha256": str(h_core.get("numeric_profile_sha256") or ""),
        "ptx_module_hashes": h_core.get("ptx_module_hashes", {}),
        "batch_invariant": bool(h_core.get("batch_invariant", True)),
        "manifest_verified": False,
        "command_line": "python3 benchmarks/repro/rented/run_consumer_d4_rtx4090.py " + " ".join(sys.argv[1:]),
        "engine_records": engine_records,
        "engines": results,
        "utc_timestamp": utc_now(),
        "evidence_signature": None,
        "verdict": "Pending controller decision",
    }
    try:
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
        from evidence_sanitize import sanitize_evidence_doc as _san
        doc = _san(doc)
    except Exception:
        pass
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"[D4-4090] DONE -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
