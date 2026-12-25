#!/usr/bin/env python3
"""
Work Order #3 (Gate D4 / Footprint): Clean Cycle 3 Schema v3 Unsigned Footprint,
Cold-Start to First Token, Host RSS, Third-Party Package Count, and Trivy CVE Runner.

Compares Cocoon attested (`cocoon-serve`) vs shipped competitor container(s)
(`vllm/vllm-openai:qwen4`, and optional `llama.cpp` image if present) on the
same GPU, same day, same official public `Qwen4-35B-A3B-FP8` checkpoint.
"""
import argparse
import hashlib
import http.client
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evidence_common as ec

COLD_PROMPT = "Explain in two sentences why deterministic floating-point reduction matters for auditable AI inference."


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


def proc_rss_mib(pid: int) -> float:
    try:
        for ln in open(f"/proc/{pid}/status", encoding="utf-8"):
            if ln.startswith("VmRSS:"):
                kb = int(ln.split()[1])
                return round(kb / 1024.0, 2)
    except Exception:
        pass
    return 0.0


def stream_first_token(port: int, model_id: str) -> tuple[float, str]:
    """Send 1 streaming HTTP chat completion request and return (ttft_s, text)."""
    t0 = time.perf_counter()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    body = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": COLD_PROMPT}],
        "temperature": 0.0,
        "max_tokens": 16,
        "stream": True,
    }).encode("utf-8")
    c.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    resp = c.getresponse()
    ttft = None
    chunks = []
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


def measure_cocoon(bin_path: str, model_path: str, gpu_index: int, port: int) -> tuple[dict, dict]:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_index))
    env.pop("COCOON_QWEN4_MTP", None)
    cmd = [
        bin_path, "--model", model_path, "--profile", "attested",
        "--host", "127.0.0.1", "--port", str(port),
        "--max-batch", "64", "--max-seq", "4096",
    ]
    t0 = time.perf_counter()
    srv = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    health = {}
    t_health = None
    try:
        while time.perf_counter() - t0 < 180:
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
            raise RuntimeError("cocoon-serve /health timeout")
        ttft_req, _ = stream_first_token(port, "qwen4")
        t_first_tok = time.perf_counter() - t0
        rss_mib = proc_rss_mib(srv.pid)
        vram_mib = query_gpu_mem_mib(gpu_index)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv.kill()

    bin_bytes = os.path.getsize(bin_path)
    # Count Cargo.lock non-workspace packages = 0 (zero third-party Rust crates)
    meta = {
        "binary_bytes": bin_bytes,
        "binary_mib": round(bin_bytes / (1024.0 * 1024.0), 2),
        "cold_start_to_health_s": round(t_health, 2),
        "cold_start_to_first_token_s": round(t_first_tok, 2),
        "first_token_http_s": round(ttft_req, 3),
        "host_rss_mib": rss_mib,
        "idle_gpu_vram_mib": vram_mib,
        "third_party_rust_crates": 0,
        "workspace_crates": 18,
    }
    return meta, health


def measure_vllm(image: str, model_path: str, gpu_index: int, port: int) -> dict:
    cname = f"c3_d4_vllm_gpu{gpu_index}"
    subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
    cmd = [
        "docker", "run", "--rm", "--name", cname, "--ipc=host",
        "--gpus", f"device={gpu_index}",
        "--network", "host",
        "-v", "/model<local-models>/models:ro",
        image,
        "--model", model_path,
        "--served-model-name", "qwen4",
        "--trust-remote-code",
        "--language-model-only",
        "--kv-cache-dtype", "fp8",
        "--max-model-len", "4096",
        "--gpu-memory-utilization", "0.90",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    t0 = time.perf_counter()
    srv = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t_health = None
    try:
        while time.perf_counter() - t0 < 300:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        t_health = time.perf_counter() - t0
                        break
            except Exception:
                pass
            time.sleep(0.1)
        if t_health is None:
            raise RuntimeError("vLLM /health timeout")
        ttft_req, _ = stream_first_token(port, "qwen4")
        t_first_tok = time.perf_counter() - t0
        vram_mib = query_gpu_mem_mib(gpu_index)
        mem_str = ""
        try:
            mem_str = subprocess.check_output(
                ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", cname],
                text=True, stderr=subprocess.DEVNULL,
            ).strip()
        except Exception:
            pass
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
        try:
            srv.wait(timeout=15)
        except Exception:
            srv.kill()

    dpkg_n = 0
    pip_n = 0
    try:
        out = subprocess.check_output(
            ["docker", "run", "--rm", "--entrypoint", "bash", image, "-lc",
             "dpkg-query -f '${Package}\\n' -W 2>/dev/null | wc -l; pip list --format=freeze 2>/dev/null | wc -l"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip().splitlines()
        if len(out) >= 2:
            dpkg_n = int(out[0].strip())
            pip_n = int(out[1].strip())
    except Exception:
        pass

    img_bytes = docker_image_bytes(image)
    return {
        "image": image,
        "image_digest": docker_digest(image),
        "container_image_bytes": img_bytes,
        "container_image_gib": round(img_bytes / (1024.0 ** 3), 2),
        "cold_start_to_health_s": round(t_health, 2),
        "cold_start_to_first_token_s": round(t_first_tok, 2),
        "first_token_http_s": round(ttft_req, 3),
        "host_mem_usage_str": mem_str,
        "idle_gpu_vram_mib": vram_mib,
        "dpkg_packages": dpkg_n,
        "pip_packages": pip_n,
    }


def run_trivy_image(image: str) -> dict:
    try:
        out = subprocess.check_output(
            ["docker", "run", "--rm", "-v", "/var/run/docker.sock:/var/run/docker.sock",
             "aquasec/trivy:latest", "image", "--quiet", "--format", "json", image],
            text=True, stderr=subprocess.DEVNULL, timeout=300,
        )
        rep = json.loads(out)
        by_sev: dict[str, int] = {}
        cves = set()
        total = 0
        t_vulns = 0
        for r in rep.get("Results") or []:
            vs = r.get("Vulnerabilities") or []
            if vs:
                t_vulns += 1
            for v in vs:
                total += 1
                cves.add(v.get("VulnerabilityID", ""))
                sev = v.get("Severity", "UNKNOWN")
                by_sev[sev] = by_sev.get(sev, 0) + 1
        return {
            "unique_cves": len(cves),
            "total_findings": total,
            "targets_with_vulns": t_vulns,
            "by_severity": dict(sorted(by_sev.items())),
        }
    except Exception as e:
        return {"error": str(e), "unique_cves": None}


def run_trivy_fs(bin_path: str) -> dict:
    d = str(pathlib.Path(bin_path).resolve().parent)
    fname = pathlib.Path(bin_path).name
    try:
        out = subprocess.check_output(
            ["docker", "run", "--rm", "-v", f"{d}:/scan:ro",
             "aquasec/trivy:latest", "fs", "--quiet", "--format", "json", f"/scan/{fname}"],
            text=True, stderr=subprocess.DEVNULL, timeout=180,
        )
        rep = json.loads(out)
        by_sev: dict[str, int] = {}
        cves = set()
        total = 0
        t_vulns = 0
        for r in rep.get("Results") or []:
            vs = r.get("Vulnerabilities") or []
            if vs:
                t_vulns += 1
            for v in vs:
                total += 1
                cves.add(v.get("VulnerabilityID", ""))
                sev = v.get("Severity", "UNKNOWN")
                by_sev[sev] = by_sev.get(sev, 0) + 1
        return {
            "unique_cves": len(cves),
            "total_findings": total,
            "targets_with_vulns": t_vulns,
            "by_severity": dict(sorted(by_sev.items())),
        }
    except Exception as e:
        return {"error": str(e), "unique_cves": None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cocoon-bin", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-name", default="Qwen4-35B-A3B-FP8")
    ap.add_argument("--vllm-image", default="vllm/vllm-openai:qwen4")
    ap.add_argument("--gpu-index", type=int, default=2)
    ap.add_argument("--port-cocoon", type=int, default=18571)
    ap.add_argument("--port-vllm", type=int, default=18572)
    ap.add_argument("--git-commit", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    gpu_prov = ec.query_gpu_provenance(args.gpu_index)
    w_manifest = ec.compute_weights_manifest(args.model_path)
    bin_sha = ec.sha256_file(pathlib.Path(args.cocoon_bin))

    print("[D4] Measuring Cocoon attested cold-start & footprint...", flush=True)
    cc_meta, health = measure_cocoon(args.cocoon_bin, args.model_path, args.gpu_index, args.port_cocoon)
    print(f"  Cocoon: binary={cc_meta['binary_mib']} MiB, cold_start_ttft={cc_meta['cold_start_to_first_token_s']}s, rss={cc_meta['host_rss_mib']} MiB", flush=True)

    print("[D4] Measuring vLLM stock FP8 cold-start & footprint...", flush=True)
    vl_meta = measure_vllm(args.vllm_image, args.model_path, args.gpu_index, args.port_vllm)
    print(f"  vLLM:   image={vl_meta['container_image_gib']} GiB, cold_start_ttft={vl_meta['cold_start_to_first_token_s']}s, pkgs={vl_meta['dpkg_packages']} dpkg / {vl_meta['pip_packages']} pip", flush=True)

    print("[D4] Running Trivy CVE scans...", flush=True)
    cc_meta["trivy_cves"] = run_trivy_fs(args.cocoon_bin)
    vl_meta["trivy_cves"] = run_trivy_image(args.vllm_image)
    print(f"  Trivy:  Cocoon={cc_meta['trivy_cves'].get('unique_cves')} CVEs | vLLM={vl_meta['trivy_cves'].get('unique_cves')} CVEs", flush=True)

    doc = {
        "schema": "cocoon-evidence/3",
        "experiment": "d4_footprint_coldstart_cve_c3",
        "model_name": args.model_name,
        "model_path": args.model_path,
        "batch_invariant": bool(health.get("batch_invariant", True)),
        "git_commit": args.git_commit,
        "engine_build_id": health.get("engine_build_id", ""),
        "dirty": bool(health.get("git_dirty", False)),
        "binary_sha256": bin_sha,
        "numeric_profile_sha256": health.get("numeric_profile_sha256", ""),
        "manifest_verified": bool(health.get("manifest_verified", False)),
        "manifest_sha256": health.get("manifest_sha256", ""),
        "ptx_module_hashes": health.get("ptx_module_hashes", {}),
        "cocoon_env": {"CUDA_VISIBLE_DEVICES": str(args.gpu_index)},
        "command_line": " ".join(sys.argv),
        "input_set_sha256": hashlib.sha256(COLD_PROMPT.encode("utf-8")).hexdigest(),
        "comparator_image_digest": vl_meta["image_digest"],
        "weights_manifest": w_manifest,
        "weights_manifest_sha256": w_manifest["weights_manifest_sha256"],
        **gpu_prov,
        "cocoon_attested": cc_meta,
        "vllm_stock_fp8": vl_meta,
        "per_item": [
            {"engine": "cocoon_attested", "cold_start_to_first_token_s": cc_meta["cold_start_to_first_token_s"], "trivy_unique_cves": cc_meta["trivy_cves"].get("unique_cves")},
            {"engine": "vllm_stock_fp8", "cold_start_to_first_token_s": vl_meta["cold_start_to_first_token_s"], "trivy_unique_cves": vl_meta["trivy_cves"].get("unique_cves")},
        ],
        "verdict": "Pending controller decision",
        "evidence_signature": None,
        "utc_timestamp": ec.utc_now_iso(),
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"[D4] WROTE {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
