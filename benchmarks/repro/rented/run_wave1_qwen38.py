#!/usr/bin/env python3
"""Wave 1 Stage 2 (Amendment 4 E.1 + Amendment 5 B5/D/E):
Qwen3.8-27B 4-bit (dense 27B, scoreboard cell from 24 GB up per Amendment 5 B5)
on GPU 0 of a whole rented machine (gpu_frac=1, x16):
  - Downloads nvidia/Qwen3.8-27B-NVFP4 (@482ca0f38322, 21.95 GB) + unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q4_K_M.gguf (@4af51b3542f7, ~16.6 GB)
  - Writes per-file SHA-256 weights manifests with pinned revision & apache-2.0 licence
  - Runs strictly interleaved 5-round H2H (off_vs_off: Cocoon NVFP4 vs llama.cpp b13171 vs FLYX v0.3.1)
  - Runs 100-prompt equal-bits quality-eval + D4 cross-machine/cross-driver output dump + D3 start/end drift check
Pure Python 3 stdlib — zero repo code, zero internal docs, zero credentials.
"""
from __future__ import annotations

import concurrent.futures
import datetime
import http.client
import json
import os
import pathlib
import signal
import subprocess
import sys
import time
import urllib.request

OUT = pathlib.Path("/tmp/out/qwen38")
OUT.mkdir(parents=True, exist_ok=True)
RUNNER = "/tmp/work/runner.py"
COCOON_BIN = "/tmp/work/infer-bin"
PORT = 18102


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_sh(cmd: str, check: bool = True, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, check=check, timeout=timeout)


def dl_file(url: str, dst: pathlib.Path) -> tuple[str, int]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        return (dst.name, dst.stat().st_size)
    tmp = dst.with_suffix(dst.suffix + ".part")
    r = subprocess.run(["curl", "-fsSL", "--retry", "5", "--retry-delay", "2", "-o", str(tmp), url], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"curl {url} failed: {r.stderr[:200]}")
    tmp.replace(dst)
    return (dst.name, dst.stat().st_size)


def download_qwen38_weights() -> None:
    nv_dir = pathlib.Path("/tmp/models/qwen38-27b-nvfp4")
    rev_nv = "482ca0f38322"
    if not (nv_dir / "config.json").is_file() or len(list(nv_dir.glob("*.safetensors"))) < 3:
        t0 = time.time()
        req = urllib.request.Request(f"https://huggingface.co/api/models/nvidia/Qwen3.8-27B-NVFP4/tree/{rev_nv}", headers={"User-Agent": "bench-dl"})
        with urllib.request.urlopen(req, timeout=20) as r:
            items = json.loads(r.read())
        jobs = []
        for it in items:
            if it.get("type") == "file" and it["path"].endswith((".safetensors", ".json", ".jinja", ".txt", ".tiktoken", ".model", "LICENSE")):
                jobs.append((f"https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4/resolve/{rev_nv}/{it['path']}", nv_dir / it["path"]))
        tot = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            for _, sz in ex.map(lambda j: dl_file(j[0], j[1]), jobs):
                tot += sz
        print(f"[DL DONE] nvidia/Qwen3.8-27B-NVFP4: {tot/1e9:.2f} GB in {time.time()-t0:.1f}s", flush=True)

    gg_path = pathlib.Path("/tmp/models/qwen38-27b-gguf/Qwen3.8-27B-UD-Q4_K_M.gguf")
    rev_gg = "4af51b3542f7"
    if not gg_path.is_file():
        t0 = time.time()
        _, sz = dl_file(f"https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/{rev_gg}/Qwen3.8-27B-UD-Q4_K_M.gguf", gg_path)
        print(f"[DL DONE] unsloth/Qwen3.8-27B-GGUF UD-Q4_K_M: {sz/1e9:.2f} GB in {time.time()-t0:.1f}s", flush=True)

    subprocess.run(["python3", RUNNER, "weights-manifest", "--path", str(nv_dir), "--repo", "nvidia/Qwen3.8-27B-NVFP4", "--revision", rev_nv, "--license", "apache-2.0", "--out", str(OUT / "manifest_qwen38_nvfp4.json")], check=True)
    subprocess.run(["python3", RUNNER, "weights-manifest", "--path", str(gg_path), "--repo", "unsloth/Qwen3.8-27B-GGUF", "--revision", rev_gg, "--license", "apache-2.0", "--out", str(OUT / "manifest_qwen38_gguf.json")], check=True)


def http_get_json(port: int, path: str, timeout: float = 3.0) -> dict:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("GET", path)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    conn.close()
    if resp.status >= 400:
        raise RuntimeError(f"HTTP {resp.status}")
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
        proc.wait(timeout=12)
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


def ensure_gpu0_and_port_clean() -> None:
    subprocess.run(["bash", "-lc", "pkill -9 -x infer-bin 2>/dev/null || true; pkill -9 -x llama-server 2>/dev/null || true; pkill -9 -x flyx 2>/dev/null || true"], check=False)
    for _ in range(30):
        mem = run_sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | tr -d ' '", check=False).stdout.strip()
        if mem.isdigit() and int(mem) < 100:
            break
        time.sleep(0.5)
    mem = run_sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | tr -d ' '", check=False).stdout.strip()
    if not (mem.isdigit() and int(mem) < 100):
        raise RuntimeError(f"GPU 0 not clean before start: {mem} MiB used")


def start_server(name: str, cmd: list[str], env_extra: dict[str, str], log_path: pathlib.Path, timeout_s: float = 240.0) -> tuple[subprocess.Popen, dict, str]:
    ensure_gpu0_and_port_clean()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env.update(env_extra)
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            log_f.close()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
            raise RuntimeError(f"{name} exited early rc={proc.returncode}:\n{tail}")
        for ep in ("/health", "/v1/models"):
            try:
                j = http_get_json(PORT, ep, timeout=2.5)
                if ep == "/health" and (j.get("status") in ("ok", "ready") or j.get("loaded") is True or "numeric_profile_sha256" in j):
                    mid = "qwen38"
                    try:
                        mj = http_get_json(PORT, "/v1/models", timeout=2.5)
                        mid = ((mj.get("data") or [{}])[0].get("id")) or "qwen38"
                    except Exception:
                        pass
                    return proc, j, mid
                if ep == "/v1/models" and isinstance(j.get("data"), list) and len(j["data"]) > 0:
                    return proc, j, j["data"][0].get("id", "qwen38")
            except Exception:
                pass
        time.sleep(0.5)
    stop_server(proc)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
    raise RuntimeError(f"{name} ready timeout ({timeout_s}s):\n{tail}")


def main() -> int:
    t_start = time.time()
    download_qwen38_weights()
    llama_bin = run_sh("find /tmp/opp/llama -name llama-server -type f | head -n 1").stdout.strip()
    llama_dir = str(pathlib.Path(llama_bin).parent)
    flyx_bin = run_sh("find /tmp/opp/flyx -maxdepth 3 -type f -name flyx | head -n 1").stdout.strip()

    nv_dir = "/tmp/models/qwen38-27b-nvfp4"
    gg_file = "/tmp/models/qwen38-27b-gguf/Qwen3.8-27B-UD-Q4_K_M.gguf"

    specs = [
        {
            "key": "cocoon_off", "engine": "cocoon", "mode": "off", "quant": "NVFP4-g16",
            "batches": "1,8",
            "cmd": [COCOON_BIN, "--model", nv_dir, "--profile", "attested", "--max-batch", "8", "--max-seq", "3072", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
            "fallback_cmd": [COCOON_BIN, "--model", nv_dir, "--profile", "attested", "--max-batch", "1", "--max-seq", "2560", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
            "env": {},
        },
        {
            "key": "llama_cpp_off", "engine": "llama.cpp", "mode": "off", "quant": "UD-Q4_K_M",
            "batches": "1,8",
            "cmd": [llama_bin, "-m", gg_file, "--host", "127.0.0.1", "--port", str(PORT), "-c", "24576", "-np", "8", "--fit", "on", "--spec-type", "none", "--reasoning-budget", "0"],
            "fallback_cmd": [llama_bin, "-m", gg_file, "--host", "127.0.0.1", "--port", str(PORT), "-c", "10240", "-np", "4", "--fit", "on", "--spec-type", "none", "--reasoning-budget", "0"],
            "env": {"LD_LIBRARY_PATH": f"{llama_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"},
        },
        {
            "key": "flyx_off", "engine": "flyx", "mode": "off", "quant": "UD-Q4_K_M",
            "batches": "1,8",
            "cmd": [flyx_bin, "serve", gg_file, "--host", "127.0.0.1", "--port", str(PORT), "--ctx", "3072", "--no-monitor", "--no-browser", "--no-spec", "--no-lookup", "--no-think"],
            "env": {},
        },
    ]

    active_specs: list[dict] = []
    boot_errors: dict[str, str] = {}
    for sp in specs:
        k = sp["key"]
        try:
            proc, health, mid = start_server(k, sp["cmd"], sp["env"], OUT / f"boot_{k}.log")
        except Exception as e:
            if "fallback_cmd" in sp:
                print(f"[WARN] {k} primary failed ({str(e)[:120]}), trying fallback...", flush=True)
                sp["cmd"] = sp["fallback_cmd"]
                sp["batches"] = "1,4"
                try:
                    proc, health, mid = start_server(k, sp["cmd"], sp["env"], OUT / f"boot_{k}_fb.log")
                except Exception as e2:
                    boot_errors[k] = str(e2)[-600:]
                    print(f"[SKIP] {k} failed boot: {str(e2)[:160]}", flush=True)
                    continue
            else:
                boot_errors[k] = str(e)[-600:]
                print(f"[SKIP] {k} failed boot: {str(e)[:160]}", flush=True)
                continue
        sp["model_id"] = mid
        try:
            if k == "cocoon_off":
                (OUT / "cocoon_health.json").write_text(json.dumps(health, indent=2) + "\n", encoding="utf-8")
                subprocess.run(["python3", RUNNER, "ref-probe", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--out", str(OUT / "ref_start.json")], check=True)
                subprocess.run(["python3", RUNNER, "dump-outputs", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--label", "qwen38_nvfp4_d4", "--n-prompts", "40", "--max-tokens", "64", "--concurrency", "4", "--out", str(OUT / "dump_d4.json")], check=True)
            subprocess.run(["python3", RUNNER, "quality-eval", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--engine", k, "--n-prompts", "100", "--max-tokens", "512", "--concurrency", "4", "--out", str(OUT / f"quality_{k}.json")], check=True)
            active_specs.append(sp)
            print(f"[BOOT OK] {k} (model_id={mid}, batches={sp['batches']})", flush=True)
        except Exception as e:
            boot_errors[k] = f"runtime_err: {e}"
            print(f"[SKIP] {k} failed smoke/quality: {e}", flush=True)
        finally:
            stop_server(proc)

    for r_idx in range(5):
        print(f"--- Qwen3.8 Interleaved Round {r_idx + 1}/5 ---", flush=True)
        for sp in active_specs:
            k = sp["key"]
            out_f = OUT / f"round_{r_idx}_{k}.json"
            if out_f.is_file():
                continue
            proc, _, mid = start_server(f"{k}_r{r_idx}", sp["cmd"], sp["env"], OUT / f"log_r{r_idx}_{k}.log")
            try:
                subprocess.run([
                    "python3", RUNNER, "bench-round",
                    "--base-url", f"http://127.0.0.1:{PORT}",
                    "--model-id", mid,
                    "--engine", sp["engine"],
                    "--speculation", sp["mode"],
                    "--round", str(r_idx),
                    "--max-tokens", "128",
                    "--batches", sp["batches"],
                    "--out", str(out_f),
                ], check=True)
            finally:
                stop_server(proc)

    cocoon_sp = next((s for s in active_specs if s["key"] == "cocoon_off"), None)
    if cocoon_sp:
        proc, _, mid = start_server("cocoon_ref_end", cocoon_sp["cmd"], cocoon_sp["env"], OUT / "boot_ref_end.log")
        try:
            subprocess.run(["python3", RUNNER, "ref-probe", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--out", str(OUT / "ref_end.json")], check=True)
        finally:
            stop_server(proc)

    summary = {"stage": "wave1_qwen38_27b_4bit", "utc": utc_now(), "elapsed_s": round(time.time() - t_start, 1), "active_engines": [s["key"] for s in active_specs], "boot_errors": boot_errors}
    if (OUT / "ref_start.json").is_file() and (OUT / "ref_end.json").is_file():
        rs = json.loads((OUT / "ref_start.json").read_text())["tpot_median_ms"]
        re_ = json.loads((OUT / "ref_end.json").read_text())["tpot_median_ms"]
        drift = abs(re_ - rs) / max(rs, 1e-6) * 100.0
        summary["d3_drift_check"] = {"start_ms": rs, "end_ms": re_, "drift_pct": round(drift, 3), "pass_le_3pct": drift <= 3.0}
    (OUT / "stage2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("WAVE1_STAGE2_QWEN38_DONE:", json.dumps(summary.get("d3_drift_check")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
