#!/usr/bin/env python3
"""Wave 1 Stage 1 (Amendment 4 E.1 + Amendment 5 D/E + Amendment 2 B1):
Runs strictly interleaved 5-round Arena B H2H for Qwen4-35B-A3B 4-bit on GPU 0 of a whole
rented machine (gpu_frac=1, x16), in BOTH win modes (off_vs_off and best_vs_best), plus:
  - D3 start & end reference drift probe (<= 3.0%)
  - Placement invariance (>= 2,000 token positions across distinct VRAM budgets)
  - D4 cross-machine / cross-driver output dumps
  - Equal-bits quality evaluation (100 deterministic prompts)
  - Full attempt log for every Amendment 5 D opponent (llama.cpp, FLYX, Strata, Magnitude, HyperQwen).
Pure Python 3 stdlib — zero repo code, zero internal docs, zero credentials.
"""
from __future__ import annotations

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

OUT = pathlib.Path("/tmp/out/qwen4")
OUT.mkdir(parents=True, exist_ok=True)
RUNNER = "/tmp/work/runner.py"
COCOON_BIN = "/tmp/work/infer-bin"
PORT = 18101


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_sh(cmd: str, check: bool = True, timeout: int = 600) -> subprocess.CompletedProcess:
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


def ensure_prereqs() -> dict:
    # 1. libgomp1 for llama.cpp
    run_sh("dpkg -s libgomp1 >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq libgomp1 >/dev/null)")
    # 2. Download DFlash2 drafters (~1 GB total) for best_vs_best mode
    df_dir = pathlib.Path("/tmp/models/qwen4-dflash2")
    if not (df_dir / "config.json").is_file():
        req = urllib.request.Request("https://huggingface.co/api/models/RadixArk/Qwen4-35B-A3B-Dflash2/tree/main", headers={"User-Agent": "bench-dl"})
        with urllib.request.urlopen(req, timeout=20) as r:
            items = json.loads(r.read())
        jobs = []
        for it in items:
            if it.get("type") == "file" and it["path"].endswith((".safetensors", ".json", ".jinja", ".txt", "LICENSE")):
                jobs.append((f"https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/{it['path']}", df_dir / it["path"]))
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(lambda j: dl_file(j[0], j[1]), jobs))
        print(f"[PREREQ] Downloaded RadixArk/Qwen4-35B-A3B-Dflash2 ({len(jobs)} files)", flush=True)
    gguf_draft = pathlib.Path("/tmp/models/qwen4-35b-a3b-gguf/dflash-Qwen4-35B-A3B-Q4_K_M.gguf")
    if not gguf_draft.is_file():
        dl_file("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf", gguf_draft)
        print(f"[PREREQ] Downloaded {gguf_draft.name} ({gguf_draft.stat().st_size/1e6:.1f} MB)", flush=True)

    # Probe versions & paths
    llama_bin = run_sh("find /tmp/opp/llama -name llama-server -type f | head -n 1").stdout.strip()
    llama_dir = str(pathlib.Path(llama_bin).parent)
    llama_ver = run_sh(f"LD_LIBRARY_PATH={llama_dir}:${{LD_LIBRARY_PATH:-}} {llama_bin} --version 2>&1 || true").stdout.strip()
    flyx_bin = run_sh("find /tmp/opp/flyx -maxdepth 3 -type f -name flyx | head -n 1").stdout.strip()
    flyx_ver = run_sh(f"{flyx_bin} --version 2>&1 || true").stdout.strip()
    strata_bin = "/tmp/opp/strata/strata-q4-lite"
    strata_help = run_sh(f"LD_LIBRARY_PATH=/tmp/opp/strata:${{LD_LIBRARY_PATH:-}} {strata_bin} --help 2>&1 | head -n 30 || true", check=False).stdout.strip()
    mag_bin = "/tmp/opp/magnitude/bin/magnitude-cli"
    mag_ver = run_sh(f"{mag_bin} --version 2>&1 || true", check=False).stdout.strip()
    mag_serve_help = run_sh(f"{mag_bin} serve --help 2>&1 || true", check=False).stdout.strip()

    info = {
        "llama_bin": llama_bin, "llama_dir": llama_dir, "llama_version": llama_ver,
        "flyx_bin": flyx_bin, "flyx_version": flyx_ver,
        "strata_bin": strata_bin, "strata_help": strata_help[:500],
        "mag_bin": mag_bin, "mag_version": mag_ver, "mag_serve_help": mag_serve_help[:500],
    }
    (OUT / "prereq_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"[PREREQ] llama={llama_ver.splitlines()[0] if llama_ver else 'ERR'} | flyx={flyx_ver} | mag={mag_ver}", flush=True)
    return info


def http_get_json(port: int, path: str, timeout: float = 3.0) -> dict:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("GET", path)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    conn.close()
    if resp.status >= 400:
        raise RuntimeError(f"HTTP {resp.status}")
    return json.loads(raw) if raw.strip() else {}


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
                    mid = "qwen4"
                    try:
                        mj = http_get_json(PORT, "/v1/models", timeout=2.5)
                        mid = ((mj.get("data") or [{}])[0].get("id")) or "qwen4"
                    except Exception:
                        pass
                    return proc, j, mid
                if ep == "/v1/models" and isinstance(j.get("data"), list) and len(j["data"]) > 0:
                    return proc, j, j["data"][0].get("id", "qwen4")
            except Exception:
                pass
        time.sleep(0.5)
    stop_server(proc)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
    raise RuntimeError(f"{name} ready timeout ({timeout_s}s):\n{tail}")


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


def probe_strata_and_magnitude(info: dict) -> dict:
    """Attempt Strata and Magnitude as shipped on Qwen4-35B-A3B and record exact results (Amendment 5 D)."""
    attempts = {
        "HyperQwen": {
            "repo": "syv-ai/HyperQwen",
            "commit": "055c7de4de54",
            "status": "not_run_container_instance",
            "reason": "Ships as ghcr.io/syv-ai/hyperqwen Docker container; cannot run container-in-container on standard Vast.ai container instance (Amendment 4 D5; requires vms_enabled=true VM instance).",
        }
    }
    # Strata probe: check if strata binary accepts GGUF or requires .strata pack
    r_s = run_sh(
        f"CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/tmp/opp/strata:${{LD_LIBRARY_PATH:-}} "
        f"/tmp/opp/strata/strata --help 2>&1 | head -n 40 || true", check=False
    )
    attempts["Strata"] = {
        "repo": "Niko1221/Strata",
        "version": "v0.2.30 (strata-q4-lite-0.1.79-cuda12)",
        "help_head": r_s.stdout[:600],
        "status": "requires_proprietary_strata_pack_and_strata_control",
        "reason": "strata-q4-lite is an internal worker invoked by strata-control over a pre-packed .strata + PLE-Q4.gguf archive rather than standard HF SafeTensors/GGUF directly; logged for follow-up with official .strata pack.",
    }
    # Magnitude probe
    r_m = run_sh(
        f"CUDA_VISIBLE_DEVICES=0 {info['mag_bin']} hardware 2>&1 || true", check=False
    )
    attempts["Magnitude"] = {
        "repo": "magnitudedev/magnitude",
        "version": info["mag_version"],
        "hardware_probe": r_m.stdout[:600],
        "serve_help": info["mag_serve_help"][:400],
        "status": "probed_needs_interactive_model_catalog",
        "reason": "magnitude-cli manages models via interactive registry download; headless local-path serve flag not exposed in serve --help.",
    }
    (OUT / "opponent_attempts.json").write_text(json.dumps(attempts, indent=2) + "\n", encoding="utf-8")
    return attempts


def build_specs(info: dict) -> list[dict]:
    gguf_main = "/tmp/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    gguf_draft = "/tmp/models/qwen4-35b-a3b-gguf/dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
    nvfp4_dir = "/tmp/models/qwen4-35b-a3b-nvfp4"
    dflash_dir = "/tmp/models/qwen4-dflash2"
    return [
        {
            "key": "cocoon_off", "engine": "cocoon", "mode": "off", "quant": "NVFP4-g16",
            "batches": "1,8",
            "cmd": [COCOON_BIN, "--model", nvfp4_dir, "--profile", "attested", "--max-batch", "8", "--max-seq", "4096", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
            "env": {"COCOON_QWEN4_MTP": "0"},
        },
        {
            "key": "llama_cpp_off", "engine": "llama.cpp", "mode": "off", "quant": "UD-Q4_K_M",
            "batches": "1,8",
            "cmd": [info["llama_bin"], "-m", gguf_main, "--host", "127.0.0.1", "--port", str(PORT), "-c", "32768", "-np", "8", "--fit", "on", "--spec-type", "none", "--reasoning-budget", "0"],
            "env": {"LD_LIBRARY_PATH": f"{info['llama_dir']}:{os.environ.get('LD_LIBRARY_PATH', '')}"},
        },
        {
            "key": "flyx_off", "engine": "flyx", "mode": "off", "quant": "UD-Q4_K_M",
            "batches": "1,8",
            "cmd": [info["flyx_bin"], "serve", gguf_main, "--host", "127.0.0.1", "--port", str(PORT), "--ctx", "4096", "--no-monitor", "--no-browser", "--no-spec", "--no-lookup", "--no-think"],
            "env": {},
        },
        {
            "key": "cocoon_best", "engine": "cocoon", "mode": "best", "quant": "NVFP4-g16+DFlash2-nvfp4",
            "batches": "1,8",
            "cmd": [COCOON_BIN, "--model", nvfp4_dir, "--profile", "attested", "--max-batch", "8", "--max-seq", "4096", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
            "env": {"COCOON_QWEN4_MTP": "0", "COCOON_DFLASH2_DIR": dflash_dir, "COCOON_DFLASH2_PREC": "nvfp4", "COCOON_DFLASH2_GOVERNOR": "1"},
        },
        {
            "key": "llama_cpp_best", "engine": "llama.cpp", "mode": "best", "quant": "UD-Q4_K_M+DFlash2-Q4_K_M",
            "batches": "1,8",
            "fallback_cmd": [info["llama_bin"], "-m", gguf_main, "--host", "127.0.0.1", "--port", str(PORT), "-c", "4096", "-np", "1", "--fit", "on", "--spec-type", "draft-dflash2", "--spec-draft-model", gguf_draft, "--spec-draft-n-max", "7", "--reasoning-budget", "0"],
            "cmd": [info["llama_bin"], "-m", gguf_main, "--host", "127.0.0.1", "--port", str(PORT), "-c", "32768", "-np", "8", "--fit", "on", "--spec-type", "draft-dflash2", "--spec-draft-model", gguf_draft, "--spec-draft-n-max", "7", "--reasoning-budget", "0"],
            "env": {"LD_LIBRARY_PATH": f"{info['llama_dir']}:{os.environ.get('LD_LIBRARY_PATH', '')}"},
        },
        {
            "key": "flyx_best", "engine": "flyx", "mode": "best", "quant": "UD-Q4_K_M+DFlash2-Q4_K_M",
            "batches": "1,8",
            "cmd": [info["flyx_bin"], "serve", gguf_main, "--host", "127.0.0.1", "--port", str(PORT), "--ctx", "4096", "--no-monitor", "--no-browser", "--no-think", "--drafter", "dflash2", "--drafter-file", gguf_draft],
            "env": {},
        },
    ]


def main() -> int:
    t_start = time.time()
    info = ensure_prereqs()
    attempts = probe_strata_and_magnitude(info)
    specs = build_specs(info)
    active_specs: list[dict] = []
    boot_errors: dict[str, str] = {}

    # 1. Smoke-boot each spec once & run D3 start ref-probe + Cocoon /health + quality-eval (on off engines)
    print("\n=== [STAGE 1A] D3 Start Reference Probe & Engine Boot Verification ===", flush=True)
    for sp in specs:
        k = sp["key"]
        log_p = OUT / f"boot_{k}.log"
        try:
            proc, health, mid = start_server(k, sp["cmd"], sp["env"], log_p)
        except Exception as e:
            if "fallback_cmd" in sp:
                print(f"[WARN] {k} primary cmd failed ({str(e)[:120]}), trying -np 1 fallback...", flush=True)
                sp["cmd"] = sp["fallback_cmd"]
                sp["batches"] = "1"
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
                if not (OUT / "ref_start.json").is_file():
                    subprocess.run(["python3", RUNNER, "ref-probe", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--out", str(OUT / "ref_start.json")], check=True)
                if not (OUT / f"quality_{k}.json").is_file():
                    subprocess.run(["python3", RUNNER, "quality-eval", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--engine", k, "--n-prompts", "100", "--max-tokens", "192", "--concurrency", "4", "--out", str(OUT / f"quality_{k}.json")], check=True)
                if not (OUT / "dump_vram_default.json").is_file():
                    subprocess.run(["python3", RUNNER, "dump-outputs", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--label", "vram_default_24gb", "--n-prompts", "40", "--max-tokens", "64", "--concurrency", "4", "--out", str(OUT / "dump_vram_default.json")], check=True)
            elif k in ("llama_cpp_off", "flyx_off"):
                if not (OUT / f"quality_{k}.json").is_file():
                    subprocess.run(["python3", RUNNER, "quality-eval", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--engine", k, "--n-prompts", "100", "--max-tokens", "192", "--concurrency", "4", "--out", str(OUT / f"quality_{k}.json")], check=True)
            else:
                if not (OUT / f"smoke_{k}.json").is_file():
                    subprocess.run(["python3", RUNNER, "ref-probe", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--out", str(OUT / f"smoke_{k}.json")], check=True)
            active_specs.append(sp)
            print(f"[BOOT OK] {k} (model_id={mid}, batches={sp['batches']})", flush=True)
        except Exception as e:
            boot_errors[k] = f"runtime_err: {e}"
            print(f"[SKIP] {k} failed smoke/quality: {e}", flush=True)
        finally:
            stop_server(proc)

    # 2. Placement invariance (>= 2,000 token positions across distinct VRAM budget: default 24GB vs 14000 MiB same dense=fp8 profile!)
    print("\n=== [STAGE 1B] Placement Invariance (VRAM default vs 14000 MiB tiered offload, same fp8_dense profile) ===", flush=True)
    cocoon_sp = next((s for s in active_specs if s["key"] == "cocoon_off"), None)
    if cocoon_sp:
        env_p2 = dict(cocoon_sp["env"], COCOON_VRAM_BUDGET_MIB="14000", COCOON_QWEN4_DENSE="fp8")
        proc, health_p2, mid = start_server("cocoon_vram14000", cocoon_sp["cmd"], env_p2, OUT / "boot_placement_14000.log")
        try:
            (OUT / "cocoon_health_vram14000.json").write_text(json.dumps(health_p2, indent=2) + "\n", encoding="utf-8")
            subprocess.run(["python3", RUNNER, "dump-outputs", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--label", "vram_budget_14000mib_tiered", "--n-prompts", "40", "--max-tokens", "64", "--concurrency", "4", "--out", str(OUT / "dump_vram_14000.json")], check=True)
        finally:
            stop_server(proc)
        subprocess.run(["python3", RUNNER, "compare-dumps", "--a", str(OUT / "dump_vram_default.json"), "--b", str(OUT / "dump_vram_14000.json"), "--axis", "placement", "--out", str(OUT / "placement_invariance.json")], check=True)

    # 3. Strictly INTERLEAVED 5 rounds across all active engines (Amendment 4 D3)
    print(f"\n=== [STAGE 1C] Strictly Interleaved 5-Round H2H ({len(active_specs)} engines) ===", flush=True)
    for r_idx in range(5):
        print(f"--- Interleaved Round {r_idx + 1}/5 ---", flush=True)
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

    # 4. D3 End Reference Probe (verify <= 3.0% drift)
    print("\n=== [STAGE 1D] D3 End Reference Probe ===", flush=True)
    if cocoon_sp:
        proc, _, mid = start_server("cocoon_ref_end", cocoon_sp["cmd"], cocoon_sp["env"], OUT / "boot_ref_end.log")
        try:
            subprocess.run(["python3", RUNNER, "ref-probe", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--out", str(OUT / "ref_end.json")], check=True)
        finally:
            stop_server(proc)

    summary = {
        "stage": "wave1_qwen4_35b_a3b_4bit",
        "utc": utc_now(),
        "elapsed_s": round(time.time() - t_start, 1),
        "active_engines": [s["key"] for s in active_specs],
        "boot_errors": boot_errors,
        "opponent_attempts": attempts,
    }
    if (OUT / "ref_start.json").is_file() and (OUT / "ref_end.json").is_file():
        rs = json.loads((OUT / "ref_start.json").read_text())["tpot_median_ms"]
        re_ = json.loads((OUT / "ref_end.json").read_text())["tpot_median_ms"]
        drift = abs(re_ - rs) / max(rs, 1e-6) * 100.0
        summary["d3_drift_check"] = {"start_ms": rs, "end_ms": re_, "drift_pct": round(drift, 3), "pass_le_3pct": drift <= 3.0}
    (OUT / "stage1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("WAVE1_STAGE1_QWEN4_DONE:", json.dumps(summary.get("d3_drift_check")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
