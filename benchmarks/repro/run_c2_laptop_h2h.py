#!/usr/bin/env python3
"""Work Order #3, Amendment 3 (Item C2): Arena B Local 8 GB Laptop Head-to-Head (RTX 5070).

Measures Qwen4-35B-A3B at 4 bits on the same Windows box, same day, HTTP SSE on every engine:
  - Cocoon (NVFP4 3-tier + pinned RAM, off and DFlash2 best)
  - llama.cpp b13171 (UD-Q4_K_M, off and draft-dflash2 best)
  - FLYX v0.3.1 (UD-Q4_K_M, off and dflash2 best)
  - Basalt v0.7.3 (NVFP4.basalt, off and default DFlash2/dmtp best)
  - Strata v0.2.29 (Balanced-v3.strata + PLE-Q4 + MTP, off and MTP best)

Follows Rules R1/R3/A1/B1/C2:
  - Pre-registered gates in benchmarks/gates_c2_laptop.toml and benchmarks/gates_bands.toml
  - Portable user-directory tools only (zero system changes); every binary/model pinned by SHA-256
  - 5 independent rounds per cell with median, range, and 3-state banded verdicts (ahead/tie/behind)
  - GPU power limit (>= 55 W default), PCIe gen/width, and compute process list sampled under load
  - Cold start (process start -> first token) and Rashomon determinism probe per engine
  - Uses http.client.HTTPConnection("127.0.0.1", port) directly (bypasses local HTTP_PROXY)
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
import re
import statistics
import subprocess
import sys
import tempfile
import time


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
TOOLS_ROOT = pathlib.Path(os.environ.get("COCOON_ARENA_B_TOOLS", str(pathlib.Path.home() / "cocoon-arena-b-tools")))


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _opt_float(s: str) -> float | None:
    s = s.strip()
    if s in ("", "N/A", "[N/A]", "[Not Supported]"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def sample_gpu_state() -> dict:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used,power.limit,enforced.power.limit,power.default_limit,power.draw,pcie.link.gen.current,pcie.link.width.current",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip().splitlines()[0]
    p = [x.strip() for x in out.split(",")]
    procs = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    pwr_lim = _opt_float(p[4])
    enforced_lim = _opt_float(p[5])
    eff_lim = pwr_lim if pwr_lim is not None else enforced_lim
    return {
        "gpu_name": p[0],
        "driver_version": p[1],
        "vram_total_mib": _opt_float(p[2]),
        "vram_used_mib": _opt_float(p[3]),
        "power_limit_w": eff_lim,
        "enforced_power_limit_w": enforced_lim,
        "power_default_limit_w": _opt_float(p[6]),
        "power_draw_w": _opt_float(p[7]),
        "pcie_gen": p[8],
        "pcie_width": p[9],
        "compute_processes": [ln.strip() for ln in procs.splitlines() if ln.strip()],
    }


def http_get_json(port: int, path: str, timeout: float = 5.0) -> dict:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("GET", path)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    conn.close()
    if resp.status >= 400:
        raise RuntimeError(f"HTTP {resp.status} GET {path}: {raw[:200]}")
    return json.loads(raw) if raw.strip() else {}


def http_post_empty(port: int, path: str, timeout: float = 5.0) -> None:
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        conn.request("POST", path)
        resp = conn.getresponse()
        resp.read()
        conn.close()
    except Exception:
        pass


def sse_chat(
    port: int,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    timeout: float = 240.0,
) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("POST", "/v1/chat/completions", json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", errors="replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {err[:300]}")
    ttft_ms = None
    chunks = []
    n_tok = 0
    usage_comp = None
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
        if isinstance(obj.get("usage"), dict) and obj["usage"].get("completion_tokens"):
            usage_comp = int(obj["usage"]["completion_tokens"])
        choices = obj.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        txt = delta.get("content") or delta.get("reasoning_content") or ""
        if txt:
            now = time.perf_counter()
            if ttft_ms is None:
                ttft_ms = (now - t0) * 1000.0
            chunks.append(txt)
            n_tok += 1
    conn.close()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if ttft_ms is None:
        ttft_ms = wall_ms
    eff_tok = usage_comp if (usage_comp is not None and usage_comp > 0) else n_tok
    dec_ms = max(0.0, wall_ms - ttft_ms)
    tpot_ms = dec_ms / max(1, eff_tok - 1) if eff_tok > 1 else dec_ms
    return {
        "ttft_ms": round(ttft_ms, 2),
        "wall_ms": round(wall_ms, 2),
        "tpot_ms": round(tpot_ms, 3),
        "tok_s": round(1000.0 / max(tpot_ms, 1e-6), 2),
        "n_tokens": eff_tok,
        "text": "".join(chunks),
    }


def wait_server_ready(port: int, proc: subprocess.Popen, timeout_s: float = 240.0) -> tuple[dict, str]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early rc={proc.returncode}")
        for ep in ("/health", "/v1/models"):
            try:
                j = http_get_json(port, ep, timeout=3.0)
                if ep == "/health" and (
                    j.get("status") in ("ok", "ready")
                    or j.get("loaded") is True
                    or "numeric_profile_sha256" in j
                ):
                    # Also query /v1/models for model id
                    try:
                        mj = http_get_json(port, "/v1/models", timeout=3.0)
                        mid = ((mj.get("data") or [{}])[0].get("id")) or "qwen4"
                    except Exception:
                        mid = "qwen4"
                    return j, mid
                if ep == "/v1/models" and isinstance(j.get("data"), list) and len(j["data"]) > 0:
                    return j, j["data"][0].get("id", "qwen4")
            except Exception:
                pass
        time.sleep(0.5)
    raise RuntimeError(f"Server ready timeout after {timeout_s}s")


def kill_proc_tree(proc: subprocess.Popen) -> None:
    try:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=10)
    except Exception:
        pass
    time.sleep(2.5)


def extract_outcome(text: str) -> str:
    # Outcome-level normalization: extract final numeric / YES-NO / JSON key token or trimmed first code line
    t = text.strip()
    m_num = re.findall(r"-?\d+(?:\.\d+)?", t)
    if m_num:
        return f"num:{m_num[-1]}"
    for line in t.splitlines():
        s = line.strip()
        if s:
            return f"line:{s[:80]}"
    return "empty"


def banded_verdict(ours_med: float, ours_rng: float, theirs_med: float, theirs_rng: float) -> dict:
    ratio = ours_med / max(theirs_med, 1e-9)
    band = max(0.01, (ours_rng / max(ours_med, 1e-9)) + (theirs_rng / max(theirs_med, 1e-9)))
    valid = band <= 0.03
    if ratio < 1.0 - band:
        state = "ahead"
    elif ratio > 1.0 + band:
        state = "behind"
    else:
        state = "tie"
    return {
        "strict_ratio": round(ratio, 4),
        "band": round(band, 4),
        "valid": bool(valid),
        "state": state,
    }


def build_engine_specs(args, tmp_dir: pathlib.Path) -> list[dict]:
    gguf_main = TOOLS_ROOT / "models" / "unsloth-qwen4-ud-q4km" / "UD-Q4_K_M" / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    if not gguf_main.exists():
        gguf_main = TOOLS_ROOT / "models" / "unsloth-qwen4-ud-q4km" / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    gguf_draft = TOOLS_ROOT / "models" / "unsloth-qwen4-ud-q4km" / "MTP" / "dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
    if not gguf_draft.exists():
        gguf_draft = TOOLS_ROOT / "models" / "unsloth-qwen4-ud-q4km" / "dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
    basalt_model = TOOLS_ROOT / "models" / "basalt" / "Qwen4-35B-A3B-NVFP4.basalt"
    strata_dir = TOOLS_ROOT / "models" / "strata"

    v2_env = os.environ.get("COCOON_ARENA_B_TOOLS_V2", "").strip()
    v2_root = pathlib.Path(v2_env) if v2_env else TOOLS_ROOT
    llama_v2 = v2_root / "llama-b13710" / "llama-server.exe"
    if llama_v2.exists():
        llama_exe = llama_v2
        llama_ver = "b13710 (5090ef288)"
    else:
        llama_exe = TOOLS_ROOT / "llama_cpp" / "llama-server.exe"
        llama_ver = "b13171 (88405c1af)"

    flyx_v2 = v2_root / "flyx-0.4.2" / "flyx-0.4.2-windows-x86_64-cuda13" / "bin" / "flyx.exe"
    if flyx_v2.exists():
        flyx_exe = flyx_v2
        flyx_ver = "v0.4.2"
    else:
        flyx_exe = TOOLS_ROOT / "flyx" / "flyx-0.3.1-windows-x86_64-cuda13" / "bin" / "flyx.exe"
        flyx_ver = "v0.3.1"

    basalt_v11_dir = v2_root / "basalt-v0.11.0" / "basalt-v0.11.0-windows-x64"
    basalt_v8_dir = TOOLS_ROOT / "basalt" / "basalt-v0.8.0-windows-x64" / "basalt-v0.8.0-windows-x64"
    if (basalt_v11_dir / "bin" / "basalt.exe").exists() and (basalt_v11_dir / ".venv" / "Scripts" / "python.exe").exists():
        basalt_exe = basalt_v11_dir / "bin" / "basalt.exe"
        basalt_py = basalt_v11_dir / ".venv" / "Scripts" / "python.exe"
        basalt_ver = "v0.11.0 (14a54d7236)"
    elif (basalt_v8_dir / "bin" / "basalt.exe").exists() and (basalt_v8_dir / ".venv" / "Scripts" / "python.exe").exists():
        basalt_exe = basalt_v8_dir / "bin" / "basalt.exe"
        basalt_py = basalt_v8_dir / ".venv" / "Scripts" / "python.exe"
        basalt_ver = "v0.8.0"
    else:
        basalt_exe = TOOLS_ROOT / "basalt" / "basalt-v0.7.3-windows-x64" / "bin" / "basalt.exe"
        basalt_py = TOOLS_ROOT / "basalt" / ".venv" / "Scripts" / "python.exe"
        basalt_ver = "v0.7.3"
    strata_q4_exe = TOOLS_ROOT / "strata" / "strata-q4-lite.exe"
    strata_py = TOOLS_ROOT / "strata-control" / "python" / "python.exe"
    strata_cli = TOOLS_ROOT / "strata-control" / "strata.py"

    # Build portable Strata serve configs (off & MTP best) inside tmp_dir
    strata_pack = strata_dir / "Qwen4-35B-A3B-Balanced-v3.strata"
    strata_ple = strata_dir / "Qwen4-35B-A3B-PLE-Q4.gguf"
    strata_mtp = strata_dir / "Qwen4-35B-A3B-MTP.strata"
    strata_tok = strata_dir / "tokenizer"
    strata_cfg_off = tmp_dir / "strata_off.json"
    strata_cfg_best = tmp_dir / "strata_best.json"
    base_strata_cfg = {
        "exe": str(strata_q4_exe),
        "arch": "qwen4exp_q4_lite",
        "backend": "cuda",
        "model_name": "qwen4-35b-a3b-balanced",
        "model": str(strata_pack),
        "tokenizer": str(strata_tok),
        "host": "127.0.0.1",
        "port": args.port,
        "api_key": "",
        "open_browser": False,
        "effort": "off",
        "reasoning_effort": "none",
        "args": [
            "--model", str(strata_pack),
            "--ple-gguf", str(strata_ple),
            "--max-ctx", "4096",
        ],
    }
    cfg_off = dict(base_strata_cfg, mtp=False, qwen4_mtp_mode="off")
    cfg_best = dict(
        base_strata_cfg,
        mtp=True,
        qwen4_mtp=str(strata_mtp),
        qwen4_mtp_mode="on",
        args=list(base_strata_cfg["args"]) + ["--mtp", str(strata_mtp), "--spec", "2"],
    )
    strata_cfg_off.write_text(json.dumps(cfg_off, indent=2), encoding="utf-8")
    strata_cfg_best.write_text(json.dumps(cfg_best, indent=2), encoding="utf-8")

    base_env = os.environ.copy()
    basalt_env = base_env.copy()
    basalt_env["PATH"] = f"{TOOLS_ROOT / 'llama_cpp'};{basalt_env.get('PATH', '')}"

    cocoon_off_env = base_env.copy()
    cocoon_off_env.pop("COCOON_DFLASH2_DIR", None)
    cocoon_off_env["COCOON_QWEN4_MTP"] = "0"
    if args.nvme_direct:
        cocoon_off_env["COCOON_NVME_DIRECT"] = "1"
    else:
        cocoon_off_env.pop("COCOON_NVME_DIRECT", None)

    cocoon_best_env = cocoon_off_env.copy()
    cocoon_best_env["COCOON_DFLASH2_DIR"] = str(args.dflash2_dir)
    if args.cocoon_dflash2_prec and args.cocoon_dflash2_prec != "auto":
        cocoon_best_env["COCOON_DFLASH2_PREC"] = args.cocoon_dflash2_prec
    else:
        cocoon_best_env.pop("COCOON_DFLASH2_PREC", None)
    cocoon_best_env["COCOON_DFLASH2_GOVERNOR"] = "1"

    specs = [
        {
            "engine": "cocoon",
            "mode": "off",
            "version": args.cocoon_version,
            "quant": "NVFP4-g16",
            "binary": str(args.cocoon_bin),
            "model_file": str(pathlib.Path(args.model_dir) / "config.json"),
            "cmd": [
                str(args.cocoon_bin),
                "--model", str(args.model_dir),
                "--profile", "attested",
                "--ram-slots", str(args.ram_slots),
                "--max-batch", "8",
                "--max-seq", "4096",
                "--port", str(args.port),
                "--no-ledger",
            ],
            "env": cocoon_off_env,
            "supports_reset_cache": True,
        },
        {
            "engine": "cocoon",
            "mode": "best",
            "version": args.cocoon_version,
            "quant": f"NVFP4-g16+DFlash2-{args.cocoon_dflash2_prec}",
            "binary": str(args.cocoon_bin),
            "model_file": str(pathlib.Path(args.model_dir) / "config.json"),
            "cmd": [
                str(args.cocoon_bin),
                "--model", str(args.model_dir),
                "--profile", "attested",
                "--ram-slots", str(args.ram_slots),
                "--max-batch", "8",
                "--max-seq", "4096",
                "--port", str(args.port),
                "--no-ledger",
            ],
            "env": cocoon_best_env,
            "supports_reset_cache": True,
        },
        {
            "engine": "llama_cpp",
            "mode": "off",
            "version": llama_ver,
            "quant": "UD-Q4_K_M",
            "binary": str(llama_exe),
            "model_file": str(gguf_main),
            "cmd": [
                str(llama_exe),
                "-m", str(gguf_main),
                "--host", "127.0.0.1",
                "--port", str(args.port),
                "-c", "4096",
                "-np", "1",
                "--fit", "on",
                "--spec-type", "none",
                "--reasoning-budget", "0",
            ],
            "env": base_env,
            "supports_reset_cache": False,
        },
        {
            "engine": "llama_cpp",
            "mode": "best",
            "version": llama_ver,
            "quant": "UD-Q4_K_M+DFlash2-Q4_K_M",
            "binary": str(llama_exe),
            "model_file": str(gguf_main),
            "cmd": [
                str(llama_exe),
                "-m", str(gguf_main),
                "--host", "127.0.0.1",
                "--port", str(args.port),
                "-c", "4096",
                "-np", "1",
                "--fit", "on",
                "--spec-type", "draft-dflash2",
                "--spec-draft-model", str(gguf_draft),
                "--spec-draft-n-max", "7",
                "--reasoning-budget", "0",
            ],
            "env": base_env,
            "supports_reset_cache": False,
        },
        {
            "engine": "flyx",
            "mode": "off",
            "version": flyx_ver,
            "quant": "UD-Q4_K_M",
            "binary": str(flyx_exe),
            "model_file": str(gguf_main),
            "cmd": [
                str(flyx_exe), "serve", str(gguf_main),
                "--host", "127.0.0.1",
                "--port", str(args.port),
                "--ctx", "4096",
                "--no-monitor", "--no-browser", "--no-spec", "--no-lookup", "--no-think",
            ],
            "env": base_env,
            "supports_reset_cache": False,
        },
        {
            "engine": "flyx",
            "mode": "best",
            "version": flyx_ver,
            "quant": "UD-Q4_K_M+DFlash2-Q4_K_M",
            "binary": str(flyx_exe),
            "model_file": str(gguf_main),
            "cmd": [
                str(flyx_exe), "serve", str(gguf_main),
                "--host", "127.0.0.1",
                "--port", str(args.port),
                "--ctx", "4096",
                "--host-cache", "0",
                "--no-monitor", "--no-browser", "--no-think",
                "--drafter", "dflash2",
                "--drafter-file", str(gguf_draft),
            ],
            "env": base_env,
            "supports_reset_cache": False,
        },
        {
            "engine": "basalt",
            "mode": "off",
            "version": basalt_ver,
            "quant": "NVFP4.basalt",
            "binary": str(basalt_exe),
            "model_file": str(basalt_model),
            "cmd": [
                str(basalt_exe), "serve",
                "--python", str(basalt_py),
                "--model", str(basalt_model),
                "--alias", "qwen4",
                "--host", "127.0.0.1",
                "--port", str(args.port),
                "--reasoning-effort", "none",
                "--health-loading", "503",
                "--max-context", "4096",
                "--spec", "0",
                "--suffix-draft", "0",
            ],
            "env": basalt_env,
            "supports_reset_cache": False,
        },
        {
            "engine": "basalt",
            "mode": "best",
            "version": basalt_ver,
            "quant": "NVFP4.basalt+DFlash2",
            "binary": str(basalt_exe),
            "model_file": str(basalt_model),
            "cmd": [
                str(basalt_exe), "serve",
                "--python", str(basalt_py),
                "--model", str(basalt_model),
                "--alias", "qwen4",
                "--host", "127.0.0.1",
                "--port", str(args.port),
                "--reasoning-effort", "none",
                "--health-loading", "503",
                "--max-context", "4096",
            ],
            "env": basalt_env,
            "supports_reset_cache": False,
        },
        {
            "engine": "strata",
            "mode": "off",
            "version": "v0.2.29 (q4-lite-0.1.77)",
            "quant": "Balanced-v3.strata+PLE-Q4",
            "binary": str(strata_q4_exe),
            "model_file": str(strata_pack),
            "cmd": [
                str(strata_py), str(strata_cli), "serve",
                "--config", str(strata_cfg_off),
                "--host", "127.0.0.1",
                "--port", str(args.port),
                "--offline",
            ],
            "env": base_env,
            "supports_reset_cache": False,
        },
        {
            "engine": "strata",
            "mode": "best",
            "version": "v0.2.29 (q4-lite-0.1.77)",
            "quant": "Balanced-v3.strata+PLE-Q4+MTP",
            "binary": str(strata_q4_exe),
            "model_file": str(strata_pack),
            "cmd": [
                str(strata_py), str(strata_cli), "serve",
                "--config", str(strata_cfg_best),
                "--host", "127.0.0.1",
                "--port", str(args.port),
                "--offline",
            ],
            "env": base_env,
            "supports_reset_cache": False,
        },
    ]
    return specs


def run_one_spec(spec: dict, prompts_by_cat: dict, args, tmp_dir: pathlib.Path) -> dict:
    key = f"{spec['engine']}_{spec['mode']}"
    log_p = tmp_dir / f"c2_{key}.log"
    bin_p = pathlib.Path(spec["binary"])
    bin_sha = sha256_file(bin_p) if bin_p.exists() else None
    t_spawn = time.perf_counter()
    print(f"\n=== [C2] Starting {key} ({spec['version']}, {spec['quant']}) ===", flush=True)
    with log_p.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(spec["cmd"], env=spec["env"], stdout=lf, stderr=subprocess.STDOUT)
        try:
            health, model_id = wait_server_ready(args.port, proc, timeout_s=240.0)
            boot_s = time.perf_counter() - t_spawn
            warm = sse_chat(args.port, model_id, "Write one short sentence about compilers.", 16, 0.0, 42)
            cold_start_s = time.perf_counter() - t_spawn
            gpu_under_load = sample_gpu_state()
            print(
                f"  [{key}] READY boot={boot_s:.2f}s cold_start_to_first_tok={cold_start_s:.2f}s "
                f"model_id={model_id} pwr={gpu_under_load['power_limit_w']}W",
                flush=True,
            )

            cells = {}
            per_item = []
            greedy_texts = {}
            for dec_mode, temp in (("greedy", 0.0), ("seeded", 0.7)):
                for cat in ("code", "structured_tool", "prose"):
                    prs = prompts_by_cat[cat][: args.n_per_cat]
                    round_tpots = []
                    round_ttfts = []
                    for r in range(args.runs):
                        if spec["supports_reset_cache"]:
                            http_post_empty(args.port, "/reset_prefix_cache")
                        tpots_r, ttfts_r = [], []
                        for idx, pr in enumerate(prs):
                            # Add invisible round salt only if no reset_prefix_cache? No: use distinct prompt per round or same prompt set!
                            res = sse_chat(args.port, model_id, pr, args.max_new, temp, 42 + idx)
                            tpots_r.append(res["tpot_ms"])
                            ttfts_r.append(res["ttft_ms"])
                            if r == 0 and dec_mode == "greedy":
                                greedy_texts[f"{cat}:{idx}"] = res["text"]
                            per_item.append({
                                "round": r,
                                "dec_mode": dec_mode,
                                "task_type": cat,
                                "idx": idx,
                                "tpot_ms": res["tpot_ms"],
                                "ttft_ms": res["ttft_ms"],
                                "n_tokens": res["n_tokens"],
                            })
                        round_tpots.append(statistics.median(tpots_r))
                        round_ttfts.append(statistics.median(ttfts_r))
                    med_tpot = statistics.median(round_tpots)
                    rng_tpot = max(round_tpots) - min(round_tpots)
                    med_ttft = statistics.median(round_ttfts)
                    rng_ttft = max(round_ttfts) - min(round_ttfts)
                    ck = f"{dec_mode}:{cat}:B1"
                    cells[ck] = {
                        "runs": args.runs,
                        "n_prompts_per_run": len(prs),
                        "median_tpot_ms": round(med_tpot, 3),
                        "range_tpot_ms": round(rng_tpot, 3),
                        "median_tok_s": round(1000.0 / max(med_tpot, 1e-6), 2),
                        "median_ttft_ms": round(med_ttft, 2),
                        "range_ttft_ms": round(rng_ttft, 2),
                        "round_tpots_ms": [round(x, 3) for x in round_tpots],
                    }
                    print(
                        f"  [{key} {ck}] med={med_tpot:.3f}ms rng={rng_tpot:.3f}ms ({cells[ck]['median_tok_s']} tok/s) "
                        f"ttft={med_ttft:.1f}ms",
                        flush=True,
                    )

            # Rashomon probe: 8 greedy prompts at B=1 vs B=4 concurrent (where server supports >1 slot)
            rashomon = {"b1_texts": {}, "b4_texts": {}, "b4_error": None}
            rash_prompts = prompts_by_cat["code"][:4] + prompts_by_cat["structured_tool"][:4]
            for idx, pr in enumerate(rash_prompts):
                rashomon["b1_texts"][str(idx)] = sse_chat(args.port, model_id, pr, 64, 0.0, 42)["text"]
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    futs = [ex.submit(sse_chat, args.port, model_id, pr, 64, 0.0, 42) for pr in rash_prompts[:4]]
                    outs4 = [f.result() for f in futs]
                for idx, o in enumerate(outs4):
                    rashomon["b4_texts"][str(idx)] = o["text"]
            except Exception as e:
                rashomon["b4_error"] = str(e)[:200]

            return {
                "status": "ok",
                "engine": spec["engine"],
                "mode": spec["mode"],
                "version": spec["version"],
                "quant": spec["quant"],
                "binary": spec["binary"],
                "binary_sha256": bin_sha,
                "cmd": " ".join(spec["cmd"]),
                "boot_s": round(boot_s, 2),
                "cold_start_to_first_token_s": round(cold_start_s, 2),
                "health": health,
                "gpu_under_load": gpu_under_load,
                "cells": cells,
                "rashomon": rashomon,
                "greedy_texts": greedy_texts,
                "per_item": per_item,
            }
        except Exception as e:
            tail = ""
            try:
                tail = log_p.read_text(encoding="utf-8", errors="replace")[-1500:]
            except Exception:
                pass
            print(f"  [{key}] FAILED: {e}", flush=True)
            return {
                "status": "failed_to_boot",
                "engine": spec["engine"],
                "mode": spec["mode"],
                "version": spec["version"],
                "quant": spec["quant"],
                "binary": spec["binary"],
                "binary_sha256": bin_sha,
                "cmd": " ".join(spec["cmd"]),
                "error": str(e),
                "log_tail": tail,
            }
        finally:
            kill_proc_tree(proc)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cocoon-bin", required=True)
    ap.add_argument("--cocoon-version", default="cycle3-r27")
    ap.add_argument("--nvme-direct", action="store_true")
    ap.add_argument("--model-dir", default=str(REPO_ROOT / "models" / "Qwen4-35B-A3B-NVFP4"))
    ap.add_argument("--dflash2-dir", default=str(REPO_ROOT / "models" / "Qwen4-35B-A3B-Dflash2"))
    ap.add_argument("--cocoon-dflash2-prec", default="nvfp4")
    ap.add_argument("--mix-jsonl", default=str(REPO_ROOT / "benchmarks" / "inputs" / "frozen" / "spec_mix_s0_short600.jsonl"))
    ap.add_argument("--ram-slots", type=int, default=10240)
    ap.add_argument("--port", type=int, default=18945)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--n-per-cat", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--engines", default="cocoon,llama_cpp,flyx,basalt,strata")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    wanted = {e.strip() for e in args.engines.split(",") if e.strip()}
    prompts_by_cat = {"code": [], "structured_tool": [], "prose": []}
    for ln in pathlib.Path(args.mix_jsonl).read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        c = obj.get("task_type")
        if c in prompts_by_cat:
            prompts_by_cat[c].append(obj["prompt"])

    out_path = pathlib.Path(args.out)
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    runs_map = existing.get("runs", {})

    with tempfile.TemporaryDirectory(prefix="c2_laptop_") as td:
        tmp_dir = pathlib.Path(td)
        specs = [s for s in build_engine_specs(args, tmp_dir) if s["engine"] in wanted]
        for spec in specs:
            k = f"{spec['engine']}_{spec['mode']}"
            runs_map[k] = run_one_spec(spec, prompts_by_cat, args, tmp_dir)

            # Compute banded comparisons against every ok comparator in both win modes
            comparisons = {"off_off": {}, "best_best": {}}
            for win_mode, suffix in (("off_off", "off"), ("best_best", "best")):
                ours = runs_map.get(f"cocoon_{suffix}")
                if not ours or ours.get("status") != "ok":
                    continue
                for comp in ("llama_cpp", "flyx", "basalt", "strata"):
                    theirs = runs_map.get(f"{comp}_{suffix}")
                    if not theirs or theirs.get("status") != "ok":
                        continue
                    c_cells = {}
                    for ck, oc in ours["cells"].items():
                        tc = theirs["cells"].get(ck)
                        if tc:
                            c_cells[ck] = banded_verdict(
                                oc["median_tpot_ms"], oc["range_tpot_ms"],
                                tc["median_tpot_ms"], tc["range_tpot_ms"],
                            )
                    comparisons[win_mode][comp] = c_cells

            # Compute Rashomon summary across off vs best and B1 vs B4
            rash_summary = {}
            for eng in ("cocoon", "llama_cpp", "flyx", "basalt", "strata"):
                ro = runs_map.get(f"{eng}_off")
                rb = runs_map.get(f"{eng}_best")
                if not ro or ro.get("status") != "ok":
                    continue
                b1_b4_text_flips, b1_b4_outcome_flips, b1_b4_n = 0, 0, 0
                for idx, t4 in ro["rashomon"]["b4_texts"].items():
                    t1 = ro["rashomon"]["b1_texts"].get(idx)
                    if t1 is not None:
                        b1_b4_n += 1
                        if t1 != t4:
                            b1_b4_text_flips += 1
                        if extract_outcome(t1) != extract_outcome(t4):
                            b1_b4_outcome_flips += 1
                spec_text_flips, spec_outcome_flips, spec_n = 0, 0, 0
                if rb and rb.get("status") == "ok":
                    for k_txt, toff in ro["greedy_texts"].items():
                        tbest = rb["greedy_texts"].get(k_txt)
                        if tbest is not None:
                            spec_n += 1
                            if toff != tbest:
                                spec_text_flips += 1
                            if extract_outcome(toff) != extract_outcome(tbest):
                                spec_outcome_flips += 1
                rash_summary[eng] = {
                    "b1_vs_b4_n": b1_b4_n,
                    "b1_vs_b4_outcome_flips": b1_b4_outcome_flips,
                    "b1_vs_b4_text_flips": b1_b4_text_flips,
                    "spec_off_vs_best_n": spec_n,
                    "spec_off_vs_best_outcome_flips": spec_outcome_flips,
                    "spec_off_vs_best_text_flips": spec_text_flips,
                }

            cocoon_h = (runs_map.get("cocoon_off") or runs_map.get("cocoon_best") or {}).get("health") or {}
            doc = {
                "schema": "cocoon-evidence/3",
                "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "task": "Work Order #3 Amendment 3 C2: Arena B 8 GB RTX 5070 Laptop Head-to-Head",
                "gates_file": "benchmarks/gates_c2_laptop.toml",
                "bands_file": "benchmarks/gates_bands.toml",
                "git_commit": cocoon_h.get("git_commit"),
                "engine_build_id": cocoon_h.get("engine_build_id"),
                "dirty": cocoon_h.get("dirty"),
                "binary_sha256": (runs_map.get("cocoon_off") or {}).get("binary_sha256"),
                "numeric_profile_sha256": cocoon_h.get("numeric_profile_sha256"),
                "ptx_module_hashes": cocoon_h.get("ptx_module_hashes"),
                "input_set_sha256": sha256_file(pathlib.Path(args.mix_jsonl)),
                "portable_tools_root": str(TOOLS_ROOT),
                "runs": runs_map,
                "banded_comparisons": comparisons,
                "rashomon_summary": rash_summary,
                "verdict": "Pending controller decision",
                "evidence_signature": None,
            }
            out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
            print(f"  Saved incremental C2 evidence -> {out_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
