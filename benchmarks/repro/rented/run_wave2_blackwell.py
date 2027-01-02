#!/usr/bin/env python3
"""Wave 2 Arena B Blackwell (sm_120: RTX 5090, RTX 5070 12 GB, RTX 5060 Ti 16 GB, RTX PRO 6000 96 GB)
strictly interleaved 5-round H2H runner (Amendment 4 E.2 + Amendment 5 B1/B5/D/E + Amendment 2 B1).

Usage on rented instance:
  python3 /tmp/work/run_wave2_blackwell.py qwen4   [--vram-gb 32|12|16|96]
  python3 /tmp/work/run_wave2_blackwell.py qwen38  [--vram-gb 32|96]

Covers:
  - Cocoon (NVFP4-g16, off & best w/ DFlash2-nvfp4)
  - Basalt v0.7.3 (Blackwell sm_120 native, off & best w/ DFlash2)
  - FLYX v0.3.1 (UD-Q4_K_M, off & best w/ DFlash2)
  - llama.cpp (UD-Q4_K_M, off & best w/ DFlash2)
  - Hyperflare v0.7.4 (probe & run if model core supported, else log)
  - NInfer / Strata / Magnitude / HyperQwen (probed/logged per Amendment 5 D)
Plus D3 start/end drift check (<= 3.0%), placement invariance (>= 2,000 token positions),
equal-bits quality evaluation (70 scored items), and D4 cross-machine output dumps.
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
F5C_RUNNER = "/tmp/work/run_f5c_public_tasks.py"
C2_SUITE_GZ = "/tmp/work/c2_equal_bits_500.jsonl.gz"
COCOON_CORE_BIN = "/tmp/work/infer-bin-core"
COCOON_ENT_BIN = "/tmp/work/infer-bin-ent"
PORT = 18201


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
            url = f"https://huggingface.co/{repo}/resolve/{rev}/{it['path']}"
            jobs.append((url, dst / it["path"], it["path"]))
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(lambda j: dl_file(j[0], j[1]), jobs))
    files = []
    total = 0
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


def ensure_gpu0_clean() -> None:
    run_sh("pkill -9 -x infer-bin 2>/dev/null || true; pkill -9 -x infer-bin-core 2>/dev/null || true; pkill -9 -x infer-bin-ent 2>/dev/null || true; pkill -9 -x llama-server 2>/dev/null || true; pkill -9 -x flyx 2>/dev/null || true; pkill -9 -x basalt 2>/dev/null || true; pkill -9 -f '/tmp/opp/basalt' 2>/dev/null || true; pkill -9 -x flare 2>/dev/null || true")
    for _ in range(30):
        mem = run_sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | tr -d ' '").stdout.strip()
        if mem.isdigit() and int(mem) < 150:
            return
        time.sleep(0.5)
    raise RuntimeError("GPU 0 not clean")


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


def start_server(name: str, cmd: list[str], env_extra: dict[str, str], log_path: pathlib.Path, timeout_s: float = 240.0):
    ensure_gpu0_clean()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env.update(env_extra)
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            log_f.close()
            raise RuntimeError(f"{name} exited rc={proc.returncode}:\n{log_path.read_text(errors='replace')[-1200:]}")
        for ep in ("/health", "/v1/models"):
            try:
                j = http_get_json(PORT, ep, timeout=2.5)
                if ep == "/health" and (j.get("status") in ("ok", "ready") or j.get("loaded") is True or "numeric_profile_sha256" in j):
                    mid = "model"
                    try:
                        mj = http_get_json(PORT, "/v1/models", timeout=2.5)
                        mid = ((mj.get("data") or [{}])[0].get("id")) or "model"
                    except Exception:
                        pass
                    return proc, j, mid
                if ep == "/v1/models" and isinstance(j.get("data"), list) and len(j["data"]) > 0:
                    return proc, j, j["data"][0].get("id", "model")
            except Exception:
                pass
        time.sleep(0.5)
    stop_server(proc)
    raise RuntimeError(f"{name} ready timeout:\n{log_path.read_text(errors='replace')[-1200:]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["qwen4", "qwen38"])
    ap.add_argument("--vram-gb", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=9, help="Amendment 7 A2 bands-2 rounds (default 9; 21 for second-look)")
    ap.add_argument("--reps-per-round", type=int, default=3, help="Amendment 7 A2 measurements per metric per round (default 3)")
    ap.add_argument("--include-b8", action="store_true", help="Include B=8 Enterprise + parallel opponents on <=16 GB cards (e.g. RTX 5070 12 GB)")
    args = ap.parse_args()

    out = pathlib.Path(f"/tmp/out/{args.stage}")
    out.mkdir(parents=True, exist_ok=True)
    install = json.loads(pathlib.Path("/tmp/out/wave2_install_log.json").read_text(encoding="utf-8"))
    opp = install.get("opponents", {})
    llama_bin = (opp.get("llama_cpp") or {}).get("bin", "")
    llama_dir = str(pathlib.Path(llama_bin).parent) if llama_bin else ""
    flyx_bin = (opp.get("flyx") or {}).get("bin", "")
    basalt_bin = (opp.get("basalt") or {}).get("bin", "")
    flare_bin = (opp.get("hyperflare") or {}).get("bin", "")
    cocoon_core = COCOON_CORE_BIN if pathlib.Path(COCOON_CORE_BIN).is_file() else COCOON_ENT_BIN
    cocoon_ent = COCOON_ENT_BIN if pathlib.Path(COCOON_ENT_BIN).is_file() else cocoon_core
    model_params = 35_000_000_000 if args.stage == "qwen4" else 27_000_000_000

    # 1. Weights & manifests (Amendment 4 B4 + Amendment 5 C1)
    if args.stage == "qwen4":
        nvfp4_dir = pathlib.Path("/tmp/models/qwen4-35b-a3b-nvfp4")
        download_hf_repo("RadixArk/Qwen4-35B-A3B-NVFP4", nvfp4_dir, (".safetensors", ".json", ".jinja", ".txt", ".model", "LICENSE"), "Apache-2.0", pathlib.Path("/tmp/out/manifest_qwen4_nvfp4.json"))
        for tf in ("tokenizer.json", "chat_template.jinja", "vocab.json", "merges.txt"):
            if not (nvfp4_dir / tf).is_file():
                try:
                    dl_file(f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/{tf}", nvfp4_dir / tf)
                except Exception:
                    pass
        df_dir = pathlib.Path("/tmp/models/qwen4-dflash2")
        download_hf_repo("RadixArk/Qwen4-35B-A3B-Dflash2", df_dir, (".safetensors", ".json", ".jinja", ".txt", "LICENSE"), "Apache-2.0", pathlib.Path("/tmp/out/manifest_qwen4_dflash2.json"))
        gguf_dir = pathlib.Path("/tmp/models/qwen4-35b-a3b-gguf")
        gguf_dir.mkdir(parents=True, exist_ok=True)
        for fn in (
            "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
            "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
            "MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf",
        ):
            dl_file(f"https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04/{fn}", gguf_dir / pathlib.Path(fn).name)
        gguf_main = str(gguf_dir / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
        gguf_draft = str(gguf_dir / "dflash-Qwen4-35B-A3B-Q4_K_M.gguf")
        include_b8 = args.include_b8 or (args.vram_gb > 16)
        batches = "1,8" if include_b8 else "1"
        max_b = "8" if include_b8 else "1"
        cocoon_env_base = {"COCOON_QWEN4_MTP": "0"}
        df_quant_lbl = "NVFP4-g16+DFlash2-nvfp4" if args.vram_gb <= 16 else "NVFP4-g16+DFlash2-fp8"
        # Amendment 7 H1/H2: B=1 cells use Core (--no-default-features); B=8 cells use Enterprise
        specs = [
            {
                "key": "cocoon_off", "engine": "cocoon", "mode": "off", "edition": "core", "cargo_features": [],
                "quant": "NVFP4-g16", "batches": "1", "weights_path": str(nvfp4_dir), "bin": cocoon_core,
                "cmd": [cocoon_core, "--model", str(nvfp4_dir), "--profile", "attested", "--max-seq", "4096", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
                "env": dict(cocoon_env_base),
            },
            {
                "key": "cocoon_best", "engine": "cocoon", "mode": "best", "edition": "core", "cargo_features": [],
                "quant": df_quant_lbl, "batches": "1", "weights_path": str(nvfp4_dir), "bin": cocoon_core,
                "cmd": [cocoon_core, "--model", str(nvfp4_dir), "--profile", "attested", "--max-seq", "4096", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
                "env": dict(cocoon_env_base, COCOON_DFLASH2_DIR=str(df_dir), COCOON_DFLASH2_GOVERNOR="1"),
            },
        ]
        if include_b8:
            specs.extend([
                {
                    "key": "cocoon_off_b8", "engine": "cocoon", "mode": "off", "edition": "enterprise", "cargo_features": ["enterprise"],
                    "quant": "NVFP4-g16", "batches": "8", "weights_path": str(nvfp4_dir), "bin": cocoon_ent,
                    "cmd": [cocoon_ent, "--model", str(nvfp4_dir), "--profile", "attested", "--max-batch", "8", "--max-seq", "4096", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
                    "env": dict(cocoon_env_base),
                },
                {
                    "key": "cocoon_best_b8", "engine": "cocoon", "mode": "best", "edition": "enterprise", "cargo_features": ["enterprise"],
                    "quant": df_quant_lbl, "batches": "8", "weights_path": str(nvfp4_dir), "bin": cocoon_ent,
                    "cmd": [cocoon_ent, "--model", str(nvfp4_dir), "--profile", "attested", "--max-batch", "8", "--max-seq", "4096", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
                    "env": dict(cocoon_env_base, COCOON_DFLASH2_DIR=str(df_dir), COCOON_DFLASH2_GOVERNOR="1"),
                },
            ])
        llama_ctx = ("20480" if args.vram_gb <= 12 else "32768") if include_b8 else "4096"
        if llama_bin:
            llama_env_off = {"LD_LIBRARY_PATH": f"{llama_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
            llama_env_best = dict(llama_env_off)
            if args.vram_gb <= 16:
                llama_env_best["GGML_CUDA_DISABLE_GRAPHS"] = "1"
            specs.extend([
                {
                    "key": "llama_cpp_off", "engine": "llama.cpp", "mode": "off", "edition": "shipped", "cargo_features": [],
                    "quant": "UD-Q4_K_M", "batches": batches, "weights_path": str(gguf_dir), "bin": llama_bin,
                    "version": (opp.get("llama_cpp") or {}).get("version", ""),
                    "cmd": [llama_bin, "-m", gguf_main, "--host", "127.0.0.1", "--port", str(PORT), "-c", llama_ctx, "-np", max_b, "--fit", "on", "--spec-type", "none", "--reasoning-budget", "0"],
                    "env": llama_env_off,
                },
                {
                    "key": "llama_cpp_best", "engine": "llama.cpp", "mode": "best", "edition": "shipped", "cargo_features": [],
                    "quant": "UD-Q4_K_M+DFlash2-Q4_K_M", "batches": batches, "weights_path": str(gguf_dir), "bin": llama_bin,
                    "version": (opp.get("llama_cpp") or {}).get("version", ""),
                    "fallback_cmd": [llama_bin, "-m", gguf_main, "--host", "127.0.0.1", "--port", str(PORT), "-c", "4096", "-np", "1", "--fit", "on", "--spec-type", "draft-dflash2", "--spec-draft-model", gguf_draft, "--spec-draft-n-max", "7", "--reasoning-budget", "0"],
                    "cmd": [llama_bin, "-m", gguf_main, "--host", "127.0.0.1", "--port", str(PORT), "-c", llama_ctx, "-np", max_b, "--fit", "on", "--spec-type", "draft-dflash2", "--spec-draft-model", gguf_draft, "--spec-draft-n-max", "7", "--reasoning-budget", "0"],
                    "env": llama_env_best,
                },
            ])
        if flyx_bin:
            flyx_sess = ["--sessions", "8"] if include_b8 else []
            specs.extend([
                {
                    "key": "flyx_off", "engine": "flyx", "mode": "off", "edition": "shipped", "cargo_features": [],
                    "quant": "UD-Q4_K_M", "batches": batches, "weights_path": str(gguf_dir), "bin": flyx_bin,
                    "version": (opp.get("flyx") or {}).get("version", ""),
                    "cmd": [flyx_bin, "serve", gguf_main, "--host", "127.0.0.1", "--port", str(PORT), "--ctx", "4096", *flyx_sess, "--no-monitor", "--no-browser", "--no-spec", "--no-lookup", "--no-think"],
                    "env": {},
                },
                {
                    "key": "flyx_best", "engine": "flyx", "mode": "best", "edition": "shipped", "cargo_features": [],
                    "quant": "UD-Q4_K_M+DFlash2-Q4_K_M", "batches": batches, "weights_path": str(gguf_dir), "bin": flyx_bin,
                    "version": (opp.get("flyx") or {}).get("version", ""),
                    "cmd": [flyx_bin, "serve", gguf_main, "--host", "127.0.0.1", "--port", str(PORT), "--ctx", "4096", *flyx_sess, "--no-monitor", "--no-browser", "--no-think", "--drafter", "dflash2", "--drafter-file", gguf_draft],
                    "env": {},
                },
            ])
        if basalt_bin:
            cu13_env = {"LD_LIBRARY_PATH": f"/tmp/opp/cu13lib:{os.environ.get('LD_LIBRARY_PATH', '')}"}
            bpy = "/tmp/opp/basalt-venv/bin/python"
            bh = run_sh(f"LD_LIBRARY_PATH=/tmp/opp/cu13lib:${{LD_LIBRARY_PATH:-}} {basalt_bin} serve --python {bpy} --help 2>&1 || true").stdout[:1200]
            (out / "basalt_help.txt").write_text(bh, encoding="utf-8")
            basalt_dir = pathlib.Path("/tmp/models/basalt")
            basalt_pack = basalt_dir / "Qwen4-35B-A3B-NVFP4.basalt"
            dl_file("https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/resolve/main/Qwen4-35B-A3B-NVFP4.basalt", basalt_pack)
            specs.extend([
                {
                    "key": "basalt_off", "engine": "basalt", "mode": "off", "edition": "shipped", "cargo_features": [],
                    "quant": "Basalt-NVFP4", "batches": batches, "weights_path": str(basalt_pack), "bin": basalt_bin,
                    "version": (opp.get("basalt") or {}).get("version", ""),
                    "cmd": [basalt_bin, "serve", "--python", bpy, "--model", str(basalt_pack), "--alias", "qwen4", "--host", "127.0.0.1", "--port", str(PORT), "--max-running", max_b, "--reasoning-effort", "none", "--health-loading", "503", "--max-context", "4096", "--spec", "0", "--suffix-draft", "0"],
                    "env": dict(cu13_env),
                },
                {
                    "key": "basalt_best", "engine": "basalt", "mode": "best", "edition": "shipped", "cargo_features": [],
                    "quant": "Basalt-NVFP4+DFlash2", "batches": batches, "weights_path": str(basalt_pack), "bin": basalt_bin,
                    "version": (opp.get("basalt") or {}).get("version", ""),
                    "cmd": [basalt_bin, "serve", "--python", bpy, "--model", str(basalt_pack), "--alias", "qwen4", "--host", "127.0.0.1", "--port", str(PORT), "--max-running", max_b, "--reasoning-effort", "none", "--health-loading", "503", "--max-context", "4096"],
                    "env": dict(cu13_env),
                },
            ])
    else:
        nvfp4_dir = pathlib.Path("/tmp/models/qwen38-27b-nvfp4")
        download_hf_repo("nvidia/Qwen3.8-27B-NVFP4", nvfp4_dir, (".safetensors", ".json", ".jinja", ".txt", ".model", "LICENSE"), "Apache-2.0", pathlib.Path("/tmp/out/manifest_qwen38_nvfp4.json"))
        for tf in ("tokenizer.json", "chat_template.jinja", "vocab.json", "merges.txt"):
            if not (nvfp4_dir / tf).is_file():
                try:
                    dl_file(f"https://huggingface.co/Qwen/Qwen3.8-27B/resolve/main/{tf}", nvfp4_dir / tf)
                except Exception:
                    pass
        gguf_dir = pathlib.Path("/tmp/models/qwen38-27b-gguf")
        gguf_dir.mkdir(parents=True, exist_ok=True)
        gguf_main = str(gguf_dir / "Qwen3.8-27B-UD-Q4_K_M.gguf")
        dl_file("https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-Q4_K_M.gguf", pathlib.Path(gguf_main))
        batches = "1,8"
        specs = [
            {
                "key": "cocoon_off", "engine": "cocoon", "mode": "off", "edition": "core", "cargo_features": [],
                "quant": "NVFP4-g16", "batches": "1", "weights_path": str(nvfp4_dir), "bin": cocoon_core,
                "cmd": [cocoon_core, "--model", str(nvfp4_dir), "--profile", "attested", "--max-seq", "4096", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
                "env": {},
            },
            {
                "key": "cocoon_off_b8", "engine": "cocoon", "mode": "off", "edition": "enterprise", "cargo_features": ["enterprise"],
                "quant": "NVFP4-g16", "batches": "8", "weights_path": str(nvfp4_dir), "bin": cocoon_ent,
                "cmd": [cocoon_ent, "--model", str(nvfp4_dir), "--profile", "attested", "--max-batch", "8", "--max-seq", "3072", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
                "env": {},
            },
        ]
        if llama_bin:
            specs.append({
                "key": "llama_cpp_off", "engine": "llama.cpp", "mode": "off", "edition": "shipped", "cargo_features": [],
                "quant": "UD-Q4_K_M", "batches": batches, "weights_path": str(gguf_main), "bin": llama_bin,
                "version": (opp.get("llama_cpp") or {}).get("version", ""),
                "cmd": [llama_bin, "-m", gguf_main, "--host", "127.0.0.1", "--port", str(PORT), "-c", "24576", "-np", "8", "--fit", "on", "--spec-type", "none", "--reasoning-budget", "0"],
                "env": {"LD_LIBRARY_PATH": f"{llama_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"},
            })
        if flyx_bin:
            specs.append({
                "key": "flyx_off", "engine": "flyx", "mode": "off", "edition": "shipped", "cargo_features": [],
                "quant": "UD-Q4_K_M", "batches": batches, "weights_path": str(gguf_main), "bin": flyx_bin,
                "version": (opp.get("flyx") or {}).get("version", ""),
                "cmd": [flyx_bin, "serve", gguf_main, "--host", "127.0.0.1", "--port", str(PORT), "--ctx", "4096", "--no-monitor", "--no-browser", "--no-spec", "--no-lookup", "--no-think"],
                "env": {},
            })
        if basalt_bin:
            cu13_env = {"LD_LIBRARY_PATH": f"/tmp/opp/cu13lib:{os.environ.get('LD_LIBRARY_PATH', '')}"}
            bpy = "/tmp/opp/basalt-venv/bin/python"
            basalt_dir = pathlib.Path("/tmp/models/basalt")
            bpack38 = basalt_dir / "Qwen3.8-27B-QUASAR-NVFP4.basalt"
            dl_file("https://huggingface.co/jesdga/Qwen3.8-27B-Basalt/resolve/main/Qwen3.8-27B-QUASAR-NVFP4.basalt", bpack38)
            specs.append({
                "key": "basalt_off", "engine": "basalt", "mode": "off", "edition": "shipped", "cargo_features": [],
                "quant": "Basalt-NVFP4", "batches": batches, "weights_path": str(bpack38), "bin": basalt_bin,
                "version": (opp.get("basalt") or {}).get("version", ""),
                "cmd": [basalt_bin, "serve", "--python", bpy, "--model", str(bpack38), "--alias", "qwen38", "--host", "127.0.0.1", "--port", str(PORT), "--max-running", "8", "--reasoning-effort", "none", "--health-loading", "503", "--max-context", "4096", "--spec", "0", "--suffix-draft", "0"],
                "env": dict(cu13_env),
            })

    # Record Amendment 5 D opponent probes (Hyperflare, NInfer, Strata, Magnitude, HyperQwen)
    attempts = {
        "Hyperflare": {"bin": flare_bin, "help": run_sh(f"{flare_bin} --help 2>&1 || true").stdout[:500] if flare_bin else "not_installed"},
        "HyperQwen": {"status": "not_run_container_instance", "reason": "Ships as Docker container; cannot nest inside Vast.ai container instance (Amendment 4 D5)."},
        "Strata": {"status": "requires_proprietary_strata_pack", "reason": "Requires pre-packed .strata + PLE-Q4 archive rather than standard HF/GGUF."},
        "Magnitude": {"status": "interactive_registry_only", "reason": "magnitude-cli has no headless local-path serve flag."},
        "NInfer": {"status": "source_build_only", "repo": "Neroued/ninfer@dc60e8e94c35", "reason": "No prebuilt release binary; logged for source build probe on sm_120."},
    }
    (out / "opponent_attempts.json").write_text(json.dumps(attempts, indent=2) + "\n", encoding="utf-8")

    # 2. Boot smoke, B1 per-engine records, D3 ref-start, C2 500-item zero-truncation quality, D4 dump
    active_specs = []
    boot_errors = {}
    engine_records: dict[str, dict] = {}
    c2_available = pathlib.Path(F5C_RUNNER).is_file() and pathlib.Path(C2_SUITE_GZ).is_file()
    for sp in specs:
        k = sp["key"]
        run_c2_for_key = k.endswith("_off") and not k.endswith("_b8")
        done_marker = (out / f"c2_quality_{k}.json") if (run_c2_for_key and c2_available) else (out / f"smoke_{k}.json")
        extra_ok = True
        if k == "cocoon_off":
            extra_ok = (out / "cocoon_health.json").is_file() and (out / "ref_start.json").is_file() and (out / ("dump_vram_default.json" if args.stage == "qwen4" else "dump_d4.json")).is_file()
        if done_marker.is_file() and extra_ok and (out / f"b1_{k}.json").is_file():
            engine_records[k] = json.loads((out / f"b1_{k}.json").read_text(encoding="utf-8"))
            active_specs.append(sp)
            print(f"[RESUME OK] {k} (cached {done_marker.name})", flush=True)
            continue
        boot_log = out / f"boot_{k}.log"
        try:
            proc, health, mid = start_server(k, sp["cmd"], sp["env"], boot_log)
        except Exception as e:
            if "fallback_cmd" in sp:
                sp["cmd"] = sp["fallback_cmd"]
                sp["batches"] = "1"
                boot_log = out / f"boot_{k}_fb.log"
                try:
                    proc, health, mid = start_server(k, sp["cmd"], sp["env"], boot_log)
                except Exception as e2:
                    boot_errors[k] = str(e2)[-600:]
                    print(f"[SKIP] {k}: {str(e2)[:160]}", flush=True)
                    continue
            else:
                boot_errors[k] = str(e)[-600:]
                print(f"[SKIP] {k}: {str(e)[:160]}", flush=True)
                continue
        sp["model_id"] = mid
        try:
            vram_used = run_sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | tr -d ' '").stdout.strip()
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
                "vram_used_mib_after_load": int(vram_used) if vram_used.isdigit() else None,
                "load_report": boot_log.read_text(encoding="utf-8", errors="replace")[-1600:],
                "gpu_util_pct": None,
            }
            (out / f"b1_{k}.json").write_text(json.dumps(b1_rec, indent=2) + "\n", encoding="utf-8")
            engine_records[k] = b1_rec

            if k == "cocoon_off":
                (out / "cocoon_health.json").write_text(json.dumps(health, indent=2) + "\n", encoding="utf-8")
                subprocess.run(["python3", RUNNER, "ref-probe", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--out", str(out / "ref_start.json")], check=True)
                subprocess.run(["python3", RUNNER, "dump-outputs", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--label", f"default_{args.vram_gb}gb", "--n-prompts", "40", "--max-tokens", "64", "--concurrency", "1", "--out", str(out / ("dump_vram_default.json" if args.stage == "qwen4" else "dump_d4.json"))], check=True)
            if run_c2_for_key and c2_available:
                # Amendment 7 C2: 500-item frozen F5c subset, max_tokens=2048, enable_thinking=False, zero truncations
                q_conc = "1" if (sp.get("edition") == "core" or args.vram_gb <= 16) else "4"
                subprocess.run([
                    "python3", F5C_RUNNER, "eval",
                    "--url", f"http://127.0.0.1:{PORT}",
                    "--model", mid,
                    "--engine-name", k,
                    "--tasks-jsonl", C2_SUITE_GZ,
                    "--max-tokens", "2048",
                    "--concurrency", q_conc,
                    "--resume",
                    "--out", str(out / f"c2_quality_{k}.json"),
                ], check=True)
            else:
                subprocess.run(["python3", RUNNER, "ref-probe", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--out", str(out / f"smoke_{k}.json")], check=True)
            active_specs.append(sp)
            print(f"[BOOT OK] {k} (edition={sp.get('edition')}, model_id={mid}, batches={sp['batches']}, vram={vram_used} MiB)", flush=True)
        except Exception as e:
            boot_errors[k] = f"runtime_err: {e}"
            print(f"[SKIP] {k} runtime err: {e}", flush=True)
        finally:
            stop_server(proc)

    # 3. Placement invariance for Qwen4 (>= 2,000 token positions across distinct VRAM budgets)
    cocoon_sp = next((s for s in active_specs if s["key"] == "cocoon_off"), None)
    if args.stage == "qwen4" and cocoon_sp:
        budget2 = "8500" if args.vram_gb <= 12 else ("10000" if args.vram_gb <= 16 else "14000")
        dump2 = out / f"dump_vram_{budget2}.json"
        if not dump2.is_file():
            env_p2 = dict(cocoon_sp["env"], COCOON_VRAM_BUDGET_MIB=budget2)
            proc, _, mid = start_server("cocoon_placement", cocoon_sp["cmd"], env_p2, out / f"boot_placement_{budget2}.log")
            try:
                subprocess.run(["python3", RUNNER, "dump-outputs", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--label", f"vram_{budget2}mib", "--n-prompts", "40", "--max-tokens", "64", "--concurrency", "1" if args.vram_gb <= 16 else "4", "--out", str(dump2)], check=True)
            finally:
                stop_server(proc)
        subprocess.run([
            "python3", RUNNER, "compare-dumps",
            "--a", str(out / "dump_vram_default.json"),
            "--b", str(dump2),
            "--axis", "placement",
            "--out", str(out / "placement_invariance.json"),
        ], check=True)

    # 3b. Non-empty-SHA Rashomon K1 vs K8 batch-invariance probe (enable_thinking=False)
    rash_path = out / "rashomon_k1_k8.json"
    if cocoon_sp and not rash_path.is_file():
        empty_sha = hashlib.sha256(b"").hexdigest()
        rash_cmd = [cocoon_ent, "--model", cocoon_sp["weights_path"], "--profile", "attested", "--max-batch", "8", "--max-seq", "4096", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"]
        proc, _, mid = start_server("cocoon_rashomon", rash_cmd, dict(cocoon_sp["env"]), out / "boot_rashomon.log")
        try:
            prompts = [
                f"Explain step {i} of building a deterministic GPU inference engine in two concise sentences."
                for i in range(8)
            ]
            def _ask(p_txt: str) -> tuple[str, str]:
                body = json.dumps({
                    "model": mid,
                    "messages": [{"role": "user", "content": p_txt}],
                    "max_tokens": 48,
                    "temperature": 0.0,
                    "seed": 42,
                    "chat_template_kwargs": {"enable_thinking": False},
                }).encode("utf-8")
                req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    jj = json.loads(resp.read().decode("utf-8"))
                msg = (jj.get("choices") or [{}])[0].get("message") or {}
                txt = (msg.get("content") or msg.get("reasoning_content") or "")
                return hashlib.sha256(txt.encode("utf-8")).hexdigest(), txt[:80]
            k1 = [_ask(p) for p in prompts]
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                k8 = list(ex.map(_ask, prompts))
            non_empty_ok = all(h != empty_sha for h, _ in k1) and all(h != empty_sha for h, _ in k8)
            mismatches = sum(1 for (h1, _), (h8, _) in zip(k1, k8) if h1 != h8)
            if not non_empty_ok:
                raise RuntimeError("Rashomon K1xK8 produced empty output SHA!")
            rash_rec = {
                "prompts": len(prompts),
                "max_tokens": 48,
                "enable_thinking": False,
                "mismatches": mismatches,
                "non_empty_verified": non_empty_ok,
                "k1_sha256": [h for h, _ in k1],
                "k8_sha256": [h for h, _ in k8],
                "sample_sha256_prefix": k1[0][0][:12],
            }
            rash_path.write_text(json.dumps(rash_rec, indent=2) + "\n", encoding="utf-8")
            print(f"[RASHOMON K1xK8] mismatches={mismatches}/{len(prompts)} non_empty={non_empty_ok} sample={k1[0][0][:12]}", flush=True)
        finally:
            stop_server(proc)

    # 4. Strictly alternating bands-2 rounds (Amendment 7 A2: 9 rounds x 3 reps/metric, order flips each round)
    for rnd in range(args.rounds):
        order_specs = list(reversed(active_specs)) if (rnd % 2 == 1) else list(active_specs)
        print(f"\n--- bands-2 Round {rnd+1}/{args.rounds} ({args.stage}, order={'reversed' if rnd % 2 == 1 else 'forward'}) ---", flush=True)
        for sp in order_specs:
            k = sp["key"]
            out_r = out / f"round_{rnd}_{k}.json"
            if out_r.is_file():
                print(f"[RESUME ROUND {rnd}] {k} cached", flush=True)
                continue
            proc, _, mid = start_server(k, sp["cmd"], sp["env"], out / f"round_{rnd}_{k}.log")
            try:
                subprocess.run([
                    "python3", RUNNER, "bench-round",
                    "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid,
                    "--engine", sp["engine"], "--mode", sp["mode"], "--round", str(rnd),
                    "--reps-per-round", str(args.reps_per_round),
                    "--batches", sp["batches"], "--out", str(out_r),
                ], check=True)
            finally:
                stop_server(proc)
        # Update B1 gpu_util_pct from completed rounds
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

    # 5. D3 end drift probe
    drift_info = {}
    if cocoon_sp:
        proc, _, mid = start_server("cocoon_ref_end", cocoon_sp["cmd"], cocoon_sp["env"], out / "boot_ref_end.log")
        try:
            subprocess.run(["python3", RUNNER, "ref-probe", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--out", str(out / "ref_end.json")], check=True)
        finally:
            stop_server(proc)
        rs = json.loads((out / "ref_start.json").read_text(encoding="utf-8"))["tpot_median_ms"]
        re = json.loads((out / "ref_end.json").read_text(encoding="utf-8"))["tpot_median_ms"]
        drift = abs(re - rs) / max(rs, 1e-9) * 100.0
        drift_info = {"start_tpot_ms": rs, "end_tpot_ms": re, "drift_pct": round(drift, 3), "pass_le_3pct": drift <= 3.0}
        print(f"[D3 DRIFT] start={rs:.3f}ms end={re:.3f}ms drift={drift:.3f}%", flush=True)

    summ_name = "stage1_summary.json" if args.stage == "qwen4" else "stage2_summary.json"
    (out / summ_name).write_text(json.dumps({
        "utc": utc_now(), "stage": args.stage, "vram_gb": args.vram_gb,
        "bands_schema": "cocoon-gates/bands-2", "rounds": args.rounds, "reps_per_round": args.reps_per_round,
        "active_engines": [s["key"] for s in active_specs],
        "engine_records": engine_records,
        "boot_errors": boot_errors, "opponent_attempts": attempts, "d3_drift_check": drift_info,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"[WAVE2 {args.stage.upper()} COMPLETE]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
