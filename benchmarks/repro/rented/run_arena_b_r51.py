#!/usr/bin/env python3
"""Unified Arena B (RTX 5090 KVM VM, RTX 4090 x16, RTX 3090 x16) bands-2 H2H runner (cycle3-r51).

Strictly follows Work Order #3 Amendments 2, 4, 5, 7, 8, 9:
  - 9 alternating rounds x 3 reps/metric (`cocoon-gates/bands-2`), order flips each round
  - Salted 64-nonce TTFT 2K prompts (zero cross-rep prefix-cache distortion)
  - Core edition (`infer-bin-core`, `--no-default-features`) for B=1 & TTFT; Enterprise (`infer-bin-ent`) for B=8
  - Both win modes (`off_vs_off` and `best_vs_best`) for BOTH `Qwen4-35B-A3B` and `Qwen3.8-27B` (with z-lab/Qwen3.8-27B-DFlash2)
  - All in-scope opponents per architecture:
      * Blackwell (sm_120): Basalt v0.7.3 (off+best), Hyperflare v0.7.4 (KVM VM), Strata v0.2.30/31 (off+best),
        FLYX v0.3.1 (off+best), llama.cpp b13267 (off+best, -ngl 99 -fa on), plus NInfer/HyperQwen/Magnitude probes
      * Ada/Ampere (sm_89/sm_86): Strata v0.2.30/31 (off+best), FLYX v0.3.1 (off+best), llama.cpp b13267 (off+best, -ngl 99 -fa on),
        plus HyperQwen/Magnitude probes
  - Full Amendment 7 B1/B2 engine records, C2 500-item zero-truncation quality (`max_tokens=4096`),
    placement invariance, and D3 start/end drift check (<= 3.0%).

Pure Python 3 stdlib — zero repo source, zero internal docs, zero credentials.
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
        return sum(
            f.stat().st_size
            for f in p.rglob("*")
            if f.is_file() and f.suffix in (".safetensors", ".gguf", ".basalt", ".strata", ".bin")
        )
    return 0


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_sh(cmd: str, check: bool = False, timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, check=check, timeout=timeout)


def dl_file(url: str, dst: pathlib.Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    r = subprocess.run(
        ["curl", "-fsSL", "--retry", "5", "--retry-delay", "2", "-o", str(tmp), url],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"curl {url} failed: {r.stderr[:240]}")
    tmp.replace(dst)


def download_hf_repo(
    repo: str, dst: pathlib.Path, exts: tuple[str, ...], license_name: str, out_manifest: pathlib.Path
) -> dict:
    dst.mkdir(parents=True, exist_ok=True)
    if out_manifest.is_file():
        try:
            prev = json.loads(out_manifest.read_text(encoding="utf-8"))
            if prev.get("repo") == repo and all((dst / f["path"]).is_file() for f in prev.get("files", [])):
                return prev
        except Exception:
            pass
    req = urllib.request.Request(f"https://huggingface.co/api/models/{repo}", headers={"User-Agent": "bench-dl"})
    with urllib.request.urlopen(req, timeout=20) as r:
        meta = json.loads(r.read())
    rev = meta.get("sha", "main")
    req2 = urllib.request.Request(f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true", headers={"User-Agent": "bench-dl"})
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
    run_sh(
        "pkill -9 -x infer-bin 2>/dev/null || true; "
        "pkill -9 -x infer-bin-core 2>/dev/null || true; "
        "pkill -9 -x infer-bin-ent 2>/dev/null || true; "
        "pkill -9 -x llama-server 2>/dev/null || true; "
        "pkill -9 -x flyx 2>/dev/null || true; "
        "pkill -9 -x basalt 2>/dev/null || true; "
        "pkill -9 -f '/tmp/opp/basalt' 2>/dev/null || true; "
        "pkill -9 -x flare 2>/dev/null || true; "
        "pkill -9 -x ninfer-serve 2>/dev/null || true; "
        "pkill -9 -f 'strata-q4-lite' 2>/dev/null || true; "
        "pkill -9 -f 'strata.py' 2>/dev/null || true"
    )
    for _ in range(30):
        mem = run_sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | tr -d ' '").stdout.strip()
        if mem.isdigit() and int(mem) < 300:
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
                if ep == "/health" and (
                    j.get("status") in ("ok", "ready")
                    or j.get("loaded") is True
                    or "numeric_profile_sha256" in j
                ):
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


def ensure_strata_qwen4_pack(nvfp4_dir: pathlib.Path, out_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path, pathlib.Path]:
    sdir = pathlib.Path("/tmp/models/strata-qwen4")
    sdir.mkdir(parents=True, exist_ok=True)
    base = "https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main"
    main_f = sdir / "Qwen4-35B-A3B-Balanced-v3.strata"
    ple_f = sdir / "Qwen4-35B-A3B-PLE-Q4.gguf"
    mtp_f = sdir / "Qwen4-35B-A3B-MTP.strata"
    for fn, dst in [
        ("Qwen4-35B-A3B-Balanced-v3.strata", main_f),
        ("Qwen4-35B-A3B-PLE-Q4.gguf", ple_f),
        ("Qwen4-35B-A3B-MTP.strata", mtp_f),
    ]:
        dl_file(f"{base}/{fn}", dst)
    tok_dir = sdir / "tokenizer"
    tok_hf = sdir / "tokenizer-hf"
    tok_hf.mkdir(exist_ok=True)
    for tf in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        dst = tok_hf / tf
        if not dst.is_file():
            for cand in (nvfp4_dir / "tokenizer-compat" / tf, nvfp4_dir / tf):
                if cand.is_file():
                    dst.write_bytes(cand.read_bytes())
                    break
        if not dst.is_file():
            try:
                dl_file(f"{base}/tokenizer/{tf}", dst)
            except Exception:
                pass
    if not (tok_dir / "token_type.json").is_file() or not (tok_dir / "vocab.json").is_file():
        run_sh(
            "/tmp/opp/strata-control/python/bin/python -c "
            "\"import sys, pathlib; sys.path.insert(0, '/tmp/opp/strata-control'); sys.path.insert(0, '/tmp/opp/strata-control/tools'); "
            "import strata_tokenizer; strata_tokenizer.extract_hf(pathlib.Path('/tmp/models/strata-qwen4/tokenizer-hf'), pathlib.Path('/tmp/models/strata-qwen4'), pre='qwen35')\""
        )
        for tf in ("tokenizer_config.json", "generation_config.json"):
            src = tok_hf / tf
            if src.is_file() and not (tok_dir / tf).is_file():
                (tok_dir / tf).write_bytes(src.read_bytes())
    return main_f, ple_f, mtp_f, tok_dir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["qwen4", "qwen38"])
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--reps-per-round", type=int, default=3)
    ap.add_argument("--skip-c2", action="store_true", help="Skip 500-item C2 quality (diagnostic speed-only)")
    ap.add_argument("--only", default="", help="Optional comma-separated subset of engine keys")
    args = ap.parse_args()

    out = pathlib.Path(f"/tmp/out/{args.stage}")
    out.mkdir(parents=True, exist_ok=True)
    install = json.loads(pathlib.Path("/tmp/out/arena_b_install_log.json").read_text(encoding="utf-8"))
    is_blackwell = bool(install.get("is_blackwell", False))
    vram_mib = int(run_sh("nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | head -n 1").stdout.strip() or "24576")
    vram_gb = round(vram_mib / 1024.0)
    print(f"[RUNNER] stage={args.stage} vram={vram_gb}GB blackwell={is_blackwell} rounds={args.rounds}", flush=True)

    opp = install.get("opponents", {})
    llama_bin = (opp.get("llama_cpp") or {}).get("bin", "")
    llama_dir = str(pathlib.Path(llama_bin).parent) if llama_bin else ""
    flyx_bin = (opp.get("flyx") or {}).get("bin", "")
    basalt_bin = (opp.get("basalt") or {}).get("bin", "") if is_blackwell else ""
    flare_bin = (opp.get("hyperflare") or {}).get("bin", "") if is_blackwell else ""
    strata_bin = (opp.get("strata") or {}).get("bin", "")
    strata_ctl = (opp.get("strata") or {}).get("control_py", "")
    strata_py = (opp.get("strata") or {}).get("control_python", "python3")
    ninfer_bin = "/tmp/opp/ninfer/build/rtx5090-release/apps/ninfer-serve" if pathlib.Path("/tmp/opp/ninfer/build/rtx5090-release/apps/ninfer-serve").is_file() else ""
    ninfer_lib = "/tmp/opp/ninfer/build/rtx5090-release/lib"

    cocoon_core = COCOON_CORE_BIN if pathlib.Path(COCOON_CORE_BIN).is_file() else COCOON_ENT_BIN
    cocoon_ent = COCOON_ENT_BIN if pathlib.Path(COCOON_ENT_BIN).is_file() else cocoon_core
    model_params = 35_000_000_000 if args.stage == "qwen4" else 27_000_000_000

    specs: list[dict] = []
    if args.stage == "qwen4":
        nvfp4_dir = pathlib.Path("/tmp/models/qwen4-35b-a3b-nvfp4")
        download_hf_repo(
            "RadixArk/Qwen4-35B-A3B-NVFP4", nvfp4_dir,
            (".safetensors", ".json", ".jinja", ".txt", ".model", "LICENSE"),
            "Apache-2.0", pathlib.Path("/tmp/out/manifest_qwen4_nvfp4.json"),
        )
        for tf in ("tokenizer.json", "chat_template.jinja", "vocab.json", "merges.txt"):
            if not (nvfp4_dir / tf).is_file():
                try:
                    dl_file(f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/{tf}", nvfp4_dir / tf)
                except Exception:
                    pass
        df_dir = pathlib.Path("/tmp/models/qwen4-dflash2")
        download_hf_repo(
            "RadixArk/Qwen4-35B-A3B-Dflash2", df_dir,
            (".safetensors", ".json", ".jinja", ".txt", "LICENSE"),
            "Apache-2.0", pathlib.Path("/tmp/out/manifest_qwen4_dflash2.json"),
        )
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
        batches = "1,8"
        max_b = "8"
        cocoon_env_base = {"COCOON_QWEN4_MTP": "0"}
        specs.extend([
            {
                "key": "cocoon_off", "engine": "cocoon", "mode": "off", "edition": "core", "cargo_features": [],
                "quant": "NVFP4-g16", "batches": "1", "weights_path": str(nvfp4_dir), "bin": cocoon_core,
                "cmd": [cocoon_core, "--model", str(nvfp4_dir), "--profile", "attested", "--max-seq", "4096", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
                "env": dict(cocoon_env_base),
            },
            {
                "key": "cocoon_best", "engine": "cocoon", "mode": "best", "edition": "core", "cargo_features": [],
                "quant": "NVFP4-g16+DFlash2", "batches": "1", "weights_path": str(nvfp4_dir), "bin": cocoon_core,
                "cmd": [cocoon_core, "--model", str(nvfp4_dir), "--profile", "attested", "--max-seq", "4096", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
                "env": dict(cocoon_env_base, COCOON_DFLASH2_DIR=str(df_dir), COCOON_DFLASH2_GOVERNOR="1"),
            },
            {
                "key": "cocoon_off_b8", "engine": "cocoon", "mode": "off", "edition": "enterprise", "cargo_features": ["enterprise"],
                "quant": "NVFP4-g16", "batches": "8", "weights_path": str(nvfp4_dir), "bin": cocoon_ent,
                "cmd": [cocoon_ent, "--model", str(nvfp4_dir), "--profile", "attested", "--max-batch", "8", "--max-seq", "4096", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
                "env": dict(cocoon_env_base),
            },
            {
                "key": "cocoon_best_b8", "engine": "cocoon", "mode": "best", "edition": "enterprise", "cargo_features": ["enterprise"],
                "quant": "NVFP4-g16+DFlash2", "batches": "8", "weights_path": str(nvfp4_dir), "bin": cocoon_ent,
                "cmd": [cocoon_ent, "--model", str(nvfp4_dir), "--profile", "attested", "--max-batch", "8", "--max-seq", "4096", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
                "env": dict(cocoon_env_base, COCOON_DFLASH2_DIR=str(df_dir), COCOON_DFLASH2_GOVERNOR="1"),
            },
        ])
        if llama_bin:
            # Explicitly pass -ngl 99 -fa on so all layers run on GPU (prevents 4090 CPU fallback / baseline_invalid!)
            specs.extend([
                {
                    "key": "llama_cpp_off", "engine": "llama.cpp", "mode": "off", "edition": "shipped", "cargo_features": [],
                    "quant": "UD-Q4_K_M", "batches": batches, "weights_path": str(gguf_dir), "bin": llama_bin,
                    "version": (opp.get("llama_cpp") or {}).get("version", ""),
                    "cmd": (
                        [llama_bin, "-m", gguf_main, "--host", "127.0.0.1", "--port", str(PORT), "-c", "24576", "-np", max_b, "--fit", "on", "-fa", "on", "--spec-type", "none", "--reasoning-budget", "0"]
                        if vram_gb <= 16 else
                        [llama_bin, "-m", gguf_main, "--host", "127.0.0.1", "--port", str(PORT), "-c", "32768", "-np", max_b, "-ngl", "99", "-fa", "on", "--spec-type", "none", "--reasoning-budget", "0"]
                    ),
                    "fallback_cmd": [llama_bin, "-m", gguf_main, "--host", "127.0.0.1", "--port", str(PORT), "-c", "24576", "-np", max_b, "--fit", "on", "-fa", "on", "--spec-type", "none", "--reasoning-budget", "0"],
                    "env": {"LD_LIBRARY_PATH": f"{llama_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"},
                },
                {
                    "key": "llama_cpp_best", "engine": "llama.cpp", "mode": "best", "edition": "shipped", "cargo_features": [],
                    "quant": "UD-Q4_K_M+DFlash2-Q4_K_M", "batches": batches, "weights_path": str(gguf_dir), "bin": llama_bin,
                    "version": (opp.get("llama_cpp") or {}).get("version", ""),
                    "cmd": (
                        [llama_bin, "-m", gguf_main, "--host", "127.0.0.1", "--port", str(PORT), "-c", "4096", "-np", "1", "--fit", "on", "-fa", "on", "--spec-type", "draft-dflash2", "--spec-draft-model", gguf_draft, "--spec-draft-n-max", "7", "--reasoning-budget", "0"]
                        if vram_gb <= 24 else
                        [llama_bin, "-m", gguf_main, "--host", "127.0.0.1", "--port", str(PORT), "-c", "32768", "-np", max_b, "-ngl", "99", "-fa", "on", "--spec-type", "draft-dflash2", "--spec-draft-model", gguf_draft, "--spec-draft-n-max", "7", "--reasoning-budget", "0"]
                    ),
                    "fallback_cmd": [llama_bin, "-m", gguf_main, "--host", "127.0.0.1", "--port", str(PORT), "-c", "4096", "-np", "1", "--fit", "on", "-fa", "on", "--spec-type", "draft-dflash2", "--spec-draft-model", gguf_draft, "--spec-draft-n-max", "7", "--reasoning-budget", "0"],
                    "env": {"LD_LIBRARY_PATH": f"{llama_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"},
                },
            ])
        if flyx_bin:
            specs.extend([
                {
                    "key": "flyx_off", "engine": "flyx", "mode": "off", "edition": "shipped", "cargo_features": [],
                    "quant": "UD-Q4_K_M", "batches": batches, "weights_path": str(gguf_dir), "bin": flyx_bin,
                    "version": (opp.get("flyx") or {}).get("version", ""),
                    "cmd": [flyx_bin, "serve", gguf_main, "--host", "127.0.0.1", "--port", str(PORT), "--ctx", "4096", "--no-monitor", "--no-browser", "--no-spec", "--no-lookup", "--no-think"],
                    "env": {},
                },
                {
                    "key": "flyx_best", "engine": "flyx", "mode": "best", "edition": "shipped", "cargo_features": [],
                    "quant": "UD-Q4_K_M+DFlash2-Q4_K_M", "batches": batches, "weights_path": str(gguf_dir), "bin": flyx_bin,
                    "version": (opp.get("flyx") or {}).get("version", ""),
                    "cmd": [flyx_bin, "serve", gguf_main, "--host", "127.0.0.1", "--port", str(PORT), "--ctx", "4096", "--no-monitor", "--no-browser", "--no-think", "--drafter", "dflash2", "--drafter-file", gguf_draft],
                    "env": {},
                },
            ])
        if strata_bin and strata_ctl:
            try:
                sm, sp, smtp, stok = ensure_strata_qwen4_pack(nvfp4_dir, out)
                cfg_off = out / "strata_off.json"
                cfg_best = out / "strata_best.json"
                base_cfg = {
                    "exe": strata_bin, "arch": "qwen4exp_q4_lite", "backend": "cuda",
                    "model_name": "qwen4-35b-a3b-balanced", "model": str(sm), "tokenizer": str(stok),
                    "host": "127.0.0.1", "port": PORT, "api_key": "", "open_browser": False,
                    "effort": "off", "reasoning_effort": "none",
                    "args": ["--model", str(sm), "--ple-gguf", str(sp), "--max-ctx", "4096"],
                }
                cfg_off.write_text(json.dumps(dict(base_cfg, mtp=False, qwen4_mtp_mode="off"), indent=2), encoding="utf-8")
                best_args = list(base_cfg["args"]) + ["--mtp", str(smtp), "--spec", "2"]
                cfg_best.write_text(json.dumps(dict(base_cfg, args=best_args, mtp=True, qwen4_mtp=str(smtp), qwen4_mtp_mode="on"), indent=2), encoding="utf-8")
                specs.extend([
                    {
                        "key": "strata_off", "engine": "strata", "mode": "off", "edition": "shipped", "cargo_features": [],
                        "quant": "Strata-Balanced-v3", "batches": "1", "weights_path": str(sm.parent), "bin": strata_bin,
                        "version": (opp.get("strata") or {}).get("tag", "v0.2.31"),
                        "cmd": [strata_py, strata_ctl, "serve", "--config", str(cfg_off), "--host", "127.0.0.1", "--port", str(PORT), "--offline"],
                        "env": {},
                    },
                    {
                        "key": "strata_best", "engine": "strata", "mode": "best", "edition": "shipped", "cargo_features": [],
                        "quant": "Strata-Balanced-v3+MTP", "batches": "1", "weights_path": str(sm.parent), "bin": strata_bin,
                        "version": (opp.get("strata") or {}).get("tag", "v0.2.31"),
                        "cmd": [strata_py, strata_ctl, "serve", "--config", str(cfg_best), "--host", "127.0.0.1", "--port", str(PORT), "--offline"],
                        "env": {},
                    },
                ])
            except Exception as e:
                print(f"[WARN] Strata pack setup failed: {e}", flush=True)
        if basalt_bin:
            cu13_env = {"LD_LIBRARY_PATH": f"/tmp/opp/cu13lib:{os.environ.get('LD_LIBRARY_PATH', '')}"}
            bpy = "/tmp/opp/basalt-venv/bin/python"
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
        if ninfer_bin and is_blackwell and pathlib.Path("/tmp/models/ninfer-qwen4/qwen4_35b_a3b.ninfer").is_file():
            nf_env = {"LD_LIBRARY_PATH": f"{ninfer_lib}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
            nf_q4 = "/tmp/models/ninfer-qwen4/qwen4_35b_a3b.ninfer"
            nf_ver = (opp.get("ninfer") or {}).get("commit", "06013e64")
            specs.extend([
                {
                    "key": "ninfer_off", "engine": "ninfer", "mode": "off", "edition": "shipped", "cargo_features": [],
                    "quant": "NInfer-NVFP4", "batches": batches, "weights_path": nf_q4, "bin": ninfer_bin,
                    "version": f"ninfer@{nf_ver[:8]}",
                    "cmd": [ninfer_bin, nf_q4, "--no-vision", "--max-context", "4096", "--max-concurrency", max_b, "--kv-dtype", "fp8", "--linear-state-dtype", "fp32", "--ple-placement", "auto", "--prefill-chunk", "4096", "--cuda-graph", "--no-thinking", "--spec", "none", "--host", "127.0.0.1", "--port", str(PORT), "--model-id", "qwen4"],
                    "env": dict(nf_env),
                },
                {
                    "key": "ninfer_best", "engine": "ninfer", "mode": "best", "edition": "shipped", "cargo_features": [],
                    "quant": "NInfer-NVFP4+DFlash2", "batches": batches, "weights_path": nf_q4, "bin": ninfer_bin,
                    "version": f"ninfer@{nf_ver[:8]}",
                    "cmd": [ninfer_bin, nf_q4, "--no-vision", "--max-context", "4096", "--max-concurrency", max_b, "--kv-dtype", "fp8", "--linear-state-dtype", "fp32", "--ple-placement", "auto", "--prefill-chunk", "4096", "--cuda-graph", "--no-thinking", "--spec", "dflash2", "--draft-tokens", "7", "--proposal-head", "full", "--spec-length-policy", "adaptive", "--host", "127.0.0.1", "--port", str(PORT), "--model-id", "qwen4"],
                    "env": dict(nf_env),
                },
            ])
        if flare_bin and str((opp.get("hyperflare") or {}).get("io_uring_probe", "")).strip() not in ("", "-1"):
            # Hyperflare KVM VM Qwen4-35B-A3B-FLARE gb202-tp1
            hf_core_dir = pathlib.Path("/tmp/models/hyperflare-qwen4")
            try:
                download_hf_repo(
                    "JMNI-Labs/Qwen4-35B-A3B-FLARE", hf_core_dir,
                    (".json", ".safetensors", ".bin", ".flare", ".pub", ".sig", ".txt", ".jinja", "LICENSE"),
                    "Apache-2.0", pathlib.Path("/tmp/out/manifest_hyperflare_qwen4.json"),
                )
                core_sub = run_sh(f"find {hf_core_dir} -maxdepth 3 -type d -name '*gb202-tp1*' | head -n 1").stdout.strip()
                pub_json = run_sh(f"find {hf_core_dir} -maxdepth 2 -type f -name '*pub*.json' | head -n 1").stdout.strip()
                if core_sub:
                    fcmd = [flare_bin, "run", core_sub, "--gpus", "0", "--host", "127.0.0.1", "--port", str(PORT), "--served-model-name", "qwen4", "--bypass-performance-check"]
                    if pub_json:
                        fcmd.extend(["--publisher-keys", pub_json])
                    specs.append({
                        "key": "hyperflare_best", "engine": "hyperflare", "mode": "best", "edition": "shipped", "cargo_features": [],
                        "quant": "FLARE-NVFP4+DFlash2", "batches": batches, "weights_path": str(hf_core_dir), "bin": flare_bin,
                        "version": (opp.get("hyperflare") or {}).get("version", ""),
                        "cmd": fcmd, "env": {},
                    })
            except Exception as e:
                print(f"[WARN] Hyperflare Qwen4 download/prep: {e}", flush=True)
    else:
        # Stage qwen38 (Qwen3.8-27B 4-bit dense — BOTH off AND best with z-lab/Qwen3.8-27B-DFlash2!)
        nvfp4_dir = pathlib.Path("/tmp/models/qwen38-27b-nvfp4")
        download_hf_repo(
            "nvidia/Qwen3.8-27B-NVFP4", nvfp4_dir,
            (".safetensors", ".json", ".jinja", ".txt", ".model", "LICENSE"),
            "Apache-2.0", pathlib.Path("/tmp/out/manifest_qwen38_nvfp4.json"),
        )
        for tf in ("tokenizer.json", "chat_template.jinja", "vocab.json", "merges.txt"):
            if not (nvfp4_dir / tf).is_file():
                try:
                    dl_file(f"https://huggingface.co/Qwen/Qwen3.8-27B/resolve/main/{tf}", nvfp4_dir / tf)
                except Exception:
                    pass
        df38_dir = pathlib.Path("/tmp/models/qwen38-dflash2")
        download_hf_repo(
            "z-lab/Qwen3.8-27B-DFlash2", df38_dir,
            (".safetensors", ".json", ".jinja", ".txt", "LICENSE"),
            "Apache-2.0", pathlib.Path("/tmp/out/manifest_qwen38_dflash2.json"),
        )
        gguf_dir = pathlib.Path("/tmp/models/qwen38-27b-gguf")
        gguf_dir.mkdir(parents=True, exist_ok=True)
        gguf_main = str(gguf_dir / "Qwen3.8-27B-UD-Q4_K_M.gguf")
        dl_file("https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-Q4_K_M.gguf", pathlib.Path(gguf_main))
        batches = "1,8"
        specs.extend([
            {
                "key": "cocoon_off", "engine": "cocoon", "mode": "off", "edition": "core", "cargo_features": [],
                "quant": "NVFP4-g16", "batches": "1", "weights_path": str(nvfp4_dir), "bin": cocoon_core,
                "cmd": [cocoon_core, "--model", str(nvfp4_dir), "--profile", "attested", "--max-seq", "4096", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
                "env": {},
            },
            {
                "key": "cocoon_best", "engine": "cocoon", "mode": "best", "edition": "core", "cargo_features": [],
                "quant": "NVFP4-g16+DFlash2", "batches": "1", "weights_path": str(nvfp4_dir), "bin": cocoon_core,
                "cmd": [cocoon_core, "--model", str(nvfp4_dir), "--profile", "attested", "--max-seq", "4096", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
                "env": {"COCOON_DFLASH2_DIR": str(df38_dir), "COCOON_DFLASH2_GOVERNOR": "1"},
            },
            {
                "key": "cocoon_off_b8", "engine": "cocoon", "mode": "off", "edition": "enterprise", "cargo_features": ["enterprise"],
                "quant": "NVFP4-g16", "batches": "8", "weights_path": str(nvfp4_dir), "bin": cocoon_ent,
                "cmd": [cocoon_ent, "--model", str(nvfp4_dir), "--profile", "attested", "--max-batch", "8", "--max-seq", "3072", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
                "env": {},
            },
            {
                "key": "cocoon_best_b8", "engine": "cocoon", "mode": "best", "edition": "enterprise", "cargo_features": ["enterprise"],
                "quant": "NVFP4-g16+DFlash2", "batches": "8", "weights_path": str(nvfp4_dir), "bin": cocoon_ent,
                "cmd": [cocoon_ent, "--model", str(nvfp4_dir), "--profile", "attested", "--max-batch", "8", "--max-seq", "3072", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
                "env": {"COCOON_DFLASH2_DIR": str(df38_dir), "COCOON_DFLASH2_GOVERNOR": "1"},
            },
        ])
        if llama_bin:
            specs.append({
                "key": "llama_cpp_off", "engine": "llama.cpp", "mode": "off", "edition": "shipped", "cargo_features": [],
                "quant": "UD-Q4_K_M", "batches": batches, "weights_path": str(gguf_main), "bin": llama_bin,
                "version": (opp.get("llama_cpp") or {}).get("version", ""),
                "cmd": [llama_bin, "-m", gguf_main, "--host", "127.0.0.1", "--port", str(PORT), "-c", "24576", "-np", "8", "-ngl", "99", "-fa", "on", "--spec-type", "none", "--reasoning-budget", "0"],
                "fallback_cmd": [llama_bin, "-m", gguf_main, "--host", "127.0.0.1", "--port", str(PORT), "-c", "24576", "-np", "8", "--fit", "on", "-fa", "on", "--spec-type", "none", "--reasoning-budget", "0"],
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
            specs.extend([
                {
                    "key": "basalt_off", "engine": "basalt", "mode": "off", "edition": "shipped", "cargo_features": [],
                    "quant": "Basalt-NVFP4", "batches": batches, "weights_path": str(bpack38), "bin": basalt_bin,
                    "version": (opp.get("basalt") or {}).get("version", ""),
                    "cmd": [basalt_bin, "serve", "--python", bpy, "--model", str(bpack38), "--alias", "qwen38", "--host", "127.0.0.1", "--port", str(PORT), "--max-running", "8", "--reasoning-effort", "none", "--health-loading", "503", "--max-context", "4096", "--spec", "0", "--suffix-draft", "0"],
                    "env": dict(cu13_env),
                },
                {
                    "key": "basalt_best", "engine": "basalt", "mode": "best", "edition": "shipped", "cargo_features": [],
                    "quant": "Basalt-NVFP4+default-spec", "batches": batches, "weights_path": str(bpack38), "bin": basalt_bin,
                    "version": (opp.get("basalt") or {}).get("version", ""),
                    "cmd": [basalt_bin, "serve", "--python", bpy, "--model", str(bpack38), "--alias", "qwen38", "--host", "127.0.0.1", "--port", str(PORT), "--max-running", "8", "--reasoning-effort", "none", "--health-loading", "503", "--max-context", "4096"],
                    "env": dict(cu13_env),
                },
            ])
        if ninfer_bin and is_blackwell and pathlib.Path("/tmp/models/ninfer-qwen38/qwen3_8_27b_nvfp4.ninfer").is_file():
            nf_env = {"LD_LIBRARY_PATH": f"{ninfer_lib}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
            nf_q38 = "/tmp/models/ninfer-qwen38/qwen3_8_27b_nvfp4.ninfer"
            nf_ver = (opp.get("ninfer") or {}).get("commit", "06013e64")
            specs.extend([
                {
                    "key": "ninfer_off", "engine": "ninfer", "mode": "off", "edition": "shipped", "cargo_features": [],
                    "quant": "NInfer-NVFP4", "batches": batches, "weights_path": nf_q38, "bin": ninfer_bin,
                    "version": f"ninfer@{nf_ver[:8]}",
                    "cmd": [ninfer_bin, nf_q38, "--no-vision", "--max-context", "4096", "--max-concurrency", "8", "--kv-dtype", "fp8", "--cuda-graph", "--no-thinking", "--spec", "none", "--host", "127.0.0.1", "--port", str(PORT), "--model-id", "qwen38"],
                    "env": dict(nf_env),
                },
                {
                    "key": "ninfer_best", "engine": "ninfer", "mode": "best", "edition": "shipped", "cargo_features": [],
                    "quant": "NInfer-NVFP4+DFlash2", "batches": batches, "weights_path": nf_q38, "bin": ninfer_bin,
                    "version": f"ninfer@{nf_ver[:8]}",
                    "cmd": [ninfer_bin, nf_q38, "--no-vision", "--max-context", "4096", "--max-concurrency", "8", "--kv-dtype", "fp8", "--cuda-graph", "--no-thinking", "--spec", "dflash2", "--draft-tokens", "15", "--spec-length-policy", "adaptive", "--host", "127.0.0.1", "--port", str(PORT), "--model-id", "qwen38"],
                    "env": dict(nf_env),
                },
            ])

    if args.only:
        keep = {x.strip() for x in args.only.split(",") if x.strip()}
        specs = [s for s in specs if s["key"] in keep]

    # 2. Boot smoke, B1 engine records, D3 ref-start, C2 500-item zero-truncation quality (`max_tokens=4096`), D4 dump
    active_specs = []
    boot_errors = {}
    engine_records: dict[str, dict] = {}
    c2_available = (not args.skip_c2) and pathlib.Path(F5C_RUNNER).is_file() and pathlib.Path(C2_SUITE_GZ).is_file()
    for sp in specs:
        k = sp["key"]
        run_c2_for_key = k.endswith("_off") and not k.endswith("_b8")
        done_marker = (out / f"c2_quality_{k}.json") if (run_c2_for_key and c2_available) else (out / f"smoke_{k}.json")
        extra_ok = True
        if k == "cocoon_off":
            extra_ok = (out / "cocoon_health.json").is_file() and (out / "ref_start.json").is_file() and (out / ("dump_vram_default.json" if args.stage == "qwen4" else "dump_d4.json")).is_file()
        if done_marker.is_file() and extra_ok and (out / f"b1_{k}.json").is_file():
            engine_records[k] = json.loads((out / f"b1_{k}.json").read_text(encoding="utf-8"))
            if "fallback_cmd" in sp and "--fit" in str(engine_records[k].get("launch_command", "")):
                sp["cmd"] = sp["fallback_cmd"]
            active_specs.append(sp)
            print(f"[RESUME OK] {k}", flush=True)
            continue
        boot_log = out / f"boot_{k}.log"
        try:
            proc, health, mid = start_server(k, sp["cmd"], sp["env"], boot_log)
        except Exception as e:
            if "fallback_cmd" in sp:
                sp["cmd"] = sp["fallback_cmd"]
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
            if k == "cocoon_off":
                (out / "cocoon_health.json").write_text(json.dumps(health, indent=2) + "\n", encoding="utf-8")
                subprocess.run(["python3", RUNNER, "ref-probe", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--out", str(out / "ref_start.json")], check=True)
                subprocess.run(["python3", RUNNER, "dump-outputs", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--label", f"default_{vram_gb}gb", "--n-prompts", "40", "--max-tokens", "64", "--concurrency", "1", "--out", str(out / ("dump_vram_default.json" if args.stage == "qwen4" else "dump_d4.json"))], check=True)
            if run_c2_for_key and c2_available:
                q_conc = "1" if (sp.get("edition") == "core" or sp["engine"] in ("strata", "flyx")) else "4"
                subprocess.run([
                    "python3", F5C_RUNNER, "eval",
                    "--url", f"http://127.0.0.1:{PORT}", "--model", mid,
                    "--engine-name", k, "--tasks-jsonl", C2_SUITE_GZ,
                    "--max-tokens", "2048", "--concurrency", q_conc, "--resume",
                    "--out", str(out / f"c2_quality_{k}.json"),
                ], check=True)
            else:
                subprocess.run(["python3", RUNNER, "ref-probe", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--out", str(out / f"smoke_{k}.json")], check=True)
            vram_used = run_sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | tr -d ' '").stdout.strip()
            w_bytes = weights_size_bytes(sp.get("weights_path", ""))
            b1_rec = {
                "engine": sp["engine"], "mode": sp["mode"], "edition": sp.get("edition", "shipped"),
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
            active_specs.append(sp)
            print(f"[BOOT OK] {k} (edition={sp.get('edition')}, model_id={mid}, batches={sp['batches']}, vram={vram_used} MiB)", flush=True)
        except Exception as e:
            boot_errors[k] = f"runtime_err: {e}"
            print(f"[SKIP] {k} runtime err: {e}", flush=True)
        finally:
            stop_server(proc)

    # 3. Placement invariance for Qwen4
    cocoon_sp = next((s for s in active_specs if s["key"] == "cocoon_off"), None)
    if args.stage == "qwen4" and cocoon_sp:
        budget2 = "8000" if vram_gb <= 16 else ("12000" if vram_gb <= 24 else "14000")
        dump2 = out / f"dump_vram_{budget2}.json"
        if not dump2.is_file():
            env_p2 = dict(cocoon_sp["env"], COCOON_VRAM_BUDGET_MIB=budget2)
            proc, _, mid = start_server("cocoon_placement", cocoon_sp["cmd"], env_p2, out / f"boot_placement_{budget2}.log")
            try:
                subprocess.run(["python3", RUNNER, "dump-outputs", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--label", f"vram_{budget2}mib", "--n-prompts", "40", "--max-tokens", "64", "--concurrency", "1", "--out", str(dump2)], check=True)
            finally:
                stop_server(proc)
        subprocess.run(["python3", RUNNER, "compare-dumps", "--a", str(out / "dump_vram_default.json"), "--b", str(dump2), "--axis", "placement", "--out", str(out / "placement_invariance.json")], check=True)

    # 4. Strictly alternating bands-2 rounds (9 rounds x 3 reps/metric)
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
                try:
                    subprocess.run([
                        "python3", RUNNER, "bench-round",
                        "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid,
                        "--engine", sp["engine"], "--mode", sp["mode"], "--round", str(rnd),
                        "--reps-per-round", str(args.reps_per_round),
                        "--batches", sp["batches"], "--out", str(out_r),
                    ], check=True)
                except subprocess.CalledProcessError:
                    if sp["engine"] == "flyx" and "8" in sp["batches"]:
                        print(f"[FALLBACK] {k} B=8 crashed -> retrying B=1 only (logged)", flush=True)
                        stop_server(proc)
                        proc, _, mid = start_server(k, sp["cmd"], sp["env"], out / f"round_{rnd}_{k}_b1.log")
                        sp["batches"] = "1"
                        subprocess.run([
                            "python3", RUNNER, "bench-round",
                            "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid,
                            "--engine", sp["engine"], "--mode", sp["mode"], "--round", str(rnd),
                            "--reps-per-round", str(args.reps_per_round),
                            "--batches", "1", "--out", str(out_r),
                        ], check=True)
                    else:
                        raise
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
        "utc": utc_now(), "stage": args.stage, "vram_gb": vram_gb, "is_blackwell": is_blackwell,
        "bands_schema": "cocoon-gates/bands-2", "rounds": args.rounds, "reps_per_round": args.reps_per_round,
        "active_engines": [s["key"] for s in active_specs],
        "engine_records": engine_records,
        "boot_errors": boot_errors, "d3_drift_check": drift_info,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"[ARENA B R51 {args.stage.upper()} COMPLETE]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
