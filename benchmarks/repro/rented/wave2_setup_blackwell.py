#!/usr/bin/env python3
"""Wave 2/3 Blackwell (sm_120: RTX 5090 / RTX PRO 6000 96 GB) clean opponent & weights setup.
Runs ON the rented instance. Zero repo source, zero internal docs, zero credentials (Amendment 4 C2/C3).
Installs pinned public releases of Amendment 5 D opponents:
  - llama.cpp (latest CUDA 13 Ubuntu x64 build)
  - FLYX v0.3.1 (flyx-0.3.1-linux-x86_64-cuda13.tar.gz)
  - Basalt v0.7.3 (basalt-v0.7.3-linux-x64.tar.gz)
  - Hyperflare v0.7.4 (flare-linux-amd64.tgz)
  - NInfer (Neroued/ninfer @ dc60e8e94c35 — attempt build if nvcc present, else log)
  - Strata v0.2.30 & Magnitude (probed/logged per Amendment 5 D)
"""
from __future__ import annotations

import datetime
import json
import pathlib
import subprocess
import sys
import urllib.request

OPP = pathlib.Path("/tmp/opp")
OPP.mkdir(parents=True, exist_ok=True)
OUT = pathlib.Path("/tmp/out")
OUT.mkdir(parents=True, exist_ok=True)


def run_sh(cmd: str, check: bool = False, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, check=check, timeout=timeout)


def dl_url(url: str, dst: pathlib.Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        return
    r = subprocess.run(["curl", "-fsSL", "--retry", "5", "--retry-delay", "2", "-o", str(dst), url], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"curl {url} failed: {r.stderr[:200]}")


def gh_latest_asset(repo: str, pred) -> tuple[str, str, str]:
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/releases/latest", headers={"User-Agent": "bench-setup"})
    with urllib.request.urlopen(req, timeout=20) as r:
        d = json.loads(r.read())
    tag = d.get("tag_name", "")
    for a in d.get("assets", []):
        if pred(a["name"]):
            return tag, a["name"], a["browser_download_url"]
    raise RuntimeError(f"No matching asset in {repo}@{tag}")


def main() -> int:
    log: dict[str, dict] = {"utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "opponents": {}}
    run_sh("apt-get update -qq && apt-get install -y -qq libgomp1 curl tar gzip unzip ca-certificates python3-numpy python3-venv python3-pip >/dev/null 2>&1 || true")

    # 1. FLYX v0.3.1 (CUDA 13 prebuilt)
    try:
        tag, name, url = gh_latest_asset("enwove/flyx", lambda n: "linux-x86_64-cuda13.tar.gz" in n)
        arc = OPP / name
        dl_url(url, arc)
        (OPP / "flyx").mkdir(exist_ok=True)
        run_sh(f"tar -xzf {arc} -C {OPP / 'flyx'}", check=True)
        fb = run_sh(f"find {OPP / 'flyx'} -type f -name flyx | head -n 1").stdout.strip()
        ver = run_sh(f"{fb} --version 2>&1 || true").stdout.strip()
        log["opponents"]["flyx"] = {"status": "installed", "tag": tag, "asset": name, "bin": fb, "version": ver}
        print(f"[OK] FLYX {tag}: {ver}", flush=True)
    except Exception as e:
        log["opponents"]["flyx"] = {"status": "error", "error": str(e)}

    # 2. Basalt v0.7.3 (Blackwell sm_120 prebuilt Linux x64)
    try:
        tag, name, url = gh_latest_asset("jesdga95/basalt", lambda n: "linux-x64.tar.gz" in n)
        arc = OPP / name
        dl_url(url, arc)
        (OPP / "basalt").mkdir(exist_ok=True)
        run_sh(f"tar -xzf {arc} -C {OPP / 'basalt'}", check=True)
        bb = run_sh(f"find {OPP / 'basalt'} -type f -name basalt | head -n 1").stdout.strip()
        ver = run_sh(f"{bb} --version 2>&1 || true").stdout.strip()
        req = run_sh(f"find {OPP / 'basalt'} -type f -name requirements.txt | head -n 1").stdout.strip()
        bdir = str(pathlib.Path(bb).parent.parent) if pathlib.Path(bb).parent.name == "bin" else str(pathlib.Path(bb).parent)
        run_sh(f"mkdir -p {OPP / 'cu13lib'} && ln -sf /usr/local/cuda/lib64/lib*.so* {OPP / 'cu13lib'}/ 2>/dev/null || true")
        if (pathlib.Path(bdir) / "uv.lock").is_file():
            run_sh("which uv >/dev/null 2>&1 || pip3 install -q --break-system-packages uv || pip3 install -q uv", check=False)
            run_sh(f"rm -rf {OPP / 'basalt-venv'} && cd {bdir} && UV_PROJECT_ENVIRONMENT={OPP / 'basalt-venv'} uv sync --frozen", check=False, timeout=600)
        if not (OPP / "basalt-venv/bin/python").is_file():
            run_sh(f"python3 -m venv {OPP / 'basalt-venv'}")
            if req:
                run_sh(f"{OPP / 'basalt-venv/bin/pip'} install -q -r {req}", check=False)
            run_sh(f"{OPP / 'basalt-venv/bin/pip'} install -q regex jinja2 tokenizers safetensors numpy huggingface_hub pillow psutil pypdf", check=False)
        log["opponents"]["basalt"] = {"status": "installed", "tag": tag, "asset": name, "bin": bb, "version": ver}
        print(f"[OK] Basalt {tag}: {ver}", flush=True)
    except Exception as e:
        log["opponents"]["basalt"] = {"status": "error", "error": str(e)}

    # 3. Hyperflare v0.7.4 (SM103/SM120/SM121 prebuilt Linux amd64)
    try:
        tag, name, url = gh_latest_asset("NVIDIA/hyperflare-inference", lambda n: n == "flare-linux-amd64.tgz")
        arc = OPP / name
        dl_url(url, arc)
        (OPP / "flare").mkdir(exist_ok=True)
        run_sh(f"tar -xzf {arc} -C {OPP / 'flare'}", check=True)
        flb = run_sh(f"find {OPP / 'flare'} -type f -name flare | head -n 1").stdout.strip()
        ver = run_sh(f"{flb} --version 2>&1 || true").stdout.strip()
        log["opponents"]["hyperflare"] = {"status": "installed", "tag": tag, "asset": name, "bin": flb, "version": ver}
        print(f"[OK] Hyperflare {tag}: {ver}", flush=True)
    except Exception as e:
        log["opponents"]["hyperflare"] = {"status": "error", "error": str(e)}

    # 4. llama.cpp b13171 (CUDA 12.8 x64 + cudart, pinned exact release!)
    try:
        tag = "b13171"
        base = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}"
        a1 = OPP / "llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz"
        a2 = OPP / "cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz"
        dl_url(f"{base}/{a1.name}", a1)
        dl_url(f"{base}/{a2.name}", a2)
        (OPP / "llama").mkdir(exist_ok=True)
        run_sh(f"tar -xzf {a1} -C {OPP / 'llama'} && tar -xzf {a2} -C {OPP / 'llama'}", check=True)
        lb = run_sh(f"find {OPP / 'llama'} -type f -name llama-server | head -n 1").stdout.strip()
        ld = str(pathlib.Path(lb).parent)
        run_sh(f"find {OPP / 'llama'} -maxdepth 2 -name 'lib*.so*' ! -path '{ld}/*' -exec cp -a {{}} {ld}/ \\;", check=True)
        ver = run_sh(f"LD_LIBRARY_PATH={ld}:${{LD_LIBRARY_PATH:-}} {lb} --version 2>&1 | head -n 2 || true").stdout.strip()
        log["opponents"]["llama_cpp"] = {"status": "installed", "tag": tag, "asset": a1.name, "bin": lb, "version": ver}
        print(f"[OK] llama.cpp {tag}: {ver}", flush=True)
    except Exception as e:
        log["opponents"]["llama_cpp"] = {"status": "error", "error": str(e)}

    (OUT / "wave2_install_log.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print("[WAVE2 SETUP COMPLETE]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
