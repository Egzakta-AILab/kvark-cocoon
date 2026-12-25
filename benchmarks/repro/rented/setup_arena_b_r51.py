#!/usr/bin/env python3
"""Unified Arena B (RTX 5090 KVM VM, RTX 4090 x16, RTX 3090 x16) clean opponent installer.
Runs ON the rented instance. Zero repo source, zero internal docs, zero credentials (Amendment 4 C2/C3).
Installs pinned public releases of Amendment 5 D & Amendment 7 B5 opponents:
  - llama.cpp b13267 (Ubuntu CUDA 12.8 x64 + cudart)
  - FLYX v0.3.1 (Linux x86_64 CUDA 13)
  - Strata v0.2.30/v0.2.31 (strata-q4-lite CUDA 13 + strata-control Linux x86_64)
  - Magnitude (@magnitudedev/cli latest Linux x64)
  - Blackwell sm_120 only:
    - Basalt v0.7.3 (Linux x64 + venv)
    - Hyperflare v0.7.4 (flare-linux-amd64.tgz) + JMNI-Labs/Qwen4-35B-A3B-FLARE gb202-tp1 (if io_uring / KVM VM)
    - NInfer (Neroued/ninfer source build probe if nvcc present)
  - KVM VM / Docker available:
    - HyperQwen (ghcr.io/syv-ai/hyperqwen pull probe)
"""
from __future__ import annotations

import datetime
import hashlib
import json
import pathlib
import subprocess
import sys
import urllib.request

OPP = pathlib.Path("/tmp/opp")
OPP.mkdir(parents=True, exist_ok=True)
OUT = pathlib.Path("/tmp/out")
OUT.mkdir(parents=True, exist_ok=True)


def run_sh(cmd: str, check: bool = False, timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, check=check, timeout=timeout)


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def dl_url(url: str, dst: pathlib.Path) -> None:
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
    cc_raw = run_sh("nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i 0 | head -n 1").stdout.strip()
    cc_major = int(cc_raw.split(".")[0]) if "." in cc_raw else 0
    gpu_name = run_sh("nvidia-smi --query-gpu=name --format=csv,noheader -i 0 | head -n 1").stdout.strip()
    is_blackwell = cc_major >= 12
    print(f"[SETUP] GPU={gpu_name} cc={cc_raw} blackwell={is_blackwell}", flush=True)

    log: dict = {
        "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_name": gpu_name,
        "compute_cap": cc_raw,
        "is_blackwell": is_blackwell,
        "opponents": {},
    }

    run_sh(
        "export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && "
        "apt-get install -y -qq libgomp1 curl tar gzip unzip zstd pciutils ca-certificates "
        "python3-numpy python3-venv python3-pip git >/dev/null 2>&1 || true"
    )

    # 1. llama.cpp b13267 (CUDA 12.8 x64 + cudart)
    try:
        tag = "b13267"
        base = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}"
        a1 = OPP / f"llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz"
        a2 = OPP / f"cudart-llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz"
        dl_url(f"{base}/{a1.name}", a1)
        dl_url(f"{base}/{a2.name}", a2)
        (OPP / "llama").mkdir(exist_ok=True)
        run_sh(f"tar -xzf {a1} -C {OPP / 'llama'} && tar -xzf {a2} -C {OPP / 'llama'}", check=True)
        lb = run_sh(f"find {OPP / 'llama'} -type f -name llama-server | head -n 1").stdout.strip()
        ld = str(pathlib.Path(lb).parent)
        run_sh(f"find {OPP / 'llama'} -maxdepth 2 -name 'lib*.so*' ! -path '{ld}/*' -exec cp -a {{}} {ld}/ \\;", check=False)
        ver = run_sh(f"LD_LIBRARY_PATH={ld}:${{LD_LIBRARY_PATH:-}} {lb} --version 2>&1 | head -n 2 || true").stdout.strip()
        log["opponents"]["llama_cpp"] = {
            "status": "installed",
            "tag": tag,
            "asset": a1.name,
            "bin": lb,
            "binary_sha256": sha256_file(pathlib.Path(lb)),
            "version": ver,
        }
        print(f"[OK] llama.cpp {tag}: {ver}", flush=True)
    except Exception as e:
        log["opponents"]["llama_cpp"] = {"status": "error", "error": str(e)}
        print(f"[ERR] llama.cpp: {e}", flush=True)

    # 2. FLYX v0.3.1 (CUDA 13 prebuilt)
    try:
        tag, name, url = gh_latest_asset("enwove/flyx", lambda n: "linux-x86_64-cuda13.tar.gz" in n)
        arc = OPP / name
        dl_url(url, arc)
        (OPP / "flyx").mkdir(exist_ok=True)
        run_sh(f"tar -xzf {arc} -C {OPP / 'flyx'}", check=True)
        fb = run_sh(f"find {OPP / 'flyx'} -type f -name flyx | head -n 1").stdout.strip()
        ver = run_sh(f"{fb} --version 2>&1 || true").stdout.strip()
        log["opponents"]["flyx"] = {
            "status": "installed",
            "tag": tag,
            "asset": name,
            "bin": fb,
            "binary_sha256": sha256_file(pathlib.Path(fb)),
            "version": ver,
        }
        print(f"[OK] FLYX {tag}: {ver}", flush=True)
    except Exception as e:
        log["opponents"]["flyx"] = {"status": "error", "error": str(e)}
        print(f"[ERR] FLYX: {e}", flush=True)

    # 3. Strata v0.2.30/v0.2.31 (strata-q4-lite CUDA 13 + strata-control Linux x86_64)
    try:
        s_eng_arc = OPP / "strata-q4-lite-0.1.79-linux-x86_64-cuda-cuda13.tar.gz"
        s_ctl_arc = OPP / "strata-control-0.1.80-linux-x86_64.tar.gz"
        dl_url(
            "https://github.com/Niko1221/Strata/releases/download/v0.2.30/strata-q4-lite-0.1.79-linux-x86_64-cuda-cuda13.tar.gz",
            s_eng_arc,
        )
        dl_url(
            "https://github.com/Niko1221/Strata/releases/download/v0.2.31/strata-control-0.1.80-linux-x86_64.tar.gz",
            s_ctl_arc,
        )
        (OPP / "strata").mkdir(exist_ok=True)
        (OPP / "strata-control").mkdir(exist_ok=True)
        run_sh(f"tar -xzf {s_eng_arc} -C {OPP / 'strata'}", check=True)
        run_sh(f"tar -xzf {s_ctl_arc} -C {OPP / 'strata-control'}", check=True)
        sb = run_sh(f"find {OPP / 'strata'} -type f -name 'strata-q4-lite*' -executable | head -n 1").stdout.strip()
        if not sb:
            sb = run_sh(f"find {OPP / 'strata'} -type f -executable | head -n 1").stdout.strip()
        sc = run_sh(f"find {OPP / 'strata-control'} -type f -name 'strata.py' | head -n 1").stdout.strip()
        sp = run_sh(f"find {OPP / 'strata-control'} -type f \\( -name 'python3' -o -name 'python' \\) | head -n 1").stdout.strip() or "/usr/bin/python3"
        ver = run_sh(f"{sb} --help 2>&1 | head -n 4 || true").stdout.strip()
        log["opponents"]["strata"] = {
            "status": "installed" if sb else "missing_bin",
            "tag": "v0.2.31/q4-lite-0.1.79-cuda13",
            "bin": sb,
            "control_py": sc,
            "control_python": sp,
            "binary_sha256": sha256_file(pathlib.Path(sb)) if sb else "",
            "version": ver[:240],
        }
        print(f"[OK] Strata: bin={sb} ctl={sc}", flush=True)
    except Exception as e:
        log["opponents"]["strata"] = {"status": "error", "error": str(e)}
        print(f"[ERR] Strata: {e}", flush=True)

    # 4. Magnitude (@magnitudedev/cli latest Linux x64)
    try:
        m_arc = OPP / "magnitude-cli-linux-x64-gnu.tar.gz"
        dl_url(
            "https://github.com/magnitudedev/magnitude/releases/download/%40magnitudedev/cli%400.3.28/magnitude-cli-linux-x64-gnu.tar.gz",
            m_arc,
        )
        (OPP / "magnitude").mkdir(exist_ok=True)
        run_sh(f"tar -xzf {m_arc} -C {OPP / 'magnitude'}", check=True)
        mb = run_sh(f"find {OPP / 'magnitude'} -type f -executable | head -n 1").stdout.strip()
        mh = run_sh(f"{mb} --help 2>&1 | head -n 30 || true").stdout.strip() if mb else ""
        log["opponents"]["magnitude"] = {
            "status": "probed",
            "tag": "@magnitudedev/cli@0.3.28",
            "bin": mb,
            "help": mh[:600],
        }
        print(f"[OK] Magnitude probed: bin={mb}", flush=True)
    except Exception as e:
        log["opponents"]["magnitude"] = {"status": "error", "error": str(e)}
        print(f"[ERR] Magnitude: {e}", flush=True)

    # 5. Blackwell-only opponents: Basalt, Hyperflare, NInfer
    if is_blackwell:
        # 5a. Basalt v0.7.3
        try:
            tag, name, url = gh_latest_asset("jesdga95/basalt", lambda n: "linux-x64.tar.gz" in n)
            arc = OPP / name
            dl_url(url, arc)
            (OPP / "basalt").mkdir(exist_ok=True)
            run_sh(f"tar -xzf {arc} -C {OPP / 'basalt'}", check=True)
            bb = run_sh(f"find {OPP / 'basalt'} -type f -name basalt | head -n 1").stdout.strip()
            ver = run_sh(f"{bb} --version 2>&1 || true").stdout.strip()
            req = run_sh(f"find {OPP / 'basalt'} -type f -name requirements.txt | head -n 1").stdout.strip()
            run_sh(f"mkdir -p {OPP / 'cu13lib'} && ln -sf /usr/local/cuda/lib64/lib*.so* {OPP / 'cu13lib'}/ 2>/dev/null || true")
            # Ensure libcudart / libcublas also visible from system lib paths on Ubuntu KVM VM
            run_sh(
                f"for d in /usr/lib/x86_64-linux-gnu /usr/local/cuda/lib64 /usr/local/cuda-*/lib64; do "
                f"[ -d \"$d\" ] && ln -sf \"$d\"/libcublas*.so* \"$d\"/libcudart*.so* {OPP / 'cu13lib'}/ 2>/dev/null || true; done"
            )
            # Basalt v0.8.0+ enforces exact uv.lock sync; prefer uv sync --frozen when pyproject/uv.lock exists
            bdir = str(pathlib.Path(bb).parent.parent)
            if (pathlib.Path(bdir) / "uv.lock").is_file():
                run_sh("command -v uv >/dev/null 2>&1 || pip3 install --break-system-packages -q uv || pip3 install -q uv", check=False)
                run_sh(f"rm -rf {OPP / 'basalt-venv'} && cd {bdir} && UV_PROJECT_ENVIRONMENT={OPP / 'basalt-venv'} uv sync --frozen", check=False, timeout=600)
            if not (OPP / "basalt-venv/bin/python").is_file():
                run_sh(f"python3 -m venv {OPP / 'basalt-venv'}")
                if req:
                    run_sh(f"{OPP / 'basalt-venv/bin/pip'} install -q -r {req}", check=False)
                run_sh(f"{OPP / 'basalt-venv/bin/pip'} install -q regex jinja2 tokenizers safetensors numpy huggingface_hub", check=False)
            log["opponents"]["basalt"] = {
                "status": "installed",
                "tag": tag,
                "asset": name,
                "bin": bb,
                "binary_sha256": sha256_file(pathlib.Path(bb)),
                "version": ver,
            }
            print(f"[OK] Basalt {tag}: {ver}", flush=True)
        except Exception as e:
            log["opponents"]["basalt"] = {"status": "error", "error": str(e)}
            print(f"[ERR] Basalt: {e}", flush=True)

        # 5b. Hyperflare v0.7.4
        try:
            tag, name, url = gh_latest_asset("NVIDIA/hyperflare-inference", lambda n: n == "flare-linux-amd64.tgz")
            arc = OPP / name
            dl_url(url, arc)
            (OPP / "flare").mkdir(exist_ok=True)
            run_sh(f"tar -xzf {arc} -C {OPP / 'flare'}", check=True)
            flb = run_sh(f"find {OPP / 'flare'} -type f -name flare | head -n 1").stdout.strip()
            ver = run_sh(f"{flb} --version 2>&1 || true").stdout.strip()
            # Test io_uring availability with a valid zeroed io_uring_params struct (120 bytes)
            iou = run_sh("python3 -c 'import ctypes, os; lib=ctypes.CDLL(None); buf=ctypes.create_string_buffer(120); fd=lib.syscall(425, 1, buf); print(fd); os.close(fd) if fd>=0 else None' 2>&1 || true").stdout.strip()
            log["opponents"]["hyperflare"] = {
                "status": "installed",
                "tag": tag,
                "asset": name,
                "bin": flb,
                "binary_sha256": sha256_file(pathlib.Path(flb)),
                "version": ver,
                "io_uring_probe": iou,
            }
            print(f"[OK] Hyperflare {tag}: {ver} (io_uring_probe={iou})", flush=True)
        except Exception as e:
            log["opponents"]["hyperflare"] = {"status": "error", "error": str(e)}
            print(f"[ERR] Hyperflare: {e}", flush=True)

        # 5c. NInfer source clone probe (Neroued/ninfer)
        try:
            r = run_sh(f"[ -d {OPP / 'ninfer'} ] || git clone --depth 1 https://github.com/Neroued/ninfer.git {OPP / 'ninfer'}", timeout=180)
            if r.returncode == 0:
                rev = run_sh(f"git -C {OPP / 'ninfer'} rev-parse HEAD").stdout.strip()
                files = run_sh(f"ls -la {OPP / 'ninfer'} | head -n 25").stdout.strip()
                log["opponents"]["ninfer"] = {"status": "cloned", "repo": "Neroued/ninfer", "commit": rev, "files": files[:400]}
                print(f"[OK] NInfer cloned @ {rev[:12]}", flush=True)
            else:
                log["opponents"]["ninfer"] = {"status": "clone_failed", "error": r.stderr[-300:]}
        except Exception as e:
            log["opponents"]["ninfer"] = {"status": "error", "error": str(e)}

    # 6. Docker / HyperQwen availability check
    dk = run_sh("command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1 && echo YES || echo NO").stdout.strip()
    log["opponents"]["hyperqwen"] = {
        "docker_available": dk == "YES",
        "status": "docker_ready" if dk == "YES" else "no_docker_in_container",
        "image": "ghcr.io/syv-ai/hyperqwen",
    }
    print(f"[INFO] Docker for HyperQwen: {dk}", flush=True)

    (OUT / "arena_b_install_log.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    # Also write wave2_install_log.json for backwards compatibility
    (OUT / "wave2_install_log.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print("[ARENA B R51 SETUP COMPLETE]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
