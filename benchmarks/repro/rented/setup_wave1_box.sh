#!/usr/bin/env bash
set -euo pipefail
mkdir -p /tmp/work /tmp/opp /tmp/models /tmp/out

echo "=== [1/5] Verify stripped binary SHA-256 ==="
chmod +x /tmp/work/infer-bin
SHA=$(sha256sum /tmp/work/infer-bin | awk '{print $1}')
echo "infer-bin sha256=${SHA}"
if [ "$SHA" != "ab0a723a722935210982382516251ba3892b68116f6d18a612cb590d8a7ce76a" ]; then
  echo "ABORT: binary SHA mismatch"
  exit 1
fi

echo "=== [2/5] Install minimal stock OS utilities ==="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq curl python3 ca-certificates tar zstd pciutils >/dev/null

echo "=== [3/5] Collect D2 machine record ==="
python3 /tmp/work/runner.py machine-record --meta-json /tmp/work/meta.json --out /tmp/out/d2_machine_record.json
cat /tmp/out/d2_machine_record.json | head -n 45

echo "=== [4/5] Install public Linux CUDA opponents (pinned releases) ==="
{
  echo "UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"

  echo "--- llama.cpp b13171 (CUDA 12.8 x64) ---"
  mkdir -p /tmp/opp/llama
  curl -fsSL -o /tmp/opp/llama.tar.gz "https://github.com/ggml-org/llama.cpp/releases/download/b13171/llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz"
  curl -fsSL -o /tmp/opp/cudart.tar.gz "https://github.com/ggml-org/llama.cpp/releases/download/b13171/cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz"
  sha256sum /tmp/opp/llama.tar.gz /tmp/opp/cudart.tar.gz
  tar -xzf /tmp/opp/llama.tar.gz -C /tmp/opp/llama
  tar -xzf /tmp/opp/cudart.tar.gz -C /tmp/opp/llama
  rm -f /tmp/opp/llama.tar.gz /tmp/opp/cudart.tar.gz
  LLAMA_BIN=$(find /tmp/opp/llama -name llama-server -type f | head -n 1)
  LLAMA_DIR=$(dirname "$LLAMA_BIN")
  echo "LLAMA_BIN=$LLAMA_BIN"
  LD_LIBRARY_PATH="$LLAMA_DIR:${LD_LIBRARY_PATH:-}" "$LLAMA_BIN" --version 2>&1 || true

  echo "--- FLYX v0.3.1 (CUDA 13 x64) ---"
  mkdir -p /tmp/opp/flyx
  curl -fsSL -o /tmp/opp/flyx.tar.gz "https://github.com/enwove/flyx/releases/download/v0.3.1/flyx-0.3.1-linux-x86_64-cuda13.tar.gz"
  sha256sum /tmp/opp/flyx.tar.gz
  tar -xzf /tmp/opp/flyx.tar.gz -C /tmp/opp/flyx
  rm -f /tmp/opp/flyx.tar.gz
  FLYX_BIN=$(find /tmp/opp/flyx -maxdepth 3 -type f -name 'flyx' | head -n 1)
  echo "FLYX_BIN=${FLYX_BIN:-NONE}"
  if [ -n "${FLYX_BIN:-}" ]; then chmod +x "$FLYX_BIN"; "$FLYX_BIN" --version 2>&1 || "$FLYX_BIN" serve --help 2>&1 | head -n 25 || true; fi

  echo "--- Strata v0.2.30 (strata-q4-lite-0.1.79 CUDA 12 x64) ---"
  mkdir -p /tmp/opp/strata
  curl -fsSL -o /tmp/opp/strata.tar.gz "https://github.com/Niko1221/Strata/releases/download/v0.2.30/strata-q4-lite-0.1.79-linux-x86_64-cuda-cuda12.tar.gz"
  sha256sum /tmp/opp/strata.tar.gz
  tar -xzf /tmp/opp/strata.tar.gz -C /tmp/opp/strata
  rm -f /tmp/opp/strata.tar.gz
  ls -la /tmp/opp/strata
  STRATA_BIN=$(find /tmp/opp/strata -type f -executable | head -n 1 || true)
  echo "STRATA_BIN=${STRATA_BIN:-NONE}"
  if [ -n "${STRATA_BIN:-}" ]; then "$STRATA_BIN" --help 2>&1 | head -n 25 || true; fi

  echo "--- Magnitude @magnitudedev/cli@0.3.28 (linux x64) ---"
  mkdir -p /tmp/opp/magnitude
  curl -fsSL -o /tmp/opp/magnitude.tar.gz "https://github.com/magnitudedev/magnitude/releases/download/%40magnitudedev/cli%400.3.28/magnitude-cli-linux-x64-gnu.tar.gz"
  sha256sum /tmp/opp/magnitude.tar.gz
  tar -xzf /tmp/opp/magnitude.tar.gz -C /tmp/opp/magnitude
  rm -f /tmp/opp/magnitude.tar.gz
  ls -la /tmp/opp/magnitude
  MAG_BIN=$(find /tmp/opp/magnitude -type f -executable | head -n 1 || true)
  echo "MAG_BIN=${MAG_BIN:-NONE}"
  if [ -n "${MAG_BIN:-}" ]; then "$MAG_BIN" --help 2>&1 | head -n 25 || true; fi

  echo "--- HyperQwen (syv-ai/HyperQwen @ 055c7de4de54) check ---"
  if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    echo "DOCKER_AVAILABLE=true"
  else
    echo "DOCKER_AVAILABLE=false (container instance: cannot run ghcr.io/syv-ai/hyperqwen Docker image natively inside container per Amendment 4 D5)"
  fi
} > /tmp/out/opponents_install.log 2>&1
cat /tmp/out/opponents_install.log

echo "=== [5/5] Download Stage 1 public Qwen4-35B-A3B 4-bit checkpoints (pinned revisions) ==="
python3 - <<'PY'
import concurrent.futures, json, pathlib, subprocess, time, urllib.request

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

def dl_repo_safetensors(repo: str, rev: str, out_dir: pathlib.Path):
    t0 = time.time()
    req = urllib.request.Request(f"https://huggingface.co/api/models/{repo}/tree/{rev}", headers={"User-Agent": "bench-dl"})
    with urllib.request.urlopen(req, timeout=20) as r:
        items = json.loads(r.read())
    jobs = []
    for it in items:
        if it.get("type") != "file":
            continue
        p = it["path"]
        if p.endswith((".safetensors", ".json", ".jinja", ".txt", ".tiktoken", "LICENSE")):
            url = f"https://huggingface.co/{repo}/resolve/{rev}/{p}"
            jobs.append((url, out_dir / p))
    print(f"[DL] {repo}@{rev[:12]}: {len(jobs)} files...", flush=True)
    tot = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for name, sz in ex.map(lambda j: dl_file(j[0], j[1]), jobs):
            tot += sz
    dt = max(time.time() - t0, 1e-3)
    print(f"[DL DONE] {repo}: {tot/1e9:.2f} GB in {dt:.1f}s ({tot/1e6/dt:.1f} MB/s)", flush=True)

dl_repo_safetensors("RadixArk/Qwen4-35B-A3B-NVFP4", "b5e5f103d041", pathlib.Path("/tmp/models/qwen4-35b-a3b-nvfp4"))

# Download Unsloth Qwen4-35B-A3B UD-Q4_K_M GGUF (2 shards) for llama.cpp / FLYX / Strata
gguf_dir = pathlib.Path("/tmp/models/qwen4-35b-a3b-gguf")
rev_g = "3260a77d6f04"
g_files = [
    "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
    "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
]
t0 = time.time()
tot = 0
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
    futs = [ex.submit(dl_file, f"https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/{rev_g}/{p}", gguf_dir / pathlib.Path(p).name) for p in g_files]
    for fut in futs:
        name, sz = fut.result()
        tot += sz
dt = max(time.time() - t0, 1e-3)
print(f"[DL DONE] unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_M: {tot/1e9:.2f} GB in {dt:.1f}s ({tot/1e6/dt:.1f} MB/s)", flush=True)
PY

python3 /tmp/work/runner.py weights-manifest --path /tmp/models/qwen4-35b-a3b-nvfp4 \
  --repo RadixArk/Qwen4-35B-A3B-NVFP4 --revision b5e5f103d041 --license apache-2.0 \
  --out /tmp/out/manifest_qwen4_nvfp4.json
python3 /tmp/work/runner.py weights-manifest --path /tmp/models/qwen4-35b-a3b-gguf \
  --repo unsloth/Qwen4-35B-A3B-GGUF --revision 3260a77d6f04 --license apache-2.0 \
  --out /tmp/out/manifest_qwen4_gguf.json

echo "WAVE1_SETUP_DONE"
