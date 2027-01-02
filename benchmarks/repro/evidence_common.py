#!/usr/bin/env python3
"""Shared Schema v3 provenance helpers for Cycle 3+ evidence scripts (Work Order #3 + Amendment 1).

Provides:
- Per-file SHA-256 weights manifest with size+mtime cache (Amendment 1, Item B4).
- GPU hardware provenance including PCIe gen/width, current vs default power limit,
  power_limited flag, x1_link flag, and scoreboard_eligible derivation (Items A3 & B5).
- Active GPU compute process list capture (Item A2).
- Strictly unsigned evidence assembly (Rule R2: evidence_signature always omitted/empty).
"""
import hashlib
import json
import os
import pathlib
import subprocess
import tempfile
from datetime import datetime, timezone

CACHE_DIR = pathlib.Path(os.environ.get("COCOON_MANIFEST_CACHE", str(pathlib.Path(tempfile.gettempdir()) / "cocoon_weight_manifests")))


def sha256_file(path: pathlib.Path, chunk_size: int = 4 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def compute_weights_manifest(model_dir: str | pathlib.Path) -> dict:
    """Return deterministic per-file SHA-256 manifest + combined manifest digest (Amendment 1 B4).

    Caches per-file hashes by (abs_path, size_bytes, mtime_ns) to avoid re-hashing 35-70 GB
    across multiple scripts on the same host while invalidating immediately on any file change.
    """
    root = pathlib.Path(model_dir).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Model path does not exist: {root}")

    if root.is_file():
        files = [root]
        base = root.parent
    else:
        weight_exts = {".safetensors", ".gguf", ".bin", ".pt", ".json", ".txt", ".model", ".tiktoken", ".cmap"}
        files = sorted(
            p for p in root.rglob("*")
            if p.is_file()
            and ".git" not in p.parts
            and (p.suffix.lower() in weight_exts or p.name.endswith(".index.json"))
        )
        base = root

    cache_key = hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:16]
    cache_path = CACHE_DIR / f"manifest_{cache_key}.json"
    cached_by_rel: dict[str, dict] = {}
    if cache_path.is_file():
        try:
            old = json.loads(cache_path.read_text(encoding="utf-8"))
            for entry in old.get("files", []):
                cached_by_rel[entry["rel_path"]] = entry
        except Exception:
            cached_by_rel = {}

    entries = []
    dirty_cache = False
    for fp in files:
        st = fp.stat()
        rel = fp.relative_to(base).as_posix()
        prev = cached_by_rel.get(rel)
        if prev and prev.get("size_bytes") == st.st_size and prev.get("mtime_ns") == st.st_mtime_ns and prev.get("sha256"):
            digest = prev["sha256"]
        else:
            digest = sha256_file(fp)
            dirty_cache = True
        entries.append({
            "rel_path": rel,
            "size_bytes": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "sha256": digest,
        })

    canonical_files = [
        {"rel_path": e["rel_path"], "size_bytes": e["size_bytes"], "sha256": e["sha256"]}
        for e in entries
    ]
    manifest_sha256 = hashlib.sha256(
        json.dumps(canonical_files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    if dirty_cache or not cache_path.is_file():
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps({"root": str(root), "files": entries, "weights_manifest_sha256": manifest_sha256}, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    return {
        "model_path": str(root),
        "file_count": len(canonical_files),
        "total_bytes": sum(e["size_bytes"] for e in canonical_files),
        "weights_manifest_sha256": manifest_sha256,
        "files": canonical_files,
    }


def _parse_float(s: str) -> float | None:
    s = s.strip().replace("W", "").strip()
    if not s or s.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_int(s: str) -> int | None:
    s = s.strip()
    if not s or s.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]"):
        return None
    try:
        return int(s)
    except ValueError:
        return None


def derive_gpu_family(gpu_model: str, compute_cap: str | None = None) -> str:
    """Map exact CUDA compute capability or GPU model name to canonical SM family (`sm_86`/`sm_89`/`sm_90`/`sm_120`/`sm_121`)."""
    cc = (compute_cap or "").strip()
    cc_map = {
        "8.0": "sm_80",
        "8.6": "sm_86",
        "8.9": "sm_89",
        "9.0": "sm_90",
        "12.0": "sm_120",
        "12.1": "sm_121",
    }
    if cc in cc_map:
        return cc_map[cc]
    s = (gpu_model or "").lower()
    if any(k in s for k in ("gb10", "dgx spark", "dgx_spark")):
        return "sm_121"
    if any(k in s for k in ("5090", "5080", "5070", "5060", "pro 6000", "pro6000", "blackwell")):
        return "sm_120"
    if any(k in s for k in ("h200", "h100", "gh200", "hopper")):
        return "sm_90"
    if any(k in s for k in ("4090", "4080", "4070", "4060", "6000 ada", "6000_ada", "l40", "ada")):
        return "sm_89"
    if any(k in s for k in ("3090", "3080", "3070", "3060", "a40", "a10", "rtx a6000")):
        return "sm_86"
    if "a100" in s:
        return "sm_80"
    return "unknown"


def query_gpu_provenance(gpu_index: str | int = 0, is_unified_spark: bool = False) -> dict:
    """Query exact GPU model, compute capability, GPU family, driver, PCIe gen/width, power limit vs default, and compute apps."""
    p = subprocess.run(
        [
            "nvidia-smi", "-i", str(gpu_index),
            "--query-gpu=name,driver_version,pcie.link.gen.current,pcie.link.gen.max,"
            "pcie.link.width.current,pcie.link.width.max,power.limit,power.default_limit,memory.used,compute_cap",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True, text=True, check=False,
    )
    parts = [x.strip() for x in p.stdout.strip().split(",")] if p.stdout.strip() else []
    gpu_model = parts[0] if len(parts) > 0 else "unknown"
    driver = parts[1] if len(parts) > 1 else "unknown"
    pcie_gen = _parse_int(parts[2]) if len(parts) > 2 else None
    pcie_gen_max = _parse_int(parts[3]) if len(parts) > 3 else None
    pcie_width = _parse_int(parts[4]) if len(parts) > 4 else None
    pcie_width_max = _parse_int(parts[5]) if len(parts) > 5 else None
    power_limit = _parse_float(parts[6]) if len(parts) > 6 else None
    default_power = _parse_float(parts[7]) if len(parts) > 7 else None
    compute_cap = parts[9] if len(parts) > 9 and parts[9].upper() not in ("N/A", "[N/A]", "[NOT SUPPORTED]") else None
    gpu_family = "sm_121" if is_unified_spark else derive_gpu_family(gpu_model, compute_cap)

    # Windows WDDM often reports [N/A] for --query-gpu=power.limit while `nvidia-smi -q -d POWER` has Current Power Limit
    if power_limit is None or default_power is None:
        qp = subprocess.run(
            ["nvidia-smi", "-i", str(gpu_index), "-q", "-d", "POWER"],
            capture_output=True, text=True, check=False,
        )
        for line in qp.stdout.splitlines():
            if power_limit is None and "Current Power Limit" in line and ":" in line:
                v = _parse_float(line.split(":", 1)[1])
                if v is not None:
                    power_limit = v
            elif default_power is None and "Default Power Limit" in line and ":" in line:
                v = _parse_float(line.split(":", 1)[1])
                if v is not None:
                    default_power = v

    apps_p = subprocess.run(
        ["nvidia-smi", "-i", str(gpu_index), "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    compute_apps = [l.strip() for l in apps_p.stdout.strip().splitlines() if l.strip()]

    all_p = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    other_gpu_processes = "; ".join(l.strip() for l in all_p.stdout.strip().splitlines() if l.strip())

    # Amendment 1 B5: below default power limit -> power_limited & not scoreboard-eligible
    power_limited = bool(
        power_limit is not None and default_power is not None and (power_limit + 0.5) < default_power
    )
    # Amendment 1 A3: x1 PCIe link (on discrete GPUs, not unified GB10 SoC) -> x1-link & not scoreboard-eligible
    is_gb10 = is_unified_spark or ("GB10" in gpu_model.upper())
    x1_link = bool((not is_gb10) and pcie_width is not None and pcie_width <= 1)

    labels = []
    if x1_link:
        labels.append("x1-link")
    if power_limited:
        labels.append("power_limited")
    if compute_apps:
        labels.append("shared_gpu_non_exclusive")

    return {
        "gpu_model": gpu_model,
        "compute_capability": compute_cap,
        "gpu_family": gpu_family,
        "driver_version": driver,
        "gpu_pcie_link_gen": pcie_gen,
        "gpu_pcie_link_gen_max": pcie_gen_max,
        "gpu_pcie_link_width": pcie_width if pcie_width is not None else 0,
        "gpu_pcie_link_width_max": pcie_width_max,
        "gpu_power_limit_w": power_limit,
        "gpu_default_power_limit_w": default_power,
        "power_limited": power_limited,
        "x1_link": x1_link,
        "gpu_compute_apps_before": compute_apps,
        "other_gpu_processes": other_gpu_processes,
        "eligibility_labels": labels,
        "scoreboard_eligible": (not power_limited) and (not x1_link) and (len(compute_apps) == 0),
        "utc_timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
