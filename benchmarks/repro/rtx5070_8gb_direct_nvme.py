#!/usr/bin/env python3
"""
Kvark Cocoon Pillar 2 — Honest 8 GB VRAM + True Direct NVMe Benchmark
=====================================================================
Measures Qwen4-35B-A3B-NVFP4 on an 8 GB VRAM GPU across:
  1. Full Tier-1 Pinned RAM + OS-buffered PLE
  2. Full Tier-1 Pinned RAM + True Direct NVMe PLE (O_DIRECT / FILE_FLAG_NO_BUFFERING)
  3. 16 GB Laptop Envelope (--ram-slots 4500) + True Direct NVMe (O_DIRECT / FILE_FLAG_NO_BUFFERING)
  4. Zero-RAM Pure NVMe (--ram-slots 0) + True Direct NVMe (O_DIRECT / FILE_FLAG_NO_BUFFERING)

No OS page-cache illusion: modes 2-4 set COCOON_NVME_DIRECT=1 so BOTH MoE experts
and PLE N-gram shards open with FILE_FLAG_NO_BUFFERING (Windows) / O_DIRECT (Linux).
"""

import argparse
import hashlib
import http.client
import json
import os
import pathlib
import re
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evidence_common as ec


PROMPT = "Explain how Mixture-of-Experts language models achieve fast inference on limited VRAM in four concise bullet points."


def run_case(bin_path: str, model_dir: str, cmap_path: str | None, label: str, ram_slots: int, direct_io: bool, max_tokens: int) -> dict:
    env = os.environ.copy()
    env.pop("COCOON_QWEN4_MTP", None)
    env["COCOON_NVME_DIRECT"] = "1" if direct_io else "0"
    cmd = [
        bin_path,
        "--model", model_dir,
        "--profile", "attested",
        "--ram-slots", str(ram_slots),
        "--max-seq", "2048",
        "--max-tokens", str(max_tokens),
        "--prompt", PROMPT,
    ]
    if cmap_path and os.path.exists(cmap_path):
        cmd.extend(["--load-cartridge", cmap_path])

    print(f"\n=== [{label}] ram_slots={ram_slots} direct_io={direct_io} ===", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    wall_s = time.perf_counter() - t0
    combined = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        print(combined[-1500:], flush=True)
        return {"label": label, "ok": False, "returncode": proc.returncode}

    # Parse boot & decode metrics from cocoon-serve output
    vram_m = re.search(r"VRAM:\s+([0-9.]+)\s+GiB", combined)
    t0_slots_m = re.search(r"Tier-0 VRAM LFU-LRU:\s+(\d+)\s+slots", combined)
    t1_slots_m = re.search(r"Tier-1 RAM:\s+(\d+)\s+slots", combined)
    t2_slots_m = re.search(r"Tier-2 NVMe:\s+(\d+)\s+cold", combined)
    nvme_tag_m = re.search(r"nvme=([A-Za-z0-9_/-]+)", combined)
    ple_tag_m = re.search(r"PLE:\s+([A-Za-z0-9_/-]+)", combined)
    cli_base = re.search(
        r"\[CLI\]\s+prompt=(\d+)\s+tok\s+\(([0-9.]+)\s+ms,\s+([0-9.]+)\s+tok/s\)\s+\|\s+gen=(\d+)\s+tok\s+\(([0-9.]+)\s+ms,\s+([0-9.]+)\s+tok/s\)\s+\|\s+PCIe=([0-9.]+)\s+MiB",
        combined,
    )
    tier3_m = re.search(
        r"VRAM=([0-9.]+)%\s+RAM=([0-9.]+)%\s+NVMe=([0-9.]+)%\s+\((\d+)/(\d+)/(\d+)\)",
        combined,
    )
    lru_m = re.search(r"LRU hit=([0-9.]+)%", combined)

    res = {
        "label": label,
        "ok": True,
        "ram_slots": ram_slots,
        "direct_io": direct_io,
        "nvme_io_mode": nvme_tag_m.group(1) if nvme_tag_m else "unknown",
        "ple_mode": ple_tag_m.group(1) if ple_tag_m else "unknown",
        "vram_gib": float(vram_m.group(1)) if vram_m else 0.0,
        "tier0_vram_slots": int(t0_slots_m.group(1)) if t0_slots_m else 0,
        "tier1_ram_slots": int(t1_slots_m.group(1)) if t1_slots_m else 0,
        "tier2_nvme_cold_experts": int(t2_slots_m.group(1)) if t2_slots_m else 0,
        "prompt_tokens": int(cli_base.group(1)) if cli_base else 0,
        "prefill_ms": float(cli_base.group(2)) if cli_base else 0.0,
        "prefill_tok_s": float(cli_base.group(3)) if cli_base else 0.0,
        "gen_tokens": int(cli_base.group(4)) if cli_base else 0,
        "decode_ms": float(cli_base.group(5)) if cli_base else 0.0,
        "decode_tok_s": float(cli_base.group(6)) if cli_base else 0.0,
        "pcie_mib": float(cli_base.group(7)) if cli_base else 0.0,
        "vram_hit_pct": float(tier3_m.group(1)) if tier3_m else (float(lru_m.group(1)) if lru_m else 0.0),
        "ram_hit_pct": float(tier3_m.group(2)) if tier3_m else (round(100.0 - float(lru_m.group(1)), 1) if lru_m else 0.0),
        "nvme_miss_pct": float(tier3_m.group(3)) if tier3_m else 0.0,
        "vram_hits": int(tier3_m.group(4)) if tier3_m else 0,
        "ram_hits": int(tier3_m.group(5)) if tier3_m else 0,
        "nvme_misses": int(tier3_m.group(6)) if tier3_m else 0,
        "wall_s": round(wall_s, 2),
    }
    for line in combined.splitlines():
        if any(k in line for k in ("Booted Qwen4", "[CLI]", "cocoon-cartridge")):
            print("  " + line, flush=True)
    return res


def probe_health(bin_path: str, model_dir: str, cmap_path: str | None = None, port: int = 18771) -> dict:
    """Start server briefly to capture canonical /health provenance (build id, dirty, profile, PTX hashes)."""
    env = os.environ.copy()
    env.pop("COCOON_QWEN4_MTP", None)
    cmd = [
        bin_path, "--model", model_dir, "--profile", "attested",
        "--host", "127.0.0.1", "--port", str(port),
        "--max-seq", "2048", "--max-batch", "1", "--ram-slots", "10240", "--no-ledger",
    ]
    if cmap_path and os.path.exists(cmap_path):
        cmd.extend(["--load-cartridge", cmap_path])
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    try:
        while time.time() - t0 < 120:
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                conn.request("GET", "/health")
                r = conn.getresponse()
                raw = r.read()
                conn.close()
                if r.status == 200:
                    return json.loads(raw.decode("utf-8"))
            except Exception:
                pass
            if proc.poll() is not None:
                break
            time.sleep(0.5)
        return {}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
            proc.wait()
        time.sleep(1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=r"target\release\cocoon-serve.exe")
    ap.add_argument("--model", default=r"models\Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--cmap", default=r"models\qwen4_rtx5070.cmap")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--gpu-index", type=int, default=0)
    ap.add_argument("--git-commit", default="")
    ap.add_argument("--out-json", default=r"docs\public\benchmarks\d3_rtx5070_8gb_direct_nvme_c3.json")
    args = ap.parse_args()

    gpu_prov = ec.query_gpu_provenance(args.gpu_index)
    w_manifest = ec.compute_weights_manifest(args.model)
    bin_sha = ec.sha256_file(pathlib.Path(args.bin))
    health = probe_health(args.bin, args.model, args.cmap)

    cases = [
        ("full_ram_os_buffered_ple", 10240, False),
        ("full_ram_direct_nvme_ple", 10240, True),
        ("16gb_ram_cap_direct_nvme", 4500, True),
        ("zero_ram_pure_direct_nvme", 0, True),
    ]
    rows = []
    for label, ram_slots, direct_io in cases:
        rows.append(run_case(args.bin, args.model, args.cmap, label, ram_slots, direct_io, args.max_tokens))

    in_sha = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()
    report = {
        "schema": "cocoon-evidence/3",
        "experiment": "d3_rtx5070_8gb_direct_nvme_c3",
        "model_name": "Qwen4-35B-A3B-NVFP4",
        "model_path": str(pathlib.Path(args.model).resolve()),
        "hardware": f"{gpu_prov['gpu_model']} (8 GiB VRAM, PCIe Gen{gpu_prov['gpu_pcie_link_gen']} x{gpu_prov['gpu_pcie_link_width']}, {gpu_prov['gpu_power_limit_w']} W / {gpu_prov['gpu_default_power_limit_w']} W default)",
        "batch_invariant": bool(health.get("batch_invariant", True)),
        "git_commit": args.git_commit or health.get("git_commit", ""),
        "engine_build_id": health.get("engine_build_id", ""),
        "dirty": bool(health.get("git_dirty", health.get("dirty", False))),
        "binary_sha256": bin_sha,
        "numeric_profile_sha256": health.get("numeric_profile_sha256", ""),
        "manifest_verified": bool(health.get("manifest_verified", False)),
        "manifest_sha256": health.get("manifest_sha256", ""),
        "ptx_module_hashes": health.get("ptx_module_hashes", {}),
        "cocoon_env": {"COCOON_NVME_DIRECT": "0/1 per case"},
        "command_line": " ".join(sys.argv),
        "input_set_sha256": in_sha,
        "weights_manifest": w_manifest,
        "weights_manifest_sha256": w_manifest["weights_manifest_sha256"],
        **gpu_prov,
        "mtp": 0,
        "context": 2048,
        "max_tokens": args.max_tokens,
        "per_item": rows,
        "cases": rows,
        "verdict": "Pending controller decision",
        "evidence_signature": None,
        "utc_timestamp": ec.utc_now_iso(),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[saved] {args.out_json} | power={gpu_prov['gpu_power_limit_w']}W (limited={gpu_prov['power_limited']}) | full_ram_direct={rows[1]['decode_tok_s']} tok/s", flush=True)


if __name__ == "__main__":
    main()
