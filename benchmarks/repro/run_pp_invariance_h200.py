#!/usr/bin/env python3
"""Work Order #3 (W4 / Arena C): Real-Silicon Zero-NVLink Multi-GPU Pipeline Parallelism
`gpu_count` Invariance Harness (`1 == 2` GPUs, extendable to `1 == 2 == 4 == 6 == 8`).

Verifies bit-exact `gpu_count` invariance over pure PCIe host-RAM staging (`COCOON_PP_GPUS`,
`COCOON_PP_ALLOW_P2P=0`, `0 KiB` NVLink delta verified via `nvidia-smi nvlink -i <g> -gt d`
before and after) on clean tagged `cocoon-serve` builds:
  - Compares `--eval-logits --eval-decode-steps` raw F32 logits across `G = 1` vs `G = 2`
    (or any `--counts 1,2,4,...`) -> requires `0` bit mismatches!
  - Also records single-GPU vs multi-GPU wall time, per-GPU VRAM, and Schema v3 provenance.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import time


def read_nvlink_kib(gpu_ids: list[int]) -> dict[str, int]:
    out: dict[str, int] = {}
    for g in gpu_ids:
        p = subprocess.run(
            ["nvidia-smi", "nvlink", "-i", str(g), "-gt", "d"],
            capture_output=True, text=True, check=False,
        )
        tot = 0
        for m in re.finditer(r"(?:Tx|Rx)\s*:\s*(\d+)\s*KiB", p.stdout):
            tot += int(m.group(1))
        out[f"gpu{g}_kib"] = tot
    return out


def query_gpu_info(gpu_ids: list[int]) -> list[dict]:
    out = []
    for g in gpu_ids:
        s = subprocess.check_output(
            [
                "nvidia-smi", "-i", str(g),
                "--query-gpu=index,name,driver_version,pcie.link.gen.max,pcie.link.width.max,power.limit,power.default_limit,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip().splitlines()[0]
        p = [x.strip() for x in s.split(",")]
        out.append({
            "gpu_index": int(p[0]),
            "name": p[1],
            "driver_version": p[2],
            "pcie_gen_max": p[3],
            "pcie_width_max": p[4],
            "power_limit_w": p[5],
            "power_default_limit_w": p[6],
            "memory_total_mib": p[7],
            "memory_used_mib": p[8],
        })
    return out


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def run_eval_logits(
    bin_path: str,
    model_dir: str,
    prompts_jsonl: str,
    phys_gpus: list[int],
    out_bin: pathlib.Path,
    log_path: pathlib.Path,
    max_seq: int,
    decode_steps: int,
) -> dict:
    # Ensure all target GPUs are clean (< 150 MiB used) before starting
    for g in phys_gpus:
        mem = int(
            subprocess.check_output(
                ["nvidia-smi", "-i", str(g), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
            ).strip()
        )
        if mem > 150:
            raise RuntimeError(f"ABORT: GPU {g} busy ({mem} MiB used)")

    nv_before = read_nvlink_kib(phys_gpus)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in phys_gpus)
    env["COCOON_PP_GPUS"] = ",".join(str(i) for i in range(len(phys_gpus)))
    env["COCOON_PP_ALLOW_P2P"] = "0"
    env["NCCL_P2P_DISABLE"] = "1"
    env["COCOON_QWEN4_MTP"] = "0"

    cmd = [
        bin_path, "--model", model_dir, "--profile", "attested",
        "--max-seq", str(max_seq), "--no-ledger",
        "--eval-logits", prompts_jsonl,
        "--eval-out", str(out_bin),
    ]
    if decode_steps > 0:
        cmd.append("--eval-decode-steps")
    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    wall_s = time.perf_counter() - t0
    combined_log = (p.stdout or "") + "\n" + (p.stderr or "")
    log_path.write_text(combined_log, encoding="utf-8")
    if p.returncode != 0:
        raise RuntimeError(f"PP gpu_count={len(phys_gpus)} failed rc={p.returncode}:\n{combined_log[-1500:]}")

    nv_after = read_nvlink_kib(phys_gpus)
    nv_delta = {k: nv_after[k] - nv_before[k] for k in nv_before}
    raw = out_bin.read_bytes()

    # Extract profile hash / build id / pp banner from stderr
    m_prof = re.search(r"sha256=([0-9a-f]{64})", combined_log)
    m_bld = re.search(r"engine_build_id=([0-9a-f]{64})", combined_log)
    m_com = re.search(r"git_commit=([0-9a-f]{40})", combined_log)
    m_dirty = re.search(r"dirty=(true|false)", combined_log)
    pp_lines = [ln.strip() for ln in combined_log.splitlines() if "PP" in ln or "pp" in ln.lower() or "NumericProfile" in ln][:8]

    return {
        "gpu_count": len(phys_gpus),
        "physical_gpus": phys_gpus,
        "cuda_visible_devices": env["CUDA_VISIBLE_DEVICES"],
        "cocoon_pp_gpus": env["COCOON_PP_GPUS"],
        "interconnect": "pcie_only_host_staged (COCOON_PP_ALLOW_P2P=0, NVLink unused)" if len(phys_gpus) > 1 else "single_gpu",
        "wall_s": round(wall_s, 3),
        "bytes": len(raw),
        "n_f32_values": len(raw) // 4,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "nvlink_delta_kib": nv_delta,
        "nvlink_zero_verified": all(v == 0 for v in nv_delta.values()),
        "numeric_profile_sha256": m_prof.group(1) if m_prof else None,
        "engine_build_id": m_bld.group(1) if m_bld else None,
        "git_commit": m_com.group(1) if m_com else None,
        "dirty": (m_dirty.group(1) == "true") if m_dirty else None,
        "banner_lines": pp_lines,
    }


def compare_raw_f32(p1: pathlib.Path, p2: pathlib.Path) -> dict:
    b1 = p1.read_bytes()
    b2 = p2.read_bytes()
    assert len(b1) == len(b2), f"Length mismatch: {len(b1)} vs {len(b2)}"
    n = len(b1) // 4
    bit_mm = 0
    max_abs = 0.0
    first_mm = None
    for i in range(n):
        u1 = struct.unpack_from("<I", b1, i * 4)[0]
        u2 = struct.unpack_from("<I", b2, i * 4)[0]
        if u1 != u2:
            bit_mm += 1
            f1 = struct.unpack_from("<f", b1, i * 4)[0]
            f2 = struct.unpack_from("<f", b2, i * 4)[0]
            d = abs(f1 - f2)
            if d > max_abs:
                max_abs = d
            if first_mm is None:
                first_mm = {"index": i, "f1": f1, "f2": f2, "u1": hex(u1), "u2": hex(u2)}
    return {
        "n_f32_compared": n,
        "bit_mismatches": bit_mm,
        "max_abs_diff": max_abs,
        "exact_bit_identical": bit_mm == 0,
        "first_mismatch": first_mm,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--gpus", required=True, help="Comma-separated physical GPU indices, e.g. 3,6")
    ap.add_argument("--counts", default="1,2", help="Comma-separated gpu_count levels to test, e.g. 1,2 or 1,2,4")
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--decode-steps", type=int, default=4)
    ap.add_argument("--topology-note", default="H200 NVLink bridge-group host (NVLink explicitly unused via COCOON_PP_ALLOW_P2P=0)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    all_gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    counts = [int(x.strip()) for x in args.counts.split(",") if x.strip()]
    assert max(counts) <= len(all_gpus), "Not enough physical GPUs for requested counts"

    n_prompts = sum(1 for ln in pathlib.Path(args.prompts).read_text(encoding="utf-8").splitlines() if ln.strip())
    bin_sha = sha256_file(pathlib.Path(args.bin))
    in_sha = sha256_file(pathlib.Path(args.prompts))
    gpu_info = query_gpu_info(all_gpus)

    results = {}
    comparisons = {}
    with tempfile.TemporaryDirectory(prefix="cocoon_pp_inv_") as td:
        tdir = pathlib.Path(td)
        bins: dict[int, pathlib.Path] = {}
        for c in counts:
            sub_gpus = all_gpus[:c]
            ob = tdir / f"logits_pp{c}.bin"
            lp = tdir / f"pp{c}.log"
            print(f"=== [PP-INV] {args.model_name}: gpu_count={c} (phys={sub_gpus}, n_prompts={n_prompts}, dec={args.decode_steps}) ===", flush=True)
            res = run_eval_logits(args.bin, args.model, args.prompts, sub_gpus, ob, lp, args.max_seq, args.decode_steps)
            results[f"gpu_count_{c}"] = res
            bins[c] = ob
            print(f"  [PP-{c}] wall={res['wall_s']}s sha={res['sha256'][:16]} nvlink_zero={res['nvlink_zero_verified']} delta={res['nvlink_delta_kib']}", flush=True)

        base_c = counts[0]
        for c in counts[1:]:
            cmp = compare_raw_f32(bins[base_c], bins[c])
            comparisons[f"gpu_count_{base_c}_vs_{c}"] = cmp
            print(f"  [CMP {base_c} vs {c}] bit_mismatches={cmp['bit_mismatches']}/{cmp['n_f32_compared']} exact={cmp['exact_bit_identical']}", flush=True)

    r0 = results[f"gpu_count_{counts[0]}"]
    doc = {
        "schema": "cocoon-evidence/3",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "task": f"Work Order #3 W4 / Arena C: Zero-NVLink Multi-GPU Pipeline Parallelism gpu_count Invariance ({args.model_name})",
        "model": args.model_name,
        "model_path": args.model,
        "git_commit": r0.get("git_commit"),
        "engine_build_id": r0.get("engine_build_id"),
        "dirty": r0.get("dirty"),
        "binary_sha256": bin_sha,
        "numeric_profile_sha256": r0.get("numeric_profile_sha256"),
        "input_set_path": args.prompts,
        "input_set_sha256": in_sha,
        "n_prompts": n_prompts,
        "decode_steps_per_prompt": args.decode_steps,
        "token_positions_per_run": n_prompts * (1 + args.decode_steps),
        "topology": args.topology_note,
        "gpus": gpu_info,
        "runs": results,
        "comparisons": comparisons,
        "all_zero_bit_mismatches": all(v["exact_bit_identical"] for v in comparisons.values()),
        "all_nvlink_zero_verified": all(v["nvlink_zero_verified"] for v in results.values()),
        "verdict": "Pending controller decision",
        "evidence_signature": None,
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"PP_INV_SAVED: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
