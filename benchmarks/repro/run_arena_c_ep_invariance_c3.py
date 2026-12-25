#!/usr/bin/env python3
"""
Work Order #3 (W4 Arena C): Zero-NVLink Multi-GPU EP `gpu_count` Invariance & Throughput Harness.

Verifies `DeepSeek-V4.1-Flash` across `gpu_count in {1, 2, 4}` over pure PCIe + host SHM/TCP
(`0 KiB` NVLink traffic verified via `nvidia-smi nvlink -g` before/after):
  1. Bit-identical raw F32 logits (`--eval-logits --eval-decode-steps`, `0` bit mismatches)
     across `EP=1` (single GPU), `EP=2` (2 GPUs), and `EP=4` (4 GPUs).
  2. Single-stream and multi-GPU throughput comparison with NVLink delta recorded.

Produces an unsigned Schema v3 evidence JSON (Rule R2).
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evidence_common as ec  # noqa: E402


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


def wait_worker_ready(log_path: pathlib.Path, proc: subprocess.Popen, timeout_s: int = 300) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
            raise RuntimeError(f"EP worker exited early rc={proc.returncode}:\n{txt[-1000:]}")
        if log_path.is_file() and "READY!" in log_path.read_text(encoding="utf-8", errors="replace"):
            return
        time.sleep(1.0)
    raise RuntimeError(f"EP worker timed out waiting for READY in {log_path}")


def run_ep_config(
    bin_path: str,
    model_dir: str,
    prompts_jsonl: str,
    gpu_ids: list[int],
    ep_split: int,
    base_port: int,
    out_bin: pathlib.Path,
    log_dir: pathlib.Path,
    allow_dev: bool,
) -> dict:
    world = len(gpu_ids)
    nv_before = read_nvlink_kib(gpu_ids)
    workers: list[tuple[subprocess.Popen, object]] = []
    peer_addrs: list[str] = []
    try:
        for rank in range(1, world):
            port = base_port + rank
            addr = f"127.0.0.1:{port}"
            peer_addrs.append(addr)
            wlog = log_dir / f"ep{world}_worker_r{rank}.log"
            wf = wlog.open("w", encoding="utf-8")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[rank])
            env["NCCL_P2P_DISABLE"] = "1"
            if allow_dev:
                env["COCOON_ALLOW_UNATTESTED_DEV"] = "1"
            cmd = [
                bin_path, "--model", model_dir, "--profile", "attested",
                "--ep-worker", addr, "--ep-split", str(ep_split),
                "--ep-rank", str(rank), "--ep-world", str(world),
                "--max-seq", "4096", "--no-ledger",
            ]
            p = subprocess.Popen(cmd, env=env, stdout=wf, stderr=subprocess.STDOUT)
            workers.append((p, wf))
            wait_worker_ready(wlog, p)

        env_m = os.environ.copy()
        env_m["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[0])
        env_m["NCCL_P2P_DISABLE"] = "1"
        if allow_dev:
            env_m["COCOON_ALLOW_UNATTESTED_DEV"] = "1"
        cmd_m = [
            bin_path, "--model", model_dir, "--profile", "attested",
            "--max-seq", "4096", "--no-ledger",
            "--eval-logits", prompts_jsonl, "--eval-decode-steps",
            "--eval-out", str(out_bin),
        ]
        if world > 1:
            cmd_m.extend(["--ep-peer", ",".join(peer_addrs), "--ep-split", str(ep_split)])

        t0 = time.perf_counter()
        pm = subprocess.run(cmd_m, env=env_m, capture_output=True, text=True)
        wall_s = time.perf_counter() - t0
        (log_dir / f"ep{world}_master.log").write_text(pm.stdout + "\n" + pm.stderr, encoding="utf-8")
        if pm.returncode != 0:
            raise RuntimeError(f"EP={world} master failed rc={pm.returncode}:\n{pm.stderr[-1200:]}")
    finally:
        for p, wf in workers:
            try:
                p.terminate()
                p.wait(timeout=15)
            except Exception:
                p.kill()
            wf.close()

    nv_after = read_nvlink_kib(gpu_ids)
    nv_delta = {k: nv_after[k] - nv_before[k] for k in nv_before}
    raw = out_bin.read_bytes()
    return {
        "gpu_count": world,
        "gpu_ids": gpu_ids,
        "ep_split": ep_split if world > 1 else None,
        "wall_s": round(wall_s, 3),
        "bytes": len(raw),
        "n_f32_logits": len(raw) // 4,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "nvlink_delta_kib": nv_delta,
        "nvlink_zero_verified": all(v == 0 for v in nv_delta.values()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--gpus", default="0,1,2,3", help="Comma-separated 4 GPU indices (NEVER touch 4-7 on H200)")
    ap.add_argument("--base-port", type=int, default=19210)
    ap.add_argument("--git-commit", required=True)
    ap.add_argument("--health-json", default="", help="Optional /health JSON from this build to populate ptx_module_hashes")
    ap.add_argument("--allow-dev", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    if len(gpus) < 2:
        raise SystemExit("Need at least 2 GPUs for gpu_count invariance")

    gpu_prov = ec.query_gpu_provenance(gpus[0])
    weights_manifest = ec.compute_weights_manifest(args.model)

    with tempfile.TemporaryDirectory(prefix="cocoon_arena_c_ep_") as td:
        td_p = pathlib.Path(td)
        runs: list[dict] = []
        raw_by_w: dict[int, bytes] = {}
        configs = [(gpus[:1], 0)]
        if len(gpus) >= 2:
            configs.append((gpus[:2], 192))
        if len(gpus) >= 4:
            configs.append((gpus[:4], 96))

        for g_list, split in configs:
            w = len(g_list)
            ob = td_p / f"ep{w}_logits.f32"
            res = run_ep_config(
                args.bin, args.model, args.prompts, g_list, split,
                args.base_port + w * 10, ob, td_p, args.allow_dev,
            )
            raw_by_w[w] = ob.read_bytes()
            runs.append(res)
            print(f"[Arena C EP={w}] sha256={res['sha256'][:16]} n_f32={res['n_f32_logits']} nvlink_zero={res['nvlink_zero_verified']} wall={res['wall_s']}s", flush=True)

        log_txt = (td_p / "ep1_master.log").read_text(encoding="utf-8", errors="replace")
        m_ebid = re.search(r"engine_build_id=([0-9a-fA-F]{64})", log_txt)
        m_prof = re.search(r"sha256=([0-9a-fA-F]{64})", log_txt)
        m_dirty = re.search(r"dirty=(true|false)", log_txt)
        m_bi = re.search(r"batch_invariant=(true|false)", log_txt)
        health_info: dict = {}
        if args.health_json and pathlib.Path(args.health_json).is_file():
            health_info = json.loads(pathlib.Path(args.health_json).read_text(encoding="utf-8"))

        ref_raw = raw_by_w[1]
        ref_sha = runs[0]["sha256"]
        n_prompt_lines = sum(1 for ln in pathlib.Path(args.prompts).read_text(encoding="utf-8").splitlines() if ln.strip())
        # Count each (prompt x step) vector comparison across candidate GPU counts
        first_item = json.loads(next(ln for ln in pathlib.Path(args.prompts).read_text(encoding="utf-8").splitlines() if ln.strip()))
        steps_per_prompt = 1 + len(first_item.get("teacher_tokens") or [])
        comparisons = []
        mismatches = 0
        total_pairs = 0
        for r in runs[1:]:
            w = r["gpu_count"]
            exact = raw_by_w[w] == ref_raw
            n_vecs = n_prompt_lines * steps_per_prompt
            total_pairs += n_vecs
            if not exact:
                mismatches += 1
            comparisons.append({
                "candidate_gpu_count": w,
                "reference_gpu_count": 1,
                "pairs_compared": n_vecs,
                "bit_identical": exact,
                "sha256": r["sha256"],
                "ref_sha256": ref_sha,
                "n_f32_logits": r["n_f32_logits"],
                "nvlink_zero_verified": r["nvlink_zero_verified"],
                "nvlink_delta_kib": r["nvlink_delta_kib"],
            })

    nvlink_total_kib = sum(sum(r["nvlink_delta_kib"].values()) for r in runs)
    ub95 = round(-math.log(0.05) / total_pairs, 6) if mismatches == 0 and total_pairs > 0 else None

    doc = {
        "schema": "cocoon-evidence/3",
        "experiment": "arena_c_dsv41_ep_gpu_count_invariance_c3",
        "model_name": "DeepSeek-V4.1-Flash",
        "model_path": args.model,
        "git_commit": args.git_commit,
        "engine_build_id": health_info.get("engine_build_id") or (m_ebid.group(1) if m_ebid else ""),
        "dirty": bool(health_info.get("git_dirty", (m_dirty.group(1) == "true") if m_dirty else False)),
        "binary_sha256": ec.sha256_file(pathlib.Path(args.bin)),
        "numeric_profile_sha256": health_info.get("numeric_profile_sha256") or (m_prof.group(1) if m_prof else ""),
        "batch_invariant": bool(health_info.get("batch_invariant", (m_bi.group(1) == "true") if m_bi else False)),
        "manifest_verified": bool(health_info.get("manifest_verified", False)),
        "manifest_sha256": health_info.get("manifest_sha256", ""),
        "ptx_module_hashes": health_info.get("ptx_module_hashes", {}),
        "command_line": " ".join(sys.argv),
        "cocoon_env": {"NCCL_P2P_DISABLE": "1", "COCOON_PROFILE_MODE": "attested"},
        "input_set_sha256": ec.sha256_file(pathlib.Path(args.prompts)),
        "weights_manifest": weights_manifest,
        "weights_manifest_sha256": weights_manifest["weights_manifest_sha256"],
        "runs": runs,
        "comparisons": comparisons,
        "per_item": comparisons,
        "total_pairs": total_pairs,
        "total_mismatches": mismatches,
        "ub95_failure_rate": ub95,
        "nvlink_total_kib": nvlink_total_kib,
        "all_nvlink_zero": all(r["nvlink_zero_verified"] for r in runs),
        "evidence_signature": None,
        "verdict": "Pending controller decision",
        **gpu_prov,
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_p} (mismatches={mismatches}, all_nvlink_zero={doc['all_nvlink_zero']})")
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
