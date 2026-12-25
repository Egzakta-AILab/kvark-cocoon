#!/usr/bin/env python3
"""Amendment 8 A3.3 Part 2: Forced-decode trajectory fidelity comparison (vLLM vs Cocoon BF16 vs Cocoon F32).

Takes the 50 >=16,000-token vLLM reference trajectories produced by run_a3_3_vllm_50.py,
runs Cocoon's exact live serving decode path (`--eval-trajectory`) twice:
  1. Default BF16 GDN state (COCOON_GDN_STATE_F32=0)
  2. F32 GDN state (COCOON_GDN_STATE_F32=1)
and outputs per-256-token curves of:
  - top-1 agreement vs vLLM
  - forward KL(vLLM || Cocoon) over top-20 reference support (with tail bucket)
  - mean & ratio of P(</think>=248069) and P(<|im_end|>=248046)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evidence_common as ec


def approx_kl_top20(v_top20: list[list[float]], c_top20: list[list[float]]) -> float:
    """Compute forward KL(P_vllm || P_cocoon) on vLLM's top-20 support with residual tail mass."""
    if not v_top20 or not c_top20:
        return 0.0
    c_map = {int(tid): float(lp) for tid, lp in c_top20}
    c_floor = min(c_map.values()) - 2.0
    kl = 0.0
    p_sum = 0.0
    q_sum = 0.0
    for tid, vlp in v_top20:
        p = math.exp(float(vlp))
        qlp = c_map.get(int(tid), c_floor)
        kl += p * (float(vlp) - qlp)
        p_sum += p
        q_sum += math.exp(qlp)
    p_tail = max(1e-12, 1.0 - p_sum)
    q_tail = max(1e-12, 1.0 - min(0.999999999, q_sum))
    if p_tail > 1e-9:
        kl += p_tail * math.log(p_tail / q_tail)
    return max(0.0, kl)


def score_run(ref_items: list[dict], cocoon_doc: dict) -> dict:
    c_by_id = {x["id"]: x for x in cocoon_doc.get("per_item", [])}
    buckets: dict[int, dict] = {}
    for ref in ref_items:
        cid = ref["id"]
        c_item = c_by_id.get(cid)
        if not c_item:
            continue
        c_probes = {int(p["step"]): p for p in c_item.get("probes", [])}
        for vp in ref.get("vllm_probes", []):
            step = int(vp["step"])
            cp = c_probes.get(step)
            if not cp or vp.get("vllm_top1_id") is None:
                continue
            b = buckets.setdefault(
                step,
                {
                    "n": 0,
                    "top1_match": 0,
                    "kl_sum": 0.0,
                    "p_think_v": 0.0,
                    "p_think_c": 0.0,
                    "lp_think_diff_sum": 0.0,
                    "n_think": 0,
                    "p_eos_v": 0.0,
                    "p_eos_c": 0.0,
                    "lp_eos_diff_sum": 0.0,
                    "n_eos": 0,
                },
            )
            b["n"] += 1
            if int(cp["top1_id"]) == int(vp["vllm_top1_id"]):
                b["top1_match"] += 1
            b["kl_sum"] += approx_kl_top20(vp.get("vllm_top20", []), cp.get("top20", []))
            vpr = vp.get("vllm_probe") or {}
            cpr = cp.get("probe") or {}
            if "248069" in vpr and "248069" in cpr:
                b["p_think_v"] += float(vpr["248069"]["prob"])
                b["p_think_c"] += float(cpr["248069"]["prob"])
                b["lp_think_diff_sum"] += float(cpr["248069"]["logprob"]) - float(vpr["248069"]["logprob"])
                b["n_think"] += 1
            if "248046" in vpr and "248046" in cpr:
                b["p_eos_v"] += float(vpr["248046"]["prob"])
                b["p_eos_c"] += float(cpr["248046"]["prob"])
                b["lp_eos_diff_sum"] += float(cpr["248046"]["logprob"]) - float(vpr["248046"]["logprob"])
                b["n_eos"] += 1

    curve = []
    for step in sorted(buckets):
        b = buckets[step]
        n = max(1, b["n"])
        nt = max(1, b["n_think"])
        ne = max(1, b["n_eos"])
        curve.append({
            "step": step,
            "n": b["n"],
            "top1_agree_pct": round(100.0 * b["top1_match"] / n, 2),
            "mean_kl": round(b["kl_sum"] / n, 6),
            "p_close_think_vllm": b["p_think_v"] / nt if b["n_think"] else None,
            "p_close_think_cocoon": b["p_think_c"] / nt if b["n_think"] else None,
            "mean_dlogp_close_think": round(b["lp_think_diff_sum"] / nt, 4) if b["n_think"] else None,
            "p_eos_vllm": b["p_eos_v"] / ne if b["n_eos"] else None,
            "p_eos_cocoon": b["p_eos_c"] / ne if b["n_eos"] else None,
            "mean_dlogp_eos": round(b["lp_eos_diff_sum"] / ne, 4) if b["n_eos"] else None,
        })

    # Coarse 4K-token bands for quick readability
    bands = {}
    for lo, hi in [(0, 1024), (1024, 4096), (4096, 8192), (8192, 12288), (12288, 16384), (16384, 32768), (32768, 65536)]:
        sub = [x for x in curve if lo <= x["step"] < hi and x["n"] > 0]
        if not sub:
            continue
        tot_n = sum(x["n"] for x in sub)
        bands[f"{lo}..{hi}"] = {
            "n_points": tot_n,
            "top1_agree_pct": round(sum(x["top1_agree_pct"] * x["n"] for x in sub) / tot_n, 2),
            "mean_kl": round(sum(x["mean_kl"] * x["n"] for x in sub) / tot_n, 6),
            "mean_dlogp_close_think": round(
                sum((x["mean_dlogp_close_think"] or 0.0) * x["n"] for x in sub) / tot_n, 4
            ),
            "mean_dlogp_eos": round(
                sum((x["mean_dlogp_eos"] or 0.0) * x["n"] for x in sub) / tot_n, 4
            ),
        }
    return {
        "numeric_profile_sha256": cocoon_doc.get("numeric_profile_sha256"),
        "gdn_state_dtype": (cocoon_doc.get("numeric_profile") or {}).get("gdn_state_dtype"),
        "elapsed_s": cocoon_doc.get("elapsed_s"),
        "bands": bands,
        "curve_every_256": curve,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-index", type=int, default=0)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", default="/models/qwen38-27b-fp8")
    ap.add_argument("--trajectories", default="/tmp/a3_diag/a3_3_vllm_50_trajectories.jsonl")
    ap.add_argument("--out-dir", default="/tmp/a3_diag")
    ap.add_argument("--wave-batch", type=int, default=25)
    args = ap.parse_args()

    ref_items = [json.loads(l) for l in open(args.trajectories, encoding="utf-8") if l.strip()]
    print(f"Loaded {len(ref_items)} reference trajectories from {args.trajectories}", flush=True)

    docs = {}
    runs = {}
    for tag, f32_env in [("cocoon_gdn_bf16", "0"), ("cocoon_gdn_f32", "1")]:
        out_p = os.path.join(args.out_dir, f"a3_3_{tag}.json")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu_index)
        env["COCOON_GDN_STATE_F32"] = f32_env
        cmd = [
            args.bin,
            "--model", args.model,
            "--profile", "attested",
            "--max-seq", "65536",
            "--eval-trajectory", args.trajectories,
            "--eval-trajectory-batch", str(args.wave_batch),
            "--eval-out", out_p,
        ]
        t0 = time.time()
        print(f"=== Running {tag} (COCOON_GDN_STATE_F32={f32_env}) ===", flush=True)
        subprocess.run(cmd, env=env, check=True)
        print(f"Finished {tag} in {time.time() - t0:.1f}s", flush=True)
        doc = json.load(open(out_p, encoding="utf-8"))
        docs[tag] = doc
        runs[tag] = score_run(ref_items, doc)

    bf = docs["cocoon_gdn_bf16"]
    f32 = docs["cocoon_gdn_f32"]
    np_bf = bf.get("numeric_profile") or {}
    wm = ec.compute_weights_manifest(args.model)
    gpu_prov = ec.query_gpu_provenance(args.gpu_index)
    report = {
        "schema": "cocoon-evidence/3",
        "experiment": "amendment8_a3_3_trajectory_fidelity",
        "utc_timestamp": ec.utc_now_iso(),
        "model_path": args.model,
        "weights_manifest": wm,
        "weights_manifest_sha256": wm.get("weights_manifest_sha256"),
        "input_set_sha256": bf.get("input_sha256"),
        "n_trajectories": len(ref_items),
        "stride_tokens": bf.get("stride", 256),
        "git_commit": bf.get("git_commit"),
        "binary_sha256": bf.get("binary_sha256"),
        "numeric_profile_sha256": bf.get("numeric_profile_sha256"),
        "numeric_profile_sha256_f32": f32.get("numeric_profile_sha256"),
        "batch_invariant": bf.get("batch_invariant"),
        "ptx_module_hashes": np_bf.get("ptx_module_hashes"),
        "gpu_model": np_bf.get("gpu_name"),
        "driver_version": np_bf.get("nvidia_driver_version"),
        "cuda_version": np_bf.get("cuda_driver_api"),
        "gpu_pcie_link_gen": gpu_prov.get("gpu_pcie_link_gen"),
        "gpu_pcie_link_width": gpu_prov.get("gpu_pcie_link_width"),
        "gpu_power_limit_w": gpu_prov.get("gpu_power_limit_w"),
        "gpu_default_power_limit_w": gpu_prov.get("gpu_default_power_limit_w"),
        "power_limited": bool(gpu_prov.get("power_limited", False)),
        "scoreboard_eligible": bool(gpu_prov.get("scoreboard_eligible", True)),
        "other_gpu_processes": [],
        "cocoon_env": bf.get("cocoon_env", {}),
        "cocoon_env_f32": f32.get("cocoon_env", {}),
        "command_line": " ".join(sys.argv),
        "runs": runs,
        "verdict": "Pending controller decision",
        "evidence_signature": None,
    }
    rep_path = os.path.join(args.out_dir, "a3_3_trajectory_fidelity_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== A3.3 TRAJECTORY FIDELITY BANDS (vLLM ref vs Cocoon BF16 GDN vs Cocoon F32 GDN) ===", flush=True)
    for tag in ("cocoon_gdn_bf16", "cocoon_gdn_f32"):
        print(f"\n--- {tag} (gdn_state={runs[tag]['gdn_state_dtype']}, profile={runs[tag]['numeric_profile_sha256']}) ---")
        for band, vals in runs[tag]["bands"].items():
            print(
                f"  pos {band:12s} | n={vals['n_points']:4d} | top1={vals['top1_agree_pct']:6.2f}% | "
                f"KL={vals['mean_kl']:.6f} | dlogP(</think>)={vals['mean_dlogp_close_think']:+.4f} | "
                f"dlogP(EOS)={vals['mean_dlogp_eos']:+.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
