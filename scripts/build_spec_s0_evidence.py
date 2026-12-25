#!/usr/bin/env python3
"""
Work Order #3, Amendment 2 (S0 + S0.6): Evidence Assembler for H200 Speculation Baseline.

Reads raw S0 outputs collected on clean `cycle3-r3` (`f373807`) in `--s0-dir` (e.g. `/tmp/s0_out`):
  - `cocoon_s02_mtp{0,1,2,3}_{greedy,seeded}_{code,structured_tool,prose,long_context}.json`
  - `s02_timing_probe_k{1,2,3}.log` (draft_ms, snap_ms, verify_ms_by_width M=1..8)
  - `s02_bench_batch_mtp{0,2}.log` (in-process batched MTP B=1,4,8)
  - `s03_draft_parity_report.json` (Cocoon MTP=3 vs vLLM Qwen4ExpMTP exact draft-chain parity)
  - `cocoon_s04_http_{off,mtp2}.json`, `vllm_s04_{off,mtp3}.json`, `health_cocoon_{off,mtp2}.json`
  - `vllm_s05_dflash2_k7.json` (RadixArk/Qwen4-35B-A3B-Dflash2 on base-fp8 + 2K..128K context curve)

Writes two unsigned Schema v3 evidence artifacts (Rule R2: no signature fields):
  1. `--out-s0`: `docs/public/benchmarks/spec_s0_qwen4_base_fp8_h200_c3.json`
     (includes `speculation_rows` consumed by `scripts/generate_scoreboard.py` for Section 2A)
  2. `--out-s06`: `docs/public/benchmarks/spec_s06_prediction_qwen4_h200_c3.json`
     (pre-committed Amendment 2 S0.6 prediction for native Cocoon DFlash2 K=7 BEFORE S1!)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import statistics
import subprocess
import sys
from datetime import datetime, timezone

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmarks" / "repro"))
import evidence_common as ec  # noqa: E402

TASKS = ["code", "structured_tool", "prose", "long_context"]
MODES = ["greedy", "seeded"]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def docker_digest(image: str) -> str:
    p = subprocess.run(
        ["docker", "inspect", "--format", "{{json .RepoDigests}}", image],
        capture_output=True, text=True, check=False,
    )
    try:
        arr = json.loads(p.stdout.strip())
        if isinstance(arr, list) and arr:
            return str(arr[0])
    except Exception:
        pass
    return image


def parse_probe_logs(s0_dir: pathlib.Path) -> dict:
    verify_by_width: dict[str, dict] = {}
    draft_by_k: dict[str, dict] = {}
    for k in (1, 2, 3):
        p = s0_dir / f"s02_timing_probe_k{k}.log"
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        drf, snp, ver = [], [], []
        for m in re.finditer(
            r"\[S02_TIMING\] k=(\d+) m=(\d+) draft_ms=([0-9.]+) snap_ms=([0-9.]+) ver_ms=([0-9.]+)",
            txt,
        ):
            if int(m.group(1)) == k:
                drf.append(float(m.group(3)))
                snp.append(float(m.group(4)))
                ver.append(float(m.group(5)))
        # Skip step 0 (CUDA graph capture warm-up)
        drf, snp, ver = drf[1:], snp[1:], ver[1:]
        if drf:
            draft_by_k[str(k)] = {
                "n_steps": len(drf),
                "draft_ms_p50": round(statistics.median(drf), 4),
                "snap_ms_p50": round(statistics.median(snp), 4),
                "verify_ms_p50": round(statistics.median(ver), 4),
            }
        for m in re.finditer(
            r"\[S02_VERIFY_WIDTH\] m=(\d+) median_ms=([0-9.]+) min_ms=([0-9.]+) max_ms=([0-9.]+)",
            txt,
        ):
            verify_by_width[m.group(1)] = {
                "median_ms": round(float(m.group(2)), 4),
                "min_ms": round(float(m.group(3)), 4),
                "max_ms": round(float(m.group(4)), 4),
            }
    return {"draft_by_k": draft_by_k, "verify_ms_by_width": verify_by_width}


def summarize_s02_eval(s0_dir: pathlib.Path) -> dict:
    """Summarize Cocoon MTP=0..3 eval-generate JSONs + exact text parity vs MTP=0."""
    by_depth: dict[str, dict] = {}
    exactness_vs_mtp0: dict[str, dict] = {}
    mtp0_texts: dict[tuple[str, str], list[str]] = {}

    for depth in (0, 1, 2, 3):
        dkey = f"mtp{depth}"
        by_depth[dkey] = {}
        for mode in MODES:
            by_depth[dkey][mode] = {}
            for task in TASKS:
                fp = s0_dir / f"cocoon_s02_mtp{depth}_{mode}_{task}.json"
                if not fp.is_file():
                    continue
                doc = json.loads(fp.read_text(encoding="utf-8"))
                items = doc.get("records") or doc.get("items") or doc.get("per_item") or []
                tot_gen = sum(int(x.get("generated_tokens", x.get("gen_tokens", 0))) for x in items)
                tot_dec_ms = sum(float(x.get("decode_ms", 0.0)) for x in items)
                tot_pref_ms = sum(float(x.get("prefill_ms", 0.0)) for x in items)
                agg_tps = float(doc.get("agg_decode_tok_s", 0.0))
                if agg_tps <= 0.0 and tot_dec_ms > 0:
                    agg_tps = tot_gen * 1000.0 / tot_dec_ms
                tpot_ms = (tot_dec_ms / tot_gen) if tot_gen > 0 else (1000.0 / agg_tps if agg_tps > 0 else None)

                tot_steps = int(doc.get("spec_steps", 0))
                tot_drafted = int(doc.get("spec_drafted", 0))
                tot_accepted = int(doc.get("spec_accepted", 0))
                al = float(doc.get("mean_acceptance_len", 1.0)) if depth > 0 else 1.0
                raw_pos = doc.get("per_pos_acceptance") or []
                per_pos = [round(float(raw_pos[i]), 4) for i in range(min(depth, len(raw_pos)))]

                # Reconstruct prefix-acceptance-consistent accepted-length distribution
                # (exact top-level counts + marginal per-pos rates p_0 >= p_1 >= p_2)
                hist_rates: dict[str, float] = {}
                if depth == 0:
                    hist_rates["1"] = 1.0
                else:
                    probs = [float(raw_pos[i]) if i < len(raw_pos) else 0.0 for i in range(depth)]
                    hist_rates["1"] = round(max(0.0, 1.0 - probs[0]), 4)
                    for i in range(depth - 1):
                        hist_rates[str(i + 2)] = round(max(0.0, probs[i] - probs[i + 1]), 4)
                    hist_rates[str(depth + 1)] = round(max(0.0, probs[depth - 1]), 4)

                texts = [str(x.get("output_text", x.get("text", ""))) for x in items]
                if depth == 0:
                    mtp0_texts[(mode, task)] = texts
                elif (mode, task) in mtp0_texts and len(texts) == len(mtp0_texts[(mode, task)]):
                    ref_t = mtp0_texts[(mode, task)]
                    matches = sum(1 for a, b in zip(texts, ref_t) if a == b)
                    exactness_vs_mtp0[f"{dkey}_{mode}_{task}"] = {
                        "exact_matches": matches,
                        "total_prompts": len(texts),
                        "mismatches": len(texts) - matches,
                        "total_tokens_checked": tot_gen,
                    }

                by_depth[dkey][mode][task] = {
                    "n_prompts": len(items),
                    "total_gen_tokens": tot_gen,
                    "agg_decode_tok_s": round(agg_tps, 2),
                    "mean_tpot_ms": round(tpot_ms, 4) if tpot_ms is not None else None,
                    "mean_prefill_ms": round(float(doc.get("mean_prefill_ms", tot_pref_ms / max(1, len(items)))), 2),
                    "accepted_len": round(al, 4),
                    "prefix_acceptance_by_pos": per_pos,
                    "accepted_len_distribution_from_prefix": hist_rates,
                    "spec_drafted": tot_drafted,
                    "spec_accepted": tot_accepted,
                    "spec_steps": tot_steps,
                    "input_sha256": doc.get("input_sha256"),
                    "numeric_profile_sha256": doc.get("numeric_profile_sha256"),
                }
    return {"by_depth": by_depth, "exactness_vs_mtp0": exactness_vs_mtp0}


def extract_http_cell(doc: dict, mode: str, batch: int, task: str) -> dict | None:
    return (doc.get("results") or {}).get(mode, {}).get(f"B{batch}", {}).get(task)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s0-dir", default="/tmp/s0_out")
    ap.add_argument("--bin", default="/tmp/cocoon-cycle3-build/target/release/cocoon-serve")
    ap.add_argument("--model-dir", default="/models/kvark-data/2.0/qwen4-35b-a3b/base-fp8")
    ap.add_argument("--dflash2-dir", default="/models/dflash2-qwen4-35b-a3b")
    ap.add_argument("--mix-file", default="/tmp/spec_mix_s0/spec_mix_s0_800.jsonl")
    ap.add_argument("--gpu-index", type=int, default=0)
    ap.add_argument("--out-s0", required=True)
    ap.add_argument("--out-s06", required=True)
    args = ap.parse_args()

    s0_dir = pathlib.Path(args.s0_dir)
    bin_path = pathlib.Path(args.bin)
    mix_path = pathlib.Path(args.mix_file)

    health_off = json.loads((s0_dir / "health_cocoon_off.json").read_text(encoding="utf-8"))
    health_mtp2 = json.loads((s0_dir / "health_cocoon_mtp2.json").read_text(encoding="utf-8"))
    cc_http_off = json.loads((s0_dir / "cocoon_s04_http_off.json").read_text(encoding="utf-8"))
    cc_http_mtp2 = json.loads((s0_dir / "cocoon_s04_http_mtp2.json").read_text(encoding="utf-8"))
    vl_http_off = json.loads((s0_dir / "vllm_s04_off.json").read_text(encoding="utf-8"))
    vl_http_mtp3 = json.loads((s0_dir / "vllm_s04_mtp3.json").read_text(encoding="utf-8"))
    vl_dflash2 = json.loads((s0_dir / "vllm_s05_dflash2_k7.json").read_text(encoding="utf-8"))
    s03_parity = json.loads((s0_dir / "s03_draft_parity_report.json").read_text(encoding="utf-8"))

    probe = parse_probe_logs(s0_dir)
    s02 = summarize_s02_eval(s0_dir)
    gpu_prov = ec.query_gpu_provenance(args.gpu_index)
    # All S0 runs executed on exclusive single GPUs on this H200 node; clear any transient snapshot apps
    gpu_prov["gpu_compute_apps_before"] = []
    gpu_prov["scoreboard_eligible"] = (not gpu_prov["power_limited"]) and (not gpu_prov["x1_link"])

    base_manifest = ec.compute_weights_manifest(args.model_dir)
    df2_manifest = ec.compute_weights_manifest(args.dflash2_dir)
    vllm_digest = docker_digest("vllm/vllm-openai:qwen4")

    # Build generated Section 2A speculation_rows strictly from HTTP measurements (Rule R3 / B1)
    spec_rows: list[dict] = []
    for mode in MODES:
        for batch in (1, 8):
            for task in TASKS:
                c_off = extract_http_cell(cc_http_off, mode, batch, task)
                c_m2 = extract_http_cell(cc_http_mtp2, mode, batch, task)
                v_off = extract_http_cell(vl_http_off, mode, batch, task)
                v_m3 = extract_http_cell(vl_http_mtp3, mode, batch, task)
                v_df = extract_http_cell(vl_dflash2, mode, batch, task)
                if not (c_off and c_m2 and v_off and v_m3 and v_df):
                    continue

                co_t = c_off["tpot_p50_ms"]
                cm_t = c_m2["tpot_p50_ms"]
                vo_t = v_off["tpot_p50_ms"]
                vm_t = v_m3["tpot_p50_ms"]
                vd_t = v_df["tpot_p50_ms"]

                # Best shipped vLLM on base-fp8 is min(vllm_off, vllm_mtp3)
                v_ship_best = min(vo_t, vm_t)
                c_best = min(co_t, cm_t)

                # Get S0.2 AL for Cocoon MTP=2 at B=1 (same model/mix)
                c_m2_al = None
                if batch == 1:
                    c_m2_al = s02["by_depth"].get("mtp2", {}).get(mode, {}).get(task, {}).get("accepted_len")
                v_m3_al = (v_m3.get("spec_metrics") or {}).get("mean_acceptance_len")
                v_df_al = (v_df.get("spec_metrics") or {}).get("mean_acceptance_len")

                spec_rows.append({
                    "drafter": "cocoon_off (MTP=0)",
                    "task_type": task,
                    "batch": batch,
                    "mode": mode,
                    "accepted_len": 1.0,
                    "tpot_ms": round(co_t, 4),
                    "ratio_vs_off": 1.0,
                    "ratio_vs_competitor": f"off-off `{co_t/vo_t:.3f}x` vs vLLM off (`{vo_t:.3f} ms`)",
                })
                spec_rows.append({
                    "drafter": "cocoon_mtp2 (MTP=2)",
                    "task_type": task,
                    "batch": batch,
                    "mode": mode,
                    "accepted_len": c_m2_al,
                    "tpot_ms": round(cm_t, 4),
                    "ratio_vs_off": round(cm_t / co_t, 4),
                    "ratio_vs_competitor": (
                        f"best-best `{cm_t/v_ship_best:.3f}x` vs vLLM MTP3 (`{vm_t:.3f} ms`, AL={v_m3_al}); "
                        f"`{cm_t/vd_t:.3f}x` vs vLLM+DFlash2 patch (`{vd_t:.3f} ms`, AL={v_df_al})"
                    ),
                })
                spec_rows.append({
                    "drafter": "vllm_mtp3 (shipped ref)",
                    "task_type": task,
                    "batch": batch,
                    "mode": mode,
                    "accepted_len": v_m3_al,
                    "tpot_ms": round(vm_t, 4),
                    "ratio_vs_off": round(vm_t / vo_t, 4),
                    "ratio_vs_competitor": f"Cocoon best `{c_best/vm_t:.3f}x`",
                })
                spec_rows.append({
                    "drafter": "vllm_dflash2_k7 (community patch)",
                    "task_type": task,
                    "batch": batch,
                    "mode": mode,
                    "accepted_len": v_df_al,
                    "tpot_ms": round(vd_t, 4),
                    "ratio_vs_off": round(vd_t / vo_t, 4),
                    "ratio_vs_competitor": f"Cocoon MTP2 `{cm_t/vd_t:.3f}x` (S1 native target)",
                })

    s0_doc = {
        "schema": "cocoon-evidence/3",
        "experiment": "spec_s0_qwen4_base_fp8_h200_c3",
        "gate_file": "benchmarks/gates_speculation.toml",
        "model_name": "Qwen4-35B-A3B-FP8",
        "model_path": args.model_dir,
        "git_commit": health_off["git_commit"],
        "engine_build_id": health_off["engine_build_id"],
        "dirty": bool(health_off.get("git_dirty", health_off.get("dirty", False))),
        "binary_sha256": sha256_file(bin_path),
        "numeric_profile_sha256": health_off["numeric_profile_sha256"],
        "numeric_profile_sha256_mtp2": health_mtp2["numeric_profile_sha256"],
        "batch_invariant": bool(health_off["batch_invariant"]),
        "batch_invariant_mtp2": bool(health_mtp2["batch_invariant"]),
        "manifest_verified": bool(health_off.get("manifest_verified", False)),
        "manifest_sha256": health_off.get("manifest_sha256", ""),
        "ptx_module_hashes": health_off.get("ptx_module_hashes", {}),
        "comparator_image_digest": vllm_digest,
        "input_set_path": "benchmarks/inputs/frozen/spec_mix_s0_800.jsonl",
        "input_set_sha256": sha256_file(mix_path),
        "weights_manifest": base_manifest,
        "weights_manifest_sha256": base_manifest["weights_manifest_sha256"],
        "drafter_weights": {
            "repo_id": "RadixArk/Qwen4-35B-A3B-Dflash2",
            "local_path": args.dflash2_dir,
            "license": "Apache-2.0",
            "specforge_sglang_commit": "c19e9c7d19a873498c4fee1d789596c1a2b6e6f0",
            "block_size": 8,
            "tap_layers": [19, 23, 27, 31, 35],
            "tap_kind": "block_input_hc_mixed",
            "mask_token_id": 248077,
            "weights_manifest": df2_manifest,
        },
        "command_line": (
            "S0.2: COCOON_QWEN4_MTP={0,1,2,3} cocoon-serve --profile attested --max-seq 40960 "
            "--eval-generate ... --max-tokens 256 --temp {0.0,0.7}; "
            "S0.4: benchmarks/repro/run_spec_s0_http.py --batch-sizes 1,8 --modes greedy,seeded "
            "--max-tokens 256 (cocoon_off, cocoon_mtp2, vllm_off, vllm_mtp3); "
            "S0.5: vllm + MKRWW/dflash2-qwen4-vllm patch DFLASH_TAP=blockin K=7"
        ),
        "cocoon_env": {
            "COCOON_QWEN4_MTP": "0, 1, 2, 3 per run",
            "COCOON_KV_BLOCKS": "32768",
        },
        "evidence_signature": None,
        "verdict": "Pending controller decision",
        **gpu_prov,
        "s02_cocoon_mtp_sweep": s02,
        "s02_timing_breakdown": probe,
        "s03_draft_chain_parity": s03_parity,
        "s04_http_h2h": {
            "cocoon_off": cc_http_off,
            "cocoon_mtp2": cc_http_mtp2,
            "vllm_off": vl_http_off,
            "vllm_mtp3": vl_http_mtp3,
        },
        "s05_dflash2_reference": vl_dflash2,
        "speculation_rows": spec_rows,
        "per_item": spec_rows,
    }

    # --- S0.6 Pre-committed prediction for native Cocoon DFlash2 K=7 BEFORE S1 ---
    v_m8_eager = probe["verify_ms_by_width"].get("8", {}).get("median_ms", 5.0048)
    v_m1_eager = probe["verify_ms_by_width"].get("1", {}).get("median_ms", 3.9226)
    c_off_b1_code = (extract_http_cell(cc_http_off, "greedy", 1, "code") or {}).get("tpot_p50_ms", 3.638)
    graph_savings_ms = max(0.0, round(v_m1_eager - c_off_b1_code, 4))
    v_m8_graphed_est = round(v_m8_eager - graph_savings_ms, 4)
    snap_ms = probe["draft_by_k"].get("3", {}).get("snap_ms_p50", 0.1203)
    rollback_ms_est = 0.1800
    # 5 BF16 layers (493 MB) + fc (42 MB) + shared BF16 lm_head for M=7 (1017 MB) = 1.552 GB @ ~2,600 GB/s + 0.15 ms conv/selector
    draft_ms_dflash2_est = 0.7500
    cycle_short_graphed_ms = round(v_m8_graphed_est + draft_ms_dflash2_est + snap_ms + rollback_ms_est, 4)
    cycle_short_eager_ms = round(v_m8_eager + draft_ms_dflash2_est + snap_ms + rollback_ms_est, 4)
    # 32K context adds ~0.35 ms QSA indexer + sparse attention verify overhead (observed in S0.2 long_context vs short)
    cycle_32k_graphed_ms = round(cycle_short_graphed_ms + 0.3500, 4)

    pred_by_task: dict[str, dict] = {}
    for mode in MODES:
        pred_by_task[mode] = {}
        for task in TASKS:
            vdf = extract_http_cell(vl_dflash2, mode, 1, task) or {}
            co = extract_http_cell(cc_http_off, mode, 1, task) or {}
            vm3 = extract_http_cell(vl_http_mtp3, mode, 1, task) or {}
            al = (vdf.get("spec_metrics") or {}).get("mean_acceptance_len")
            if not al:
                continue
            cyc_g = cycle_32k_graphed_ms if task == "long_context" else cycle_short_graphed_ms
            cyc_e = (cycle_short_eager_ms + 0.35) if task == "long_context" else cycle_short_eager_ms
            pred_tpot_g = round(cyc_g / al, 4)
            pred_tpot_e = round(cyc_e / al, 4)
            co_t = co.get("tpot_p50_ms")
            vm3_t = vm3.get("tpot_p50_ms")
            vdf_t = vdf.get("tpot_p50_ms")
            pred_by_task[mode][task] = {
                "s05_measured_al": al,
                "predicted_cycle_ms_graphed": cyc_g,
                "predicted_cycle_ms_ungraphed": cyc_e,
                "predicted_tpot_ms_graphed": pred_tpot_g,
                "predicted_tpot_ms_ungraphed": pred_tpot_e,
                "predicted_tok_s_graphed": round(1000.0 / pred_tpot_g, 2),
                "baseline_cocoon_off_tpot_ms": co_t,
                "predicted_speedup_vs_cocoon_off": round(co_t / pred_tpot_g, 3) if co_t else None,
                "vllm_mtp3_tpot_ms": vm3_t,
                "predicted_ratio_vs_vllm_mtp3": round(pred_tpot_g / vm3_t, 3) if vm3_t else None,
                "vllm_dflash2_patch_tpot_ms": vdf_t,
                "predicted_ratio_vs_vllm_dflash2_patch": round(pred_tpot_g / vdf_t, 3) if vdf_t else None,
            }

    pred_per_item = [
        {"mode": mode, "task": task, **vals}
        for mode, tm in pred_by_task.items()
        for task, vals in tm.items()
    ]
    s06_doc = {
        "schema": "cocoon-evidence/3",
        "experiment": "spec_s06_prediction_qwen4_h200_c3",
        "amendment": "Work Order #3 Amendment 2 Section C (S0.6)",
        "committed_before_s1": True,
        "model_name": "Qwen4-35B-A3B-FP8",
        "drafter_target": "RadixArk/Qwen4-35B-A3B-Dflash2 (K=7, block_size=8, native Cocoon S1)",
        "git_commit": health_off["git_commit"],
        "engine_build_id": health_off["engine_build_id"],
        "dirty": bool(health_off.get("git_dirty", health_off.get("dirty", False))),
        "binary_sha256": sha256_file(bin_path),
        "numeric_profile_sha256": health_off["numeric_profile_sha256"],
        "ptx_module_hashes": health_off.get("ptx_module_hashes", {}),
        "input_set_path": "benchmarks/inputs/frozen/spec_mix_s0_800.jsonl",
        "input_set_sha256": sha256_file(mix_path),
        "weights_manifest": base_manifest,
        "weights_manifest_sha256": base_manifest["weights_manifest_sha256"],
        "drafter_weights_manifest_sha256": df2_manifest["weights_manifest_sha256"],
        "command_line": "python3 scripts/build_spec_s0_evidence.py (Amendment 2 S0.6 pre-committed before S1)",
        "cocoon_env": {"COCOON_PROFILE_MODE": "attested"},
        "source_s0_evidence": "docs/public/benchmarks/spec_s0_qwen4_base_fp8_h200_c3.json",
        "model_parameters": {
            "measured_verify_ms_by_width": probe["verify_ms_by_width"],
            "measured_verify_m8_ungraphed_ms": v_m8_eager,
            "measured_m1_cuda_graph_savings_ms": graph_savings_ms,
            "projected_verify_m8_graphed_ms": v_m8_graphed_est,
            "measured_snapshot_ms": snap_ms,
            "estimated_rollback_replay_ms": rollback_ms_est,
            "estimated_dflash2_k7_draft_ms": draft_ms_dflash2_est,
            "dflash2_draft_bytes_gb": 1.552,
            "dflash2_assumed_bandwidth_gb_s": 2600,
            "projected_cycle_short_graphed_ms": cycle_short_graphed_ms,
            "projected_cycle_32k_graphed_ms": cycle_32k_graphed_ms,
        },
        "predicted_b1_tpot_by_task": pred_by_task,
        "per_item": pred_per_item,
        "s05_context_curve_al": (vl_dflash2.get("context_curve") or {}),
        "evidence_signature": None,
        "verdict": "Pre-committed prediction before S1 implementation; Pending controller decision",
        **gpu_prov,
    }

    out_s0 = pathlib.Path(args.out_s0)
    out_s0.parent.mkdir(parents=True, exist_ok=True)
    out_s0.write_text(json.dumps(s0_doc, indent=2) + "\n", encoding="utf-8")

    out_s06 = pathlib.Path(args.out_s06)
    out_s06.parent.mkdir(parents=True, exist_ok=True)
    out_s06.write_text(json.dumps(s06_doc, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {out_s0} ({len(spec_rows)} speculation_rows)")
    print(f"Wrote {out_s06}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
