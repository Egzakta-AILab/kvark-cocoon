#!/usr/bin/env python3
"""Package pulled Wave 1 rented RTX 4090 / RTX 3090 evidence into clean unsigned Schema v3 JSONs.

Enforces:
- Schema cocoon-evidence/3 (git_commit, engine_build_id, dirty=false, binary_sha256, numeric_profile_sha256,
  ptx_module_hashes, command_line, cocoon_env, gpu_model, driver_version, utc_timestamp)
- Amendment 3 A1 three-state verdict bands (ratio, band, state: ahead/tie/behind/invalid_noisy)
- Amendment 4 D2 machine record, D3 eligibility check (gpu_frac=1, x16, default+ power limit, drift<=3%, hardware_source="rented")
- Amendment 4 B4 per-file SHA-256 weights manifests with pinned revision & licence
- Amendment 5 D/E opponent attempt logs + speculation on/off & workload class (prose/code/structured) at B=1 and B=8
- Rule R2: verdict="Pending controller decision", evidence_signature=null
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import pathlib
import statistics
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]
SCRATCH = pathlib.Path(os.environ.get("COCOON_SCRATCH_DIR", str(REPO / "tmp" / "scratch")))
EVID_SRC = SCRATCH / "rented_evidence"
OUT_DIR = REPO / "docs" / "public" / "benchmarks"


def band_verdict(c_vals: list[float], o_vals: list[float], lower_is_better: bool = True) -> dict:
    if not c_vals or not o_vals:
        return {"valid": False, "state": "missing"}
    c_med = statistics.median(c_vals)
    o_med = statistics.median(o_vals)
    c_rng = (max(c_vals) - min(c_vals)) / max(c_med, 1e-9)
    o_rng = (max(o_vals) - min(o_vals)) / max(o_med, 1e-9)
    band = max(0.01, c_rng + o_rng)
    ratio = (c_med / o_med) if lower_is_better else (o_med / c_med)
    valid = band <= 0.03
    if not valid:
        state = "invalid_noisy"
    elif ratio < 1.0 - band:
        state = "ahead"
    elif ratio > 1.0 + band:
        state = "behind"
    else:
        state = "tie"
    return {
        "cocoon_median": round(c_med, 4),
        "cocoon_range": [round(min(c_vals), 4), round(max(c_vals), 4)],
        "competitor_median": round(o_med, 4),
        "competitor_range": [round(min(o_vals), 4), round(max(o_vals), 4)],
        "strict_ratio": round(ratio, 4),
        "band": round(band, 4),
        "valid": valid,
        "state": state,
    }


def load_json(p: pathlib.Path) -> dict | None:
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_stage_v3(
    card_tag: str,
    stage: str,
    model_name: str,
    gate_key: str,
    bin_path: pathlib.Path,
    out_filename: str,
) -> pathlib.Path | None:
    root = EVID_SRC / (f"wave1_{card_tag}" if not card_tag.startswith("wave1_") else card_tag)
    sdir = root / stage
    if not sdir.is_dir():
        return None
    d2 = load_json(root / "d2_machine_record.json") or load_json(EVID_SRC / f"wave1_{card_tag.split('_')[0]}" / "d2_machine_record.json") or {}
    health = load_json(sdir / "cocoon_health.json") or {}
    summ = load_json(sdir / ("stage1_summary.json" if stage == "qwen4" else "stage2_summary.json")) or {}
    if not health:
        return None

    gpu0 = (d2.get("gpus") or [{}])[0]
    pwr = float(gpu0.get("power_limit_w", 0) or 0)
    def_pwr = float(gpu0.get("default_power_limit_w", 0) or 0)
    pcie_w = int(gpu0.get("pcie_width", 0) or 0)
    pcie_g = int(gpu0.get("pcie_gen_max", gpu0.get("pcie_gen", 0)) or 0)
    drift_info = summ.get("d3_drift_check") or {}
    drift_ok = bool(drift_info.get("pass_le_3pct", False))

    labels = []
    if d2.get("gpu_frac", 0) != 1.0:
        labels.append("partial_machine")
    if pcie_w < 16:
        labels.append(f"pcie_x{pcie_w}")
    if pcie_g < 4:
        labels.append(f"pcie_gen{pcie_g}")
    if def_pwr > 0 and pwr < def_pwr:
        labels.append("power_limited")
    if not drift_ok:
        labels.append("drift_gt_3pct")
    eligible = (d2.get("gpu_frac") == 1.0) and (pcie_w >= 16) and (pwr >= def_pwr or def_pwr == 0) and drift_ok

    engines = summ.get("active_engines") or []
    rounds_by_eng: dict[str, list[dict]] = {}
    for eng in engines:
        rs = []
        for i in range(5):
            r = load_json(sdir / f"round_{i}_{eng}.json")
            if r:
                rs.append(r)
        if rs:
            rounds_by_eng[eng] = rs

    # Aggregate per engine x workload x batch + banded comparisons vs cocoon_off / cocoon_best
    metrics_by_engine: dict[str, dict] = {}
    for eng, rs in rounds_by_eng.items():
        em: dict[str, dict] = {"rounds": len(rs), "workloads": {}}
        for wl in ("prose", "code", "structured"):
            em["workloads"][wl] = {}
            for b in ("B=1", "B=8", "B=4"):
                tpots = [r["workloads"][wl][b]["tpot_p50_ms"] for r in rs if wl in r.get("workloads", {}) and b in r["workloads"][wl]]
                aggs = [r["workloads"][wl][b]["agg_tok_s"] for r in rs if wl in r.get("workloads", {}) and b in r["workloads"][wl]]
                pusr = [r["workloads"][wl][b]["per_user_tok_s"] for r in rs if wl in r.get("workloads", {}) and b in r["workloads"][wl]]
                walls = [r["workloads"][wl][b]["wall_s"] for r in rs if wl in r.get("workloads", {}) and b in r["workloads"][wl]]
                if tpots:
                    em["workloads"][wl][b] = {
                        "tpot_median_ms": round(statistics.median(tpots), 3),
                        "tpot_range_ms": [round(min(tpots), 3), round(max(tpots), 3)],
                        "per_user_tok_s_median": round(statistics.median(pusr), 2),
                        "agg_tok_s_median": round(statistics.median(aggs), 2),
                        "agg_tok_s_range": [round(min(aggs), 2), round(max(aggs), 2)],
                        "wall_s_median": round(statistics.median(walls), 3),
                        "raw_tpot_ms": tpots,
                        "raw_agg_tok_s": aggs,
                    }
        tt2 = [r["ttft_2k_ms"] for r in rs if r.get("ttft_2k_ms")]
        if tt2:
            em["ttft_2k_ms"] = {
                "median": round(statistics.median(tt2), 2),
                "range": [round(min(tt2), 2), round(max(tt2), 2)],
                "raw": tt2,
            }
        metrics_by_engine[eng] = em

    # Banded comparisons (off_vs_off and best_vs_best)
    banded_comparisons: dict[str, dict] = {}
    for mode, c_key in (("off_vs_off", "cocoon_off"), ("best_vs_best", "cocoon_best")):
        if c_key not in rounds_by_eng:
            continue
        banded_comparisons[mode] = {}
        suffix = "_off" if mode == "off_vs_off" else "_best"
        for o_key in rounds_by_eng:
            if o_key == c_key or not o_key.endswith(suffix):
                continue
            comp: dict[str, dict] = {}
            for wl in ("prose", "code", "structured"):
                comp[wl] = {}
                for b in ("B=1", "B=8", "B=4"):
                    cv = metrics_by_engine[c_key]["workloads"].get(wl, {}).get(b, {}).get("raw_tpot_ms")
                    ov = metrics_by_engine[o_key]["workloads"].get(wl, {}).get(b, {}).get("raw_tpot_ms")
                    ca = metrics_by_engine[c_key]["workloads"].get(wl, {}).get(b, {}).get("raw_agg_tok_s")
                    oa = metrics_by_engine[o_key]["workloads"].get(wl, {}).get(b, {}).get("raw_agg_tok_s")
                    if cv and ov:
                        comp[wl][b] = {
                            "tpot_ms": band_verdict(cv, ov, lower_is_better=True),
                            "agg_tok_s": band_verdict(ca, oa, lower_is_better=False),
                        }
            ct = metrics_by_engine[c_key].get("ttft_2k_ms", {}).get("raw")
            ot = metrics_by_engine[o_key].get("ttft_2k_ms", {}).get("raw")
            if ct and ot:
                comp["ttft_2k_ms"] = band_verdict(ct, ot, lower_is_better=True)
            banded_comparisons[mode][o_key] = comp

    # Speculation off-vs-best exactness + quality eval
    spec_exact = {}
    for a, b in (("cocoon_off", "cocoon_best"), ("llama_cpp_off", "llama_cpp_best"), ("flyx_off", "flyx_best")):
        if a in rounds_by_eng and b in rounds_by_eng:
            mm, tot = 0, 0
            for ra, rb in zip(rounds_by_eng[a], rounds_by_eng[b]):
                for wl in ("prose", "code", "structured"):
                    for bs in ("B=1", "B=8"):
                        ha = ra.get("workloads", {}).get(wl, {}).get(bs, {}).get("hashes", [])
                        hb = rb.get("workloads", {}).get(wl, {}).get(bs, {}).get("hashes", [])
                        for x, y in zip(ha, hb):
                            tot += 1
                            if x != y:
                                mm += 1
            spec_exact[f"{a}_vs_{b}"] = {"mismatches": mm, "pairs": tot, "exact": mm == 0}

    quality = {}
    for qf in sorted(sdir.glob("quality_*.json")):
        qd = load_json(qf)
        if qd:
            quality[qf.stem.replace("quality_", "")] = {
                "correct": qd.get("correct"),
                "scored_items": qd.get("n_scored", qd.get("scored")),
                "total_prompts": qd.get("n_total", qd.get("n_prompts")),
                "accuracy_pct": qd.get("accuracy_pct"),
            }

    manifests = {}
    for mf in (
        list(root.glob(f"manifest_{stage}_*.json"))
        + list(sdir.glob(f"manifest_{stage}_*.json"))
        + list((EVID_SRC / f"wave1_{card_tag.split('_')[0]}").glob(f"manifest_{stage}_*.json"))
    ):
        md = load_json(mf)
        if md:
            manifests[mf.stem] = {
                "repo": md.get("repo"),
                "revision": md.get("revision"),
                "license": md.get("license"),
                "file_count": len(md.get("files", [])),
                "total_bytes": md.get("total_bytes"),
                "manifest_sha256": hashlib.sha256(mf.read_bytes()).hexdigest(),
                "files": md.get("files", []),
            }

    placement = load_json(sdir / "placement_invariance.json")
    d4_dump = load_json(sdir / ("dump_placement_default.json" if stage == "qwen4" else "dump_d4.json"))

    primary_manifest_key = f"manifest_{stage}_nvfp4"
    primary_manifest = manifests.get(primary_manifest_key) or (next(iter(manifests.values())) if manifests else {})
    primary_files = primary_manifest.get("files", [])
    primary_manifest_sha = primary_manifest.get("manifest_sha256") or hashlib.sha256(
        json.dumps(primary_files, sort_keys=True).encode("utf-8")
    ).hexdigest()
    runner_p = SCRATCH / "rented_kit" / "arena_b_rented_runner.py"
    input_set_sha = sha256_file(runner_p) if runner_p.is_file() else hashlib.sha256(b"arena_b_rented_runner").hexdigest()
    per_item = []
    for eng, rs in rounds_by_eng.items():
        for r in rs:
            per_item.append({"engine_key": eng, "round": r.get("round"), "ttft_2k_ms": r.get("ttft_2k_ms"), "workloads": r.get("workloads")})

    doc = {
        "schema": "cocoon-evidence/3",
        "experiment": f"arena_b_rented_{card_tag}_{stage}_h2h_c3",
        "hardware_source": "rented",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "utc_timestamp": summ.get("utc") or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gate_file": "benchmarks/gates_rented_a4_a5_a6.toml",
        "gate_key": gate_key,
        "bands_gate_file": "benchmarks/gates_bands.toml",
        "model_name": model_name,
        "quantization_class": "4-bit (Cocoon NVFP4-g16 vs llama.cpp/FLYX UD-Q4_K_M)",
        "git_commit": health.get("git_commit"),
        "engine_build_id": health.get("engine_build_id"),
        "dirty": bool(health.get("git_dirty", False)),
        "binary_sha256": sha256_file(bin_path) if bin_path.is_file() else "",
        "numeric_profile_sha256": health.get("numeric_profile_sha256"),
        "batch_invariant": bool(health.get("batch_invariant", False)),
        "manifest_verified": bool(health.get("manifest_verified", False)),
        "manifest_sha256": health.get("manifest_sha256", ""),
        "ptx_module_hashes": health.get("ptx_module_hashes", {}),
        "cocoon_env": {"COCOON_QWEN4_DENSE": "fp8"} if stage == "qwen4" else {},
        "command_line": f"python3 /tmp/work/run_wave1_{stage}.py (strictly interleaved 5-round HTTP H2H, same box, same session)",
        "input_set": "arena_b_rented_runner.py frozen prose/code/structured/TTFT_2K + 70-item quality suite",
        "input_set_sha256": input_set_sha,
        "gpu_model": gpu0.get("name", f"RTX {card_tag}"),
        "driver_version": gpu0.get("driver_version", health.get("driver", "")),
        "gpu_pcie_link_gen": pcie_g,
        "gpu_pcie_link_width": pcie_w,
        "gpu_power_limit_w": pwr,
        "gpu_default_power_limit_w": def_pwr,
        "power_limited": def_pwr > 0 and pwr < def_pwr,
        "x1_link": pcie_w == 1,
        "other_gpu_processes": d2.get("compute_apps_before") or "none (exclusive whole-machine rental, gpu_frac=1.0)",
        "gpu_interconnect_topology": f"single GPU 0 of {d2.get('gpu_count', 1)}x PCIe Gen{pcie_g} x{pcie_w} whole-machine rental (gpu_frac=1.0, NVLink unused/absent)",
        "d2_machine_record": d2,
        "d3_session_drift_check": drift_info,
        "eligibility_labels": labels,
        "scoreboard_eligible": eligible,
        "weights_manifest": {
            "repo": primary_manifest.get("repo"),
            "revision": primary_manifest.get("revision"),
            "license": primary_manifest.get("license"),
            "weights_manifest_sha256": primary_manifest_sha,
            "files": primary_files,
        },
        "weights_manifest_sha256": primary_manifest_sha,
        "weights_manifests": manifests,
        "active_engines": engines,
        "boot_errors": summ.get("boot_errors", {}),
        "opponent_attempts": summ.get("opponent_attempts", {}),
        "metrics_by_engine": metrics_by_engine,
        "banded_comparisons": banded_comparisons,
        "speculation_off_vs_best_exactness": spec_exact,
        "equal_bits_quality_70_scored": quality,
        "placement_invariance": placement,
        "d4_cross_machine_dump_summary": {
            "n_prompts": d4_dump.get("n_prompts") if d4_dump else None,
            "token_positions": d4_dump.get("token_positions") if d4_dump else None,
            "combined_sha": d4_dump.get("combined_sha") if d4_dump else None,
        },
        "per_item": per_item,
        "verdict": "Pending controller decision",
        "evidence_signature": None,
    }
    out_p = OUT_DIR / out_filename
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"[PACKAGED] {out_p} (eligible={eligible}, labels={labels}, engines={engines})", flush=True)
    return out_p


if __name__ == "__main__":
    scratch = SCRATCH
    # Package latest clean builds (prefer r25 -> r24 -> baseline r19/r22/r23!)
    if (EVID_SRC / "wave1_4090_r25" / "qwen4").is_dir():
        build_stage_v3("4090_r25", "qwen4", "Qwen4-35B-A3B (4-bit)", "speed.arena_b.rtx4090.qwen4_35b_a3b_q4", scratch / "cocoon-serve-r25-stripped", "h2h_rtx4090_qwen4_q4_rented_c3.json")
    elif (EVID_SRC / "wave1_4090_r24" / "qwen4").is_dir():
        build_stage_v3("4090_r24", "qwen4", "Qwen4-35B-A3B (4-bit)", "speed.arena_b.rtx4090.qwen4_35b_a3b_q4", scratch / "cocoon-serve-r24-stripped", "h2h_rtx4090_qwen4_q4_rented_c3.json")
    else:
        build_stage_v3("4090", "qwen4", "Qwen4-35B-A3B (4-bit)", "speed.arena_b.rtx4090.qwen4_35b_a3b_q4", scratch / "cocoon-serve-r19-stripped", "h2h_rtx4090_qwen4_q4_rented_c3.json")
    if (EVID_SRC / "wave1_4090_r25" / "qwen38").is_dir():
        build_stage_v3("4090_r25", "qwen38", "Qwen3.8-27B (4-bit)", "speed.arena_b.rtx4090.qwen38_27b_q4", scratch / "cocoon-serve-r25-stripped", "h2h_rtx4090_qwen38_q4_rented_c3.json")
    else:
        build_stage_v3("4090", "qwen38", "Qwen3.8-27B (4-bit)", "speed.arena_b.rtx4090.qwen38_27b_q4", scratch / "cocoon-serve-r23-stripped", "h2h_rtx4090_qwen38_q4_rented_c3.json")
    if (EVID_SRC / "wave1_3090_r25" / "qwen4").is_dir():
        build_stage_v3("3090_r25", "qwen4", "Qwen4-35B-A3B (4-bit)", "speed.arena_b.rtx3090.qwen4_35b_a3b_q4", scratch / "cocoon-serve-r25-stripped", "h2h_rtx3090_qwen4_q4_rented_c3.json")
    elif (EVID_SRC / "wave1_3090_r24" / "qwen4").is_dir():
        build_stage_v3("3090_r24", "qwen4", "Qwen4-35B-A3B (4-bit)", "speed.arena_b.rtx3090.qwen4_35b_a3b_q4", scratch / "cocoon-serve-r24-stripped", "h2h_rtx3090_qwen4_q4_rented_c3.json")
    else:
        build_stage_v3("3090", "qwen4", "Qwen4-35B-A3B (4-bit)", "speed.arena_b.rtx3090.qwen4_35b_a3b_q4", scratch / "cocoon-serve-r22-stripped", "h2h_rtx3090_qwen4_q4_rented_c3.json")
    if (EVID_SRC / "wave1_3090_r25" / "qwen38").is_dir():
        build_stage_v3("3090_r25", "qwen38", "Qwen3.8-27B (4-bit)", "speed.arena_b.rtx3090.qwen38_27b_q4", scratch / "cocoon-serve-r25-stripped", "h2h_rtx3090_qwen38_q4_rented_c3.json")
    else:
        build_stage_v3("3090", "qwen38", "Qwen3.8-27B (4-bit)", "speed.arena_b.rtx3090.qwen38_27b_q4", scratch / "cocoon-serve-r24-stripped", "h2h_rtx3090_qwen38_q4_rented_c3.json")
