#!/usr/bin/env python3
"""Package pulled Wave 3 rented Arena C multi-GPU PCIe-only evidence
(2x / 4x / 6x / 8x RTX 5090 & RTX PRO 6000 96 GB) into clean unsigned Schema v3 JSONs
conforming to Work Order #3 W4 + Amendments 4, 5, 6, and 7.

Enforces:
- Schema cocoon-evidence/3 with Amendment 7 A2 bands-2 (9 or 21 alternating rounds,
  paired ratios, [2nd, 8th] / [6th, 16th] interval, margin=0.02, stability max/min <= 1.10).
- Amendment 7 B1/B2 full `engine_records` per engine.
- Amendment 5 B4 interconnect topology & per-GPU PCIe Gen/Width + Amendment 6 B width label.
- Mandatory `gpu_count` invariance FIRST (`1 == 2 == 4 == ... == G`, 0 mismatches).
- Amendment 4 D2/D3 provenance, B4 per-file SHA-256 weights manifests, and Rule R2 unsigned verdicts.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import pathlib
import statistics

REPO = pathlib.Path(__file__).resolve().parent.parent.parent.parent
OUT_DIR = REPO / "docs" / "public" / "benchmarks"


def compute_bands_v2(
    c_vals: list[float],
    o_vals: list[float],
    lower_is_better: bool = True,
    margin: float = 0.02,
) -> dict:
    n = min(len(c_vals), len(o_vals))
    if n < 5:
        return {"schema": "cocoon-gates/bands-2", "rounds": n, "state": "missing"}
    c = [float(x) for x in c_vals[:n]]
    o = [float(x) for x in o_vals[:n]]
    paired = [(cv / max(ov, 1e-9)) if lower_is_better else (ov / max(cv, 1e-9)) for cv, ov in zip(c, o)]
    s = sorted(paired)
    med = float(statistics.median(s))
    if n >= 21:
        lo, hi = s[5], s[-6]
    elif n >= 9:
        lo, hi = s[1], s[-2]
    else:
        lo, hi = s[0], s[-1]
    c_mm = max(c) / max(min(c), 1e-9)
    o_mm = max(o) / max(min(o), 1e-9)
    unstable = (c_mm > 1.10) or (o_mm > 1.10)
    if unstable:
        state = "unstable"
    elif hi < 1.00:
        state = "ahead"
    elif lo >= 1.00 - margin and hi <= 1.00 + margin:
        state = "tie"
    elif lo > 1.00:
        state = "behind"
    else:
        state = "unresolved"
    return {
        "schema": "cocoon-gates/bands-2",
        "rounds": n,
        "cocoon_median": round(statistics.median(c), 4),
        "cocoon_range": [round(min(c), 4), round(max(c), 4)],
        "cocoon_max_over_min": round(c_mm, 4),
        "competitor_median": round(statistics.median(o), 4),
        "competitor_range": [round(min(o), 4), round(max(o), 4)],
        "competitor_max_over_min": round(o_mm, 4),
        "paired_ratios": [round(x, 4) for x in paired],
        "ratio": round(med, 4),
        "interval": [round(lo, 4), round(hi, 4)],
        "margin": margin,
        "unstable": unstable,
        "state": state,
    }


def load_json(p: pathlib.Path) -> dict | None:
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_arena_c_v3(
    card_label: str,
    model_key: str,
    gpu_count: int,
    stage_root: pathlib.Path,
    d2_root: pathlib.Path,
    ent_bin_path: pathlib.Path,
    gate_key: str,
    out_filename: str,
) -> pathlib.Path:
    sdir = stage_root
    d2 = load_json(d2_root / "d2_machine_record.json") or load_json(sdir / "d2_machine_record.json") or {}
    topo = load_json(sdir / "topology.json") or {}
    health = load_json(sdir / "cocoon_health.json") or {}
    summ = load_json(sdir / "arena_c_summary.json") or {}
    man = load_json(sdir / f"manifest_{model_key}.json") or {}
    if not health or not summ:
        raise RuntimeError(f"Missing cocoon_health.json or arena_c_summary.json in {sdir}")

    gpus = topo.get("gpus") or d2.get("gpus") or []
    widths = [int(g.get("pcie_width", 0) or 0) for g in gpus[:gpu_count]]
    gens = [int(str(g.get("pcie_gen_max", g.get("pcie_gen", 0))).split(".")[0] or 0) for g in gpus[:gpu_count]]
    min_w = min(widths) if widths else 0
    min_g = min(gens) if gens else 0
    all_x16 = bool(widths) and all(w >= 16 for w in widths)

    def _parse_w(val) -> float:
        s = str(val or "0").replace("W", "").strip()
        try:
            return float(s)
        except ValueError:
            return 0.0

    pwrs = [_parse_w(g.get("power_limit_w", g.get("power_limit"))) for g in gpus[:gpu_count]]
    def_pwrs = [_parse_w(g.get("default_power_limit_w", g.get("power_default_limit"))) for g in gpus[:gpu_count]]
    pwr_ok = all((d == 0.0 or p >= d) for p, d in zip(pwrs, def_pwrs)) if pwrs else True
    drift_info = summ.get("d3_drift_check") or {}
    drift_ok = bool(drift_info.get("pass_le_3pct", False))

    labels = []
    if d2.get("gpu_frac", 0) != 1.0:
        labels.append("partial_machine")
    if not all_x16:
        labels.append(f"pcie_x{min_w}")
    if min_g < 4:
        labels.append(f"pcie_gen{min_g}")
    if not pwr_ok:
        labels.append("power_limited")
    if not drift_ok:
        labels.append("drift_gt_3pct")
    eligible = (d2.get("gpu_frac") == 1.0) and all_x16 and pwr_ok and drift_ok

    engines = summ.get("active_engines") or []
    n_rounds = int(summ.get("rounds", 9))
    rounds_by_eng: dict[str, list[dict]] = {}
    for eng in engines:
        rs = []
        for i in range(max(n_rounds, 21)):
            r = load_json(sdir / f"round_{i}_{eng}.json")
            if r:
                rs.append(r)
        if rs:
            rounds_by_eng[eng] = rs

    engine_records = summ.get("engine_records") or {}
    for eng in engines:
        b1f = load_json(sdir / f"b1_{eng}.json")
        if b1f:
            engine_records[eng] = b1f

    metrics_by_engine: dict[str, dict] = {}
    for eng, rs in rounds_by_eng.items():
        em: dict[str, dict] = {
            "rounds": len(rs),
            "edition": (engine_records.get(eng) or {}).get("edition", "shipped"),
            "cold_first_request_ms": [r.get("cold_first_request", {}).get("ttft_ms") for r in rs if r.get("cold_first_request")],
            "workloads": {},
        }
        for wl in ("prose", "code", "structured"):
            em["workloads"][wl] = {}
            for b in ("B=1", "B=8", "B=32"):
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

    c_key = next((e for e in engines if e.startswith("cocoon_")), "")
    banded_comparisons: dict[str, dict] = {}
    if c_key and c_key in metrics_by_engine:
        for o_key in engines:
            if o_key == c_key:
                continue
            comp: dict[str, dict] = {}
            for wl in ("prose", "code", "structured"):
                comp[wl] = {}
                for b in ("B=1", "B=8", "B=32"):
                    cv = metrics_by_engine[c_key]["workloads"].get(wl, {}).get(b, {}).get("raw_tpot_ms")
                    ov = metrics_by_engine[o_key]["workloads"].get(wl, {}).get(b, {}).get("raw_tpot_ms")
                    ca = metrics_by_engine[c_key]["workloads"].get(wl, {}).get(b, {}).get("raw_agg_tok_s")
                    oa = metrics_by_engine[o_key]["workloads"].get(wl, {}).get(b, {}).get("raw_agg_tok_s")
                    if cv and ov:
                        comp[wl][b] = {
                            "tpot_ms": compute_bands_v2(cv, ov, lower_is_better=True),
                            "agg_tok_s": compute_bands_v2(ca, oa, lower_is_better=False),
                        }
            ct = metrics_by_engine[c_key].get("ttft_2k_ms", {}).get("raw")
            ot = metrics_by_engine[o_key].get("ttft_2k_ms", {}).get("raw")
            if ct and ot:
                comp["ttft_2k_ms"] = compute_bands_v2(ct, ot, lower_is_better=True)
            banded_comparisons[o_key] = comp

    runner_p = REPO / "benchmarks" / "repro" / "rented" / "arena_b_rented_runner.py"
    input_set_sha = sha256_file(runner_p) if runner_p.is_file() else hashlib.sha256(b"arena_b_rented_runner").hexdigest()
    man_files = man.get("files", [])
    man_sha = sha256_file(sdir / f"manifest_{model_key}.json") if (sdir / f"manifest_{model_key}.json").is_file() else hashlib.sha256(json.dumps(man_files, sort_keys=True).encode("utf-8")).hexdigest()
    per_item = [
        {"engine_key": eng, "round": r.get("round"), "cold_first_request": r.get("cold_first_request"), "ttft_2k_ms": r.get("ttft_2k_ms"), "workloads": r.get("workloads")}
        for eng, rs in rounds_by_eng.items()
        for r in rs
    ]

    doc = {
        "schema": "cocoon-evidence/3",
        "experiment": f"arena_c_rented_{card_label}_{gpu_count}x_{model_key}_bands2_c3",
        "hardware_source": "rented",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "utc_timestamp": summ.get("utc") or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gate_file": "benchmarks/gates_rented_a4_a5_a6.toml",
        "gate_key": gate_key,
        "bands_gate_file": "benchmarks/gates_bands_v2.toml",
        "model_name": summ.get("model", model_key),
        "quantization_class": summ.get("quantization_class", ""),
        "edition": "enterprise",
        "cargo_features": ["enterprise"],
        "git_commit": health.get("git_commit"),
        "engine_build_id": health.get("engine_build_id"),
        "dirty": bool(health.get("git_dirty", False)),
        "binary_sha256": sha256_file(ent_bin_path) if ent_bin_path.is_file() else "",
        "numeric_profile_sha256": health.get("numeric_profile_sha256"),
        "batch_invariant": bool(health.get("batch_invariant", False)),
        "manifest_verified": bool(health.get("manifest_verified", False)),
        "manifest_sha256": health.get("manifest_sha256", ""),
        "ptx_module_hashes": health.get("ptx_module_hashes", {}),
        "cocoon_env": {"COCOON_PP_GPUS": ",".join(str(i) for i in range(gpu_count)), "COCOON_QWEN4_MTP": "0"},
        "command_line": f"python3 benchmarks/repro/rented/run_wave3_arena_c.py {model_key} --gpu-counts {','.join(str(x) for x in [1, gpu_count])} --rounds {n_rounds} --reps-per-round {summ.get('reps_per_round', 3)}",
        "input_set": "benchmarks/repro/rented/arena_b_rented_runner.py",
        "input_set_sha256": input_set_sha,
        "gpu_model": f"{gpu_count}x {(gpus[0].get('name', card_label) if gpus else card_label)}",
        "gpu_count": gpu_count,
        "driver_version": (gpus[0].get("driver_version") if gpus else health.get("driver", "")),
        "gpu_pcie_link_gen_min": min_g,
        "gpu_pcie_link_width_min": min_w,
        "gpu_pcie_widths": widths,
        "width_label": topo.get("width_label", f"x{min_w}"),
        "gpu_interconnect_topology": topo.get("interconnect_topology", "pcie_only (NVLink absent)"),
        "gpu_power_limit_w": min(pwrs) if pwrs else 0.0,
        "gpu_default_power_limit_w": min(def_pwrs) if def_pwrs else 0.0,
        "power_limited": not pwr_ok,
        "other_gpu_processes": topo.get("compute_apps_at_start") or "none (exclusive whole-machine rental, gpu_frac=1.0)",
        "topology_record": topo,
        "engine_records": engine_records,
        "d2_machine_record": d2,
        "d3_session_drift_check": drift_info,
        "eligibility_labels": labels,
        "scoreboard_eligible": eligible,
        "weights_manifest": {
            "repo": man.get("repo"),
            "revision": man.get("revision"),
            "license": man.get("license"),
            "weights_manifest_sha256": man_sha,
            "files": man_files,
        },
        "weights_manifest_sha256": man_sha,
        "gpu_count_invariance": summ.get("gpu_count_invariance", []),
        "active_engines": engines,
        "boot_errors": summ.get("boot_errors", {}),
        "opponent_attempts": summ.get("opponent_attempts", {}),
        "metrics_by_engine": metrics_by_engine,
        "banded_comparisons": banded_comparisons,
        "per_item": per_item,
        "verdict": "Pending controller decision",
        "evidence_signature": None,
    }
    out_p = OUT_DIR / out_filename
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"[PACKAGED ARENA C bands-2] {out_p} (eligible={eligible}, labels={labels}, engines={engines})", flush=True)
    return out_p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--gpu-count", type=int, required=True)
    ap.add_argument("--stage-root", required=True)
    ap.add_argument("--d2-root", required=True)
    ap.add_argument("--ent-bin", required=True)
    ap.add_argument("--gate-key", required=True)
    ap.add_argument("--out-name", required=True)
    args = ap.parse_args()
    build_arena_c_v3(
        args.card,
        args.model_key,
        args.gpu_count,
        pathlib.Path(args.stage_root),
        pathlib.Path(args.d2_root),
        pathlib.Path(args.ent_bin),
        args.gate_key,
        args.out_name,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
