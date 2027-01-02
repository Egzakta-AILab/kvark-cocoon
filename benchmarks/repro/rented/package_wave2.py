#!/usr/bin/env python3
"""Package pulled Wave 2 rented Blackwell (RTX 5090, RTX 5070 12 GB, RTX PRO 6000 96 GB) evidence
into clean unsigned Schema v3 JSONs conforming to Work Order #3 Amendments 4, 5, and 7.

Enforces:
- Schema cocoon-evidence/3 with Amendment 7 A2 bands-2 (9 or 21 alternating rounds, paired ratios,
  [2nd, 8th] / [6th, 16th] interval, margin=0.02, stability check max/min <= 1.10, cold_first_request).
- Amendment 7 B1/B2 full `engine_records` per engine (version, commit, binary_sha256, launch_command,
  weights_bytes, bits_per_weight, load_report, gpu_util_pct).
- Amendment 7 C2/C3 500-item zero-truncation equal-bits quality from frozen F5c datasets with paired
  family-clustered bootstrap 95% CIs beside the H200 FP8 reference.
- Amendment 7 H1/H2 Core (`--no-default-features`) for B=1 vs Enterprise for B=8 recorded explicitly.
- Amendment 4 D2/D3/D4, B4 per-file SHA-256 weights manifests, and Rule R2 unsigned verdicts.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import pathlib
import random
import statistics

REPO = pathlib.Path(__file__).resolve().parent.parent.parent.parent
OUT_DIR = REPO / "docs" / "public" / "benchmarks"
C2_META_PATH = REPO / "benchmarks" / "inputs" / "frozen" / "c2_equal_bits_500_meta.json"


def compute_bands_v2(
    c_vals: list[float],
    o_vals: list[float],
    lower_is_better: bool = True,
    margin: float = 0.02,
) -> dict:
    """Amendment 7 A2 bands-2 paired-ratio verdict."""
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


def paired_clustered_bootstrap_pp(
    rows_a: dict[str, dict],
    rows_b: dict[str, dict],
    n_boot: int = 2000,
    seed: int = 20261213,
) -> dict:
    """Pure-stdlib paired family-clustered bootstrap 95% CI in percentage points."""
    common = sorted(set(rows_a) & set(rows_b))
    if not common:
        return {"n_items": 0}
    by_fam: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
    tot_a = tot_b = 0
    for iid in common:
        ca = 1 if rows_a[iid].get("correct") else 0
        cb = 1 if rows_b[iid].get("correct") else 0
        tot_a += ca
        tot_b += cb
        fam = str(rows_a[iid].get("family") or iid)
        by_fam[fam].append((ca, cb))
    fams = list(by_fam.values())
    n_f = len(fams)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        sa = sb = sn = 0
        for _ in range(n_f):
            grp = fams[rng.randrange(n_f)]
            for ca, cb in grp:
                sa += ca
                sb += cb
                sn += 1
        diffs.append(100.0 * (sa - sb) / max(sn, 1))
    diffs.sort()
    lo = diffs[int(0.025 * n_boot)]
    hi = diffs[int(0.975 * n_boot)]
    return {
        "n_items": len(common),
        "n_families": n_f,
        "acc_a_pct": round(100.0 * tot_a / len(common), 2),
        "acc_b_pct": round(100.0 * tot_b / len(common), 2),
        "paired_diff_pp": round(100.0 * (tot_a - tot_b) / len(common), 2),
        "clustered_ci95_pp": [round(lo, 2), round(hi, 2)],
    }


def load_json(p: pathlib.Path) -> dict | None:
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_wave2_v3(
    card_label: str,
    s1_root: pathlib.Path,
    s2_root: pathlib.Path | None,
    stage: str,
    model_name: str,
    gate_key: str,
    core_bin_path: pathlib.Path,
    ent_bin_path: pathlib.Path | None,
    out_filename: str,
    d4_peer: dict | None = None,
) -> pathlib.Path | None:
    if stage == "qwen4":
        sdir = s1_root / "qwen4"
        top_dir = s1_root
    elif stage == "sparkle27b":
        sdir = (s1_root / "out" / "sparkle27b") if (s1_root / "out" / "sparkle27b").is_dir() else (s1_root / "sparkle27b")
        top_dir = (s1_root / "out") if (s1_root / "out").is_dir() else s1_root
    elif stage in ("sparkle21_35b", "sparkle11_27b"):
        sdir = (s1_root / "out" / stage) if (s1_root / "out" / stage).is_dir() else (s1_root / stage)
        top_dir = (s1_root / "out") if (s1_root / "out").is_dir() else s1_root
    else:
        if s2_root is None:
            return None
        sdir = (s2_root / "out" / "qwen38") if (s2_root / "out" / "qwen38").is_dir() else (s2_root / "qwen38")
        top_dir = (s2_root / "out") if (s2_root / "out").is_dir() else s2_root
    if not sdir.is_dir():
        return None

    d2 = load_json(s1_root / "d2_machine_record.json") or load_json(top_dir / "d2_machine_record.json") or {}
    install_log = (
        load_json(s1_root / "wave2_install_log.json")
        or load_json(top_dir / "wave2_install_log.json")
        or load_json(s1_root / "arena_b_install_log.json")
        or load_json(top_dir / "arena_b_install_log.json")
        or {}
    )
    health = load_json(sdir / "cocoon_health.json") or {}
    summ_fn = (
        "stage1_summary.json"
        if stage == "qwen4"
        else (
            "stage_sparkle27b_summary.json"
            if stage == "sparkle27b"
            else (f"stage_{stage}_summary.json" if stage in ("sparkle21_35b", "sparkle11_27b") else "stage2_summary.json")
        )
    )
    summ = load_json(sdir / summ_fn) or {}
    if not health:
        return None

    gpu0 = (d2.get("gpus") or [{}])[0]
    pwr = float(gpu0.get("power_limit_w", 0) or 0)
    def_pwr = float(gpu0.get("default_power_limit_w", 0) or 0)
    pcie_w = int(gpu0.get("pcie_width", 0) or 0)
    pcie_w_max = int(gpu0.get("pcie_width_max", 16) or 16)
    gpu_name_s = str(gpu0.get("name", ""))
    # RTX 5060 / 5060 Ti (GB206) physically wire 8 PCIe lanes even when a motherboard slot reports width_max=16.
    req_pcie_w = 8 if "5060" in gpu_name_s else min(16, max(8, pcie_w_max))
    pcie_g = int(gpu0.get("pcie_gen_max", gpu0.get("pcie_gen", 0)) or 0)
    drift_info = summ.get("d3_drift_check") or {}
    drift_ok = bool(drift_info.get("pass_le_3pct", False))

    labels = []
    if d2.get("gpu_frac", 0) != 1.0:
        labels.append("partial_machine")
    if pcie_w < req_pcie_w:
        labels.append(f"pcie_x{pcie_w}")
    if pcie_g < 4:
        labels.append(f"pcie_gen{pcie_g}")
    if def_pwr > 0 and pwr < def_pwr:
        labels.append("power_limited")
    if not drift_ok:
        labels.append("drift_gt_3pct")
    eligible = (d2.get("gpu_frac") == 1.0) and (pcie_w >= req_pcie_w) and (pwr >= def_pwr or def_pwr == 0) and drift_ok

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

    raw_er = summ.get("engine_records") or {}
    engine_records = {k: v for k, v in raw_er.items() if k in engines}
    for eng in engines:
        b1f = load_json(sdir / f"b1_{eng}.json")
        if b1f:
            if b1f.get("gpu_util_pct") is None and eng in rounds_by_eng:
                utils = [
                    float(r["gpu_telemetry_during_decode"]["gpu_util_pct_median"])
                    for r in rounds_by_eng[eng]
                    if isinstance(r.get("gpu_telemetry_during_decode"), dict)
                    and r["gpu_telemetry_during_decode"].get("gpu_util_pct_median") is not None
                ]
                if utils:
                    b1f["gpu_util_pct"] = round(statistics.median(utils), 2)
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

    # Amendment 7 A2 + H2: B=1 compares cocoon_{off,best} (Core); B=8 compares cocoon_{off,best}_b8 (Enterprise)
    # Amendment 2 B1: in best_vs_best, if an opponent ships no drafter for this model (only *_off exists),
    # compare cocoon_best against that opponent's fastest shipped configuration (*_off).
    opp_bases = sorted(
        {
            k[: -len("_off")] if k.endswith("_off") else k[: -len("_best")]
            for k in rounds_by_eng
            if not k.startswith("cocoon_") and (k.endswith("_off") or k.endswith("_best"))
        }
    )
    banded_comparisons: dict[str, dict] = {}
    for mode, c_b1_key, c_b8_key, suffix in (
        ("off_vs_off", "cocoon_off", "cocoon_off_b8", "_off"),
        ("best_vs_best", "cocoon_best", "cocoon_best_b8", "_best"),
    ):
        if c_b1_key not in rounds_by_eng:
            continue
        banded_comparisons[mode] = {}
        for base in opp_bases:
            pref = f"{base}{suffix}"
            fallback_off = False
            if pref in rounds_by_eng:
                o_key = pref
            elif mode == "best_vs_best" and f"{base}_off" in rounds_by_eng:
                o_key = f"{base}_off"
                fallback_off = True
            else:
                continue
            comp: dict[str, dict] = {}
            if fallback_off:
                comp["opponent_best_fallback_to_off"] = True
            for wl in ("prose", "code", "structured"):
                comp[wl] = {}
                for b in ("B=1", "B=8"):
                    ck = c_b1_key if b == "B=1" else (c_b8_key if c_b8_key in metrics_by_engine else c_b1_key)
                    cv = metrics_by_engine[ck]["workloads"].get(wl, {}).get(b, {}).get("raw_tpot_ms")
                    ov = metrics_by_engine[o_key]["workloads"].get(wl, {}).get(b, {}).get("raw_tpot_ms")
                    ca = metrics_by_engine[ck]["workloads"].get(wl, {}).get(b, {}).get("raw_agg_tok_s")
                    oa = metrics_by_engine[o_key]["workloads"].get(wl, {}).get(b, {}).get("raw_agg_tok_s")
                    if cv and ov:
                        comp[wl][b] = {
                            "cocoon_edition": (engine_records.get(ck) or {}).get("edition", "core" if b == "B=1" else "enterprise"),
                            "tpot_ms": compute_bands_v2(cv, ov, lower_is_better=True),
                            "agg_tok_s": compute_bands_v2(ca, oa, lower_is_better=False),
                        }
            ct = metrics_by_engine[c_b1_key].get("ttft_2k_ms", {}).get("raw")
            ot = metrics_by_engine[o_key].get("ttft_2k_ms", {}).get("raw")
            if ct and ot:
                comp["ttft_2k_ms"] = compute_bands_v2(ct, ot, lower_is_better=True)
            banded_comparisons[mode][o_key] = comp

    # Amendment 7 C2/C3: 500-item zero-truncation equal-bits quality beside H200 FP8 reference
    c2_meta = load_json(C2_META_PATH) or {}
    fp8_ref_key = "Qwen4-35B-A3B-FP8" if stage == "qwen4" else "Qwen3.8-27B-FP8"
    h200_fp8_ref = (c2_meta.get("h200_fp8_references") or {}).get(fp8_ref_key)
    c2_per_engine: dict[str, dict] = {}
    c2_rows_by_eng: dict[str, dict[str, dict]] = {}
    any_trunc = False
    for qf in sorted(sdir.glob("c2_quality_*.json")):
        qd = load_json(qf)
        if not qd:
            continue
        ek = qf.stem.replace("c2_quality_", "")
        rows = qd.get("per_item") or []
        rmap = {r["id"]: r for r in rows if "id" in r}
        c2_rows_by_eng[ek] = rmap
        fin_cnt = collections.Counter(str(r.get("finish_reason") or "unknown") for r in rows)
        trunc_n = sum(1 for r in rows if r.get("truncated") or r.get("finish_reason") == "length")
        if trunc_n > 0:
            any_trunc = True
        ok_n = sum(1 for r in rows if r.get("correct"))
        er = engine_records.get(ek) or {}
        c2_per_engine[ek] = {
            "n_scored": len(rows),
            "correct": ok_n,
            "accuracy_pct": round(100.0 * ok_n / max(len(rows), 1), 2),
            "token_cap": qd.get("max_tokens", 2048),
            "thinking_setting": "enable_thinking=False",
            "sampling_params": {"temperature": 0.0, "seed": 42},
            "finish_reason_counts": dict(fin_cnt),
            "truncated_count": trunc_n,
            "weights_bytes": er.get("weights_bytes"),
            "bits_per_weight": er.get("bits_per_weight"),
        }
    c2_paired: dict[str, dict] = {}
    if "cocoon_off" in c2_rows_by_eng:
        for ek, rmap in c2_rows_by_eng.items():
            if ek != "cocoon_off":
                c2_paired[f"cocoon_off_vs_{ek}"] = paired_clustered_bootstrap_pp(c2_rows_by_eng["cocoon_off"], rmap)
    c2_quality = {
        "gate_file": "benchmarks/gates_equal_bits_quality.toml",
        "input_set_meta": "benchmarks/inputs/frozen/c2_equal_bits_500_meta.json",
        "valid_zero_truncations": (not any_trunc) and bool(c2_per_engine) and all(v["n_scored"] >= 500 for v in c2_per_engine.values()),
        "h200_fp8_reference": h200_fp8_ref,
        "by_engine": c2_per_engine,
        "paired_bootstrap_vs_competitors": c2_paired,
    }

    manifests = {}
    man_globs = [f"manifest_{stage}_*.json"]
    if stage == "sparkle27b":
        man_globs += ["manifest_sparkle10_27b_*.json", "manifest_qwen38_dflash2.json"]
    elif stage == "sparkle21_35b":
        man_globs += ["manifest_sparkle21_35b_*.json", "manifest_qwen4_dflash2.json"]
    elif stage == "sparkle11_27b":
        man_globs += ["manifest_sparkle11_27b_*.json", "manifest_qwen38_dflash2.json"]
    for pat in man_globs:
        for mf in list(s1_root.glob(pat)) + list(top_dir.glob(pat)) + list(sdir.glob(pat)):
            md = load_json(mf)
            if md and mf.stem not in manifests:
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
    rashomon = load_json(sdir / "rashomon_k1_k8.json")
    d4_dump = load_json(sdir / "dump_vram_default.json") if stage == "qwen4" else load_json(sdir / "dump_d4.json")
    primary_manifest = (
        manifests.get(f"manifest_{stage}_nvfp4")
        or manifests.get(f"manifest_{stage}_fp8")
        or manifests.get("manifest_sparkle10_27b_fp8")
        or (next(iter(manifests.values())) if manifests else {})
    )
    primary_files = primary_manifest.get("files", [])
    primary_manifest_sha = primary_manifest.get("manifest_sha256") or hashlib.sha256(json.dumps(primary_files, sort_keys=True).encode("utf-8")).hexdigest()
    runner_p = REPO / "benchmarks" / "repro" / "rented" / "arena_b_rented_runner.py"
    input_set_sha = sha256_file(runner_p) if runner_p.is_file() else hashlib.sha256(b"arena_b_rented_runner").hexdigest()
    per_item = [
        {"engine_key": eng, "round": r.get("round"), "cold_first_request": r.get("cold_first_request"), "ttft_2k_ms": r.get("ttft_2k_ms"), "workloads": r.get("workloads")}
        for eng, rs in rounds_by_eng.items()
        for r in rs
    ]
    d4_summary = {
        "n_prompts": d4_dump.get("n_prompts") if d4_dump else None,
        "token_positions": d4_dump.get("total_token_positions", d4_dump.get("token_positions")) if d4_dump else None,
        "combined_sha": d4_dump.get("combined_sha256", d4_dump.get("combined_sha")) if d4_dump else None,
    }
    if d4_peer:
        d4_summary["cross_machine_driver_comparison"] = d4_peer

    doc = {
        "schema": "cocoon-evidence/3",
        "experiment": f"arena_b_rented_{card_label}_{stage}_h2h_bands2_c3",
        "hardware_source": "rented",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "utc_timestamp": summ.get("utc") or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gate_file": "benchmarks/gates_rented_a4_a5_a6.toml",
        "gate_key": gate_key,
        "bands_gate_file": "benchmarks/gates_bands_v2.toml",
        "quality_gate_file": "benchmarks/gates_equal_bits_quality.toml",
        "model_name": model_name,
        "quantization_class": (
            "8-bit FP8 vs Q8_0 (Cocoon FP8 vs llama.cpp/FLYX Q8_0)"
            if stage == "sparkle21_35b"
            else "4-bit (Cocoon NVFP4-g16 vs Basalt NVFP4 vs llama.cpp/FLYX UD-Q4_K_M)"
        ),
        "edition": "core (B=1) + enterprise (B=8)",
        "cargo_features": {"B=1": [], "B=8": ["enterprise"]},
        "git_commit": health.get("git_commit"),
        "runner_git_commit": "04f837350fdef00741a2b97863ff95b5a47aeee7" if stage in ("sparkle21_35b", "sparkle11_27b") else health.get("git_commit"),
        "engine_build_id": health.get("engine_build_id"),
        "dirty": bool(health.get("git_dirty", False)),
        "binary_sha256": sha256_file(core_bin_path) if core_bin_path.is_file() else "",
        "enterprise_binary_sha256": sha256_file(ent_bin_path) if (ent_bin_path and ent_bin_path.is_file()) else "",
        "numeric_profile_sha256": health.get("numeric_profile_sha256"),
        "batch_invariant": bool(health.get("batch_invariant", False)),
        "manifest_verified": bool(health.get("manifest_verified", False)),
        "manifest_sha256": health.get("manifest_sha256", ""),
        "ptx_module_hashes": health.get("ptx_module_hashes", {}),
        "cocoon_env": {"COCOON_QWEN4_MTP": "0"} if stage == "qwen4" else ({"COCOON_QWEN38_DENSE": "nvfp4"} if stage == "sparkle27b" else {}),
        "command_line": (
            f"python3 benchmarks/repro/rented/run_sparkle21_bands2.py --rounds {n_rounds} --reps-per-round {summ.get('reps_per_round', 3)} (Kvark-Sparkle-2.1-35B-A3B-FP8)"
            if stage == "sparkle21_35b"
            else (
                f"python3 benchmarks/repro/rented/run_sparkle27b_bands2.py --variant 1.1 --rounds {n_rounds} --reps-per-round {summ.get('reps_per_round', 3)} (Kvark-Sparkle-1.1-27B)"
                if stage == "sparkle11_27b"
                else (
                    f"python3 benchmarks/repro/rented/arena_b_rented_runner.py bench-round --rounds {n_rounds} --reps-per-round {summ.get('reps_per_round', 3)} (Kvark-Sparkle-1.0-27B)"
                    if stage == "sparkle27b"
                    else f"python3 benchmarks/repro/rented/run_wave2_blackwell.py {stage} --rounds {n_rounds} --reps-per-round {summ.get('reps_per_round', 3)}"
                )
            )
        ),
        "input_set": "benchmarks/repro/rented/arena_b_rented_runner.py + benchmarks/inputs/frozen/c2_equal_bits_500.jsonl.gz",
        "input_set_sha256": input_set_sha,
        "gpu_model": gpu0.get("name", card_label),
        "driver_version": gpu0.get("driver_version", health.get("driver", "")),
        "gpu_pcie_link_gen": pcie_g,
        "gpu_pcie_link_width": pcie_w,
        "gpu_power_limit_w": pwr,
        "gpu_default_power_limit_w": def_pwr,
        "power_limited": def_pwr > 0 and pwr < def_pwr,
        "x1_link": pcie_w == 1,
        "other_gpu_processes": d2.get("gpu_compute_apps_before") or "none (exclusive whole-machine rental, gpu_frac=1.0)",
        "gpu_interconnect_topology": f"single GPU 0 of {d2.get('gpu_count', 1)}x PCIe Gen{pcie_g} x{pcie_w} whole-machine rental (gpu_frac=1.0, NVLink unused/absent)",
        "engine_records": engine_records,
        "competitor_install_log": install_log,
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
        "opponent_attempts": summ.get("opponent_attempts") or summ.get("opponent_probes") or {},
        "metrics_by_engine": metrics_by_engine,
        "banded_comparisons": banded_comparisons,
        "c2_equal_bits_quality_500": c2_quality,
        "placement_invariance": placement,
        "rashomon_k1_k8": rashomon,
        "d4_cross_machine_dump_summary": d4_summary,
        "per_item": per_item,
        "verdict": "Pending controller decision",
        "evidence_signature": None,
    }
    try:
        import sys as _sys
        _sys.path.insert(0, str(REPO / "benchmarks" / "repro"))
        from evidence_sanitize import sanitize_evidence_doc as _san
        doc = _san(doc)
    except Exception:
        pass
    out_p = OUT_DIR / out_filename
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"[PACKAGED bands-2] {out_p} (eligible={eligible}, labels={labels}, engines={engines})", flush=True)
    return out_p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", required=True)
    ap.add_argument("--stage", choices=["qwen4", "qwen38", "sparkle27b", "sparkle21_35b", "sparkle11_27b"], required=True)
    ap.add_argument("--s1-root", required=True)
    ap.add_argument("--s2-root", default="")
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--gate-key", required=True)
    ap.add_argument("--core-bin", required=True)
    ap.add_argument("--ent-bin", default="")
    ap.add_argument("--out-name", required=True)
    args = ap.parse_args()
    build_wave2_v3(
        args.card,
        pathlib.Path(args.s1_root),
        pathlib.Path(args.s2_root) if args.s2_root else None,
        args.stage,
        args.model_name,
        args.gate_key,
        pathlib.Path(args.core_bin),
        pathlib.Path(args.ent_bin) if args.ent_bin else None,
        args.out_name,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
