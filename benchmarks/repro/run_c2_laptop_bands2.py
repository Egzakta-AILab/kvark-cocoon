#!/usr/bin/env python3
"""Work Order #3 Amendment 7 (A2/B1/B2/H2) Local 8 GB Laptop bands-2 H2H Runner (Schema v3).

Runs strictly alternating fresh-start rounds (default 9 rounds x 3 reps/metric) on the local
RTX 5070 8 GB Laptop GPU comparing Kvark Cocoon Core (`--no-default-features`, B=1) against
portable installs of llama.cpp, FLYX, Basalt, and Strata in both win modes (`spec=off` and
`spec=best`) on Qwen4-35B-A3B (4-bit), with full Amendment 7 B1 `engine_records`,
`cold_first_request`, GPU utilization sampling, weights manifest, and `cocoon-gates/bands-2`
paired intervals and states.

Strictly unsigned (`evidence_signature: null`, `verdict: "status: provisional"`, Rule R2).
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import hashlib
import json
import os
import pathlib
import statistics
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evidence_common as ec
import run_c2_laptop_h2h as c2


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sample_gpu_util_bg(stop_ev: threading.Event, out_samples: list[int], out_pwr: list[float]) -> None:
    # Single persistent nvidia-smi -l 1 pipe avoids 4x/sec Win32 CreateProcess + NVML lock stalls
    # during multi-threaded CPU+GPU hybrid decode while recording identical 1 Hz telemetry.
    proc = None
    try:
        proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=utilization.gpu,power.limit", "--format=csv,noheader,nounits", "-l", "1"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            if stop_ev.is_set():
                break
            parts = [p.strip() for p in line.split(",")]
            if parts and parts[0]:
                try:
                    out_samples.append(int(float(parts[0])))
                except Exception:
                    pass
            if len(parts) > 1 and parts[1]:
                try:
                    out_pwr.append(float(parts[1]))
                except Exception:
                    pass
    except Exception:
        pass
    finally:
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


def score_bands_v2(ours: list[float], theirs: list[float], margin: float = 0.02) -> dict:
    assert len(ours) == len(theirs) and len(ours) >= 5
    n = len(ours)
    paired = [o / t for o, t in zip(ours, theirs)]
    sp = sorted(paired)
    ratio = statistics.median(sp)
    if n >= 21:
        lo, hi = sp[5], sp[-6]
    elif n >= 9:
        lo, hi = sp[1], sp[-2]
    else:
        lo, hi = sp[0], sp[-1]
    o_stab = max(ours) / max(min(ours), 1e-12)
    t_stab = max(theirs) / max(min(theirs), 1e-12)
    unstable = (o_stab > 1.10) or (t_stab > 1.10)
    if unstable:
        state = "unstable"
    elif hi < 1.0:
        state = "ahead"
    elif lo >= (1.0 - margin) and hi <= (1.0 + margin):
        state = "tie"
    elif lo > 1.0:
        state = "behind"
    else:
        state = "unresolved"
    return {
        "schema": "cocoon-gates/bands-2",
        "rounds": n,
        "ours_median_ms": round(statistics.median(ours), 3),
        "theirs_median_ms": round(statistics.median(theirs), 3),
        "ours_median_tok_s": round(1000.0 / max(statistics.median(ours), 1e-9), 2),
        "theirs_median_tok_s": round(1000.0 / max(statistics.median(theirs), 1e-9), 2),
        "ratio": round(ratio, 4),
        "interval": [round(lo, 4), round(hi, 4)],
        "state": state,
        "ours_max_min": round(o_stab, 4),
        "theirs_max_min": round(t_stab, 4),
        "ours_rounds_ms": [round(x, 3) for x in ours],
        "theirs_rounds_ms": [round(x, 3) for x in theirs],
        "paired_ratios": [round(x, 4) for x in paired],
    }


def weights_bytes_for_spec(spec: dict, model_dir: pathlib.Path, w_manifest_bytes: int) -> tuple[int, float]:
    eng = spec["engine"]
    if eng == "cocoon":
        return w_manifest_bytes, round((w_manifest_bytes * 8.0) / 35.0e9, 2)
    mf = pathlib.Path(spec["model_file"])
    if eng in ("llama_cpp", "flyx"):
        tot = sum(p.stat().st_size for p in mf.parent.glob("*.gguf") if "dflash" not in p.name.lower())
        return tot, round((tot * 8.0) / 35.0e9, 2)
    if eng == "basalt":
        tot = mf.stat().st_size if mf.exists() else 0
        return tot, round((tot * 8.0) / 35.0e9, 2)
    if eng == "strata":
        tot = sum(p.stat().st_size for p in mf.parent.glob("*") if p.is_file() and p.suffix in (".strata", ".gguf"))
        return tot, round((tot * 8.0) / 35.0e9, 2)
    return 0, 4.0


def wait_gpu_cool(target_c: int, max_wait_s: float = 60.0) -> int | None:
    if target_c <= 0:
        return None
    deadline = time.time() + max_wait_s
    last_t = None
    while True:
        try:
            r = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                text=True,
                timeout=10,
            ).strip().splitlines()[0].strip()
            last_t = int(r)
            if last_t <= target_c:
                return last_t
        except Exception:
            return last_t
        if time.time() >= deadline:
            return last_t
        time.sleep(2.0)


def run_one_round_engine(
    spec: dict,
    prompts_by_cat: dict[str, list[str]],
    args,
    rnd: int,
    work_dir: pathlib.Path,
) -> dict:
    key = f"{spec['engine']}_{spec['mode']}"
    start_temp_c = wait_gpu_cool(getattr(args, "cool_to_temp", 0), getattr(args, "cool_max_s", 60.0))
    log_p = work_dir / f"r{rnd:02d}_{key}.log"
    t_spawn = time.perf_counter()
    with log_p.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(spec["cmd"], env=spec["env"], stdout=lf, stderr=subprocess.STDOUT)
        stop_ev = threading.Event()
        util_samples: list[int] = []
        pwr_samples: list[float] = []
        th = threading.Thread(target=sample_gpu_util_bg, args=(stop_ev, util_samples, pwr_samples), daemon=True)
        try:
            health, model_id = c2.wait_server_ready(args.port, proc, timeout_s=240.0)
            if spec["engine"] == "cocoon" and "git_commit" not in (health or {}):
                try:
                    health = c2.http_get_json(args.port, "/health", timeout=5.0)
                except Exception:
                    pass
            boot_s = time.perf_counter() - t_spawn
            cold = c2.sse_chat(args.port, model_id, "Reply with one word: ready.", 8, 0.0, 42)
            cold_start_s = time.perf_counter() - t_spawn
            gpu_st = c2.sample_gpu_state()
            th.start()

            cells: dict = {}
            for cat in ("code", "structured_tool", "prose"):
                prs = prompts_by_cat[cat][: args.reps_per_round]
                tpots = []
                ttfts = []
                for rep_idx, pr in enumerate(prs):
                    if spec["supports_reset_cache"]:
                        c2.http_post_empty(args.port, "/reset_prefix_cache")
                    res = c2.sse_chat(args.port, model_id, pr, args.max_new, 0.0, 42 + rep_idx)
                    tpots.append(float(res["tpot_ms"]))
                    ttfts.append(float(res["ttft_ms"]))
                med_tpot = statistics.median(tpots)
                med_ttft = statistics.median(ttfts)
                cells[f"greedy:{cat}:B1"] = {
                    "round_median_tpot_ms": round(med_tpot, 3),
                    "round_median_tok_s": round(1000.0 / max(med_tpot, 1e-6), 2),
                    "reps_tpot_ms": [round(x, 3) for x in tpots],
                    "round_median_ttft_ms": round(med_ttft, 2),
                }
            if not getattr(args, "skip_ttft_2k", False):
                long_2k_body = (
                    "Deterministic floating-point reduction order requires fixed tile shapes and "
                    "fixed accumulation trees across all batch sizes and concurrency waves. " * 95
                )
                tt2_vals = []
                for rep_idx in range(args.reps_per_round):
                    salt_id = rnd * 16 + rep_idx
                    pr_2k = (
                        f"Dossier #{salt_id:03d} (nonce-{(salt_id * 2654435761) & 0xffffffff:08x}):\n"
                        f"{long_2k_body}\n"
                        "Summarize the three core invariants in one concise sentence."
                    )
                    if spec["supports_reset_cache"]:
                        c2.http_post_empty(args.port, "/reset_prefix_cache")
                    res2k = c2.sse_chat(args.port, model_id, pr_2k, 16, 0.0, 100 + rep_idx)
                    tt2_vals.append(float(res2k["ttft_ms"]))
                med_tt2 = statistics.median(tt2_vals)
                cells["ttft_2k_ms"] = {
                    "round_median_ttft_ms": round(med_tt2, 2),
                    "reps_ttft_ms": [round(x, 2) for x in tt2_vals],
                }
            return {
                "status": "ok",
                "engine": spec["engine"],
                "mode": spec["mode"],
                "start_gpu_temp_c": start_temp_c,
                "boot_s": round(boot_s, 2),
                "cold_start_to_first_token_s": round(cold_start_s, 2),
                "cold_first_request": {
                    "ttft_ms": cold["ttft_ms"],
                    "wall_ms": cold["wall_ms"],
                    "n_tokens": cold["n_tokens"],
                },
                "gpu_under_load": gpu_st,
                "vram_used_mib": gpu_st.get("vram_used_mib"),
                "power_limit_w": round(statistics.median(pwr_samples), 1) if pwr_samples else gpu_st.get("power_limit_w"),
                "gpu_util_median_pct": round(statistics.median(util_samples), 1) if util_samples else None,
                "health": health if spec["engine"] == "cocoon" else {},
                "cells": cells,
            }
        except Exception as exc:
            return {
                "status": "failed",
                "engine": spec["engine"],
                "mode": spec["mode"],
                "error": str(exc)[:400],
            }
        finally:
            stop_ev.set()
            if th.is_alive():
                th.join(timeout=5.0)
            c2.kill_proc_tree(proc)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cocoon-bin", required=True)
    ap.add_argument("--cocoon-version", default="cycle3-r33-core")
    ap.add_argument("--nvme-direct", action="store_true")
    ap.add_argument("--model-dir", default=str(c2.REPO_ROOT / "models" / "Qwen4-35B-A3B-NVFP4"))
    ap.add_argument("--dflash2-dir", default=str(c2.REPO_ROOT / "models" / "Qwen4-35B-A3B-Dflash2"))
    ap.add_argument("--cocoon-dflash2-prec", default="auto")
    ap.add_argument("--mix-jsonl", default=str(c2.REPO_ROOT / "benchmarks" / "inputs" / "frozen" / "spec_mix_s0_short600.jsonl"))
    ap.add_argument("--ram-slots", type=int, default=10240)
    ap.add_argument("--port", type=int, default=18945)
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--reps-per-round", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--engines", default="cocoon,llama_cpp,flyx,basalt,strata")
    ap.add_argument("--cool-to-temp", type=int, default=0, help="Wait for GPU temp <= N C before each engine (fair thermal baseline)")
    ap.add_argument("--cool-max-s", type=float, default=60.0, help="Max seconds to wait for GPU cooldown per engine")
    ap.add_argument("--skip-ttft-2k", action="store_true", help="Skip salted cold 2K prompt TTFT measurement")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if sys.platform == "win32":
        try:
            # ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED prevents Windows from
            # throttling the laptop GPU down to 20 W idle during unattended overnight 9-round sweeps.
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)
        except Exception:
            pass

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir = out_path.parent / (out_path.stem + "_rounds")
    work_dir.mkdir(parents=True, exist_ok=True)

    wanted = [e.strip() for e in args.engines.split(",") if e.strip()]
    prompts_by_cat: dict[str, list[str]] = {"code": [], "structured_tool": [], "prose": []}
    for ln in pathlib.Path(args.mix_jsonl).read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        cat = obj.get("task_type")
        if cat in prompts_by_cat:
            prompts_by_cat[cat].append(obj["prompt"])

    # Build specs and adjust Cocoon Core command (no --max-batch for Core B=1 per Amendment 7 H2)
    specs_all = c2.build_engine_specs(args, work_dir)
    specs_by_key: dict[str, dict] = {}
    for sp in specs_all:
        if sp["engine"] not in wanted:
            continue
        if sp["engine"] == "cocoon":
            # Strip --max-batch 8 for Core B=1 binary
            cmd = []
            i = 0
            while i < len(sp["cmd"]):
                if sp["cmd"][i] == "--max-batch":
                    i += 2
                    continue
                cmd.append(sp["cmd"][i])
                i += 1
            sp["cmd"] = cmd
        specs_by_key[f"{sp['engine']}_{sp['mode']}"] = sp

    w_manifest = ec.compute_weights_manifest(args.model_dir)
    w_bytes = int(w_manifest.get("total_bytes") or sum(int(f.get("bytes", 0)) for f in w_manifest.get("files", [])))
    bin_shas = {
        k: (c2.sha256_file(pathlib.Path(sp["binary"])) if pathlib.Path(sp["binary"]).exists() else "")
        for k, sp in specs_by_key.items()
    }

    base_order = []
    for mode in ("off", "best"):
        for eng in wanted:
            k = f"{eng}_{mode}"
            if k in specs_by_key:
                base_order.append(k)

    rounds_data: list[dict] = []
    for rnd in range(args.rounds):
        rfile = work_dir / f"round_{rnd:02d}.json"
        if rfile.is_file():
            rd = json.loads(rfile.read_text(encoding="utf-8"))
            rounds_data.append(rd)
            print(f"[RESUME] round {rnd + 1}/{args.rounds} loaded", flush=True)
            continue
        order = list(base_order) if (rnd % 2 == 0) else list(reversed(base_order))
        print(f"\n=== Laptop bands-2 Round {rnd + 1}/{args.rounds} order={order} ===", flush=True)
        rd = {"round": rnd, "order": order, "utc": utc_now(), "results": {}}
        for k in order:
            res = run_one_round_engine(specs_by_key[k], prompts_by_cat, args, rnd, work_dir)
            rd["results"][k] = res
            if res.get("status") == "ok":
                c_code = res["cells"]["greedy:code:B1"]["round_median_tok_s"]
                c_prose = res["cells"]["greedy:prose:B1"]["round_median_tok_s"]
                tt2_s = ""
                if "ttft_2k_ms" in res["cells"]:
                    tt2_s = f" | ttft2k={res['cells']['ttft_2k_ms']['round_median_ttft_ms']:6.1f}ms"
                print(
                    f"  [R{rnd + 1} {k:14s}] code={c_code:6.2f} tok/s | prose={c_prose:6.2f} tok/s{tt2_s} | "
                    f"boot={res['boot_s']:.1f}s | vram={res['vram_used_mib']} MiB | pwr={res['power_limit_w']}W",
                    flush=True,
                )
            else:
                print(f"  [R{rnd + 1} {k:14s}] FAILED: {res.get('error')}", flush=True)
        rfile.write_text(json.dumps(rd, indent=2) + "\n", encoding="utf-8")
        rounds_data.append(rd)

    # Aggregate per-engine summaries, B1 engine_records, and bands-2 comparisons
    runs_summary: dict = {}
    engine_records: dict = {}
    cocoon_health: dict = {}
    gpu_pwr_vals: list[float] = []
    gpu_def_pwr = 55.0
    gpu_model = "NVIDIA GeForce RTX 5070 Laptop GPU"
    driver_ver = ""
    pcie_gen = 5
    pcie_width = 8

    for k, sp in specs_by_key.items():
        ok_rds = [r["results"][k] for r in rounds_data if (r["results"].get(k) or {}).get("status") == "ok"]
        if not ok_rds:
            runs_summary[k] = {"status": "failed", "ok_rounds": 0}
            continue
        if k.startswith("cocoon_") and (not cocoon_health or k == "cocoon_off"):
            for x in ok_rds:
                h = x.get("health") or {}
                if h.get("git_commit") and h.get("numeric_profile_sha256"):
                    cocoon_health = h
                    break
        cells_agg = {}
        for cat in ("code", "structured_tool", "prose"):
            ck = f"greedy:{cat}:B1"
            vals = [float(x["cells"][ck]["round_median_tpot_ms"]) for x in ok_rds]
            ttfts = [float(x["cells"][ck]["round_median_ttft_ms"]) for x in ok_rds]
            med = statistics.median(vals)
            cells_agg[ck] = {
                "rounds": len(vals),
                "median_tpot_ms": round(med, 3),
                "range_tpot_ms": round(max(vals) - min(vals), 3),
                "median_tok_s": round(1000.0 / max(med, 1e-6), 2),
                "median_ttft_ms": round(statistics.median(ttfts), 2),
                "round_tpots_ms": [round(x, 3) for x in vals],
            }
        if all("ttft_2k_ms" in x["cells"] for x in ok_rds):
            t2_vals = [float(x["cells"]["ttft_2k_ms"]["round_median_ttft_ms"]) for x in ok_rds]
            cells_agg["ttft_2k_ms"] = {
                "rounds": len(t2_vals),
                "median_ttft_ms": round(statistics.median(t2_vals), 2),
                "range_ttft_ms": round(max(t2_vals) - min(t2_vals), 2),
                "round_ttft_ms": [round(x, 2) for x in t2_vals],
            }
        vrams = [float(x["vram_used_mib"]) for x in ok_rds if x.get("vram_used_mib") is not None]
        utils = [float(x["gpu_util_median_pct"]) for x in ok_rds if x.get("gpu_util_median_pct") is not None]
        pwrs = [float(x["power_limit_w"]) for x in ok_rds if x.get("power_limit_w") is not None]
        gpu_pwr_vals.extend(pwrs)
        g0 = ok_rds[0].get("gpu_under_load") or {}
        if g0.get("gpu_name"):
            gpu_model = g0["gpu_name"]
        if g0.get("driver_version"):
            driver_ver = g0["driver_version"]
        if g0.get("power_default_limit_w"):
            gpu_def_pwr = float(g0["power_default_limit_w"])
        try:
            pcie_gen = int(g0.get("pcie_gen") or pcie_gen)
            pcie_width = int(g0.get("pcie_width") or pcie_width)
        except Exception:
            pass

        wb, bpw = weights_bytes_for_spec(sp, pathlib.Path(args.model_dir), w_bytes)
        vram_med = int(statistics.median(vrams)) if vrams else None
        util_med = round(statistics.median(utils), 1) if utils else None
        runs_summary[k] = {
            "status": "ok",
            "ok_rounds": len(ok_rds),
            "engine": sp["engine"],
            "mode": sp["mode"],
            "version": sp["version"],
            "quant": sp["quant"],
            "binary_sha256": bin_shas[k],
            "boot_s": round(statistics.median([float(x["boot_s"]) for x in ok_rds]), 2),
            "cold_start_to_first_token_s": round(statistics.median([float(x["cold_start_to_first_token_s"]) for x in ok_rds]), 2),
            "gpu_under_load": g0,
            "cells": cells_agg,
        }
        engine_records[k] = {
            "engine": sp["engine"],
            "mode": sp["mode"],
            "edition": "core" if sp["engine"] == "cocoon" else sp["engine"],
            "version": sp["version"],
            "binary_sha256": bin_shas[k],
            "launch_command": " ".join(sp["cmd"]),
            "weights_bytes": wb,
            "bits_per_weight": bpw,
            "vram_used_mib": vram_med,
            "gpu_util_pct": util_med,
            "load_report": {
                "placement": "tiered_8gb_vram_ram",
                "vram_used_mib": vram_med,
                "gpu_util_median_pct": util_med,
                "quant": sp["quant"],
            },
        }

    bands_v2: dict = {"off_vs_off": {}, "best_vs_best": {}}
    state_counts = {"ahead": 0, "tie": 0, "behind": 0, "unresolved": 0, "unstable": 0}
    for wm, suf in (("off_vs_off", "off"), ("best_vs_best", "best")):
        ck_ours = f"cocoon_{suf}"
        if (runs_summary.get(ck_ours) or {}).get("status") != "ok":
            continue
        for comp in wanted:
            if comp == "cocoon":
                continue
            ck_theirs = f"{comp}_{suf}"
            if (runs_summary.get(ck_theirs) or {}).get("status") != "ok":
                continue
            bands_v2[wm][comp] = {}
            for cat in ("code", "structured_tool", "prose"):
                cell_k = f"greedy:{cat}:B1"
                o_r = runs_summary[ck_ours]["cells"][cell_k]["round_tpots_ms"]
                t_r = runs_summary[ck_theirs]["cells"][cell_k]["round_tpots_ms"]
                if len(o_r) >= 5 and len(o_r) == len(t_r):
                    sc = score_bands_v2(o_r, t_r)
                    bands_v2[wm][comp][cell_k] = sc
                    state_counts[sc["state"]] = state_counts.get(sc["state"], 0) + 1
            if "ttft_2k_ms" in runs_summary[ck_ours]["cells"] and "ttft_2k_ms" in runs_summary[ck_theirs]["cells"]:
                o_t2 = runs_summary[ck_ours]["cells"]["ttft_2k_ms"]["round_ttft_ms"]
                t_t2 = runs_summary[ck_theirs]["cells"]["ttft_2k_ms"]["round_ttft_ms"]
                if len(o_t2) >= 5 and len(o_t2) == len(t_t2):
                    sc2 = score_bands_v2(o_t2, t_t2)
                    bands_v2[wm][comp]["ttft_2k_ms"] = sc2
                    state_counts[sc2["state"]] = state_counts.get(sc2["state"], 0) + 1

    eff_pwr = round(statistics.median(gpu_pwr_vals), 1) if gpu_pwr_vals else gpu_def_pwr
    power_limited = eff_pwr < (gpu_def_pwr - 0.5)
    d2_rec = {
        "schema": "cocoon-d2/machine-record-v2",
        "utc": utc_now(),
        "gpu_count": 1,
        "gpu_frac": 1.0,
        "gpu_model": gpu_model,
        "driver_version": driver_ver,
        "gpu_pcie_link_gen": pcie_gen,
        "gpu_pcie_link_width": pcie_width,
        "gpu_power_limit_w": eff_pwr,
        "gpu_default_power_limit_w": gpu_def_pwr,
        "power_limited": power_limited,
        "cool_to_temp_c": getattr(args, "cool_to_temp", 0),
    }
    doc = {
        "schema": "cocoon-evidence/3",
        "experiment": "c2_laptop_rtx5070_8gb_bands2_c3",
        "bands_schema": "cocoon-gates/bands-2",
        "bands_gate_file": "benchmarks/gates_bands_v2.toml",
        "rounds": args.rounds,
        "reps_per_round": args.reps_per_round,
        "model_name": "Qwen4-35B-A3B-NVFP4",
        "model_path": str(args.model_dir),
        "edition": "core",
        "git_commit": cocoon_health.get("git_commit", ""),
        "engine_build_id": cocoon_health.get("engine_build_id", ""),
        "dirty": bool(cocoon_health.get("dirty", cocoon_health.get("git_dirty", False))),
        "binary_sha256": bin_shas.get("cocoon_off", ""),
        "numeric_profile_sha256": cocoon_health.get("numeric_profile_sha256", ""),
        "ptx_module_hashes": cocoon_health.get("ptx_module_hashes", {}),
        "batch_invariant": bool(cocoon_health.get("batch_invariant", False)),
        "cocoon_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("COCOON_") and not k.startswith("COCOON_ARENA_B_TOOLS")},
        "command_line": "python3 benchmarks/repro/run_c2_laptop_bands2.py " + " ".join(sys.argv[1:]),
        "input_set_sha256": c2.sha256_file(pathlib.Path(args.mix_jsonl)),
        "weights_manifest": w_manifest,
        "weights_manifest_sha256": w_manifest["weights_manifest_sha256"],
        "gpu_model": gpu_model,
        "driver_version": driver_ver,
        "gpu_pcie_link_gen": pcie_gen,
        "gpu_pcie_link_width": pcie_width,
        "gpu_power_limit_w": eff_pwr,
        "gpu_default_power_limit_w": gpu_def_pwr,
        "power_limited": power_limited,
        "gpu_frac": 1.0,
        "d2_machine_record": d2_rec,
        "scoreboard_eligible": not power_limited,
        "other_gpu_processes": [],
        "engine_records": engine_records,
        "runs": runs_summary,
        "bands_v2": bands_v2,
        "bands_v2_state_counts": state_counts,
        "per_item": rounds_data,
        "evidence_signature": None,
        "verdict": "status: provisional",
        "utc_timestamp": utc_now(),
    }
    try:
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        from evidence_sanitize import sanitize_evidence_doc as _san
        doc = _san(doc)
    except Exception:
        pass
    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    if sys.platform == "win32":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        except Exception:
            pass
    print(f"\n=== DONE Laptop bands-2 -> {out_path} ===", flush=True)
    print("STATE COUNTS:", state_counts, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
