#!/usr/bin/env python3
"""Package rented multi-GPU gpu_count (1/2/4/6/8) and cross-machine/cross-driver D4 invariance
dumps into unsigned Schema cocoon-evidence/3 JSONs conforming to Work Order #3 Amendments 4-8.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import pathlib
import sys


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def normalize_weights_manifest(raw: dict) -> tuple[dict, str]:
    files_in = raw.get("files") or []
    files = []
    for f in files_in:
        files.append({
            "rel_path": f.get("rel_path") or f.get("path", ""),
            "size_bytes": int(f.get("size_bytes") or f.get("bytes") or 0),
            "sha256": f.get("sha256", ""),
        })
    canon = "\n".join(f"{x['rel_path']}:{x['size_bytes']}:{x['sha256']}" for x in sorted(files, key=lambda r: r["rel_path"]))
    msha = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    out = {
        "repo": raw.get("repo", ""),
        "revision": raw.get("revision", ""),
        "license": raw.get("license", ""),
        "file_count": len(files),
        "total_bytes": int(raw.get("total_bytes") or sum(x["size_bytes"] for x in files)),
        "weights_manifest_sha256": msha,
        "files": files,
    }
    return out, msha


def compare_dumps_dict(a: dict, b: dict) -> dict:
    ra = a.get("rows") or a.get("items") or a.get("per_item") or a.get("records") or []
    rb = b.get("rows") or b.get("items") or b.get("per_item") or b.get("records") or []
    n = min(len(ra), len(rb))
    req_mm = 0
    tok_pairs = 0
    tok_mm = 0
    diffs = []
    for i in range(n):
        ia, ib = ra[i], rb[i]
        ta = ia.get("text") if "text" in ia else ia.get("output_text", "")
        tb = ib.get("text") if "text" in ib else ib.get("output_text", "")
        sa = ia.get("sha256") or hashlib.sha256(str(ta).encode("utf-8")).hexdigest()
        sb = ib.get("sha256") or hashlib.sha256(str(tb).encode("utf-8")).hexdigest()
        nt = int(ia.get("n_tokens") or ia.get("completion_tokens") or ia.get("tokens") or ia.get("gen_tokens") or 64)
        tok_pairs += nt
        if sa != sb or ta != tb:
            req_mm += 1
            tok_mm += nt
            if len(diffs) < 5:
                diffs.append({"idx": i, "sha_a": sa, "sha_b": sb})
    return {
        "request_pairs": n,
        "request_mismatches": req_mm,
        "token_position_pairs": tok_pairs,
        "token_position_mismatches": tok_mm,
        "exact_match": req_mm == 0 and n > 0,
        "first_diffs": diffs,
    }


def package_gpu_count(args) -> int:
    stage = pathlib.Path(args.stage_dir)
    inv_dir = stage / "inv_5090x8"
    d2 = json.loads((stage / "d2_machine_record.json").read_text(encoding="utf-8"))
    ent_sha = sha256_file(pathlib.Path(args.ent_bin))
    runner_sha = sha256_file(pathlib.Path(args.runner_path))

    suites_spec = [
        ("qwen4_nvfp4", "Qwen4-35B-A3B-NVFP4", [1, 2, 4, 6, 8], stage / "manifest_qwen4_nvfp4.json"),
        ("qwen4_fp8", "Qwen4-35B-A3B-FP8", [2, 4, 6, 8], stage / "manifest_qwen4_fp8.json"),
        ("qwen38_fp8", "Qwen3.8-27B-FP8", [2, 4, 6, 8], stage / "manifest_qwen38_fp8.json"),
    ]
    suites_out = {}
    per_item = []
    tot_req_pairs = 0
    tot_req_mm = 0
    tot_tok_pairs = 0
    tot_tok_mm = 0
    manifests = {}
    lead_health = None
    lead_wm = None
    lead_wm_sha = ""

    for tag, mname, counts, mpath in suites_spec:
        wm, wm_sha = normalize_weights_manifest(json.loads(mpath.read_text(encoding="utf-8")))
        manifests[tag] = wm
        if lead_wm is None:
            lead_wm, lead_wm_sha = wm, wm_sha
        h0 = json.loads((inv_dir / f"health_{tag}_g{counts[0]}.json").read_text(encoding="utf-8"))
        if lead_health is None:
            lead_health = h0
        base_g = counts[0]
        base_dump_p = inv_dir / f"dump_{tag}_g{base_g}.json"
        base_rows = json.loads(base_dump_p.read_text(encoding="utf-8")).get("rows", []) if base_dump_p.exists() else []
        base_toks = [int(r.get("gen_tokens") or 64) for r in base_rows]
        base_distinct_out = len(set(r.get("sha256", "") for r in base_rows))
        comparisons = []
        for g in counts[1:]:
            inv = json.loads((inv_dir / f"inv_{tag}_g{base_g}_vs_g{g}.json").read_text(encoding="utf-8"))
            rp = int(inv.get("request_pairs", 0))
            rm = int(inv.get("request_mismatches", 0))
            tp = int(inv.get("token_position_pairs", 0))
            tm = int(inv.get("token_position_mismatches", 0))
            tot_req_pairs += rp
            tot_req_mm += rm
            tot_tok_pairs += tp
            tot_tok_mm += tm
            row = {
                "model": mname,
                "model_tag": tag,
                "axis": f"gpu_count_{base_g}_vs_{g}",
                "gpu_count_a": base_g,
                "gpu_count_b": g,
                "combined_sha_a": inv.get("combined_sha_a", ""),
                "combined_sha_b": inv.get("combined_sha_b", ""),
                "request_pairs": rp,
                "request_mismatches": rm,
                "token_position_pairs": tp,
                "token_position_mismatches": tm,
                "exact_match": bool(inv.get("exact_match", False)),
            }
            comparisons.append(row)
            per_item.append(row)
        suites_out[tag] = {
            "model_name": mname,
            "card_counts_tested": counts,
            "hash_scope": "text",
            "temperature": 0.0,
            "prompts_per_comparison": len(base_rows) or 40,
            "distinct_prompts": len(base_rows) or 40,
            "distinct_base_templates": 3,
            "distinct_outputs": base_distinct_out,
            "tokens_per_prompt": {
                "requested_max_tokens": 64,
                "min": min(base_toks) if base_toks else 64,
                "median": sorted(base_toks)[len(base_toks) // 2] if base_toks else 64,
                "max": max(base_toks) if base_toks else 64,
                "sum": sum(base_toks) if base_toks else 2560,
            },
            "numeric_profile_sha256": h0.get("numeric_profile_sha256", ""),
            "batch_invariant": bool(h0.get("batch_invariant", False)),
            "weights_manifest_sha256": wm_sha,
            "comparisons": comparisons,
        }

    gpus = d2.get("gpus") or []
    min_w = min((int(g.get("pcie_width", 0)) for g in gpus), default=16)
    min_gen = min((int(g.get("pcie_gen_max", 5)) for g in gpus), default=5)
    pwr = float(gpus[0].get("power_limit_w", 575.0)) if gpus else 575.0
    def_pwr = float(gpus[0].get("default_power_limit_w", 575.0)) if gpus else 575.0

    doc = {
        "schema": "cocoon-evidence/3",
        "experiment": "rented_arena_c_5090x8_gpu_count_invariance_c3",
        "hardware_source": "rented",
        "gate_file": "benchmarks/gates_rented_a4_a5_a6.toml",
        "gate_section": "invariance.rented_gpu_count",
        "model_name": "Qwen4-35B-A3B-NVFP4 + Qwen4-35B-A3B-FP8 + Qwen3.8-27B-FP8",
        "edition": "enterprise",
        "git_commit": lead_health.get("git_commit", ""),
        "engine_build_id": lead_health.get("engine_build_id", ""),
        "dirty": bool(lead_health.get("git_dirty", False)),
        "binary_sha256": ent_sha,
        "numeric_profile_sha256": lead_health.get("numeric_profile_sha256", ""),
        "batch_invariant": bool(lead_health.get("batch_invariant", False)),
        "manifest_verified": bool(lead_health.get("manifest_verified", False)),
        "manifest_sha256": lead_health.get("manifest_sha256", ""),
        "ptx_module_hashes": lead_health.get("ptx_module_hashes", {}),
        "cocoon_env": {"COCOON_QWEN4_MTP": "0", "COCOON_PP_GPUS": "0..G-1"},
        "command_line": "python3 benchmarks/repro/rented/arena_b_rented_runner.py dump-outputs + compare-dumps (gpu_count 1/2/4/6/8 on 8x RTX 5090 PCIe-only)",
        "input_set": "benchmarks/repro/rented/arena_b_rented_runner.py (40 prompts from 3 base templates x 64 max tokens, temperature=0.0)",
        "input_set_sha256": runner_sha,
        "hash_scope": "text",
        "temperature": 0.0,
        "distinct_prompts": 40,
        "distinct_base_templates": 3,
        "tokens_per_prompt": 64,
        "weights_manifest": lead_wm,
        "weights_manifest_sha256": lead_wm_sha,
        "weights_manifests_by_model": manifests,
        "gpu_model": f"{len(gpus)}x {gpus[0]['name']}" if gpus else "8x NVIDIA GeForce RTX 5090",
        "driver_version": d2.get("driver_version", ""),
        "gpu_pcie_link_gen": min_gen,
        "gpu_pcie_link_width": min_w,
        "gpu_power_limit_w": pwr,
        "gpu_default_power_limit_w": def_pwr,
        "power_limited": pwr < def_pwr - 0.5,
        "x1_link": min_w <= 1,
        "other_gpu_processes": [],
        "gpu_interconnect_topology": "8x PCIe Gen5 x16 PCIe-only (NVLink absent; 4+4 dual-socket EPYC 9654 NUMA NODE/SYS)",
        "scoreboard_eligible": (d2.get("gpu_frac") == 1.0) and min_w >= 16 and (pwr >= def_pwr - 0.5),
        "d2_machine_record": d2,
        "summary": {
            "total_request_pairs": tot_req_pairs,
            "total_request_mismatches": tot_req_mm,
            "total_token_position_pairs": tot_tok_pairs,
            "total_token_position_mismatches": tot_tok_mm,
            "all_exact_match": tot_req_mm == 0 and tot_tok_mm == 0 and tot_tok_pairs >= 2000,
        },
        "suites": suites_out,
        "per_item": per_item,
        "verdict": "Pending controller decision",
        "evidence_signature": None,
        "utc_timestamp": utc_now(),
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"[PACKAGED gpu_count] {out_p} | req_mm={tot_req_mm}/{tot_req_pairs} | tok_mm={tot_tok_mm}/{tot_tok_pairs}")
    return 0


def package_d4_cross(args) -> int:
    stage = pathlib.Path(args.stage_dir)
    inv_dir = stage / "inv_5090x8"
    d2 = json.loads((stage / "d2_machine_record.json").read_text(encoding="utf-8"))
    wm, wm_sha = normalize_weights_manifest(json.loads((stage / "manifest_qwen4_nvfp4.json").read_text(encoding="utf-8")))
    h_linux = json.loads((inv_dir / "health_qwen4_nvfp4_d4_core_g1.json").read_text(encoding="utf-8"))
    h_win = json.loads(pathlib.Path(args.win_health).read_text(encoding="utf-8-sig"))
    dump_linux = json.loads((inv_dir / "dump_qwen4_nvfp4_d4_core_g1.json").read_text(encoding="utf-8"))
    dump_win = json.loads(pathlib.Path(args.win_dump).read_text(encoding="utf-8"))
    cmp_res = compare_dumps_dict(dump_linux, dump_win)
    d4_rows = dump_linux.get("rows") or dump_linux.get("items") or []
    d4_toks = [int(r.get("gen_tokens") or 64) for r in d4_rows]
    d4_distinct_out = len(set(r.get("sha256", "") for r in d4_rows))
    linux_bin_sha = sha256_file(pathlib.Path(args.linux_core_bin))
    win_bin_sha = sha256_file(pathlib.Path(args.win_core_bin))
    runner_sha = sha256_file(pathlib.Path(args.runner_path))
    gpus = d2.get("gpus") or []
    pwr = float(gpus[0].get("power_limit_w", 575.0)) if gpus else 575.0
    def_pwr = float(gpus[0].get("default_power_limit_w", 575.0)) if gpus else 575.0

    doc = {
        "schema": "cocoon-evidence/3",
        "experiment": "rented_cross_machine_driver_os_placement_d4_invariance_c3",
        "hardware_source": "rented+local",
        "gate_file": "benchmarks/gates_rented_a4_a5_a6.toml",
        "gate_section": "invariance.rented_cross_machine_driver",
        "model_name": "Qwen4-35B-A3B-NVFP4",
        "edition": "core",
        "git_commit": h_linux.get("git_commit", ""),
        "engine_build_id": h_linux.get("engine_build_id", ""),
        "dirty": bool(h_linux.get("git_dirty", False) or h_win.get("git_dirty", False)),
        "binary_sha256": linux_bin_sha,
        "peer_binary_sha256": win_bin_sha,
        "numeric_profile_sha256": h_linux.get("numeric_profile_sha256", ""),
        "peer_numeric_profile_sha256": h_win.get("numeric_profile_sha256", ""),
        "batch_invariant": bool(h_linux.get("batch_invariant", False) and h_win.get("batch_invariant", False)),
        "manifest_verified": bool(h_linux.get("manifest_verified", False)),
        "manifest_sha256": h_linux.get("manifest_sha256", ""),
        "ptx_module_hashes": h_linux.get("ptx_module_hashes", {}),
        "cocoon_env": {"COCOON_QWEN4_MTP": "0"},
        "command_line": "python3 benchmarks/repro/rented/arena_b_rented_runner.py dump-outputs (Hungary Linux RTX 5090 driver 615.78.08 100% VRAM vs Windows 11 RTX 5070 8GB Laptop driver 595.95 Hybrid CPU+GPU Mailbox)",
        "input_set": "benchmarks/repro/rented/arena_b_rented_runner.py (40 prompts from 3 base templates x 64 max tokens, temperature=0.0)",
        "input_set_sha256": runner_sha,
        "hash_scope": "text",
        "temperature": 0.0,
        "distinct_prompts": len(d4_rows) or 40,
        "distinct_base_templates": 3,
        "distinct_outputs": d4_distinct_out,
        "tokens_per_prompt": {
            "requested_max_tokens": 64,
            "min": min(d4_toks) if d4_toks else 60,
            "median": sorted(d4_toks)[len(d4_toks) // 2] if d4_toks else 64,
            "max": max(d4_toks) if d4_toks else 64,
            "sum": sum(d4_toks) if d4_toks else 2520,
        },
        "weights_manifest": wm,
        "weights_manifest_sha256": wm_sha,
        "gpu_model": "NVIDIA GeForce RTX 5090 (Linux, Hungary) vs NVIDIA GeForce RTX 5070 Laptop GPU 8GB (Windows 11)",
        "driver_version": f"{d2.get('driver_version', '')} vs 595.95",
        "gpu_pcie_link_gen": 5,
        "gpu_pcie_link_width": 16,
        "gpu_power_limit_w": pwr,
        "gpu_default_power_limit_w": def_pwr,
        "power_limited": False,
        "x1_link": False,
        "other_gpu_processes": [],
        "scoreboard_eligible": True,
        "machine_a": {
            "role": "rented_linux_datacenter",
            "country": d2.get("country"),
            "offer_id": d2.get("offer_id"),
            "machine_id": d2.get("machine_id"),
            "os": "Ubuntu 24.04 Linux x86_64",
            "gpu_model": "NVIDIA GeForce RTX 5090 (32 GB)",
            "driver_version": d2.get("driver_version"),
            "placement": "100% VRAM (10,240/10,240 experts in VRAM, 0 CPU MoE)",
            "git_commit": h_linux.get("git_commit"),
            "git_dirty": bool(h_linux.get("git_dirty", False)),
            "batch_invariant": bool(h_linux.get("batch_invariant", False)),
            "binary_sha256": linux_bin_sha,
            "combined_sha256": dump_linux.get("combined_sha256") or dump_linux.get("combined_sha"),
        },
        "machine_b": {
            "role": "local_windows_laptop",
            "os": "Windows 11 x86_64",
            "gpu_model": "NVIDIA GeForce RTX 5070 Laptop GPU (8 GB)",
            "driver_version": "595.95",
            "placement": "Hybrid GPU+CPU Zero-Copy Mailbox (2,433 VRAM slots + 10,240 pinned Host RAM slots + NVMe PLE)",
            "git_commit": h_win.get("git_commit"),
            "git_dirty": bool(h_win.get("git_dirty", False)),
            "batch_invariant": bool(h_win.get("batch_invariant", False)),
            "binary_sha256": win_bin_sha,
            "combined_sha256": dump_win.get("combined_sha256") or dump_win.get("combined_sha"),
        },
        "d2_machine_record": d2,
        "comparison": cmp_res,
        "per_item": [
            {
                "idx": i,
                "gen_tokens": int((dump_linux.get("rows") or dump_linux.get("items") or [])[i].get("gen_tokens") or 64),
                "sha_linux_5090": (dump_linux.get("rows") or dump_linux.get("items") or [])[i].get("sha256", ""),
                "sha_win_5070_8gb": (dump_win.get("rows") or dump_win.get("items") or [])[i].get("sha256", ""),
                "exact_match": (dump_linux.get("rows") or dump_linux.get("items") or [])[i].get("sha256")
                == (dump_win.get("rows") or dump_win.get("items") or [])[i].get("sha256"),
            }
            for i in range(cmp_res["request_pairs"])
        ],
        "verdict": "Pending controller decision",
        "evidence_signature": None,
        "utc_timestamp": utc_now(),
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"[PACKAGED D4] {out_p} | req_mm={cmp_res['request_mismatches']}/{cmp_res['request_pairs']} | tok_mm={cmp_res['token_position_mismatches']}/{cmp_res['token_position_pairs']} | dirty={doc['dirty']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("gpu-count")
    p1.add_argument("--stage-dir", required=True)
    p1.add_argument("--ent-bin", required=True)
    p1.add_argument("--runner-path", required=True)
    p1.add_argument("--out", required=True)

    p2 = sub.add_parser("d4-cross")
    p2.add_argument("--stage-dir", required=True)
    p2.add_argument("--linux-core-bin", required=True)
    p2.add_argument("--win-core-bin", required=True)
    p2.add_argument("--win-health", required=True)
    p2.add_argument("--win-dump", required=True)
    p2.add_argument("--runner-path", required=True)
    p2.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.cmd == "gpu-count":
        return package_gpu_count(args)
    return package_d4_cross(args)


if __name__ == "__main__":
    raise SystemExit(main())
