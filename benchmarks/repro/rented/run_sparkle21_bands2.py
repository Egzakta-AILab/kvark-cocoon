#!/usr/bin/env python3
"""Arena B bands-2 H2H + C2-500 + logits_sha runner for Egzakta/Kvark-Sparkle-2.1-35B-A3B (FP8 vs Q8_0 equal 8-bit).

Public Apache-2.0 weights:
  - Cocoon: Egzakta/Kvark-Sparkle-2.1-35B-A3B-FP8 (native FP8-b128 MoE + FP8 dense, ~36 GB; fits 100% in VRAM on >= 48 GB cards)
  - Opponents (equal 8-bit): Egzakta/Kvark-Sparkle-2.1-35B-A3B-GGUF (Q8_0 split GGUF) in llama.cpp & FLYX
  - Best-vs-best drafter: RadixArk/Qwen4-35B-A3B-Dflash2 (same Qwen4-35B-A3B architecture)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import statistics
import subprocess
import sys

sys.path.insert(0, "/tmp/work")
import run_arena_b_r51 as r51

PORT = r51.PORT


def sha256_file_chunked(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--reps-per-round", type=int, default=3)
    ap.add_argument("--skip-c2", action="store_true")
    args = ap.parse_args()

    out = pathlib.Path("/tmp/out/sparkle21_35b")
    out.mkdir(parents=True, exist_ok=True)
    install_log = json.loads(pathlib.Path("/tmp/out/arena_b_install_log.json").read_text(encoding="utf-8"))
    opp = install_log.get("opponents", {})
    vram_mib = int(r51.run_sh("nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | tr -d ' '").stdout.strip())
    vram_gb = round(vram_mib / 1024.0)
    is_blackwell = bool(install_log.get("is_blackwell"))

    sp_fp8_dir = pathlib.Path("/tmp/models/sparkle21-35b-fp8")
    r51.download_hf_repo(
        "Egzakta/Kvark-Sparkle-2.1-35B-A3B-FP8", sp_fp8_dir,
        (".safetensors", ".json", ".jinja", ".txt", ".model", "LICENSE", "NOTICE"),
        "Apache-2.0", pathlib.Path("/tmp/out/manifest_sparkle21_35b_fp8.json"),
    )
    df4_dir = pathlib.Path("/tmp/models/qwen4-dflash2")
    if not (df4_dir / "config.json").is_file():
        r51.download_hf_repo(
            "RadixArk/Qwen4-35B-A3B-Dflash2", df4_dir,
            (".safetensors", ".json", ".jinja", ".txt", "LICENSE"),
            "Apache-2.0", pathlib.Path("/tmp/out/manifest_qwen4_dflash2.json"),
        )
    gguf_dir = pathlib.Path("/tmp/models/sparkle21-35b-gguf")
    gguf_dir.mkdir(parents=True, exist_ok=True)
    q8_files = [
        "Kvark-Sparkle-2.1-35B-A3B-Q8_0-00001-of-00002.gguf",
        "Kvark-Sparkle-2.1-35B-A3B-Q8_0-00002-of-00002.gguf",
    ]
    for fn in q8_files:
        r51.dl_file(f"https://huggingface.co/Egzakta/Kvark-Sparkle-2.1-35B-A3B-GGUF/resolve/main/{fn}", gguf_dir / fn)
    gguf_path = gguf_dir / q8_files[0]
    gguf_man_p = pathlib.Path("/tmp/out/manifest_sparkle21_35b_gguf_q8.json")
    if not gguf_man_p.is_file():
        files_m = [{"path": fn, "bytes": (gguf_dir / fn).stat().st_size, "sha256": sha256_file_chunked(gguf_dir / fn)} for fn in q8_files]
        gguf_man_p.write_text(json.dumps({
            "repo": "Egzakta/Kvark-Sparkle-2.1-35B-A3B-GGUF", "revision": "main", "license": "Apache-2.0",
            "total_bytes": sum(f["bytes"] for f in files_m), "files": files_m,
        }, indent=2) + "\n", encoding="utf-8")

    # Download Qwen4 DFlash2 GGUF if available for llama.cpp / flyx best-vs-best
    df4_gguf = pathlib.Path("/tmp/models/qwen4-gguf/dflash-Qwen4-35B-A3B-Q4_K_M.gguf")
    if not df4_gguf.is_file():
        df4_gguf.parent.mkdir(parents=True, exist_ok=True)
        try:
            r51.dl_file("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf", df4_gguf)
        except Exception:
            pass

    cocoon_core = r51.COCOON_CORE_BIN
    cocoon_ent = r51.COCOON_ENT_BIN
    llama_bin = (opp.get("llama_cpp") or {}).get("bin", "")
    llama_dir = str(pathlib.Path(llama_bin).parent) if llama_bin else ""
    flyx_bin = (opp.get("flyx") or {}).get("bin", "")

    model_params = 35.0e9
    specs = [
        {
            "key": "cocoon_off", "engine": "cocoon", "mode": "off", "edition": "core", "cargo_features": [],
            "quant": "FP8-b128", "batches": "1", "weights_path": str(sp_fp8_dir), "bin": cocoon_core,
            "cmd": [cocoon_core, "--model", str(sp_fp8_dir), "--profile", "attested", "--max-seq", "4096", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
            "env": {},
        },
        {
            "key": "cocoon_best", "engine": "cocoon", "mode": "best", "edition": "core", "cargo_features": [],
            "quant": "FP8-b128+DFlash2", "batches": "1", "weights_path": str(sp_fp8_dir), "bin": cocoon_core,
            "cmd": [cocoon_core, "--model", str(sp_fp8_dir), "--profile", "attested", "--max-seq", "4096", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
            "env": {"COCOON_DFLASH2_DIR": str(df4_dir), "COCOON_DFLASH2_GOVERNOR": "1"},
        },
        {
            "key": "cocoon_off_b8", "engine": "cocoon", "mode": "off", "edition": "enterprise", "cargo_features": ["enterprise"],
            "quant": "FP8-b128", "batches": "8", "weights_path": str(sp_fp8_dir), "bin": cocoon_ent,
            "cmd": [cocoon_ent, "--model", str(sp_fp8_dir), "--profile", "attested", "--max-batch", "8", "--max-seq", "3072", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
            "env": {},
        },
        {
            "key": "cocoon_best_b8", "engine": "cocoon", "mode": "best", "edition": "enterprise", "cargo_features": ["enterprise"],
            "quant": "FP8-b128+DFlash2", "batches": "8", "weights_path": str(sp_fp8_dir), "bin": cocoon_ent,
            "cmd": [cocoon_ent, "--model", str(sp_fp8_dir), "--profile", "attested", "--max-batch", "8", "--max-seq", "3072", "--host", "127.0.0.1", "--port", str(PORT), "--no-ledger"],
            "env": {"COCOON_DFLASH2_DIR": str(df4_dir), "COCOON_DFLASH2_GOVERNOR": "1"},
        },
    ]
    if llama_bin:
        specs.append({
            "key": "llama_cpp_off", "engine": "llama.cpp", "mode": "off", "edition": "shipped", "cargo_features": [],
            "quant": "Q8_0", "batches": "1,8", "weights_path": str(gguf_dir), "bin": llama_bin,
            "version": (opp.get("llama_cpp") or {}).get("version", ""),
            "cmd": [llama_bin, "-m", str(gguf_path), "--host", "127.0.0.1", "--port", str(PORT), "-c", "24576", "-np", "8", "-ngl", "99", "-fa", "on", "--spec-type", "none", "--reasoning-budget", "0"],
            "env": {"LD_LIBRARY_PATH": f"{llama_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"},
        })
        if df4_gguf.is_file():
            specs.append({
                "key": "llama_cpp_best", "engine": "llama.cpp", "mode": "best", "edition": "shipped", "cargo_features": [],
                "quant": "Q8_0+DFlash2", "batches": "1,8", "weights_path": str(gguf_dir), "bin": llama_bin,
                "version": (opp.get("llama_cpp") or {}).get("version", ""),
                "cmd": [llama_bin, "-m", str(gguf_path), "-md", str(df4_gguf), "--spec-type", "draft-dflash2", "--host", "127.0.0.1", "--port", str(PORT), "-c", "24576", "-np", "8", "-ngl", "99", "-fa", "on", "--reasoning-budget", "0"],
                "env": {"LD_LIBRARY_PATH": f"{llama_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"},
            })
    if flyx_bin:
        specs.append({
            "key": "flyx_off", "engine": "flyx", "mode": "off", "edition": "shipped", "cargo_features": [],
            "quant": "Q8_0", "batches": "1,8", "weights_path": str(gguf_dir), "bin": flyx_bin,
            "version": (opp.get("flyx") or {}).get("version", ""),
            "cmd": [flyx_bin, "serve", str(gguf_path), "--host", "127.0.0.1", "--port", str(PORT), "--ctx", "4096", "--no-monitor", "--no-browser", "--no-spec", "--no-lookup", "--no-think"],
            "env": {},
        })

    active_specs, boot_errors, engine_records = [], {}, {}
    c2_available = (not args.skip_c2) and pathlib.Path(r51.F5C_RUNNER).is_file() and pathlib.Path(r51.C2_SUITE_GZ).is_file()
    for sp in specs:
        k = sp["key"]
        run_c2_for_key = k.endswith("_off") and not k.endswith("_b8")
        done_marker = (out / f"c2_quality_{k}.json") if (run_c2_for_key and c2_available) else (out / f"smoke_{k}.json")
        extra_ok = True
        if k == "cocoon_off":
            extra_ok = (out / "cocoon_health.json").is_file() and (out / "ref_start.json").is_file() and (out / "dump_d4.json").is_file()
        if done_marker.is_file() and extra_ok and (out / f"b1_{k}.json").is_file():
            engine_records[k] = json.loads((out / f"b1_{k}.json").read_text(encoding="utf-8"))
            active_specs.append(sp)
            print(f"[RESUME OK] {k}", flush=True)
            continue
        boot_log = out / f"boot_{k}.log"
        try:
            proc, health, mid = r51.start_server(k, sp["cmd"], sp["env"], boot_log)
        except Exception as e:
            boot_errors[k] = str(e)[-600:]
            continue
        sp["model_id"] = mid
        try:
            if k == "cocoon_off":
                (out / "cocoon_health.json").write_text(json.dumps(health, indent=2) + "\n", encoding="utf-8")
                subprocess.run(["python3", r51.RUNNER, "ref-probe", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--out", str(out / "ref_start.json")], check=True)
                subprocess.run(["python3", r51.RUNNER, "dump-outputs", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--label", f"default_{vram_gb}gb", "--n-prompts", "40", "--max-tokens", "64", "--concurrency", "1", "--out", str(out / "dump_d4.json")], check=True)
            if run_c2_for_key and c2_available:
                q_conc = "1" if (sp.get("edition") == "core" or sp["engine"] in ("strata", "flyx")) else "4"
                subprocess.run([
                    "python3", r51.F5C_RUNNER, "eval",
                    "--url", f"http://127.0.0.1:{PORT}", "--model", mid,
                    "--engine-name", k, "--tasks-jsonl", r51.C2_SUITE_GZ,
                    "--max-tokens", "2048", "--concurrency", q_conc, "--resume",
                    "--out", str(out / f"c2_quality_{k}.json"),
                ], check=True)
            else:
                subprocess.run(["python3", r51.RUNNER, "ref-probe", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--out", str(out / f"smoke_{k}.json")], check=True)
            vram_used = r51.run_sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | tr -d ' '").stdout.strip()
            w_bytes = r51.weights_size_bytes(sp.get("weights_path", ""))
            b1_rec = {
                "engine": sp["engine"], "mode": sp["mode"], "edition": sp.get("edition", "shipped"),
                "cargo_features": sp.get("cargo_features", []),
                "version": health.get("version") or sp.get("version") or "unknown",
                "commit": health.get("git_commit") or "",
                "binary_path": sp.get("bin", sp["cmd"][0]),
                "binary_sha256": r51.sha256_file_safe(sp.get("bin", sp["cmd"][0])),
                "launch_command": " ".join(sp["cmd"]),
                "launch_env_overrides": sp["env"],
                "quant": sp.get("quant", ""),
                "weights_path": sp.get("weights_path", ""),
                "weights_bytes": w_bytes,
                "bits_per_weight": round((w_bytes * 8.0) / model_params, 3) if w_bytes > 0 else 0.0,
                "vram_used_mib_after_load": int(vram_used) if vram_used.isdigit() else None,
                "load_report": boot_log.read_text(encoding="utf-8", errors="replace")[-1600:],
                "gpu_util_pct": None,
            }
            (out / f"b1_{k}.json").write_text(json.dumps(b1_rec, indent=2) + "\n", encoding="utf-8")
            engine_records[k] = b1_rec
            active_specs.append(sp)
            print(f"[BOOT OK] {k} (vram={vram_used} MiB)", flush=True)
        finally:
            r51.stop_server(proc)

    for rnd in range(args.rounds):
        order_specs = list(reversed(active_specs)) if (rnd % 2 == 1) else list(active_specs)
        print(f"\n--- bands-2 Round {rnd+1}/{args.rounds} (sparkle21_35b) ---", flush=True)
        for sp in order_specs:
            k = sp["key"]
            out_r = out / f"round_{rnd}_{k}.json"
            if out_r.is_file():
                continue
            proc, _, mid = r51.start_server(k, sp["cmd"], sp["env"], out / f"round_{rnd}_{k}.log")
            try:
                rc = subprocess.run([
                    "python3", r51.RUNNER, "bench-round",
                    "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid,
                    "--engine", sp["engine"], "--mode", sp["mode"], "--round", str(rnd),
                    "--reps-per-round", str(args.reps_per_round),
                    "--batches", sp["batches"], "--out", str(out_r),
                ])
                if rc.returncode != 0 and sp["batches"] != "1":
                    print(f"[FALLBACK] {k} B=8 crashed -> retrying B=1 only (logged)", flush=True)
                    r51.stop_server(proc)
                    sp["batches"] = "1"
                    proc, _, mid = r51.start_server(k, sp["cmd"], sp["env"], out / f"round_{rnd}_{k}_b1.log")
                    subprocess.run([
                        "python3", r51.RUNNER, "bench-round",
                        "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid,
                        "--engine", sp["engine"], "--mode", sp["mode"], "--round", str(rnd),
                        "--reps-per-round", str(args.reps_per_round),
                        "--batches", "1", "--out", str(out_r),
                    ], check=True)
                elif rc.returncode != 0:
                    raise RuntimeError(f"bench-round failed for {k} round {rnd} rc={rc.returncode}")
            finally:
                r51.stop_server(proc)
        for sp in active_specs:
            k = sp["key"]
            utils = []
            for r_i in range(rnd + 1):
                rp = out / f"round_{r_i}_{k}.json"
                if rp.is_file():
                    u_m = (json.loads(rp.read_text(encoding="utf-8")).get("gpu_telemetry_during_decode") or {}).get("gpu_util_pct_median")
                    if u_m is not None:
                        utils.append(float(u_m))
            if utils and k in engine_records:
                engine_records[k]["gpu_util_pct"] = round(statistics.median(utils), 1)
                (out / f"b1_{k}.json").write_text(json.dumps(engine_records[k], indent=2) + "\n", encoding="utf-8")

    cocoon_sp = next((s for s in active_specs if s["key"] == "cocoon_off"), None)
    drift_info = {}
    if cocoon_sp:
        proc, _, mid = r51.start_server("cocoon_ref_end", cocoon_sp["cmd"], cocoon_sp["env"], out / "boot_ref_end.log")
        try:
            subprocess.run(["python3", r51.RUNNER, "ref-probe", "--base-url", f"http://127.0.0.1:{PORT}", "--model-id", mid, "--out", str(out / "ref_end.json")], check=True)
        finally:
            r51.stop_server(proc)
        rs = json.loads((out / "ref_start.json").read_text(encoding="utf-8"))["tpot_median_ms"]
        re = json.loads((out / "ref_end.json").read_text(encoding="utf-8"))["tpot_median_ms"]
        drift = abs(re - rs) / max(rs, 1e-9) * 100.0
        drift_info = {"start_tpot_ms": rs, "end_tpot_ms": re, "drift_pct": round(drift, 3), "pass_le_3pct": drift <= 3.0}

    subprocess.run([cocoon_core, "--model", str(sp_fp8_dir), "--profile", "attested", "--max-seq", "2048", "--eval-trajectory-batch", "1", "--eval-gen-logits-sha", "/tmp/work/invariance_logits_100_t0_c3.jsonl", "--eval-out", str(out / "logits_sha_t0.json")], check=True)
    subprocess.run([cocoon_core, "--model", str(sp_fp8_dir), "--profile", "attested", "--max-seq", "2048", "--eval-trajectory-batch", "1", "--eval-gen-logits-sha", "/tmp/work/invariance_logits_100_t08_c3.jsonl", "--eval-out", str(out / "logits_sha_t08.json")], check=True)

    (out / "stage_sparkle21_35b_summary.json").write_text(json.dumps({
        "utc": r51.utc_now(), "stage": "sparkle21_35b", "model_name": "Kvark-Sparkle-2.1-35B-A3B", "vram_gb": vram_gb, "is_blackwell": is_blackwell,
        "bands_schema": "cocoon-gates/bands-2", "rounds": args.rounds, "reps_per_round": args.reps_per_round,
        "active_engines": [s["key"] for s in active_specs],
        "engine_records": engine_records, "boot_errors": boot_errors, "d3_drift_check": drift_info,
    }, indent=2) + "\n", encoding="utf-8")
    print("=== STAGE_SPARKLE21_35B_ALL_DONE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
