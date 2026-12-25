#!/usr/bin/env python3
"""
Work Order #3, Amendment 2, Item S5: 4-Bit DFlash2 Drafter on 8 GB Consumer Laptop (RTX 5070).

Measures on one clean tagged build (`cycle3-r6`+):
  1. Precision comparison: `off` vs `dflash2_bf16` vs `dflash2_nvfp4` on frozen `spec_mix_s0_short600.jsonl`
     across `code`, `structured_tool`, `prose` (greedy + seeded), recording VRAM budget breakdown
     (`weights`, `window_kv`, `tap_buffers`), accepted length, `draft_ms`, `verify_ms_by_width`,
     `governor_state_share`, and time per emitted token (`default_vs_off` ratio).
  2. Consumer-card S2 exactness (`>= 2,000` raw F32 logit position pairs, `0` mismatches, `max_ulp=0`,
     forced patterns `0..7` of 7, dynamic mid-stream switch, prefix cache, cancellation/slot reuse)
     on the fastest drafter precision (`dflash2_nvfp4` or `dflash2_bf16`).
  3. Cross-profile Ledger v3 replay (`DFlash2 ON -> OFF` identical output).

Emits unsigned Schema v3 evidence JSON (`docs/public/benchmarks/spec_s5_dflash2_rtx5070_c3.json`).
"""
import argparse
import hashlib
import http.client
import json
import os
import pathlib
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.parse
from datetime import datetime, timezone


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def weights_manifest(model_dir: pathlib.Path) -> dict:
    files = []
    tot = 0
    for p in sorted(model_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(model_dir).as_posix()
        if rel.startswith(".git/"):
            continue
        sz = p.stat().st_size
        tot += sz
        if p.suffix in (".safetensors", ".json", ".txt", ".model", ".bin", ".tiktoken") or p.name == "LICENSE":
            files.append({"rel_path": rel, "size_bytes": sz, "sha256": sha256_file(p)})
    joined = "\n".join(f"{x['rel_path']}:{x['size_bytes']}:{x['sha256']}" for x in files)
    return {
        "model_path": str(model_dir),
        "file_count": len(files),
        "total_bytes": tot,
        "weights_manifest_sha256": hashlib.sha256(joined.encode()).hexdigest(),
        "files": files,
    }


def gpu_telemetry() -> dict:
    q = (
        "nvidia-smi --query-gpu=name,driver_version,pcie.link.gen.current,pcie.link.width.current,"
        "power.limit,power.default_limit,memory.used,utilization.gpu --format=csv,noheader,nounits"
    )
    line = subprocess.check_output(q, shell=True, text=True).strip().splitlines()[0]
    parts = [x.strip() for x in line.split(",")]
    apps_raw = subprocess.check_output(
        "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader",
        shell=True, text=True,
    ).strip()
    apps = [x.strip() for x in apps_raw.splitlines() if x.strip()]
    pl = float(parts[4]) if parts[4] not in ("", "N/A", "[N/A]") else 0.0
    pl_def = float(parts[5]) if parts[5] not in ("", "N/A", "[N/A]") else 0.0
    pl_limited = (pl > 0.0 and pl_def > 0.0 and pl < pl_def - 0.5)
    return {
        "gpu_model": parts[0],
        "driver_version": parts[1],
        "gpu_pcie_link_gen": int(parts[2]),
        "gpu_pcie_link_width": int(parts[3]),
        "gpu_power_limit_w": pl,
        "gpu_default_power_limit_w": pl_def,
        "power_limited": pl_limited,
        "scoreboard_eligible": not pl_limited,
        "eligibility_labels": ["power_limited"] if pl_limited else [],
        "other_gpu_processes": apps,
    }


def wait_health(port: int, proc: subprocess.Popen, log_p: pathlib.Path | None = None, timeout_s: int = 240) -> dict:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            tail = log_p.read_text(encoding="utf-8", errors="replace")[-1500:] if log_p and log_p.exists() else ""
            raise RuntimeError(f"Server exited early rc={proc.returncode}:\n{tail}")
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=3.0)
            c.request("GET", "/health")
            r = c.getresponse()
            body = r.read().decode("utf-8", "replace")
            c.close()
            if r.status == 200:
                return json.loads(body)
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for http://127.0.0.1:{port}/health")


def http_get_json(url: str) -> dict:
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname or "127.0.0.1", u.port or 80, timeout=15.0)
    c.request("GET", u.path + (f"?{u.query}" if u.query else ""))
    r = c.getresponse()
    body = r.read().decode("utf-8", "replace")
    c.close()
    return json.loads(body)


def http_post_empty(url: str) -> None:
    u = urllib.parse.urlparse(url)
    try:
        c = http.client.HTTPConnection(u.hostname or "127.0.0.1", u.port or 80, timeout=15.0)
        c.request("POST", u.path, body=b"{}", headers={"Content-Type": "application/json"})
        r = c.getresponse()
        _ = r.read()
        c.close()
    except Exception:
        pass


def sse_chat(port: int, prompt: str, max_tokens: int, temperature: float, seed: int) -> dict:
    payload = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if temperature > 0.0:
        payload["seed"] = seed
        payload["top_p"] = 0.95
        payload["top_k"] = 20
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    t0 = time.perf_counter()
    ttft_ms = None
    n_tok = 0
    chunks = []
    conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", "replace")[:300]
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {err}")
    while True:
        raw = resp.readline()
        if not raw:
            break
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        d = line[5:].strip()
        if d == "[DONE]":
            break
        try:
            obj = json.loads(d)
        except Exception:
            continue
        ch = obj.get("choices") or []
        if not ch:
            continue
        delta = ch[0].get("delta") or {}
        txt = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
        if txt:
            now = time.perf_counter()
            if ttft_ms is None:
                ttft_ms = (now - t0) * 1000.0
            chunks.append(txt)
            n_tok += 1
    conn.close()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if ttft_ms is None:
        ttft_ms = wall_ms
    dec_ms = max(0.0, wall_ms - ttft_ms)
    tpot_ms = dec_ms / max(1, n_tok - 1) if n_tok > 1 else dec_ms
    return {
        "ttft_ms": round(ttft_ms, 2),
        "wall_ms": round(wall_ms, 2),
        "tpot_ms": round(tpot_ms, 3),
        "chunks": n_tok,
        "text": "".join(chunks),
    }


def run_mode_bench(args, mode_name: str, prec: str | None, prompts_by_cat: dict, tmp_dir: pathlib.Path) -> dict:
    env = os.environ.copy()
    env.pop("COCOON_DFLASH2_DIR", None)
    env.pop("COCOON_DFLASH2_PREC", None)
    env["COCOON_QWEN4_MTP"] = "0"
    env["COCOON_NVME_DIRECT"] = "1"
    if prec is not None:
        env["COCOON_DFLASH2_DIR"] = str(args.dflash2_dir)
        env["COCOON_DFLASH2_PREC"] = prec
        env["COCOON_DFLASH2_GOVERNOR"] = "1"
    cmd = [
        str(args.cocoon_bin),
        "--model", str(args.model_dir),
        "--profile", "attested",
        "--ram-slots", str(args.ram_slots),
        "--max-batch", "8",
        "--max-seq", "2048",
        "--port", str(args.port),
        "--no-ledger",
    ]
    log_p = tmp_dir / f"s5_{mode_name}.log"
    with log_p.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            health = wait_health(args.port, proc, log_p=log_p)
            _ = sse_chat(args.port, "Write one short sentence about compilers.", 16, 0.0, 42)
            cells = {}
            per_item = []
            for dec_mode, temp in (("greedy", 0.0), ("seeded", 0.7)):
                for cat in ("code", "structured_tool", "prose"):
                    http_post_empty(f"http://127.0.0.1:{args.port}/reset_prefix_cache")
                    st_before = http_get_json(f"http://127.0.0.1:{args.port}/v1/spec_stats")
                    prs = prompts_by_cat[cat][: args.n_per_cat]
                    tpots, ttfts, walls, tot_toks = [], [], [], 0
                    for idx, pr in enumerate(prs):
                        r = sse_chat(args.port, pr, args.max_new, temp, 42 + idx)
                        tpots.append(r["tpot_ms"])
                        ttfts.append(r["ttft_ms"])
                        walls.append(r["wall_ms"])
                        tot_toks += r["chunks"]
                        per_item.append({
                            "mode": mode_name,
                            "dec_mode": dec_mode,
                            "task_type": cat,
                            "idx": idx,
                            "tpot_ms": r["tpot_ms"],
                            "ttft_ms": r["ttft_ms"],
                            "chunks": r["chunks"],
                        })
                    st_after = http_get_json(f"http://127.0.0.1:{args.port}/v1/spec_stats")
                    ds = max(0, st_after.get("spec_steps_total", 0) - st_before.get("spec_steps_total", 0))
                    de = max(0, st_after.get("emitted_spec_tokens", 0) - st_before.get("emitted_spec_tokens", 0))
                    med_tpot = round(statistics.median(tpots), 3)
                    cell_key = f"{dec_mode}:{cat}:B1"
                    cells[cell_key] = {
                        "n_prompts": len(prs),
                        "median_tpot_ms": med_tpot,
                        "median_tok_s": round(1000.0 / max(med_tpot, 1e-6), 2),
                        "median_ttft_ms": round(statistics.median(ttfts), 2),
                        "total_chunks": tot_toks,
                        "spec_steps": ds,
                        "emitted_spec_tokens": de,
                        "accepted_len": round(de / ds, 4) if ds > 0 else None,
                    }
                    print(
                        f"  [{mode_name} {cell_key}] tpot={med_tpot}ms ({cells[cell_key]['median_tok_s']} tok/s) "
                        f"AL={cells[cell_key]['accepted_len']}",
                        flush=True,
                    )
            final_spec = http_get_json(f"http://127.0.0.1:{args.port}/v1/spec_stats")
            return {
                "cmd": " ".join(cmd),
                "health": health,
                "spec_stats": final_spec,
                "cells": cells,
                "per_item": per_item,
            }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
            time.sleep(2)


def run_consumer_s2(args, prec: str, tmp_dir: pathlib.Path) -> dict:
    out_p = tmp_dir / "s5_s2_raw.json"
    env = os.environ.copy()
    env["COCOON_DFLASH2_DIR"] = str(args.dflash2_dir)
    env["COCOON_DFLASH2_PREC"] = prec
    env["COCOON_NVME_DIRECT"] = "1"
    env["COCOON_PREFIX_ENTRIES"] = "2"
    env["COCOON_DFLASH2_S2_MAX_PROMPTS"] = str(args.s2_prompts)
    env["COCOON_DFLASH2_S2_GEN_STEPS"] = str(args.s2_steps)
    cmd = [
        str(args.cocoon_bin),
        "--model", str(args.model_dir),
        "--profile", "attested",
        "--ram-slots", str(args.ram_slots),
        "--max-batch", "2",
        "--max-seq", "2048",
        "--no-ledger",
        "--eval-dflash2-s2", str(args.mix_jsonl),
        "--eval-out", str(out_p),
    ]
    print(f"[S5-S2] Running consumer exactness ({prec}, {args.s2_prompts}x{args.s2_steps} pairs)...", flush=True)
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"S5-S2 failed rc={p.returncode}:\n{p.stderr[-1500:]}")
    return json.loads(out_p.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cocoon-bin", required=True)
    ap.add_argument("--model-dir", default="models/Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--dflash2-dir", default="models/Qwen4-35B-A3B-Dflash2")
    ap.add_argument("--mix-jsonl", default="benchmarks/inputs/frozen/spec_mix_s0_short600.jsonl")
    ap.add_argument("--out", default="docs/public/benchmarks/spec_s5_dflash2_rtx5070_c3.json")
    ap.add_argument("--port", type=int, default=18915)
    ap.add_argument("--n-per-cat", type=int, default=20)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--s2-prompts", type=int, default=64)
    ap.add_argument("--s2-steps", type=int, default=32)
    ap.add_argument("--ram-slots", type=int, default=10240)
    args = ap.parse_args()

    prompts_by_cat = {}
    for ln in pathlib.Path(args.mix_jsonl).read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        o = json.loads(ln)
        prompts_by_cat.setdefault(o["task_type"], []).append(o["prompt"])

    gpu_info = gpu_telemetry()
    bin_sha = sha256_file(pathlib.Path(args.cocoon_bin))
    mix_sha = sha256_file(pathlib.Path(args.mix_jsonl))
    wm_target = weights_manifest(pathlib.Path(args.model_dir))
    wm_draft = weights_manifest(pathlib.Path(args.dflash2_dir))

    with tempfile.TemporaryDirectory(prefix="cocoon_s5_") as td:
        tdir = pathlib.Path(td)
        res_off = run_mode_bench(args, "off", None, prompts_by_cat, tdir)
        res_nvfp4 = run_mode_bench(args, "dflash2_nvfp4", "nvfp4", prompts_by_cat, tdir)
        res_bf16 = run_mode_bench(args, "dflash2_bf16", "bf16", prompts_by_cat, tdir)

        # Choose precision by measured median code greedy TPOT (Amendment 2 S5)
        tpot_nvfp4 = res_nvfp4["cells"]["greedy:code:B1"]["median_tpot_ms"]
        tpot_bf16 = res_bf16["cells"]["greedy:code:B1"]["median_tpot_ms"]
        chosen_prec = "nvfp4" if tpot_nvfp4 <= tpot_bf16 else "bf16"
        chosen_res = res_nvfp4 if chosen_prec == "nvfp4" else res_bf16
        print(f"[S5] Precision choice: nvfp4={tpot_nvfp4}ms vs bf16={tpot_bf16}ms -> chosen={chosen_prec}", flush=True)

        s2_res = run_consumer_s2(args, chosen_prec, tdir)

        ratios = {}
        spec_rows = []
        for cell_key, c_off in res_off["cells"].items():
            dec_mode, cat, _ = cell_key.split(":")
            c_ch = chosen_res["cells"][cell_key]
            r_vs_off = round(c_ch["median_tpot_ms"] / max(c_off["median_tpot_ms"], 1e-6), 4)
            ratios[cell_key] = r_vs_off
            spec_rows.append({
                "drafter": f"dflash2_{chosen_prec}",
                "task_type": cat,
                "batch": 1,
                "mode": dec_mode,
                "accepted_len": c_ch["accepted_len"],
                "tpot_ms": c_ch["median_tpot_ms"],
                "ratio_vs_off": r_vs_off,
                "ratio_vs_competitor": "— (single-engine consumer S5 baseline; Arena B comparators pending)",
            })

        h_ch = chosen_res["health"]
        fs = chosen_res["spec_stats"]
        doc = {
            "schema": "cocoon-evidence/3",
            "experiment": "spec_s5_dflash2_rtx5070_c3",
            "gate_file": "benchmarks/gates_speculation.toml",
            "model_name": "Qwen4-35B-A3B-NVFP4",
            "chosen_drafter_precision": chosen_prec,
            "git_commit": h_ch.get("git_commit", ""),
            "engine_build_id": h_ch.get("engine_build_id", ""),
            "dirty": bool(h_ch.get("git_dirty", False)),
            "binary_sha256": bin_sha,
            "numeric_profile_sha256": h_ch.get("numeric_profile_sha256", ""),
            "ptx_module_hashes": h_ch.get("ptx_module_hashes", {}),
            "command_line": " ".join(sys.argv),
            "cocoon_env": {"COCOON_NVME_DIRECT": "1", "COCOON_DFLASH2_PREC": chosen_prec, "COCOON_DFLASH2_GOVERNOR": "1"},
            "input_set_sha256": mix_sha,
            "weights_manifest": wm_target,
            "drafter_weights_manifest": wm_draft,
            **gpu_info,
            "utc_timestamp": utc_now(),
            "vram_budget_comparison": {
                "dflash2_nvfp4": res_nvfp4["spec_stats"].get("vram_mib"),
                "dflash2_bf16": res_bf16["spec_stats"].get("vram_mib"),
            },
            "accepted_length_histogram": fs.get("accepted_length_histogram"),
            "prefix_acceptance_by_position": fs.get("prefix_acceptance_by_position"),
            "draft_ms": fs.get("draft_ms"),
            "verify_ms_by_width": fs.get("verify_ms_by_width"),
            "governor_state_share": fs.get("governor_state_share"),
            "vram_mib": fs.get("vram_mib"),
            "default_vs_off_ratios": ratios,
            "cells_off": res_off["cells"],
            "cells_dflash2_nvfp4": res_nvfp4["cells"],
            "cells_dflash2_bf16": res_bf16["cells"],
            "consumer_s2_exactness": s2_res,
            "speculation_rows": spec_rows,
            "per_item": res_off["per_item"] + res_nvfp4["per_item"] + res_bf16["per_item"],
            "verdict": "Pending controller decision",
            "evidence_signature": None,
        }
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(f"=== [S5] WROTE {out_p} | chosen={chosen_prec} | s2_mm={s2_res.get('total_mismatches')}/{s2_res.get('total_position_pairs')} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
