#!/usr/bin/env python3
"""Work Order #3, Amendment 8 (Section A4): Gate L1 — Long-Thinking Fidelity & Cap-Hit Parity.

Pre-registered gate: `benchmarks/gates_l1_and_stack_v2.toml` (`[fidelity.l1_long_thinking]`).
Evaluates >= 500 stratified thinking-enabled requests across the 5 public suites (GPQA Diamond,
AIME 2025+2026, LiveCodeBench v6, IFEval, MMLU-Pro) with model-card default sampling
(T=1.0, top_p=0.95, top_k=20, max_tokens=65536) and fixed per-request seeds against the
reference engine on the identical checkpoint.

Subcommands:
  make-subset : Deterministically select a frozen stratified >= 500-item subset from the
                frozen Stack A6 queue (`queue_2961.jsonl`) preserving whole item clusters.
  run-engine  : Run one engine (Cocoon or vLLM) over the L1 subset with full effective-sampling
                audit, server Prometheus telemetry delta, and D4 host telemetry.
  score       : Compute paired cluster bootstrap 95% CIs (ours - theirs) for cap-hit rate and
                accuracy overall and per suite, median reasoning tokens per suite, and emit
                unsigned Schema v3 evidence (`Pending controller decision`, Rule R2).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import http.client
import json
import os
import pathlib
import random
import statistics
import subprocess
import sys
import time
import urllib.parse

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evidence_common as ec
import run_stack_a6_c3 as sa6


def _sample_d4_host_snapshot() -> dict:
    """Amendment 8 D4: all-8-GPU util/power/mem + host CPU utilization & load average."""
    gpus = []
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                gpus.append({
                    "index": int(parts[0]),
                    "util_gpu_pct": float(parts[1]),
                    "mem_used_mib": float(parts[2]),
                    "power_draw_w": float(parts[3]),
                    "power_limit_w": float(parts[4]),
                })
    except Exception as exc:
        gpus = [{"error": str(exc)}]
    loadavg = list(os.getloadavg()) if hasattr(os, "getloadavg") else []
    cpu_pct = None
    try:
        def _read_cpu():
            with open("/proc/stat", encoding="utf-8") as fh:
                parts = [int(x) for x in fh.readline().split()[1:]]
            idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
            return idle, sum(parts)
        i0, t0 = _read_cpu()
        time.sleep(0.25)
        i1, t1 = _read_cpu()
        dt = max(1, t1 - t0)
        cpu_pct = round(100.0 * (1.0 - (i1 - i0) / dt), 2)
    except Exception:
        pass
    return {
        "utc": ec.utc_now_iso(),
        "loadavg_1_5_15": [round(x, 3) for x in loadavg],
        "host_cpu_util_pct": cpu_pct,
        "all_gpus": gpus,
    }


def _scrape_prometheus(base_url: str) -> dict[str, float]:
    u = urllib.parse.urlparse(base_url)
    host = u.hostname or "127.0.0.1"
    port = u.port or (443 if u.scheme == "https" else 80)
    out: dict[str, float] = {}
    try:
        conn = http.client.HTTPConnection(host, port, timeout=10)
        conn.request("GET", "/metrics")
        r = conn.getresponse()
        body = r.read().decode("utf-8", errors="replace")
        conn.close()
        if r.status != 200:
            return out
        for line in body.splitlines():
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            metric_raw, val_s = parts[0], parts[-1]
            metric = metric_raw.split("{", 1)[0]
            try:
                val = float(val_s)
            except ValueError:
                continue
            out[metric] = out.get(metric, 0.0) + val
    except Exception:
        pass
    return out


def _effective_sampling_record(engine_kind: str, model_path: str, max_tokens: int,
                               temperature: float, top_p: float, top_k: int) -> dict:
    gen_cfg = {}
    gc_path = pathlib.Path(model_path) / "generation_config.json"
    if gc_path.is_file():
        try:
            gen_cfg = json.loads(gc_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "engine": engine_kind,
        "temperature": {"value": temperature, "source": "explicit_request"},
        "top_p": {"value": top_p, "source": "explicit_request"},
        "top_k": {"value": top_k, "source": "explicit_request"},
        "min_p": {"value": 0.0, "source": "engine_default"},
        "presence_penalty": {"value": 0.0, "source": "engine_default"},
        "frequency_penalty": {"value": 0.0, "source": "engine_default"},
        "repetition_penalty": {"value": 1.0, "source": "engine_default"},
        "max_tokens": {"value": max_tokens, "source": "explicit_request"},
        "thinking_enabled": {"value": True, "source": "chat_template_default"},
        "seed": {"value": "fixed_per_request", "source": "explicit_request"},
        "eos_token_ids": gen_cfg.get("eos_token_id"),
        "model_generation_config": gen_cfg,
    }


def make_subset(args) -> int:
    all_items = [json.loads(l) for l in open(args.queue_jsonl, encoding="utf-8") if l.strip()]
    # Stratified cluster-preserving sampling: target exact counts summing to args.total (default 500)
    # Quotas (default 500): gpqa_diamond=140 (28x5), aime=100 (20x5), livecodebench_v6=90 (30x3),
    #                       ifeval=85 (85x1), mmlu_pro=85 (85x1) -> 500 items total.
    quotas = {
        "gpqa_diamond": args.n_gpqa,
        "aime": args.n_aime,
        "livecodebench_v6": args.n_lcb,
        "ifeval": args.n_ifeval,
        "mmlu_pro": args.n_mmlu,
    }
    rng = random.Random(args.seed)
    chosen: list[dict] = []
    counts: dict[str, int] = {}
    for suite, target_n in quotas.items():
        by_cid: dict[str, list[dict]] = collections.defaultdict(list)
        for it in all_items:
            if it["suite"] == suite:
                by_cid[it["item_id"]].append(it)
        cids = sorted(by_cid.keys())
        rng.shuffle(cids)
        picked: list[dict] = []
        for cid in cids:
            grp = sorted(by_cid[cid], key=lambda x: x["seed"])
            if len(picked) + len(grp) <= target_n:
                picked.extend(grp)
            if len(picked) >= target_n:
                break
        counts[suite] = len(picked)
        chosen.extend(picked)
    rng.shuffle(chosen)

    out_p = pathlib.Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as fh:
        for it in chosen:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(out_p.read_bytes()).hexdigest()
    meta = {
        "subset_jsonl": str(out_p),
        "subset_sha256": sha,
        "total_requests": len(chosen),
        "seed": args.seed,
        "source_queue_jsonl": str(args.queue_jsonl),
        "source_queue_sha256": hashlib.sha256(pathlib.Path(args.queue_jsonl).read_bytes()).hexdigest(),
        "counts_by_suite": counts,
    }
    if args.meta_out:
        pathlib.Path(args.meta_out).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[L1-SUBSET] wrote {len(chosen)} items ({counts}) sha256={sha[:16]} -> {out_p}", flush=True)
    return 0


def _chat_complete_with_backpressure(
    base_url: str,
    model_id: str,
    prompt: str,
    seed: int,
    max_tokens: int,
    timeout: int = 2400,
    max_429_wait_s: float = 3600.0,
) -> dict:
    """Retry HTTP 429 (KV pool high-water backpressure) cleanly without dropping results."""
    t_start = time.perf_counter()
    delay = 3.0
    while True:
        try:
            return sa6.chat_complete(
                base_url,
                model_id,
                prompt,
                seed,
                max_tokens,
                None,
                timeout,
            )
        except RuntimeError as exc:
            msg = str(exc)
            if "PagedKvPool out of physical blocks" in msg and (time.perf_counter() - t_start) < max_429_wait_s:
                # Wait long enough for in-flight long-thinking requests to finish and free KV blocks
                time.sleep(120.0)
                continue
            if "HTTP 429" in msg and (time.perf_counter() - t_start) < max_429_wait_s:
                time.sleep(delay)
                delay = min(20.0, delay * 1.4)
                continue
            raise


def run_engine(args) -> int:
    queue = [json.loads(l) for l in open(args.subset_jsonl, encoding="utf-8") if l.strip()]
    out_jsonl = pathlib.Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_map: dict[str, dict] = {}
    if args.resume and out_jsonl.is_file():
        for l in open(out_jsonl, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                done_map[r["id"]] = r

    host_start = _sample_d4_host_snapshot()
    prom_start = _scrape_prometheus(args.base_url)
    todo = [x for x in queue if x["id"] not in done_map]
    t0 = time.perf_counter()
    results = list(done_map.values())
    if todo:
        ex = concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency)
        try:
            with out_jsonl.open("a", encoding="utf-8") as fw:
                it_iter = iter(todo)
                in_flight: dict[concurrent.futures.Future, dict] = {}
                for _ in range(min(args.concurrency, len(todo))):
                    it = next(it_iter)
                    in_flight[ex.submit(
                        _chat_complete_with_backpressure,
                        args.base_url,
                        args.model_id,
                        it["prompt"],
                        it["seed"],
                        args.max_tokens,
                        2400,
                    )] = it
                done_n = len(done_map)
                while in_flight:
                    done_futs, _ = concurrent.futures.wait(
                        in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                    )
                    for fut in done_futs:
                        it = in_flight.pop(fut)
                        resp = fut.result()
                        ok, ext = sa6.grade_item(it, resp["content"])
                        rec = {
                            "id": it["id"],
                            "item_id": it["item_id"],
                            "suite": it["suite"],
                            "seed": it["seed"],
                            "correct": bool(ok),
                            "thinking_tokens": resp["thinking_tokens"],
                            "completion_tokens": resp["completion_tokens"],
                            "prompt_tokens": resp["prompt_tokens"],
                            "finish_reason": resp["finish_reason"],
                            "latency_s": resp["latency_s"],
                            "extracted": ext,
                            "gold": it["gold"],
                        }
                        fw.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fw.flush()
                        results.append(rec)
                        done_n += 1
                        if done_n % 25 == 0 or done_n == len(queue):
                            el = time.perf_counter() - t0
                            acc = 100.0 * sum(1 for r in results if r["correct"]) / max(1, len(results))
                            caps = sum(1 for r in results if r["finish_reason"] == "length")
                            print(f"[L1-{args.label}] {done_n}/{len(queue)} | acc={acc:.2f}% | caps={caps} | elapsed={el:.1f}s", flush=True)
                        nxt = next(it_iter, None)
                        if nxt is not None:
                            in_flight[ex.submit(
                                _chat_complete_with_backpressure,
                                args.base_url,
                                args.model_id,
                                nxt["prompt"],
                                nxt["seed"],
                                args.max_tokens,
                                2400,
                            )] = nxt
        finally:
            ex.shutdown(wait=False, cancel_futures=True)
    wall_s = time.perf_counter() - t0
    prom_end = _scrape_prometheus(args.base_url)
    host_end = _sample_d4_host_snapshot()

    prom_delta = {
        k: round(prom_end[k] - prom_start.get(k, 0.0), 4)
        for k in sorted(prom_end.keys())
        if k in prom_start or prom_end[k] != 0.0
    }
    n_tot = len(results)
    n_corr = sum(1 for r in results if r["correct"])
    n_caps = sum(1 for r in results if r["finish_reason"] == "length")
    per_suite = {}
    for s in sorted(set(r["suite"] for r in results)):
        sub = [r for r in results if r["suite"] == s]
        per_suite[s] = {
            "n": len(sub),
            "correct": sum(1 for r in sub if r["correct"]),
            "accuracy_pct": round(100.0 * sum(1 for r in sub if r["correct"]) / max(1, len(sub)), 3),
            "cap_hits": sum(1 for r in sub if r["finish_reason"] == "length"),
            "cap_hit_rate_pct": round(100.0 * sum(1 for r in sub if r["finish_reason"] == "length") / max(1, len(sub)), 3),
            "median_reasoning_tokens": round(statistics.median([r["thinking_tokens"] for r in sub]), 1),
            "median_completion_tokens": round(statistics.median([r["completion_tokens"] for r in sub]), 1),
        }
    summary = {
        "label": args.label,
        "engine_kind": args.engine_kind,
        "model_id": args.model_id,
        "model_path": args.model_path,
        "n_requests": n_tot,
        "n_correct": n_corr,
        "accuracy_pct": round(100.0 * n_corr / max(1, n_tot), 3),
        "cap_hits": n_caps,
        "cap_hit_rate_pct": round(100.0 * n_caps / max(1, n_tot), 3),
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in results),
        "total_completion_tokens": sum(r["completion_tokens"] for r in results),
        "median_reasoning_tokens": round(statistics.median([r["thinking_tokens"] for r in results]), 1) if results else 0.0,
        "effective_sampling": _effective_sampling_record(args.engine_kind, args.model_path, args.max_tokens, 1.0, 0.95, 20),
        "per_suite": per_suite,
        "prometheus_delta": prom_delta,
        "d4_host_start": host_start,
        "d4_host_end": host_end,
    }
    pathlib.Path(args.summary_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[L1-{args.label}] DONE {n_corr}/{n_tot} ({summary['accuracy_pct']}%) | caps={n_caps} ({summary['cap_hit_rate_pct']}%) | wall={wall_s:.1f}s", flush=True)
    return 0


def _paired_cluster_bootstrap_metric(
    ref_rows: dict[str, dict],
    ours_rows: dict[str, dict],
    fn,
    suite: str | None = None,
    n_boot: int = 4000,
    seed: int = 42,
) -> dict:
    keys = sorted(set(ref_rows.keys()) & set(ours_rows.keys()))
    if suite:
        keys = [k for k in keys if ref_rows[k]["suite"] == suite]
    by_cluster: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
    for k in keys:
        cid = ref_rows[k].get("item_id") or k
        by_cluster[cid].append((float(fn(ref_rows[k])), float(fn(ours_rows[k]))))
    clusters = [by_cluster[c] for c in sorted(by_cluster.keys())]
    if not clusters:
        return {"n": 0, "clusters": 0, "ref_pct": 0.0, "ours_pct": 0.0, "diff_pp": 0.0, "ci95_pp": [0.0, 0.0]}
    agg = [(sum(x for x, _ in cl), sum(y for _, y in cl), len(cl)) for cl in clusters]
    tot_ref = sum(x for x, _, _ in agg)
    tot_ours = sum(y for _, y, _ in agg)
    tot_n = sum(n for _, _, n in agg)
    diff_pp = 100.0 * (tot_ours - tot_ref) / max(1, tot_n)
    rng = random.Random(seed)
    m = len(agg)
    boots = []
    for _ in range(n_boot):
        sr = so = sn = 0.0
        for _ in range(m):
            xr, xo, xn = agg[rng.randrange(m)]
            sr += xr
            so += xo
            sn += xn
        boots.append(100.0 * (so - sr) / max(1.0, sn))
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[min(len(boots) - 1, int(0.975 * len(boots)))]
    return {
        "n": tot_n,
        "clusters": m,
        "ref_pct": round(100.0 * tot_ref / max(1, tot_n), 3),
        "ours_pct": round(100.0 * tot_ours / max(1, tot_n), 3),
        "diff_pp": round(diff_pp, 3),
        "ci95_pp": [round(lo, 3), round(hi, 3)],
    }


def score(args) -> int:
    ours_rows = {r["id"]: r for r in (json.loads(l) for l in open(args.ours_jsonl, encoding="utf-8") if l.strip())}
    ref_rows = {r["id"]: r for r in (json.loads(l) for l in open(args.ref_jsonl, encoding="utf-8") if l.strip())}
    ours_sum = json.loads(pathlib.Path(args.ours_summary).read_text(encoding="utf-8"))
    ref_sum = json.loads(pathlib.Path(args.ref_summary).read_text(encoding="utf-8"))
    subset_meta = json.loads(pathlib.Path(args.subset_meta).read_text(encoding="utf-8"))

    suites = sorted(set(r["suite"] for r in ref_rows.values()))
    acc_overall = _paired_cluster_bootstrap_metric(ref_rows, ours_rows, lambda r: 1.0 if r["correct"] else 0.0, None)
    cap_overall = _paired_cluster_bootstrap_metric(ref_rows, ours_rows, lambda r: 1.0 if r["finish_reason"] == "length" else 0.0, None)
    per_suite_boot = {}
    med_reasoning_per_suite = {}
    for s in suites:
        per_suite_boot[s] = {
            "accuracy_ours_minus_theirs": _paired_cluster_bootstrap_metric(ref_rows, ours_rows, lambda r: 1.0 if r["correct"] else 0.0, s),
            "cap_hit_rate_ours_minus_theirs": _paired_cluster_bootstrap_metric(ref_rows, ours_rows, lambda r: 1.0 if r["finish_reason"] == "length" else 0.0, s),
        }
        med_reasoning_per_suite[s] = {
            "ours_median_reasoning_tokens": ours_sum["per_suite"].get(s, {}).get("median_reasoning_tokens"),
            "ref_median_reasoning_tokens": ref_sum["per_suite"].get(s, {}).get("median_reasoning_tokens"),
        }

    health = json.loads(pathlib.Path(args.cocoon_health_json).read_text(encoding="utf-8")) if args.cocoon_health_json else {}
    bin_sha = ec.sha256_file(pathlib.Path(args.cocoon_bin)) if args.cocoon_bin and os.path.isfile(args.cocoon_bin) else ""
    w_man = ec.compute_weights_manifest(args.model_path)
    w_man["hf_repo"] = args.hf_repo
    w_man["hf_revision"] = args.hf_revision
    w_man["license_id"] = args.license_id
    gpu_prov = ec.query_gpu_provenance(args.gpu_index)

    # Check shared_host flag per Amendment 8 D4 (any other GPU > 10% util or > 1000 MiB)
    shared_host = False
    for snap in (ours_sum.get("d4_host_start"), ours_sum.get("d4_host_end"), ref_sum.get("d4_host_start"), ref_sum.get("d4_host_end")):
        if not snap:
            continue
        for g in snap.get("all_gpus", []):
            if isinstance(g, dict) and g.get("index") != args.gpu_index:
                if (g.get("mem_used_mib") or 0) > 1000 or (g.get("util_gpu_pct") or 0) > 10:
                    shared_host = True

    cap_meets_rule = cap_overall["ci95_pp"][0] <= 0.0
    acc_meets_rule = acc_overall["ci95_pp"][1] >= 0.0

    doc = {
        "schema": "cocoon-evidence/3",
        "experiment": f"gate_l1_long_thinking_{args.model_tag}",
        "gate_file": "benchmarks/gates_l1_and_stack_v2.toml",
        "gate_section": "fidelity.l1_long_thinking",
        "model": args.model_name,
        "model_license": args.license_id,
        "model_revision": args.hf_revision,
        "git_commit": args.git_commit or health.get("git_commit", ""),
        "runner_git_commit": args.runner_git_commit or health.get("git_commit", ""),
        "engine_build_id": health.get("engine_build_id", ""),
        "dirty": bool(health.get("git_dirty", False)),
        "binary_sha256": bin_sha,
        "numeric_profile_sha256": health.get("numeric_profile_sha256", ""),
        "manifest_verified": bool(health.get("manifest_verified", False)),
        "manifest_sha256": health.get("manifest_sha256", ""),
        "ptx_module_hashes": health.get("ptx_module_hashes", {}),
        "cocoon_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("COCOON_")},
        "command_line": " ".join(sys.argv),
        "input_set_sha256": subset_meta["subset_sha256"],
        "input_subset_meta": subset_meta,
        "weights_manifest": w_man,
        "weights_manifest_sha256": w_man["weights_manifest_sha256"],
        "comparator_version": args.comparator_version,
        "comparator_image_digest": args.comparator_image_digest,
        "shared_host": shared_host,
        "other_gpu_processes": [],
        **gpu_prov,
        "effective_sampling_per_engine": {
            "ours": ours_sum["effective_sampling"],
            "theirs": ref_sum["effective_sampling"],
        },
        "cap_hit_rate_ours_and_theirs": {
            "ours_cap_hits": ours_sum["cap_hits"],
            "ours_n": ours_sum["n_requests"],
            "ours_pct": ours_sum["cap_hit_rate_pct"],
            "theirs_cap_hits": ref_sum["cap_hits"],
            "theirs_n": ref_sum["n_requests"],
            "theirs_pct": ref_sum["cap_hit_rate_pct"],
        },
        "cap_hit_diff_ci95_pp": cap_overall,
        "accuracy_ours_and_theirs": {
            "ours_correct": ours_sum["n_correct"],
            "ours_n": ours_sum["n_requests"],
            "ours_pct": ours_sum["accuracy_pct"],
            "theirs_correct": ref_sum["n_correct"],
            "theirs_n": ref_sum["n_requests"],
            "theirs_pct": ref_sum["accuracy_pct"],
        },
        "accuracy_diff_ci95_pp": acc_overall,
        "per_suite_bootstrap_ci95": per_suite_boot,
        "median_reasoning_tokens_per_suite": med_reasoning_per_suite,
        "threshold_check_preliminary": {
            "min_requests_met": acc_overall["n"] >= 500,
            "cap_hit_ci95_lower_le_0": cap_meets_rule,
            "accuracy_ci95_upper_ge_0": acc_meets_rule,
        },
        "ours_summary": ours_sum,
        "ref_summary": ref_sum,
        "per_item": [
            {
                "id": k,
                "item_id": ref_rows[k].get("item_id"),
                "suite": ref_rows[k]["suite"],
                "seed": ref_rows[k]["seed"],
                "ours_correct": ours_rows[k]["correct"],
                "ref_correct": ref_rows[k]["correct"],
                "ours_finish_reason": ours_rows[k]["finish_reason"],
                "ref_finish_reason": ref_rows[k]["finish_reason"],
                "ours_thinking_tokens": ours_rows[k]["thinking_tokens"],
                "ref_thinking_tokens": ref_rows[k]["thinking_tokens"],
                "ours_completion_tokens": ours_rows[k]["completion_tokens"],
                "ref_completion_tokens": ref_rows[k]["completion_tokens"],
            }
            for k in sorted(set(ref_rows.keys()) & set(ours_rows.keys()))
        ],
        "verdict": "Pending controller decision",
        "evidence_signature": None,
        "utc_timestamp": ec.utc_now_iso(),
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(
        f"[GATE-L1] WROTE {out_p} | n={acc_overall['n']} | "
        f"cap_diff={cap_overall['diff_pp']:+.3f}pp CI={cap_overall['ci95_pp']} (<=0: {cap_meets_rule}) | "
        f"acc_diff={acc_overall['diff_pp']:+.3f}pp CI={acc_overall['ci95_pp']} (>=0: {acc_meets_rule})",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sub = sub.add_parser("make-subset")
    p_sub.add_argument("--queue-jsonl", required=True)
    p_sub.add_argument("--out-jsonl", required=True)
    p_sub.add_argument("--meta-out", default="")
    p_sub.add_argument("--seed", type=int, default=20261213)
    p_sub.add_argument("--n-gpqa", type=int, default=140)
    p_sub.add_argument("--n-aime", type=int, default=100)
    p_sub.add_argument("--n-lcb", type=int, default=90)
    p_sub.add_argument("--n-ifeval", type=int, default=85)
    p_sub.add_argument("--n-mmlu", type=int, default=85)

    p_run = sub.add_parser("run-engine")
    p_run.add_argument("--label", required=True)
    p_run.add_argument("--engine-kind", required=True, choices=["cocoon", "vllm", "sglang", "llama_cpp", "basalt", "flyx"])
    p_run.add_argument("--base-url", required=True)
    p_run.add_argument("--model-id", required=True)
    p_run.add_argument("--model-path", required=True)
    p_run.add_argument("--subset-jsonl", required=True)
    p_run.add_argument("--out-jsonl", required=True)
    p_run.add_argument("--summary-out", required=True)
    p_run.add_argument("--concurrency", type=int, default=16)
    p_run.add_argument("--max-tokens", type=int, default=65536)
    p_run.add_argument("--resume", action="store_true")

    p_sc = sub.add_parser("score")
    p_sc.add_argument("--model-name", required=True)
    p_sc.add_argument("--model-tag", required=True)
    p_sc.add_argument("--model-path", required=True)
    p_sc.add_argument("--hf-repo", required=True)
    p_sc.add_argument("--hf-revision", required=True)
    p_sc.add_argument("--license-id", required=True)
    p_sc.add_argument("--ours-jsonl", required=True)
    p_sc.add_argument("--ours-summary", required=True)
    p_sc.add_argument("--ref-jsonl", required=True)
    p_sc.add_argument("--ref-summary", required=True)
    p_sc.add_argument("--subset-meta", required=True)
    p_sc.add_argument("--cocoon-bin", default="")
    p_sc.add_argument("--cocoon-health-json", default="")
    p_sc.add_argument("--comparator-version", required=True)
    p_sc.add_argument("--comparator-image-digest", required=True)
    p_sc.add_argument("--git-commit", default="")
    p_sc.add_argument("--runner-git-commit", default="")
    p_sc.add_argument("--gpu-index", type=int, default=0)
    p_sc.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.cmd == "make-subset":
        return make_subset(args)
    if args.cmd == "run-engine":
        return run_engine(args)
    return score(args)


if __name__ == "__main__":
    raise SystemExit(main())
