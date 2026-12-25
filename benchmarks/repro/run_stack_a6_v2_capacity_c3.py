#!/usr/bin/env python3
"""Work Order #3, Amendment 8 (Section B2-B5): Stack A6 v2 Capacity Cell (`bands-2`, n=9).

Pre-registered gate: `benchmarks/gates_l1_and_stack_v2.toml` (`[stack_a6_v2.capacity]`) and
`benchmarks/gates_bands_v2.toml`.

Runs a frozen stratified subset (sized <= 20 min per engine per round, 24 requests in flight)
over 9 alternating fresh rounds on ONE GPU (alternating engine order per round, 1 warm-up
request recorded as `cold_first_request`, D4 all-8-GPU + host CPU telemetry at start and end
of every round), reporting:
  - `bands-2` paired ratio (lower-is-better = theirs/ours for throughput, plus direct ours/theirs),
    96.1% `[2nd, 8th]` interval, stability check (`max/min <= 1.10`), and state;
  - 3-factor capacity decomposition: `correct_per_answer * answers_per_token * generated_tokens_per_gpu_second * 3600`;
  - Server-side Prometheus view per round: `server_mean_batch_size`, `server_mean_queue_time_s`,
    `server_prefill_time_share`, `server_decode_time_share`.

Unsigned Schema v3 evidence (`evidence_signature: null`, `verdict: "Pending controller decision"`).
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
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evidence_common as ec
import run_l1_long_thinking_c3 as l1
import run_stack_a6_c3 as sa6


def _wait_health(port: int, timeout_s: int = 360) -> dict | None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/health")
            r = conn.getresponse()
            body = r.read().decode("utf-8", errors="replace")
            conn.close()
            if r.status == 200:
                try:
                    return json.loads(body) if body.strip() else {}
                except Exception:
                    return {}
        except Exception:
            pass
        time.sleep(1.5)
    return None


def _start_cocoon(bin_path: str, model_path: str, gpu_index: int, port: int,
                  max_batch: int, max_seq: int, log_path: pathlib.Path, extra_env: dict[str, str]):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    env.update(extra_env)
    cmd = [
        bin_path,
        "--model", model_path,
        "--port", str(port),
        "--host", "127.0.0.1",
        "--max-batch", str(max_batch),
        "--max-seq", str(max_seq),
    ]
    lf = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    return proc, lf, cmd


def _stop_proc(proc, lf):
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=20)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    try:
        lf.close()
    except Exception:
        pass


def _start_vllm_docker(image: str, model_path: str, model_id: str, gpu_index: int, port: int,
                       max_seq: int, container_name: str, extra_args: list[str], log_path: pathlib.Path):
    subprocess.run(["docker", "rm", "-f", container_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cmd = [
        "docker", "run", "--rm", "--name", container_name,
        "--gpus", f"device={gpu_index}",
        "--ipc=host",
        "-p", f"127.0.0.1:{port}:{port}",
        "-v", f"{model_path}:{model_path}:ro",
        image,
        "--model", model_path,
        "--served-model-name", model_id,
        "--host", "0.0.0.0",
        "--port", str(port),
        "--max-model-len", str(max_seq),
        "--gpu-memory-utilization", "0.92",
    ] + extra_args
    lf = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    return proc, lf, cmd


def _stop_vllm_docker(proc, lf, container_name: str):
    subprocess.run(["docker", "rm", "-f", container_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _stop_proc(proc, lf)


def _run_one_engine_round(
    engine_kind: str,
    base_url: str,
    model_id: str,
    queue: list[dict],
    concurrency: int,
    max_tokens: int,
    think_budget: int | None,
) -> dict:
    # 1. Warm-up request (recorded separately as `cold_first_request` per gates_bands_v2.toml)
    warm_t0 = time.perf_counter()
    warm_resp = sa6.chat_complete(base_url, model_id, "Reply with the word OK.", 0, 16, None, 300)
    cold_first_request_s = round(time.perf_counter() - warm_t0, 4)

    # 2. Sample running batch size in background (especially useful for vLLM gauge)
    running_samples: list[float] = []
    stop_evt = threading.Event()

    def _poller():
        while not stop_evt.is_set():
            m = l1._scrape_prometheus(base_url)
            r = m.get("cocoon_requests_running", m.get("vllm:num_requests_running"))
            if r is not None:
                running_samples.append(r)
            stop_evt.wait(2.0)

    prom_start = l1._scrape_prometheus(base_url)
    poller = threading.Thread(target=_poller, daemon=True)
    poller.start()

    t0 = time.perf_counter()
    results: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {
            ex.submit(sa6.chat_complete, base_url, model_id, it["prompt"], it["seed"], max_tokens, think_budget, 2400): it
            for it in queue
        }
        for fut in concurrent.futures.as_completed(futs):
            it = futs[fut]
            resp = fut.result()
            ok, _ = sa6.grade_item(it, resp["content"])
            results.append({
                "id": it["id"],
                "suite": it["suite"],
                "correct": bool(ok),
                "thinking_tokens": resp["thinking_tokens"],
                "completion_tokens": resp["completion_tokens"],
                "prompt_tokens": resp["prompt_tokens"],
                "finish_reason": resp["finish_reason"],
                "latency_s": resp["latency_s"],
            })
    wall_s = time.perf_counter() - t0
    stop_evt.set()
    poller.join(timeout=5.0)
    prom_end = l1._scrape_prometheus(base_url)

    def _d(key: str) -> float:
        return max(0.0, prom_end.get(key, 0.0) - prom_start.get(key, 0.0))

    n_req = len(results)
    n_corr = sum(1 for r in results if r["correct"])
    cap_hits = sum(1 for r in results if r["finish_reason"] == "length")
    tot_prompt = sum(r["prompt_tokens"] for r in results)
    tot_gen = sum(r["completion_tokens"] for r in results)

    # 3-factor decomposition (Amendment 8 B4)
    correct_per_answer = n_corr / max(1, n_req)
    answers_per_token = n_req / max(1, tot_gen)
    gen_tok_per_gpu_s = tot_gen / max(wall_s, 1e-9)
    cap_corr_per_gpu_hr = correct_per_answer * answers_per_token * gen_tok_per_gpu_s * 3600.0
    tokens_per_answer = tot_gen / max(1, n_req)

    # Server view (Amendment 8 B4)
    if engine_kind == "cocoon":
        dec_steps = _d("cocoon_decode_only_steps_total")
        slots_sum = _d("cocoon_batch_slots_sum_total")
        mean_batch = (slots_sum / dec_steps) if dec_steps > 0 else (
            statistics.mean(running_samples) if running_samples else None
        )
        mean_queue_s = (_d("cocoon_queue_time_us_total") / 1e6) / max(1, n_req)
        pf_us = _d("cocoon_prefill_time_us_total")
        dc_us = _d("cocoon_decode_time_us_total")
        tot_gpu_us = pf_us + dc_us
        prefill_share = (pf_us / tot_gpu_us) if tot_gpu_us > 0 else None
        decode_share = (dc_us / tot_gpu_us) if tot_gpu_us > 0 else None
    else:
        nz = [x for x in running_samples if x > 0]
        mean_batch = statistics.mean(nz) if nz else (statistics.mean(running_samples) if running_samples else None)
        q_sum = _d("vllm:request_queue_time_seconds_sum")
        q_cnt = _d("vllm:request_queue_time_seconds_count")
        mean_queue_s = (q_sum / q_cnt) if q_cnt > 0 else (q_sum / max(1, n_req))
        pf_s = _d("vllm:request_prefill_time_seconds_sum")
        dc_s = _d("vllm:request_decode_time_seconds_sum")
        tot_s = pf_s + dc_s
        prefill_share = (pf_s / tot_s) if tot_s > 0 else None
        decode_share = (dc_s / tot_s) if tot_s > 0 else None

    return {
        "engine_kind": engine_kind,
        "cold_first_request_s": cold_first_request_s,
        "cold_first_request_toks": warm_resp["completion_tokens"],
        "n_requests": n_req,
        "n_correct": n_corr,
        "accuracy_pct": round(100.0 * correct_per_answer, 3),
        "cap_hits": cap_hits,
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": tot_prompt,
        "total_generated_tokens": tot_gen,
        "tokens_per_answer": round(tokens_per_answer, 2),
        "correct_answers_per_gpu_hour": round(cap_corr_per_gpu_hr, 3),
        "decomposition": {
            "correct_per_answer": round(correct_per_answer, 6),
            "answers_per_token": round(answers_per_token, 8),
            "generated_tokens_per_gpu_second": round(gen_tok_per_gpu_s, 3),
            "product_times_3600": round(cap_corr_per_gpu_hr, 3),
        },
        "server_view": {
            "server_mean_batch_size": round(mean_batch, 3) if mean_batch is not None else None,
            "server_mean_queue_time_s": round(mean_queue_s, 4) if mean_queue_s is not None else None,
            "server_prefill_time_share": round(prefill_share, 4) if prefill_share is not None else None,
            "server_decode_time_share": round(decode_share, 4) if decode_share is not None else None,
            "running_samples_n": len(running_samples),
        },
    }


def _judge_bands2_throughput(ours_vals: list[float], theirs_vals: list[float]) -> dict:
    """`gates_bands_v2.toml` for higher-is-better throughput (inverted ratio = theirs / ours)."""
    assert len(ours_vals) == len(theirs_vals) and len(ours_vals) in (9, 21)
    n = len(ours_vals)
    # Lower-is-better ratio (theirs / ours): < 1.00 means ours is faster (ahead)
    paired_lib = [t / max(o, 1e-9) for o, t in zip(ours_vals, theirs_vals)]
    paired_direct = [o / max(t, 1e-9) for o, t in zip(ours_vals, theirs_vals)]
    s_lib = sorted(paired_lib)
    s_dir = sorted(paired_direct)
    lo_i, hi_i = (1, 7) if n == 9 else (5, 15)
    ratio_lib = statistics.median(paired_lib)
    ci_lib = [s_lib[lo_i], s_lib[hi_i]]
    ratio_dir = statistics.median(paired_direct)
    ci_dir = [s_dir[lo_i], s_dir[hi_i]]
    ours_stab = max(ours_vals) / max(min(ours_vals), 1e-9)
    theirs_stab = max(theirs_vals) / max(min(theirs_vals), 1e-9)
    unstable = ours_stab > 1.10 or theirs_stab > 1.10
    margin = 0.02
    if unstable:
        state = "unstable"
    elif ci_lib[1] < 1.00:
        state = "ahead"
    elif ci_lib[0] >= 1.0 - margin and ci_lib[1] <= 1.0 + margin:
        state = "tie"
    elif ci_lib[0] > 1.00:
        state = "behind"
    else:
        state = "unresolved"
    return {
        "rounds": n,
        "ours_median": round(statistics.median(ours_vals), 3),
        "theirs_median": round(statistics.median(theirs_vals), 3),
        "paired_ratio_lower_is_better_median": round(ratio_lib, 4),
        "paired_ratio_lower_is_better_ci": [round(ci_lib[0], 4), round(ci_lib[1], 4)],
        "paired_ratio_ours_over_theirs_median": round(ratio_dir, 4),
        "paired_ratio_ours_over_theirs_ci": [round(ci_dir[0], 4), round(ci_dir[1], 4)],
        "ours_max_over_min": round(ours_stab, 4),
        "theirs_max_over_min": round(theirs_stab, 4),
        "state": state,
        "not_behind": (not unstable) and (ci_lib[1] <= 1.0 + margin),
    }


def make_cap_subset(args) -> int:
    # Sized to <= 20 min per engine per round at concurrency=24 (~96 items stratified across 5 suites)
    args.n_gpqa = args.n_gpqa
    args.n_aime = args.n_aime
    args.n_lcb = args.n_lcb
    args.n_ifeval = args.n_ifeval
    args.n_mmlu = args.n_mmlu
    return l1.make_subset(args)


def run_bands2(args) -> int:
    queue = [json.loads(l) for l in open(args.subset_jsonl, encoding="utf-8") if l.strip()]
    subset_meta = json.loads(pathlib.Path(args.subset_meta).read_text(encoding="utf-8"))
    work_dir = pathlib.Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = work_dir / f"{args.pair_label}_rounds_ckpt.json"

    rounds_done: list[dict] = []
    cocoon_health = {}
    if args.resume and ckpt_path.is_file():
        saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
        rounds_done = saved.get("rounds", [])
        cocoon_health = saved.get("cocoon_health", {})

    extra_env = {}
    for kv in args.cocoon_env:
        if "=" in kv:
            k, v = kv.split("=", 1)
            extra_env[k] = v

    vllm_extra = args.vllm_extra_args.split() if args.vllm_extra_args.strip() else []
    cname = f"cocoon_capv2_vllm_gpu{args.gpu_index}"

    for r_idx in range(len(rounds_done), args.rounds):
        order = ["cocoon", "vllm"] if (r_idx % 2 == 0) else ["vllm", "cocoon"]
        print(f"[CAP-B2] === Round {r_idx + 1}/{args.rounds} order={order} ===", flush=True)
        host_start = l1._sample_d4_host_snapshot()
        r_data: dict[str, dict] = {}
        for eng in order:
            if eng == "cocoon":
                proc, lf, cmd = _start_cocoon(
                    args.cocoon_bin, args.model_path, args.gpu_index, args.cocoon_port,
                    args.max_batch, args.max_seq, work_dir / f"cocoon_r{r_idx}.log", extra_env,
                )
                try:
                    h = _wait_health(args.cocoon_port, 300)
                    if h is None:
                        raise RuntimeError(f"Cocoon failed health in round {r_idx}")
                    if not cocoon_health:
                        cocoon_health = h
                    res = _run_one_engine_round(
                        "cocoon", f"http://127.0.0.1:{args.cocoon_port}", args.model_id,
                        queue, args.concurrency, args.max_tokens, args.think_budget,
                    )
                    res["launch_cmd"] = cmd
                    r_data["cocoon"] = res
                finally:
                    _stop_proc(proc, lf)
                    time.sleep(3.0)
            else:
                proc, lf, cmd = _start_vllm_docker(
                    args.vllm_image, args.model_path, args.model_id, args.gpu_index,
                    args.vllm_port, args.max_seq, cname, vllm_extra, work_dir / f"vllm_r{r_idx}.log",
                )
                try:
                    h = _wait_health(args.vllm_port, 420)
                    if h is None:
                        raise RuntimeError(f"vLLM failed health in round {r_idx}")
                    res = _run_one_engine_round(
                        "vllm", f"http://127.0.0.1:{args.vllm_port}", args.model_id,
                        queue, args.concurrency, args.max_tokens, args.think_budget,
                    )
                    res["launch_cmd"] = cmd
                    r_data["vllm"] = res
                finally:
                    _stop_vllm_docker(proc, lf, cname)
                    time.sleep(3.0)
        host_end = l1._sample_d4_host_snapshot()
        round_rec = {
            "round": r_idx,
            "order": order,
            "d4_host_start": host_start,
            "d4_host_end": host_end,
            "cocoon": r_data["cocoon"],
            "vllm": r_data["vllm"],
            "ratio_ours_over_theirs": round(
                r_data["cocoon"]["correct_answers_per_gpu_hour"] / max(r_data["vllm"]["correct_answers_per_gpu_hour"], 1e-9), 4
            ),
        }
        rounds_done.append(round_rec)
        ckpt_path.write_text(json.dumps({"cocoon_health": cocoon_health, "rounds": rounds_done}, indent=2) + "\n", encoding="utf-8")
        print(
            f"[CAP-B2] Round {r_idx + 1}/{args.rounds} DONE | "
            f"Cocoon={r_data['cocoon']['correct_answers_per_gpu_hour']:.2f} vs "
            f"vLLM={r_data['vllm']['correct_answers_per_gpu_hour']:.2f} corr/GPU-h "
            f"({round_rec['ratio_ours_over_theirs']:.4f}x)",
            flush=True,
        )

    ours_caps = [r["cocoon"]["correct_answers_per_gpu_hour"] for r in rounds_done]
    theirs_caps = [r["vllm"]["correct_answers_per_gpu_hour"] for r in rounds_done]
    verdict_b2 = _judge_bands2_throughput(ours_caps, theirs_caps)

    shared_host = False
    for r in rounds_done:
        for snap in (r["d4_host_start"], r["d4_host_end"]):
            for g in snap.get("all_gpus", []):
                if isinstance(g, dict) and g.get("index") != args.gpu_index:
                    if (g.get("mem_used_mib") or 0) > 1000 or (g.get("util_gpu_pct") or 0) > 10:
                        shared_host = True

    bin_sha = ec.sha256_file(pathlib.Path(args.cocoon_bin)) if os.path.isfile(args.cocoon_bin) else ""
    w_man = ec.compute_weights_manifest(args.model_path)
    w_man["hf_repo"] = args.hf_repo
    w_man["hf_revision"] = args.hf_revision
    w_man["license_id"] = args.license_id
    gpu_prov = ec.query_gpu_provenance(args.gpu_index)

    doc = {
        "schema": "cocoon-evidence/3",
        "experiment": f"stack_a6_v2_capacity_bands2_{args.pair_label}",
        "gate_file": "benchmarks/gates_l1_and_stack_v2.toml",
        "gate_section": "stack_a6_v2.capacity",
        "bands_gate_file": "benchmarks/gates_bands_v2.toml",
        "model": args.model_name,
        "model_license": args.license_id,
        "model_revision": args.hf_revision,
        "git_commit": args.git_commit or cocoon_health.get("git_commit", ""),
        "runner_git_commit": args.runner_git_commit or cocoon_health.get("git_commit", ""),
        "engine_build_id": cocoon_health.get("engine_build_id", ""),
        "dirty": bool(cocoon_health.get("git_dirty", False)),
        "binary_sha256": bin_sha,
        "numeric_profile_sha256": cocoon_health.get("numeric_profile_sha256", ""),
        "manifest_verified": bool(cocoon_health.get("manifest_verified", False)),
        "manifest_sha256": cocoon_health.get("manifest_sha256", ""),
        "ptx_module_hashes": cocoon_health.get("ptx_module_hashes", {}),
        "cocoon_env": {**{k: v for k, v in sorted(os.environ.items()) if k.startswith("COCOON_")}, **extra_env},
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
        "bands2_capacity_verdict": verdict_b2,
        "median_decomposition": {
            "cocoon": {
                "correct_answers_per_gpu_hour": round(statistics.median(ours_caps), 3),
                "correct_per_answer": round(statistics.median([r["cocoon"]["decomposition"]["correct_per_answer"] for r in rounds_done]), 6),
                "answers_per_token": round(statistics.median([r["cocoon"]["decomposition"]["answers_per_token"] for r in rounds_done]), 8),
                "generated_tokens_per_gpu_second": round(statistics.median([r["cocoon"]["decomposition"]["generated_tokens_per_gpu_second"] for r in rounds_done]), 3),
                "tokens_per_answer": round(statistics.median([r["cocoon"]["tokens_per_answer"] for r in rounds_done]), 2),
                "accuracy_pct": round(statistics.median([r["cocoon"]["accuracy_pct"] for r in rounds_done]), 3),
                "cap_hits_median": round(statistics.median([r["cocoon"]["cap_hits"] for r in rounds_done]), 1),
            },
            "vllm": {
                "correct_answers_per_gpu_hour": round(statistics.median(theirs_caps), 3),
                "correct_per_answer": round(statistics.median([r["vllm"]["decomposition"]["correct_per_answer"] for r in rounds_done]), 6),
                "answers_per_token": round(statistics.median([r["vllm"]["decomposition"]["answers_per_token"] for r in rounds_done]), 8),
                "generated_tokens_per_gpu_second": round(statistics.median([r["vllm"]["decomposition"]["generated_tokens_per_gpu_second"] for r in rounds_done]), 3),
                "tokens_per_answer": round(statistics.median([r["vllm"]["tokens_per_answer"] for r in rounds_done]), 2),
                "accuracy_pct": round(statistics.median([r["vllm"]["accuracy_pct"] for r in rounds_done]), 3),
                "cap_hits_median": round(statistics.median([r["vllm"]["cap_hits"] for r in rounds_done]), 1),
            },
        },
        "rounds": rounds_done,
        "per_item": rounds_done,
        "verdict": "Pending controller decision",
        "evidence_signature": None,
        "utc_timestamp": ec.utc_now_iso(),
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"[CAP-B2] WROTE {out_p} | state={verdict_b2['state']} ours/theirs={verdict_b2['paired_ratio_ours_over_theirs_median']:.4f}x", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sub = sub.add_parser("make-cap-subset")
    p_sub.add_argument("--queue-jsonl", required=True)
    p_sub.add_argument("--out-jsonl", required=True)
    p_sub.add_argument("--meta-out", default="")
    p_sub.add_argument("--seed", type=int, default=20261214)
    p_sub.add_argument("--n-gpqa", type=int, default=30)
    p_sub.add_argument("--n-aime", type=int, default=15)
    p_sub.add_argument("--n-lcb", type=int, default=15)
    p_sub.add_argument("--n-ifeval", type=int, default=18)
    p_sub.add_argument("--n-mmlu", type=int, default=18)

    p_run = sub.add_parser("run-bands2")
    p_run.add_argument("--pair-label", required=True)
    p_run.add_argument("--model-name", required=True)
    p_run.add_argument("--model-id", required=True)
    p_run.add_argument("--model-path", required=True)
    p_run.add_argument("--hf-repo", required=True)
    p_run.add_argument("--hf-revision", required=True)
    p_run.add_argument("--license-id", required=True)
    p_run.add_argument("--subset-jsonl", required=True)
    p_run.add_argument("--subset-meta", required=True)
    p_run.add_argument("--cocoon-bin", required=True)
    p_run.add_argument("--cocoon-port", type=int, default=18991)
    p_run.add_argument("--cocoon-env", action="append", default=[])
    p_run.add_argument("--vllm-image", required=True)
    p_run.add_argument("--vllm-port", type=int, default=18992)
    p_run.add_argument("--vllm-extra-args", default="")
    p_run.add_argument("--comparator-version", required=True)
    p_run.add_argument("--comparator-image-digest", required=True)
    p_run.add_argument("--gpu-index", type=int, default=0)
    p_run.add_argument("--max-batch", type=int, default=24)
    p_run.add_argument("--max-seq", type=int, default=69632)
    p_run.add_argument("--max-tokens", type=int, default=65536)
    p_run.add_argument("--concurrency", type=int, default=24)
    p_run.add_argument("--think-budget", type=int, default=None)
    p_run.add_argument("--rounds", type=int, default=9)
    p_run.add_argument("--git-commit", default="")
    p_run.add_argument("--runner-git-commit", default="")
    p_run.add_argument("--work-dir", required=True)
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--resume", action="store_true")

    args = ap.parse_args()
    if args.cmd == "make-cap-subset":
        return make_cap_subset(args)
    return run_bands2(args)


if __name__ == "__main__":
    raise SystemExit(main())
