#!/usr/bin/env python3
"""
Work Order #3 (Gates I1, I2 & Ledger E3): Clean Cycle 3 Schema v3 Unsigned Runner.

Runs on one clean tagged Cocoon build (dirty=false):
  - I1: Live HTTP Open-Loop Invariance (>= 10,000 independent HTTP pairs,
        p50_generated_tokens >= 256, all 9 axes, 0 mismatches).
  - I2: Process-restart + second-GPU invariance (>= 1,000 requests on GPU A,
        GPU A after full process restart, and GPU B, 0 mismatches).
  - E3: Live Tier-1 cocoon-record/3 ledger on GPU B -> strict cocoon-verify
        (--pubkey + --anchor-series) -> cross-GPU cocoon-verify replay against GPU A
        -> GDPR subject shred -> strict cocoon-verify post-shred.

All outputs are strictly unsigned (evidence_signature=null, Rule R2) and include
full Amendment 1 provenance (weights_manifest, PCIe gen/width, power limit).
"""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
import pathlib
import random
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evidence_common as ec


def start_cocoon(
    bin_path: str,
    model_path: str,
    gpu_id: str,
    port: int,
    log_path: pathlib.Path,
    max_seq: int = 33280,
    mtp: int = 0,
    extra_args: list[str] | None = None,
    env_extra: dict[str, str] | None = None,
):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    if mtp > 0:
        env["COCOON_QWEN4_MTP"] = str(mtp)
    else:
        env.pop("COCOON_QWEN4_MTP", None)
    if env_extra:
        env.update(env_extra)
    cmd = [
        bin_path, "--model", model_path, "--profile", "attested",
        "--host", "127.0.0.1", "--port", str(port),
        "--max-seq", str(max_seq), "--max-batch", "64",
    ]
    if mtp > 0:
        cmd.extend(["--spec-k", str(mtp + 1)])
    if extra_args:
        cmd.extend(extra_args)
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 180:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    health = json.loads(r.read().decode("utf-8"))
                    return proc, log_f, health
        except Exception:
            pass
        if proc.poll() is not None:
            log_f.close()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
            raise RuntimeError(f"Cocoon exited early on GPU {gpu_id} (rc={proc.returncode}):\n{tail}")
        time.sleep(0.4)
    proc.kill()
    log_f.close()
    raise RuntimeError(f"Cocoon failed to start on GPU {gpu_id}:{port}")


def stop_proc(proc, log_f):
    if proc is not None:
        proc.terminate()
        try:
            proc.wait(timeout=12)
        except Exception:
            proc.kill()
            proc.wait()
    if log_f is not None:
        try:
            log_f.close()
        except Exception:
            pass
    time.sleep(1.5)


def chat_call(port: int, payload: dict, extra_headers=None, timeout: int = 300) -> dict:
    body = json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json"}
    if extra_headers:
        hdrs.update(extra_headers)
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST", "/v1/chat/completions", body=body, headers=hdrs)
    r = c.getresponse()
    raw = r.read().decode("utf-8", errors="replace")
    c.close()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {raw[:300]}")
    d = json.loads(raw)
    ch = d["choices"][0]
    msg = ch.get("message") or {}
    txt = msg.get("content") or ""
    reas = msg.get("reasoning_content") or ""
    lps = []
    if ch.get("logprobs") and ch["logprobs"].get("content"):
        lps = [round(float(x.get("logprob", 0.0)), 6) for x in ch["logprobs"]["content"]]
    usage = d.get("usage") or {}
    return {
        "text": txt,
        "reasoning": reas,
        "finish_reason": ch.get("finish_reason") or "",
        "logprobs": lps,
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "sig": hashlib.sha256(json.dumps([txt, reas, lps], ensure_ascii=False).encode("utf-8")).hexdigest(),
    }


def reset_prefix_cache(port: int):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("POST", "/reset_prefix_cache", body=b"{}", headers={"Content-Type": "application/json"})
    r = c.getresponse()
    r.read()
    c.close()


def fire_and_abort(port: int, payload: dict):
    body = json.dumps(payload).encode("utf-8")
    s = socket.create_connection(("127.0.0.1", port), timeout=10)
    req = (
        f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
    ).encode("utf-8") + body
    s.sendall(req)
    try:
        s.recv(256)
    except Exception:
        pass
    s.close()


def base_envelope(
    experiment: str,
    health: dict,
    args,
    gpu_prov: dict,
    w_manifest: dict,
    in_sha: str,
    bin_sha: str,
    cmd_line: str,
    cocoon_env: dict,
) -> dict:
    return {
        "schema": "cocoon-evidence/3",
        "experiment": experiment,
        "model_name": args.model_name,
        "model_path": args.model_path,
        "batch_invariant": bool(health.get("batch_invariant", True)),
        "git_commit": args.git_commit or health.get("git_commit", ""),
        "engine_build_id": health.get("engine_build_id", ""),
        "dirty": bool(health.get("git_dirty", False)),
        "binary_sha256": bin_sha,
        "numeric_profile_sha256": health.get("numeric_profile_sha256", ""),
        "manifest_verified": bool(health.get("manifest_verified", False)),
        "manifest_sha256": health.get("manifest_sha256", ""),
        "ptx_module_hashes": health.get("ptx_module_hashes", {}),
        "cocoon_env": cocoon_env,
        "command_line": cmd_line,
        "input_set_sha256": in_sha,
        "weights_manifest": w_manifest,
        "weights_manifest_sha256": w_manifest["weights_manifest_sha256"],
        **gpu_prov,
        "verdict": "Pending controller decision",
        "evidence_signature": None,
        "utc_timestamp": ec.utc_now_iso(),
    }


def run_i1(args, out_dir: pathlib.Path, w_manifest: dict, bin_sha: str):
    print(f"[I1] Running 9-axis live HTTP invariance (>=10,000 pairs) on GPU {args.gpu_a}...", flush=True)
    in_path = pathlib.Path(args.i1_jsonl)
    in_sha = ec.sha256_file(in_path)
    raw_prompts = [json.loads(l) for l in in_path.open(encoding="utf-8") if l.strip()]
    pool = raw_prompts[:64]
    long_docs_txt = [r["messages"][0]["content"] for r in raw_prompts[64:96]]
    gpu_prov = ec.query_gpu_provenance(args.gpu_a)

    port = args.port_a
    proc, log_f, health = start_cocoon(
        args.cocoon_bin, args.model_path, args.gpu_a, port,
        out_dir / f"i1_gpu{args.gpu_a}_mtp0.log", max_seq=33280, mtp=0,
        extra_args=["--no-ledger"],
    )
    t_start = time.time()
    axis_results = {}
    all_gen_lens = []

    try:
        reset_prefix_cache(port)
        ref_greedy = []
        for idx, item in enumerate(pool):
            r = chat_call(port, {
                "model": args.model_id, "messages": item["messages"],
                "temperature": 0.0, "max_tokens": 256, "ignore_eos": True, "logprobs": True,
            })
            ref_greedy.append(r)
            if (idx + 1) % 16 == 0:
                print(f"  [I1 ref greedy] {idx + 1}/64 (tok={r['completion_tokens']})", flush=True)

        ref_seeded = [
            chat_call(port, {
                "model": args.model_id, "messages": pool[idx]["messages"],
                "temperature": 0.8, "top_p": 0.95, "top_k": 20, "seed": 42 + idx,
                "max_tokens": 256, "ignore_eos": True, "logprobs": True,
            })
            for idx in range(32)
        ]
        ref_think_off = [
            chat_call(port, {
                "model": args.model_id, "messages": pool[idx]["messages"],
                "temperature": 0.0, "max_tokens": 256, "ignore_eos": True, "logprobs": True,
                "enable_thinking": False, "chat_template_kwargs": {"enable_thinking": False},
            })
            for idx in range(32)
        ]

        mt_turn1_msgs = [pool[i]["messages"] for i in range(16)]
        mt_turn2_msgs = []
        ref_mt_cold = []
        for i in range(16):
            t2 = list(mt_turn1_msgs[i]) + [
                {"role": "assistant", "content": ref_greedy[i]["text"]},
                {"role": "user", "content": "Now restate your conclusion in bullet points and expand the analysis."},
            ]
            mt_turn2_msgs.append(t2)
            reset_prefix_cache(port)
            ref_mt_cold.append(chat_call(port, {
                "model": args.model_id, "messages": t2,
                "temperature": 0.0, "max_tokens": 256, "ignore_eos": True, "logprobs": True,
            }))

        long_src = [r["messages"][0]["content"] for r in raw_prompts if len(r["messages"][0]["content"]) > 400]
        base_blob = "\n\n".join(long_src)
        real_32k_prompts = [
            [{"role": "user", "content": f"REALDOC32K-{di}: " + (base_blob * 8)[:105000] + "\nSummarize the key facts."}]
            for di in range(4)
        ]
        ref_32k = [
            chat_call(port, {
                "model": args.model_id, "messages": msgs,
                "temperature": 0.0, "max_tokens": 64, "ignore_eos": True, "logprobs": True,
            })
            for msgs in real_32k_prompts
        ]
        print(f"[I1] References ready in {time.time() - t_start:.1f}s.", flush=True)

        rng = random.Random(2026121111)

        def run_batch_axis(name, n_target_pairs, wave_sizes, mode="greedy", stagger_ms=0.0, with_cancel=False, with_prefix_reset=False):
            pairs = 0
            mismatches = 0
            first_mm = None
            t0 = time.time()
            wave_idx = 0
            while pairs < n_target_pairs:
                b = wave_sizes[wave_idx % len(wave_sizes)]
                if with_prefix_reset and wave_idx % 2 == 0:
                    reset_prefix_cache(port)
                idxs = [rng.randrange(64 if mode == "greedy" else 32) for _ in range(b)]
                cancels = []
                if with_cancel:
                    for c_i in range(2):
                        cancels.append({
                            "model": args.model_id,
                            "messages": [{"role": "user", "content": f"CANCEL-{wave_idx}-{c_i}: " + long_docs_txt[(wave_idx + c_i) % len(long_docs_txt)]}],
                            "temperature": 0.0, "max_tokens": 256, "stream": True, "ignore_eos": True,
                        })

                def call_idx(pos_and_idx):
                    pos, pi = pos_and_idx
                    if stagger_ms > 0:
                        time.sleep((pos % 16) * (stagger_ms / 1000.0))
                    if mode == "greedy":
                        pl = {"model": args.model_id, "messages": pool[pi]["messages"], "temperature": 0.0, "max_tokens": 256, "ignore_eos": True, "logprobs": True}
                        ref = ref_greedy[pi]
                    elif mode == "seeded":
                        pl = {"model": args.model_id, "messages": pool[pi]["messages"], "temperature": 0.8, "top_p": 0.95, "top_k": 20, "seed": 42 + pi, "max_tokens": 256, "ignore_eos": True, "logprobs": True}
                        ref = ref_seeded[pi]
                    else:
                        pl = {"model": args.model_id, "messages": pool[pi]["messages"], "temperature": 0.0, "max_tokens": 256, "ignore_eos": True, "logprobs": True, "enable_thinking": False, "chat_template_kwargs": {"enable_thinking": False}}
                        ref = ref_think_off[pi]
                    return pi, chat_call(port, pl), ref

                with concurrent.futures.ThreadPoolExecutor(max_workers=b + len(cancels)) as ex:
                    cfuts = [ex.submit(fire_and_abort, port, cp) for cp in cancels]
                    futs = [ex.submit(call_idx, (pos, pi)) for pos, pi in enumerate(idxs)]
                    for f in futs:
                        pi, res, ref = f.result()
                        pairs += 1
                        all_gen_lens.append(res["completion_tokens"])
                        if res["sig"] != ref["sig"]:
                            mismatches += 1
                            if first_mm is None:
                                first_mm = {"wave": wave_idx, "prompt_idx": pi, "cand_sig": res["sig"], "ref_sig": ref["sig"]}
                    for cf in cfuts:
                        cf.result()
                wave_idx += 1
                if pairs % 1024 < b:
                    print(f"  [I1 {name}] pairs={pairs}/{n_target_pairs} mm={mismatches} ({time.time() - t0:.1f}s)", flush=True)
            ub95 = round(3.0 / max(1, pairs), 6) if mismatches == 0 else None
            axis_results[name] = {
                "pairs": pairs, "mismatches": mismatches,
                "ub95_failure_rate": ub95, "elapsed_s": round(time.time() - t0, 2),
                "first_mismatch": first_mm,
            }
            print(f"[I1 {name}] DONE: {mismatches}/{pairs} (ub95<={ub95}) in {time.time() - t0:.1f}s", flush=True)

        run_batch_axis("batch_composition", 3840, [64, 33, 64, 16, 9, 8, 5, 3, 2, 1, 64, 32], mode="greedy")
        run_batch_axis("arrival_timing", 1280, [64, 32, 48, 64], mode="greedy", stagger_ms=12.0)
        run_batch_axis("prefill_segmentation", 1280, [64, 48, 64, 32], mode="greedy")

        mm32 = 0
        p32 = 0
        for w32 in range(4):
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                f_long = [ex.submit(chat_call, port, {"model": args.model_id, "messages": real_32k_prompts[j], "temperature": 0.0, "max_tokens": 64, "ignore_eos": True, "logprobs": True}) for j in range(len(real_32k_prompts))]
                f_short = [ex.submit(chat_call, port, {"model": args.model_id, "messages": pool[(w32 * 4 + j) % 64]["messages"], "temperature": 0.0, "max_tokens": 256, "ignore_eos": True, "logprobs": True}) for j in range(4)]
                for j, fl in enumerate(f_long):
                    p32 += 1
                    if fl.result()["sig"] != ref_32k[j]["sig"]:
                        mm32 += 1
                for j, fs in enumerate(f_short):
                    res = fs.result()
                    p32 += 1
                    all_gen_lens.append(res["completion_tokens"])
                    if res["sig"] != ref_greedy[(w32 * 4 + j) % 64]["sig"]:
                        mm32 += 1
        axis_results["prefill_segmentation"]["pairs"] += p32
        axis_results["prefill_segmentation"]["mismatches"] += mm32
        axis_results["prefill_segmentation"]["real_32k_doc_pairs"] = p32
        axis_results["prefill_segmentation"]["real_32k_doc_mismatches"] = mm32
        if axis_results["prefill_segmentation"]["mismatches"] == 0:
            axis_results["prefill_segmentation"]["ub95_failure_rate"] = round(3.0 / axis_results["prefill_segmentation"]["pairs"], 6)

        run_batch_axis("prefix_cache", 1024, [64, 64, 32, 64], mode="greedy", with_prefix_reset=True)
        run_batch_axis("sampling_seeded", 1024, [64, 32, 64], mode="seeded")
        run_batch_axis("thinking_budget", 640, [64, 32, 64], mode="think_off")
        run_batch_axis("cancellation_slot_reuse", 640, [64, 32, 64], mode="greedy", with_cancel=True)

        t0 = time.time()
        mt_pairs = 0
        mt_mm = 0
        mt_first = None
        for wave in range(32):
            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
                _ = list(ex.map(lambda m: chat_call(port, {"model": args.model_id, "messages": m, "temperature": 0.0, "max_tokens": 64, "ignore_eos": True}), mt_turn1_msgs))
            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
                res2 = list(ex.map(lambda m: chat_call(port, {"model": args.model_id, "messages": m, "temperature": 0.0, "max_tokens": 256, "ignore_eos": True, "logprobs": True}), mt_turn2_msgs))
            for i, r2 in enumerate(res2):
                mt_pairs += 1
                all_gen_lens.append(r2["completion_tokens"])
                if r2["sig"] != ref_mt_cold[i]["sig"]:
                    mt_mm += 1
                    if mt_first is None:
                        mt_first = {"wave": wave, "idx": i}
        axis_results["warm_multiturn_vs_cold"] = {
            "pairs": mt_pairs, "mismatches": mt_mm,
            "ub95_failure_rate": round(3.0 / max(1, mt_pairs), 6) if mt_mm == 0 else None,
            "elapsed_s": round(time.time() - t0, 2),
            "first_mismatch": mt_first,
        }
        print(f"[I1 warm_multiturn_vs_cold] DONE: {mt_mm}/{mt_pairs} in {time.time() - t0:.1f}s", flush=True)
    finally:
        stop_proc(proc, log_f)

    proc_mtp, log_mtp, _ = start_cocoon(
        args.cocoon_bin, args.model_path, args.gpu_a, port,
        out_dir / f"i1_gpu{args.gpu_a}_mtp2.log", max_seq=8192, mtp=2,
        extra_args=["--no-ledger"],
    )
    try:
        t0 = time.time()
        mtp_pairs = 0
        mtp_mm = 0
        mtp_first = None
        for wave in range(2):
            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
                res_m = list(ex.map(lambda item: chat_call(port, {"model": args.model_id, "messages": item["messages"], "temperature": 0.0, "max_tokens": 256, "ignore_eos": True, "logprobs": True}), pool))
            for i, rm in enumerate(res_m):
                mtp_pairs += 1
                all_gen_lens.append(rm["completion_tokens"])
                if rm["text"] != ref_greedy[i]["text"] or rm["reasoning"] != ref_greedy[i]["reasoning"]:
                    mtp_mm += 1
                    if mtp_first is None:
                        mtp_first = {"wave": wave, "idx": i}
        axis_results["mtp_depth"] = {
            "pairs": mtp_pairs, "mismatches": mtp_mm, "mtp_depth_tested": 2,
            "ub95_failure_rate": round(3.0 / max(1, mtp_pairs), 6) if mtp_mm == 0 else None,
            "elapsed_s": round(time.time() - t0, 2),
            "first_mismatch": mtp_first,
        }
        print(f"[I1 mtp_depth] DONE: {mtp_mm}/{mtp_pairs} in {time.time() - t0:.1f}s", flush=True)
    finally:
        stop_proc(proc_mtp, log_mtp)

    tot_pairs = sum(v["pairs"] for v in axis_results.values())
    tot_mm = sum(v["mismatches"] for v in axis_results.values())
    all_gen_lens.sort()
    p50_gen = all_gen_lens[len(all_gen_lens) // 2] if all_gen_lens else 0

    doc = base_envelope(
        "i1_http_open_loop_10k_c3", health, args, gpu_prov, w_manifest, in_sha, bin_sha,
        f"CUDA_VISIBLE_DEVICES={args.gpu_a} {args.cocoon_bin} --model {args.model_path} --profile attested (I1 10K HTTP 9-axis)",
        {"CUDA_VISIBLE_DEVICES": str(args.gpu_a)},
    )
    doc.update({
        "total_pairs": tot_pairs,
        "total_mismatches": tot_mm,
        "ub95_failure_rate": round(3.0 / max(1, tot_pairs), 6) if tot_mm == 0 else None,
        "generated_tokens_p50": p50_gen,
        "generated_tokens_min": min(all_gen_lens) if all_gen_lens else 0,
        "axes_covered": list(axis_results.keys()),
        "axes": axis_results,
        "per_item": [{"axis": k, **v} for k, v in axis_results.items()],
        "elapsed_s": round(time.time() - t_start, 2),
    })
    out_p = out_dir / "qwen4_i1_http_openloop_10k_c3.json"
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"[I1] WROTE {out_p}: {tot_mm}/{tot_pairs} mismatches | p50_gen={p50_gen}", flush=True)


def run_i2_and_e3(args, out_dir: pathlib.Path, w_manifest: dict, bin_sha: str):
    print(f"[I2+E3] Running 1,000-req restart + 2nd GPU ({args.gpu_a} vs {args.gpu_b}) + Ledger v3 replay...", flush=True)
    in_path = pathlib.Path(args.i1_jsonl)
    in_sha = ec.sha256_file(in_path)
    raw_prompts = [json.loads(l) for l in in_path.open(encoding="utf-8") if l.strip()]
    reqs_1000 = []
    suffixes = ["", "\nAnswer concisely.", "\nInclude one key number or detail."]
    for i in range(1000):
        base = raw_prompts[i % len(raw_prompts)]["messages"]
        suf = suffixes[i // len(raw_prompts)] if (i // len(raw_prompts)) < len(suffixes) else f"\nVariant {i}."
        msgs = list(base)
        msgs[-1] = {"role": msgs[-1]["role"], "content": msgs[-1]["content"] + suf}
        reqs_1000.append({"id": f"i2-{i:04d}", "messages": msgs})

    def run_1000_on(port: int, tag: str) -> list[str]:
        t0 = time.time()
        sigs = [None] * len(reqs_1000)

        def do_one(pair):
            idx, item = pair
            r = chat_call(port, {
                "model": args.model_id, "messages": item["messages"],
                "temperature": 0.0, "max_tokens": 64, "logprobs": True,
            })
            return idx, r["sig"]

        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
            for idx, sig in ex.map(do_one, enumerate(reqs_1000)):
                sigs[idx] = sig
        print(f"  [I2 {tag}] 1000 reqs done in {time.time() - t0:.1f}s", flush=True)
        return sigs

    gpu_prov = ec.query_gpu_provenance(args.gpu_a)
    pa1, la1, ha1 = start_cocoon(
        args.cocoon_bin, args.model_path, args.gpu_a, args.port_a,
        out_dir / f"i2_gpu{args.gpu_a}_run1.log", max_seq=8192, extra_args=["--no-ledger"],
    )
    try:
        sigs_a1 = run_1000_on(args.port_a, f"gpu{args.gpu_a}_run1")
    finally:
        stop_proc(pa1, la1)

    e3_dir = out_dir / "e3_replay_demo_c3"
    if e3_dir.exists():
        shutil.rmtree(e3_dir)
    (e3_dir / "ext").mkdir(parents=True, exist_ok=True)
    (e3_dir / "ledger").mkdir(parents=True, exist_ok=True)
    # Ephemeral ledger-checkpoint test key strictly inside /tmp test fixture (never used to sign evidence!)
    subprocess.run([
        args.verify_bin, "keygen",
        "--out-priv", str(e3_dir / "ext/ephemeral_ledger.priv"),
        "--out-pub", str(e3_dir / "ext/ephemeral_ledger.pub.pem"),
    ], check=True)

    pa2, la2, ha2 = start_cocoon(
        args.cocoon_bin, args.model_path, args.gpu_a, args.port_a,
        out_dir / f"i2_gpu{args.gpu_a}_run2.log", max_seq=8192, extra_args=["--no-ledger"],
    )
    pb, lb, hb = start_cocoon(
        args.cocoon_bin, args.model_path, args.gpu_b, args.port_b,
        out_dir / f"i2_gpu{args.gpu_b}_ledger.log", max_seq=8192,
        extra_args=["--record-dir", str(e3_dir / "ledger")],
        env_extra={
            "COCOON_CHECKPOINT_SIGNING_KEY": str(e3_dir / "ext/ephemeral_ledger.priv"),
            "COCOON_EXTERNAL_ANCHOR_LOG": str(e3_dir / "ext/anchors.jsonl"),
        },
    )
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            fa = ex.submit(run_1000_on, args.port_a, f"gpu{args.gpu_a}_after_restart")
            fb = ex.submit(run_1000_on, args.port_b, f"gpu{args.gpu_b}_second_gpu")
            sigs_a2 = fa.result()
            sigs_b = fb.result()

        mm_restart = sum(1 for a, b in zip(sigs_a1, sigs_a2) if a != b)
        mm_2nd_gpu = sum(1 for a, b in zip(sigs_a1, sigs_b) if a != b)
        i2_doc = base_envelope(
            "i2_restart_and_second_gpu_1k_c3", ha1, args, gpu_prov, w_manifest, in_sha, bin_sha,
            f"CUDA_VISIBLE_DEVICES={args.gpu_a},{args.gpu_b} {args.cocoon_bin} --model {args.model_path} --profile attested (I2 1K restart + 2nd GPU)",
            {"CUDA_VISIBLE_DEVICES": f"{args.gpu_a},{args.gpu_b}"},
        )
        i2_doc.update({
            "n_requests": len(reqs_1000),
            "restart_mismatches": mm_restart,
            "second_gpu_mismatches": mm_2nd_gpu,
            "total_mismatches": mm_restart + mm_2nd_gpu,
            "ub95_failure_rate_per_axis": round(3.0 / len(reqs_1000), 6) if (mm_restart + mm_2nd_gpu) == 0 else None,
            "per_item": [
                {"axis": f"process_restart_gpu{args.gpu_a}", "n_requests": len(reqs_1000), "mismatches": mm_restart},
                {"axis": f"second_gpu_gpu{args.gpu_b}_vs_gpu{args.gpu_a}", "n_requests": len(reqs_1000), "mismatches": mm_2nd_gpu},
            ],
        })
        i2_p = out_dir / "qwen4_i2_restart_second_gpu_1k_c3.json"
        i2_p.write_text(json.dumps(i2_doc, indent=2) + "\n", encoding="utf-8")
        print(f"[I2] WROTE {i2_p}: restart_mm={mm_restart}/1000 second_gpu_mm={mm_2nd_gpu}/1000", flush=True)

        # E3: regulated request on GPU B -> strict verify -> cross-GPU replay on GPU A -> GDPR shred -> strict verify
        _ = chat_call(
            args.port_b,
            {
                "model": args.model_id,
                "messages": [{"role": "user", "content": "Loan application 4471: respond with APPROVED or REJECTED and one sentence."}],
                "temperature": 0.0, "max_tokens": 48, "seed": 42, "logprobs": True,
            },
            extra_headers={"X-Cocoon-Subject": "auditor-e3@example.eu"},
        )
        last_line = [l for l in open(e3_dir / "ledger/ledger.jsonl", encoding="utf-8") if l.strip()][-1]
        last_seq = int(json.loads(last_line)["seq"])
        v_before = subprocess.run([
            args.verify_bin, "verify", str(e3_dir / "ledger"),
            "--pubkey", str(e3_dir / "ext/ephemeral_ledger.pub.pem"),
            "--anchor-series", str(e3_dir / "ext/anchors.jsonl"),
        ], capture_output=True, text=True)
        replay_proof_path = out_dir / "e3_replay_proof_raw_c3.json"
        rep = subprocess.run([
            args.verify_bin, "replay", str(e3_dir / "ledger"),
            "--seq", str(last_seq),
            "--endpoint", f"http://127.0.0.1:{args.port_a}",
            "--out", str(replay_proof_path),
        ], capture_output=True, text=True)
        shred = subprocess.run([
            args.verify_bin, "shred",
            "--keys-dir", str(e3_dir / "ledger/keys"),
            "--subject", "auditor-e3@example.eu",
        ], capture_output=True, text=True)
        v_after = subprocess.run([
            args.verify_bin, "verify", str(e3_dir / "ledger"),
            "--pubkey", str(e3_dir / "ext/ephemeral_ledger.pub.pem"),
            "--anchor-series", str(e3_dir / "ext/anchors.jsonl"),
        ], capture_output=True, text=True)
        print(f"[E3] verify_before={v_before.returncode} replay={rep.returncode} shred={shred.returncode} verify_after={v_after.returncode}", flush=True)
        proof_obj = json.loads(replay_proof_path.read_text(encoding="utf-8")) if replay_proof_path.is_file() else None
        e3_item = {
            "seq": last_seq,
            "source_gpu": f"GPU {args.gpu_b} ({gpu_prov['gpu_model']})",
            "replay_gpu": f"GPU {args.gpu_a} ({gpu_prov['gpu_model']})",
            "verify_before_exit": v_before.returncode,
            "replay_exit": rep.returncode,
            "shred_exit": shred.returncode,
            "verify_after_shred_exit": v_after.returncode,
            "replay_proof": proof_obj,
        }
        e3_doc = base_envelope(
            "e3_cross_gpu_ledger_replay_c3", hb, args, gpu_prov, w_manifest, in_sha, bin_sha,
            f"cocoon-verify replay ledger --seq {last_seq} --endpoint http://127.0.0.1:{args.port_a} (GPU {args.gpu_b} -> GPU {args.gpu_a})",
            {"CUDA_VISIBLE_DEVICES": f"{args.gpu_a},{args.gpu_b}"},
        )
        e3_doc.update(e3_item)
        e3_doc["per_item"] = [e3_item]
        e3_p = out_dir / "e3_cross_gpu_ledger_replay_c3.json"
        e3_p.write_text(json.dumps(e3_doc, indent=2) + "\n", encoding="utf-8")
        print(f"[E3] WROTE {e3_p}", flush=True)
    finally:
        stop_proc(pa2, la2)
        stop_proc(pb, lb)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["all", "i1", "i2_e3"], default="all")
    ap.add_argument("--cocoon-bin", required=True)
    ap.add_argument("--verify-bin", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-name", default="Qwen4-35B-A3B-FP8")
    ap.add_argument("--model-id", default="qwen4")
    ap.add_argument("--i1-jsonl", required=True)
    ap.add_argument("--gpu-a", default="2")
    ap.add_argument("--gpu-b", default="3")
    ap.add_argument("--port-a", type=int, default=18522)
    ap.add_argument("--port-b", type=int, default=18523)
    ap.add_argument("--git-commit", default="")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    w_manifest = ec.compute_weights_manifest(args.model_path)
    bin_sha = ec.sha256_file(pathlib.Path(args.cocoon_bin))

    if args.mode in ("all", "i1"):
        run_i1(args, out_dir, w_manifest, bin_sha)
    if args.mode in ("all", "i2_e3"):
        run_i2_and_e3(args, out_dir, w_manifest, bin_sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
