#!/usr/bin/env python3
"""Amendment 8 A3.3 Part 1: Generate 50 >=16,000-token reference trajectories on vLLM.

Records exact prompt_token_ids, output teacher_tokens, live-decode top-20 logprobs every 256
positions, and exact logprobs/probs of probe tokens (</think>=248069, <|im_end|>=248046,
<|endoftext|>=248044) every 256 positions for subsequent step-by-step forced decode replay
on Cocoon (BF16 vs F32 GDN state).
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter

OUT_TRAJ = "/tmp/a3_diag/a3_3_vllm_50_trajectories.jsonl"
OUT_META = "/tmp/a3_diag/a3_3_vllm_50_meta.json"
MODEL = "/models/qwen38-27b-fp8"
PROBE_IDS = [248069, 248046, 248044]  # </think>, <|im_end|>, <|endoftext|>
STRIDE = 256


def main() -> int:
    q_by_id = {json.loads(l)["item_id"]: json.loads(l) for l in open("/tmp/stack_a6_inputs/stack_a6_queue.jsonl", encoding="utf-8")}
    v_rows = [json.loads(l) for l in open("/tmp/stack_a6_pair1/arm1_vllm_base.jsonl", encoding="utf-8")]
    cands = [r for r in v_rows if r["finish_reason"] == "stop" and 16000 <= r["completion_tokens"] <= 36000]
    by_suite: dict[str, list[dict]] = {}
    for r in cands:
        by_suite.setdefault(r["suite"], []).append(r)
    for s in by_suite:
        by_suite[s].sort(key=lambda x: (-x["completion_tokens"], x["id"]))

    pool = (
        by_suite.get("gpqa_diamond", [])[:24]
        + by_suite.get("aime", [])[:16]
        + by_suite.get("livecodebench_v6", [])[:12]
        + by_suite.get("mmlu_pro", [])[:8]
        + by_suite.get("ifeval", [])[:4]
    )
    print(f"Candidate pool={len(pool)}:", Counter(x["suite"] for x in pool), flush=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    llm = LLM(
        model=MODEL,
        max_model_len=67584,
        gpu_memory_utilization=0.90,
        max_num_seqs=32,
        enable_prefix_caching=True,
        trust_remote_code=True,
    )

    prompts = []
    sp_list = []
    for r in pool:
        q = q_by_id[r["item_id"]]
        text = tok.apply_chat_template(
            [{"role": "user", "content": q["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        prompts.append(text)
        sp_list.append(SamplingParams(
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            seed=int(r["seed"]),
            max_tokens=65536,
            logprobs=20,
        ))

    t0 = time.time()
    print("Pass 1: generating candidate reference trajectories on vLLM...", flush=True)
    outs = llm.generate(prompts, sp_list)
    t1 = time.time()
    print(f"Pass 1 done in {t1 - t0:.1f}s", flush=True)

    kept = []
    for r, o in zip(pool, outs):
        seq = o.outputs[0]
        tids = list(seq.token_ids)
        if len(tids) < 16000:
            continue
        live_probes = {}
        lps = seq.logprobs or []
        for pos in range(0, len(tids), STRIDE):
            if pos < len(lps) and lps[pos]:
                items = sorted(
                    ((int(k), float(v.logprob)) for k, v in lps[pos].items()),
                    key=lambda x: (-x[1], x[0]),
                )
                live_probes[pos] = items[:20]
        kept.append({
            "id": r["id"],
            "item_id": r["item_id"],
            "suite": r["suite"],
            "seed": int(r["seed"]),
            "finish_reason": seq.finish_reason,
            "prompt_token_ids": list(o.prompt_token_ids),
            "teacher_tokens": tids,
            "live_decode_top20": live_probes,
        })
        if len(kept) >= 50:
            break

    print(f"Kept {len(kept)} reference trajectories >= 16,000 tokens:", Counter(x["suite"] for x in kept), flush=True)

    t2 = time.time()
    print("Pass 2: scoring exact probe token logprobs [248069, 248046, 248044] every 256 positions...", flush=True)
    score_prompts = []
    score_sps = []
    for rec in kept:
        p_ids = rec["prompt_token_ids"]
        t_ids = rec["teacher_tokens"]
        full_ids = p_ids + t_ids
        start = len(p_ids) - 1
        n_rows = len(t_ids)
        probe_mat = [PROBE_IDS if (i % STRIDE == 0) else [-1, -1, -1] for i in range(n_rows)]
        score_prompts.append({"prompt_token_ids": full_ids})
        score_sps.append(SamplingParams(
            max_tokens=1,
            temperature=0.0,
            prompt_logprob_start=start,
            prompt_logprob_token_ids=probe_mat,
        ))

    score_outs = llm.generate(score_prompts, score_sps)
    t3 = time.time()
    print(f"Pass 2 done in {t3 - t2:.1f}s", flush=True)

    with open(OUT_TRAJ, "w", encoding="utf-8") as outf:
        for rec, so in zip(kept, score_outs):
            plps = so.prompt_logprobs or []
            p_len = len(rec["prompt_token_ids"])
            t_len = len(rec["teacher_tokens"])
            probes_out = []
            for step in range(0, t_len, STRIDE):
                idx = p_len + step
                probe_dict = {}
                if idx < len(plps) and plps[idx]:
                    for pid in PROBE_IDS:
                        lp_obj = plps[idx].get(pid)
                        if lp_obj is not None:
                            lp = float(lp_obj.logprob)
                            probe_dict[str(pid)] = {"logprob": round(lp, 6), "prob": math.exp(lp)}
                live_top20 = rec["live_decode_top20"].get(step, [])
                for tid, lp in live_top20:
                    if tid in PROBE_IDS and str(tid) not in probe_dict:
                        probe_dict[str(tid)] = {"logprob": round(lp, 6), "prob": math.exp(lp)}
                probes_out.append({
                    "step": step,
                    "vllm_top1_id": live_top20[0][0] if live_top20 else None,
                    "vllm_top20": [[t, round(lp, 6)] for t, lp in live_top20],
                    "vllm_probe": probe_dict,
                })
            out_rec = {
                "id": rec["id"],
                "item_id": rec["item_id"],
                "suite": rec["suite"],
                "seed": rec["seed"],
                "finish_reason": rec["finish_reason"],
                "n_prompt": p_len,
                "n_teacher": t_len,
                "token_ids": rec["prompt_token_ids"],
                "teacher_tokens": rec["teacher_tokens"],
                "stride": STRIDE,
                "probe_ids": PROBE_IDS,
                "vllm_probes": probes_out,
            }
            outf.write(json.dumps(out_rec) + "\n")

    meta = {
        "n_trajectories": len(kept),
        "suites": dict(Counter(x["suite"] for x in kept)),
        "min_teacher_tokens": min(len(x["teacher_tokens"]) for x in kept) if kept else 0,
        "max_teacher_tokens": max(len(x["teacher_tokens"]) for x in kept) if kept else 0,
        "stride": STRIDE,
        "probe_ids": PROBE_IDS,
        "elapsed_pass1_s": round(t1 - t0, 1),
        "elapsed_pass2_s": round(t3 - t2, 1),
    }
    with open(OUT_META, "w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2)
    print("A3.3 vLLM DONE:", json.dumps(meta, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
