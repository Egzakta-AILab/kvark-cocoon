#!/usr/bin/env python3
"""Work Order #3 Amendment 2 (S0.3) — Draft-Chain Parity Harness (Cocoon MTP=3 vs vLLM Qwen4ExpMTP).

Compares exact per-step draft tokens `[d1, d2, d3]` proposed by Cocoon's built-in MTP chain
against vLLM's reference `Qwen4ExpMTP` (`TargetDependentARSpeculator.propose`) on the exact
same 20 prompts drawn from the frozen S0.1 mix (`spec_mix_s0_800.jsonl`).

Usage (run inside vllm/vllm-openai:qwen4 container for vLLM side, or --compare to diff logs):
  python3 run_spec_s03_draft_parity.py --mode vllm --model /models/.../base-fp8 \
      --prompts /tmp/s03_prompts_20.jsonl --out /tmp/s0_out/s03_vllm_drafts.json
  python3 run_spec_s03_draft_parity.py --mode compare \
      --vllm-json /tmp/s0_out/s03_vllm_drafts.json \
      --cocoon-log /tmp/s0_out/s03_cocoon_drafts.log \
      --out /tmp/s0_out/s03_draft_parity_report.json
"""
import argparse
import json
import pathlib
import re


def run_vllm_dump(args) -> int:
    import torch
    from vllm import LLM, SamplingParams
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
        TargetDependentARSpeculator,
    )

    prompts = [json.loads(l) for l in pathlib.Path(args.prompts).read_text().splitlines() if l.strip()]
    captured_steps: list[dict] = []
    orig_propose = TargetDependentARSpeculator.propose

    def wrapped_propose(self, *p_args, **p_kwargs):
        out = orig_propose(self, *p_args, **p_kwargs)
        try:
            # Capture batch=1 draft tokens `[d1, d2, d3]`
            arr = out[0].detach().cpu().tolist()
            captured_steps.append({"drafts": [int(x) for x in arr]})
        except Exception as exc:
            captured_steps.append({"error": str(exc)})
        return out

    TargetDependentARSpeculator.propose = wrapped_propose

    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        tensor_parallel_size=1,
        max_model_len=40960,
        gpu_memory_utilization=0.90,
        max_num_seqs=1,
        enforce_eager=False,
        kv_cache_dtype="auto",
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
    )
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    per_prompt = []
    for item in prompts:
        captured_steps.clear()
        tok_ids = item["token_ids"]
        outs = llm.generate([{"prompt_token_ids": tok_ids}], sampling_params=sp, use_tqdm=False)
        gen_ids = list(outs[0].outputs[0].token_ids)
        # Reconstruct which draft step landed at each sequence position using exact greedy match
        per_prompt.append({
            "id": item["id"],
            "task_type": item.get("task_type", ""),
            "prompt_len": len(tok_ids),
            "generated_ids": gen_ids,
            "raw_propose_calls": list(captured_steps),
        })

    pathlib.Path(args.out).write_text(json.dumps({
        "model": args.model,
        "max_tokens": args.max_tokens,
        "n_prompts": len(per_prompt),
        "prompts": per_prompt,
    }, indent=2), encoding="utf-8")
    print(f"[S0.3 vLLM] wrote {args.out} ({len(per_prompt)} prompts)")
    return 0


def parse_cocoon_log(path: pathlib.Path) -> list[list[dict]]:
    # Format emitted by ephemeral probe:
    # [S03_ITEM] id=... prompt_len=...
    # [S03_DRAFT] pos=165 next=1234 drafts=[10, 20, 30] ver=[10, 20, 99, 44]
    items: list[list[dict]] = []
    cur: list[dict] = []
    rx = re.compile(r"\[S03_DRAFT\]\s+pos=(\d+)\s+next=(\d+)\s+drafts=\[([^\]]*)\]\s+ver=\[([^\]]*)\]")
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "[S03_ITEM]" in line:
            if cur:
                items.append(cur)
                cur = []
            continue
        m = rx.search(line)
        if m:
            pos = int(m.group(1))
            nxt = int(m.group(2))
            dr = [int(x.strip()) for x in m.group(3).split(",") if x.strip()]
            vr = [int(x.strip()) for x in m.group(4).split(",") if x.strip()]
            cur.append({"pos": pos, "next": nxt, "drafts": dr, "ver": vr})
    if cur:
        items.append(cur)
    return items


def compare_drafts(args) -> int:
    vdoc = json.loads(pathlib.Path(args.vllm_json).read_text(encoding="utf-8"))
    cc_items = parse_cocoon_log(pathlib.Path(args.cocoon_log))

    assert len(cc_items) == len(vdoc["prompts"]), f"count mismatch: cocoon={len(cc_items)} vllm={len(vdoc['prompts'])}"

    pos_match = [0, 0, 0]
    pos_total = [0, 0, 0]
    v_acc = [0, 0, 0]
    v_tot = [0, 0, 0]
    c_acc = [0, 0, 0]
    c_tot = [0, 0, 0]
    # Also check position 2 given d1 matched & position 3 given d1,d2 matched!
    cond_p2_match = 0
    cond_p2_tot = 0
    cond_p3_match = 0
    cond_p3_tot = 0
    sample_diffs = []

    for p_idx, (vp, c_steps) in enumerate(zip(vdoc["prompts"], cc_items)):
        gen_v = vp["generated_ids"]
        # Reconstruct vLLM steps anchored to generated token offset `g_off` (starting at g_off=0 after prefill)
        v_by_anchor: dict[tuple[int, int], list[int]] = {}
        g_off = 0
        for call in vp["raw_propose_calls"]:
            dr = call.get("drafts", [])
            if len(dr) < 3 or dr[0] < 0 or g_off >= len(gen_v):
                continue
            anchor_tok = gen_v[g_off]
            v_by_anchor[(g_off, anchor_tok)] = dr[:3]
            # How many of dr[:3] matched gen_v[g_off+1..]?
            n_m = 0
            for s in range(3):
                if g_off + 1 + s < len(gen_v):
                    v_tot[s] += 1
                    if gen_v[g_off + 1 + s] == dr[s] and n_m == s:
                        v_acc[s] += 1
                        n_m += 1
            g_off += 1 + n_m

        p_len = vp["prompt_len"]
        for cs in c_steps:
            # Cocoon step at base_pos has g_off = base_pos - p_len, anchor = cs["next"]
            g_c = cs["pos"] - p_len
            for s in range(min(3, len(cs["drafts"]))):
                c_tot[s] += 1
                if s < len(cs["ver"]) and all(cs["ver"][j] == cs["drafts"][j] for j in range(s + 1)):
                    c_acc[s] += 1
            key = (g_c, cs["next"])
            if key in v_by_anchor and len(cs["drafts"]) >= 3:
                vd = v_by_anchor[key]
                cd = cs["drafts"][:3]
                for s in range(3):
                    pos_total[s] += 1
                    if cd[s] == vd[s]:
                        pos_match[s] += 1
                if cd[0] == vd[0]:
                    cond_p2_tot += 1
                    if cd[1] == vd[1]:
                        cond_p2_match += 1
                        cond_p3_tot += 1
                        if cd[2] == vd[2]:
                            cond_p3_match += 1
                if cd != vd and len(sample_diffs) < 25:
                    sample_diffs.append({
                        "prompt_id": vp["id"],
                        "g_off": g_c,
                        "anchor": cs["next"],
                        "cocoon_drafts": cd,
                        "vllm_drafts": vd,
                    })

    rep = {
        "n_prompts": len(cc_items),
        "aligned_steps": pos_total[0],
        "draft_token_exact_match_rate": {
            f"pos_{s+1}": round(pos_match[s] / max(1, pos_total[s]), 4) for s in range(3)
        },
        "draft_token_exact_match_counts": {
            f"pos_{s+1}": [pos_match[s], pos_total[s]] for s in range(3)
        },
        "conditional_exact_match_given_prev_matched": {
            "pos_2_given_pos_1": round(cond_p2_match / max(1, cond_p2_tot), 4),
            "pos_3_given_pos_1_2": round(cond_p3_match / max(1, cond_p3_tot), 4),
            "counts": {"p2": [cond_p2_match, cond_p2_tot], "p3": [cond_p3_match, cond_p3_tot]},
        },
        "vllm_prefix_acceptance": [round(v_acc[s] / max(1, v_tot[s]), 4) for s in range(3)],
        "cocoon_prefix_acceptance": [round(c_acc[s] / max(1, c_tot[s]), 4) for s in range(3)],
        "sample_diffs": sample_diffs,
    }
    pathlib.Path(args.out).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["vllm", "compare"], required=True)
    ap.add_argument("--model", default="/models/kvark-data/2.0/qwen4-35b-a3b/base-fp8")
    ap.add_argument("--prompts", default="/tmp/s03_prompts_20.jsonl")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--vllm-json", default="")
    ap.add_argument("--cocoon-log", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.mode == "vllm":
        return run_vllm_dump(args)
    return compare_drafts(args)


if __name__ == "__main__":
    raise SystemExit(main())
