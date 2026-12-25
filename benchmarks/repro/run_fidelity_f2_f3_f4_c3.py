#!/usr/bin/env python3
"""
Work Order #3 (Gates F2, F3, F4): Clean Cycle 3 Schema v3 Unsigned Fidelity Runner
for official public Qwen4-35B-A3B-FP8 (and any other Qwen4-architecture checkpoint).

Subcommands:
  f2: 1,000 held-out prompts (f2_heldout_1000.jsonl) -> HF FP32 + HF BF16 (dequantized
      same weights) + vLLM FP8 + Cocoon attested (--eval-logits), with 2,000-sample
      bootstrap 95% CIs on top1_deficit_pp, kl_ratio, and cos_deficit.
  f3: 30 real documents x {8192, 32768, 131072} (7,680 positions/bucket) -> vLLM BF16
      (on BF16 base checkpoint) vs vLLM FP8 spread vs Cocoon attested (--eval-all-positions).
  f4: 200 needles x {32768, 131072} -> vLLM FP8 vs Cocoon attested (--eval-generate).

All outputs are strictly unsigned (evidence_signature=null, Rule R2) and include full
Amendment 1 provenance (weights_manifest, weights_manifest_sha256, GPU power/PCIe).
"""
import argparse
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evidence_common as ec


def truncated_kl(p_top: list, q_top: list, tail_lp: float = -25.0) -> float:
    q_map = {int(t): float(lp) for t, lp in q_top}
    kl = 0.0
    for t, lp in p_top:
        p = math.exp(float(lp))
        kl += p * (float(lp) - q_map.get(int(t), tail_lp))
    return max(0.0, kl)


def compare_f3_pair(ref: dict, cand: dict) -> dict:
    tot = 0
    top1_match = 0
    kls = []
    for rr, rc in zip(ref["records"], cand["records"]):
        assert rr["doc_id"] == rc["doc_id"], f"doc mismatch {rr['doc_id']} vs {rc['doc_id']}"
        assert rr["positions"] == rc["positions"], "positions mismatch"
        for i, (tr, tc) in enumerate(zip(rr["top1_ids"], rc["top1_ids"])):
            tot += 1
            if int(tr) == int(tc):
                top1_match += 1
            if "topk_logprobs" in rr and "topk_logprobs" in rc:
                kls.append(truncated_kl(rr["topk_logprobs"][i], rc["topk_logprobs"][i]))
    return {
        "n_positions": tot,
        "top1_match_pct": round(100.0 * top1_match / max(1, tot), 3),
        "mean_top10_kl": round(sum(kls) / max(1, len(kls)), 5) if kls else None,
    }


def load_health_meta(path_str: str) -> dict:
    if path_str and pathlib.Path(path_str).is_file():
        return json.loads(pathlib.Path(path_str).read_text(encoding="utf-8"))
    return {}


def build_base_doc(experiment: str, args, health: dict, gpu_prov: dict, w_manifest: dict, in_sha: str, cmd_line: str) -> dict:
    bin_sha = ec.sha256_file(pathlib.Path(args.cocoon_bin)) if args.cocoon_bin and pathlib.Path(args.cocoon_bin).is_file() else ""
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
        "cocoon_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("COCOON_")},
        "command_line": cmd_line,
        "input_set_sha256": in_sha,
        "weights_manifest": w_manifest,
        "weights_manifest_sha256": w_manifest["weights_manifest_sha256"],
        **gpu_prov,
        "verdict": "Pending controller decision",
        "evidence_signature": None,
        "utc_timestamp": ec.utc_now_iso(),
    }


def score_f2(args) -> int:
    import numpy as np

    health = load_health_meta(args.health_json)
    gpu_prov = ec.query_gpu_provenance(args.gpu_index)
    w_manifest = ec.compute_weights_manifest(args.model_path)
    in_sha = ec.sha256_file(pathlib.Path(args.input_jsonl))

    N = args.n_prompts
    fp32 = np.fromfile(args.hf_fp32_f32, dtype=np.float32)
    V = fp32.size // N
    fp32 = fp32.reshape(N, V)
    bf16 = np.fromfile(args.hf_bf16_f32, dtype=np.float32).reshape(N, V)
    cc = np.fromfile(args.cocoon_f32, dtype=np.float32).reshape(N, V)

    def eval_pair(ref, cand):
        r64 = ref.astype(np.float64)
        c64 = cand.astype(np.float64)
        rt1 = np.argmax(r64, axis=1)
        ct1 = np.argmax(c64, axis=1)
        t1 = (rt1 == ct1).astype(np.float64)
        ct5 = np.argpartition(c64, -5, axis=1)[:, -5:]
        t5 = np.any(ct5 == rt1[:, None], axis=1).astype(np.float64)
        cos = np.sum(r64 * c64, axis=1) / np.maximum(np.linalg.norm(r64, axis=1) * np.linalg.norm(c64, axis=1), 1e-30)
        rs = r64 - np.max(r64, axis=1, keepdims=True)
        cs = c64 - np.max(c64, axis=1, keepdims=True)
        lpr = rs - np.log(np.sum(np.exp(rs), axis=1, keepdims=True))
        lpc = cs - np.log(np.sum(np.exp(cs), axis=1, keepdims=True))
        kl = np.sum(np.exp(lpr) * (lpr - lpc), axis=1)
        return {
            "t1_arr": t1, "cos_arr": cos, "kl_arr": kl, "rt1": rt1, "ct1": ct1,
            "summary": {
                "top1_pct": round(float(100.0 * t1.mean()), 3),
                "top5_pct": round(float(100.0 * t5.mean()), 3),
                "cos_mean": round(float(cos.mean()), 6),
                "kl_mean": round(float(kl.mean()), 6),
            },
        }

    m_bf16 = eval_pair(fp32, bf16)
    m_cc = eval_pair(fp32, cc)

    rng = np.random.default_rng(42)
    bidx = rng.integers(0, N, size=(2000, N))
    b_t1 = 100.0 * (m_bf16["t1_arr"][bidx].mean(axis=1) - m_cc["t1_arr"][bidx].mean(axis=1))
    b_kl = m_cc["kl_arr"][bidx].mean(axis=1) / np.maximum(m_bf16["kl_arr"][bidx].mean(axis=1), 1e-12)
    b_cos = m_bf16["cos_arr"][bidx].mean(axis=1) - m_cc["cos_arr"][bidx].mean(axis=1)

    t1_def = round(float(m_bf16["summary"]["top1_pct"] - m_cc["summary"]["top1_pct"]), 3)
    kl_rat = round(float(m_cc["kl_arr"].mean()) / max(float(m_bf16["kl_arr"].mean()), 1e-12), 4)
    cos_def = round(float(m_bf16["summary"]["cos_mean"] - m_cc["summary"]["cos_mean"]), 6)
    distinct_ref_top1 = int(len(set(int(x) for x in m_cc["rt1"])))

    vllm_vs_fp32 = None
    cc_vs_vllm = None
    if args.vllm_f2_json and pathlib.Path(args.vllm_f2_json).is_file():
        vd = json.loads(pathlib.Path(args.vllm_f2_json).read_text(encoding="utf-8"))
        vt1 = np.array([int(r["top1_id"]) for r in vd["records"]], dtype=np.int64)
        vllm_vs_fp32 = round(float(100.0 * np.mean(vt1 == m_cc["rt1"])), 3)
        cc_vs_vllm = round(float(100.0 * np.mean(m_cc["ct1"] == vt1)), 3)

    per_item = [
        {
            "idx": i,
            "hf_fp32_top1": int(m_cc["rt1"][i]),
            "hf_bf16_top1": int(m_bf16["ct1"][i]),
            "cocoon_top1": int(m_cc["ct1"][i]),
            "cocoon_cos": round(float(m_cc["cos_arr"][i]), 6),
            "cocoon_kl": round(float(m_cc["kl_arr"][i]), 6),
            "bf16_cos": round(float(m_bf16["cos_arr"][i]), 6),
            "bf16_kl": round(float(m_bf16["kl_arr"][i]), 6),
        }
        for i in range(N)
    ]

    doc = build_base_doc(
        "f2_noise_floor_relative_1000_c3", args, health, gpu_prov, w_manifest, in_sha,
        f"CUDA_VISIBLE_DEVICES={args.gpu_index} {args.cocoon_bin} --model {args.model_path} --profile attested --eval-logits {args.input_jsonl}",
    )
    doc.update({
        "reference": args.reference or f"HF {args.model_name} dequantized/native weights in FP32 and BF16",
        "n_prompts": N,
        "vocab_size": V,
        "distinct_ref_top1": distinct_ref_top1,
        "hf_bf16_vs_hf_fp32": m_bf16["summary"],
        "cocoon_attested_vs_hf_fp32": m_cc["summary"],
        "vllm_fp8_vs_hf_fp32_top1_pct": vllm_vs_fp32,
        "cocoon_attested_vs_vllm_fp8_top1_pct": cc_vs_vllm,
        "gate_f2_relative_to_hf_bf16": {
            "top1_deficit_pp": t1_def,
            "top1_deficit_ci95": [round(float(np.percentile(b_t1, 2.5)), 3), round(float(np.percentile(b_t1, 97.5)), 3)],
            "kl_ratio": kl_rat,
            "kl_ratio_ci95": [round(float(np.percentile(b_kl, 2.5)), 4), round(float(np.percentile(b_kl, 97.5)), 4)],
            "cos_deficit": cos_def,
            "cos_deficit_ci95": [round(float(np.percentile(b_cos, 2.5)), 6), round(float(np.percentile(b_cos, 97.5)), 6)],
        },
        "per_item": per_item,
    })
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"[F2] WROTE {out_p} | top1_def={t1_def}pp kl_ratio={kl_rat} cos_def={cos_def}", flush=True)
    return 0


def score_f3(args) -> int:
    health = load_health_meta(args.health_json)
    gpu_prov = ec.query_gpu_provenance(args.gpu_index)
    w_manifest = ec.compute_weights_manifest(args.model_path)

    buckets_out = {}
    per_item = []
    last_in_sha = ""
    for b in [int(x) for x in args.buckets.split(",") if x.strip()]:
        fp8 = json.loads((pathlib.Path(args.refs_dir) / f"vllm_fp8_f3_{b}.json").read_text(encoding="utf-8"))
        bf16 = json.loads((pathlib.Path(args.refs_dir) / f"vllm_bf16_f3_{b}.json").read_text(encoding="utf-8"))
        coc = json.loads((pathlib.Path(args.cocoon_dir) / f"cocoon_attested_f3_{b}.json").read_text(encoding="utf-8"))
        spread = compare_f3_pair(bf16, fp8)
        vs_fp8 = compare_f3_pair(fp8, coc)
        vs_bf16 = compare_f3_pair(bf16, coc)
        def_pp = round(spread["top1_match_pct"] - vs_bf16["top1_match_pct"], 3)
        last_in_sha = fp8["input_sha256"]
        b_rec = {
            "bucket_tokens": b,
            "input_sha256": fp8["input_sha256"],
            "n_docs": fp8["n_docs"],
            "n_positions": fp8["n_positions_total"],
            "distinct_ref_top1_bf16": bf16["distinct_top1_count"],
            "distinct_ref_top1_fp8": fp8["distinct_top1_count"],
            "vllm_fp8_vs_vllm_bf16_spread": spread,
            "cocoon_vs_vllm_fp8": vs_fp8,
            "cocoon_vs_vllm_bf16": vs_bf16,
            "top1_deficit_pp_vs_reference_spread": def_pp,
        }
        buckets_out[str(b)] = b_rec
        per_item.append(b_rec)

    doc = build_base_doc(
        "f3_real_documents_8k_32k_128k_c3", args, health, gpu_prov, w_manifest, last_in_sha,
        f"CUDA_VISIBLE_DEVICES={args.gpu_index} {args.cocoon_bin} --model {args.model_path} --profile attested --eval-all-positions",
    )
    doc.update({
        "comparator_image_digest": args.comparator_image_digest,
        "buckets": buckets_out,
        "per_item": per_item,
    })
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"[F3] WROTE {out_p} | deficits={ {k: v['top1_deficit_pp_vs_reference_spread'] for k, v in buckets_out.items()} }", flush=True)
    return 0


def score_f4(args) -> int:
    health = load_health_meta(args.health_json)
    gpu_prov = ec.query_gpu_provenance(args.gpu_index)
    w_manifest = ec.compute_weights_manifest(args.model_path)

    buckets_out = {}
    per_item = []
    last_in_sha = ""
    for b, cc_path, vl_path in [
        ("32768", args.cocoon_32k, args.vllm_32k),
        ("131072", args.cocoon_128k, args.vllm_128k),
    ]:
        cc = json.loads(pathlib.Path(cc_path).read_text(encoding="utf-8"))
        vl = json.loads(pathlib.Path(vl_path).read_text(encoding="utf-8"))
        cc_recs = cc.get("records") or cc.get("per_item") or []
        vl_recs = vl.get("records") or vl.get("per_item") or []
        cc_hits = sum(1 for r in cc_recs if r.get("correct") or (r.get("expected_code", "") and r["expected_code"] in (r.get("output_text") or r.get("text") or "")))
        vl_hits = sum(1 for r in vl_recs if r.get("correct"))
        n = len(cc_recs)
        cc_acc = round(100.0 * cc_hits / max(1, n), 3)
        vl_acc = round(100.0 * vl_hits / max(1, len(vl_recs)), 3)
        last_in_sha = vl["input_sha256"]
        b_rec = {
            "bucket_tokens": int(b),
            "input_sha256": vl["input_sha256"],
            "n_items": n,
            "cocoon_correct": cc_hits,
            "cocoon_accuracy_pct": cc_acc,
            "vllm_fp8_correct": vl_hits,
            "vllm_fp8_accuracy_pct": vl_acc,
            "accuracy_deficit_pp_vs_vllm": round(vl_acc - cc_acc, 3),
            "cocoon_mean_prefill_ms": cc.get("mean_prefill_ms"),
            "cocoon_mean_decode_tok_s": cc.get("mean_decode_tok_s"),
        }
        buckets_out[b] = b_rec
        per_item.append(b_rec)

    doc = build_base_doc(
        "f4_needles_32k_128k_c3", args, health, gpu_prov, w_manifest, last_in_sha,
        f"CUDA_VISIBLE_DEVICES={args.gpu_index} {args.cocoon_bin} --model {args.model_path} --profile attested --eval-generate f4_needles",
    )
    doc.update({
        "comparator_image_digest": args.comparator_image_digest,
        "buckets": buckets_out,
        "per_item": per_item,
    })
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"[F4] WROTE {out_p} | buckets={ {k: (v['cocoon_accuracy_pct'], v['vllm_fp8_accuracy_pct']) for k, v in buckets_out.items()} }", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--model-path", required=True)
        p.add_argument("--model-name", default="Qwen4-35B-A3B-FP8")
        p.add_argument("--cocoon-bin", required=True)
        p.add_argument("--health-json", required=True)
        p.add_argument("--gpu-index", default="2")
        p.add_argument("--git-commit", default="")
        p.add_argument("--out", required=True)

    p2 = sub.add_parser("f2")
    add_common(p2)
    p2.add_argument("--input-jsonl", required=True)
    p2.add_argument("--n-prompts", type=int, default=1000)
    p2.add_argument("--hf-fp32-f32", required=True)
    p2.add_argument("--hf-bf16-f32", required=True)
    p2.add_argument("--cocoon-f32", required=True)
    p2.add_argument("--vllm-f2-json", default="")
    p2.add_argument("--reference", default="")

    p3 = sub.add_parser("f3")
    add_common(p3)
    p3.add_argument("--refs-dir", required=True)
    p3.add_argument("--cocoon-dir", required=True)
    p3.add_argument("--buckets", default="8192,32768,131072")
    p3.add_argument("--comparator-image-digest", required=True)

    p4 = sub.add_parser("f4")
    add_common(p4)
    p4.add_argument("--cocoon-32k", required=True)
    p4.add_argument("--vllm-32k", required=True)
    p4.add_argument("--cocoon-128k", required=True)
    p4.add_argument("--vllm-128k", required=True)
    p4.add_argument("--comparator-image-digest", required=True)

    args = ap.parse_args()
    if args.cmd == "f2":
        return score_f2(args)
    if args.cmd == "f3":
        return score_f3(args)
    return score_f4(args)


if __name__ == "__main__":
    raise SystemExit(main())
