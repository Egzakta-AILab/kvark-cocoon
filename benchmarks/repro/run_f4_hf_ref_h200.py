#!/usr/bin/env python3
"""
Work Order #3, Amendment 3 Section E: F4 Needle-in-a-Haystack HF Reference Accuracy
===================================================================================
Evaluates the unquantized BF16 reference checkpoint (`/models/kvark-data/2.0/qwen4-35b-a3b/base`)
directly with HuggingFace `transformers` (`AutoModelForCausalLM`, chunked prefill + greedy decode)
on the frozen F4 needle suites (`32768` and `131072` tokens, 200 items each).

Answers Amendment 3 Section E:
  "F4: add the HF reference accuracy. A 5 pp lead over the reference engine is unexplained
   until then and supports no claim."
"""
import argparse
import datetime
import hashlib
import json
import os
import pathlib
import sys
import time


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run_bucket(model, tok, input_jsonl: pathlib.Path, out_path: pathlib.Path,
               chunk_size: int, max_new: int, limit: int) -> dict:
    import torch

    rows = [json.loads(line) for line in input_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit > 0:
        rows = rows[:limit]

    done = {}
    if out_path.is_file():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        for r in prev.get("records") or []:
            done[int(r["id"])] = r

    t_start = time.time()
    n_correct = sum(1 for r in done.values() if r.get("correct"))
    for idx, row in enumerate(rows):
        rid = int(row["id"])
        if rid in done:
            continue
        t0 = time.time()
        ids_list = row["token_ids"]
        ids = torch.tensor([ids_list], dtype=torch.long, device="cuda")
        seq_len = int(ids.shape[1])
        with torch.no_grad():
            pkv = None
            for s in range(0, seq_len, chunk_size):
                e = min(seq_len, s + chunk_size)
                out = model(
                    input_ids=ids[:, s:e],
                    past_key_values=pkv,
                    use_cache=True,
                    logits_to_keep=1,
                )
                pkv = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
            gen = [int(nxt.item())]
            eos_ids = set()
            if getattr(tok, "eos_token_id", None) is not None:
                if isinstance(tok.eos_token_id, (list, tuple)):
                    eos_ids.update(int(x) for x in tok.eos_token_id)
                else:
                    eos_ids.add(int(tok.eos_token_id))
            for _ in range(max_new - 1):
                if gen[-1] in eos_ids:
                    break
                out = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                nxt = out.logits[:, -1:, :].argmax(dim=-1)
                gen.append(int(nxt.item()))
        del pkv, ids, out
        txt = tok.decode(gen, skip_special_tokens=True)
        expected = str(row["expected_code"])
        ok = expected in txt
        if ok:
            n_correct += 1
        rec = {
            "id": rid,
            "stratum": row.get("stratum"),
            "depth_frac": row.get("depth_frac"),
            "expected_code": expected,
            "output_text": txt,
            "correct": ok,
            "elapsed_s": round(time.time() - t0, 3),
        }
        done[rid] = rec
        if (len(done) % 5 == 0) or len(done) == len(rows) or len(done) <= 3:
            ordered = [done[int(r["id"])] for r in rows if int(r["id"]) in done]
            acc = 100.0 * sum(1 for r in ordered if r["correct"]) / max(1, len(ordered))
            payload = {
                "schema": "cocoon-f4-hf-ref/1",
                "engine": "hf_transformers_bf16",
                "torch_version": torch.__version__,
                "input_path": str(input_jsonl),
                "input_sha256": sha256_file(input_jsonl),
                "bucket_tokens": int(row.get("bucket", seq_len)),
                "n_items": len(ordered),
                "target_items": len(rows),
                "correct": sum(1 for r in ordered if r["correct"]),
                "accuracy_pct": round(acc, 3),
                "eval_s": round(time.time() - t_start, 2),
                "updated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "records": ordered,
            }
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(
                f"  [HF-BF16 F4 {payload['bucket_tokens']}] {len(ordered)}/{len(rows)} "
                f"acc={acc:.2f}% ({payload['correct']}/{len(ordered)}) "
                f"last={rec['elapsed_s']:.2f}s hit={ok} exp={expected} out={txt[:32]!r}",
                flush=True,
            )

    return json.loads(out_path.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/models/kvark-data/2.0/qwen4-35b-a3b/base")
    ap.add_argument("--input-32k", default="/tmp/f4_needles/f4_needles_32768.jsonl")
    ap.add_argument("--input-128k", default="/tmp/f4_needles/f4_needles_131072.jsonl")
    ap.add_argument("--out-dir", default="/tmp/f4_hf_ref")
    ap.add_argument("--chunk-size", type=int, default=4096)
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", choices=["all", "32k", "128k"], default="all")
    args = ap.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    print(f"[HF-BF16 F4] Loading {args.model_path} (torch={torch.__version__}, transformers={transformers.__version__})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map={"": 0},
    )
    model.eval()
    print(f"[HF-BF16 F4] Loaded in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.only in ("all", "32k"):
        run_bucket(model, tok, pathlib.Path(args.input_32k), out_dir / "hf_bf16_32k.json", args.chunk_size, args.max_new, args.limit)
    if args.only in ("all", "128k"):
        run_bucket(model, tok, pathlib.Path(args.input_128k), out_dir / "hf_bf16_128k.json", args.chunk_size, args.max_new, args.limit)
    print("[HF-BF16 F4] ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
