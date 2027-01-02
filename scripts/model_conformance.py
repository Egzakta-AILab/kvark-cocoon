#!/usr/bin/env python3
"""
Work Order #3 (W1 Model Factory): One-Command Model Conformance Pipeline.

Takes a model directory and produces a Schema v3 unsigned conformance evidence JSON
under `docs/public/conformance/` (consumed directly by `scripts/generate_support_matrix.py`):

  Stage 1: Tokenizer parity (encode + decode + whitespace/indentation + Unicode +
           chat template parity vs HuggingFace AutoTokenizer) -> 100.0% required.
  Stage 2: Streamed SSE piece-by-piece decode parity vs non-streamed HTTP output.
  Stage 3: Noise-floor fidelity on >= 200 prompts (top-1, top-5, cosine, KL vs HF ref).
  Stage 4: Short HTTP invariance on >= 500 pairs across batch_composition,
           arrival_timing, prefix_cache, and sampling_seeded -> 0 mismatches required.
  Stage 5: Onboarding clock (t0_weights_on_disk, t_runs, t_certified) and tier assignment.

All verdicts read `Pending controller decision` and `evidence_signature` is left null (Rule R2).
"""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
import pathlib
import random
import subprocess
import sys
import tempfile
import time
import urllib.request

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "benchmarks" / "repro"))
import evidence_common as ec


TOKENIZER_TEXT_PROBES = [
    ("ascii_simple", "Hello, world! 123 + 456 = 579."),
    ("py_indent_4", "def foo(x):\n    if x > 0:\n        return x * 2\n    return 0\n"),
    ("py_indent_8", "class A:\n    def m(self):\n        for i in range(10):\n            if i % 2 == 0:\n                print(i)\n"),
    ("tabs_and_spaces", "\tdef bar():\n\t\treturn 'a   b\tc'\n    # four spaces\n"),
    ("leading_trailing_ws", "   leading spaces and trailing spaces   \n\n  "),
    ("blank_lines", "line1\n\n\nline2\n\r\nline3\n"),
    ("rust_code", "pub fn add(a: i32, b: i32) -> i32 {\n    let mut s = a;\n    s += b;\n    s\n}\n"),
    ("json_compact", '{"a":1,"b":[true,false,null],"c":"hello\\nworld"}'),
    ("json_pretty", '{\n  "key": "val",\n  "nested": {\n    "arr": [1, 2, 3]\n  }\n}\n'),
    ("markdown_code", "Here is code:\n```python\nfor i in range(3):\n    print(f'val={i}')\n```\nDone."),
    ("serbian_latin", "Šta radiš? Đorđe i Željko čitaju knjigu o veštačkoj inteligenciji."),
    ("serbian_cyrillic", "Добар дан! Кварк Кокун ради детерминистички на сваком ГПУ-у."),
    ("cjk_mixed", "日本語のテストと中文测试以及한국어 테스트 2026年12月11日。"),
    ("emoji_utf8", "Check: 🚀🔥✅👨‍👩‍👧‍👦 café naïve résumé — … «quotes»"),
    ("math_symbols", "∀x ∈ ℝ, ∑_{i=1}^n x_i² ≥ 0; α + β = γ; ≤ ≥ ≠ ≈ ∞"),
    ("numbers_punct", "0 1 12 123 1234 12345 1234567890 3.1415926535 -0.0001e-9 $100.50 €42,99"),
    ("urls_paths", "https://example.com/api/v1/chat?foo=bar&baz=1#frag /usr/local/bin/cocoon-serve C:\\Program Files\\cocoon-serve"),
    ("repeated_spaces", "a b  c   d    e     f        g"),
    ("empty_like", " "),
    ("single_newline", "\n"),
    ("quotes_escapes", "He said \"it's a \\\"test\\\"\" and 'single' `backticks`."),
]

TEMPLATE_PROBES = [
    ("tmpl_single_user", [{"role": "user", "content": "What is 2 + 2?"}]),
    ("tmpl_sys_user", [
        {"role": "system", "content": "You are a precise assistant."},
        {"role": "user", "content": "Explain binary search in two sentences."},
    ]),
    ("tmpl_multiturn", [
        {"role": "user", "content": "Name one prime number."},
        {"role": "assistant", "content": "7"},
        {"role": "user", "content": "Multiply it by 6."},
    ]),
    ("tmpl_code_indent", [
        {"role": "system", "content": "Return only valid Python code."},
        {"role": "user", "content": "Write a function:\n```python\ndef fib(n):\n    pass\n```"},
    ]),
]


def start_cocoon(bin_path: str, model_dir: str, gpu_idx: str, port: int, log_path: pathlib.Path, max_seq: int = 8192):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    cmd = [
        bin_path, "--model", model_dir, "--profile", "attested",
        "--host", "127.0.0.1", "--port", str(port),
        "--max-seq", str(max_seq), "--max-batch", "32", "--no-ledger",
    ]
    lf = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 240:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return proc, lf, json.loads(r.read().decode("utf-8"))
        except Exception:
            pass
        if proc.poll() is not None:
            lf.close()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
            raise RuntimeError(f"Cocoon exited rc={proc.returncode}:\n{tail}")
        time.sleep(0.5)
    proc.kill()
    lf.close()
    raise RuntimeError("Timeout starting Cocoon server")


def stop_proc(proc, lf):
    if proc is not None:
        proc.terminate()
        try:
            proc.wait(timeout=12)
        except Exception:
            proc.kill()
            proc.wait()
    if lf is not None:
        try:
            lf.close()
        except Exception:
            pass
    time.sleep(1.0)


def http_chat(port: int, payload: dict, stream: bool = False, timeout: int = 900) -> dict:
    pl = dict(payload)
    pl["stream"] = stream
    body = json.dumps(pl).encode("utf-8")
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raw = r.read().decode("utf-8", "replace")
        c.close()
        raise RuntimeError(f"HTTP {r.status}: {raw[:300]}")
    if not stream:
        d = json.loads(r.read().decode("utf-8", "replace"))
        c.close()
        ch = d["choices"][0]
        msg = ch.get("message") or {}
        txt = msg.get("content") or ""
        reas = msg.get("reasoning_content") or ""
        lps = [round(float(x.get("logprob", 0.0)), 6) for x in (ch.get("logprobs") or {}).get("content", [])]
        return {
            "text": txt, "reasoning": reas, "logprobs": lps,
            "sig": hashlib.sha256(json.dumps([txt, reas, lps], ensure_ascii=False).encode("utf-8")).hexdigest(),
        }
    text_parts = []
    reas_parts = []
    while True:
        line = r.readline()
        if not line:
            break
        s = line.decode("utf-8", "replace").strip()
        if not s.startswith("data:"):
            continue
        data = s[5:].strip()
        if data == "[DONE]":
            break
        obj = json.loads(data)
        delta = (obj.get("choices") or [{}])[0].get("delta") or {}
        if delta.get("content"):
            text_parts.append(delta["content"])
        if delta.get("reasoning_content"):
            reas_parts.append(delta["reasoning_content"])
    c.close()
    txt = "".join(text_parts)
    reas = "".join(reas_parts)
    return {
        "text": txt, "reasoning": reas, "logprobs": [],
        "sig": hashlib.sha256(json.dumps([txt, reas], ensure_ascii=False).encode("utf-8")).hexdigest(),
    }


def reset_prefix_cache(port: int):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("POST", "/reset_prefix_cache", body=b"{}", headers={"Content-Type": "application/json"})
    c.getresponse().read()
    c.close()


def run_stage1_tokenizer(args, work_dir: pathlib.Path, extra_prompts: list[dict]) -> dict:
    """Compare Cocoon --eval-tok encode/decode/template against HuggingFace AutoTokenizer."""
    in_jsonl = work_dir / "tok_probes.jsonl"
    out_jsonl = work_dir / "tok_cocoon.jsonl"
    cases = []
    for cid, txt in TOKENIZER_TEXT_PROBES:
        cases.append({"id": cid, "text": txt})
    for cid, msgs in TEMPLATE_PROBES:
        cases.append({"id": cid, "messages": msgs})
    for idx, row in enumerate(extra_prompts[:80]):
        if "messages" in row:
            cases.append({"id": f"f2_msg_{idx}", "messages": row["messages"]})
            cases.append({"id": f"f2_txt_{idx}", "text": row["messages"][-1]["content"]})
    in_jsonl.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n", encoding="utf-8")

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu_index)
    subprocess.run(
        [args.cocoon_bin, "--model", args.model_dir, "--eval-tok", str(in_jsonl), "--eval-out", str(out_jsonl)],
        env=env, check=True,
    )
    cc_rows = {r["id"]: r for r in (json.loads(l) for l in out_jsonl.open(encoding="utf-8") if l.strip())}

    # Run HF AutoTokenizer check either in-process or inside specified docker image
    hf_script = work_dir / "hf_tok_check.py"
    hf_out = work_dir / "tok_hf.jsonl"
    hf_script.write_text(
        "import json, sys\n"
        "from transformers import AutoTokenizer\n"
        "tok = AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=True)\n"
        "with open(sys.argv[2], encoding='utf-8') as f, open(sys.argv[3], 'w', encoding='utf-8') as o:\n"
        "  for l in f:\n"
        "    if not l.strip(): continue\n"
        "    r = json.loads(l)\n"
        "    if 'text' in r:\n"
        "      ids = tok.encode(r['text'], add_special_tokens=False)\n"
        "    else:\n"
        "      enc = tok.apply_chat_template(r['messages'], tokenize=True, add_generation_prompt=True)\n"
        "      ids = enc['input_ids'] if hasattr(enc, 'keys') else list(enc)\n"
        "      if ids and isinstance(ids[0], list): ids = ids[0]\n"
        "    dec = tok.decode(ids, skip_special_tokens=False)\n"
        "    o.write(json.dumps({'id': r['id'], 'token_ids': [int(x) for x in ids], 'decoded': dec}, ensure_ascii=False) + '\\n')\n",
        encoding="utf-8",
    )
    if args.hf_docker_image:
        subprocess.run([
            "docker", "run", "--rm",
            "-v", f"{args.model_dir}:{args.model_dir}:ro",
            "-v", f"{work_dir}:{work_dir}",
            "--entrypoint", "python3", args.hf_docker_image,
            str(hf_script), args.model_dir, str(in_jsonl), str(hf_out),
        ], check=True)
    else:
        subprocess.run([sys.executable, str(hf_script), args.model_dir, str(in_jsonl), str(hf_out)], check=True)

    hf_rows = {r["id"]: r for r in (json.loads(l) for l in hf_out.open(encoding="utf-8") if l.strip())}

    passed = 0
    tmpl_passed = 0
    tmpl_total = 0
    mismatches = []
    for c in cases:
        cid = c["id"]
        cc = cc_rows[cid]
        hf = hf_rows[cid]
        ids_ok = (cc["token_ids"] == hf["token_ids"])
        dec_ok = (cc["decoded"] == hf["decoded"])
        ok = ids_ok and dec_ok
        if "messages" in c:
            tmpl_total += 1
            if ok:
                tmpl_passed += 1
        if ok:
            passed += 1
        elif len(mismatches) < 10:
            mismatches.append({
                "id": cid, "ids_ok": ids_ok, "dec_ok": dec_ok,
                "cc_len": len(cc["token_ids"]), "hf_len": len(hf["token_ids"]),
            })
    total = len(cases)
    return {
        "total": total,
        "passed": passed,
        "exact_match_pct": round(100.0 * passed / max(1, total), 4),
        "template_total": tmpl_total,
        "template_passed": tmpl_passed,
        "template_exact_match_pct": round(100.0 * tmpl_passed / max(1, tmpl_total), 4),
        "sample_mismatches": mismatches,
    }


def run_stage2_and_4_http(args, work_dir: pathlib.Path, prompts: list[dict]) -> tuple[dict, dict, dict]:
    """Run Stage 2 streamed-piece parity (16 prompts) + Stage 4 invariance (>=512 pairs)."""
    port = args.port
    proc, lf, health = start_cocoon(args.cocoon_bin, args.model_dir, args.gpu_index, port, work_dir / "conformance_srv.log")
    try:
        # Stage 2: streamed SSE concatenation vs non-streamed text on 16 prompts (including code indentation)
        stream_prompts = [
            [{"role": "user", "content": "Write a 15-line Python function with nested if/for indentation to compute primes."}],
            [{"role": "user", "content": "Write a Rust function with 4-space indentation and comments."}],
            [{"role": "user", "content": "Output a pretty-printed JSON object with 3 nested keys."}],
            [{"role": "user", "content": "Write three short Serbian sentences using š, đ, č, ć, ž and Cyrillic."}],
        ] + [p["messages"] for p in prompts[:12]]
        stream_ok = 0
        for msgs in stream_prompts:
            pl = {"model": args.model_id, "messages": msgs, "temperature": 0.0, "max_tokens": 64}
            ns = http_chat(port, pl, stream=False)
            st = http_chat(port, pl, stream=True)
            if ns["text"] == st["text"] and ns["reasoning"] == st["reasoning"]:
                stream_ok += 1
        stream_res = {
            "total": len(stream_prompts),
            "passed": stream_ok,
            "exact_match_pct": round(100.0 * stream_ok / max(1, len(stream_prompts)), 4),
        }

        # Stage 4: Short invariance >= 512 pairs across 4 axes (0 mismatches required)
        pool = prompts[:32]
        reset_prefix_cache(port)
        ref_greedy = [
            http_chat(port, {"model": args.model_id, "messages": p["messages"], "temperature": 0.0, "max_tokens": 64, "logprobs": True})
            for p in pool
        ]
        ref_seeded = [
            http_chat(port, {"model": args.model_id, "messages": pool[i]["messages"], "temperature": 0.8, "top_p": 0.95, "top_k": 20, "seed": 100 + i, "max_tokens": 64, "logprobs": True})
            for i in range(16)
        ]

        rng = random.Random(2026121199)
        axes = {}
        total_pairs = 0
        total_mm = 0

        def eval_axis(name: str, target_pairs: int, waves: list[int], seeded: bool = False, stagger_ms: float = 0.0, reset_cache: bool = False):
            nonlocal total_pairs, total_mm
            pairs = 0
            mm = 0
            w = 0
            while pairs < target_pairs:
                b = waves[w % len(waves)]
                if reset_cache and w % 2 == 0:
                    reset_prefix_cache(port)
                idxs = [rng.randrange(16 if seeded else 32) for _ in range(b)]

                def call_one(pos_pi):
                    pos, pi = pos_pi
                    if stagger_ms > 0:
                        time.sleep((pos % 8) * (stagger_ms / 1000.0))
                    if seeded:
                        pl = {"model": args.model_id, "messages": pool[pi]["messages"], "temperature": 0.8, "top_p": 0.95, "top_k": 20, "seed": 100 + pi, "max_tokens": 64, "logprobs": True}
                        ref = ref_seeded[pi]
                    else:
                        pl = {"model": args.model_id, "messages": pool[pi]["messages"], "temperature": 0.0, "max_tokens": 64, "logprobs": True}
                        ref = ref_greedy[pi]
                    return http_chat(port, pl)["sig"] == ref["sig"]

                with concurrent.futures.ThreadPoolExecutor(max_workers=b) as ex:
                    for ok in ex.map(call_one, enumerate(idxs)):
                        pairs += 1
                        if not ok:
                            mm += 1
                w += 1
            axes[name] = {"pairs": pairs, "mismatches": mm, "ub95_failure_rate": round(3.0 / max(1, pairs), 6) if mm == 0 else None}
            total_pairs += pairs
            total_mm += mm
            print(f"  [conformance axis {name}] mm={mm}/{pairs}", flush=True)

        eval_axis("batch_composition", 192, [16, 8, 5, 3, 1, 16, 12])
        eval_axis("arrival_timing", 128, [16, 8, 16], stagger_ms=10.0)
        eval_axis("prefix_cache", 128, [16, 16], reset_cache=True)
        eval_axis("sampling_seeded", 96, [16, 8, 16], seeded=True)

        inv_res = {
            "pairs": total_pairs,
            "mismatches": total_mm,
            "ub95_failure_rate": round(3.0 / max(1, total_pairs), 6) if total_mm == 0 else None,
            "axes": axes,
        }
        return health, stream_res, inv_res
    finally:
        stop_proc(proc, lf)


def run_stage3_fidelity_200(args, work_dir: pathlib.Path, prompts_200: list[dict]) -> dict:
    """Run >=200-prompt noise-floor logits parity vs HF reference (float32/bfloat16)."""
    in_jsonl = work_dir / "fid_200.jsonl"
    cc_bin = work_dir / "cocoon_fid_200.f32"
    hf_bin = work_dir / "hf_fid_200.f32"
    meta_out = work_dir / "fid_200_summary.json"

    # Extract exact token_ids using HF AutoTokenizer first so both engines evaluate identical token streams
    prep_py = work_dir / "prep_and_eval_hf.py"
    prep_py.write_text(
        "import json, sys, numpy as np, torch\n"
        "from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForImageTextToText\n"
        "model_dir, raw_in, ids_out, hf_out = sys.argv[1:5]\n"
        "tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)\n"
        "rows = [json.loads(l) for l in open(raw_in, encoding='utf-8') if l.strip()]\n"
        "id_rows = []\n"
        "for i, r in enumerate(rows):\n"
        "  enc = tok.apply_chat_template(r['messages'], tokenize=True, add_generation_prompt=True)\n"
        "  ids = enc['input_ids'] if hasattr(enc, 'keys') else list(enc)\n"
        "  if ids and isinstance(ids[0], list): ids = ids[0]\n"
        "  id_rows.append({'id': r.get('id', f'p{i}'), 'token_ids': [int(x) for x in ids]})\n"
        "with open(ids_out, 'w', encoding='utf-8') as f:\n"
        "  for x in id_rows: f.write(json.dumps(x) + '\\n')\n"
        "try:\n"
        "  model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map='auto', trust_remote_code=True)\n"
        "except ValueError:\n"
        "  model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16, device_map='auto', trust_remote_code=True)\n"
        "model.eval()\n"
        "out = None\n"
        "V = 0\n"
        "with torch.no_grad():\n"
        "  for i, x in enumerate(id_rows):\n"
        "    inp = torch.tensor([x['token_ids']], dtype=torch.long, device=model.device)\n"
        "    lg = model(input_ids=inp).logits[0, -1].float().cpu().numpy()\n"
        "    if out is None:\n"
        "      V = int(lg.shape[-1])\n"
        "      out = np.empty((len(id_rows), V), dtype=np.float32)\n"
        "    out[i] = lg\n"
        "out.tofile(hf_out)\n"
        "print(f'HF_FID_DONE N={len(id_rows)} V={V}', flush=True)\n",
        encoding="utf-8",
    )
    raw_200 = work_dir / "raw_200.jsonl"
    raw_200.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in prompts_200) + "\n", encoding="utf-8")

    if args.hf_ref_f32 and pathlib.Path(args.hf_ref_f32).is_file():
        # Reuse precomputed HF reference logits + matching tokenized jsonl (sliced to n_fidelity!)
        hf_bin = pathlib.Path(args.hf_ref_f32)
        src_lines = [l for l in pathlib.Path(args.hf_ref_ids).read_text(encoding="utf-8").splitlines() if l.strip()]
        in_jsonl.write_text("\n".join(src_lines[: len(prompts_200)]) + "\n", encoding="utf-8")
    else:
        if args.hf_docker_image:
            subprocess.run([
                "docker", "run", "--rm", "--gpus", f"device={args.gpu_index}", "--ipc=host",
                "-v", f"{args.model_dir}:{args.model_dir}:ro",
                "-v", f"{work_dir}:{work_dir}",
                "--entrypoint", "python3", args.hf_docker_image,
                str(prep_py), args.model_dir, str(raw_200), str(in_jsonl), str(hf_bin),
            ], check=True)
        else:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu_index))
            subprocess.run([sys.executable, str(prep_py), args.model_dir, str(raw_200), str(in_jsonl), str(hf_bin)], env=env, check=True)

    # Compute required max_seq so long prompts in f2_heldout_1000 (>2048 tokens) never fail --eval-logits
    max_tok_len = max(
        len(json.loads(l)["token_ids"])
        for l in in_jsonl.read_text(encoding="utf-8").splitlines()
        if l.strip()
    )
    eval_max_seq = max(4096, ((max_tok_len + 255) // 256) * 256)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu_index))
    subprocess.run([
        args.cocoon_bin, "--model", args.model_dir, "--profile", "attested",
        "--max-seq", str(eval_max_seq),
        "--eval-logits", str(in_jsonl), "--eval-out", str(cc_bin),
    ], env=env, check=True)

    score_py = work_dir / "score_fid.py"
    score_py.write_text(
        "import json, sys, numpy as np\n"
        "hf_p, cc_p, n, out_p = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]\n"
        "r = np.fromfile(hf_p, dtype=np.float32); c = np.fromfile(cc_p, dtype=np.float32)\n"
        "V = c.size // n\n"
        "r = r[:n*V].reshape(n, V).astype(np.float64); c = c[:n*V].reshape(n, V).astype(np.float64)\n"
        "rt1 = np.argmax(r, axis=1); ct1 = np.argmax(c, axis=1)\n"
        "t1 = float(100.0 * np.mean(rt1 == ct1))\n"
        "ct5 = np.argpartition(c, -5, axis=1)[:, -5:]\n"
        "t5 = float(100.0 * np.mean(np.any(ct5 == rt1[:, None], axis=1)))\n"
        "cos = np.sum(r * c, axis=1) / np.maximum(np.linalg.norm(r, axis=1) * np.linalg.norm(c, axis=1), 1e-30)\n"
        "rs = r - np.max(r, axis=1, keepdims=True); cs = c - np.max(c, axis=1, keepdims=True)\n"
        "lpr = rs - np.log(np.sum(np.exp(rs), axis=1, keepdims=True))\n"
        "lpc = cs - np.log(np.sum(np.exp(cs), axis=1, keepdims=True))\n"
        "kl = np.sum(np.exp(lpr) * (lpr - lpc), axis=1)\n"
        "res = {'n_prompts': n, 'vocab_size': V, 'top1_match_pct': round(t1, 3), 'top5_match_pct': round(t5, 3), 'mean_cosine': round(float(cos.mean()), 6), 'mean_kl': round(float(kl.mean()), 6)}\n"
        "open(out_p, 'w').write(json.dumps(res, indent=2))\n",
        encoding="utf-8",
    )
    if args.hf_docker_image:
        dcmd = ["docker", "run", "--rm", "-v", f"{work_dir}:{work_dir}"]
        if hf_bin.parent.resolve() != work_dir.resolve():
            dcmd.extend(["-v", f"{hf_bin.parent}:{hf_bin.parent}:ro"])
        dcmd.extend([
            "--entrypoint", "python3", args.hf_docker_image,
            str(score_py), str(hf_bin), str(cc_bin), str(len(prompts_200)), str(meta_out),
        ])
        subprocess.run(dcmd, check=True)
    else:
        subprocess.run([sys.executable, str(score_py), str(hf_bin), str(cc_bin), str(len(prompts_200)), str(meta_out)], check=True)
    return json.loads(meta_out.read_text(encoding="utf-8"))


SUPPORTED_CONFORMANCE_GPU_FAMILIES = ("sm_86", "sm_89", "sm_90", "sm_120", "sm_121")


def resolve_conformance_gpu_family(gpu_prov: dict, target_arch: str = "auto") -> str:
    """Resolve and validate the canonical GPU family (`sm_86`/`sm_89`/`sm_90`/`sm_120`/`sm_121`)."""
    detected = str(gpu_prov.get("gpu_family") or "").strip()
    if not detected or detected == "unknown":
        detected = ec.derive_gpu_family(
            str(gpu_prov.get("gpu_model") or ""),
            gpu_prov.get("compute_capability"),
        )
    if target_arch and target_arch != "auto":
        if target_arch not in SUPPORTED_CONFORMANCE_GPU_FAMILIES:
            raise ValueError(
                f"Unsupported --target-arch '{target_arch}'. Supported: {SUPPORTED_CONFORMANCE_GPU_FAMILIES}"
            )
        if detected != "unknown" and detected != target_arch:
            raise ValueError(
                f"Detected GPU family '{detected}' ({gpu_prov.get('gpu_model')}) does not match --target-arch '{target_arch}'"
            )
        return target_arch
    if detected not in SUPPORTED_CONFORMANCE_GPU_FAMILIES:
        raise ValueError(
            f"Unsupported or unknown GPU family '{detected}' ({gpu_prov.get('gpu_model')}). "
            f"Supported: {SUPPORTED_CONFORMANCE_GPU_FAMILIES}"
        )
    return detected


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--model-id", default="model")
    ap.add_argument("--cocoon-bin", required=True)
    ap.add_argument("--prompts-jsonl", default=str(REPO / "benchmarks/inputs/frozen/f2_heldout_1000.jsonl"))
    ap.add_argument("--n-fidelity", type=int, default=200)
    ap.add_argument("--gpu-index", default="0")
    ap.add_argument(
        "--target-arch",
        default="auto",
        choices=("auto",) + SUPPORTED_CONFORMANCE_GPU_FAMILIES,
        help="Validate and record target GPU SM family (sm_86, sm_89, sm_90, sm_120, sm_121)",
    )
    ap.add_argument("--port", type=int, default=18602)
    ap.add_argument("--t0-utc", required=True, help="ISO-8601 UTC timestamp when weights landed on disk")
    ap.add_argument("--git-commit", default="")
    ap.add_argument("--hf-docker-image", default="", help="Optional Docker image with transformers+torch")
    ap.add_argument("--hf-ref-f32", default="", help="Optional precomputed reference .f32 logits for fidelity stage")
    ap.add_argument("--hf-ref-ids", default="", help="Optional precomputed tokenized .jsonl matching --hf-ref-f32")
    ap.add_argument("--ref-name", default="hf_transformers", help="Exact reference engine name for Stage 3 fidelity (Rule 6)")
    ap.add_argument("--skip-fidelity", action="store_true", help="Skip Stage 3 if HF model class is unavailable")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    prompts_path = pathlib.Path(args.prompts_jsonl)
    prompts = [json.loads(l) for l in prompts_path.open(encoding="utf-8") if l.strip()]
    gpu_prov = ec.query_gpu_provenance(args.gpu_index)
    gpu_family = resolve_conformance_gpu_family(gpu_prov, args.target_arch)
    gpu_prov["gpu_family"] = gpu_family
    w_manifest = ec.compute_weights_manifest(args.model_dir)
    bin_sha = ec.sha256_file(pathlib.Path(args.cocoon_bin))

    work_dir = pathlib.Path(tempfile.mkdtemp(prefix="cocoon_conf_"))
    print(f"[conformance] {args.model_name} | gpu_family={gpu_family} | work_dir={work_dir}", flush=True)
    tok_res = run_stage1_tokenizer(args, work_dir, prompts)
    print(f"[conformance] Stage 1 Tokenizer: {tok_res['passed']}/{tok_res['total']} ({tok_res['exact_match_pct']}%) | Template: {tok_res['template_passed']}/{tok_res['template_total']}", flush=True)

    health, stream_res, inv_res = run_stage2_and_4_http(args, work_dir, prompts)
    print(f"[conformance] Stage 2 Streamed SSE: {stream_res['passed']}/{stream_res['total']} | Stage 4 Invariance: {inv_res['mismatches']}/{inv_res['pairs']}", flush=True)

    fid_res = None
    if not args.skip_fidelity:
        fid_res = run_stage3_fidelity_200(args, work_dir, prompts[: args.n_fidelity])
        fid_res["comparator_engine"] = args.ref_name
        print(f"[conformance] Stage 3 Fidelity (n={fid_res['n_prompts']}, ref={args.ref_name}): top1={fid_res['top1_match_pct']}% cos={fid_res['mean_cosine']} kl={fid_res['mean_kl']}", flush=True)

    runs_ok = (
        tok_res["exact_match_pct"] == 100.0
        and tok_res["template_exact_match_pct"] == 100.0
        and stream_res["exact_match_pct"] == 100.0
        and inv_res["pairs"] >= 500
        and inv_res["mismatches"] == 0
        and (fid_res is not None and fid_res["n_prompts"] >= 200)
    )
    t_now = ec.utc_now_iso()
    tier = "Runs" if runs_ok else "Failed"

    doc = {
        "schema": "cocoon-evidence/3",
        "experiment": "w1_model_conformance_c3",
        "model_name": args.model_name,
        "model_path": args.model_dir,
        "tier": tier,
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
        "command_line": " ".join(sys.argv),
        "input_set_sha256": ec.sha256_file(prompts_path),
        "weights_manifest": w_manifest,
        "weights_manifest_sha256": w_manifest["weights_manifest_sha256"],
        **gpu_prov,
        "gpu_family": gpu_family,
        "card_label": gpu_family,
        "tokenizer_parity": tok_res,
        "streamed_decode_parity": stream_res,
        "fidelity_runs_tier": fid_res,
        "invariance_runs_tier": inv_res,
        "onboarding_clock": {
            "t0_weights_on_disk": args.t0_utc,
            "t_runs": t_now if runs_ok else None,
            "t_certified": None,
        },
        "per_item": [
            {"stage": "tokenizer_parity", **tok_res},
            {"stage": "streamed_decode_parity", **stream_res},
            {"stage": "fidelity_runs_tier", **(fid_res or {"skipped": True})},
            {"stage": "invariance_runs_tier", **inv_res},
        ],
        "verdict": "Pending controller decision",
        "evidence_signature": None,
        "utc_timestamp": t_now,
    }
    try:
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "repro"))
        from evidence_sanitize import sanitize_evidence_doc as _san
        doc = _san(doc)
    except Exception:
        pass
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"[conformance] WROTE {out_p} | tier={tier}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
