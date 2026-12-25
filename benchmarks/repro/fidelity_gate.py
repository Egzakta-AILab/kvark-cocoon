#!/usr/bin/env python3
"""
Kvark Cocoon — Pillar #1 Reference Fidelity Gate (500-Prompt Full-Vocab Suite)

Independently compares Kvark Cocoon (`cocoon-serve`) against official HuggingFace
`transformers` PyTorch reference implementations on the exact same model weights
and exact same token IDs across 500 diverse multilingual, code, math, structured,
and long-context prompts:

  Stage A (Tokenizer Gate):
    - 500 raw strings across 10 categories (EN, math, code, Serbian Latin+Cyrillic,
      DE/FR, CJK, AR/EL/HE, JSON/XML/whitespace, emoji/Unicode edge cases, long prose)
    - Exact token-ID match rate: `cocoon-tok` vs `transformers.AutoTokenizer`

  Stage B (Full-Vocabulary Logit Gate — 500 x V floats):
    - Exact full-vocab `f32` next-token logits from HF PyTorch (`torch.no_grad()`)
      vs `cocoon-serve --eval-logits` on identical HF-tokenized `input_ids`
    - Metrics: Top-1 match %, Top-5 overlap %, Ref-Top-1-in-Top-5 %, full-vocab
      Cosine similarity, KL(P_ref || P_cocoon) at T=1.0 (float64), MAE, p95/max diff,
      and breakdown of any top-1 flip by reference top1-vs-top2 logit margin.

Usage (two-step for containerized HF + native bare-metal Cocoon):
  1. Generate deterministic 500-prompt set:
       python3 fidelity_gate.py gen-prompts --out /tmp/fid/prompts_500.jsonl
  2. Run inside HF PyTorch container (GPU 0) to produce HF tokens + ref logits:
       python3 fidelity_gate.py run-hf --model /models/gemma-4-31b-it \
         --prompts /tmp/fid/prompts_500.jsonl --out-dir /tmp/fid/gemma4
  3. Run bare-metal Cocoon on host (GPU 0):
       ./target/release/cocoon-serve --model /models/gemma-4-31b-it \
         --eval-tok /tmp/fid/prompts_500.jsonl --eval-out /tmp/fid/gemma4/cocoon_tok.jsonl
       ./target/release/cocoon-serve --model /models/gemma-4-31b-it \
         --eval-logits /tmp/fid/gemma4/hf_ids.jsonl --eval-out /tmp/fid/gemma4/cocoon_logits.bin
  4. Compare full-vocab logits & tokenizer parity and emit signed JSON report:
       python3 fidelity_gate.py compare --out-dir /tmp/fid/gemma4 --model-name gemma-4-31b-it
"""

import argparse
import hashlib
import json
import math
import os
import pathlib
import sys
import time


def build_500_prompts():
    """Deterministic 500-prompt suite (10 categories x 50 prompts each)."""
    prompts = []

    def add(cat, idx, text):
        prompts.append({"id": f"{cat}_{idx:02d}", "category": cat, "text": text})

    # 1. English factual & technical prose (50)
    en_topics = [
        "Explain the difference between synchronous and asynchronous I/O in Linux kernels.",
        "Why does floating-point addition fail associativity in parallel GPU reductions?",
        "Summarize the architectural trade-offs between PCIe Gen5 and NVLink for MoE models.",
        "Describe how AES-256-GCM provides both confidentiality and integrity.",
        "What is the role of RMSNorm in modern transformer blocks?",
        "How does rotary position embedding encode relative token distances?",
        "Explain what causes KV cache memory bandwidth to bottleneck long-context decode.",
        "Compare BPE and SentencePiece unigram tokenization on rare compound words.",
        "What happens during speculative decoding when a draft token is rejected?",
        "Why do financial regulators require reproducible inference audit trails?",
    ]
    en_frames = [
        "Answer concisely in two sentences: {t}",
        "Provide a bullet-point technical explanation: {t}",
        "In a graduate systems seminar, a student asks: {t} Professor:",
        "Write an executive summary (max 40 words) addressing: {t}",
        "True or false, and explain why: {t}",
    ]
    for i in range(50):
        add("en_prose", i, en_frames[i // 10].format(t=en_topics[i % 10]))

    # 2. Math, logic & symbolic arithmetic (50)
    for i in range(50):
        a = 17 + i * 7
        b = 23 + (i % 13) * 5
        c = 11 + (i % 9) * 3
        kind = i % 5
        if kind == 0:
            txt = f"Compute ({a} * {b}) + {c} - {a // 3}. Show only the final integer."
        elif kind == 1:
            txt = f"Solve for x: {c}x + {a} = {b * 4 + a}. State the exact value of x."
        elif kind == 2:
            txt = f"A GPU transfers {a} MiB over PCIe at {b} GB/s. How many milliseconds does it take?"
        elif kind == 3:
            txt = f"If P(A) = 0.{(i%8)+1}5 and P(B|A) = 0.{(i%7)+2}, compute P(A and B) to 4 decimal places."
        else:
            txt = f"What is the remainder when {a}^{3} + {b} is divided by {c}?"
        add("math_logic", i, txt)

    # 3. Code: Rust, Python, CUDA/PTX, SQL, Bash (50)
    code_templates = [
        "```rust\nfn dot_f32(a: &[f32], b: &[f32]) -> f32 {{\n    // Implement dot product for len={n}\n",
        "```python\ndef top_k_softmax(logits: list[float], k: int = {n}) -> list[float]:\n    \"\"\"Return top-k probabilities.\"\"\"\n",
        "```sql\nSELECT tenant_id, COUNT(*) AS cnt, AVG(latency_ms)\nFROM inference_audit\nWHERE seq >= {n}\nGROUP BY",
        "```c\n__global__ void rmsnorm_kernel(const float* x, float* y, int dim) {{\n    int tid = threadIdx.x; // block={n}\n",
        "```bash\n#!/usr/bin/env bash\nset -euo pipefail\n# Verify SHA-256 checksum for shard {n}\nsha256sum",
    ]
    for i in range(50):
        add("code", i, code_templates[i % 5].format(n=16 + i * 4))

    # 4. Serbian Latin & Cyrillic (50)
    sr_lat = [
        "Objasni ukratko šta znači determinizam u radu jezičkih modela u bankarskom sektoru (član {n}).",
        "Napiši kratak zvaničan dopis Narodnoj banci Srbije povodom revizije AI sistema broj {n}.",
        "Koja je razlika između zaštite podataka po GDPR članu 17 i čuvanja revizionog traga #{n}?",
        "Prevedi na engleski: Đorđe je žurno čitao izveštaj o šifrovanju ključevima dužine {n} bita.",
        "Izračunaj prosečnu potrošnju servera sa {n} grafičkih kartica pod tečnim hlađenjem.",
    ]
    sr_cyr = [
        "Објасни укратко разлику између локалне и облачне обраде података за предузеће број {n}.",
        "Напиши сажетак извештаја о усклађености са Законом о вештачкој интелигенцији (тачка {n}).",
        "Преведи на енглески: Љиљана и Ђорђе су проверили криптографски потпис документа #{n}.",
        "Које предности доноси директно течно хлађење за кластер од {n} рачунарских чворова?",
        "Наброј три кључна корака за безбедно брисање корисничких кључева у систему верзије {n}.",
    ]
    for i in range(25):
        add("sr_latin", i, sr_lat[i % 5].format(n=i + 1))
    for i in range(25):
        add("sr_cyrillic", i, sr_cyr[i % 5].format(n=i + 1))

    # 5. German & French enterprise text (50)
    de_t = [
        "Erklären Sie die Anforderungen der EU-KI-Verordnung Artikel {n} für Hochrisiko-Systeme.",
        "Warum ist deterministische Inferenz für Prüfpfade in deutschen Banken entscheidend (Fall {n})?",
        "Übersetzen Sie ins Englische: Größere Kontextfenster erhöhen den Speicherbedarf um Faktor {n}.",
        "Fassen Sie zusammen: Schlüsselverwaltung mit Berechtigung 0600 verhindert unbefugten Zugriff #{n}.",
        "Berechnen Sie die Latenzreduktion bei {n}% weniger Denk-Token ohne Qualitätsverlust.",
    ]
    fr_t = [
        "Expliquez brièvement l'importance de la reproductibilité pour l'audit d'un modèle d'IA (cas n°{n}).",
        "Résumez l'article 17 du RGPD concernant l'effacement cryptographique des données client #{n}.",
        "Traduisez en anglais : L'architecture souveraine élimine toute dépendance externe (version {n}).",
        "Quels sont les avantages d'un binaire autonome sans dépendances Python pour le déploiement #{n} ?",
        "Calculez le débit agrégé pour {n} requêtes simultanées avec un contexte de 32 768 jetons.",
    ]
    for i in range(25):
        add("eu_de", i, de_t[i % 5].format(n=i + 1))
    for i in range(25):
        add("eu_fr", i, fr_t[i % 5].format(n=i + 1))

    # 6. CJK: Chinese, Japanese, Korean (50)
    cjk_t = [
        "请用两句话解释混合专家模型（MoE）在推理阶段的显存带宽瓶颈（示例{n}）。",
        "在批处理大小为{n}时，为什么非原子归约可以消除浮点数舍入漂移？",
        "次の文章を英語に翻訳してください：第{n}世代の推論エンジンは外部依存ゼロで動作します。",
        "バッチ不変性が金融機関の監査において重要な理由を{n}文字程度で説明してください。",
        "배치 크기 {n}에서 결정론적 추론이 중요한 이유를 두 문장으로 설명하세요.",
    ]
    for i in range(50):
        add("cjk", i, cjk_t[i % 5].format(n=i + 1))

    # 7. Arabic, Greek, Hebrew non-Latin scripts (50)
    nonlat_t = [
        "اشرح باختصار أهمية الحتمية في أنظمة الذكاء الاصطناعي للمؤسسات المالية (حالة رقم {n}).",
        "Εξήγησε συνοπτικά πώς λειτουργεί η κρυπτογραφική επαλήθευση αρχείων καταγραφής (περίπτωση {n}).",
        "הסבר בקצרה מדוע אימות קריפטוגרפי חשוב במערכות בינה מלאכותית ארגוניות (מקרה {n}).",
        "Compare UTF-8 byte lengths for: Београд, Αθήνα, القاهرة, ירושלים, 東京 (sample {n}).",
        "Translate to English: Αλγόριθμος επαλήθευσης #{n} / خوارزمية التحقق #{n}.",
    ]
    for i in range(50):
        add("non_latin", i, nonlat_t[i % 5].format(n=i + 1))

    # 8. JSON, XML, Markdown tables, regex, whitespace/escapes (50)
    for i in range(50):
        kind = i % 5
        if kind == 0:
            txt = f'{{"schema":"audit/2","seq":{i},"ok":true,"tags":["a\\tb","c\\nd"],"val":{-0.125*(i+1):.4f}}}\nExplain the JSON field "val":'
        elif kind == 1:
            txt = f"<record id=\"{i}\"><metric name=\"kl_div\">0.000{i}</metric></record>\nExtract metric:"
        elif kind == 2:
            txt = f"| Col A | Col B | Col C |\n|---|---:|---|\n| row_{i} | {i*13} | `0x{i+16:04x}` |\nNext row:"
        elif kind == 3:
            txt = f"Regex: `^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{{2,}}$` — Does `user_{i}@example.org` match?"
        else:
            txt = f"Indentation test:\n\tline_1 = {i}\n    line_2 = {i*2}\r\n  line_3 = \"quote\\\"here\"\nParse:"
        add("structured", i, txt)

    # 9. Unicode, emojis, math symbols, adversarial spacing & edge cases (50)
    edge_t = [
        "Symbols: ∑(i=1..{n}) i² ≈ π·√{n} ≠ ∞ ≤ ≥ → ⇒ — – … «guillemets»",
        "Emoji mix: 🚀🔒🧪⚖️🇷🇸🇪🇺 Check status #{n}: ✅ PASS / ❌ FAIL",
        "   Leading   multiple   spaces\t\tand\ttabs   trailing   {n}   ",
        "Numbers & punctuation: 1,234,567.890123 | 1e-{n} | 0xdeadbeef | v0.9.0-beta+{n}",
        "Contractions & apostrophes: don't, won't, I've, we'll, it's, O'Brien's, l'état, d'aujourd'hui ({n}).",
    ]
    for i in range(50):
        add("unicode_edge", i, edge_t[i % 5].format(n=(i % 19) + 1))

    # 10. Multi-paragraph longer prompts (150–400 tokens) (50)
    para = (
        "In high-assurance enterprise deployments, inference engines must deliver predictable latency, "
        "bounded memory usage, and verifiable output consistency across concurrent user requests. "
        "When multiple requests are batched together on modern GPU accelerators, standard parallel "
        "reductions can reorder floating-point additions depending on batch size and thread scheduling, "
        "producing subtle logit perturbations that occasionally flip argmax decisions. "
    )
    for i in range(50):
        reps = 2 + (i % 4)
        body = (para * reps) + f"\nCase study #{i+1}: Given batch_size={8 + (i%5)*8} and context_len={4096*(1+(i%4))}, summarize the primary bottleneck in one sentence:"
        add("long_context", i, body)

    assert len(prompts) == 500, f"Expected 500 prompts, got {len(prompts)}"
    return prompts


def cmd_gen_prompts(args):
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    prompts = build_500_prompts()
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for p in prompts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"[fidelity-gate] Generated {len(prompts)} prompts -> {out} (sha256={digest[:16]}...)")


def cmd_run_hf(args):
    import numpy as np
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = [json.loads(l) for l in pathlib.Path(args.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        prompts = prompts[: args.limit]

    t0 = time.time()
    print(f"[hf-ref] Loading tokenizer from {args.model} (transformers {transformers.__version__}, torch {torch.__version__})...")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    # Stage A: Save HF raw tokenization (add_special_tokens=False) AND chat/BOS input_ids for Stage B
    hf_tok_path = out_dir / "hf_tok.jsonl"
    hf_ids_path = out_dir / "hf_ids.jsonl"
    all_ids = []
    with hf_tok_path.open("w", encoding="utf-8", newline="\n") as ft, hf_ids_path.open("w", encoding="utf-8", newline="\n") as fi:
        for p in prompts:
            raw_ids = tok.encode(p["text"], add_special_tokens=False)
            ft.write(json.dumps({"id": p["id"], "category": p["category"], "token_ids": raw_ids}, ensure_ascii=False) + "\n")
            # For Stage B logit comparison, include BOS if tokenizer normally prepends one
            model_ids = tok.encode(p["text"], add_special_tokens=True)
            if not model_ids:
                model_ids = raw_ids if raw_ids else [0]
            all_ids.append(model_ids)
            fi.write(json.dumps({"id": p["id"], "category": p["category"], "token_ids": model_ids}, ensure_ascii=False) + "\n")
    print(f"[hf-ref] Tokenized {len(prompts)} prompts in {time.time() - t0:.2f}s")

    if args.tok_only:
        return

    t_load = time.time()
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    model_type = getattr(cfg, "model_type", "unknown")
    print(f"[hf-ref] Loading model (model_type={model_type}, arch={getattr(cfg, 'architectures', None)}) on cuda:0...")

    dtype_map = {"auto": "auto", "float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    load_kwargs = dict(
        device_map={"": 0},
        trust_remote_code=True,
        dtype=dtype_map[args.dtype],
    )
    if args.attn_impl:
        load_kwargs["attn_implementation"] = args.attn_impl
    if args.dequant_fp8:
        from transformers import FineGrainedFP8Config
        load_kwargs["quantization_config"] = FineGrainedFP8Config(dequantize=True)
    model = None
    ref_backend = f"transformers/{transformers.__version__} (dtype={args.dtype}, attn={args.attn_impl or 'default'})"
    try:
        # Handle multimodal ConditionalGeneration wrappers (e.g., Gemma4, Qwen4, Inkling2)
        if any(a.endswith("ForConditionalGeneration") for a in (getattr(cfg, "architectures", None) or [])):
            from transformers import AutoModelForImageTextToText
            try:
                model = AutoModelForImageTextToText.from_pretrained(args.model, **load_kwargs)
            except Exception as e1:
                print(f"[hf-ref] AutoModelForImageTextToText fallback ({e1}); trying AutoModelForCausalLM...")
                model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
        else:
            model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    except Exception as e:
        print(f"[hf-ref] ERROR loading with transformers: {e}")
        sys.exit(2)

    model.eval()
    print(f"[hf-ref] Model loaded in {time.time() - t_load:.1f}s (device={next(model.parameters()).device}, dtype={next(model.parameters()).dtype})")

    ref_bin_path = out_dir / "ref_logits.bin"
    top1_ids = []
    top1_logits = []
    vocab_size = 0
    t_eval = time.time()

    with torch.no_grad(), ref_bin_path.open("wb") as fb:
        for idx, ids in enumerate(all_ids):
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            out = model(input_ids=inp, use_cache=False)
            logits_t = out.logits[0, -1, :].float().cpu().numpy().astype("<f4")
            if vocab_size == 0:
                vocab_size = int(logits_t.shape[0])
            best_id = int(np.argmax(logits_t))
            top1_ids.append(best_id)
            top1_logits.append(float(logits_t[best_id]))
            fb.write(logits_t.tobytes())
            if (idx + 1) % 50 == 0:
                print(f"[hf-ref] progress: {idx + 1}/{len(all_ids)} ({time.time() - t_eval:.1f}s)", flush=True)

    elapsed_s = time.time() - t_eval
    meta = {
        "ref_backend": ref_backend,
        "torch_version": torch.__version__,
        "model_path": args.model,
        "model_type": model_type,
        "n_prompts": len(all_ids),
        "vocab_size": vocab_size,
        "elapsed_s": round(elapsed_s, 3),
        "top1_ids": top1_ids,
        "top1_logits": [round(x, 6) for x in top1_logits],
    }
    (out_dir / "ref_logits.bin.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[hf-ref] DONE: {len(all_ids)} prompts (V={vocab_size}) in {elapsed_s:.2f}s ({len(all_ids)/max(elapsed_s,1e-6):.1f} prompts/s)")


def cmd_compare(args):
    import numpy as np

    out_dir = pathlib.Path(args.out_dir)

    # Stage A: Tokenizer exact comparison
    tok_report = None
    hf_tok_p = out_dir / "hf_tok.jsonl"
    cc_tok_p = out_dir / "cocoon_tok.jsonl"
    if hf_tok_p.exists() and cc_tok_p.exists():
        hf_rows = [json.loads(l) for l in hf_tok_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        cc_rows = [json.loads(l) for l in cc_tok_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        n_tok = min(len(hf_rows), len(cc_rows))
        exact = 0
        mismatches = []
        by_cat = {}
        for i in range(n_tok):
            h = hf_rows[i]
            c = cc_rows[i]
            cat = h.get("category", "unknown")
            by_cat.setdefault(cat, [0, 0])
            by_cat[cat][1] += 1
            if h["token_ids"] == c["token_ids"]:
                exact += 1
                by_cat[cat][0] += 1
            elif len(mismatches) < 15:
                mismatches.append({
                    "id": h["id"],
                    "category": cat,
                    "hf_len": len(h["token_ids"]),
                    "cc_len": len(c["token_ids"]),
                    "hf_head": h["token_ids"][:20],
                    "cc_head": c["token_ids"][:20],
                })
        tok_report = {
            "n_prompts": n_tok,
            "exact_match_count": exact,
            "exact_match_pct": round(100.0 * exact / max(n_tok, 1), 3),
            "by_category": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_cat.items())},
            "sample_mismatches": mismatches,
        }

    # Stage B: Full-Vocab Logit comparison
    ref_bin_p = out_dir / args.ref_bin
    got_bin_p = out_dir / args.got_bin
    ref_meta_p = out_dir / f"{args.ref_bin}.meta.json"
    cc_meta_p = out_dir / f"{args.got_bin}.meta.json"
    ref_meta = json.loads(ref_meta_p.read_text(encoding="utf-8")) if ref_meta_p.exists() else {}
    cc_meta = json.loads(cc_meta_p.read_text(encoding="utf-8")) if cc_meta_p.exists() else {}
    hf_ids_rows = [json.loads(l) for l in (out_dir / "hf_ids.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    n_ref = ref_meta.get("n_prompts", len(hf_ids_rows))
    n_cc = cc_meta.get("n_prompts", len(hf_ids_rows))
    n = min(n_ref, n_cc)
    v_ref = ref_meta.get("vocab_size", ref_bin_p.stat().st_size // (n_ref * 4))
    v_cc = cc_meta.get("vocab_size", got_bin_p.stat().st_size // (n_cc * 4))
    v = min(v_ref, v_cc)

    ref_arr = np.memmap(ref_bin_p, dtype="<f4", mode="r", shape=(n_ref, v_ref))
    cc_arr = np.memmap(got_bin_p, dtype="<f4", mode="r", shape=(n_cc, v_cc))

    top1_exact = 0
    ref_top1_in_cc_top5 = 0
    top5_overlaps = []
    cosines = []
    kl_divs = []
    maes = []
    max_diffs = []
    top100_maes = []
    flips = []
    per_item = []

    for i in range(n):
        r = np.asarray(ref_arr[i, :v], dtype=np.float64)
        c = np.asarray(cc_arr[i, :v], dtype=np.float64)

        # Mask non-finite if any
        finite = np.isfinite(r) & np.isfinite(c)
        if not np.all(finite):
            r = np.where(finite, r, -1e9)
            c = np.where(finite, c, -1e9)

        diff = np.abs(c - r)
        maes.append(float(np.mean(diff)))
        max_diffs.append(float(np.max(diff)))

        # Cosine similarity
        rn = float(np.linalg.norm(r))
        cn = float(np.linalg.norm(c))
        cosines.append(float(np.dot(r, c) / max(rn * cn, 1e-12)))

        # Top-k indices
        r_top5 = np.argpartition(r, -5)[-5:]
        r_top5 = r_top5[np.argsort(r[r_top5])[::-1]]
        c_top5 = np.argpartition(c, -5)[-5:]
        c_top5 = c_top5[np.argsort(c[c_top5])[::-1]]

        r_top1 = int(r_top5[0])
        c_top1 = int(c_top5[0])
        if r_top1 == c_top1:
            top1_exact += 1
        else:
            r_margin = float(r[r_top5[0]] - r[r_top5[1]])
            c_margin = float(c[c_top5[0]] - c[c_top5[1]])
            flips.append({
                "idx": i,
                "id": hf_ids_rows[i]["id"] if i < len(hf_ids_rows) else f"p{i}",
                "category": hf_ids_rows[i].get("category", "?") if i < len(hf_ids_rows) else "?",
                "ref_top1": r_top1,
                "cc_top1": c_top1,
                "ref_top1_logit": round(float(r[r_top1]), 4),
                "cc_at_ref_top1": round(float(c[r_top1]), 4),
                "ref_margin_1v2": round(r_margin, 5),
                "cc_margin_1v2": round(c_margin, 5),
                "max_logit_diff": round(float(np.max(diff)), 5),
            })

        if r_top1 in c_top5:
            ref_top1_in_cc_top5 += 1
        top5_overlaps.append(len(set(r_top5.tolist()) & set(c_top5.tolist())) / 5.0)

        # Top-100 MAE (focuses on meaningful active logit range, not padded vocab tails)
        r_top100 = np.argpartition(r, -100)[-100:]
        top100_maes.append(float(np.mean(np.abs(c[r_top100] - r[r_top100]))))

        # Exact float64 KL(P_ref || P_cocoon) at T=1.0
        r_shift = r - np.max(r)
        c_shift = c - np.max(c)
        r_logp = r_shift - np.log(np.sum(np.exp(r_shift)))
        c_logp = c_shift - np.log(np.sum(np.exp(c_shift)))
        p_ref = np.exp(r_logp)
        kl = float(np.sum(p_ref * (r_logp - c_logp)))
        kl_val = max(kl, 0.0)
        kl_divs.append(kl_val)
        per_item.append({
            "idx": i,
            "id": hf_ids_rows[i]["id"] if i < len(hf_ids_rows) else f"p{i}",
            "category": hf_ids_rows[i].get("category", "?") if i < len(hf_ids_rows) else "?",
            "prompt_len": len(hf_ids_rows[i].get("token_ids", [])) if i < len(hf_ids_rows) else 0,
            "ref_top1": r_top1,
            "cc_top1": c_top1,
            "top1_match": r_top1 == c_top1,
            "ref_top1_in_top5": bool(r_top1 in c_top5),
            "cosine_sim": round(cosines[-1], 7),
            "kl_div": round(kl_val, 7),
            "mae": round(maes[-1], 6),
            "max_abs_diff": round(max_diffs[-1], 6),
        })

    flips_sorted = sorted(flips, key=lambda x: -x["ref_margin_1v2"])
    close_margin_flips = sum(1 for x in flips if x["ref_margin_1v2"] < 0.1)

    num_prof = cc_meta.get("numeric_profile") or {}
    ptx_hashes = dict(num_prof.get("ptx_module_hashes") or {})
    if args.ptx_extra_hashes:
        ptx_hashes.update(json.loads(args.ptx_extra_hashes))

    report = {
        "schema": "cocoon-evidence/2",
        "evidence_kind": "fidelity_gate",
        "git_commit": args.git_commit or "unknown",
        "binary_sha256": cc_meta.get("binary_sha256", "unknown"),
        "numeric_profile_sha256": cc_meta.get("numeric_profile_sha256", "unknown"),
        "batch_invariant": cc_meta.get("batch_invariant"),
        "numeric_profile": num_prof,
        "ptx_module_hashes": ptx_hashes,
        "command_line": cc_meta.get("command_line", []),
        "cocoon_env": cc_meta.get("cocoon_env", {}),
        "gpu_model": num_prof.get("gpu_name", "unknown"),
        "driver_version": num_prof.get("nvidia_driver_version", "unknown"),
        "cuda_driver_api": num_prof.get("cuda_driver_api", "unknown"),
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_name": args.model_name,
        "ref_backend": args.ref_label or ref_meta.get("ref_backend", "reference"),
        "torch_version": ref_meta.get("torch_version"),
        "n_prompts": n,
        "vocab_compared": v,
        "vocab_ref": v_ref,
        "vocab_cocoon": v_cc,
        "total_logits_compared": n * v,
        "tokenizer_gate": tok_report,
        "logit_gate": {
            "top1_exact_match_count": top1_exact,
            "top1_exact_match_pct": round(100.0 * top1_exact / max(n, 1), 3),
            "ref_top1_in_cocoon_top5_pct": round(100.0 * ref_top1_in_cc_top5 / max(n, 1), 3),
            "mean_top5_overlap_pct": round(100.0 * float(np.mean(top5_overlaps)), 3),
            "mean_cosine_sim": round(float(np.mean(cosines)), 7),
            "min_cosine_sim": round(float(np.min(cosines)), 7),
            "mean_kl_div": round(float(np.mean(kl_divs)), 7),
            "median_kl_div": round(float(np.median(kl_divs)), 7),
            "p95_kl_div": round(float(np.percentile(kl_divs, 95)), 7),
            "max_kl_div": round(float(np.max(kl_divs)), 7),
            "mean_abs_diff_full_vocab": round(float(np.mean(maes)), 6),
            "mean_abs_diff_top100": round(float(np.mean(top100_maes)), 6),
            "p95_max_abs_diff": round(float(np.percentile(max_diffs, 95)), 6),
            "worst_max_abs_diff": round(float(np.max(max_diffs)), 6),
            "total_top1_flips": len(flips),
            "close_margin_flips_lt_0_1": close_margin_flips,
            "largest_margin_flips_sample": flips_sorted[:15],
        },
        "ref_eval_s": ref_meta.get("elapsed_s"),
        "cocoon_eval_s": cc_meta.get("elapsed_s"),
        "per_item": per_item,
    }
    report_str = json.dumps(report, indent=2, ensure_ascii=False)
    report["report_sha256"] = hashlib.sha256(report_str.encode("utf-8")).hexdigest()
    out_p = out_dir / args.out_json
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lg = report["logit_gate"]
    print("=" * 78)
    print(f"  FIDELITY GATE REPORT: {args.model_name} (vs {report['ref_backend']})")
    print("=" * 78)
    if tok_report:
        print(f"  Tokenizer Exact Match : {tok_report['exact_match_count']}/{tok_report['n_prompts']} ({tok_report['exact_match_pct']:.2f}%)")
        if tok_report["sample_mismatches"]:
            print(f"    First tok mismatch  : {tok_report['sample_mismatches'][0]}")
    print(f"  Logits Compared       : {report['total_logits_compared']:,} ({n} prompts x V={v})")
    print(f"  Top-1 Exact Match     : {lg['top1_exact_match_count']}/{n} ({lg['top1_exact_match_pct']:.2f}%) [close-margin<0.1 flips: {close_margin_flips}/{len(flips)}]")
    print(f"  Ref Top-1 in Top-5    : {lg['ref_top1_in_cocoon_top5_pct']:.2f}% | Mean Top-5 Overlap: {lg['mean_top5_overlap_pct']:.2f}%")
    print(f"  Full-Vocab Cosine Sim : mean={lg['mean_cosine_sim']:.7f} | min={lg['min_cosine_sim']:.7f}")
    print(f"  KL(P_ref || P_cocoon) : mean={lg['mean_kl_div']:.6f} | p95={lg['p95_kl_div']:.6f} | max={lg['max_kl_div']:.6f}")
    print(f"  Logit Abs Diff        : MAE(full)={lg['mean_abs_diff_full_vocab']:.5f} | MAE(top100)={lg['mean_abs_diff_top100']:.5f} | p95_max={lg['p95_max_abs_diff']:.5f}")
    print(f"  Eval Speed            : HF={report['ref_eval_s']}s vs Cocoon={report['cocoon_eval_s']}s")
    print(f"  Saved Report          : {out_p}")
    print("=" * 78)


def main():
    ap = argparse.ArgumentParser(description="Kvark Cocoon Reference Fidelity Gate")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen-prompts")
    g.add_argument("--out", required=True)

    r = sub.add_parser("run-hf")
    r.add_argument("--model", required=True)
    r.add_argument("--prompts", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--tok-only", action="store_true")
    r.add_argument("--dtype", choices=["auto", "float32", "bfloat16", "float16"], default="auto")
    r.add_argument("--attn-impl", default="")
    r.add_argument("--dequant-fp8", action="store_true")

    c = sub.add_parser("compare")
    c.add_argument("--out-dir", required=True)
    c.add_argument("--model-name", required=True)
    c.add_argument("--ref-bin", default="ref_logits.bin")
    c.add_argument("--got-bin", default="cocoon_logits.bin")
    c.add_argument("--out-json", default="fidelity_report.json")
    c.add_argument("--ref-label", default="")
    c.add_argument("--git-commit", default="")
    c.add_argument("--ptx-extra-hashes", default="")

    args = ap.parse_args()
    if args.cmd == "gen-prompts":
        cmd_gen_prompts(args)
    elif args.cmd == "run-hf":
        cmd_run_hf(args)
    elif args.cmd == "compare":
        cmd_compare(args)


if __name__ == "__main__":
    main()
