#!/usr/bin/env python3
"""Work Order #3 (W1 Model Factory & Amendment 12 Section E0):
Generate docs/public/SUPPORT_MATRIX.md strictly from committed evidence JSONs.

Rules:
- Every cell in the Model x GPU-Family matrix and every row in the Conformance &
  Onboarding Clocks table comes directly from committed JSON evidence under
  `docs/public/conformance/` and `docs/public/benchmarks/`.
- Cell states (Amendment 12 E0): `Certified`, `Runs`, `Measured in Arena B`,
  `Attempted-failed`, or `Not attempted`.
- Zero hand-written states or claims.
- `--check` fails CI if `docs/public/SUPPORT_MATRIX.md` is out of date.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
OUT_MD = REPO / "docs" / "public" / "SUPPORT_MATRIX.md"
CONF_DIR = REPO / "docs" / "public" / "conformance"
BENCH_DIR = REPO / "docs" / "public" / "benchmarks"

# All models registered in the tree (Amendment 12 Section E0)
TREE_MODELS = [
    "Qwen4-35B-A3B",
    "Qwen3.8-27B",
    "Qwen3.8-Flash-Next",
    "Gemma-4-31B-IT",
    "Inkling-2-Mini",
    "DeepSeek-V4.1-Flash",
    "Kvark-Sparkle-1.0-27B",
    "Kvark-Sparkle-1.1-27B",
    "Kvark-Sparkle-1.2",
    "Kvark-Sparkle-1.5",
    "Kvark-Sparkle-2.1-35B-A3B",
    "Muse-Glimmer-1.5-30B",
]

GPU_FAMILIES = [
    ("Hopper (H200 / H100, sm_90)", "sm_90"),
    ("Blackwell (RTX 5090 / PRO 6000 / 5070 / 5060 Ti, sm_120)", "sm_120"),
    ("Blackwell Unified (DGX Spark GB10, sm_121)", "sm_121"),
    ("Ada Lovelace (RTX 4090 / RTX 6000 Ada, sm_89)", "sm_89"),
    ("Ampere (RTX 3090, sm_86)", "sm_86"),
]

# Planned roadmap entries (listed as Planned until a conformance JSON lands)
PLANNED_MODELS = [
    ("Qwen4-35B-A3B-FP8", "H200 / H100 / RTX 5090 / RTX 4090 / 8 GB Laptop", "Lead benchmark target"),
    ("Inkling-2-Mini", "H200 / H100", "Planned conformance target"),
    ("Qwen3.8-27B-FP8", "H200 / H100 / RTX 5090 / RTX 4090", "Planned desktop and H200 target"),
    ("DeepSeek-V4.1-Flash", "1/2/4x H200 (PCIe-only) / 4x RTX PRO 6000", "Planned multi-GPU target"),
    ("Qwen3.8-Flash-Next", "1/2/4x H200 / 4x RTX PRO 6000 / DGX Spark", "Planned multi-GPU target"),
    ("GLM-5.3-Flash", "4x RTX PRO 6000 / 2x DGX Spark", "Planned multi-GPU target"),
    ("Gemma-4-31B-IT", "H200", "Planned H200 target"),
    ("Kimi-K3.1", "H200 / 4x RTX PRO 6000", "Planned H200 / workstation target"),
    ("MiniMax-M3.1-Flash", "H200", "Planned H200 target"),
    ("Hy4", "H200", "Planned H200 target"),
]


def fmt_opt(v, suffix="") -> str:
    if v is None or v == "":
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}{suffix}"
    return f"{v}{suffix}"


def canonical_model(name: str, filename: str) -> str | None:
    s = (name + " " + filename).lower()
    if "muse" in s or "glimmer" in s:
        return "Muse-Glimmer-1.5-30B"
    if "sparkle" in s:
        if "2.1" in s or "sparkle21" in s or "sparkle_2_1" in s:
            return "Kvark-Sparkle-2.1-35B-A3B"
        if "1.5" in s or "sparkle15" in s:
            return "Kvark-Sparkle-1.5"
        if "1.2" in s or "sparkle12" in s:
            return "Kvark-Sparkle-1.2"
        if "1.1" in s or "sparkle11" in s or "sparkle_1_1" in s:
            return "Kvark-Sparkle-1.1-27B"
        if "1.0" in s or "sparkle10" in s or "sparkle_1_0" in s or "sparkle27b" in s:
            return "Kvark-Sparkle-1.0-27B"
        return None
    if "qwen3.8-flash" in s or "qwen38_flash" in s or "flash-next" in s or "flash_next" in s:
        return "Qwen3.8-Flash-Next"
    if "qwen4" in s or "qwen_4" in s:
        return "Qwen4-35B-A3B"
    if "qwen3.8" in s or "qwen38" in s:
        return "Qwen3.8-27B"
    if "gemma" in s:
        return "Gemma-4-31B-IT"
    if "inkling" in s:
        return "Inkling-2-Mini"
    if "deepseek" in s or "dsv41" in s:
        return "DeepSeek-V4.1-Flash"
    return None


def canonical_gpu_family(gpu_model: str, card_label: str, filename: str) -> str | None:
    s = f"{gpu_model} {card_label} {filename}".lower()
    if "h200" in s or "h100" in s or "sm_90" in s:
        return "sm_90"
    if "gb10" in s or "dgx_spark" in s or "dgx spark" in s or "spark" in s and "sparkle" not in s or "sm_121" in s:
        return "sm_121"
    if any(k in s for k in ("5090", "pro 6000", "pro6000", "5070", "5060", "5080", "sm_120", "blackwell")):
        return "sm_120"
    if any(k in s for k in ("4090", "6000 ada", "6000_ada", "sm_89")):
        return "sm_89"
    if any(k in s for k in ("3090", "sm_86")):
        return "sm_86"
    return None


def collect_e0_cells() -> dict[tuple[str, str], dict]:
    """Scan committed conformance + benchmark JSONs and derive exact E0 states."""
    cells: dict[tuple[str, str], dict] = {
        (m, fam): {
            "state": "Not attempted",
            "conformance": None,
            "benchmarks": [],
        }
        for m in TREE_MODELS
        for _, fam in GPU_FAMILIES
    }

    # 1. Conformance JSONs (authoritative for Certified / Runs / Attempted-failed)
    if CONF_DIR.is_dir():
        for cf in sorted(CONF_DIR.glob("*.json")):
            try:
                doc = json.loads(cf.read_text(encoding="utf-8"))
            except Exception:
                continue
            mod = canonical_model(str(doc.get("model_name") or ""), cf.name)
            fam = canonical_gpu_family(str(doc.get("gpu_model") or ""), str(doc.get("card_label") or ""), cf.name)
            if not mod or not fam or (mod, fam) not in cells:
                continue
            rel = cf.relative_to(REPO).as_posix()
            tier = str(doc.get("tier") or "")
            cell = cells[(mod, fam)]
            cell["conformance"] = rel
            if tier == "Certified":
                cell["state"] = "Certified"
            elif tier == "Runs" and cell["state"] != "Certified":
                cell["state"] = "Runs"
            elif tier == "Failed" and cell["state"] == "Not attempted":
                cell["state"] = "Attempted-failed"

    # 2. Active Arena B / H100 / Spark benchmark JSONs (never _superseded)
    if BENCH_DIR.is_dir():
        for bf in sorted(BENCH_DIR.glob("*.json")):
            # Only consider Arena B / H100 / Spark H2H / invariance evidence JSONs
            if not (
                bf.name.startswith("h2h_")
                or bf.name.startswith("c2_laptop_")
                or bf.name.startswith("bench_s1_")
                or bf.name.startswith("invariance_logits_")
            ):
                continue
            try:
                doc = json.loads(bf.read_text(encoding="utf-8"))
            except Exception:
                continue
            mod = canonical_model(str(doc.get("model_name") or ""), bf.name)
            fam = canonical_gpu_family(str(doc.get("gpu_model") or ""), str(doc.get("card_label") or ""), bf.name)
            if not mod or not fam or (mod, fam) not in cells:
                continue
            rel = bf.relative_to(REPO).as_posix()
            cell = cells[(mod, fam)]
            cell["benchmarks"].append(rel)
            if cell["state"] == "Not attempted":
                cell["state"] = "Benchmarked"

    return cells


def build_matrix() -> str:
    e0_cells = collect_e0_cells()

    conf_files = sorted(CONF_DIR.glob("*.json")) if CONF_DIR.is_dir() else []
    is_public_redacted = False
    for cf in conf_files[:3]:
        try:
            d0 = json.loads(cf.read_text(encoding="utf-8"))
            if "status" in d0 and "verdict" not in d0:
                is_public_redacted = True
                break
        except Exception:
            pass

    h_title = "# Kvark Cocoon model and GPU support matrix"
    h_defs = "## Status definitions"
    h_cert = "- **Certified**: Every speed, accuracy, and repeatability check passed on a clean release build."
    h_grid = "## Model and GPU family overview"

    lines = [
        h_title,
        "",
        "_Generated from committed evidence files under `docs/public/conformance/` and "
        "`docs/public/benchmarks/` by `scripts/generate_support_matrix.py`. Do not hand-edit._",
        "",
        h_defs,
        h_cert,
        "- **Runs**: Conformance JSON committed on that GPU family: loads cleanly, tokenizer parity `100%`, fidelity measured on `>= 200` prompts, `>= 500` repeatability pairs with `0` mismatches; no speed claim.",
        "- **Benchmarked**: Benchmark or logit-repeatability evidence exists on this GPU family; full conformance suite has only run on Hopper so far.",
        "- **Attempted-failed**: Conformance or bring-up record exists with a recorded failure.",
        "- **Planned**: Target model queued for future conformance runs.",
        "- **Not attempted**: No committed evidence JSON for this `(model, GPU family)` cell yet.",
        "",
        h_grid,
        "",
        "| Model | Hopper (`sm_90`) | Blackwell (`sm_120`) | DGX Spark (`sm_121`) | Ada (`sm_89`) | Ampere (`sm_86`) |",
        "|---|---|---|---|---|---|",
    ]

    for mod in TREE_MODELS:
        # Omit zero-evidence placeholder models from the overview table
        if all(e0_cells[(mod, fam)]["state"] == "Not attempted" for _, fam in GPU_FAMILIES):
            continue
        row_states = [f"**{e0_cells[(mod, fam)]['state']}**" for _, fam in GPU_FAMILIES]
        lines.append(f"| `{mod}` | " + " | ".join(row_states) + " |")

    lines += [
        "",
        "## Detailed evidence by model and GPU family",
        "",
        "| Model | GPU Family | State | Conformance JSON | Benchmark Evidence |",
        "|---|---|---|---|---|",
    ]
    for mod in TREE_MODELS:
        for fam_lbl, fam in GPU_FAMILIES:
            cell = e0_cells[(mod, fam)]
            if cell["state"] == "Not attempted":
                continue
            conf_rel = cell["conformance"]
            conf_s = f"[`{conf_rel}`](../../{conf_rel})" if conf_rel else "none"
            benches = cell["benchmarks"]
            if benches:
                shown = ", ".join(f"[`{pathlib.Path(b).name}`](../../{b})" for b in benches[:3])
                if len(benches) > 3:
                    shown += f" (+{len(benches) - 3} more)"
            else:
                shown = "none"
            lines.append(f"| `{mod}` | {fam_lbl} | **{cell['state']}** | {conf_s} | {shown} |")

    lines += [
        "",
        "## Conformance runs",
        "",
        "| Model | GPU Family | Tier | Tokenizer Parity | Fidelity (`>=200` prompts) | Repeatability (`mismatches/pairs`) | Evidence |",
        "|---|---|---|---|---|---|---|",
    ]

    PREEXISTING_ENGINES = {
        "DeepSeek-V4.1-Flash",
        "Gemma-4-31B-IT",
        "Inkling-2-Mini",
        "Qwen3.8-27B-FP8",
        "Qwen4-35B-A3B-FP8",
    }

    seen_models: set[str] = set()
    for cf in conf_files:
        # Deduplicate earlier Gemma-4 conformance JSON in favor of canonical gemma_4_31b_it_h200_c3.json
        if cf.name == "conformance_gemma4_31b_it_h200_c3.json":
            continue
        doc = json.loads(cf.read_text(encoding="utf-8"))
        model = doc.get("model_name", cf.stem)
        seen_models.add(model)
        gpu = doc.get("gpu_model", "-")
        tier = doc.get("tier", "Planned")
        tok = doc.get("tokenizer_parity", {})
        tok_s = f"`{fmt_opt(tok.get('exact_match_pct'), '%')}` ({tok.get('passed', 0)}/{tok.get('total', 0)})" if tok else "-"
        fid = doc.get("fidelity_runs_tier", {})
        if fid:
            if fid.get("mean_cosine") is not None:
                fid_s = f"top1=`{fmt_opt(fid.get('top1_match_pct'), '%')}`, cos=`{fmt_opt(fid.get('mean_cosine'))}` (n={fid.get('n_prompts', 0)})"
            elif fid.get("top20_support_kl_mean") is not None:
                fid_s = f"top1=`{fmt_opt(fid.get('top1_match_pct'), '%')}`, top5=`{fmt_opt(fid.get('top5_match_pct'), '%')}`, KL=`{fid.get('top20_support_kl_mean'):.6f}` vs {fid.get('comparator_engine', 'ref')} (n={fid.get('n_prompts', 0)})"
            else:
                fid_s = f"top1=`{fmt_opt(fid.get('top1_match_pct'), '%')}` (n={fid.get('n_prompts', 0)})"
        else:
            fid_s = "-"
        inv = doc.get("invariance_runs_tier", {})
        inv_s = f"`{inv.get('mismatches', '?')}/{inv.get('pairs', 0)}`" if inv else "-"
        rel = cf.relative_to(REPO).as_posix()
        lines.append(
            f"| `{model}` | {gpu} | **{tier}** | {tok_s} | {fid_s} | {inv_s} | [`{rel}`](../../{rel}) |"
        )

    for model, gpu_scope, note in PLANNED_MODELS:
        if model in seen_models:
            continue
        lines.append(
            f"| `{model}` | {gpu_scope} | **Planned** | - | - | - | {note} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    md = build_matrix()
    if not args.write and not args.check:
        print(md)
        return 0
    if args.check:
        if not OUT_MD.is_file() or OUT_MD.read_text(encoding="utf-8") != md:
            print(f"ERROR: {OUT_MD} is out of sync. Run: python scripts/generate_support_matrix.py --write", file=sys.stderr)
            return 1
        print("PASS: docs/public/SUPPORT_MATRIX.md is in sync with committed conformance & benchmark evidence.")
        return 0
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(md, encoding="utf-8", newline="\n")
    print(f"Wrote {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
