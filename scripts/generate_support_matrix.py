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
REGISTRY_PATH = REPO / "crates" / "cocoon-engine" / "model_registry.json"
BRANDS_DIR = REPO / "brands"


def _detect_repo_brand() -> str:
    readme = REPO / "README.md"
    if readme.is_file():
        head = readme.read_text(encoding="utf-8", errors="ignore")[:1200]
        if "kvark_cocoon_banner" in head or "Kvark Cocoon" in head.splitlines()[0:12].__str__():
            if "lmtek_hive_banner" not in head:
                return "kvark-cocoon"
    return "lmtek-hive"


def _load_brand_title(brand: str = "auto") -> str:
    if brand == "auto":
        brand = _detect_repo_brand()
    manifest = BRANDS_DIR / f"{brand}.toml"
    if manifest.is_file():
        try:
            import tomllib  # Python 3.11+
            data = tomllib.loads(manifest.read_text(encoding="utf-8"))
            title = data.get("support_matrix_title")
            if isinstance(title, str) and title.strip():
                return title.strip()
        except Exception:
            for line in manifest.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s.startswith("support_matrix_title") and "=" in s:
                    val = s.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    return "# Kvark Cocoon model and GPU support matrix" if brand == "kvark-cocoon" else "# LM Tek Hive model and GPU support matrix"


def _load_model_registry() -> dict:
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


_MODEL_REGISTRY = _load_model_registry()

# All models registered in the tree (loaded from canonical crates/cocoon-engine/model_registry.json)
TREE_MODEL_SPECS: list[dict] = list(_MODEL_REGISTRY["tree_models"])
TREE_MODELS: list[str] = [m["name"] for m in TREE_MODEL_SPECS]

GPU_FAMILIES = [
    ("Hopper (H200 / H100, sm_90)", "sm_90"),
    ("Blackwell (RTX 5090 / PRO 6000 / 5070 / 5060 Ti, sm_120)", "sm_120"),
    ("Blackwell Unified (DGX Spark GB10, sm_121)", "sm_121"),
    ("Ada Lovelace (RTX 4090 / RTX 6000 Ada, sm_89)", "sm_89"),
    ("Ampere (RTX 3090, sm_86)", "sm_86"),
]

# Planned roadmap entries (loaded from canonical crates/cocoon-engine/model_registry.json)
PLANNED_MODELS: list[tuple[str, str, str]] = [
    (p["name"], p["gpu_scope"], p["note"]) for p in _MODEL_REGISTRY["planned_models"]
]


def fmt_opt(v, suffix="") -> str:
    if v is None or v == "":
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}{suffix}"
    return f"{v}{suffix}"


def canonical_model(name: str, filename: str) -> str | None:
    s = (name + " " + filename).lower()
    # Evaluate more-specific entries first (e.g. sparkle variants, flash-next before base qwen3.8)
    ordered = sorted(
        TREE_MODEL_SPECS,
        key=lambda m: (
            0 if m.get("match_all_group") else 1,
            -max((len(k) for k in m.get("match_any", [])), default=0),
        ),
    )
    for spec in ordered:
        req_group = spec.get("match_all_group") or []
        if req_group and not all(k in s for k in req_group):
            continue
        if any(k in s for k in spec.get("match_any", [])):
            return spec["name"]
    return None


def canonical_gpu_family(gpu_model: str, card_label: str, filename: str) -> str | None:
    s = f"{gpu_model} {card_label} {filename}".lower()
    if "h200" in s or "h100" in s or "sm_90" in s:
        return "sm_90"
    if "gb10" in s or "dgx_spark" in s or "dgx spark" in s or "spark" in s and "sparkle" not in s or "sm_121" in s:
        return "sm_121"
    if any(k in s for k in ("5090", "pro 6000", "pro6000", "5070", "5060", "5080", "sm_120", "blackwell")):
        return "sm_120"
    if any(k in s for k in ("4090", "6000 ada", "6000_ada", "6000ada", "sm_89")):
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
            tier = str(doc.get("tier") or "")
            if not tier:
                # Skip auxiliary conformance extras (e.g. *_32k_tools.json, *_s3_determinism_c2.json)
                # that have no top-level tier so they never clobber the primary conformance record.
                continue
            mod = canonical_model(str(doc.get("model_name") or ""), cf.name)
            fam = canonical_gpu_family(str(doc.get("gpu_model") or ""), str(doc.get("card_label") or ""), cf.name)
            if not mod or not fam or (mod, fam) not in cells:
                continue
            rel = cf.relative_to(REPO).as_posix()
            cell = cells[(mod, fam)]
            cell["conformance"] = rel
            if tier == "Certified":
                cell["state"] = "Certified"
            elif tier == "Runs" and cell["state"] != "Certified":
                cell["state"] = "Runs"
            elif tier == "Failed" and cell["state"] == "Not attempted":
                cell["state"] = "Attempted-failed"

    # 2. Active Arena B / H100 / Spark / E1 DSV4.1 benchmark JSONs (never _superseded)
    if BENCH_DIR.is_dir():
        for bf in sorted(BENCH_DIR.glob("*.json")):
            # Consider Arena B / H100 / Spark / E1 DSV4.1 H2H / invariance evidence JSONs
            if not (
                bf.name.startswith("h2h_")
                or bf.name.startswith("c2_laptop_")
                or bf.name.startswith("bench_s1_")
                or bf.name.startswith("invariance_logits_")
                or bf.name.startswith("dsv41_")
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

    # 3. Live 6-card Kvark-Sparkle-2.2-35B-A3B GGUF & NVFP4 verification JSONs
    for sub_name in ("sparkle22_gguf_live", "sparkle22_nvfp4_live"):
        s22_dir = BENCH_DIR / sub_name
        if s22_dir.is_dir():
            for bf in sorted(s22_dir.glob("sparkle22_*.json")):
                if "llamacpp_h2h" in bf.name or "quant_report" in bf.name:
                    continue
                try:
                    doc = json.loads(bf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                tel = doc.get("telemetry") if isinstance(doc.get("telemetry"), dict) else {}
                gpu_str = str(tel.get("gpu_name") or tel.get("gpu_model") or doc.get("gpu_smi") or "")
                mod = canonical_model("Kvark-Sparkle-2.2-35B-A3B", bf.name)
                fam = canonical_gpu_family(gpu_str, "", bf.name)
                if not mod or not fam or (mod, fam) not in cells:
                    continue
                rel = bf.relative_to(REPO).as_posix()
                cell = cells[(mod, fam)]
                if rel not in cell["benchmarks"]:
                    cell["benchmarks"].append(rel)
                if cell["state"] == "Not attempted":
                    cell["state"] = "Benchmarked"

    # 4. Wave 5A live cloud BlockEngine & Svila verification JSONs
    w5a_dir = BENCH_DIR / "wave5a_live"
    if w5a_dir.is_dir():
        for bf in sorted(w5a_dir.glob("wave5a_*.json")):
            try:
                doc = json.loads(bf.read_text(encoding="utf-8"))
            except Exception:
                continue
            gpu_str = str(doc.get("gpu") or "")
            fam = canonical_gpu_family(gpu_str, "", bf.name)
            if not fam:
                continue
            rel = bf.relative_to(REPO).as_posix()
            for key, entry in doc.items():
                if not isinstance(entry, dict):
                    continue
                mod = canonical_model(key, key)
                if not mod or (mod, fam) not in cells:
                    continue
                cell = cells[(mod, fam)]
                if rel not in cell["benchmarks"]:
                    cell["benchmarks"].append(rel)
                if cell["state"] == "Not attempted":
                    cell["state"] = "Benchmarked"

    return cells


def build_matrix(brand: str = "lmtek-hive") -> str:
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

    h_title = _load_brand_title(brand)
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
        tier = doc.get("tier")
        if not tier:
            # Skip auxiliary conformance extras (*_32k_tools.json, *_s3_determinism_c2.json)
            # so they are never emitted as bogus "Planned" rows.
            continue
        model = doc.get("model_name", cf.stem)
        seen_models.add(model)
        gpu = doc.get("gpu_model", "-")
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
    ap.add_argument(
        "--brand",
        default="auto",
        help="Brand manifest id under brands/<brand>.toml (default: auto-detect)",
    )
    args = ap.parse_args()

    md = build_matrix(brand=args.brand)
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
