#!/usr/bin/env python3
"""Work Order #3 (W1 Kernel Inventory): Audit every PTX kernel across crates/cocoon-nv/src/ptx*.rs.

Maps each `.visible .entry` to:
  - source file and block family (`attention`, `recurrent`, `moe`, `norms`, `embeddings`,
    `lm_head`, `hyper_connections`, `draft`, `quant_util`, `other`)
  - whether it is loaded in `CocoonNvBackend`
  - number of production launcher call sites in `cocoon-nv` + `cocoon-engine`
  - whether it is exercised in `#[cfg(test)]`
  - dead/unreferenced kernels (`0` call sites in production engine code)

Usage:
  python scripts/kernel_inventory.py [--json out.json] [--strict-unused]
"""
import argparse
import collections
import glob
import json
import os
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent


def classify_block(name: str, src_file: str) -> str:
    n = name.lower()
    if any(k in n for k in ("dflash2", "mtp", "draft", "spec")):
        return "draft"
    if any(k in n for k in ("qsa", "gqa", "flash", "attn", "rope", "mla", "csa2", "kv_")):
        return "attention"
    if any(k in n for k in ("gdn", "kda", "conv1d", "wy", "shortconv", "recur")):
        return "recurrent"
    if any(k in n for k in ("moe", "router", "expert", "bucket", "monomoe", "shared_gu", "shared_down", "shared_swiglu")):
        return "moe"
    if any(k in n for k in ("hc_", "_hc_", "sinkhorn", "hcup")):
        return "hyper_connections"
    if any(k in n for k in ("embed", "ple_", "ngram")):
        return "embeddings"
    if any(k in n for k in ("argmax", "logits", "lm_head", "softcap", "lse")):
        return "lm_head"
    if any(k in n for k in ("norm", "swiglu", "geglu", "silu", "gelu", "accum", "add", "scale", "copy", "zero")):
        return "norms_ops"
    if any(k in n for k in ("quant", "dequant", "bf16", "fp8", "nvfp4", "exl3", "had128", "hadamard", "vlut", "zip", "gemm", "gemv", "wgmma", "hmma", "sk_reduce")):
        return "dense_gemm_quant"
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="", help="Optional JSON report output path")
    ap.add_argument("--strict-unused", action="store_true", help="Exit 1 if any kernel has 0 engine call sites")
    args = ap.parse_args()

    ptx_files = sorted(glob.glob(str(REPO / "crates" / "cocoon-nv" / "src" / "ptx*.rs")))
    entries: dict[str, dict] = {}
    for pf in ptx_files:
        fname = os.path.basename(pf)
        txt = pathlib.Path(pf).read_text(encoding="utf-8")
        for m in re.finditer(r"\.visible\s+\.entry\s+([A-Za-z0-9_]+)\s*\(", txt):
            name = m.group(1)
            entries[name] = {
                "name": name,
                "file": fname,
                "block": classify_block(name, fname),
            }

    nv_src_files = sorted(
        p for p in (REPO / "crates" / "cocoon-nv" / "src").glob("*.rs")
        if not p.name.startswith("ptx")
    )
    prod_parts = []
    test_parts = []
    for p in nv_src_files:
        txt = p.read_text(encoding="utf-8")
        if "#[cfg(test)]" in txt:
            idx = txt.index("#[cfg(test)]")
            prod_parts.append(txt[:idx])
            test_parts.append(txt[idx:])
        else:
            prod_parts.append(txt)
    prod_lib = "\n".join(prod_parts)
    test_lib = "\n".join(test_parts)

    eng_files = sorted(
        list((REPO / "crates" / "cocoon-engine" / "src").rglob("*.rs"))
        + list((REPO / "crates" / "cocoon-bench" / "src").rglob("*.rs"))
    )
    eng_txt = "\n".join(p.read_text(encoding="utf-8") for p in eng_files)

    # Map kernel_name -> struct field(s) fn_* in prod_lib (handles direct let, struct init, AND tuple destructuring!)
    kernel_to_field: dict[str, list[str]] = collections.defaultdict(list)
    # 1. Direct `let fn_x = ... "kernel_name"`
    for m in re.finditer(r"let\s+(fn_[A-Za-z0-9_]+)\s*=\s*[^;]{0,240}?\"([A-Za-z0-9_]+)\"", prod_lib, re.S):
        if m.group(2) in entries and m.group(1) not in kernel_to_field[m.group(2)]:
            kernel_to_field[m.group(2)].append(m.group(1))
    # 1b. Struct field init `field: drv.get_function(..., "kernel_name")` (e.g., DFlash2Funcs::load)
    for m in re.finditer(r"\b([A-Za-z0-9_]+)\s*:\s*[^,\n]{0,160}?get_function\([^,]+,\s*\"([A-Za-z0-9_]+)\"\)", prod_lib):
        if m.group(2) in entries and m.group(1) not in kernel_to_field[m.group(2)]:
            kernel_to_field[m.group(2)].append(m.group(1))
    # 2. Tuple destructuring `let (fn_a, fn_b, ...) = ... Some(drv.get_function(m, "k_a")?), ...`
    for tm in re.finditer(r"let\s*\(([\s\S]{10,4000}?)\)\s*=\s*if\s+let\s+Some\([^)]+\)\s*=\s*[^\{]+\{([\s\S]{10,8000}?)\}\s*else", prod_lib):
        f_names = re.findall(r"\b(fn_[A-Za-z0-9_]+)\b", tm.group(1))
        k_names = re.findall(r'get_function\([^,]+,\s*"([A-Za-z0-9_]+)"\)', tm.group(2))
        if len(f_names) == len(k_names):
            for fn_f, kn in zip(f_names, k_names):
                if kn in entries and fn_f not in kernel_to_field[kn]:
                    kernel_to_field[kn].append(fn_f)
    # 3. Fallback heuristic: match `fn_<exact_or_stripped>` field names declared in struct CocoonNvBackend
    all_struct_fields = set(re.findall(r"\b(fn_[A-Za-z0-9_]+)\s*:", prod_lib))
    for kn in entries:
        if not kernel_to_field.get(kn):
            for cand in (f"fn_{kn}", f"fn_{kn.removesuffix('_f32')}", f"fn_{kn.removesuffix('_bf16')}"):
                if cand in all_struct_fields:
                    kernel_to_field[kn].append(cand)

    # Extract all fn spans in prod_lib (pub fn, trait fn, private helpers)
    fn_spans: list[tuple[str, bool, str]] = []
    fn_matches = list(re.finditer(r"(?m)^    (?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?fn\s+([A-Za-z0-9_]+)\s*(?:<[^>]*>)?\s*\(", prod_lib))
    for i, m in enumerate(fn_matches):
        start = m.start()
        end = fn_matches[i + 1].start() if i + 1 < len(fn_matches) else len(prod_lib)
        fn_spans.append((m.group(1), "pub " in m.group(0), prod_lib[start:end]))

    # Build transitive caller closure inside prod_lib so helper -> pub fn -> engine is tracked accurately
    direct_callers: dict[str, set[str]] = collections.defaultdict(set)
    all_fn_names = {name for name, _, _ in fn_spans}
    for caller, _, body in fn_spans:
        for callee in re.findall(r"\bself\.([A-Za-z0-9_]+)\s*\(", body):
            if callee in all_fn_names and callee != caller:
                direct_callers[callee].add(caller)

    def reachable_methods(seed_fns: list[str]) -> set[str]:
        seen = set(seed_fns)
        stack = list(seed_fns)
        while stack:
            cur = stack.pop()
            for nxt in direct_callers.get(cur, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return seen

    by_block = collections.Counter()
    dead_unloaded = []
    dead_no_launcher = []
    dead_no_engine = []
    untested = []

    rows = []
    for name, info in sorted(entries.items()):
        by_block[info["block"]] += 1
        loaded = f'"{name}"' in prod_lib
        fields = kernel_to_field.get(name, [])
        direct_fns = []
        for fname_m, _is_pub, body in fn_spans:
            if fname_m in ("init", "new", "load_modules"):
                continue
            if any((f"self.{f}" in body or f".{f}" in body) for f in fields):
                direct_fns.append(fname_m)
        launchers = sorted(reachable_methods(direct_fns))
        eng_refs = sum(1 for lname in launchers if re.search(rf"\b{re.escape(lname)}\s*\(", eng_txt))
        in_tests = (
            (name in test_lib)
            or any(f in test_lib for f in fields)
            or any(l in test_lib for l in launchers)
        )
        if not loaded:
            dead_unloaded.append(name)
        elif not launchers:
            dead_no_launcher.append(name)
        elif eng_refs == 0:
            dead_no_engine.append(name)
        if not in_tests:
            untested.append(name)
        rows.append({
            **info,
            "loaded": loaded,
            "fields": fields,
            "launchers": launchers,
            "engine_launcher_refs": eng_refs,
            "tested": in_tests,
        })

    print(f"=== Cocoon PTX Kernel Inventory (W1) ===")
    print(f"Total PTX entries          : {len(entries)}")
    print(f"Loaded in CocoonNvBackend  : {len(entries) - len(dead_unloaded)}")
    print(f"Unloaded dead kernels      : {len(dead_unloaded)}")
    print(f"Loaded w/o pub launcher    : {len(dead_no_launcher)}")
    print(f"Launcher w/o engine ref    : {len(dead_no_engine)}")
    print(f"Exercised in unit tests    : {len(entries) - len(untested)} / {len(entries)}")
    print("By block family:")
    for blk, cnt in sorted(by_block.items(), key=lambda kv: -kv[1]):
        print(f"  {blk:20s}: {cnt:3d}")

    if args.json:
        out = {
            "schema": "cocoon-kernel-inventory/1",
            "total_entries": len(entries),
            "loaded_count": len(entries) - len(dead_unloaded),
            "unloaded_dead": dead_unloaded,
            "no_launcher_dead": dead_no_launcher,
            "no_engine_ref": dead_no_engine,
            "tested_count": len(entries) - len(untested),
            "untested_count": len(untested),
            "by_block": dict(by_block),
            "kernels": rows,
        }
        p = pathlib.Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {p}")

    if args.strict_unused and (dead_unloaded or dead_no_launcher or dead_no_engine):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
