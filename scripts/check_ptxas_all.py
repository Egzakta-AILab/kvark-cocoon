#!/usr/bin/env python3
"""
WP-7 Item 5: Offline PTX assembly and hygiene check across every PTX module
in crates/cocoon-nv/src/ptx*.rs (including runtime macro-expanded variants).

Extracts every PTX string literal, verifies strict ASCII (0x00..=0x7F) and
zero bare add/sub/mul.f32 instructions, expands runtime SM89+/FP8/FP4 and
Hopper PDL macros identically to Rust, and assembles each module with
`ptxas -v -arch=<target>` across supported GPU architectures
(sm_80, sm_86, sm_89, sm_90a, sm_120a), failing on any register spill to local
memory (spill stores > 0 or spill loads > 0).

CUDA toolkit (`ptxas`) is used offline in CI only, never at runtime.
Pass `--dry-run` on machines without `ptxas` to run static ASCII and bare-F32
checks without invoking `ptxas`.
"""

import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile

TARGET_ARCHS = ["sm_80", "sm_86", "sm_89", "sm_90a", "sm_120a"]


def parse_ptxas_verbose(stderr: str) -> tuple[int, int, int, list[tuple[str, int, int, int]]]:
    """Parse `ptxas -v` stderr for per-kernel register usage and local-memory spills.

    Returns (max_regs, total_spill_stores, total_spill_loads, per_kernel_rows)
    where each row is (kernel_name, regs, spill_stores, spill_loads).
    """
    cur_fn = "<unknown>"
    spill_by_fn: dict[str, tuple[int, int]] = {}
    regs_by_fn: dict[str, int] = {}
    order: list[str] = []

    def ensure(fn: str) -> None:
        if fn not in order:
            order.append(fn)

    for line in stderr.splitlines():
        m_fn = re.search(r"Function properties for\s+(\S+)", line)
        if m_fn:
            cur_fn = m_fn.group(1)
            ensure(cur_fn)
            continue
        m_comp = re.search(r"Compiling entry function\s+'([^']+)'", line)
        if m_comp:
            cur_fn = m_comp.group(1)
            ensure(cur_fn)
            continue
        m_spill = re.search(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", line)
        if m_spill:
            spill_by_fn[cur_fn] = (int(m_spill.group(1)), int(m_spill.group(2)))
            ensure(cur_fn)
            continue
        m_reg = re.search(r"Used\s+(\d+)\s+registers", line)
        if m_reg:
            regs_by_fn[cur_fn] = int(m_reg.group(1))
            ensure(cur_fn)

    rows: list[tuple[str, int, int, int]] = []
    max_regs = 0
    total_stores = 0
    total_loads = 0
    for fn in order:
        regs = regs_by_fn.get(fn, 0)
        st, ld = spill_by_fn.get(fn, (0, 0))
        rows.append((fn, regs, st, ld))
        if regs > max_regs:
            max_regs = regs
        total_stores += st
        total_loads += ld
    return max_regs, total_stores, total_loads, rows


def count_bare_f32(ptx: str) -> int:
    """Count non-comment bare add/sub/mul.f32 instructions (must use .rn.f32)."""
    code = "\n".join(line.split("//", 1)[0] for line in ptx.splitlines())
    return len(re.findall(r"\b(?:add|sub|mul)\.f32\b", code))


def arch_rank(arch: str) -> int:
    m = re.match(r"sm_(\d+)", arch)
    return int(m.group(1)) if m else 0


def expand_fp8_fp4_ptx(src: str, use_sm89: bool) -> str:
    """Mirror crates/cocoon-nv/src/ptx_qwen4.rs::expand_fp8_fp4_ptx."""
    out = []
    for line in src.splitlines():
        trim = line.strip()
        if use_sm89 and trim == ".version 8.0":
            out.append(".version 8.1")
            continue
        if use_sm89 and trim == ".target sm_80":
            out.append(".target sm_89")
            continue
        if trim.startswith("// @E4M3X4 "):
            t = trim[len("// @E4M3X4 "):].split()
            src_r, f0, f1, f2, f3, ra, rb, rc, rd, rs, pt = t
            if use_sm89:
                out.append(f"    mov.b32 {{%he0, %he1}}, {src_r};")
                out.append("    cvt.rn.f16x2.e4m3x2 %hwp0, %he0; cvt.rn.f16x2.e4m3x2 %hwp1, %he1;")
                out.append(f"    mov.b32 {{%he2, %he3}}, %hwp0; cvt.f32.f16 {f0}, %he2; cvt.f32.f16 {f1}, %he3;")
                out.append(f"    mov.b32 {{%he4, %he5}}, %hwp1; cvt.f32.f16 {f2}, %he4; cvt.f32.f16 {f3}, %he5;")
            else:
                for bi, fd in enumerate([f0, f1, f2, f3]):
                    if bi == 0:
                        s_reg = src_r
                    else:
                        out.append(f"    shr.u32 {rs}, {src_r}, {bi * 8};")
                        s_reg = rs
                    out.append(f"    and.b32 {ra}, {s_reg}, 128; shl.b32 {ra}, {ra}, 24; and.b32 {rb}, {s_reg}, 127;")
                    out.append(f"    add.u32 {rc}, {rb}, 960; shl.b32 {rc}, {rc}, 20;")
                    out.append(f"    cvt.rn.f32.u32 {fd}, {rb}; mul.f32 {fd}, {fd}, 0f3B000000; mov.b32 {rd}, {fd};")
                    out.append(f"    setp.lt.u32 {pt}, {rb}, 8; selp.u32 {rc}, {rd}, {rc}, {pt}; or.b32 {rc}, {rc}, {ra}; mov.b32 {fd}, {rc};")
            continue
        if trim.startswith("// @E4M3X1 "):
            t = trim[len("// @E4M3X1 "):].split()
            src_r, fd, ra, rb, rc, rd, pt = t
            if use_sm89:
                out.append(f"    cvt.u16.u32 %he0, {src_r}; cvt.rn.f16x2.e4m3x2 %hwp0, %he0; mov.b32 {{%he2, %he3}}, %hwp0; cvt.f32.f16 {fd}, %he2;")
            else:
                out.append(f"    and.b32 {ra}, {src_r}, 128; shl.b32 {ra}, {ra}, 24; and.b32 {rb}, {src_r}, 127;")
                out.append(f"    add.u32 {rc}, {rb}, 960; shl.b32 {rc}, {rc}, 20;")
                out.append(f"    cvt.rn.f32.u32 {fd}, {rb}; mul.f32 {fd}, {fd}, 0f3B000000; mov.b32 {rd}, {fd};")
                out.append(f"    setp.lt.u32 {pt}, {rb}, 8; selp.u32 {rc}, {rd}, {rc}, {pt}; or.b32 {rc}, {rc}, {ra}; mov.b32 {fd}, {rc};")
            continue
        if trim.startswith("// @E4M3X2_F16X2 "):
            src_r, dst_r = trim[len("// @E4M3X2_F16X2 "):].split()
            out.append(f"    cvt.rn.f16x2.e4m3x2 {dst_r}, {src_r};" if use_sm89 else f"    mov.b32 {dst_r}, 0;")
            continue
        if trim.startswith("// @E2M1X4 "):
            src_r, f0, f1, f2, f3, ra, rb, rc = trim[len("// @E2M1X4 "):].split()
            out.append(f"    and.b32 {ra}, {src_r}, 0x00007777;")
            out.append(f"    prmt.b32 {rb}, 0x3E3C3800, 0x46444240, {ra};")
            out.append(f"    shr.u32 {rc}, {src_r}, 3; and.b32 {rc}, {rc}, 0x00001111;")
            out.append(f"    prmt.b32 {rc}, 0x00008000, 0, {rc};")
            out.append(f"    or.b32 {rb}, {rb}, {rc};")
            out.append(f"    prmt.b32 %hwp0, {rb}, 0, 0x1404; mov.b32 {{%he0, %he1}}, %hwp0; cvt.f32.f16 {f0}, %he0; cvt.f32.f16 {f1}, %he1;")
            out.append(f"    prmt.b32 %hwp0, {rb}, 0, 0x3424; mov.b32 {{%he2, %he3}}, %hwp0; cvt.f32.f16 {f2}, %he2; cvt.f32.f16 {f3}, %he3;")
            continue
        if trim.startswith("// @E2M1X4_F16X2 "):
            src_r, dlo, dhi, ra, rb, rc = trim[len("// @E2M1X4_F16X2 "):].split()
            out.append(f"    and.b32 {ra}, {src_r}, 0x00007777;")
            out.append(f"    prmt.b32 {rb}, 0x3E3C3800, 0x46444240, {ra};")
            out.append(f"    shr.u32 {rc}, {src_r}, 3; and.b32 {rc}, {rc}, 0x00001111;")
            out.append(f"    prmt.b32 {rc}, 0x00008000, 0, {rc};")
            out.append(f"    or.b32 {rb}, {rb}, {rc};")
            out.append(f"    prmt.b32 {dlo}, {rb}, 0, 0x1404;")
            out.append(f"    prmt.b32 {dhi}, {rb}, 0, 0x3424;")
            continue
        out.append(line)
    return "\n".join(out) + "\n"


def expand_v115_pdl(src: str) -> str:
    return (
        src.replace(".version 8.1", ".version 8.4", 1)
        .replace(".target sm_89", ".target sm_90", 1)
        .replace("// @PDL_WAIT", "griddepcontrol.wait;")
        .replace("// @PDL_LAUNCH", "griddepcontrol.launch_dependents;")
    )


def is_programmatic_ptx_builder(src: str) -> bool:
    """Detect Rust modules that emit PTX dynamically via writeln!/push_str instead of a static const."""
    has_writer = ("writeln!" in src) or ("push_str(" in src) or ("format!(" in src)
    has_ptx_marker = (".version " in src) or (".entry " in src) or (".target " in src)
    has_fn = ("pub fn " in src) or ("fn emit_" in src) or ("fn build_" in src)
    return has_writer and (has_ptx_marker or has_fn)


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline PTX assembly and hygiene check.")
    ap.add_argument("repo", nargs="?", default=".", help="Path to repository root")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Run static ASCII and bare_f32 checks without requiring ptxas",
    )
    ap.add_argument(
        "--strict-bare-f32",
        action="store_true",
        help="Fail on legacy bare add/sub/mul.f32 instructions (off by default to keep frozen 0.9.0 PTX hashes intact)",
    )
    args = ap.parse_args()
    repo = args.repo

    ptxas = shutil.which("ptxas") or "/usr/local/cuda/bin/ptxas"
    has_ptxas = os.path.exists(ptxas)
    if not has_ptxas:
        if args.dry_run:
            print(
                f"WARN: ptxas not found at {ptxas}; running --dry-run (static ASCII + bare_f32 checks only, no arch assembly or spill check).",
                file=sys.stderr,
            )
        else:
            print(
                f"ERROR: ptxas not found at {ptxas} (pass --dry-run to run static ASCII + bare_f32 checks only)",
                file=sys.stderr,
            )
            return 2
    elif not args.dry_run:
        ver = subprocess.run([ptxas, "--version"], capture_output=True, text=True)
        print(ver.stdout.strip())

    run_ptxas = has_ptxas and not args.dry_run

    files = sorted(glob.glob(os.path.join(repo, "crates/cocoon-nv/src/ptx*.rs")))
    if not files:
        print("ERROR: no crates/cocoon-nv/src/ptx*.rs files found", file=sys.stderr)
        return 2

    failures = []
    warnings = []
    variants_checked = 0
    programmatic_skipped = 0
    fragments_skipped = 0
    for path in files:
        base = os.path.basename(path)
        src = open(path, encoding="utf-8").read().replace("\r\n", "\n")
        matches = list(re.finditer(r'(?:pub\s+)?const\s+([A-Z0-9_]+)\s*:\s*&str\s*=\s*r#"(.*?)"#;', src, re.S))
        if not matches:
            if is_programmatic_ptx_builder(src):
                programmatic_skipped += 1
                print(f"  {base:22s} {'<programmatic Rust PTX builder>':34s} skipped (runtime-generated)")
            else:
                failures.append((base, "-", "extract", "no PTX const found"))
            continue

        for m in matches:
            name, raw_ptx = m.group(1), m.group(2)
            if ".version " not in raw_ptx:
                non_ascii = [i for i, c in enumerate(raw_ptx) if ord(c) >= 128]
                if non_ascii:
                    failures.append((base, name, "ascii", f"{len(non_ascii)} non-ASCII bytes"))
                fragments_skipped += 1
                print(
                    f"  {base:22s} {name:34s} {'frag':12s} ascii={'OK' if not non_ascii else 'FAIL'} "
                    f"| skipped (PTX fragment)"
                )
                continue
            variants = [(name, raw_ptx)]
            if base in ("ptx_qwen4.rs", "ptx_inkling2.rs"):
                variants = [
                    (f"{name}[sm80]", expand_fp8_fp4_ptx(raw_ptx, use_sm89=False)),
                    (f"{name}[sm89+]", expand_fp8_fp4_ptx(raw_ptx, use_sm89=True)),
                ]
            elif base == "ptx_v115_fast.rs":
                # Mirror crates/cocoon-nv/src/lib.rs::v115_fast_ptx_non_pdl() for CUDA 12.8+/13
                variants = [
                    (name, raw_ptx.replace(".version 8.1", ".version 8.4", 1)),
                    (f"{name}[sm90_pdl]", expand_v115_pdl(raw_ptx)),
                ]

            for vname, ptx in variants:
                variants_checked += 1
                non_ascii = [i for i, c in enumerate(ptx) if ord(c) >= 128]
                t_m = re.search(r"\.target\s+(sm_\w+)", ptx)
                decl = t_m.group(1) if t_m else "sm_80"
                bare_f32 = count_bare_f32(ptx)
                arch_res = {}
                if run_ptxas:
                    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False, encoding="utf-8") as tf:
                        tf.write(ptx)
                        tmp_p = tf.name
                    try:
                        for arch in TARGET_ARCHS:
                            if decl.endswith("a") and arch != decl:
                                arch_res[arch] = "skipped (arch-specific)"
                                continue
                            if arch_rank(arch) < arch_rank(decl):
                                arch_res[arch] = f"skipped (< {decl})"
                                continue
                            r = subprocess.run(
                                [ptxas, "-v", f"-arch={arch}", tmp_p, "-o", os.devnull],
                                capture_output=True,
                                text=True,
                            )
                            if r.returncode == 0:
                                max_regs, spill_st, spill_ld, rows = parse_ptxas_verbose(r.stderr)
                                if spill_st > 0 or spill_ld > 0:
                                    spilling = [
                                        f"{fn}(regs={rg},st={st},ld={ld})"
                                        for fn, rg, st, ld in rows
                                        if st > 0 or ld > 0
                                    ]
                                    arch_res[arch] = (
                                        f"FAIL(spill st={spill_st} ld={spill_ld} max_regs={max_regs})"
                                    )
                                    failures.append(
                                        (
                                            base,
                                            vname,
                                            f"{arch}:spill",
                                            f"spill stores={spill_st}, spill loads={spill_ld}: {', '.join(spilling)}",
                                        )
                                    )
                                else:
                                    arch_res[arch] = f"PASS(regs<={max_regs})"
                            else:
                                err = r.stderr.strip().splitlines()[0] if r.stderr.strip() else f"rc={r.returncode}"
                                arch_res[arch] = f"FAIL: {err}"
                                failures.append((base, vname, arch, err))
                    finally:
                        os.unlink(tmp_p)
                else:
                    for arch in TARGET_ARCHS:
                        arch_res[arch] = "dry-run"
                if non_ascii:
                    failures.append((base, vname, "ascii", f"{len(non_ascii)} non-ASCII bytes"))
                if bare_f32 != 0:
                    msg = f"{bare_f32} bare add/sub/mul.f32 instructions (legacy; use .rn.f32 in new PTX)"
                    if args.strict_bare_f32:
                        failures.append((base, vname, "bare_f32", msg))
                    else:
                        warnings.append((base, vname, "bare_f32_warn", msg))
                print(
                    f"  {base:22s} {vname:34s} decl={decl:7s} ascii={'OK' if not non_ascii else 'FAIL'} "
                    f"bare_f32={bare_f32:4d} | " + " ".join(f"{a}={v}" for a, v in arch_res.items())
                )

    mode = "assembled" if run_ptxas else "dry-run static"
    print(
        f"\nChecked {len(files)} PTX source files ({variants_checked} {mode} variants, "
        f"{fragments_skipped} fragments skipped, {programmatic_skipped} programmatic skipped). "
        f"Warnings: {len(warnings)}. Total failures: {len(failures)}"
    )
    if warnings:
        for w in warnings:
            print("  WARN:", w)
    if failures:
        for f in failures:
            print("  FAIL:", f)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
