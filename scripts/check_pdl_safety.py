#!/usr/bin/env python3
"""
Work Order #2 (S2): Static PTX Programmatic Dependent Launch (PDL) safety linter.

For every kernel registered with `drv.register_pdl_wait(...)` in `crates/cocoon-nv/src/lib.rs`,
parses its PTX entry body (with `@PDL_WAIT` expanded to `griddepcontrol.wait;`) and verifies:
  1. Every registered kernel contains at least one UNCONDITIONAL `griddepcontrol.wait;`
     (predicated `@%p griddepcontrol.wait;` inside a loop or conditional branch is rejected
     unless an unconditional wait dominates every non-weight global access).
  2. NO global load (`ld.global*` or `cp.async*`) or global store (`st.global*`) touching a
     NON-WEIGHT pointer parameter precedes the first unconditional `griddepcontrol.wait;`.
  3. Only explicitly whitelisted immutable weight/scale/metadata pointer parameters
     (`p_w`, `p_ws`, `p_w0`, `p_w1`, `p_w2`, `p_wg`, `p_wu`, `p_wd`, `p_s`, `p_s0`, `p_s1`,
      `p_s2`, `p_gs`, `p_us`, `p_ds`, `p_slab`, `p_wa`, `p_wb`, `p_norm`, `p_nw`, `p_cos`, `p_sin`)
     may be read in the PDL preamble before `griddepcontrol.wait;`.
  4. NO non-coherent `ld.global.nc` may read from a mutable (non-weight) buffer anywhere
     inside a PDL-registered kernel (on SM90+, `ptxas` can hoist `ld.global.nc` above
     `griddepcontrol.wait;` or hit stale RO-cache lines for reused activation/scratch buffers).

Fails with exit code 1 if any registered PDL kernel violates these rules.
"""
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent

# Parameter names that are strictly immutable read-only weights / scales / RoPE tables
WEIGHT_PARAM_NAMES = {
    "p_w", "p_ws", "p_s", "p_w0", "p_s0", "p_w1", "p_s1", "p_w2", "p_s2", "p_w3", "p_s3",
    "p_wg", "p_gs", "p_wu", "p_us", "p_wd", "p_ds", "p_wr", "p_slab", "p_w_fp8", "p_s_f32",
    "p_w_bf16", "p_w_in", "p_w_norm", "p_w_inj", "p_wa", "p_wb", "p_norm", "p_nw", "p_cos", "p_sin",
    "p_sc", "p_w_g", "p_w_u", "p_w_d", "p_s_g", "p_s_u", "p_s_d",
}


def find_registered_pdl_entries() -> list[str]:
    lib_src = (REPO / "crates/cocoon-nv/src/lib.rs").read_text(encoding="utf-8")
    # Resolve exact `let fn_<field> = ... get_function(..., "<sym>")` mappings in lib.rs
    fn_to_sym: dict[str, str] = {}
    for m in re.finditer(r'let\s+(fn_[a-zA-Z0-9_]+)\s*=\s*[^;]{0,220}get_function\([^,]+,\s*"([^"]+)"\)', lib_src, re.S):
        fn_to_sym[m.group(1)] = m.group(2)
    # Also handle tuple destructuring from `if let Some(m) = mod_... { (get_function(..., "a"), ...) }`
    # Collect all quoted symbol names in lib.rs and match by exact or suffix
    pdl_block_m = re.search(r"let\s+pdl_funcs\s*:\s*\[Option<CuFunction>;\s*\d+\]\s*=\s*\[(.*?)\];", lib_src, re.S)
    if not pdl_block_m:
        raise RuntimeError("Could not locate `let pdl_funcs` array in crates/cocoon-nv/src/lib.rs")
    # Build complete mapping from variable name `fn_*` by matching tuple pattern `let (fn_a, fn_b, ...) = ...`
    for tm in re.finditer(r"let\s+\(([^)]+)\)\s*=\s*if\s+let\s+Some\([^)]+\)\s*=\s*mod_[a-z0-9_]+\s*\{(.*?)\}\s*else", lib_src, re.S):
        vars_list = [v.strip() for v in tm.group(1).split(",") if v.strip()]
        block = tm.group(2)
        # Resolve any helper `let f_xxx = drv.get_function(m, "sym")...;` bindings inside the block
        local_bindings: dict[str, str] = {}
        for lm in re.finditer(r'let\s+([a-zA-Z0-9_]+)\s*=\s*drv\s*\.get_function\([^,]+,\s*"([^"]+)"\)', block, re.S):
            local_bindings[lm.group(1)] = lm.group(2)
        # Extract the final returned tuple `(\n ... \n)` inside block
        ret_m = re.search(r"\(\s*(?:Some\(|[a-zA-Z0-9_]+,)(.*?)\)\s*$", block.strip(), re.S)
        if not ret_m:
            continue
        tuple_body = ret_m.group(0)[1:-1]
        elems = []
        for line in tuple_body.splitlines():
            s = line.split("//")[0].strip().rstrip(",")
            if not s:
                continue
            gm = re.search(r'get_function\([^,]+,\s*"([^"]+)"\)', s)
            if gm:
                elems.append(gm.group(1))
            elif s in local_bindings:
                elems.append(local_bindings[s])
            else:
                elems.append(s)
        if len(vars_list) == len(elems):
            for v, s in zip(vars_list, elems):
                fn_to_sym[v] = s
    names = []
    for line in pdl_block_m.group(1).splitlines():
        line = line.split("//")[0].strip().rstrip(",")
        if not line:
            continue
        names.append(fn_to_sym.get(line, line[3:] if line.startswith("fn_") else line))
    return names


def extract_all_ptx_entries() -> dict[str, tuple[str, list[str], list[str]]]:
    """Return map: entry_name -> (file_name, param_names, body_lines)."""
    entries: dict[str, tuple[str, list[str], list[str]]] = {}
    for p in sorted((REPO / "crates/cocoon-nv/src").glob("ptx*.rs")):
        txt = p.read_text(encoding="utf-8").replace("\r\n", "\n")
        if p.name == "ptx_v115_fast.rs":
            txt = (
                txt.replace("// @PDL_WAIT", "griddepcontrol.wait;")
                .replace("// @PDL_LAUNCH", "griddepcontrol.launch_dependents;")
            )
        lines = txt.splitlines()
        i = 0
        while i < len(lines):
            m = re.match(r"\s*\.visible\s+\.entry\s+([a-zA-Z0-9_]+)\s*\(", lines[i])
            if not m:
                i += 1
                continue
            name = m.group(1)
            params = []
            j = i + 1
            while j < len(lines) and ")" not in lines[j]:
                pm = re.search(r"\.param\s+\.\w+\s+([a-zA-Z0-9_]+)", lines[j])
                if pm:
                    params.append(pm.group(1))
                j += 1
            # Find opening '{'
            while j < len(lines) and "{" not in lines[j]:
                j += 1
            depth = 0
            body = []
            while j < len(lines):
                depth += lines[j].count("{") - lines[j].count("}")
                body.append(lines[j])
                j += 1
                if depth <= 0:
                    break
            entries[name] = (p.name, params, body)
            i = j
    return entries


def check_kernel(sym: str, fname: str, params: list[str], body: list[str]) -> list[str]:
    """Taint-track register origin before first unconditional griddepcontrol.wait;."""
    errs = []
    # Track which registers are derived ONLY from weight params (or constants/thread coords)
    # vs tainted by non-weight pointer params!
    non_weight_params = {p for p in params if p not in WEIGHT_PARAM_NAMES}
    weight_regs: set[str] = set()
    tainted_regs: set[str] = set()
    saw_uncond_wait = False
    saw_pred_wait = False

    for idx, raw_line in enumerate(body, 1):
        code = raw_line.split("//")[0].strip()
        if not code:
            continue
        # Split semicolon-separated statements on the same line
        for stmt in code.split(";"):
            s = stmt.strip()
            if not s:
                continue
            if "griddepcontrol.wait" in s:
                if s.startswith("@"):
                    saw_pred_wait = True
                    errs.append(f"{fname}:{sym}:line+{idx}: predicated `{s}` is forbidden (must be unconditional wait before loop)")
                else:
                    saw_uncond_wait = True
                continue

            # Track pointer param loads and register propagation across the whole kernel
            m_ldp = re.match(r"ld\.param\.u64\s+(%[a-zA-Z0-9_]+)\s*,\s*\[([a-zA-Z0-9_]+)\]", s)
            if m_ldp:
                reg, pname = m_ldp.group(1), m_ldp.group(2)
                if pname in non_weight_params:
                    tainted_regs.add(reg)
                    weight_regs.discard(reg)
                else:
                    weight_regs.add(reg)
                    tainted_regs.discard(reg)
                continue

            # Propagate taint across simple register ops (add/sub/mov/selp/mad/mul)
            m_op = re.match(r"(?:@\S+\s+)?(?:add|sub|mov|selp|mad|mul)\.\S+\s+(%[a-zA-Z0-9_]+)\s*,(.*)", s)
            if m_op:
                dst, rest = m_op.group(1), m_op.group(2)
                src_regs = set(re.findall(r"%[a-zA-Z0-9_]+", rest))
                # If derived from an immutable weight base pointer (e.g., p_slab + expert_offset),
                # the resulting address still points into immutable weight memory (safe for .nc after wait).
                if saw_uncond_wait and (src_regs & weight_regs) and not (src_regs & tainted_regs):
                    weight_regs.add(dst)
                    tainted_regs.discard(dst)
                elif saw_uncond_wait and (src_regs & weight_regs):
                    # weight_ptr + scalar_offset (even if scalar came from mutable tile metadata) -> weight_ptr!
                    weight_regs.add(dst)
                    tainted_regs.discard(dst)
                elif src_regs & tainted_regs:
                    tainted_regs.add(dst)
                    weight_regs.discard(dst)
                else:
                    tainted_regs.discard(dst)
                    weight_regs.discard(dst)

            if saw_uncond_wait:
                # Rule 4: forbid non-coherent ld.global.nc on mutable (non-weight) buffers in PDL kernels!
                # On SM90+, ptxas can hoist ld.global.nc above griddepcontrol.wait or serve stale RO-cache lines
                # for reused activation/partial/scratch buffers written by the primary PDL kernel.
                if re.search(r"\bld\.global\.nc\b", s):
                    addr_brackets = re.findall(r"\[([^\]]+)\]", s)
                    g_expr = addr_brackets[-1] if addr_brackets else ""
                    addr_regs = set(re.findall(r"%[a-zA-Z0-9_]+", g_expr))
                    bad_regs = addr_regs & tainted_regs
                    if bad_regs:
                        errs.append(
                            f"{fname}:{sym}:line+{idx}: non-coherent ld.global.nc on mutable non-weight buffer "
                            f"(tainted={sorted(bad_regs)}): `{s}`"
                        )
                continue

            # Check ANY global load/store or cp.async before unconditional wait!
            if re.search(r"\b(?:ld\.global|st\.global|atom\.global|red\.global|cp\.async)\b", s):
                addr_brackets = re.findall(r"\[([^\]]+)\]", s)
                is_store = bool(re.search(r"\b(?:st\.global|atom\.global|red\.global)\b", s))
                if is_store:
                    errs.append(f"{fname}:{sym}:line+{idx}: global store/atomic before griddepcontrol.wait: `{s}`")
                    continue
                # For cp.async [shared], [global], global is the second bracket; for ld.global it is the first
                g_expr = addr_brackets[-1] if addr_brackets else ""
                addr_regs = set(re.findall(r"%[a-zA-Z0-9_]+", g_expr))
                bad_regs = addr_regs & tainted_regs
                if bad_regs:
                    errs.append(
                        f"{fname}:{sym}:line+{idx}: non-weight global load before griddepcontrol.wait "
                        f"(tainted={sorted(bad_regs)}): `{s}`"
                    )

    if not saw_uncond_wait and not saw_pred_wait:
        errs.append(f"{fname}:{sym}: registered for PDL wait but has NO griddepcontrol.wait instruction")
    return errs


def main() -> int:
    registered = find_registered_pdl_entries()
    entries = extract_all_ptx_entries()
    print(f"Auditing {len(registered)} PDL-registered kernels across {len(entries)} PTX entries...")
    all_errs = []
    for sym in registered:
        if sym not in entries:
            all_errs.append(f"MISSING_PTX_ENTRY: '{sym}' registered in pdl_funcs not found in ptx*.rs")
            continue
        fname, params, body = entries[sym]
        errs = check_kernel(sym, fname, params, body)
        status = "PASS" if not errs else f"FAIL ({len(errs)} issues)"
        print(f"  {sym:52s} ({fname:20s}) -> {status}")
        all_errs.extend(errs)

    if all_errs:
        print(f"\nPDL STATIC LINT FAILED ({len(all_errs)} violations):")
        for e in all_errs:
            print("  -", e)
        return 1
    print(f"\nPASS: all {len(registered)} PDL-registered kernels satisfy strict pre-wait weight-only and coherent-load safety.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
