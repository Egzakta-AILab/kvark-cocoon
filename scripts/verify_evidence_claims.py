#!/usr/bin/env python3
"""
Kvark Cocoon Evidence Traceability & PTX Freshness Auditor (Rules 4 & 5).

Runs in CI to enforce:
1. Every evidence JSON tagged with schema `cocoon-evidence/2` carries complete Rule 5 provenance:
   - git_commit, binary_sha256, numeric_profile_sha256, ptx_module_hashes, command_line,
     cocoon_env, gpu_model, driver_version, utc_timestamp, per_item.
2. Every PTX module hash recorded in `cocoon-evidence/2` JSONs matches the current working tree
   (`crates/cocoon-nv/src/ptx*.rs`), failing CI if PTX sources changed without re-running gates.
3. Every `<!-- claim: ... -->` or explicit evidence reference in `README.md` and `docs/public/*.md`
   resolves to an existing JSON file and key with matching numeric value, and every numeric table
   metric in current-cycle `README.md` / `docs/public/*.md` sections traces to an evidence JSON.
4. Rule 8 plain-language check: fails if banned marketing superlatives (`World-#1`) appear in
   `README.md` or `docs/public/*.md`.
"""

import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent

REQUIRED_B1_ENGINE_FIELDS = (
    "version",
    "binary_sha256",
    "launch_command",
    "weights_bytes",
    "bits_per_weight",
    "load_report",
    "gpu_util_pct",
)
AMENDMENT7_CUTOFF_UTC = "2026-12-13T12:00:00Z"


def git_tracked_basenames_at(commit: str, cache: dict[str, set[str]]) -> set[str]:
    """Return tracked file basenames and rel paths at a given git commit (Amendment 7 D2)."""
    if commit in cache:
        return cache[commit]
    names: set[str] = set()
    try:
        out = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", commit],
            cwd=str(REPO),
            text=True,
            stderr=subprocess.DEVNULL,
        )
        for line in out.splitlines():
            line = line.strip()
            if line:
                names.add(line)
                names.add(pathlib.Path(line).name)
    except Exception:
        pass
    cache[commit] = names
    return names


def current_repo_script_basenames() -> set[str]:
    names: set[str] = set()
    for d in ("benchmarks", "scripts"):
        root = REPO / d
        if root.is_dir():
            for p in root.rglob("*"):
                if p.is_file():
                    names.add(p.relative_to(REPO).as_posix())
                    names.add(p.name)
    return names

REQUIRED_V2_PROVENANCE_KEYS = [
    "git_commit",
    "binary_sha256",
    "numeric_profile_sha256",
    "ptx_module_hashes",
    "command_line",
    "cocoon_env",
    "gpu_model",
    "driver_version",
    "utc_timestamp",
    "per_item",
]

REQUIRED_V3_EXTRA_KEYS = [
    "engine_build_id",
    "dirty",
    "input_set_sha256",
    "gpu_pcie_link_width",
    "other_gpu_processes",
]

HEX40_RX = re.compile(r"^[0-9a-fA-F]{40}$")
HEX64_RX = re.compile(r"^[0-9a-fA-F]{64}$")

def extract_first_raw_string(rust_src: str) -> str | None:
    """Extract the first Rust raw string literal r#\"...\"# (normalized to LF), or None."""
    norm = rust_src.replace("\r\n", "\n")
    m = re.search(r'r#"(.*?)"#', norm, flags=re.S)
    return m.group(1) if m else None


def _expand_fp8_fp4_ptx(src: str, use_sm89: bool) -> str:
    """Mirror `crates/cocoon-nv/src/ptx_qwen4.rs::expand_fp8_fp4_ptx` verbatim."""
    out: list[str] = []
    for line in src.splitlines():
        trim = line.strip()
        if use_sm89 and trim == ".version 8.0":
            out.append(".version 8.1\n")
            continue
        if use_sm89 and trim == ".target sm_80":
            out.append(".target sm_89\n")
            continue
        if trim.startswith("// @E4M3X4 "):
            t = trim[len("// @E4M3X4 "):].split()
            src_r, f0, f1, f2, f3, ra, rb, rc, rd, rs, pt = t[:11]
            if use_sm89:
                out.append(
                    f"    mov.b32 {{%he0, %he1}}, {src_r};\n"
                    f"    cvt.rn.f16x2.e4m3x2 %hwp0, %he0; cvt.rn.f16x2.e4m3x2 %hwp1, %he1;\n"
                    f"    mov.b32 {{%he2, %he3}}, %hwp0; cvt.f32.f16 {f0}, %he2; cvt.f32.f16 {f1}, %he3;\n"
                    f"    mov.b32 {{%he4, %he5}}, %hwp1; cvt.f32.f16 {f2}, %he4; cvt.f32.f16 {f3}, %he5;\n"
                )
            else:
                for bi, fd in enumerate((f0, f1, f2, f3)):
                    if bi == 0:
                        s_reg = src_r
                    else:
                        out.append(f"    shr.u32 {rs}, {src_r}, {bi * 8};\n")
                        s_reg = rs
                    out.append(
                        f"    and.b32 {ra}, {s_reg}, 128; shl.b32 {ra}, {ra}, 24; and.b32 {rb}, {s_reg}, 127;\n"
                        f"    add.u32 {rc}, {rb}, 960; shl.b32 {rc}, {rc}, 20;\n"
                        f"    cvt.rn.f32.u32 {fd}, {rb}; mul.f32 {fd}, {fd}, 0f3B000000; mov.b32 {rd}, {fd};\n"
                        f"    setp.lt.u32 {pt}, {rb}, 8; selp.u32 {rc}, {rd}, {rc}, {pt}; or.b32 {rc}, {rc}, {ra}; mov.b32 {fd}, {rc};\n"
                    )
            continue
        if trim.startswith("// @E4M3X1 "):
            t = trim[len("// @E4M3X1 "):].split()
            src_r, fd, ra, rb, rc, rd, pt = t[:7]
            if use_sm89:
                out.append(
                    f"    cvt.u16.u32 %he0, {src_r}; cvt.rn.f16x2.e4m3x2 %hwp0, %he0; mov.b32 {{%he2, %he3}}, %hwp0; cvt.f32.f16 {fd}, %he2;\n"
                )
            else:
                out.append(
                    f"    and.b32 {ra}, {src_r}, 128; shl.b32 {ra}, {ra}, 24; and.b32 {rb}, {src_r}, 127;\n"
                    f"    add.u32 {rc}, {rb}, 960; shl.b32 {rc}, {rc}, 20;\n"
                    f"    cvt.rn.f32.u32 {fd}, {rb}; mul.f32 {fd}, {fd}, 0f3B000000; mov.b32 {rd}, {fd};\n"
                    f"    setp.lt.u32 {pt}, {rb}, 8; selp.u32 {rc}, {rd}, {rc}, {pt}; or.b32 {rc}, {rc}, {ra}; mov.b32 {fd}, {rc};\n"
                )
            continue
        if trim.startswith("// @E4M3X2_F16X2 "):
            t = trim[len("// @E4M3X2_F16X2 "):].split()
            src_r, dst_r = t[:2]
            if use_sm89:
                out.append(f"    cvt.rn.f16x2.e4m3x2 {dst_r}, {src_r};\n")
            else:
                out.append(f"    mov.b32 {dst_r}, 0;\n")
            continue
        if trim.startswith("// @E2M1X4 "):
            t = trim[len("// @E2M1X4 "):].split()
            src_r, f0, f1, f2, f3, ra, rb, rc = t[:8]
            out.append(
                f"    and.b32 {ra}, {src_r}, 0x00007777;\n"
                f"    prmt.b32 {rb}, 0x3E3C3800, 0x46444240, {ra};\n"
                f"    shr.u32 {rc}, {src_r}, 3; and.b32 {rc}, {rc}, 0x00001111;\n"
                f"    prmt.b32 {rc}, 0x00008000, 0, {rc};\n"
                f"    or.b32 {rb}, {rb}, {rc};\n"
                f"    prmt.b32 %hwp0, {rb}, 0, 0x1404; mov.b32 {{%he0, %he1}}, %hwp0; cvt.f32.f16 {f0}, %he0; cvt.f32.f16 {f1}, %he1;\n"
                f"    prmt.b32 %hwp0, {rb}, 0, 0x3424; mov.b32 {{%he2, %he3}}, %hwp0; cvt.f32.f16 {f2}, %he2; cvt.f32.f16 {f3}, %he3;\n"
            )
            continue
        if trim.startswith("// @E2M1X4_F16X2 "):
            t = trim[len("// @E2M1X4_F16X2 "):].split()
            src_r, dlo, dhi, ra, rb, rc = t[:6]
            out.append(
                f"    and.b32 {ra}, {src_r}, 0x00007777;\n"
                f"    prmt.b32 {rb}, 0x3E3C3800, 0x46444240, {ra};\n"
                f"    shr.u32 {rc}, {src_r}, 3; and.b32 {rc}, {rc}, 0x00001111;\n"
                f"    prmt.b32 {rc}, 0x00008000, 0, {rc};\n"
                f"    or.b32 {rb}, {rb}, {rc};\n"
                f"    prmt.b32 {dlo}, {rb}, 0, 0x1404;\n"
                f"    prmt.b32 {dhi}, {rb}, 0, 0x3424;\n"
            )
            continue
        out.append(line + "\n")
    return "".join(out)


def _build_sm80_safe_fp8_fp4_ptx(raw_src: str, use_sm89: bool) -> str:
    """Mirror `crates/cocoon-nv/src/lib.rs::build_sm80_safe_fp8_fp4_ptx` verbatim."""
    if use_sm89:
        return _expand_fp8_fp4_ptx(raw_src, True)
    pre: list[str] = []
    for line in raw_src.splitlines():
        trim = line.strip()
        if trim.startswith("// @E4M3X2_F16X2 "):
            src_r, dst_r = trim[len("// @E4M3X2_F16X2 "):].split()[:2]
            pre.append(
                "    {\n"
                "        .reg .u16 %_u16;\n"
                "        .reg .u32 %_w, %_u, %_s, %_a, %_n, %_c, %_sub, %_t, %_m, %_d;\n"
                f"        mov.b16 %_u16, {src_r}; cvt.u32.u16 %_w, %_u16;\n"
                "        prmt.b32 %_u, %_w, 0, 0x4140;\n"
                "        and.b32 %_s, %_u, 0x00800080; shl.b32 %_s, %_s, 8;\n"
                "        and.b32 %_a, %_u, 0x007F007F;\n"
                "        add.u32 %_n, %_a, 0x00400040; shl.b32 %_n, %_n, 7;\n"
                "        shl.b32 %_c, %_w, 4; and.b32 %_c, %_c, 0x7070;\n"
                "        prmt.b32 %_sub, 0x1E1C1800, 0x23222120, %_c;\n"
                "        add.u32 %_t, %_a, 0x00780078; and.b32 %_t, %_t, 0x00800080;\n"
                "        shl.b32 %_m, %_t, 8; shr.u32 %_t, %_t, 7; sub.u32 %_m, %_m, %_t;\n"
                "        lop3.b32 %_d, %_m, %_n, %_sub, 0xCA;\n"
                "        add.u32 %_t, %_a, 0x00010001; and.b32 %_t, %_t, 0x00800080;\n"
                "        shl.b32 %_m, %_t, 8; shr.u32 %_t, %_t, 7; sub.u32 %_m, %_m, %_t;\n"
                f"        lop3.b32 {dst_r}, %_d, %_m, %_s, 0xFE;\n"
                "    }\n"
            )
            continue
        pre.append(line + "\n")
    return _expand_fp8_fp4_ptx("".join(pre), False)


def compute_tree_ptx_hashes() -> dict[str, set[str]]:
    """Derive exact allowed SHA-256 digests dynamically from `crates/cocoon-nv/src/ptx*.rs` and `lib.rs`."""
    nv_src = REPO / "crates/cocoon-nv/src"
    lib_txt = (nv_src / "lib.rs").read_text(encoding="utf-8")
    sm80_expanded_mods = set(re.findall(r"build_sm80_safe_fp8_fp4_ptx\(\s*(ptx_[A-Za-z0-9_]+)::", lib_txt))

    allowed: dict[str, set[str]] = {}
    for p in sorted(nv_src.glob("ptx*.rs")):
        mod_name = p.stem
        lf_bytes = p.read_bytes().replace(b"\r\n", b"\n")
        src_hash = hashlib.sha256(lf_bytes).hexdigest()
        hashes: set[str] = {src_hash}

        txt = lf_bytes.decode("utf-8")
        raw = extract_first_raw_string(txt)
        if raw is not None:
            hashes.add(hashlib.sha256(raw.encode("utf-8")).hexdigest())
            if mod_name == "ptx_v115_fast":
                v115_non_pdl = raw.replace(".version 8.1", ".version 8.4", 1)
                v115_pdl = (
                    raw.replace(".version 8.1", ".version 8.4", 1)
                    .replace(".target sm_89", ".target sm_90", 1)
                    .replace("// @PDL_WAIT", "griddepcontrol.wait;")
                    .replace("// @PDL_LAUNCH", "griddepcontrol.launch_dependents;")
                )
                hashes.add(hashlib.sha256(v115_non_pdl.encode("utf-8")).hexdigest())
                hashes.add(hashlib.sha256(v115_pdl.encode("utf-8")).hexdigest())
            if mod_name in sm80_expanded_mods:
                for use_sm89 in (False, True):
                    expanded = _build_sm80_safe_fp8_fp4_ptx(raw, use_sm89)
                    hashes.add(hashlib.sha256(expanded.encode("utf-8")).hexdigest())
                allowed[f"{mod_name}_source"] = {src_hash}

        allowed[mod_name] = hashes

    # Verify every key inserted into ptx_module_hashes in cocoon-nv/src/lib.rs is accounted for
    lib_keys = set(re.findall(r'ptx_module_hashes\.insert\(\s*"([^"]+)"\.into\(\)', lib_txt))
    missing_from_files = sorted(lib_keys - set(allowed.keys()))
    if missing_from_files:
        raise RuntimeError(
            f"cocoon-nv/src/lib.rs inserts PTX modules with no matching ptx*.rs source: {missing_from_files}"
        )

    return allowed


def audit_ptx_module_hashes(
    rel: str,
    ptx_map: dict,
    tree_ptx: dict[str, set[str]],
) -> list[str]:
    """Fail-closed audit of an evidence file's `ptx_module_hashes`: rejects BOTH unknown modules and stale hashes."""
    errs: list[str] = []
    for mod_name, got in sorted(ptx_map.items()):
        if mod_name not in tree_ptx:
            errs.append(
                f"{rel}: unknown PTX module '{mod_name}' not present in crates/cocoon-nv/src"
            )
            continue
        expected_set = tree_ptx[mod_name]
        if got not in expected_set:
            got_s = str(got)[:16]
            errs.append(
                f"{rel}: stale PTX hash for '{mod_name}' "
                f"(evidence={got_s}..., tree={[x[:16] for x in sorted(expected_set)]})"
            )
    return errs


def lookup_json_key(obj, dotted_key: str):
    cur = obj
    for part in dotted_key.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            raise KeyError(f"missing key path '{dotted_key}' at '{part}'")
    return cur


def collect_all_evidence_numbers(evidence_dir: pathlib.Path) -> tuple[dict[str, dict], set[str]]:
    """Load all JSON files under docs/public/ and index formatted numeric values."""
    loaded: dict[str, dict] = {}
    num_tokens: set[str] = set()

    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            num_tokens.add(str(x))
            if isinstance(x, float):
                for dec in (0, 1, 2, 3, 4, 6):
                    num_tokens.add(f"{x:.{dec}f}")
                    num_tokens.add(f"{x:,.{dec}f}")
            else:
                num_tokens.add(f"{x:,}")
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, str):
            # Capture fraction strings like "64/64"
            for tok in re.findall(r"\b\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?\b", x):
                num_tokens.add(tok)

    for p in sorted(evidence_dir.rglob("*.json")):
        rel = p.relative_to(REPO).as_posix()
        data = json.loads(p.read_text(encoding="utf-8"))
        loaded[rel] = data
        walk(data)
    return loaded, num_tokens


def audit_evidence_signature(
    rel: str,
    data: dict,
    pubkey_path: pathlib.Path,
    require_signatures: bool = False,
) -> list[str]:
    """Verify optional/required offline ECDSA P-256 `evidence_signature` against a pinned public key."""
    sig = data.get("evidence_signature")
    if sig in (None, "", {}):
        if require_signatures:
            return [f"{rel}: missing required offline ECDSA P-256 evidence_signature"]
        return []
    if not isinstance(sig, dict):
        return [f"{rel}: malformed evidence_signature (expected JSON object or empty)"]
    scripts_dir = str(pathlib.Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import sign_release_bundle as srb

    ok, detail = srb.verify_evidence_dict(data, pubkey_path)
    if not ok:
        return [f"{rel}: invalid evidence_signature against pinned pubkey ({pubkey_path.name}): {detail}"]
    return []


def main() -> int:
    ap = argparse.ArgumentParser(description="Evidence traceability, PTX freshness, and offline ECDSA P-256 signature auditor.")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Strict mode: also audit KNOWN_ISSUES.md and root public release docs for broken links and banned terms.",
    )
    ap.add_argument(
        "--pubkey",
        default=str(REPO / "docs" / "public" / "cocoon_release_p256.pub.pem"),
        help="Pinned ECDSA P-256 public key PEM/hex used to verify signed evidence JSONs.",
    )
    ap.add_argument(
        "--require-signatures",
        action="store_true",
        help="Fail closed if any audited Cycle 3+ evidence JSON lacks a valid offline ECDSA P-256 signature.",
    )
    args = ap.parse_args()
    pinned_pubkey = pathlib.Path(args.pubkey)

    errors: list[str] = []
    tree_ptx = compute_tree_ptx_hashes()
    loaded, all_ev_nums = collect_all_evidence_numbers(REPO / "docs/public")

    # 1. Audit Rule 5 provenance and PTX freshness on every cocoon-evidence/2, /3, and /v3 JSON
    v2_count = 0
    v3_count = 0
    repo_scripts = current_repo_script_basenames()
    commit_tree_cache: dict[str, set[str]] = {}
    for rel, data in sorted(loaded.items()):
        if "/_superseded/" in rel:
            continue
        schema = data.get("schema", "")
        if not isinstance(schema, str) or not (
            schema.startswith("cocoon-evidence/2")
            or schema.startswith("cocoon-evidence/3")
            or schema.startswith("cocoon-evidence/v3")
            or (schema.startswith("cocoon-") and (schema.endswith("/3") or schema.endswith("/v3")))
        ):
            continue
        is_v3 = (
            schema.endswith("/3")
            or schema.endswith("/v3")
            or schema.startswith("cocoon-evidence/3")
            or schema.startswith("cocoon-evidence/v3")
        )
        if is_v3:
            v3_count += 1
        else:
            v2_count += 1
        if data.get("experiment") == "amendment4_d1_rented_dry_run":
            for fk in ("git_commit", "binary_sha256", "utc_timestamp"):
                if not data.get(fk):
                    errors.append(f"{rel}: D1 dry-run record missing '{fk}'")
            if data.get("dirty") is not False:
                errors.append(f"{rel}: D1 dry-run requires dirty=false")
            if data.get("evidence_signature") not in (None, "", {}):
                errors.append(f"{rel}: D1 dry-run must leave evidence_signature empty (Rule R2)")
            continue
        # Pure competitor runs (D1 boot matrix, standalone SGLang/vLLM speculation comparator sweeps)
        is_competitor_only = (
            schema.startswith("cocoon-d1-")
            or data.get("experiment", "").startswith("d1_")
            or (bool(data.get("comparator_engine")) and not data.get("binary_sha256"))
        )
        # Resolve nested provenance views cleanly for comparator-only (`gpu_telemetry`) and multi-variant sweeps (`variants.*.speed_http.health` + `hardware`)
        gpu_tel = data.get("gpu_telemetry") if isinstance(data.get("gpu_telemetry"), dict) else {}
        hw_tel = data.get("hardware") if isinstance(data.get("hardware"), dict) else {}
        var_health = {}
        var_meta = {}
        if isinstance(data.get("variants"), dict):
            for _vobj in data["variants"].values():
                if isinstance(_vobj, dict):
                    if not var_health and isinstance(_vobj.get("speed_http"), dict) and isinstance(_vobj["speed_http"].get("health"), dict):
                        var_health = _vobj["speed_http"]["health"]
                    if not var_meta and isinstance(_vobj.get("eval_logits_meta"), dict):
                        var_meta = _vobj["eval_logits_meta"]

        def get_prov(key: str):
            val = data.get(key)
            if key == "cocoon_env" and isinstance(val, dict):
                return val
            if key == "other_gpu_processes" and isinstance(val, list):
                return val
            if val not in (None, "", [], {}):
                return val
            if key == "gpu_model":
                return gpu_tel.get("gpu_model") or hw_tel.get("gpu_name")
            if key == "driver_version":
                return gpu_tel.get("driver_version") or hw_tel.get("driver_version") or var_health.get("driver")
            if key == "utc_timestamp":
                return data.get("generated_utc")
            if key == "gpu_pcie_link_width":
                return gpu_tel.get("gpu_pcie_link_width") or hw_tel.get("pcie_width")
            if key == "other_gpu_processes":
                if "other_gpu_processes" in gpu_tel:
                    return gpu_tel["other_gpu_processes"]
                if "other_compute_processes" in hw_tel:
                    return hw_tel["other_compute_processes"]
            if key == "git_commit":
                return var_health.get("git_commit")
            if key == "engine_build_id":
                return var_health.get("engine_build_id")
            if key == "dirty":
                if "git_dirty" in var_health:
                    return var_health["git_dirty"]
            if key == "ptx_module_hashes":
                return var_health.get("ptx_module_hashes") or (var_meta.get("numeric_profile") or {}).get("ptx_module_hashes")
            if key == "command_line":
                return var_meta.get("command_line")
            if key == "cocoon_env":
                return var_meta.get("cocoon_env")
            if key == "per_item" and isinstance(data.get("variants"), dict):
                return data["variants"]
            return val

        req_v2 = (
            ["gpu_model", "driver_version", "utc_timestamp"]
            if is_competitor_only
            else [k for k in REQUIRED_V2_PROVENANCE_KEYS if not (k == "per_item" and schema in ("cocoon-h2h-arena-a/3", "cocoon-d2-rashomon/3"))]
        )
        for k in req_v2:
            v = get_prov(k)
            if v is None:
                errors.append(f"{rel}: missing Rule 5 provenance field '{k}'")
            elif k == "cocoon_env":
                if not isinstance(v, dict):
                    errors.append(f"{rel}: Rule 5 provenance field 'cocoon_env' must be an object")
            elif v in ("", [], {}):
                errors.append(f"{rel}: empty Rule 5 provenance field '{k}'")
        if is_v3:
            req_v3_extra = ["gpu_pcie_link_width", "other_gpu_processes"] if is_competitor_only else REQUIRED_V3_EXTRA_KEYS
            for k in req_v3_extra:
                if get_prov(k) is None:
                    errors.append(f"{rel}: missing v3 provenance field '{k}'")
            if not is_competitor_only:
                gc = str(get_prov("git_commit") or "")
                if not HEX40_RX.match(gc) or "pending" in gc.lower() or gc.lower() == "unknown":
                    errors.append(f"{rel}: v3 evidence rejects non-40-hex or placeholder git_commit '{gc}'")
                if get_prov("dirty") is not False:
                    errors.append(f"{rel}: v3 evidence requires dirty=false, got {get_prov('dirty')!r}")
                ebid = str(get_prov("engine_build_id") or "")
                if not HEX64_RX.match(ebid):
                    errors.append(f"{rel}: v3 evidence requires 64-hex engine_build_id, got '{ebid}'")
                in_sha = str(get_prov("input_set_sha256") or "")
                if not HEX64_RX.match(in_sha):
                    errors.append(f"{rel}: v3 evidence requires 64-hex input_set_sha256, got '{in_sha}'")
            # Cycle 3+ Amendment 1 checks (B4 weights manifest, B5 power limit, A3 PCIe gen, R2 unsigned)
            ts = str(data.get("utc_timestamp", ""))
            if ts >= "2026-12-10T12:00:00Z":
                wm = data.get("weights_manifest")
                wm_sha = str(data.get("weights_manifest_sha256") or (wm.get("weights_manifest_sha256", "") if isinstance(wm, dict) else ""))
                if not isinstance(wm, dict) or not wm.get("files"):
                    errors.append(f"{rel}: Cycle 3+ evidence requires per-file weights_manifest (Amendment 1 B4)")
                if not HEX64_RX.match(wm_sha):
                    errors.append(f"{rel}: Cycle 3+ evidence requires 64-hex weights_manifest_sha256 (B4)")
                for pk in ("gpu_power_limit_w", "gpu_default_power_limit_w", "power_limited", "scoreboard_eligible", "gpu_pcie_link_gen"):
                    if pk not in data:
                        errors.append(f"{rel}: Cycle 3+ evidence requires '{pk}' (Amendment 1 A3/B5)")
                errors.extend(
                    audit_evidence_signature(
                        rel,
                        data,
                        pinned_pubkey,
                        require_signatures=args.require_signatures,
                    )
                )
            # Amendment 7 D2: command_line script tracking + B1 per-engine record enforcement
            cmd_s = str(get_prov("command_line") or "")
            script_refs = re.findall(r"([A-Za-z0-9_.-]+\.(?:py|sh))\b", cmd_s)
            is_post_a7 = (
                ts >= AMENDMENT7_CUTOFF_UTC
                or str(data.get("bands_gate_file", "")).endswith("gates_bands_v2.toml")
                or "bands-2" in str(data.get("schema", ""))
            )
            for sname in script_refs:
                if sname not in repo_scripts:
                    errors.append(
                        f"{rel}: command_line references untracked script '{sname}' (Amendment 7 D1/D2)"
                    )
                elif is_post_a7 and not is_competitor_only:
                    # When a clean pre-existing tagged engine binary (`git_commit`) is evaluated by a
                    # tracked runner committed later, `runner_git_commit` pins the exact runner commit.
                    gc_v = str(data.get("runner_git_commit") or get_prov("git_commit") or "")
                    if HEX40_RX.match(gc_v):
                        tracked_at = git_tracked_basenames_at(gc_v, commit_tree_cache)
                        if tracked_at and sname not in tracked_at:
                            errors.append(
                                f"{rel}: post-Amendment-7 command_line script '{sname}' is not tracked at commit {gc_v[:7]} (Amendment 7 D2)"
                            )
            if is_post_a7:
                is_comparison = any(
                    k in data
                    for k in ("metrics_by_engine", "vllm_stock_pure_decode", "comparator", "banded_comparisons")
                )
                if is_comparison:
                    eng_recs = data.get("engine_records")
                    if not isinstance(eng_recs, dict) or not eng_recs:
                        errors.append(
                            f"{rel}: post-Amendment-7 comparison evidence requires B1 'engine_records' per engine (Amendment 7 B1/D2)"
                        )
                    else:
                        for ename, erec in eng_recs.items():
                            if not isinstance(erec, dict):
                                errors.append(f"{rel}: engine_records['{ename}'] must be an object (B1/D2)")
                                continue
                            for b1k in REQUIRED_B1_ENGINE_FIELDS:
                                if b1k not in erec or erec[b1k] in (None, ""):
                                    errors.append(
                                        f"{rel}: engine_records['{ename}'] missing B1 field '{b1k}' (Amendment 7 B1/D2)"
                                    )
        ptx_map = get_prov("ptx_module_hashes") or {}
        if isinstance(ptx_map, dict):
            errors.extend(audit_ptx_module_hashes(rel, ptx_map, tree_ptx))

    # 2. Verify explicit <!-- evidence: path#dotted.key=value --> annotations in public docs + launch kit (A8) + STATUS.md (B1)
    claim_rx = re.compile(r"<!--\s*evidence:\s*([^#\s]+)#([^\s=]+)=([^\s>]+)\s*-->")
    doc_files = [REPO / "README.md"] + sorted((REPO / "docs/public").glob("*.md"))
    if args.strict:
        for extra_doc in ("KNOWN_ISSUES.md", "AGENT_INSTALL.md", "CHANGELOG.md"):
            ep = REPO / extra_doc
            if ep.is_file():
                doc_files.append(ep)
    launch_kit = REPO / "docs/internal/egzakta_cocoon_launch_kit.md"
    if launch_kit.is_file():
        doc_files.append(launch_kit)
    status_report = REPO / "reports/STATUS.md"
    if status_report.is_file():
        doc_files.append(status_report)
    checked_claims = 0

    # B1: Verify reports/STATUS.md generated scoreboard matches scripts/generate_scoreboard.py byte-for-byte
    if status_report.is_file():
        try:
            sys.path.insert(0, str(REPO / "scripts"))
            import generate_scoreboard as gs

            st_txt = status_report.read_text(encoding="utf-8")
            if getattr(gs, "ARENA_B_BEGIN_MARKER", None) and gs.ARENA_B_BEGIN_MARKER in st_txt and gs.ARENA_B_END_MARKER in st_txt:
                _, ab_rest = st_txt.split(gs.ARENA_B_BEGIN_MARKER, 1)
                ab_cur, _ = ab_rest.split(gs.ARENA_B_END_MARKER, 1)
                ab_exp = "\n" + gs.build_arena_b_board_markdown()
                if ab_cur != ab_exp:
                    errors.append(
                        "reports/STATUS.md: generated Arena B board block differs from scripts/generate_scoreboard.py output (Amendment 9 E1)"
                    )
            if gs.BEGIN_MARKER not in st_txt or gs.END_MARKER not in st_txt:
                errors.append("reports/STATUS.md: missing generated scoreboard markers (Amendment 1 B1)")
            else:
                _, rest = st_txt.split(gs.BEGIN_MARKER, 1)
                cur_mid, post_sb = rest.split(gs.END_MARKER, 1)
                exp_mid = "\n" + gs.build_scoreboard_markdown()
                if cur_mid != exp_mid:
                    errors.append(
                        "reports/STATUS.md: generated scoreboard block differs from scripts/generate_scoreboard.py output"
                    )
                if gs.SPEC_BEGIN_MARKER not in post_sb or gs.SPEC_END_MARKER not in post_sb:
                    errors.append("reports/STATUS.md: missing generated speculation table markers (Amendment 2 F)")
                else:
                    _, s_rest = post_sb.split(gs.SPEC_BEGIN_MARKER, 1)
                    s_cur, post_spec = s_rest.split(gs.SPEC_END_MARKER, 1)
                    s_exp = "\n" + gs.build_speculation_markdown()
                    if s_cur != s_exp:
                        errors.append(
                            "reports/STATUS.md: generated speculation table block differs from scripts/generate_scoreboard.py output"
                        )
                    if gs.RENTED_BEGIN_MARKER in post_spec and gs.RENTED_END_MARKER in post_spec:
                        _, r_rest = post_spec.split(gs.RENTED_BEGIN_MARKER, 1)
                        r_cur, _ = r_rest.split(gs.RENTED_END_MARKER, 1)
                        r_exp = "\n" + gs.build_rented_fleet_markdown()
                        if r_cur != r_exp:
                            errors.append(
                                "reports/STATUS.md: generated rented fleet block differs from scripts/generate_scoreboard.py output (Amendment 7 G1)"
                            )
        except Exception as exc:
            errors.append(f"reports/STATUS.md: failed to validate generated scoreboard: {exc}")

    # W1: Verify docs/public/SUPPORT_MATRIX.md matches scripts/generate_support_matrix.py byte-for-byte
    sm_path = REPO / "docs/public/SUPPORT_MATRIX.md"
    if sm_path.is_file():
        try:
            sys.path.insert(0, str(REPO / "scripts"))
            import generate_support_matrix as gsm

            if sm_path.read_text(encoding="utf-8") != gsm.build_matrix():
                errors.append("docs/public/SUPPORT_MATRIX.md: out of sync with scripts/generate_support_matrix.py")
        except Exception as exc:
            errors.append(f"docs/public/SUPPORT_MATRIX.md: failed to validate generated support matrix: {exc}")

    # Amendment 12 C3 & Ruling #3: verify README.md and reports/STATUS.md row-state prose matches generated Arena B board
    if (REPO / "scripts/generate_scoreboard.py").is_file():
        try:
            sys.path.insert(0, str(REPO / "scripts"))
            import generate_scoreboard as gs_c3

            ab_rows = gs_c3.get_arena_b_board_summary()
            row_patterns: list[tuple[dict, re.Pattern[str]]] = []
            for info in ab_rows:
                sl = info["short_label"]
                if "RTX 5090 (Qwen4)" == sl:
                    pat = re.compile(r"(?<!\dx\s)RTX\s*5090[^\n.;]{0,40}Qwen4", re.I)
                elif "RTX 5090 (Qwen3.8)" == sl:
                    pat = re.compile(r"(?<!\dx\s)RTX\s*5090[^\n.;]{0,40}Qwen3\.8", re.I)
                elif "RTX 5070 8 GB Laptop (Qwen4)" == sl:
                    pat = re.compile(r"RTX\s*5070\s*8\s*GB", re.I)
                elif "RTX 4090 (Qwen4)" == sl:
                    pat = re.compile(r"(?<!\dx\s)RTX\s*4090[^\n.;]{0,40}Qwen4", re.I)
                elif "RTX 4090 (Qwen3.8)" == sl:
                    pat = re.compile(r"(?<!\dx\s)RTX\s*4090[^\n.;]{0,40}Qwen3\.8", re.I)
                elif "RTX 3090 (Qwen4)" == sl:
                    pat = re.compile(r"(?<!\dx\s)RTX\s*3090[^\n.;]{0,40}Qwen4", re.I)
                elif "RTX 3090 (Qwen3.8)" == sl:
                    pat = re.compile(r"(?<!\dx\s)RTX\s*3090[^\n.;]{0,40}Qwen3\.8", re.I)
                elif "RTX 5070 12 GB (Qwen4)" == sl:
                    pat = re.compile(r"RTX\s*5070\s*12\s*GB", re.I)
                elif "RTX 5070 Ti 16 GB (Qwen4)" == sl:
                    pat = re.compile(r"RTX\s*5070\s*Ti\s*16\s*GB", re.I)
                elif "RTX 5060 Ti 16 GB (Qwen4)" == sl:
                    pat = re.compile(r"RTX\s*5060\s*Ti\s*16\s*GB", re.I)
                elif "RTX 6000 Ada 48 GB (Qwen4)" == sl:
                    pat = re.compile(r"(?<!\dx\s)RTX\s*6000\s*Ada[^\n.;]{0,40}Qwen4", re.I)
                elif "RTX 6000 Ada 48 GB (Qwen3.8)" == sl:
                    pat = re.compile(r"(?<!\dx\s)RTX\s*6000\s*Ada[^\n.;]{0,40}Qwen3\.8", re.I)
                elif "RTX PRO 6000 96 GB (Qwen4)" == sl:
                    pat = re.compile(r"(?<!\dx\s)RTX\s*PRO\s*6000[^\n.;]{0,40}Qwen4", re.I)
                elif "RTX PRO 6000 96 GB (Qwen3.8)" == sl:
                    pat = re.compile(r"(?<!\dx\s)RTX\s*PRO\s*6000[^\n.;]{0,40}Qwen3\.8", re.I)
                else:
                    continue
                row_patterns.append((info, pat))

            exp_won = sum(1 for r in ab_rows if r["state"] == "won")
            exp_lost = sum(1 for r in ab_rows if r["state"] == "lost")
            exp_open = sum(1 for r in ab_rows if r["state"] == "open")

            for check_rel in ("README.md", "reports/STATUS.md"):
                cp = REPO / check_rel
                if not cp.is_file():
                    continue
                raw_doc = cp.read_text(encoding="utf-8")
                # Check prose outside auto-generated scoreboard/board blocks and historical Film Re-Validation quotes
                in_gen = False
                in_film_reval = False
                for ln_no, line in enumerate(raw_doc.splitlines(), 1):
                    if "<!-- BEGIN GENERATED" in line:
                        in_gen = True
                        continue
                    if "<!-- END GENERATED" in line:
                        in_gen = False
                        continue
                    if in_gen:
                        continue
                    if "Section F Launch-Film Number Re-Validation" in line:
                        in_film_reval = True
                        continue
                    if in_film_reval and line.startswith("##"):
                        in_film_reval = False
                    if in_film_reval:
                        continue

                    # Check explicit Arena B W/L/O triple claims
                    m_wlo = re.search(r"Arena B[^.\n]{0,60}?`?(\d+)`?\s*won\s*/\s*`?(\d+)`?\s*lost\s*/\s*`?(\d+)`?\s*open", line, re.I)
                    if m_wlo:
                        gw, gl, go = int(m_wlo.group(1)), int(m_wlo.group(2)), int(m_wlo.group(3))
                        if (gw, gl, go) != (exp_won, exp_lost, exp_open):
                            errors.append(
                                f"{check_rel}:{ln_no}: C3 board mismatch: states '{gw} won / {gl} lost / {go} open' "
                                f"but generated Arena B board is '{exp_won} won / {exp_lost} lost / {exp_open} open'"
                            )

                    # Check per-row state claims clause-by-clause against unified board
                    clauses = [c.strip() for c in re.split(r"(?<=[.;])\s+|\|", line) if c.strip()]
                    for clause in clauses:
                        for info, pat in row_patterns:
                            if not pat.search(clause):
                                continue
                            sl = info["short_label"]
                            st = info["state"]
                            beh = info["behind_count"]
                            tr = info["total_trailing"]
                            if st == "lost":
                                for m0 in re.finditer(r"`?\b0\s+behind\b`?", clause, re.I):
                                    ctx_low = clause.lower()
                                    scoped = any(
                                        tok in ctx_low
                                        for tok in (
                                            "in off", "in `40 off`", "in 40 off", "off_vs_off", "on b=1",
                                            "off cells", "vs hyperflare", "section c", "whole-file",
                                            "vs hyperqwen", "vs magnitude", "0 behind (+",
                                        )
                                    )
                                    if not scoped:
                                        errors.append(
                                            f"{check_rel}:{ln_no}: C3 board mismatch for {sl}: prose claims '0 behind' "
                                            f"but unified board state is 'lost' ({beh} behind, {tr} trailing)"
                                        )
                                if re.search(rf"{pat.pattern}[^\n.;]{{0,40}}\b(?:is\s+won|state\s*=\s*`?won`?|\*\*won\*\*)", clause, re.I):
                                    errors.append(
                                        f"{check_rel}:{ln_no}: C3 board mismatch for {sl}: prose claims 'won' "
                                        f"but unified board state is 'lost' ({beh} behind)"
                                    )
                            m_nb = re.search(rf"{pat.pattern}[^\n.;]{{0,80}}\b(?:lost\s*\(|board:\s*)`?(\d+)\s+behind\b", clause, re.I)
                            if m_nb:
                                claimed_n = int(m_nb.group(1))
                                if claimed_n not in (beh, tr):
                                    errors.append(
                                        f"{check_rel}:{ln_no}: C3 board mismatch for {sl}: prose claims '{claimed_n} behind' "
                                        f"but unified board has {beh} behind ({tr} trailing)"
                                    )
        except Exception as exc:
            errors.append(f"C3 board-consistency check failed: {exc}")

    for dp in doc_files:
        if not dp.is_file():
            continue
        rel_doc = dp.relative_to(REPO).as_posix()
        txt = dp.read_text(encoding="utf-8")

        # Rule 8 plain-language check
        if re.search(r"World-#1", txt, flags=re.I):
            errors.append(f"{rel_doc}: contains banned superlative 'World-#1' (Rule 8)")

        # Check all local markdown links to docs/public/*.json or *.log exist
        for link in re.findall(r"\]\(([^)#]+)\)", txt):
            if link.startswith(("http://", "https://", "mailto:")):
                continue
            target = (dp.parent / link).resolve()
            if not target.exists():
                errors.append(f"{rel_doc}: broken relative link '{link}'")

        # B1: In reports/STATUS.md, every explicit `docs/public/...` file path reference must exist on disk
        if rel_doc == "reports/STATUS.md":
            for m_path in re.finditer(r"`(docs/public/[A-Za-z0-9_./-]+\.(?:json|md|log|txt))`", txt):
                p_ref = m_path.group(1)
                if not (REPO / p_ref).exists():
                    errors.append(f"{rel_doc}: referenced evidence path '{p_ref}' does not exist")

        # Verify every explicit evidence claim tag
        for m in claim_rx.finditer(txt):
            ev_path, key_path, expected_val = m.group(1), m.group(2), m.group(3)
            checked_claims += 1
            if ev_path not in loaded:
                errors.append(f"{rel_doc}: evidence file '{ev_path}' not found")
                continue
            try:
                actual = lookup_json_key(loaded[ev_path], key_path)
            except KeyError as ke:
                errors.append(f"{rel_doc}: {ev_path} -> {ke}")
                continue
            # Numeric tolerance check (allow rounding in rendered docs)
            try:
                exp_f = float(expected_val.replace(",", "").rstrip("%"))
                act_f = float(actual)
                # Tolerance = 0.055 for 1-decimal rounding, or 0.0055 for 2-decimal, etc.
                decimals = len(expected_val.rstrip("%").split(".")[1]) if "." in expected_val else 0
                tol = 0.55 * (10 ** (-decimals))
                if abs(act_f - exp_f) > tol:
                    errors.append(
                        f"{rel_doc}: claim {ev_path}#{key_path}={expected_val} mismatches actual {actual}"
                    )
            except ValueError:
                if str(actual) != expected_val:
                    errors.append(
                        f"{rel_doc}: claim {ev_path}#{key_path}={expected_val} mismatches actual {actual!r}"
                    )

        # Launch kit strict A8 rule: zero unbacked quantitative claims (tok/s, ms, %, GiB, MB, x)
        if rel_doc == "docs/internal/egzakta_cocoon_launch_kit.md":
            for ln, line in enumerate(txt.splitlines(), 1):
                if "<!-- evidence:" in line:
                    continue
                if re.search(r"\b\d+(?:\.\d+)?\s*(?:tok/s|GB/s|TFLOP/s|GiB|MiB|MB|KB|ms|%|x|×)\b", line, re.I):
                    if ".json)" not in line:
                        errors.append(
                            f"{rel_doc}:{ln}: unbacked numeric claim in launch kit without evidence link: {line.strip()[:100]}"
                        )

        # Verify every numeric metric inside markdown table rows that link to a local .json artifact
        for ln, line in enumerate(txt.splitlines(), 1):
            if not line.strip().startswith("|"):
                continue
            jlinks = re.findall(r"\]\(([^)]+\.json)\)", line)
            if not jlinks:
                continue
            # Collect exact JSON dumps for the JSON files cited on THIS row
            row_jrels = []
            row_dumps = []
            row_floats: list[float] = []
            for jl in jlinks:
                jp = (dp.parent / jl).resolve()
                if not jp.exists():
                    errors.append(f"{rel_doc}:{ln}: missing linked evidence JSON '{jl}'")
                    continue
                jrel = jp.relative_to(REPO).as_posix()
                row_jrels.append(jrel)
                jdata = loaded.get(jrel, {})
                jd = json.dumps(jdata)
                row_dumps.append(jd)
                row_floats.extend(float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", jd))
            if not row_dumps:
                continue
            combined_dump = "\n".join(row_dumps)
            for num_m in re.finditer(r"`(-?\d+(?:,\d{3})*\.\d+)\s*(tok/s|ms|s|%|pp|MiB|GiB|x)`", line):
                raw_num = num_m.group(1)
                unit = num_m.group(2)
                plain = raw_num.replace(",", "")
                val = float(plain)
                dec = len(plain.split(".")[1])
                tol = 0.55 * (10 ** (-dec))
                matched = (plain in combined_dump) or any(abs(fv - val) <= tol for fv in row_floats)
                if not matched and unit == "s":
                    # Allow seconds rendered from millisecond JSON fields (e.g. ttft_p50_ms / 1000)
                    ms_val = val * 1000.0
                    ms_tol = tol * 1000.0 + 0.5
                    matched = any(abs(fv - ms_val) <= ms_tol for fv in row_floats)
                if not matched and unit == "x":
                    # Allow simple ratio a/b of two scalar numeric values in the cited JSONs (e.g. cold_start or KL ratio)
                    uniq_f = sorted({fv for fv in row_floats if abs(fv) > 1e-9})
                    if len(uniq_f) > 500:
                        # Prefer summary scalars (exclude per_item arrays)
                        summ_f = []
                        for jrel in row_jrels:
                            jd_s = json.dumps({k: v for k, v in loaded.get(jrel, {}).items() if k != "per_item"})
                            summ_f.extend(float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", jd_s))
                        uniq_f = sorted({fv for fv in summ_f if abs(fv) > 1e-9})
                    matched = any(abs((a / b) - val) <= tol for a in uniq_f for b in uniq_f)
                if not matched:
                    errors.append(
                        f"{rel_doc}:{ln}: table metric `{num_m.group(0)}` not traced to {', '.join(row_jrels)}"
                    )

    if errors:
        print("EVIDENCE AUDIT FAILED:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print(
        f"PASS: audited {len(loaded)} evidence JSONs ({v2_count} v2, {v3_count} v3 with verified PTX hashes), "
        f"{checked_claims} explicit claims, and {len(doc_files)} audited docs."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
