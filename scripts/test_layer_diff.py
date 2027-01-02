#!/usr/bin/env python3
"""Tests for PR F2: Layer-by-layer reference diff & multi-GPU-family model_conformance.py.

Verifies:
1. `scripts/layer_diff.py` pinpoints an intentionally injected error at the exact
   `(layer, operation)` even when downstream layers also diverge.
2. Tolerance thresholds are validated and recorded BEFORE measurement (`recorded_before_measurement`).
3. Clean runs within pre-declared tolerances pass with `first_divergence == null`.
4. Cocoon `--eval-dump-layers` flat naming (`embed`, `layer_N`, `final_hc`) + separate logits
   files are supported in execution order.
5. `evidence_common.derive_gpu_family` and `model_conformance.resolve_gpu_family` cover
   `sm_86`, `sm_89`, `sm_90`, `sm_120`, and `sm_121`, and record `gpu_family` in output JSON.
"""
from __future__ import annotations

import array
import json
import math
import pathlib
import shutil
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parent.parent
LAYER_DIFF = REPO / "scripts" / "layer_diff.py"
sys.path.insert(0, str(REPO / "benchmarks" / "repro"))
sys.path.insert(0, str(REPO / "scripts"))


def write_f32(path: pathlib.Path, vals: list[float]) -> None:
    arr = array.array("f", vals)
    path.write_bytes(arr.tobytes())


def write_dump(base: pathlib.Path, prompt_id: str, stages: list[tuple[str, list[float]]]) -> None:
    pdir = base / prompt_id
    pdir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, int] = {}
    for name, vals in stages:
        write_f32(pdir / f"{name}.f32", vals)
        manifest[name] = len(vals)
    (pdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def base_vec(seed: int, n: int = 32) -> list[float]:
    return [math.sin(0.17 * (i + 1) + 0.31 * seed) * 0.75 + 0.25 * math.cos(0.09 * i + seed) for i in range(n)]


def test_detects_exact_injected_layer_and_operation() -> None:
    assert LAYER_DIFF.is_file(), f"Missing layer_diff tool: {LAYER_DIFF}"
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="test_f2_diff_"))
    try:
        ref_dir = tmp / "ref"
        cc_dir = tmp / "cocoon"
        out_json = tmp / "diff_report.json"

        ref_stages: list[tuple[str, list[float]]] = [("embed", base_vec(0))]
        cc_stages: list[tuple[str, list[float]]] = [("embed", base_vec(0))]

        for l in range(10):
            for op_idx, op in enumerate(("input_norm", "attn", "post_attn_norm", "mlp")):
                name = f"layer_{l}.{op}"
                rv = base_vec(100 + l * 10 + op_idx)
                # Tiny benign BF16-level rounding noise everywhere
                cv = [v + 1e-4 * ((i % 3) - 1) for i, v in enumerate(rv)]
                if l == 7 and op == "mlp":
                    # Intentional fault injected at layer 7, operation `mlp`, index 11
                    cv[11] += 0.25
                elif l > 7:
                    # Cascading larger errors downstream (must NOT shadow layer 7 mlp!)
                    cv = [v + 0.9 for v in cv]
                ref_stages.append((name, rv))
                cc_stages.append((name, cv))

        ref_stages.append(("final_norm", base_vec(900)))
        cc_stages.append(("final_norm", [v + 1.2 for v in base_vec(900)]))
        ref_stages.append(("logits", base_vec(999, 64)))
        cc_stages.append(("logits", [v + 1.5 for v in base_vec(999, 64)]))

        write_dump(ref_dir, "p0", ref_stages)
        write_dump(cc_dir, "p0", cc_stages)

        proc = subprocess.run(
            [
                sys.executable, str(LAYER_DIFF), "compare",
                "--ref-dir", str(ref_dir),
                "--cocoon-dir", str(cc_dir),
                "--max-abs", "0.01",
                "--max-rmse", "0.005",
                "--min-cosine", "0.999",
                "--out", str(out_json),
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 1, f"Expected exit code 1 on divergence, got {proc.returncode}: {proc.stderr}"
        rep = json.loads(out_json.read_text(encoding="utf-8"))
        assert rep["status"] == "diverged", rep
        tol = rep["tolerance_spec"]
        assert tol["recorded_before_measurement"] is True, tol
        assert tol["max_abs"] == 0.01 and tol["max_rmse"] == 0.005 and tol["min_cosine"] == 0.999, tol

        fd = rep["first_divergence"]
        assert fd is not None, rep
        assert fd["prompt_id"] == "p0", fd
        assert fd["stage"] == "layer_7.mlp", fd
        assert fd["layer"] == 7, fd
        assert fd["operation"] == "mlp", fd
        assert fd["metrics"]["max_abs_index"] == 11, fd
        assert fd["metrics"]["max_abs"] >= 0.24, fd

        # Missing pre-measurement tolerance must fail closed (rc == 2)
        proc_no_tol = subprocess.run(
            [sys.executable, str(LAYER_DIFF), "compare", "--ref-dir", str(ref_dir), "--cocoon-dir", str(cc_dir)],
            capture_output=True,
            text=True,
        )
        assert proc_no_tol.returncode == 2, f"Expected rc=2 without tolerance, got {proc_no_tol.returncode}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_clean_run_and_flat_cocoon_dump_pass() -> None:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="test_f2_clean_"))
    try:
        ref_dir = tmp / "ref"
        cc_dir = tmp / "cocoon"
        out_json = tmp / "clean_report.json"

        # Flat Cocoon `--eval-dump-layers` stage names: embed, ple_delta, layer_0..layer_3, final_hc
        names = ["embed", "ple_delta", "layer_0", "layer_1", "layer_2", "layer_3", "final_hc"]
        ref_stages = [(n, base_vec(i + 10)) for i, n in enumerate(names)]
        cc_stages = [(n, [v + 5e-4 for v in vec]) for n, vec in ref_stages]
        write_dump(ref_dir, "p0", ref_stages)
        write_dump(cc_dir, "p0", cc_stages)

        ref_logits = tmp / "ref_logits.f32"
        cc_logits = tmp / "cc_logits.f32"
        lv = base_vec(77, 128)
        write_f32(ref_logits, lv)
        write_f32(cc_logits, [v + 2e-4 for v in lv])

        proc = subprocess.run(
            [
                sys.executable, str(LAYER_DIFF), "compare",
                "--ref-dir", str(ref_dir),
                "--cocoon-dir", str(cc_dir),
                "--ref-logits", str(ref_logits),
                "--cocoon-logits", str(cc_logits),
                "--tolerance-preset", "bf16",
                "--out", str(out_json),
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"Expected pass (0), got {proc.returncode}: {proc.stdout}\n{proc.stderr}"
        rep = json.loads(out_json.read_text(encoding="utf-8"))
        assert rep["status"] == "pass", rep
        assert rep["first_divergence"] is None, rep
        assert rep["stages_compared"] == len(names) + 1, rep
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_multi_gpu_family_mapping_in_conformance() -> None:
    import evidence_common as ec
    import model_conformance as mc

    assert hasattr(ec, "derive_gpu_family"), "evidence_common missing derive_gpu_family"
    assert hasattr(mc, "resolve_conformance_gpu_family"), "model_conformance missing resolve_conformance_gpu_family"

    cases = [
        ("NVIDIA GeForce RTX 3090", "8.6", "sm_86"),
        ("NVIDIA GeForce RTX 3060", "8.6", "sm_86"),
        ("NVIDIA GeForce RTX 4090", "8.9", "sm_89"),
        ("NVIDIA L40S", "8.9", "sm_89"),
        ("NVIDIA H100 80GB HBM3", "9.0", "sm_90"),
        ("NVIDIA H200", "9.0", "sm_90"),
        ("NVIDIA GeForce RTX 5090", "12.0", "sm_120"),
        ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "12.0", "sm_120"),
        ("NVIDIA GeForce RTX 5070 Laptop GPU", "12.0", "sm_120"),
        ("NVIDIA GB10", "12.1", "sm_121"),
    ]
    for model, cc, expected in cases:
        got = ec.derive_gpu_family(model, cc)
        assert got == expected, f"derive_gpu_family({model!r}, {cc!r})={got!r}, expected {expected!r}"
        resolved = mc.resolve_conformance_gpu_family({"gpu_model": model, "compute_capability": cc, "gpu_family": got}, "auto")
        assert resolved == expected, f"resolve({model})={resolved!r}, expected {expected!r}"

    # Target-arch mismatch must fail closed
    try:
        mc.resolve_conformance_gpu_family(
            {"gpu_model": "NVIDIA GeForce RTX 5090", "compute_capability": "12.0", "gpu_family": "sm_120"},
            "sm_90",
        )
        raise AssertionError("Expected ValueError on target_arch mismatch")
    except ValueError as e:
        assert "sm_90" in str(e) and "sm_120" in str(e), str(e)


def main() -> int:
    tests = [
        test_detects_exact_injected_layer_and_operation,
        test_clean_run_and_flat_cocoon_dump_pass,
        test_multi_gpu_family_mapping_in_conformance,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} F2 TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
