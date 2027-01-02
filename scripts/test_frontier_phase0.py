#!/usr/bin/env python3
"""Unit tests for Phase 0 Freeze Gate (`verify_frozen_hashes.py`) and Frontier Ledger (`analyze_frontier_moat.py`)."""
from __future__ import annotations

import math
import pathlib
import random
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

import analyze_frontier_moat as afm
import verify_frozen_hashes as vfh


def test_frozen_baseline_intact() -> None:
    ok, errs, total = vfh.verify_manifest(REPO, vfh.DEFAULT_MANIFEST)
    assert ok, f"Frozen baseline verification failed: {errs}"
    assert total >= 100, f"Expected >= 100 frozen PTX+Lean files, got {total}"


def test_frozen_gate_detects_mutation_and_deletion() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        (root / "crates" / "cocoon-nv" / "src").mkdir(parents=True)
        (root / "proofs").mkdir(parents=True)
        ptx = root / "crates" / "cocoon-nv" / "src" / "ptx_dummy.rs"
        lean = root / "proofs" / "dummy.lean"
        ptx.write_text("pub const PTX: &str = \"// ok\\n\";\n", encoding="utf-8")
        lean.write_text("theorem ok : 1 + 1 = 2 := rfl\n", encoding="utf-8")

        manifest = root / "frozen.json"
        import json
        files = vfh.collect_baseline_files(root)
        manifest.write_text(json.dumps({"files": files}), encoding="utf-8")

        ok, errs, cnt = vfh.verify_manifest(root, manifest)
        assert ok and not errs and cnt == 2

        # Mutation must fail closed
        ptx.write_text("pub const PTX: &str = \"// mutated\\n\";\n", encoding="utf-8")
        ok2, errs2, _ = vfh.verify_manifest(root, manifest)
        assert not ok2 and any("MUTATED" in e for e in errs2), f"Expected MUTATED, got {errs2}"

        # Deletion must fail closed
        lean.unlink()
        ok3, errs3, _ = vfh.verify_manifest(root, manifest)
        assert not ok3 and any("MISSING" in e for e in errs3), f"Expected MISSING, got {errs3}"


def test_fwht_128_orthogonality_and_outlier_sqnr() -> None:
    # Verify H_128 is an exact involution (H * H = I) and preserves L2 norm
    rng = random.Random(1234)
    v = [rng.gauss(0.0, 1.0) for _ in range(128)]
    v[0] = 25.0  # heavy outlier simulating Ergo down_proj kurtosis > 16
    w = afm.fwht_128(v)
    v_back = afm.fwht_128(w)
    max_err = max(abs(a - b) for a, b in zip(v, v_back))
    assert max_err < 1e-11, f"FWHT-128 not involutive: max_err={max_err}"

    l2_in = math.sqrt(sum(x * x for x in v))
    l2_out = math.sqrt(sum(x * x for x in w))
    assert abs(l2_in - l2_out) < 1e-10

    # H_128 must beat unrotated scalar quantization significantly on heavy-outlier blocks
    blocks = []
    for _ in range(32):
        b = [rng.gauss(0.0, 0.25) for _ in range(128)]
        b[rng.randrange(128)] = 8.0
        blocks.append(b)
    rot_blocks = [afm.fwht_128(b) for b in blocks]
    sqnr_raw = afm.block_sqnr_db(blocks, 2.50)
    sqnr_rot = afm.block_sqnr_db(rot_blocks, 2.50)
    assert sqnr_rot > sqnr_raw + 3.0, f"Expected H128 gain > 3 dB, got raw={sqnr_raw} vs rot={sqnr_rot}"


def test_frontier_ecc_ledger_invariants() -> None:
    ledger = afm.compute_exact_frontier_ledger()
    m = ledger["models"]
    assert m["nemotron_35_lightning_30b_nvfp4"]["fits_1x_pro6000"] is True
    assert m["amazon_ergo_1_1t_mxfp4"]["fits_8x_pro6000_2xtp4_ep8"] is True
    assert m["amazon_ergo_1_1t_mxfp4"]["fits_8x_h200_tp8_ep8"] is True
    assert m["glm_54_fp8_b128_78layers"]["fits_8x_h200_lossless"] is True
    assert m["glm_54_fp8_b128_78layers"]["fits_8x_pro6000_t1_6stream"] is True
    assert m["kimi_k31_pro_2_8t"]["fits_8x_h200_t2_2_50bpw"] is True
    assert m["kimi_k31_pro_2_8t"]["fits_8x_h200_t2_2_67bpw"] is True
    assert ledger["empirical_kill_gates"]["A_glm54_tca_tbe_threshold_0_78x"]["status"] == "KILLED"


def main() -> int:
    tests = [
        test_frozen_baseline_intact,
        test_frozen_gate_detects_mutation_and_deletion,
        test_fwht_128_orthogonality_and_outlier_sqnr,
        test_frontier_ecc_ledger_invariants,
    ]
    for fn in tests:
        fn()
        print(f"  PASS  {fn.__name__}")
    print(f"[PHASE0-TEST PASS] {len(tests)}/{len(tests)} Phase 0 tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
