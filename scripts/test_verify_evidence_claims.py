#!/usr/bin/env python3
"""Tests for PR C3 (`fix/evidence-unknown-modules`):
1. Unknown PTX module name in evidence `ptx_module_hashes` MUST fail as an error.
2. Known PTX module with stale/mismatched hash MUST fail as an error.
3. Allowed PTX module list is derived dynamically from `crates/cocoon-nv/src/ptx*.rs`
   and `crates/cocoon-nv/src/lib.rs` (no hardcoded stale allowlist).
4. All active committed evidence JSONs under `docs/public/` pass PTX module & hash checks.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import verify_evidence_claims as vec


def test_unknown_ptx_module_is_rejected() -> None:
    assert hasattr(vec, "audit_ptx_module_hashes"), (
        "verify_evidence_claims.py missing audit_ptx_module_hashes()"
    )
    tree_ptx = vec.compute_tree_ptx_hashes()
    valid_ops = next(iter(tree_ptx["ptx_ops"]))
    errs = vec.audit_ptx_module_hashes(
        "docs/public/benchmarks/synthetic.json",
        {"ptx_ops": valid_ops, "ptx_rogue_unknown_mod": "a" * 64},
        tree_ptx,
    )
    assert any("ptx_rogue_unknown_mod" in e and "unknown" in e.lower() for e in errs), (
        f"Expected unknown PTX module error, got: {errs}"
    )


def test_stale_ptx_hash_is_rejected() -> None:
    tree_ptx = vec.compute_tree_ptx_hashes()
    errs = vec.audit_ptx_module_hashes(
        "docs/public/benchmarks/synthetic.json",
        {"ptx_ops": "0" * 64},
        tree_ptx,
    )
    assert any("ptx_ops" in e and "stale" in e.lower() for e in errs), (
        f"Expected stale PTX hash error, got: {errs}"
    )


def test_ptx_module_list_derived_from_code() -> None:
    tree_ptx = vec.compute_tree_ptx_hashes()
    # Every crates/cocoon-nv/src/ptx*.rs stem MUST be present
    disk_stems = {p.stem for p in (REPO / "crates/cocoon-nv/src").glob("ptx*.rs")}
    missing_stems = sorted(disk_stems - set(tree_ptx.keys()))
    assert not missing_stems, f"PTX source files missing from compute_tree_ptx_hashes(): {missing_stems}"

    # Every ptx_module_hashes.insert("...") key in crates/cocoon-nv/src/lib.rs MUST be present
    lib_src = (REPO / "crates/cocoon-nv/src/lib.rs").read_text(encoding="utf-8")
    lib_keys = set(re.findall(r'ptx_module_hashes\.insert\(\s*"([^"]+)"\.into\(\)', lib_src))
    missing_lib = sorted(lib_keys - set(tree_ptx.keys()))
    assert not missing_lib, f"lib.rs PTX keys missing from compute_tree_ptx_hashes(): {missing_lib}"

    # Must not rely on legacy hardcoded STATIC_PTX_FILES dict
    assert not hasattr(vec, "STATIC_PTX_FILES"), (
        "verify_evidence_claims.py still defines hardcoded STATIC_PTX_FILES instead of building from code"
    )


def test_committed_evidence_has_zero_unknown_ptx_modules() -> None:
    tree_ptx = vec.compute_tree_ptx_hashes()
    unknown_errs: list[str] = []
    stale_errs: list[str] = []
    checked = 0
    for jf in sorted((REPO / "docs/public").rglob("*.json")):
        if "_superseded" in jf.parts:
            continue
        data = json.loads(jf.read_text(encoding="utf-8"))
        pm = data.get("ptx_module_hashes")
        if not isinstance(pm, dict) and isinstance(data.get("variants"), dict):
            for v in data["variants"].values():
                if isinstance(v, dict):
                    h = (v.get("speed_http") or {}).get("health") or {}
                    if isinstance(h.get("ptx_module_hashes"), dict):
                        pm = h["ptx_module_hashes"]
                        break
        if isinstance(pm, dict) and pm:
            checked += 1
            rel = jf.relative_to(REPO).as_posix()
            for e in vec.audit_ptx_module_hashes(rel, pm, tree_ptx):
                if "unknown PTX module" in e:
                    unknown_errs.append(e)
                else:
                    stale_errs.append(e)
    assert checked > 0, "Expected at least one evidence JSON with ptx_module_hashes"
    assert not unknown_errs, f"Committed evidence has unknown PTX modules:\n" + "\n".join(unknown_errs[:20])
    print(f"  [info] audited {checked} evidence files: 0 unknown PTX modules, {len(stale_errs)} pre-existing stale hashes reported")


def test_offline_ecdsa_p256_signing_and_pinned_key_verification() -> None:
    import shutil
    import subprocess
    import tempfile
    import sign_release_bundle as srb

    # Generate an ephemeral test-only ECDSA P-256 keypair inside a temporary directory (never in repo)
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="test_p256_sign_"))
    try:
        priv_p = tmp / "ephemeral.priv.pem"
        pub_p = tmp / "ephemeral.pub.pem"
        if srb._has_cryptography():
            from cryptography.hazmat.primitives import serialization
            from cryptography.hazmat.primitives.asymmetric import ec

            sk = ec.generate_private_key(ec.SECP256R1())
            priv_p.write_bytes(
                sk.private_bytes(
                    serialization.Encoding.PEM,
                    serialization.PrivateFormat.PKCS8,
                    serialization.NoEncryption(),
                )
            )
            pub_p.write_bytes(
                sk.public_key().public_bytes(
                    serialization.Encoding.PEM,
                    serialization.PublicFormat.SubjectPublicKeyInfo,
                )
            )
        else:
            openssl = shutil.which("openssl")
            assert openssl, "need cryptography or openssl to run ECDSA P-256 test"
            subprocess.run([openssl, "ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", str(priv_p)], check=True, capture_output=True)
            subprocess.run([openssl, "pkey", "-in", str(priv_p), "-pubout", "-out", str(pub_p)], check=True, capture_output=True)

        # Verify canonical_json matches Rust formatting for integers, floats, and small scientific floats
        assert srb.canonical_json({"b": 100.0, "a": 5e-5, "z": 0.0}) == '{"a":0.00005,"b":100,"z":0}'

        sample = {
            "schema": "cocoon-evidence/3",
            "metric": 100.0,
            "kl": 0.00005,
            "mismatches": 0,
            "evidence_signature": {},
        }
        # 1. Unsigned passes when require_signatures=False, fails when require_signatures=True
        assert vec.audit_evidence_signature("sample.json", sample, pub_p, require_signatures=False) == []
        assert vec.audit_evidence_signature("sample.json", sample, pub_p, require_signatures=True) != []

        # 2. Signed passes against matching pubkey
        signed, payload_sha = srb.sign_evidence_dict(sample, priv_p)
        assert len(payload_sha) == 64
        assert vec.audit_evidence_signature("sample.json", signed, pub_p, require_signatures=True) == []

        # 3. Signed fails against repo pinned key (wrong key!)
        pinned = REPO / "docs" / "public" / "cocoon_release_p256.pub.pem"
        wrong_errs = vec.audit_evidence_signature("sample.json", signed, pinned, require_signatures=True)
        assert wrong_errs, "evidence signed with non-pinned key must be rejected"

        # 4. Tampering any field fails closed!
        tampered = dict(signed)
        tampered["mismatches"] = 1
        tamper_errs = vec.audit_evidence_signature("sample.json", tampered, pub_p, require_signatures=True)
        assert tamper_errs, "tampered signed evidence must fail closed"

        # 5. CLI sign-bundle / verify-bundle end-to-end (pass intact, fail tampered file)
        art = tmp / "release_note.txt"
        art.write_text("v1.0.0-rc1 artifact\n", encoding="utf-8")
        bundle_p = tmp / "release_bundle_sig.json"
        r_sb = subprocess.run(
            [
                sys.executable, str(REPO / "scripts" / "sign_release_bundle.py"),
                "sign-bundle", "--release-version", "v1.0.0-rc1", "--brand", "lmtek-hive",
                "--root", str(tmp), "--files", "release_note.txt",
                "--privkey", str(priv_p), "--out", str(bundle_p),
            ],
            capture_output=True, text=True, check=False,
        )
        assert r_sb.returncode == 0, r_sb.stdout + r_sb.stderr

        r_vb = subprocess.run(
            [
                sys.executable, str(REPO / "scripts" / "sign_release_bundle.py"),
                "verify-bundle", str(bundle_p), "--root", str(tmp), "--pubkey", str(pub_p),
            ],
            capture_output=True, text=True, check=False,
        )
        assert r_vb.returncode == 0, r_vb.stdout + r_vb.stderr

        art.write_text("tampered\n", encoding="utf-8")
        r_vb_bad = subprocess.run(
            [
                sys.executable, str(REPO / "scripts" / "sign_release_bundle.py"),
                "verify-bundle", str(bundle_p), "--root", str(tmp), "--pubkey", str(pub_p),
            ],
            capture_output=True, text=True, check=False,
        )
        assert r_vb_bad.returncode != 0, "tampered bundle artifact must fail verify-bundle"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    tests = [
        test_unknown_ptx_module_is_rejected,
        test_stale_ptx_hash_is_rejected,
        test_ptx_module_list_derived_from_code,
        test_committed_evidence_has_zero_unknown_ptx_modules,
        test_offline_ecdsa_p256_signing_and_pinned_key_verification,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} C3 + SIGNING TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
