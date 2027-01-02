#!/usr/bin/env python3
"""Offline ECDSA P-256 release signing and pinned-key verification utility.

Wire-compatible with `hive-verify` (`crates/cocoon-verify`):
  - Canonical JSON matches `cocoon_format::crypto::canonical_json` byte-for-byte
    (sorted object keys, compact separators, Rust-compatible integer/float formatting).
  - Payload digest: `sha256_hex("cocoon-evidence-sig/1|" + canonical_json(doc_without_sig))`
  - Signature: ECDSA P-256 (NIST P-256 / secp256r1) over the 64-byte ASCII hex string
    `payload_sha256`, hashed with SHA-256, encoded as 64 raw big-endian bytes `(r || s)`
    in `evidence_signature.signature_hex` (128 lowercase hex chars).

Supports both Python `cryptography` and `openssl` CLI fallback (zero pip requirements on
Linux hosts with OpenSSL). Private keys remain strictly offline with the release owner;
this script never generates or stores private keys inside the repository.

Examples:
  # Sign an evidence JSON file offline with your ECDSA P-256 private key PEM:
  python3 scripts/sign_release_bundle.py sign-evidence docs/public/conformance/qwen4.json \\
      --privkey /offline/release_p256.priv.pem --in-place

  # Sign a full release bundle manifest covering binaries/checksums/evidence files:
  python3 scripts/sign_release_bundle.py sign-bundle \\
      --release-version v1.0.0-rc1 \\
      --privkey /offline/release_p256.priv.pem \\
      --out release_bundle_sig.json \\
      --files README.md docs/public/SUPPORT_MATRIX.md

  # Verify signed evidence JSON(s) or a release bundle against the pinned public key:
  python3 scripts/sign_release_bundle.py verify-evidence docs/public/conformance/qwen4.json
  python3 scripts/sign_release_bundle.py verify-bundle release_bundle_sig.json
"""
from __future__ import annotations

import argparse
import base64
import datetime
import decimal
import hashlib
import json
import math
import pathlib
import shutil
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_PINNED_PUBKEY = REPO / "docs" / "public" / "cocoon_release_p256.pub.pem"
EVIDENCE_SIG_PREFIX = "cocoon-evidence-sig/1|"
EVIDENCE_SIG_ALG = "ecdsa-p256-sha256"
RELEASE_BUNDLE_SCHEMA = "hive-release-bundle/1"

# ASN.1 SPKI DER prefix for uncompressed ECDSA P-256 (secp256r1 / prime256v1) public key (26 bytes)
_P256_SPKI_PREFIX = bytes.fromhex(
    "3059301306072a8648ce3d020106082a8648ce3d030107034200"
)
# P-256 curve order n (used for low-S normalization compatibility check & bounds)
_P256_N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551


def _escape_json_str(s: str) -> str:
    """Match `cocoon_format::json::escape_json_str` byte-for-byte."""
    out = ['"']
    for ch in s:
        o = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif o == 0x08:
            out.append("\\b")
        elif o == 0x0C:
            out.append("\\f")
        elif o < 0x20:
            out.append(f"\\u{o:04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _format_rust_f64(n: float) -> str:
    """Match Rust `canonical_json` number formatting (`n.fract() == 0.0` -> i64, non-exp Display)."""
    if not math.isfinite(n):
        return "null"
    if n == 0.0:
        return "0"
    if n.is_integer() and abs(n) < 9_007_199_254_740_992.0:
        return str(int(n))
    s = repr(float(n))
    if "e" in s or "E" in s:
        d = decimal.Decimal(s)
        fixed = format(d, "f")
        if "." in fixed:
            fixed = fixed.rstrip("0").rstrip(".")
        return fixed or "0"
    return s


def canonical_json(val: object) -> str:
    """Byte-for-byte equivalent of `cocoon_format::crypto::canonical_json`."""
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        # Match JsonValue::Number(f64) integer path when within exact f64 range
        return str(val)
    if isinstance(val, float):
        return _format_rust_f64(val)
    if isinstance(val, str):
        return _escape_json_str(val)
    if isinstance(val, (list, tuple)):
        return "[" + ",".join(canonical_json(x) for x in val) + "]"
    if isinstance(val, dict):
        items = sorted(val.items(), key=lambda kv: str(kv[0]))
        return "{" + ",".join(f"{_escape_json_str(str(k))}:{canonical_json(v)}" for k, v in items) + "}"
    raise TypeError(f"unsupported JSON type: {type(val).__name__}")


def compute_evidence_payload_sha256(doc: dict) -> str:
    """Compute canonical `payload_sha256` over a JSON object with `evidence_signature` removed."""
    if not isinstance(doc, dict):
        raise ValueError("evidence root must be a JSON object")
    unsigned = {k: v for k, v in doc.items() if k != "evidence_signature"}
    canon = canonical_json(unsigned)
    return hashlib.sha256((EVIDENCE_SIG_PREFIX + canon).encode("utf-8")).hexdigest()


def pub65_to_spki_pem(pub65: bytes) -> str:
    if len(pub65) != 65 or pub65[0] != 0x04:
        raise ValueError("P-256 uncompressed public key must be 65 bytes starting with 0x04")
    spki = _P256_SPKI_PREFIX + pub65
    b64 = base64.b64encode(spki).decode("ascii")
    lines = [b64[i : i + 64] for i in range(0, len(b64), 64)]
    return "-----BEGIN PUBLIC KEY-----\n" + "\n".join(lines) + "\n-----END PUBLIC KEY-----\n"


def parse_pubkey_to_pub65(raw_or_path: str | pathlib.Path) -> tuple[bytes, str]:
    """Accept a PEM file path, raw SPKI PEM text, or 130-char uncompressed SEC1 hex."""
    text: str
    if isinstance(raw_or_path, pathlib.Path):
        text = raw_or_path.read_text(encoding="utf-8")
    else:
        p = pathlib.Path(raw_or_path)
        if "\n" not in raw_or_path and "BEGIN " not in raw_or_path and p.is_file():
            text = p.read_text(encoding="utf-8")
        else:
            text = raw_or_path

    stripped = text.strip()
    if "BEGIN PUBLIC KEY" in stripped:
        b64_lines = [
            ln.strip()
            for ln in stripped.splitlines()
            if ln.strip() and not ln.strip().startswith("-----")
        ]
        der = base64.b64decode("".join(b64_lines))
        if not der.startswith(_P256_SPKI_PREFIX) or len(der) != len(_P256_SPKI_PREFIX) + 65:
            raise ValueError("unsupported SPKI PEM (expected uncompressed NIST P-256 / secp256r1 public key)")
        pub65 = der[len(_P256_SPKI_PREFIX) :]
        if pub65[0] != 0x04:
            raise ValueError("expected uncompressed EC point (0x04 prefix)")
        return pub65, pub65_to_spki_pem(pub65)

    # Raw 65-byte hex (130 hex chars)
    if len(stripped) == 130:
        pub65 = bytes.fromhex(stripped)
        if pub65[0] != 0x04:
            raise ValueError("raw P-256 pubkey hex must start with 0x04")
        return pub65, pub65_to_spki_pem(pub65)

    raise ValueError("unrecognized ECDSA P-256 public key format (expected SPKI PEM or 130-hex uncompressed point)")


def _der_to_raw64(der: bytes) -> bytes:
    """Decode ASN.1 SEQUENCE { INTEGER r, INTEGER s } into 64-byte big-endian r||s."""
    if len(der) < 8 or der[0] != 0x30:
        raise ValueError("invalid DER ECDSA signature")
    pos = 2 if der[1] < 0x80 else 2 + (der[1] & 0x7F)
    if der[pos] != 0x02:
        raise ValueError("invalid DER ECDSA r tag")
    r_len = der[pos + 1]
    r_bytes = der[pos + 2 : pos + 2 + r_len]
    pos = pos + 2 + r_len
    if der[pos] != 0x02:
        raise ValueError("invalid DER ECDSA s tag")
    s_len = der[pos + 1]
    s_bytes = der[pos + 2 : pos + 2 + s_len]
    r = int.from_bytes(r_bytes, "big")
    s = int.from_bytes(s_bytes, "big")
    if not (1 <= r < _P256_N and 1 <= s < _P256_N):
        raise ValueError("ECDSA (r, s) out of P-256 scalar range")
    return r.to_bytes(32, "big") + s.to_bytes(32, "big")


def _encode_der_int(val: int) -> bytes:
    b = val.to_bytes((val.bit_length() + 7) // 8 or 1, "big")
    if b[0] & 0x80:
        b = b"\x00" + b
    return bytes([0x02, len(b)]) + b


def _raw64_to_der(raw64: bytes) -> bytes:
    if len(raw64) != 64:
        raise ValueError("raw ECDSA P-256 signature must be 64 bytes")
    r = int.from_bytes(raw64[:32], "big")
    s = int.from_bytes(raw64[32:], "big")
    if not (1 <= r < _P256_N and 1 <= s < _P256_N):
        raise ValueError("ECDSA (r, s) out of P-256 scalar range")
    body = _encode_der_int(r) + _encode_der_int(s)
    return bytes([0x30, len(body)]) + body


def _has_cryptography() -> bool:
    try:
        import cryptography.hazmat.primitives.asymmetric.ec  # noqa: F401
        return True
    except Exception:
        return False


def _load_privkey_cryptography(priv_path_or_str: str | pathlib.Path):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    if isinstance(priv_path_or_str, pathlib.Path):
        raw = priv_path_or_str.read_text(encoding="utf-8").strip()
    else:
        p = pathlib.Path(priv_path_or_str)
        raw = p.read_text(encoding="utf-8").strip() if ("\n" not in priv_path_or_str and p.is_file()) else priv_path_or_str.strip()

    if "BEGIN " in raw:
        key = serialization.load_pem_private_key(raw.encode("utf-8"), password=None)
        if not isinstance(key, ec.EllipticCurvePrivateKey) or not isinstance(key.curve, ec.SECP256R1):
            raise ValueError("private key must be an ECDSA NIST P-256 (secp256r1) key")
        return key

    # Support hive-verify keygen 96-byte raw hex (X||Y||D, 192 hex chars)
    if len(raw) == 192:
        blob = bytes.fromhex(raw)
        d_int = int.from_bytes(blob[64:96], "big")
        key = ec.derive_private_key(d_int, ec.SECP256R1())
        pub_nums = key.public_key().public_numbers()
        exp_x = int.from_bytes(blob[0:32], "big")
        exp_y = int.from_bytes(blob[32:64], "big")
        if pub_nums.x != exp_x or pub_nums.y != exp_y:
            raise ValueError("96-byte raw private key public coordinates (X, Y) do not match scalar D")
        return key

    raise ValueError("unsupported private key format (expected P-256 PEM or 192-hex hive-verify key)")


def ecdsa_p256_sign_raw64(priv_path_or_str: str | pathlib.Path, msg: bytes) -> tuple[bytes, bytes]:
    """Sign `msg` with ECDSA P-256 + SHA-256; returns `(raw64_sig, pub65_uncompressed)`."""
    if _has_cryptography():
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec

        key = _load_privkey_cryptography(priv_path_or_str)
        der_sig = key.sign(msg, ec.ECDSA(hashes.SHA256()))
        raw64 = _der_to_raw64(der_sig)
        pub65 = key.public_key().public_bytes(
            serialization.Encoding.X962,
            serialization.PublicFormat.UncompressedPoint,
        )
        return raw64, pub65

    openssl = shutil.which("openssl")
    if not openssl:
        raise RuntimeError("neither Python 'cryptography' nor 'openssl' CLI is available for ECDSA P-256 signing")

    priv_p = pathlib.Path(priv_path_or_str)
    if not priv_p.is_file():
        raise ValueError("openssl fallback requires a PEM private key file path")
    with tempfile.TemporaryDirectory(prefix="hive_sign_") as td:
        td_p = pathlib.Path(td)
        msg_p = td_p / "msg.bin"
        sig_p = td_p / "sig.der"
        pub_p = td_p / "pub.pem"
        msg_p.write_bytes(msg)
        subprocess.run(
            [openssl, "dgst", "-sha256", "-sign", str(priv_p), "-out", str(sig_p), str(msg_p)],
            check=True, capture_output=True,
        )
        subprocess.run(
            [openssl, "pkey", "-in", str(priv_p), "-pubout", "-out", str(pub_p)],
            check=True, capture_output=True,
        )
        raw64 = _der_to_raw64(sig_p.read_bytes())
        pub65, _ = parse_pubkey_to_pub65(pub_p)
        return raw64, pub65


def ecdsa_p256_verify_raw64(pubkey_ref: str | pathlib.Path, msg: bytes, raw64: bytes) -> bool:
    """Verify a 64-byte `(r || s)` ECDSA P-256 SHA-256 signature against a pinned public key."""
    pub65, pub_pem = parse_pubkey_to_pub65(pubkey_ref)
    der_sig = _raw64_to_der(raw64)

    if _has_cryptography():
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec

        pub_key = serialization.load_pem_public_key(pub_pem.encode("ascii"))
        if not isinstance(pub_key, ec.EllipticCurvePublicKey) or not isinstance(pub_key.curve, ec.SECP256R1):
            return False
        try:
            pub_key.verify(der_sig, msg, ec.ECDSA(hashes.SHA256()))
            return True
        except InvalidSignature:
            return False

    openssl = shutil.which("openssl")
    if not openssl:
        raise RuntimeError("neither Python 'cryptography' nor 'openssl' CLI is available for ECDSA P-256 verification")

    with tempfile.TemporaryDirectory(prefix="hive_verify_") as td:
        td_p = pathlib.Path(td)
        msg_p = td_p / "msg.bin"
        sig_p = td_p / "sig.der"
        pub_p = td_p / "pub.pem"
        msg_p.write_bytes(msg)
        sig_p.write_bytes(der_sig)
        pub_p.write_text(pub_pem, encoding="ascii")
        r = subprocess.run(
            [openssl, "dgst", "-sha256", "-verify", str(pub_p), "-signature", str(sig_p), str(msg_p)],
            capture_output=True, text=True, check=False,
        )
        return r.returncode == 0


def sign_evidence_dict(doc: dict, privkey_ref: str | pathlib.Path) -> tuple[dict, str]:
    """Attach a wire-compatible `evidence_signature` block to an evidence JSON dict."""
    payload_sha256 = compute_evidence_payload_sha256(doc)
    raw64, pub65 = ecdsa_p256_sign_raw64(privkey_ref, payload_sha256.encode("ascii"))
    pub_pem = pub65_to_spki_pem(pub65)
    pub_sha = hashlib.sha256(pub65).hexdigest()

    out = {k: v for k, v in doc.items() if k != "evidence_signature"}
    out["evidence_signature"] = {
        "alg": EVIDENCE_SIG_ALG,
        "payload_sha256": payload_sha256,
        "pubkey_pem": pub_pem,
        "pubkey_sha256": pub_sha,
        "signature_hex": raw64.hex(),
    }
    return out, payload_sha256


def verify_evidence_dict(doc: dict, pubkey_ref: str | pathlib.Path) -> tuple[bool, str]:
    """Fail-closed verification of `doc['evidence_signature']` against `pubkey_ref`.

    Returns `(True, payload_sha256)` on success or `(False, error_reason)` on any mismatch.
    """
    if not isinstance(doc, dict):
        return False, "evidence root must be a JSON object"
    sig = doc.get("evidence_signature")
    if not isinstance(sig, dict) or not sig:
        return False, "missing or empty 'evidence_signature' object"
    alg = sig.get("alg")
    if alg != EVIDENCE_SIG_ALG:
        return False, f"unsupported evidence_signature.alg {alg!r} (expected {EVIDENCE_SIG_ALG!r})"
    stored_sha = sig.get("payload_sha256")
    sig_hex = sig.get("signature_hex")
    if not isinstance(stored_sha, str) or len(stored_sha) != 64:
        return False, "missing or malformed evidence_signature.payload_sha256"
    if not isinstance(sig_hex, str) or len(sig_hex) != 128:
        return False, "evidence_signature.signature_hex must be 128 hex chars (64 raw bytes)"

    try:
        pub65, _ = parse_pubkey_to_pub65(pubkey_ref)
    except Exception as exc:
        return False, f"invalid pinned public key: {exc}"

    expected_pub_sha = hashlib.sha256(pub65).hexdigest()
    embedded_pub_sha = sig.get("pubkey_sha256")
    if isinstance(embedded_pub_sha, str) and embedded_pub_sha and embedded_pub_sha.lower() != expected_pub_sha:
        return (
            False,
            f"pubkey_sha256 mismatch (signed by {embedded_pub_sha[:16]}..., pinned key is {expected_pub_sha[:16]}...)",
        )

    expected_sha = compute_evidence_payload_sha256(doc)
    if stored_sha.lower() != expected_sha:
        return False, f"payload_sha256 mismatch (stored={stored_sha}, computed={expected_sha})"

    try:
        raw64 = bytes.fromhex(sig_hex)
    except ValueError as exc:
        return False, f"invalid signature_hex: {exc}"

    try:
        ok = ecdsa_p256_verify_raw64(pub65.hex(), expected_sha.encode("ascii"), raw64)
    except Exception as exc:
        return False, f"ECDSA P-256 verification error: {exc}"
    if not ok:
        return False, "ECDSA P-256 signature verification failed against pinned public key"
    return True, expected_sha


def _expand_json_targets(paths: list[str]) -> list[pathlib.Path]:
    out: list[pathlib.Path] = []
    for raw in paths:
        p = pathlib.Path(raw)
        if p.is_dir():
            out.extend(sorted(p.rglob("*.json")))
        elif p.is_file():
            out.append(p)
        else:
            raise SystemExit(f"ERROR: path not found: {raw}")
    if not out:
        raise SystemExit("ERROR: no JSON files found in target path(s)")
    return out


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def cmd_sign_evidence(args: argparse.Namespace) -> int:
    targets = _expand_json_targets(args.paths)
    if args.out and len(targets) != 1:
        raise SystemExit("ERROR: --out requires exactly one input JSON file (use --in-place for directories)")
    if not args.out and not args.in_place:
        raise SystemExit("ERROR: specify either --out <file> or --in-place")

    for src in targets:
        doc = json.loads(src.read_text(encoding="utf-8"))
        signed, sha = sign_evidence_dict(doc, args.privkey)
        dst = pathlib.Path(args.out) if args.out else src
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(signed, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(f"SIGNED {dst} (payload_sha256={sha})")
    return 0


def cmd_verify_evidence(args: argparse.Namespace) -> int:
    targets = _expand_json_targets(args.paths)
    pubkey = pathlib.Path(args.pubkey) if args.pubkey else DEFAULT_PINNED_PUBKEY
    failures = 0
    for src in targets:
        try:
            doc = json.loads(src.read_text(encoding="utf-8"))
            ok, detail = verify_evidence_dict(doc, pubkey)
        except Exception as exc:
            ok, detail = False, str(exc)
        if ok:
            print(f"PASS {src} (payload_sha256={detail})")
        else:
            print(f"FAIL {src}: {detail}", file=sys.stderr)
            failures += 1
    if failures:
        print(f"EVIDENCE VERIFY FAILED: {failures}/{len(targets)} file(s) failed.", file=sys.stderr)
        return 1
    print(f"EVIDENCE VERIFY PASS: {len(targets)}/{len(targets)} file(s) verified against {pubkey}.")
    return 0


def cmd_sign_bundle(args: argparse.Namespace) -> int:
    root = pathlib.Path(args.root).resolve() if args.root else REPO
    entries: dict[str, dict[str, object]] = {}
    for raw in args.files:
        p = pathlib.Path(raw)
        if not p.is_absolute():
            p = (root / p).resolve()
        if not p.is_file():
            raise SystemExit(f"ERROR: bundle file not found: {raw}")
        try:
            rel = p.relative_to(root).as_posix()
        except ValueError:
            rel = p.name
        entries[rel] = {
            "sha256": _sha256_file(p),
            "bytes": p.stat().st_size,
        }
    if not entries:
        raise SystemExit("ERROR: --files must specify at least one file")

    bundle_doc: dict[str, object] = {
        "schema": RELEASE_BUNDLE_SCHEMA,
        "brand": args.brand,
        "release_version": args.release_version,
        "git_commit": args.git_commit or "",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": dict(sorted(entries.items())),
    }
    signed, sha = sign_evidence_dict(bundle_doc, args.privkey)
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(signed, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"SIGNED BUNDLE {out_p} ({len(entries)} files, payload_sha256={sha})")
    return 0


def cmd_verify_bundle(args: argparse.Namespace) -> int:
    bundle_p = pathlib.Path(args.bundle)
    root = pathlib.Path(args.root).resolve() if args.root else REPO
    pubkey = pathlib.Path(args.pubkey) if args.pubkey else DEFAULT_PINNED_PUBKEY

    doc = json.loads(bundle_p.read_text(encoding="utf-8"))
    if doc.get("schema") != RELEASE_BUNDLE_SCHEMA:
        print(f"FAIL {bundle_p}: unexpected schema {doc.get('schema')!r}", file=sys.stderr)
        return 1
    ok, detail = verify_evidence_dict(doc, pubkey)
    if not ok:
        print(f"FAIL {bundle_p}: signature verification failed: {detail}", file=sys.stderr)
        return 1

    files = doc.get("files")
    if not isinstance(files, dict) or not files:
        print(f"FAIL {bundle_p}: missing or empty 'files' map", file=sys.stderr)
        return 1

    mismatches: list[str] = []
    for rel, meta in sorted(files.items()):
        if not isinstance(meta, dict) or not isinstance(meta.get("sha256"), str):
            mismatches.append(f"{rel}: malformed file entry")
            continue
        target = root / rel
        if not target.is_file():
            mismatches.append(f"{rel}: missing file on disk")
            continue
        actual = _sha256_file(target)
        if actual != meta["sha256"].lower():
            mismatches.append(f"{rel}: sha256 mismatch (expected={meta['sha256'][:16]}..., got={actual[:16]}...)")
    if mismatches:
        for m in mismatches:
            print(f"FAIL {bundle_p}: {m}", file=sys.stderr)
        return 1

    print(
        f"BUNDLE VERIFY PASS: {bundle_p} ({len(files)} files verified, payload_sha256={detail}, pubkey={pubkey})"
    )
    return 0


def cmd_pubkey_fingerprint(args: argparse.Namespace) -> int:
    pubkey = pathlib.Path(args.pubkey) if args.pubkey else DEFAULT_PINNED_PUBKEY
    pub65, spki_pem = parse_pubkey_to_pub65(pubkey)
    spki_der = _P256_SPKI_PREFIX + pub65
    print(f"pubkey_file   : {pubkey}")
    print(f"pubkey_sha256 : {hashlib.sha256(pub65).hexdigest()}")
    print(f"spki_sha256   : {hashlib.sha256(spki_der).hexdigest()}")
    print(f"spki_pem_len  : {len(spki_pem)} bytes")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline ECDSA P-256 release signing and pinned-key verification.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_se = sub.add_parser("sign-evidence", help="Sign one or more evidence JSON files offline.")
    p_se.add_argument("paths", nargs="+", help="Evidence JSON file(s) or directory")
    p_se.add_argument("--privkey", required=True, help="Offline ECDSA P-256 private key (PEM or 192-hex)")
    p_se.add_argument("--out", help="Output path (single file only)")
    p_se.add_argument("--in-place", action="store_true", help="Write signed JSON back in place")
    p_se.set_defaults(func=cmd_sign_evidence)

    p_ve = sub.add_parser("verify-evidence", help="Verify signed evidence JSON file(s) against pinned pubkey.")
    p_ve.add_argument("paths", nargs="+", help="Evidence JSON file(s) or directory")
    p_ve.add_argument("--pubkey", help=f"Pinned ECDSA P-256 public key PEM/hex (default: {DEFAULT_PINNED_PUBKEY})")
    p_ve.set_defaults(func=cmd_verify_evidence)

    p_sb = sub.add_parser("sign-bundle", help="Create and offline-sign a release bundle manifest.")
    p_sb.add_argument("--release-version", required=True, help="Release tag/version (e.g. v1.0.0-rc1)")
    p_sb.add_argument("--brand", default="lmtek-hive", help="Brand id (lmtek-hive or kvark-cocoon)")
    p_sb.add_argument("--git-commit", default="", help="Git commit SHA-1 of the release")
    p_sb.add_argument("--root", help="Root directory for relative file paths (default: repo root)")
    p_sb.add_argument("--files", nargs="+", required=True, help="Files to hash into the release bundle")
    p_sb.add_argument("--privkey", required=True, help="Offline ECDSA P-256 private key (PEM or 192-hex)")
    p_sb.add_argument("--out", required=True, help="Output path for signed release bundle JSON")
    p_sb.set_defaults(func=cmd_sign_bundle)

    p_vb = sub.add_parser("verify-bundle", help="Verify a signed release bundle manifest and all listed files.")
    p_vb.add_argument("bundle", help="Signed release bundle JSON")
    p_vb.add_argument("--root", help="Root directory to resolve listed file paths (default: repo root)")
    p_vb.add_argument("--pubkey", help=f"Pinned ECDSA P-256 public key PEM/hex (default: {DEFAULT_PINNED_PUBKEY})")
    p_vb.set_defaults(func=cmd_verify_bundle)

    p_fp = sub.add_parser("pubkey-fingerprint", help="Print SHA-256 fingerprints of a pinned ECDSA P-256 pubkey.")
    p_fp.add_argument("--pubkey", help=f"Public key PEM/hex (default: {DEFAULT_PINNED_PUBKEY})")
    p_fp.set_defaults(func=cmd_pubkey_fingerprint)

    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
