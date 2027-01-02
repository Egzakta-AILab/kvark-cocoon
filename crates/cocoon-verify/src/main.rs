//! `cocoon-verify` — Apache-2.0 Zero-Dependency Offline Decision Record Verifier.
//!
//! Verifies Kvark Cocoon Tier 1 cryptographic decision ledgers (`cocoon-record/3`):
//! - Recomputes every record's `state_root` (salted hiding commitments) and `root_hash`
//!   (`prev_root_hash` chain).
//! - Verifies RFC 2104 HMAC-SHA256 tags (`mac_hex`) against the ledger signing key.
//! - Verifies asymmetric ECDSA P-256 checkpoint signatures (`--pubkey <pub.pem|hex>`).
//! - Verifies head checkpoint anchor (`checkpoint.json`) and/or external WORM/witness anchor
//!   series (`--anchor-series <anchors.jsonl>`) to detect tail truncation and history regeneration.
//! - Validates `EngineFingerprint` (including `numeric_profile_sha256`) continuity.
//! - Authenticates and decrypts per-subject AES-256-GCM payloads (re-checking all salted
//!   hiding commitments) when DEKs are present, or reports GDPR Art. 17 crypto-shredded records.
//! - Strict by default: if signing or anchoring is unchecked, prints `PARTIAL` and exits
//!   with non-zero status (`2`) unless `--allow-partial` is explicitly passed.

use cocoon_format::crypto::{
    canonical_json, ecdsa_p256_generate_keypair, ecdsa_p256_parse_pubkey, ecdsa_p256_pubkey_to_pem,
    ecdsa_p256_sign, ecdsa_p256_verify, hex_decode, hex_encode, sha256_hex,
};
use cocoon_format::http_client::{parse_url, post_json};
use cocoon_format::json::{escape_json_str, parse_json, JsonValue};
use cocoon_format::profile::{
    sign_attested_manifest, verify_attested_manifest_json, AttestedManifestEntry,
};
use cocoon_format::record::{
    load_hmac_key_from_dir, shred_subject_key, verify_ledger_jsonl_v3, VerifyOptions,
    VerifySummary, CHECKPOINT_FILENAME,
};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// Pinned release ECDSA P-256 public key embedded at compile time from `docs/public/cocoon_release_p256.pub.pem`.
/// Used automatically by `evidence`, `verify-bundle`, and `verify-manifest` when `--pubkey` is omitted.
const DEFAULT_PINNED_RELEASE_PUBKEY_PEM: &str =
    include_str!("../../../docs/public/cocoon_release_p256.pub.pem");

fn print_usage() {
    eprintln!(
        "cocoon-verify (Kvark Cocoon v1.13.1 — Apache-2.0 Zero-Dependency Offline Auditor)\n\n\
         Usage:\n\
           cocoon-verify verify <ledger.jsonl|record_dir> [--keys-dir <dir>] [--anchor <checkpoint.json>] [--hmac-key <file|hex>] [--pubkey <file.pem|hex>] [--anchor-series <anchors.jsonl>] [--allow-partial] [--show-payloads]\n\
           cocoon-verify replay <ledger.jsonl|record_dir> --seq <N> --endpoint <http(s)://host:port> [--keys-dir <dir>] [--api-key <tok>] [--model <override>] [--insecure-tls] [--allow-fingerprint-mismatch] [--out <proof.json>] [--sign-key <priv.key>]\n\
           cocoon-verify evidence <evidence.json|dir> [--pubkey <file.pem|hex>] (defaults to pinned release pubkey)\n\
           cocoon-verify verify-bundle <release_bundle_sig.json> [--root <dir>] [--pubkey <file.pem|hex>] (defaults to pinned release pubkey)\n\
           cocoon-verify sign-evidence <evidence.json> --privkey <priv.key> [--out <signed.json>]\n\
           cocoon-verify sign-manifest --privkey <priv.key> --profile <64hex> --build-id <64hex> --evidence <path>... --out <attested_manifest.json>\n\
           cocoon-verify verify-manifest <attested_manifest.json> [--pubkey <file.pem|hex>] (defaults to pinned release pubkey)\n\
           cocoon-verify keygen --out-priv <priv.key> --out-pub <pub.pem>\n\
           cocoon-verify shred  --keys-dir <dir> --subject <subject_id>"
    );
}

fn load_explicit_privkey(arg: &str) -> Result<[u8; 96], String> {
    let p = Path::new(arg);
    let raw = if p.is_file() {
        fs::read_to_string(p).map_err(|e| format!("read privkey {}: {e}", p.display()))?
    } else {
        arg.to_string()
    };
    let dec = hex_decode(raw.trim())?;
    dec.try_into()
        .map_err(|_| "ECDSA P-256 private key must be 96 raw bytes (192 hex chars)".to_string())
}

fn pub65_from_priv96(priv96: &[u8; 96]) -> [u8; 65] {
    let mut pub65 = [0u8; 65];
    pub65[0] = 0x04;
    pub65[1..65].copy_from_slice(&priv96[..64]);
    pub65
}

fn load_explicit_pubkey(arg: &str) -> Result<[u8; 65], String> {
    let p = Path::new(arg);
    let raw = if p.is_file() {
        fs::read(p).map_err(|e| format!("read pubkey {}: {e}", p.display()))?
    } else {
        arg.as_bytes().to_vec()
    };
    ecdsa_p256_parse_pubkey(&raw)
}

fn load_explicit_hmac(arg: &str) -> Result<[u8; 32], String> {
    let p = Path::new(arg);
    let raw = if p.is_file() {
        fs::read(p).map_err(|e| format!("read hmac key {}: {e}", p.display()))?
    } else {
        arg.as_bytes().to_vec()
    };
    if raw.len() == 32 {
        let mut k = [0u8; 32];
        k.copy_from_slice(&raw);
        return Ok(k);
    }
    let s = std::str::from_utf8(&raw).map_err(|e| format!("hmac key utf8: {e}"))?;
    let dec = hex_decode(s.trim())?;
    dec.try_into()
        .map_err(|_| "HMAC key must be 32 raw bytes or 64 hex chars".to_string())
}

/// Evaluate strict audit status and exit code from a verified ledger summary (A5).
/// Returns `(status_label, exit_code)`:
/// - `("PASS", 0)` ONLY when chain + auditor-supplied ECDSA P-256 signature (`--pubkey`)
///   AND external anchor series (`--anchor-series`) are all verified.
/// - `("PARTIAL (operator trust only)", 2)` when only operator-local HMAC and local checkpoint
///   are verified (`0` only with explicit `--allow-partial`).
/// - `("PARTIAL", 2)` for any other incomplete verification (`0` only with `--allow-partial`).
fn evaluate_audit_verdict(sum: &VerifySummary, allow_partial: bool) -> (&'static str, i32) {
    if sum.asymmetric_sig_verified && sum.external_anchor_verified {
        ("PASS", 0)
    } else if sum.hmac_verified && sum.checkpoint_verified {
        ("PARTIAL (operator trust only)", if allow_partial { 0 } else { 2 })
    } else {
        ("PARTIAL", if allow_partial { 0 } else { 2 })
    }
}

fn run_verify_args(args: &[String]) -> (i32, String) {
    if args.is_empty() {
        return (2, "missing ledger path".into());
    }
    let target = PathBuf::from(&args[0]);
    let (ledger_path, auto_keys, auto_anchor) = if target.is_dir() {
        let ck = target.join(CHECKPOINT_FILENAME);
        (
            target.join("ledger.jsonl"),
            Some(target.join("keys")),
            if ck.is_file() { Some(ck) } else { None },
        )
    } else {
        let parent = target.parent();
        let sibling_keys = parent.map(|p| p.join("keys")).filter(|p| p.is_dir());
        let sibling_ck = parent
            .map(|p| p.join(CHECKPOINT_FILENAME))
            .filter(|p| p.is_file());
        (target.clone(), sibling_keys, sibling_ck)
    };
    let mut keys_dir = auto_keys;
    let mut anchor_path = auto_anchor;
    let mut explicit_hmac: Option<String> = None;
    let mut explicit_pubkey: Option<String> = None;
    let mut anchor_series_path: Option<PathBuf> = None;
    let mut allow_partial = false;
    let mut show_payloads = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--keys-dir" => {
                i += 1;
                if i < args.len() {
                    keys_dir = Some(PathBuf::from(&args[i]));
                }
            }
            "--anchor" => {
                i += 1;
                if i < args.len() {
                    anchor_path = Some(PathBuf::from(&args[i]));
                }
            }
            "--hmac-key" => {
                i += 1;
                if i < args.len() {
                    explicit_hmac = Some(args[i].clone());
                }
            }
            "--pubkey" => {
                i += 1;
                if i < args.len() {
                    explicit_pubkey = Some(args[i].clone());
                }
            }
            "--anchor-series" => {
                i += 1;
                if i < args.len() {
                    anchor_series_path = Some(PathBuf::from(&args[i]));
                }
            }
            "--allow-partial" => allow_partial = true,
            "--show-payloads" => show_payloads = true,
            "--help" | "-h" => {
                print_usage();
                return (0, String::new());
            }
            other => {
                return (2, format!("Unknown option: {other}"));
            }
        }
        i += 1;
    }

    let raw = match fs::read_to_string(&ledger_path) {
        Ok(s) => s,
        Err(e) => {
            return (1, format!("[cocoon-verify] ERROR reading {}: {e}", ledger_path.display()));
        }
    };
    let hmac_key: Option<[u8; 32]> = if let Some(ref harg) = explicit_hmac {
        match load_explicit_hmac(harg) {
            Ok(k) => Some(k),
            Err(e) => return (1, format!("[cocoon-verify] ERROR loading --hmac-key: {e}")),
        }
    } else if let Some(ref kd) = keys_dir {
        match load_hmac_key_from_dir(kd) {
            Ok(k) => k,
            Err(e) => return (1, format!("[cocoon-verify] ERROR loading ledger HMAC key: {e}")),
        }
    } else {
        None
    };
    let anchor_str: Option<String> = if let Some(ref ap) = anchor_path {
        match fs::read_to_string(ap) {
            Ok(s) => Some(s),
            Err(e) => return (1, format!("[cocoon-verify] ERROR reading anchor {}: {e}", ap.display())),
        }
    } else {
        None
    };

    let pubkey_opt: Option<[u8; 65]> = if let Some(ref parg) = explicit_pubkey {
        match load_explicit_pubkey(parg) {
            Ok(pk) => Some(pk),
            Err(e) => return (1, format!("[cocoon-verify] ERROR loading --pubkey: {e}")),
        }
    } else {
        None
    };
    let anchor_series_str: Option<String> = if let Some(ref asp) = anchor_series_path {
        match fs::read_to_string(asp) {
            Ok(s) => Some(s),
            Err(e) => return (1, format!("[cocoon-verify] ERROR reading --anchor-series {}: {e}", asp.display())),
        }
    } else {
        None
    };

    let kd_ref: Option<&Path> = keys_dir.as_deref();
    match verify_ledger_jsonl_v3(
        &raw,
        &VerifyOptions {
            keys_dir: kd_ref,
            hmac_key: hmac_key.as_ref(),
            checkpoint_json: anchor_str.as_deref(),
            signing_pubkey: pubkey_opt.as_ref(),
            anchor_series_jsonl: anchor_series_str.as_deref(),
        },
    ) {
        Ok(sum) => {
            let (verdict, code) = evaluate_audit_verdict(&sum, allow_partial);
            let mut out = String::new();
            out.push_str("==========================================================================\n");
            out.push_str(&format!("  COCOON-VERIFY OFFLINE AUDIT: {verdict}\n"));
            out.push_str("==========================================================================\n");
            out.push_str(&format!("  Ledger              : {}\n", ledger_path.display()));
            out.push_str(&format!("  Records Verified    : {}\n", sum.total_records));
            out.push_str(&format!("  Engine Fingerprints : {} distinct\n", sum.distinct_fingerprints));
            out.push_str(&format!(
                "  HMAC-SHA256 Signing : {}\n",
                if sum.hmac_verified { "VERIFIED" } else { "UNCHECKED (no key provided)" }
            ));
            out.push_str(&format!(
                "  ECDSA P-256 Sig     : {}\n",
                if sum.asymmetric_sig_verified { "VERIFIED" } else { "UNCHECKED (no --pubkey provided)" }
            ));
            out.push_str(&format!(
                "  Checkpoint Anchor   : {}\n",
                if sum.checkpoint_verified { "VERIFIED (no tail truncation)" } else { "UNCHECKED (no anchor provided)" }
            ));
            out.push_str(&format!(
                "  External Anchors    : {}\n",
                if sum.external_anchor_verified {
                    format!("VERIFIED ({} anchors checked)", sum.external_anchors_checked)
                } else {
                    "UNCHECKED (no --anchor-series provided)".into()
                }
            ));
            out.push_str(&format!("  Payloads Decrypted  : {}\n", sum.decrypted_verified));
            out.push_str(&format!("  GDPR Crypto-Shredded: {}\n", sum.crypto_shredded));
            out.push_str(&format!("  Chain Head Root     : {}\n", sum.chain_head_hash));
            for r in &sum.records {
                out.push_str(&format!(
                    "    [seq={:04}] {} | subject={} | tokens={} (logprobs={}) | payload={}\n",
                    r.seq,
                    r.record_id,
                    r.subject_id,
                    r.output_tokens,
                    r.logprob_tokens,
                    r.payload_status,
                ));
                if show_payloads {
                    if let Some(ref p) = r.decrypted_payload {
                        out.push_str(&format!("      payload_json: {p}\n"));
                    }
                }
            }
            if verdict == "PARTIAL" && !allow_partial {
                out.push_str("  Strict mode: refusing PARTIAL verification without --allow-partial (provide --hmac-key and --anchor).\n");
            }
            out.push_str("==========================================================================\n");
            (code, out)
        }
        Err(e) => (1, format!("[cocoon-verify] AUDIT FAILED: {e}\n")),
    }
}

/// E4: Sign an evidence JSON object using ECDSA P-256 over canonical JSON without `evidence_signature`.
fn sign_evidence_json(raw: &str, priv96: &[u8; 96]) -> Result<(String, String), String> {
    let jv = parse_json(raw).map_err(|e| format!("invalid evidence JSON: {e}"))?;
    let mut map = match jv {
        JsonValue::Object(m) => m,
        _ => return Err("evidence root must be a JSON object".into()),
    };
    map.remove("evidence_signature");
    let canon = canonical_json(&JsonValue::Object(map.clone()));
    let payload_sha256 = sha256_hex(format!("cocoon-evidence-sig/1|{canon}").as_bytes());
    let sig_der = ecdsa_p256_sign(priv96, payload_sha256.as_bytes())?;
    let sig_hex = hex_encode(&sig_der);
    let pub65 = pub65_from_priv96(priv96);
    let pub_pem = ecdsa_p256_pubkey_to_pem(&pub65);
    let pub_sha = sha256_hex(&pub65);

    let mut sig_obj = BTreeMap::new();
    sig_obj.insert("alg".into(), JsonValue::String("ecdsa-p256-sha256".into()));
    sig_obj.insert("payload_sha256".into(), JsonValue::String(payload_sha256.clone()));
    sig_obj.insert("pubkey_pem".into(), JsonValue::String(pub_pem));
    sig_obj.insert("pubkey_sha256".into(), JsonValue::String(pub_sha));
    sig_obj.insert("signature_hex".into(), JsonValue::String(sig_hex));
    map.insert("evidence_signature".into(), JsonValue::Object(sig_obj));
    Ok((canonical_json(&JsonValue::Object(map)), payload_sha256))
}

/// E4: Verify an ECDSA P-256 signed evidence JSON against an auditor-supplied public key.
fn verify_evidence_json(raw: &str, pubkey: &[u8; 65]) -> Result<String, String> {
    let jv = parse_json(raw).map_err(|e| format!("invalid evidence JSON: {e}"))?;
    let mut map = match jv {
        JsonValue::Object(m) => m,
        _ => return Err("evidence root must be a JSON object".into()),
    };
    let sig_val = map
        .remove("evidence_signature")
        .ok_or_else(|| "missing 'evidence_signature' block".to_string())?;
    let alg = sig_val
        .get("alg")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if alg != "ecdsa-p256-sha256" {
        return Err(format!("unsupported evidence_signature alg '{alg}'"));
    }
    let stored_sha = sig_val
        .get("payload_sha256")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "missing evidence_signature.payload_sha256".to_string())?;
    let sig_hex = sig_val
        .get("signature_hex")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "missing evidence_signature.signature_hex".to_string())?;
    let expected_pub_sha = sha256_hex(pubkey);
    if let Some(embedded_pub_sha) = sig_val.get("pubkey_sha256").and_then(|v| v.as_str()) {
        if !embedded_pub_sha.is_empty() && !embedded_pub_sha.eq_ignore_ascii_case(&expected_pub_sha) {
            return Err(format!(
                "evidence_signature.pubkey_sha256 mismatch (embedded={embedded_pub_sha}, pinned={expected_pub_sha})"
            ));
        }
    }
    let canon = canonical_json(&JsonValue::Object(map));
    let expected_sha = sha256_hex(format!("cocoon-evidence-sig/1|{canon}").as_bytes());
    if !stored_sha.eq_ignore_ascii_case(&expected_sha) {
        return Err(format!(
            "evidence payload_sha256 mismatch (stored={stored_sha}, computed={expected_sha})"
        ));
    }
    let sig_bytes = hex_decode(sig_hex)?;
    let sig64: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| "ECDSA P-256 signature must be 64 raw bytes (128 hex chars)".to_string())?;
    if !ecdsa_p256_verify(pubkey, expected_sha.as_bytes(), &sig64)? {
        return Err("ECDSA P-256 signature verification failed".into());
    }
    Ok(expected_sha)
}

fn load_pubkey_or_pinned(pubkey_arg: Option<&str>) -> Result<([u8; 65], &'static str), String> {
    if let Some(parg) = pubkey_arg {
        Ok((load_explicit_pubkey(parg)?, "explicit"))
    } else {
        Ok((
            ecdsa_p256_parse_pubkey(DEFAULT_PINNED_RELEASE_PUBKEY_PEM.as_bytes())?,
            "pinned",
        ))
    }
}

fn collect_json_files_recursive(root: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let mut entries: Vec<PathBuf> = fs::read_dir(root)
        .map_err(|e| format!("read_dir {}: {e}", root.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            collect_json_files_recursive(&p, out)?;
        } else if p.extension().and_then(|s| s.to_str()) == Some("json") {
            out.push(p);
        }
    }
    Ok(())
}

fn run_evidence_args(args: &[String]) -> (i32, String) {
    if args.is_empty() {
        return (2, "missing evidence file or directory path".into());
    }
    let path = PathBuf::from(&args[0]);
    let mut pubkey_arg: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--pubkey" => {
                i += 1;
                if i < args.len() {
                    pubkey_arg = Some(args[i].clone());
                }
            }
            other => return (2, format!("Unknown option for evidence: {other}")),
        }
        i += 1;
    }
    let (pubkey, key_src) = match load_pubkey_or_pinned(pubkey_arg.as_deref()) {
        Ok(k) => k,
        Err(e) => return (1, format!("[cocoon-verify] ERROR loading pubkey: {e}\n")),
    };
    let targets: Vec<PathBuf> = if path.is_dir() {
        let mut v = Vec::new();
        if let Err(e) = collect_json_files_recursive(&path, &mut v) {
            return (1, format!("[cocoon-verify] ERROR scanning {}: {e}\n", path.display()));
        }
        if v.is_empty() {
            return (1, format!("[cocoon-verify] EVIDENCE FAIL: no .json files under {}\n", path.display()));
        }
        v
    } else {
        vec![path.clone()]
    };

    let mut out = String::new();
    let mut failed = 0usize;
    for tp in &targets {
        let raw = match fs::read_to_string(tp) {
            Ok(s) => s,
            Err(e) => {
                out.push_str(&format!("[cocoon-verify] ERROR reading {}: {e}\n", tp.display()));
                failed += 1;
                continue;
            }
        };
        match verify_evidence_json(&raw, &pubkey) {
            Ok(sha) => out.push_str(&format!(
                "[cocoon-verify] EVIDENCE PASS: {} (ecdsa-p256-sha256 verified via {key_src} pubkey, payload_sha256={sha})\n",
                tp.display()
            )),
            Err(e) => {
                out.push_str(&format!("[cocoon-verify] EVIDENCE FAIL: {} ({e})\n", tp.display()));
                failed += 1;
            }
        }
    }
    (if failed == 0 { 0 } else { 1 }, out)
}

/// Verify an offline-signed `hive-release-bundle/1` manifest and all file SHA-256 digests on disk.
fn run_verify_bundle_args(args: &[String]) -> (i32, String) {
    if args.is_empty() {
        return (2, "missing release bundle manifest path".into());
    }
    let bundle_path = PathBuf::from(&args[0]);
    let mut root_dir: Option<PathBuf> = None;
    let mut pubkey_arg: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--root" => {
                i += 1;
                if i < args.len() {
                    root_dir = Some(PathBuf::from(&args[i]));
                }
            }
            "--pubkey" => {
                i += 1;
                if i < args.len() {
                    pubkey_arg = Some(args[i].clone());
                }
            }
            other => return (2, format!("Unknown option for verify-bundle: {other}")),
        }
        i += 1;
    }
    let (pubkey, key_src) = match load_pubkey_or_pinned(pubkey_arg.as_deref()) {
        Ok(k) => k,
        Err(e) => return (1, format!("[cocoon-verify] ERROR loading pubkey: {e}\n")),
    };
    let raw = match fs::read_to_string(&bundle_path) {
        Ok(s) => s,
        Err(e) => return (1, format!("[cocoon-verify] ERROR reading {}: {e}\n", bundle_path.display())),
    };
    let payload_sha = match verify_evidence_json(&raw, &pubkey) {
        Ok(s) => s,
        Err(e) => return (1, format!("[cocoon-verify] BUNDLE FAIL: {} ({e})\n", bundle_path.display())),
    };
    let jv = match parse_json(&raw) {
        Ok(v) => v,
        Err(e) => return (1, format!("[cocoon-verify] BUNDLE FAIL: invalid JSON ({e})\n")),
    };
    let schema = jv.get("schema").and_then(|v| v.as_str()).unwrap_or("");
    if schema != "hive-release-bundle/1" && schema != "cocoon-release-bundle/1" {
        return (1, format!("[cocoon-verify] BUNDLE FAIL: unexpected schema '{schema}' in {}\n", bundle_path.display()));
    }
    let Some(files_map) = jv.get("files").and_then(|v| v.as_obj()) else {
        return (1, format!("[cocoon-verify] BUNDLE FAIL: missing 'files' object in {}\n", bundle_path.display()));
    };
    if files_map.is_empty() {
        return (1, format!("[cocoon-verify] BUNDLE FAIL: empty 'files' object in {}\n", bundle_path.display()));
    }
    let base_root = root_dir.unwrap_or_else(|| {
        bundle_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
    });
    for (rel, meta) in files_map {
        let Some(exp_sha) = meta.get("sha256").and_then(|v| v.as_str()) else {
            return (1, format!("[cocoon-verify] BUNDLE FAIL: missing sha256 for '{rel}'\n"));
        };
        let target = base_root.join(rel);
        let bytes = match fs::read(&target) {
            Ok(b) => b,
            Err(e) => return (1, format!("[cocoon-verify] BUNDLE FAIL: cannot read '{}': {e}\n", target.display())),
        };
        let got_sha = sha256_hex(&bytes);
        if !got_sha.eq_ignore_ascii_case(exp_sha) {
            return (
                1,
                format!(
                    "[cocoon-verify] BUNDLE FAIL: sha256 mismatch for '{rel}' (expected={exp_sha}, got={got_sha})\n"
                ),
            );
        }
    }
    (
        0,
        format!(
            "[cocoon-verify] BUNDLE PASS: {} ({} files verified via {key_src} pubkey, payload_sha256={payload_sha})\n",
            bundle_path.display(),
            files_map.len()
        ),
    )
}

fn run_sign_evidence_args(args: &[String]) -> (i32, String) {
    if args.is_empty() {
        return (2, "missing evidence file path".into());
    }
    let in_path = PathBuf::from(&args[0]);
    let mut priv_arg: Option<String> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--privkey" => {
                i += 1;
                if i < args.len() {
                    priv_arg = Some(args[i].clone());
                }
            }
            "--out" => {
                i += 1;
                if i < args.len() {
                    out_path = Some(PathBuf::from(&args[i]));
                }
            }
            other => return (2, format!("Unknown option for sign-evidence: {other}")),
        }
        i += 1;
    }
    let Some(parg) = priv_arg else {
        return (2, "missing required --privkey <priv.key>".into());
    };
    let priv96 = match load_explicit_privkey(&parg) {
        Ok(k) => k,
        Err(e) => return (1, format!("[cocoon-verify] ERROR loading --privkey: {e}\n")),
    };
    let raw = match fs::read_to_string(&in_path) {
        Ok(s) => s,
        Err(e) => return (1, format!("[cocoon-verify] ERROR reading {}: {e}\n", in_path.display())),
    };
    let (signed, sha) = match sign_evidence_json(&raw, &priv96) {
        Ok(x) => x,
        Err(e) => return (1, format!("[cocoon-verify] SIGN-EVIDENCE FAILED: {e}\n")),
    };
    let dst = out_path.unwrap_or_else(|| in_path.clone());
    if let Err(e) = fs::write(&dst, signed) {
        return (1, format!("[cocoon-verify] ERROR writing {}: {e}\n", dst.display()));
    }
    (
        0,
        format!(
            "[cocoon-verify] Signed evidence {} (payload_sha256={sha})\n",
            dst.display()
        ),
    )
}

fn run_sign_manifest_args(args: &[String]) -> (i32, String) {
    let mut priv_arg: Option<String> = None;
    let mut profile_sha = String::new();
    let mut build_id = String::new();
    let mut ev_paths: Vec<PathBuf> = Vec::new();
    let mut out_path = PathBuf::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--privkey" => { i += 1; if i < args.len() { priv_arg = Some(args[i].clone()); } }
            "--profile" => { i += 1; if i < args.len() { profile_sha = args[i].clone(); } }
            "--build-id" => { i += 1; if i < args.len() { build_id = args[i].clone(); } }
            "--evidence" => { i += 1; if i < args.len() { ev_paths.push(PathBuf::from(&args[i])); } }
            "--out" => { i += 1; if i < args.len() { out_path = PathBuf::from(&args[i]); } }
            other => return (2, format!("Unknown option for sign-manifest: {other}")),
        }
        i += 1;
    }
    let Some(parg) = priv_arg else {
        return (2, "missing --privkey".into());
    };
    if profile_sha.len() != 64 || build_id.len() != 64 || ev_paths.is_empty() || out_path.as_os_str().is_empty() {
        return (2, "sign-manifest requires --privkey, 64-hex --profile, 64-hex --build-id, at least one --evidence, and --out".into());
    }
    let priv96 = match load_explicit_privkey(&parg) {
        Ok(k) => k,
        Err(e) => return (1, format!("[cocoon-verify] ERROR loading --privkey: {e}\n")),
    };
    let mut ev_map = BTreeMap::new();
    for ep in &ev_paths {
        let bytes = match fs::read(ep) {
            Ok(b) => b,
            Err(e) => return (1, format!("[cocoon-verify] ERROR reading {}: {e}\n", ep.display())),
        };
        let rel = ep.to_string_lossy().replace('\\', "/");
        ev_map.insert(rel, sha256_hex(&bytes));
    }
    let entry = AttestedManifestEntry {
        numeric_profile_sha256: profile_sha.to_ascii_lowercase(),
        engine_build_id: build_id.to_ascii_lowercase(),
        evidence_files: ev_map,
    };
    let created_utc = format!(
        "{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    );
    let signed = match sign_attested_manifest(&[entry], &created_utc, &priv96) {
        Ok(s) => s,
        Err(e) => return (1, format!("[cocoon-verify] SIGN-MANIFEST FAILED: {e}\n")),
    };
    if let Err(e) = fs::write(&out_path, signed) {
        return (1, format!("[cocoon-verify] ERROR writing {}: {e}\n", out_path.display()));
    }
    (
        0,
        format!(
            "[cocoon-verify] Signed attested manifest {} ({} evidence files)\n",
            out_path.display(),
            ev_paths.len()
        ),
    )
}

fn run_verify_manifest_args(args: &[String]) -> (i32, String) {
    if args.is_empty() {
        return (2, "missing manifest path".into());
    }
    let path = PathBuf::from(&args[0]);
    let mut pubkey_arg: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--pubkey" && i + 1 < args.len() {
            pubkey_arg = Some(args[i + 1].clone());
            i += 2;
        } else {
            return (2, format!("Unknown option for verify-manifest: {}", args[i]));
        }
    }
    let pk_str = if let Some(parg) = pubkey_arg {
        if Path::new(&parg).is_file() {
            match fs::read_to_string(&parg) {
                Ok(s) => s,
                Err(e) => return (1, format!("[cocoon-verify] ERROR reading --pubkey: {e}\n")),
            }
        } else {
            parg
        }
    } else {
        DEFAULT_PINNED_RELEASE_PUBKEY_PEM.to_string()
    };
    let raw = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => return (1, format!("[cocoon-verify] ERROR reading {}: {e}\n", path.display())),
    };
    match verify_attested_manifest_json(&raw, &pk_str) {
        Ok(entries) => (
            0,
            format!(
                "[cocoon-verify] MANIFEST PASS: {} ({} verified entries)\n",
                path.display(),
                entries.len()
            ),
        ),
        Err(e) => (
            1,
            format!("[cocoon-verify] MANIFEST FAIL: {} ({e})\n", path.display()),
        ),
    }
}

fn format_canonical_logprob(f: f64) -> String {
    let r = (f * 1_000_000.0).round() / 1_000_000.0;
    let clean = if r == 0.0 { 0.0 } else { r };
    format!("{clean:.6}")
}

fn extract_raw_u64_field(json_str: &str, key: &str) -> Option<u64> {
    let needle = format!("\"{key}\":");
    let mut pos = json_str.find(&needle)? + needle.len();
    let bytes = json_str.as_bytes();
    while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    let start = pos;
    while pos < bytes.len() && bytes[pos].is_ascii_digit() {
        pos += 1;
    }
    if pos == start {
        return None;
    }
    json_str[start..pos].parse::<u64>().ok()
}

fn inject_u64_seed_into_json_object(obj_json: &str, seed: u64) -> String {
    let trimmed = obj_json.trim();
    if let Some(rest) = trimmed.strip_prefix('{') {
        if rest.trim_start().starts_with('}') {
            format!("{{\"seed\":{seed}}}")
        } else {
            format!("{{\"seed\":{seed},{rest}")
        }
    } else {
        obj_json.to_string()
    }
}

fn build_replay_request_body(
    orig_req_str: &str,
    orig_seed: Option<u64>,
    model_override: Option<&str>,
    need_logprobs: bool,
) -> String {
    match parse_json(orig_req_str) {
        Ok(JsonValue::Object(mut m)) => {
            m.insert("stream".into(), JsonValue::Bool(false));
            if let Some(mo) = model_override {
                m.insert("model".into(), JsonValue::String(mo.to_string()));
            }
            if need_logprobs && !m.contains_key("logprobs") {
                m.insert("logprobs".into(), JsonValue::Bool(true));
            }
            let has_seed = m.contains_key("seed");
            let base = canonical_json(&JsonValue::Object(m));
            if !has_seed {
                if let Some(seed) = orig_seed {
                    return inject_u64_seed_into_json_object(&base, seed);
                }
            }
            base
        }
        _ => orig_req_str.to_string(),
    }
}

fn extract_record_fingerprint_sha(raw_ledger: &str, seq: u64) -> Option<String> {
    for line in raw_ledger.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(jv) = parse_json(trimmed) else {
            continue;
        };
        if jv.get("seq").and_then(|v| v.as_u64()) == Some(seq) {
            if let Some(fp) = jv.get("fingerprint") {
                return Some(sha256_hex(canonical_json(fp).as_bytes()));
            }
        }
    }
    None
}

struct ReplayCheckResult {
    output_match: bool,
    logprob_expected: bool,
    logprob_checked: bool,
    logprob_match: bool,
    fingerprint_match: bool,
    passed: bool,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_replay_checks(
    orig_resp_sha256: &str,
    rep_resp_sha256: &str,
    orig_lp_vals: &[String],
    orig_lp_sha256: &str,
    rep_lp_vals: &[String],
    rep_lp_sha256: &str,
    orig_fp_sha: &str,
    orig_sys_fp: &str,
    rep_fp: &str,
    allow_fingerprint_mismatch: bool,
) -> ReplayCheckResult {
    let output_match = orig_resp_sha256 == rep_resp_sha256;
    let logprob_expected = !orig_lp_vals.is_empty();
    let logprob_checked = logprob_expected && !rep_lp_vals.is_empty();
    let logprob_match = if logprob_expected {
        // Fail closed when the ledger recorded logprobs and the replay omitted them.
        !rep_lp_vals.is_empty() && orig_lp_sha256 == rep_lp_sha256
    } else {
        true
    };
    let fingerprint_match = !rep_fp.is_empty()
        && !orig_fp_sha.is_empty()
        && (rep_fp == orig_sys_fp || rep_fp == orig_fp_sha);
    let passed =
        output_match && logprob_match && (fingerprint_match || allow_fingerprint_mismatch);
    ReplayCheckResult {
        output_match,
        logprob_expected,
        logprob_checked,
        logprob_match,
        fingerprint_match,
        passed,
    }
}

/// E3: Decrypt a recorded decision with the subject DEK, re-execute against `--endpoint`
/// (e.g. a second GPU/machine with the same model and driver), and verify exact output & logprob hash match.
fn run_replay_args(args: &[String]) -> (i32, String) {
    if args.is_empty() {
        return (2, "missing ledger path".into());
    }
    let target = PathBuf::from(&args[0]);
    let (ledger_path, mut keys_dir) = if target.is_dir() {
        (target.join("ledger.jsonl"), Some(target.join("keys")))
    } else {
        let sib = target.parent().map(|p| p.join("keys")).filter(|p| p.is_dir());
        (target.clone(), sib)
    };
    let mut seq_opt: Option<u64> = None;
    let mut endpoint = String::new();
    let mut api_key: Option<String> = None;
    let mut model_override: Option<String> = None;
    let mut insecure_tls = false;
    let mut allow_fingerprint_mismatch = false;
    let mut out_path: Option<PathBuf> = None;
    let mut sign_key: Option<String> = None;
    let mut timeout_secs = 180u64;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--seq" => { i += 1; if i < args.len() { seq_opt = args[i].parse().ok(); } }
            "--keys-dir" => { i += 1; if i < args.len() { keys_dir = Some(PathBuf::from(&args[i])); } }
            "--endpoint" => { i += 1; if i < args.len() { endpoint = args[i].clone(); } }
            "--api-key" => { i += 1; if i < args.len() { api_key = Some(args[i].clone()); } }
            "--model" => { i += 1; if i < args.len() { model_override = Some(args[i].clone()); } }
            "--timeout" => { i += 1; if i < args.len() { timeout_secs = args[i].parse().unwrap_or(180); } }
            "--out" => { i += 1; if i < args.len() { out_path = Some(PathBuf::from(&args[i])); } }
            "--sign-key" => { i += 1; if i < args.len() { sign_key = Some(args[i].clone()); } }
            "--insecure-tls" => insecure_tls = true,
            "--allow-fingerprint-mismatch" => allow_fingerprint_mismatch = true,
            other => return (2, format!("Unknown option for replay: {other}")),
        }
        i += 1;
    }
    let Some(seq) = seq_opt else {
        return (2, "replay requires --seq <N>".into());
    };
    if endpoint.is_empty() {
        return (2, "replay requires --endpoint <http(s)://host:port>".into());
    }
    let Some(ref kd) = keys_dir else {
        return (2, "replay requires --keys-dir <dir> with the subject DEK".into());
    };
    let raw_ledger = match fs::read_to_string(&ledger_path) {
        Ok(s) => s,
        Err(e) => return (1, format!("[cocoon-verify] ERROR reading {}: {e}\n", ledger_path.display())),
    };
    let sum = match verify_ledger_jsonl_v3(
        &raw_ledger,
        &VerifyOptions {
            keys_dir: Some(kd.as_path()),
            hmac_key: None,
            checkpoint_json: None,
            signing_pubkey: None,
            anchor_series_jsonl: None,
        },
    ) {
        Ok(s) => s,
        Err(e) => return (1, format!("[cocoon-verify] LEDGER VERIFY ERROR: {e}\n")),
    };
    let Some(rec) = sum.records.iter().find(|r| r.seq == seq) else {
        return (1, format!("[cocoon-verify] REPLAY FAIL: record seq={seq} not found\n"));
    };
    let Some(ref payload_str) = rec.decrypted_payload else {
        return (
            1,
            format!(
                "[cocoon-verify] REPLAY FAIL: record seq={seq} could not be decrypted (status={})\n",
                rec.payload_status
            ),
        );
    };
    let pjv = match parse_json(payload_str) {
        Ok(v) => v,
        Err(e) => return (1, format!("[cocoon-verify] REPLAY FAIL: bad decrypted payload JSON: {e}\n")),
    };
    let orig_req_str = pjv.get("raw_request").and_then(|v| v.as_str()).unwrap_or("");
    let orig_text = pjv.get("response_text").and_then(|v| v.as_str()).unwrap_or("");
    let orig_reas = pjv.get("reasoning_content").and_then(|v| v.as_str()).unwrap_or("");
    let orig_tc = pjv
        .get("tool_calls")
        .map(canonical_json)
        .unwrap_or_else(|| "[]".into());
    let orig_lps = pjv
        .get("token_logprobs")
        .and_then(|v| v.as_arr())
        .map(|s| s.to_vec())
        .unwrap_or_default();
    let orig_resp_canon = format!(
        "{{\"reasoning_content\":{},\"text\":{},\"tool_calls\":{}}}",
        escape_json_str(orig_reas),
        escape_json_str(orig_text),
        orig_tc
    );
    let orig_resp_sha256 = sha256_hex(orig_resp_canon.as_bytes());
    let orig_lp_vals: Vec<String> = orig_lps
        .iter()
        .filter_map(|x| x.get("logprob").and_then(|v| v.as_f64()))
        .map(format_canonical_logprob)
        .collect();
    let orig_lp_sha256 = sha256_hex(orig_lp_vals.join(",").as_bytes());

    let orig_seed = extract_raw_u64_field(payload_str, "seed")
        .or_else(|| pjv.get("seed").and_then(|v| v.as_u64()));
    let orig_fp_sha = extract_record_fingerprint_sha(&raw_ledger, seq).unwrap_or_default();
    let orig_sys_fp = if orig_fp_sha.len() >= 16 {
        format!("cocoon-{}", &orig_fp_sha[..16])
    } else {
        String::new()
    };

    // Build replay request body from raw_request JSON, ensuring stream=false, resolved seed,
    // logprobs (if recorded), and optional model override.
    let replay_body = build_replay_request_body(
        orig_req_str,
        orig_seed,
        model_override.as_deref(),
        !orig_lps.is_empty(),
    );

    let parsed_url = match parse_url(&endpoint, true) {
        Ok(u) => u,
        Err(e) => return (1, format!("[cocoon-verify] REPLAY FAIL: invalid endpoint: {e}\n")),
    };
    let (status, resp_raw) = match post_json(
        &parsed_url,
        api_key.as_deref(),
        &replay_body,
        timeout_secs,
        insecure_tls,
    ) {
        Ok(x) => x,
        Err(e) => return (1, format!("[cocoon-verify] REPLAY FAIL: HTTP error: {e}\n")),
    };
    if status != 200 {
        return (
            1,
            format!(
                "[cocoon-verify] REPLAY FAIL: endpoint returned HTTP {status}: {}\n",
                &resp_raw[..resp_raw.len().min(300)]
            ),
        );
    }
    let rjv = match parse_json(&resp_raw) {
        Ok(v) => v,
        Err(e) => return (1, format!("[cocoon-verify] REPLAY FAIL: invalid response JSON: {e}\n")),
    };
    let Some(choice) = rjv.get("choices").and_then(|c| c.as_arr()).and_then(|a| a.first()) else {
        return (1, "[cocoon-verify] REPLAY FAIL: response missing choices[0]\n".into());
    };
    let msg = choice.get("message");
    let rep_text = msg.and_then(|m| m.get("content")).and_then(|v| v.as_str()).unwrap_or("");
    let rep_reas = msg.and_then(|m| m.get("reasoning_content")).and_then(|v| v.as_str()).unwrap_or("");
    let rep_tc = msg
        .and_then(|m| m.get("tool_calls"))
        .map(canonical_json)
        .unwrap_or_else(|| "[]".into());
    let rep_resp_canon = format!(
        "{{\"reasoning_content\":{},\"text\":{},\"tool_calls\":{}}}",
        escape_json_str(rep_reas),
        escape_json_str(rep_text),
        rep_tc
    );
    let rep_resp_sha256 = sha256_hex(rep_resp_canon.as_bytes());
    let rep_lp_vals: Vec<String> = choice
        .get("logprobs")
        .and_then(|l| l.get("content"))
        .and_then(|c| c.as_arr())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.get("logprob").and_then(|v| v.as_f64()))
                .map(format_canonical_logprob)
                .collect()
        })
        .unwrap_or_default();
    let rep_lp_sha256 = sha256_hex(rep_lp_vals.join(",").as_bytes());
    let rep_fp = rjv.get("system_fingerprint").and_then(|v| v.as_str()).unwrap_or("");

    let checks = evaluate_replay_checks(
        &orig_resp_sha256,
        &rep_resp_sha256,
        &orig_lp_vals,
        &orig_lp_sha256,
        &rep_lp_vals,
        &rep_lp_sha256,
        &orig_fp_sha,
        &orig_sys_fp,
        rep_fp,
        allow_fingerprint_mismatch,
    );
    let output_match = checks.output_match;
    let logprob_expected = checks.logprob_expected;
    let logprob_checked = checks.logprob_checked;
    let logprob_match = checks.logprob_match;
    let fingerprint_match = checks.fingerprint_match;
    let passed = checks.passed;

    let proof_json = format!(
        "{{\"allow_fingerprint_mismatch\":{},\"endpoint\":{},\"fingerprint_match\":{},\"ledger\":{},\"logprob_checked\":{},\"logprob_expected\":{},\"logprob_match\":{},\"orig_fingerprint\":{},\"orig_logprob_sha256\":{},\"orig_response_sha256\":{},\"output_match\":{},\"passed\":{},\"record_id\":{},\"replay_fingerprint\":{},\"replay_logprob_sha256\":{},\"replay_response_sha256\":{},\"schema\":\"cocoon-replay-proof/1\",\"seq\":{}}}",
        allow_fingerprint_mismatch,
        escape_json_str(&endpoint),
        fingerprint_match,
        escape_json_str(&ledger_path.to_string_lossy()),
        logprob_checked,
        logprob_expected,
        logprob_match,
        escape_json_str(&orig_sys_fp),
        escape_json_str(&orig_lp_sha256),
        escape_json_str(&orig_resp_sha256),
        output_match,
        passed,
        escape_json_str(&rec.record_id),
        escape_json_str(rep_fp),
        escape_json_str(&rep_lp_sha256),
        escape_json_str(&rep_resp_sha256),
        seq,
    );
    if let Some(ref op) = out_path {
        let to_write = if let Some(ref sk) = sign_key {
            match load_explicit_privkey(sk).and_then(|k| sign_evidence_json(&proof_json, &k)) {
                Ok((s, _)) => s,
                Err(e) => return (1, format!("[cocoon-verify] REPLAY SIGN ERROR: {e}\n")),
            }
        } else {
            proof_json.clone()
        };
        if let Err(e) = fs::write(op, to_write) {
            return (1, format!("[cocoon-verify] ERROR writing {}: {e}\n", op.display()));
        }
    }

    let verdict = if passed { "PASS" } else { "FAIL" };
    let msg = format!(
        "==========================================================================\n\
           COCOON-VERIFY REPLAY: {verdict}\n\
         ==========================================================================\n\
           Ledger              : {}\n\
           Record              : seq={} id={}\n\
           Replay Endpoint     : {} (fingerprint={}, orig={}, match={})\n\
           Original Resp Hash  : {}\n\
           Replayed Resp Hash  : {} (match={})\n\
           Logprob Hash Match  : {} (expected={}, checked={})\n\
         ==========================================================================\n",
        ledger_path.display(),
        seq,
        rec.record_id,
        endpoint,
        rep_fp,
        orig_sys_fp,
        fingerprint_match,
        orig_resp_sha256,
        rep_resp_sha256,
        output_match,
        logprob_match,
        logprob_expected,
        logprob_checked,
    );
    (if passed { 0 } else { 1 }, msg)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        std::process::exit(2);
    }

    match args[1].as_str() {
        "verify" => {
            if args.len() < 3 {
                print_usage();
                std::process::exit(2);
            }
            let (code, text) = run_verify_args(&args[2..]);
            if code == 0 {
                print!("{text}");
            } else {
                eprint!("{text}");
                std::process::exit(code);
            }
        }
        "replay" => {
            if args.len() < 3 {
                print_usage();
                std::process::exit(2);
            }
            let (code, text) = run_replay_args(&args[2..]);
            if code == 0 {
                print!("{text}");
            } else {
                eprint!("{text}");
                std::process::exit(code);
            }
        }
        "evidence" => {
            if args.len() < 3 {
                print_usage();
                std::process::exit(2);
            }
            let (code, text) = run_evidence_args(&args[2..]);
            if code == 0 {
                print!("{text}");
            } else {
                eprint!("{text}");
                std::process::exit(code);
            }
        }
        "verify-bundle" => {
            if args.len() < 3 {
                print_usage();
                std::process::exit(2);
            }
            let (code, text) = run_verify_bundle_args(&args[2..]);
            if code == 0 {
                print!("{text}");
            } else {
                eprint!("{text}");
                std::process::exit(code);
            }
        }
        "sign-evidence" => {
            if args.len() < 3 {
                print_usage();
                std::process::exit(2);
            }
            let (code, text) = run_sign_evidence_args(&args[2..]);
            if code == 0 {
                print!("{text}");
            } else {
                eprint!("{text}");
                std::process::exit(code);
            }
        }
        "sign-manifest" => {
            let (code, text) = run_sign_manifest_args(&args[2..]);
            if code == 0 {
                print!("{text}");
            } else {
                eprint!("{text}");
                std::process::exit(code);
            }
        }
        "verify-manifest" => {
            if args.len() < 3 {
                print_usage();
                std::process::exit(2);
            }
            let (code, text) = run_verify_manifest_args(&args[2..]);
            if code == 0 {
                print!("{text}");
            } else {
                eprint!("{text}");
                std::process::exit(code);
            }
        }
        "keygen" => {
            let mut out_priv = PathBuf::new();
            let mut out_pub = PathBuf::new();
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--out-priv" => {
                        i += 1;
                        if i < args.len() {
                            out_priv = PathBuf::from(&args[i]);
                        }
                    }
                    "--out-pub" => {
                        i += 1;
                        if i < args.len() {
                            out_pub = PathBuf::from(&args[i]);
                        }
                    }
                    "--help" | "-h" => {
                        print_usage();
                        return;
                    }
                    other => {
                        eprintln!("Unknown option: {other}");
                        std::process::exit(2);
                    }
                }
                i += 1;
            }
            if out_priv.as_os_str().is_empty() || out_pub.as_os_str().is_empty() {
                print_usage();
                std::process::exit(2);
            }
            match ecdsa_p256_generate_keypair() {
                Ok((pub65, priv96)) => {
                    if let Err(e) = fs::write(&out_priv, hex_encode(&priv96)) {
                        eprintln!("[cocoon-verify] ERROR writing private key: {e}");
                        std::process::exit(1);
                    }
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        let _ = fs::set_permissions(&out_priv, fs::Permissions::from_mode(0o600));
                    }
                    let pem = ecdsa_p256_pubkey_to_pem(&pub65);
                    if let Err(e) = fs::write(&out_pub, pem.as_bytes()) {
                        eprintln!("[cocoon-verify] ERROR writing public key: {e}");
                        std::process::exit(1);
                    }
                    println!(
                        "[cocoon-verify] Generated ECDSA P-256 keypair: priv={} pub={}",
                        out_priv.display(),
                        out_pub.display()
                    );
                }
                Err(e) => {
                    eprintln!("[cocoon-verify] KEYGEN FAILED: {e}");
                    std::process::exit(1);
                }
            }
        }
        "shred" => {
            let mut keys_dir = PathBuf::new();
            let mut subject = String::new();
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--keys-dir" => {
                        i += 1;
                        if i < args.len() {
                            keys_dir = PathBuf::from(&args[i]);
                        }
                    }
                    "--subject" => {
                        i += 1;
                        if i < args.len() {
                            subject = args[i].clone();
                        }
                    }
                    "--help" | "-h" => {
                        print_usage();
                        return;
                    }
                    other => {
                        eprintln!("Unknown option: {other}");
                        std::process::exit(2);
                    }
                }
                i += 1;
            }
            if keys_dir.as_os_str().is_empty() || subject.is_empty() {
                print_usage();
                std::process::exit(2);
            }
            match shred_subject_key(&keys_dir, &subject) {
                Ok(p) => {
                    println!(
                        "[cocoon-verify] GDPR Art. 17 Crypto-Shred complete: zeroed and removed {}",
                        p.display()
                    );
                }
                Err(e) => {
                    eprintln!("[cocoon-verify] SHRED FAILED: {e}");
                    std::process::exit(1);
                }
            }
        }
        "--help" | "-h" => print_usage(),
        other => {
            eprintln!("Unknown subcommand: {other}");
            print_usage();
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cocoon_format::crypto::{new_ulid, sha256_hex};
    use cocoon_format::record::{EngineFingerprint, RecordDraft, RecordLedger};

    fn test_fp() -> EngineFingerprint {
        EngineFingerprint {
            model_sha256: sha256_hex(b"m"),
            model_hash_scope: "test".into(),
            binary_sha256: sha256_hex(b"b"),
            engine_build_id: cocoon_format::profile::ENGINE_BUILD_ID.to_string(),
            git_dirty: false,
            numeric_profile_sha256: sha256_hex(b"p"),
            engine_version: "0.9.0-beta".into(),
            architecture: "qwen4".into(),
            quant_mode: "fp8/W8A8".into(),
            kv_dtype: "bf16".into(),
            prefill_chunk: 128,
            max_batch: 8,
            max_seq: 4096,
            tp_size: 1,
            ep_size: 1,
            spec_config: "mtp=0".into(),
            gpu: "H200".into(),
            driver: "580.178.04".into(),
            cuda: "cuda-13.0-sm_90".into(),
            batch_invariant: true,
            manifest_verified: false,
            manifest_sha256: String::new(),
            horizon_budget: -1,
            tokenizer_sha256: String::new(),
            chat_template_sha256: String::new(),
        }
    }

    #[test]
    fn strict_verifier_rejects_partial_and_truncated_ledgers_by_default() {
        let dir = std::env::temp_dir().join(format!("cocoon_verify_strict_{}", new_ulid("")));
        let mut ledger = RecordLedger::open(&dir, test_fp()).unwrap();
        for i in 0..3 {
            ledger
                .append(&RecordDraft {
                    model: "m".into(),
                    subject_id: format!("subj-{i}@example.eu"),
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 0,
                    seed: i,
                    prompt_token_ids: vec![1, 2, 3],
                    output_token_ids: vec![42],
                    token_logprobs: vec![],
                    finish_reason: "stop".into(),
                    raw_request_json: format!("{{\"i\":{i}}}"),
                    response_text: "OK".into(),
                    reasoning_text: "".into(),
                    tool_calls_json: "[]".into(),
                })
                .unwrap();
        }

        // 1. Operator-local directory (HMAC key + local checkpoint ONLY, no --pubkey / --anchor-series):
        //    A5 / Probe h1: MUST print PARTIAL (operator trust only) and exit 2 by default!
        let (code_op, out_op) = run_verify_args(&[dir.to_string_lossy().into_owned()]);
        assert_eq!(code_op, 2, "operator-local HMAC+checkpoint only must exit 2: {out_op}");
        assert!(out_op.contains("COCOON-VERIFY OFFLINE AUDIT: PARTIAL (operator trust only)"));

        // 1b. With explicit --allow-partial, operator-local check exits 0 while still labelling PARTIAL
        let (code_op_allow, out_op_allow) = run_verify_args(&[
            dir.to_string_lossy().into_owned(),
            "--allow-partial".into(),
        ]);
        assert_eq!(code_op_allow, 0, "expected --allow-partial exit 0: {out_op_allow}");
        assert!(out_op_allow.contains("PARTIAL (operator trust only)"));

        // 2. Truncate 3 -> 2 records in an isolated dir with NO key and NO checkpoint:
        //    default strict mode MUST print PARTIAL and exit non-zero (2)!
        let solo_dir = std::env::temp_dir().join(format!("cocoon_verify_solo_{}", new_ulid("")));
        fs::create_dir_all(&solo_dir).unwrap();
        let raw = fs::read_to_string(ledger.ledger_path()).unwrap();
        let cut2: String = raw.lines().take(2).collect::<Vec<_>>().join("\n");
        let cut_path = solo_dir.join("ledger.jsonl");
        fs::write(&cut_path, &cut2).unwrap();

        let (code_partial, out_partial) = run_verify_args(&[cut_path.to_string_lossy().into_owned()]);
        assert_ne!(code_partial, 0, "strict verifier must exit non-zero when HMAC/anchor unchecked");
        assert!(out_partial.contains("PARTIAL"), "expected PARTIAL verdict, got: {out_partial}");

        // 3. Explicit --allow-partial permits exit 0 while still labelling verdict PARTIAL
        let (code_allow, out_allow) = run_verify_args(&[
            cut_path.to_string_lossy().into_owned(),
            "--allow-partial".into(),
        ]);
        assert_eq!(code_allow, 0);
        assert!(out_allow.contains("PARTIAL"));

        // 4. Truncated ledger against real checkpoint -> AUDIT FAILED, exit 1
        let (code_trunc, out_trunc) = run_verify_args(&[
            cut_path.to_string_lossy().into_owned(),
            "--anchor".into(),
            ledger.checkpoint_path().to_string_lossy().into_owned(),
            "--hmac-key".into(),
            ledger.keys_dir().join("ledger_hmac.key").to_string_lossy().into_owned(),
        ]);
        assert_eq!(code_trunc, 1);
        assert!(out_trunc.contains("AUDIT FAILED"));

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&solo_dir);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn wp6_cli_appendix_a_and_pubkey_external_anchor_regeneration_regression() {
        let base = std::env::temp_dir().join(format!("cocoon_verify_wp6_{}", new_ulid("")));
        let dir = base.join("ledger");
        let ext = base.join("external");
        fs::create_dir_all(&ext).unwrap();

        let (pub65, priv96) = ecdsa_p256_generate_keypair().unwrap();
        let priv_path = ext.join("p256.priv");
        let pub_path = ext.join("p256.pub.pem");
        let anc_path = ext.join("anchors.jsonl");
        fs::write(&priv_path, hex_encode(&priv96)).unwrap();
        fs::write(&pub_path, ecdsa_p256_pubkey_to_pem(&pub65)).unwrap();

        let mut ledger = RecordLedger::open(&dir, test_fp()).unwrap();
        ledger.set_signing_key_file(&priv_path).unwrap();
        ledger.set_external_anchor_path(anc_path.clone()).unwrap();

        let request = r#"{"messages":[{"role":"user","content":"Loan application 4471: decide APPROVED or REJECTED."}]}"#;
        ledger
            .append(&RecordDraft {
                model: "m".into(),
                subject_id: "alice@example.eu".into(),
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                seed: 1,
                prompt_token_ids: vec![11, 22, 33],
                output_token_ids: vec![900],
                token_logprobs: vec![],
                finish_reason: "stop".into(),
                raw_request_json: request.into(),
                response_text: "REJECTED".into(),
                reasoning_text: "".into(),
                tool_calls_json: "[]".into(),
            })
            .unwrap();

        // Appendix A probe after GDPR shredding: 0 subject, 0 request, 0 outcome matches
        shred_subject_key(ledger.keys_dir(), "alice@example.eu").unwrap();
        let raw = fs::read_to_string(ledger.ledger_path()).unwrap();
        let v2_subj = format!("subj_{}", &sha256_hex(b"cocoon-subject-key/1|alice@example.eu")[..32]);
        let req_hash = sha256_hex(request.as_bytes());
        let resp_hash = sha256_hex(br#"{"reasoning_content":"","text":"REJECTED","tool_calls":[]}"#);
        assert!(!raw.contains(&v2_subj));
        assert!(!raw.contains(&req_hash));
        assert!(!raw.contains(&resp_hash));
        assert!(!raw.contains("alice@example.eu"));
        assert!(!raw.contains("REJECTED"));
        assert!(!raw.contains("finish_reason"));

        // CLI verify with --pubkey and --anchor-series passes even without --keys-dir or --hmac-key
        let (code_ok, out_ok) = run_verify_args(&[
            ledger.ledger_path().to_string_lossy().into_owned(),
            "--anchor".into(),
            ledger.checkpoint_path().to_string_lossy().into_owned(),
            "--pubkey".into(),
            pub_path.to_string_lossy().into_owned(),
            "--anchor-series".into(),
            anc_path.to_string_lossy().into_owned(),
        ]);
        assert_eq!(code_ok, 0, "expected pubkey+anchor-series PASS: {out_ok}");
        assert!(out_ok.contains("ECDSA P-256 Sig     : VERIFIED"));
        assert!(out_ok.contains("External Anchors    : VERIFIED (1 anchors checked)"));

        // Operator regenerates history with stolen HMAC key + own local checkpoint (Probe h1):
        // - Without --pubkey & --anchor-series, CLI MUST report PARTIAL (operator trust only), exit 2 (NEVER PASS!)
        // - With auditor --pubkey & original --anchor-series, CLI MUST reject with AUDIT FAILED, exit 1!
        let forged_dir = base.join("forged");
        let mut forged = RecordLedger::open(&forged_dir, test_fp()).unwrap();
        forged
            .append(&RecordDraft {
                model: "m".into(),
                subject_id: "alice@example.eu".into(),
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                seed: 1,
                prompt_token_ids: vec![11, 22, 33],
                output_token_ids: vec![901],
                token_logprobs: vec![],
                finish_reason: "stop".into(),
                raw_request_json: request.into(),
                response_text: "APPROVED".into(),
                reasoning_text: "".into(),
                tool_calls_json: "[]".into(),
            })
            .unwrap();
        let (code_h1, out_h1) = run_verify_args(&[forged_dir.to_string_lossy().into_owned()]);
        assert_eq!(code_h1, 2, "probe h1: forged HMAC+local checkpoint must NOT return PASS/0: {out_h1}");
        assert!(out_h1.contains("PARTIAL (operator trust only)"));

        let (code_forged, out_forged) = run_verify_args(&[
            forged_dir.to_string_lossy().into_owned(),
            "--pubkey".into(),
            pub_path.to_string_lossy().into_owned(),
            "--anchor-series".into(),
            anc_path.to_string_lossy().into_owned(),
        ]);
        assert_eq!(code_forged, 1, "regenerated ledger must fail CLI audit: {out_forged}");
        assert!(out_forged.contains("AUDIT FAILED"));

        let _ = fs::remove_dir_all(&base);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn e3_replay_and_e4_evidence_and_manifest_signing() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let base = std::env::temp_dir().join(format!("cocoon_verify_e3e4_{}", new_ulid("")));
        let dir = base.join("ledger");
        fs::create_dir_all(&base).unwrap();

        let (pub65, priv96) = ecdsa_p256_generate_keypair().unwrap();
        let priv_path = base.join("rel.key");
        let pub_path = base.join("rel.pub.pem");
        fs::write(&priv_path, hex_encode(&priv96)).unwrap();
        fs::write(&pub_path, ecdsa_p256_pubkey_to_pem(&pub65)).unwrap();

        // 1. E4 sign-evidence + evidence verify + tamper detection
        let ev_path = base.join("sample_ev.json");
        fs::write(&ev_path, r#"{"schema":"cocoon-evidence/3","metric":42.5,"git_commit":"abc"}"#).unwrap();
        let (cs, _) = run_sign_evidence_args(&[
            ev_path.to_string_lossy().into_owned(),
            "--privkey".into(),
            priv_path.to_string_lossy().into_owned(),
        ]);
        assert_eq!(cs, 0);
        let (cv, outv) = run_evidence_args(&[
            ev_path.to_string_lossy().into_owned(),
            "--pubkey".into(),
            pub_path.to_string_lossy().into_owned(),
        ]);
        assert_eq!(cv, 0, "evidence verify failed: {outv}");
        let tampered = fs::read_to_string(&ev_path).unwrap().replace("42.5", "99.9");
        fs::write(&ev_path, tampered).unwrap();
        let (ct, _) = run_evidence_args(&[
            ev_path.to_string_lossy().into_owned(),
            "--pubkey".into(),
            pub_path.to_string_lossy().into_owned(),
        ]);
        assert_eq!(ct, 1);

        // 2. A3/E4 sign-manifest + verify-manifest
        let man_path = base.join("attested_manifest.json");
        let prof_hex = sha256_hex(b"prof");
        let bid_hex = sha256_hex(b"build");
        let (cm, outm) = run_sign_manifest_args(&[
            "--privkey".into(),
            priv_path.to_string_lossy().into_owned(),
            "--profile".into(),
            prof_hex,
            "--build-id".into(),
            bid_hex,
            "--evidence".into(),
            ev_path.to_string_lossy().into_owned(),
            "--out".into(),
            man_path.to_string_lossy().into_owned(),
        ]);
        assert_eq!(cm, 0, "sign-manifest failed: {outm}");
        let (cvm, outvm) = run_verify_manifest_args(&[
            man_path.to_string_lossy().into_owned(),
            "--pubkey".into(),
            pub_path.to_string_lossy().into_owned(),
        ]);
        assert_eq!(cvm, 0, "verify-manifest failed: {outvm}");

        // 3. E3 replay: exact match PASS + divergent response FAIL
        let mut ledger = RecordLedger::open(&dir, test_fp()).unwrap();
        ledger
            .append(&RecordDraft {
                model: "sparkle2".into(),
                subject_id: "bob@example.eu".into(),
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                seed: 7,
                prompt_token_ids: vec![1, 2, 3],
                output_token_ids: vec![42],
                token_logprobs: vec![],
                finish_reason: "stop".into(),
                raw_request_json: r#"{"model":"sparkle2","messages":[{"role":"user","content":"Approve?"}],"temperature":0.0}"#.into(),
                response_text: "APPROVED".into(),
                reasoning_text: String::new(),
                tool_calls_json: "[]".into(),
            })
            .unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let orig_sys_fp = format!("cocoon-{}", &test_fp().fingerprint_sha256()[..16]);
        let server_th = std::thread::spawn(move || {
            for reply_text in ["APPROVED", "REJECTED"] {
                let (mut sock, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf);
                let body = format!(
                    r#"{{"system_fingerprint":"{orig_sys_fp}","choices":[{{"message":{{"content":"{reply_text}"}}}}]}}"#
                );
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                sock.write_all(resp.as_bytes()).unwrap();
            }
        });

        let proof_path = base.join("replay_proof.json");
        let (cr1, outr1) = run_replay_args(&[
            dir.to_string_lossy().into_owned(),
            "--seq".into(),
            "0".into(),
            "--endpoint".into(),
            format!("http://127.0.0.1:{port}"),
            "--out".into(),
            proof_path.to_string_lossy().into_owned(),
            "--sign-key".into(),
            priv_path.to_string_lossy().into_owned(),
        ]);
        assert_eq!(cr1, 0, "replay PASS failed: {outr1}");
        assert!(outr1.contains("COCOON-VERIFY REPLAY: PASS"));
        let (cvp, _) = run_evidence_args(&[
            proof_path.to_string_lossy().into_owned(),
            "--pubkey".into(),
            pub_path.to_string_lossy().into_owned(),
        ]);
        assert_eq!(cvp, 0);

        let (cr2, outr2) = run_replay_args(&[
            dir.to_string_lossy().into_owned(),
            "--seq".into(),
            "0".into(),
            "--endpoint".into(),
            format!("http://127.0.0.1:{port}"),
        ]);
        assert_eq!(cr2, 1, "replay FAIL expected: {outr2}");
        assert!(outr2.contains("COCOON-VERIFY REPLAY: FAIL"));
        server_th.join().unwrap();

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn replay_logprob_canonical_neg_zero() {
        assert_eq!(format_canonical_logprob(-0.0), "0.000000");
        assert_eq!(format_canonical_logprob(0.0), "0.000000");
        assert_eq!(format_canonical_logprob(-1e-8), "0.000000");
        assert_eq!(format_canonical_logprob(-1e-6), "-0.000001");
    }

    #[test]
    fn replay_restores_seed_fails_missing_logprobs_and_enforces_fingerprint() {
        // 1. Exact u64 seed restored into replay request when absent from raw_request
        let big_seed: u64 = 9_007_199_254_740_993; // > 2^53 (would lose precision in f64)
        let payload = format!(r#"{{"raw_request":"{{}}","seed":{big_seed},"token_logprobs":[]}}"#);
        assert_eq!(extract_raw_u64_field(&payload, "seed"), Some(big_seed));
        let req = build_replay_request_body(
            r#"{"model":"sparkle2","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
            Some(big_seed),
            None,
            true,
        );
        assert!(req.contains(&format!("\"seed\":{big_seed}")), "got: {req}");
        assert!(req.contains("\"stream\":false"), "got: {req}");
        assert!(req.contains("\"logprobs\":true"), "got: {req}");
        // Existing explicit seed is preserved
        let req_keep = build_replay_request_body(
            r#"{"model":"m","seed":42}"#,
            Some(99),
            None,
            false,
        );
        assert!(req_keep.contains("\"seed\":42"), "got: {req_keep}");
        assert!(!req_keep.contains("\"seed\":99"), "got: {req_keep}");

        // 2. Missing replay logprobs when ledger recorded expected logprobs MUST FAIL
        let c_missing_lp = evaluate_replay_checks(
            "resp_sha",
            "resp_sha",
            &["-0.100000".into()],
            "lp_sha",
            &[],
            "empty_sha",
            "0123456789abcdef0123456789abcdef",
            "cocoon-0123456789abcdef",
            "cocoon-0123456789abcdef",
            false,
        );
        assert!(c_missing_lp.logprob_expected);
        assert!(!c_missing_lp.logprob_checked);
        assert!(!c_missing_lp.logprob_match);
        assert!(!c_missing_lp.passed);

        // 3. Fingerprint mismatch MUST FAIL by default, PASS only with explicit allow_fingerprint_mismatch
        let c_fp_fail = evaluate_replay_checks(
            "resp_sha",
            "resp_sha",
            &[],
            "empty_sha",
            &[],
            "empty_sha",
            "0123456789abcdef0123456789abcdef",
            "cocoon-0123456789abcdef",
            "cocoon-deadbeefdeadbeef",
            false,
        );
        assert!(!c_fp_fail.fingerprint_match);
        assert!(!c_fp_fail.passed);

        let c_fp_allow = evaluate_replay_checks(
            "resp_sha",
            "resp_sha",
            &[],
            "empty_sha",
            &[],
            "empty_sha",
            "0123456789abcdef0123456789abcdef",
            "cocoon-0123456789abcdef",
            "cocoon-deadbeefdeadbeef",
            true,
        );
        assert!(!c_fp_allow.fingerprint_match);
        assert!(c_fp_allow.passed);
    }

    #[test]
    fn replay_cli_restores_seed_and_requires_matching_fingerprint_by_default() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use cocoon_format::record::TokenLogprobRecord;

        let base = std::env::temp_dir().join(format!("cocoon_verify_replay_fix_{}", new_ulid("")));
        let dir = base.join("ledger");
        let fp = test_fp();
        let orig_sys_fp = format!("cocoon-{}", &fp.fingerprint_sha256()[..16]);
        let mut ledger = RecordLedger::open(&dir, fp).unwrap();
        ledger
            .append(&RecordDraft {
                model: "sparkle2".into(),
                subject_id: "bob@example.eu".into(),
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                seed: 777,
                prompt_token_ids: vec![1, 2, 3],
                output_token_ids: vec![42],
                token_logprobs: vec![TokenLogprobRecord {
                    token_id: 42,
                    logprob: -0.25,
                    top_logprobs: vec![(42, -0.25)],
                }],
                finish_reason: "stop".into(),
                raw_request_json: r#"{"model":"sparkle2","messages":[{"role":"user","content":"Approve?"}]}"#.into(),
                response_text: "APPROVED".into(),
                reasoning_text: String::new(),
                tool_calls_json: "[]".into(),
            })
            .unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let orig_fp_clone = orig_sys_fp.clone();
        let server_th = std::thread::spawn(move || {
            let responses = [
                // 1. Matching fp + matching logprobs -> PASS
                format!(
                    r#"{{"system_fingerprint":"{orig_fp_clone}","choices":[{{"message":{{"content":"APPROVED"}},"logprobs":{{"content":[{{"logprob":-0.25}}]}}}}]}}"#
                ),
                // 2. Matching fp + MISSING logprobs -> FAIL
                format!(
                    r#"{{"system_fingerprint":"{orig_fp_clone}","choices":[{{"message":{{"content":"APPROVED"}}}}]}}"#
                ),
                // 3. Mismatched fp + matching logprobs -> FAIL by default
                r#"{"system_fingerprint":"cocoon-0000000000000000","choices":[{"message":{"content":"APPROVED"},"logprobs":{"content":[{"logprob":-0.25}]}}]}"#.to_string(),
                // 4. Mismatched fp + matching logprobs + --allow-fingerprint-mismatch -> PASS
                r#"{"system_fingerprint":"cocoon-0000000000000000","choices":[{"message":{"content":"APPROVED"},"logprobs":{"content":[{"logprob":-0.25}]}}]}"#.to_string(),
            ];
            let mut seen_bodies = Vec::new();
            for body in responses {
                let (mut sock, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let n = sock.read(&mut buf).unwrap_or(0);
                seen_bodies.push(String::from_utf8_lossy(&buf[..n]).into_owned());
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                sock.write_all(resp.as_bytes()).unwrap();
            }
            seen_bodies
        });

        let endpoint = format!("http://127.0.0.1:{port}");
        let (c1, o1) = run_replay_args(&[dir.to_string_lossy().into_owned(), "--seq".into(), "0".into(), "--endpoint".into(), endpoint.clone()]);
        assert_eq!(c1, 0, "expected PASS: {o1}");

        let (c2, o2) = run_replay_args(&[dir.to_string_lossy().into_owned(), "--seq".into(), "0".into(), "--endpoint".into(), endpoint.clone()]);
        assert_eq!(c2, 1, "expected FAIL on missing logprobs: {o2}");
        assert!(o2.contains("Logprob Hash Match  : false (expected=true, checked=false)"), "got: {o2}");

        let (c3, o3) = run_replay_args(&[dir.to_string_lossy().into_owned(), "--seq".into(), "0".into(), "--endpoint".into(), endpoint.clone()]);
        assert_eq!(c3, 1, "expected FAIL on fingerprint mismatch: {o3}");

        let (c4, o4) = run_replay_args(&[
            dir.to_string_lossy().into_owned(),
            "--seq".into(),
            "0".into(),
            "--endpoint".into(),
            endpoint,
            "--allow-fingerprint-mismatch".into(),
        ]);
        assert_eq!(c4, 0, "expected PASS with --allow-fingerprint-mismatch: {o4}");

        let bodies = server_th.join().unwrap();
        assert!(bodies[0].contains("\"seed\":777"), "replay request did not restore seed: {}", bodies[0]);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn phase_a_pinned_release_pubkey_parses() {
        // Default pinned release pubkey parses cleanly on every OS (including macOS) as 65-byte uncompressed P-256
        let (pinned_pk, src_lbl) = load_pubkey_or_pinned(None).expect("pinned pubkey must parse");
        assert_eq!(src_lbl, "pinned");
        assert_eq!(pinned_pk[0], 0x04);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn phase_a_pinned_release_pubkey_and_offline_bundle_verification() {
        // 1. Default pinned release pubkey parses cleanly as a 65-byte uncompressed P-256 point
        let (pinned_pk, src_lbl) = load_pubkey_or_pinned(None).expect("pinned pubkey must parse");
        assert_eq!(src_lbl, "pinned");
        assert_eq!(pinned_pk[0], 0x04);

        // 2. Ephemeral offline keypair: sign evidence + release bundle -> verify PASS, tamper FAIL, wrong (pinned) key FAIL
        let (pub65, priv96) = ecdsa_p256_generate_keypair().expect("p256 keygen");
        let pub_pem = ecdsa_p256_pubkey_to_pem(&pub65);
        let base = std::env::temp_dir().join(format!("hive_verify_phase_a_{}", new_ulid("")));
        fs::create_dir_all(&base).unwrap();

        let pub_p = base.join("ephemeral.pub.pem");
        fs::write(&pub_p, &pub_pem).unwrap();

        let ev_raw = r#"{"schema":"cocoon-evidence/3","metric":100.0,"kl":0.00005,"mismatches":0}"#;
        let (signed_ev, _) = sign_evidence_json(ev_raw, &priv96).expect("sign evidence");
        let ev_p = base.join("ev.json");
        fs::write(&ev_p, &signed_ev).unwrap();

        let (c_ok, o_ok) = run_evidence_args(&[
            ev_p.to_string_lossy().into_owned(),
            "--pubkey".into(),
            pub_p.to_string_lossy().into_owned(),
        ]);
        assert_eq!(c_ok, 0, "valid signed evidence must pass: {o_ok}");

        // Reject under pinned key (different key)
        let (c_wrong, _) = run_evidence_args(&[ev_p.to_string_lossy().into_owned()]);
        assert_eq!(c_wrong, 1, "evidence signed by non-pinned key must fail default pinned check");

        // Reject tampered evidence
        let tampered_p = base.join("ev_tampered.json");
        fs::write(&tampered_p, signed_ev.replace("\"mismatches\":0", "\"mismatches\":1")).unwrap();
        let (c_tamper, _) = run_evidence_args(&[
            tampered_p.to_string_lossy().into_owned(),
            "--pubkey".into(),
            pub_p.to_string_lossy().into_owned(),
        ]);
        assert_eq!(c_tamper, 1, "tampered evidence must fail closed");

        // Signed release bundle manifest + file hash check
        let payload_p = base.join("artifact.txt");
        fs::write(&payload_p, b"deterministic-release-artifact\n").unwrap();
        let art_sha = sha256_hex(b"deterministic-release-artifact\n");
        let bundle_unsigned = format!(
            r#"{{"schema":"hive-release-bundle/1","brand":"kvark-cocoon","release_version":"v1.0.0-rc1","files":{{"artifact.txt":{{"sha256":"{art_sha}","bytes":31}}}}}}"#
        );
        let (signed_bundle, _) = sign_evidence_json(&bundle_unsigned, &priv96).expect("sign bundle");
        let bundle_p = base.join("release_bundle_sig.json");
        fs::write(&bundle_p, &signed_bundle).unwrap();

        let (bc_ok, bo_ok) = run_verify_bundle_args(&[
            bundle_p.to_string_lossy().into_owned(),
            "--root".into(),
            base.to_string_lossy().into_owned(),
            "--pubkey".into(),
            pub_p.to_string_lossy().into_owned(),
        ]);
        assert_eq!(bc_ok, 0, "valid release bundle must pass: {bo_ok}");

        // Tamper artifact on disk -> verify-bundle MUST fail closed!
        fs::write(&payload_p, b"tampered-release-artifact\n").unwrap();
        let (bc_bad, _) = run_verify_bundle_args(&[
            bundle_p.to_string_lossy().into_owned(),
            "--root".into(),
            base.to_string_lossy().into_owned(),
            "--pubkey".into(),
            pub_p.to_string_lossy().into_owned(),
        ]);
        assert_eq!(bc_bad, 1, "tampered file in release bundle must fail closed");

        let _ = fs::remove_dir_all(&base);
    }
}
