//! Resolved numeric profile (`NumericProfile`), build identity (`engine_build_id`),
//! environment-variable registry, and signed external attested manifest (WP-3, A2, A3).
//!
//! Every choice that can alter output bits is resolved once at engine startup into
//! a [`NumericProfile`], canonically serialized, and hashed with SHA-256 into
//! `numeric_profile_sha256`. Build identity (`engine_build_id`) binds git commit,
//! dirty state, and workspace source tree independently of `numeric_profile_sha256`.
//! All reported metadata (`batch_invariant`, `kv_dtype`, `quant_mode`, `driver`,
//! `cuda`, `engine_build_id`, `git_dirty`) is derived rather than hardcoded.

use crate::crypto::{
    ecdsa_p256_parse_pubkey, ecdsa_p256_pubkey_to_spki_der, ecdsa_p256_public_from_private,
    ecdsa_p256_sign, ecdsa_p256_verify, hex_decode, hex_encode, sha256_hex,
};
use crate::json::{escape_json_str, parse_json, JsonValue};
use std::collections::BTreeMap;
use std::path::Path;

/// Compile-time git commit hash (`40` hex chars) or `"unknown"`.
pub const ENGINE_GIT_COMMIT: &str = env!("COCOON_GIT_COMMIT");
/// Compile-time dirty-tree flag (`true` if uncommitted changes or git unavailable).
pub const ENGINE_GIT_DIRTY: bool = match option_env!("COCOON_GIT_DIRTY") {
    Some(s) => matches!(s.as_bytes(), b"true"),
    None => true,
};
/// Compile-time deterministic SHA-256 of Cargo.toml, Cargo.lock, and crates/**/*.rs.
pub const ENGINE_SOURCE_TREE_SHA256: &str = env!("COCOON_SOURCE_TREE_SHA256");
/// Compile-time build identity: `sha256(git_commit || "|" || dirty_flag || "|" || source_tree_sha256)`.
pub const ENGINE_BUILD_ID: &str = env!("COCOON_ENGINE_BUILD_ID");

/// Schema tag for externally signed `attested_manifest.json`.
pub const ATTESTED_MANIFEST_SCHEMA: &str = "cocoon-attested-manifest/1";

/// Embedded ECDSA P-256 SPKI public key used to verify external `attested_manifest.json` files.
/// The corresponding private signing key is held outside the repository.
pub const RELEASE_MANIFEST_PUBKEY_PEM: &str = "\
-----BEGIN PUBLIC KEY-----\n\
MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEE70RyuSOg/IOPRks5f5yBFNckOvK\n\
DeMp4Le2k4Gkt+u76ChRW+SeeK56Wj8zPOUSLQG/hS1HuEjko96Zr4qBTw==\n\
-----END PUBLIC KEY-----\n";

/// True only when a build originates from a known 40-hex commit with a clean working tree.
pub fn build_identity_is_clean(git_commit: &str, git_dirty: bool) -> bool {
    !git_dirty
        && git_commit.len() == 40
        && git_commit.bytes().all(|b| b.is_ascii_hexdigit())
}

/// True only when this compiled binary originates from a clean git commit.
pub fn current_build_is_clean() -> bool {
    build_identity_is_clean(ENGINE_GIT_COMMIT, ENGINE_GIT_DIRTY)
}

/// Named execution profile controlling kernel selection and segmentation policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProfileMode {
    /// Fixed invariant kernel family across batch sizes, canonical 64-token prefill
    /// segmentation, and `mtp_depth == 0` unless overridden.
    Attested,
    /// Throughput-oriented heuristics (allows small-batch kernel specialization,
    /// non-canonical SRPT prefill packing, and speculative decoding). Reports
    /// `batch_invariant = false`.
    Fast,
}

impl ProfileMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Attested => "attested",
            Self::Fast => "fast",
        }
    }

    pub fn is_attested(self) -> bool {
        matches!(self, Self::Attested)
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "attested" | "invariant" => Some(Self::Attested),
            "fast" | "auto" => Some(Self::Fast),
            _ => None,
        }
    }

    /// Resolve profile mode from process environment variables once at startup.
    ///
    /// Precedence:
    /// 1. `COCOON_PROFILE_MODE` (`attested` or `fast`)
    /// 2. Legacy `COCOON_BATCH_INVARIANT_64` / `COCOON_FORCE_TC` (`0`/`false` -> `Fast`, `1`/`true` -> `Attested`)
    /// 3. Default: `ProfileMode::Attested`
    pub fn from_env() -> Self {
        if let Ok(v) = std::env::var("COCOON_PROFILE_MODE") {
            if let Some(m) = Self::from_str_opt(&v) {
                return m;
            }
        }
        for key in ["COCOON_BATCH_INVARIANT_64", "COCOON_FORCE_TC"] {
            if let Ok(v) = std::env::var(key) {
                match v.trim().to_ascii_lowercase().as_str() {
                    "0" | "false" => return Self::Fast,
                    "1" | "true" => return Self::Attested,
                    _ => {}
                }
            }
        }
        Self::Attested
    }
}

/// Classification of `COCOON_*` environment variables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnvVarClass {
    /// Operational, security, memory-sizing, or telemetry switches that do not
    /// alter floating-point arithmetic. Allowed under `--attested`.
    Operational,
    /// Documented switches that can change kernel selection, precision, or
    /// output bits. Folded into `NumericProfile::active_env_overrides`.
    Numerics,
    /// Experimental or ablation switches. Folded into `active_env_overrides`
    /// and rejected under `--attested`.
    Experimental,
    /// Unrecognized `COCOON_*` variable. Folded into `active_env_overrides`
    /// and rejected under `--attested`.
    Unknown,
}

/// Classify a `COCOON_*` environment variable name.
pub fn classify_cocoon_env(name: &str) -> EnvVarClass {
    match name {
        // Operational / security / telemetry / memory residency switches
        "COCOON_ADMIN_KEY"
        | "COCOON_API_KEY"
        | "COCOON_ATTESTED_MANIFEST"
        | "COCOON_BATCH_WAIT_MS"
        | "COCOON_CHECKPOINT_SIGNING_KEY"
        | "COCOON_CORS_ORIGIN"
        | "COCOON_CUDA_GRAPHS"
        | "COCOON_DIRECT_IO"
        | "COCOON_FORCE_SINGLE_SEQ"
        | "COCOON_CPU_MOE_SPIN_US"
        | "COCOON_CPU_MOE_THREADS"
        | "COCOON_DECODE_PROF"
        | "COCOON_DSV41_DIR"
        | "COCOON_DSV41_FIXTURE_DIR"
        | "COCOON_EP_TCP"
        | "COCOON_EP_TP"
        | "COCOON_EXTERNAL_ANCHOR_LOG"
        | "COCOON_HYBRID_DUAL_16THS"
        | "COCOON_HYBRID_DUAL_MIN_M"
        | "COCOON_HYBRID_MIN_M"
        | "COCOON_HYBRID_PROFILE"
        | "COCOON_IO_THREADS"
        | "COCOON_KV_BLOCKS"
        | "COCOON_KV_HEADROOM_MIB"
        | "COCOON_KV_PREFIX"
        | "COCOON_LAZY_RAM"
        | "COCOON_MAX_BATCH"
        | "COCOON_MMAP_STANDBY"
        | "COCOON_NO_CPU_MOE"
        | "COCOON_NO_CUDA_GRAPHS"
        | "COCOON_NO_GRAPH"
        | "COCOON_NO_HOT_PRIOR"
        | "COCOON_NO_HYBRID_MAILBOX"
        | "COCOON_NO_MAPPED_MOE"
        | "COCOON_NO_WARMUP_GRAPHS"
        | "COCOON_NVME_DIRECT"
        | "COCOON_NVME_PENALTY"
        | "COCOON_OLMOE_DIR"
        | "COCOON_OS_CACHE_SLOTS"
        | "COCOON_PIN_RAM_GIB"
        | "COCOON_PLE_RAM"
        | "COCOON_PLE_VRAM"
        | "COCOON_PP_ALLOW_P2P"
        | "COCOON_PP_GPUS"
        | "COCOON_PREFETCH_K"
        | "COCOON_PREFETCH_LOOKAHEAD"
        | "COCOON_PREFETCH_MAX"
        | "COCOON_PREFILL_WAVE_CAP"
        | "COCOON_PREFIX_ENTRIES"
        | "COCOON_PROFILE"
        | "COCOON_PROFILE_DETAIL"
        | "COCOON_Q38_PROF"
        | "COCOON_RDMA_DEV"
        | "COCOON_CHUNKED_ROPE"
        | "HIVE_CHUNKED_ROPE"
        | "COCOON_LOG_FORMAT"
        | "HIVE_LOG_FORMAT"
        | "COCOON_RDMA_GID"
        | "COCOON_RECORD_HMAC_KEY"
        | "COCOON_SAM_DRAFT"
        | "COCOON_SAM_MIN_AVAIL"
        | "COCOON_SAM_MIN_LEN"
        | "COCOON_SAVE_CMAP"
        | "COCOON_STANDBY_MMAP"
        | "COCOON_STANDBY_SLOTS"
        | "COCOON_SVILA_GUIDED"
        | "COCOON_SVILA_HOT_MIB"
        | "COCOON_SVILA_MAX_BATCH"
        | "COCOON_SVILA_SELECT"
        | "COCOON_SVILA_STATS"
        | "HIVE_SVILA_GUIDED"
        | "HIVE_SVILA_HOT_MIB"
        | "HIVE_SVILA_MAX_BATCH"
        | "HIVE_SVILA_SELECT"
        | "HIVE_SVILA_STATS"
        | "COCOON_TEST_BB"
        | "COCOON_TP_GPUS"
        | "COCOON_UNIFIED"
        | "COCOON_VRAM_BACKFILL"
        | "COCOON_VRAM_BUDGET_MIB"
        | "COCOON_VRAM_HEADROOM_MIB" => EnvVarClass::Operational,

        // Documented numerics-affecting switches
        "COCOON_BATCH_INVARIANT_64"
        | "COCOON_DENSE"
        | "COCOON_FORCE_SM80_FP8"
        | "COCOON_FORCE_TC"
        | "COCOON_FP8_ACT_GRAN"
        | "COCOON_FP8_SCALAR"
        | "COCOON_FP8_W8A16"
        | "COCOON_GDN_C32"
        | "COCOON_GDN_SEQ"
        | "COCOON_GDN_STATE_BF16"
        | "COCOON_GDN_STATE_F32"
        | "COCOON_GEMMA4_DENSE"
        | "COCOON_BF16_OUT_BN"
        | "COCOON_BF16_OUT_SK"
        | "COCOON_HC_BN"
        | "COCOON_GPU_INDEXER"
        | "COCOON_GQA_V1"
        | "COCOON_INKLING2_EFFORT"
        | "COCOON_KV_BF16"
        | "COCOON_KV_FP8"
        | "COCOON_KV_SPLITS"
        | "COCOON_MONOMOE"
        | "COCOON_NO_MONOMOE"
        | "COCOON_NO_PDL"
        | "COCOON_PREFILL_CHUNK"
        | "COCOON_PROFILE_MODE"
        | "COCOON_SVILA"
        | "HIVE_SVILA"
        | "COCOON_Q4_DENSE"
        | "COCOON_QWEN38_DENSE"
        | "COCOON_QWEN38_MTP"
        | "COCOON_QWEN4_DENSE"
        | "COCOON_DFLASH2_DIR"
        | "COCOON_DFLASH2_GOVERNOR"
        | "COCOON_DFLASH2_PREC"
        | "COCOON_DFLASH2_HEAD"
        | "COCOON_DFLASH2_DRAFT_VOCAB"
        | "COCOON_QWEN4_FP8_DENSE"
        | "COCOON_QWEN4_MXF4_DENSE"
        | "COCOON_QWEN4_MTP"
        | "COCOON_HYBRID_I32"
        | "COCOON_SM86_S8TC_PREFILL"
        | "COCOON_SM86_S8TC_V2"
        | "COCOON_SM89_S8TC_V2"
        | "COCOON_SM120_FP8_KTREE"
        | "COCOON_THINKING_ANSWER_RESERVE"
        | "COCOON_THINK_BUDGET" => EnvVarClass::Numerics,

        // Experimental / ablation / dev-override switches (rejected by --attested)
        "COCOON_4NB_SPLITK"
        | "COCOON_8NB_MOE"
        | "COCOON_ALLOW_UNATTESTED_DEV"
        | "COCOON_BATCH_EPS"
        | "COCOON_DECODE_FUSE_MOE"
        | "COCOON_DECODE_NO_RTB"
        | "COCOON_DSPARK_BLOCK"
        | "COCOON_DSPARK_CONF"
        | "COCOON_DSPARK_EPS"
        | "COCOON_DSPARK_NO_NVME"
        | "COCOON_DSPARK_TOPK"
        | "COCOON_DSPARK_VRAM_ONLY"
        | "COCOON_DSPARK_VRAM_SLOTS"
        | "COCOON_EARLY_PRED_DMA"
        | "COCOON_GDN_F32_V4"
        | "COCOON_GROUPED_MOE"
        | "COCOON_GROUPED_RAM"
        | "COCOON_HC_NO_64X128"
        | "COCOON_HC_H_F32"
        | "COCOON_HC_XN_F32"
        | "COCOON_LOOKAHEAD_MAX"
        | "COCOON_MID_MASS_KEEP"
        | "COCOON_MID_MIN_K"
        | "COCOON_MOE_FUSED_SWQ"
        | "COCOON_MOE_NO_TILED"
        | "COCOON_MOE_TMP_F32"
        | "COCOON_MQA_MODE"
        | "COCOON_NO_SHARED_SPLIT"
        | "COCOON_PRED_DMA_MAX"
        | "COCOON_PRED_DMA_SOLO"
        | "COCOON_QUANT_F32"
        | "COCOON_ALLOW_BF16_AB_PREFILL"
        | "COCOON_SM120_FAST4"
        | "COCOON_SM120_FAST5"
        | "COCOON_SM120_FAST6"
        | "COCOON_SM120_FAST7"
        | "COCOON_SM120_FAST8"
        | "COCOON_SM120_FAST9"
        | "COCOON_SM120_FAST10"
        | "COCOON_SM120_FAST11"
        | "COCOON_SM120_FAST12"
        | "COCOON_SM120_FAST13"
        | "COCOON_SM120_FAST14"
        | "COCOON_SM120_FAST15"
        | "COCOON_SM120_FP8_BM8"
        | "COCOON_SM120_MOE_CANON_DECODE"
        | "COCOON_FORCE_CPU_MOE"
        | "COCOON_ADA_BM32_PREFILL"
        | "COCOON_HC_SK8"
        | "COCOON_MOE_TILED"
        | "COCOON_HYBRID_MAX_M"
        | "COCOON_DFLASH2_ADAPTIVE_K"
        | "COCOON_SM120_INT8TC_PREFILL"
        | "COCOON_SM120_MXF4_DECODE"
        | "COCOON_SM120_MXF4_MOE_PREFILL"
        | "COCOON_SOLO_W2_MODE"
        | "COCOON_WGMMA_2WG"
        | "COCOON_WGMMA_2WG128"
        | "COCOON_WGMMA_FLASH_OFF"
        | "COCOON_WOB_8NB" => EnvVarClass::Experimental,

        _ => EnvVarClass::Unknown,
    }
}

/// Collect all set `COCOON_*` variables that can affect numeric output bits.
pub fn collect_numerics_env_from<I, K, V>(vars: I) -> BTreeMap<String, String>
where
    I: IntoIterator<Item = (K, V)>,
    K: Into<String>,
    V: Into<String>,
{
    let mut out = BTreeMap::new();
    for (k, v) in vars {
        let ks = k.into();
        if !ks.starts_with("COCOON_")
            && !ks.starts_with("HIVE_SVILA")
            && ks != "HIVE_CHUNKED_ROPE"
            && ks != "HIVE_LOG_FORMAT"
        {
            continue;
        }
        match classify_cocoon_env(&ks) {
            EnvVarClass::Numerics | EnvVarClass::Experimental | EnvVarClass::Unknown => {
                out.insert(ks, v.into());
            }
            EnvVarClass::Operational => {}
        }
    }
    out
}

pub fn collect_numerics_env() -> BTreeMap<String, String> {
    collect_numerics_env_from(std::env::vars())
}

/// Collect all set `COCOON_*` variables (for evidence JSON provenance).
pub fn collect_all_cocoon_env() -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for (k, v) in std::env::vars() {
        if !k.starts_with("COCOON_")
            && !k.starts_with("HIVE_SVILA")
            && k != "HIVE_CHUNKED_ROPE"
            && k != "HIVE_LOG_FORMAT"
        {
            continue;
        }
        // Redact authentication secrets if ever serialized
        if matches!(
            k.as_str(),
            "COCOON_API_KEY" | "COCOON_ADMIN_KEY" | "COCOON_RECORD_HMAC_KEY"
        ) {
            out.insert(k, "[redacted]".into());
        } else {
            out.insert(k, v);
        }
    }
    out
}

/// Validate environment variables for `--attested` startup.
/// Rejects any `Experimental` or `Unknown` `COCOON_*` variable.
pub fn validate_attested_env_from<I, K, V>(vars: I) -> Result<(), Vec<String>>
where
    I: IntoIterator<Item = (K, V)>,
    K: Into<String>,
    V: Into<String>,
{
    let mut rejected = Vec::new();
    for (k, _) in vars {
        let ks = k.into();
        if !ks.starts_with("COCOON_")
            && !ks.starts_with("HIVE_SVILA")
            && ks != "HIVE_CHUNKED_ROPE"
            && ks != "HIVE_LOG_FORMAT"
        {
            continue;
        }
        match classify_cocoon_env(&ks) {
            EnvVarClass::Experimental => rejected.push(format!("{ks} (experimental)")),
            EnvVarClass::Unknown => rejected.push(format!("{ks} (unknown)")),
            EnvVarClass::Operational | EnvVarClass::Numerics => {}
        }
    }
    rejected.sort();
    if rejected.is_empty() {
        Ok(())
    } else {
        Err(rejected)
    }
}

pub fn validate_attested_env() -> Result<(), Vec<String>> {
    validate_attested_env_from(std::env::vars())
}

/// One attested release entry inside an externally signed `attested_manifest.json` (A3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttestedManifestEntry {
    pub numeric_profile_sha256: String,
    pub engine_build_id: String,
    pub evidence_files: BTreeMap<String, String>,
}

fn canonical_manifest_payload(issued_utc: &str, entries: &[AttestedManifestEntry]) -> String {
    let mut out = "{\"entries\":[".to_string();
    for (idx, e) in entries.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"engine_build_id\":{},\"evidence_files\":{},\"numeric_profile_sha256\":{}}}",
            escape_json_str(&e.engine_build_id),
            serialize_string_map(&e.evidence_files),
            escape_json_str(&e.numeric_profile_sha256),
        ));
    }
    out.push_str(&format!(
        "],\"issued_utc\":{},\"schema\":{}}}",
        escape_json_str(issued_utc),
        escape_json_str(ATTESTED_MANIFEST_SCHEMA),
    ));
    out
}

fn manifest_signing_message(issued_utc: &str, entries: &[AttestedManifestEntry]) -> Vec<u8> {
    format!(
        "{ATTESTED_MANIFEST_SCHEMA}|{}",
        canonical_manifest_payload(issued_utc, entries)
    )
    .into_bytes()
}

/// Sign an external `attested_manifest.json` using a 96-byte ECDSA P-256 private key blob (`X||Y||D`).
pub fn sign_attested_manifest(
    entries: &[AttestedManifestEntry],
    issued_utc: &str,
    priv96: &[u8; 96],
) -> Result<String, String> {
    let pub_xy = ecdsa_p256_public_from_private(priv96);
    let spki = ecdsa_p256_pubkey_to_spki_der(&pub_xy);
    let pub_sha = sha256_hex(&spki);
    let msg = manifest_signing_message(issued_utc, entries);
    let sig = ecdsa_p256_sign(priv96, &msg)?;
    let sig_hex = hex_encode(&sig);

    let mut entries_json = String::from("[");
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            entries_json.push(',');
        }
        entries_json.push_str(&format!(
            "\n    {{\"numeric_profile_sha256\":{},\"engine_build_id\":{},\"evidence_files\":{}}}",
            escape_json_str(&e.numeric_profile_sha256),
            escape_json_str(&e.engine_build_id),
            serialize_string_map(&e.evidence_files),
        ));
    }
    if !entries.is_empty() {
        entries_json.push('\n');
        entries_json.push_str("  ");
    }
    entries_json.push(']');

    Ok(format!(
        "{{\n  \"schema\": {},\n  \"issued_utc\": {},\n  \"entries\": {},\n  \"signer_pubkey_sha256\": {},\n  \"ecdsa_p256_sig_hex\": {}\n}}\n",
        escape_json_str(ATTESTED_MANIFEST_SCHEMA),
        escape_json_str(issued_utc),
        entries_json,
        escape_json_str(&pub_sha),
        escape_json_str(&sig_hex),
    ))
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Parse and cryptographically verify a signed `attested_manifest.json` against `pubkey_pem_or_hex`.
pub fn verify_attested_manifest_json(
    raw_json: &str,
    pubkey_pem_or_hex: &str,
) -> Result<Vec<AttestedManifestEntry>, String> {
    let val = parse_json(raw_json).map_err(|e| format!("invalid manifest JSON: {e}"))?;
    let schema = val
        .get("schema")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "manifest missing 'schema'".to_string())?;
    if schema != ATTESTED_MANIFEST_SCHEMA {
        return Err(format!(
            "unsupported manifest schema '{schema}', expected '{ATTESTED_MANIFEST_SCHEMA}'"
        ));
    }
    let issued_utc = val
        .get("issued_utc")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "manifest missing 'issued_utc'".to_string())?;
    let signer_sha = val
        .get("signer_pubkey_sha256")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "manifest missing 'signer_pubkey_sha256'".to_string())?;
    let sig_hex = val
        .get("ecdsa_p256_sig_hex")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "manifest missing 'ecdsa_p256_sig_hex'".to_string())?;

    let pub_xy = ecdsa_p256_parse_pubkey(pubkey_pem_or_hex.as_bytes())?;
    let expected_pub_sha = sha256_hex(&ecdsa_p256_pubkey_to_spki_der(&pub_xy));
    if !signer_sha.eq_ignore_ascii_case(&expected_pub_sha) {
        return Err(format!(
            "manifest signer_pubkey_sha256 ({signer_sha}) does not match trusted release public key ({expected_pub_sha})"
        ));
    }

    let entries_arr = val
        .get("entries")
        .and_then(|v| v.as_arr())
        .ok_or_else(|| "manifest missing 'entries' array".to_string())?;
    let mut entries = Vec::with_capacity(entries_arr.len());
    for (idx, item) in entries_arr.iter().enumerate() {
        let np = item
            .get("numeric_profile_sha256")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("manifest entry[{idx}] missing numeric_profile_sha256"))?;
        let bid = item
            .get("engine_build_id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("manifest entry[{idx}] missing engine_build_id"))?;
        if !is_hex64(np) || !is_hex64(bid) {
            return Err(format!(
                "manifest entry[{idx}] has invalid 64-hex hash (numeric_profile_sha256 or engine_build_id)"
            ));
        }
        let ev_obj = match item.get("evidence_files") {
            Some(JsonValue::Object(map)) => map,
            _ => return Err(format!("manifest entry[{idx}] missing evidence_files object")),
        };
        let mut evidence_files = BTreeMap::new();
        for (k, v) in ev_obj {
            let h = v.as_str().ok_or_else(|| {
                format!("manifest entry[{idx}].evidence_files['{k}'] must be a hex hash string")
            })?;
            if !is_hex64(h) {
                return Err(format!(
                    "manifest entry[{idx}].evidence_files['{k}'] is not a 64-hex SHA-256"
                ));
            }
            evidence_files.insert(k.clone(), h.to_ascii_lowercase());
        }
        entries.push(AttestedManifestEntry {
            numeric_profile_sha256: np.to_ascii_lowercase(),
            engine_build_id: bid.to_ascii_lowercase(),
            evidence_files,
        });
    }

    let sig_bytes = hex_decode(sig_hex)?;
    if sig_bytes.len() != 64 {
        return Err(format!(
            "invalid manifest ECDSA P-256 signature length {} (expected 64 bytes)",
            sig_bytes.len()
        ));
    }
    let mut sig64 = [0u8; 64];
    sig64.copy_from_slice(&sig_bytes);
    let msg = manifest_signing_message(issued_utc, &entries);
    if !ecdsa_p256_verify(&pub_xy, &msg, &sig64)? {
        return Err("manifest ECDSA P-256 signature verification failed".into());
    }

    Ok(entries)
}

/// Complete numeric configuration resolved once at startup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NumericProfile {
    pub profile_name: String,
    pub architecture: String,
    pub kernel_family_dense: String,
    pub kernel_family_moe: String,
    pub kernel_family_attn: String,
    pub kernel_family_gdn: String,
    pub kernel_selection: String,
    pub dense_dtype: String,
    pub drafter_id: String,
    pub drafter_weights_sha256: String,
    pub drafter_max_block: u32,
    pub activation_precision: String,
    pub gdn_algorithm: String,
    pub gdn_chunk_size: u32,
    pub gdn_state_dtype: String,
    pub split_k_rule: String,
    pub kv_splits: u32,
    pub prefill_chunk: usize,
    pub prefill_segmentation: String,
    pub runtime_m_branching: bool,
    pub mtp_depth: u32,
    pub sampler_variant: String,
    pub kv_dtype: String,
    pub indexer_dtype: String,
    pub pdl_enabled: bool,
    pub gpu_name: String,
    pub gpu_arch: String,
    pub cuda_driver_api: String,
    pub nvidia_driver_version: String,
    pub ptx_module_hashes: BTreeMap<String, String>,
    pub active_env_overrides: BTreeMap<String, String>,
    /// True when compiled from a dirty or unknown git tree (A2).
    /// Intentionally excluded from `canonical_json()` / `numeric_profile_sha256()`
    /// so build identity stays orthogonal to numeric config; forces `is_batch_invariant() == false`.
    pub build_dirty: bool,
    /// True only when an externally signed `attested_manifest.json` was cryptographically
    /// verified against the embedded release public key at startup (R2).
    /// Excluded from `canonical_json()` / `numeric_profile_sha256()` (metadata, not arithmetic).
    pub manifest_verified: bool,
    /// SHA-256 hex digest of the verified `attested_manifest.json` file, or empty when unverified (R2).
    /// Excluded from `canonical_json()` / `numeric_profile_sha256()`.
    pub manifest_sha256: String,
}

fn serialize_string_map(map: &BTreeMap<String, String>) -> String {
    let mut s = String::from("{");
    for (i, (k, v)) in map.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&escape_json_str(k));
        s.push(':');
        s.push_str(&escape_json_str(v));
    }
    s.push('}');
    s
}

/// Single evidence-backed capability entry for [`NumericProfile::is_batch_invariant`] (Rule R2).
///
/// Every admitted architecture, dense kernel family, MoE kernel family, GDN algorithm,
/// and drafter MUST cite a committed repository evidence artifact or test path.
/// Patterns match exactly unless ending with `'*'`, which matches by prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchInvariantCapability {
    pub kind: &'static str,
    pub pattern: &'static str,
    pub evidence: &'static str,
}

/// Canonical Rule R2 evidence-backed capability matrix.
/// Do not extend this table without a committed evidence artifact or live-GPU test path beside each entry.
pub const BATCH_INVARIANT_CAPABILITIES: &[BatchInvariantCapability] = &[
    // Architectures
    BatchInvariantCapability {
        kind: "architecture",
        pattern: "qwen4",
        evidence: "docs/public/invariance/sparkle2_i1_http_open_loop_v3.json",
    },
    BatchInvariantCapability {
        kind: "architecture",
        pattern: "qwen38",
        evidence: "docs/public/benchmarks/cocoon_sparkle27b_fp8_invariance.json",
    },
    BatchInvariantCapability {
        kind: "architecture",
        pattern: "gemma4",
        evidence: "docs/public/benchmarks/cocoon_gemma4_bf16_invariance.json",
    },
    BatchInvariantCapability {
        kind: "architecture",
        pattern: "inkling2_loop",
        evidence: "docs/public/benchmarks/cocoon_inkling2_invariance.json",
    },
    BatchInvariantCapability {
        kind: "architecture",
        pattern: "dsv41",
        evidence: "docs/public/conformance/dsv41_1214_exl3_2p9bpw_pro6000_s3_determinism_c2.json",
    },
    BatchInvariantCapability {
        kind: "architecture",
        pattern: "dsv41_mxfp4",
        evidence: "docs/public/conformance/deepseek_v41_flash_h200_c3.json",
    },
    BatchInvariantCapability {
        kind: "architecture",
        pattern: "qwen4_exp_blocks",
        evidence: "docs/public/conformance/qwen38_flash_next_h200_c3.json",
    },
    BatchInvariantCapability {
        kind: "architecture",
        pattern: "block_engine_*",
        evidence: "crates/cocoon-engine/tests/f3_block_engine.rs::sprint2_b1_live_gpu_moe_bf16_fp8_rope_unit_offset_wy64_and_graphs",
    },
    // Drafters (Amendment 2 S4 / Rule R2: admit drafter only with committed evidence)
    BatchInvariantCapability {
        kind: "drafter",
        pattern: "none",
        evidence: "docs/public/invariance/sparkle2_i1_http_open_loop_v3.json",
    },
    BatchInvariantCapability {
        kind: "drafter",
        pattern: "mtp",
        evidence: "docs/public/benchmarks/h200_phase_b_spec_t1_preempt_cache_0ulp_c3.json",
    },
    // Dense kernel families
    BatchInvariantCapability {
        kind: "dense",
        pattern: "hopper_wgmma_fp8_sk",
        evidence: "docs/public/invariance/sparkle2_wp5_v2_raw_logits.json",
    },
    BatchInvariantCapability {
        kind: "dense",
        pattern: "hopper_wgmma_bf16",
        evidence: "docs/public/conformance/qwen38_flash_next_h200_c3.json",
    },
    BatchInvariantCapability {
        kind: "dense",
        pattern: "bf16_m8",
        evidence: "crates/cocoon-nv/src/lib.rs::test_wp5_kernel_row_independence_fuzz",
    },
    BatchInvariantCapability {
        kind: "dense",
        pattern: "ada_fp8_hmma",
        evidence: "crates/cocoon-nv/src/lib.rs::test_wp5_kernel_row_independence_fuzz",
    },
    BatchInvariantCapability {
        kind: "dense",
        pattern: "sm120_fp8_ktree",
        evidence: "crates/cocoon-nv/src/lib.rs::test_sm120_tp_fp8_ktree_0ulp_and_bw",
    },
    BatchInvariantCapability {
        kind: "dense",
        pattern: "sm80_fp8_tc",
        evidence: "docs/public/benchmarks/cocoon_sparkle27b_fp8_invariance.json",
    },
    BatchInvariantCapability {
        kind: "dense",
        pattern: "nvfp4_tc",
        evidence: "docs/public/benchmarks/cocoon_inkling2_invariance.json",
    },
    BatchInvariantCapability {
        kind: "dense",
        pattern: "bf16_tc",
        evidence: "docs/public/benchmarks/cocoon_gemma4_bf16_invariance.json",
    },
    BatchInvariantCapability {
        kind: "dense",
        pattern: "bf16_tc_hbf16",
        evidence: "docs/public/invariance/sparkle2_i1_http_open_loop_v3.json",
    },
    BatchInvariantCapability {
        kind: "dense",
        pattern: "bf16_tc_hc_bf16xn",
        evidence: "docs/public/invariance/sparkle2_i1_http_open_loop_v3.json",
    },
    BatchInvariantCapability {
        kind: "dense",
        pattern: "bf16_tc_hc_bf16xn_qbf16",
        evidence: "docs/public/invariance/sparkle2_i1_http_open_loop_v3.json",
    },
    BatchInvariantCapability {
        kind: "dense",
        pattern: "bf16_tc_hc_bf16xn_hbf16",
        evidence: "docs/public/invariance/sparkle2_i1_http_open_loop_v3.json",
    },
    BatchInvariantCapability {
        kind: "dense",
        pattern: "bf16_tc_hc_bf16xn_hbf16_qbf16",
        evidence: "docs/public/invariance/sparkle2_i1_http_open_loop_v3.json",
    },
    BatchInvariantCapability {
        kind: "dense",
        pattern: "exl3_tc",
        evidence: "docs/public/conformance/dsv41_1214_exl3_2p9bpw_pro6000_s3_determinism_c2.json",
    },
    BatchInvariantCapability {
        kind: "dense",
        pattern: "fp8_b32_ue8m0_sk4_tc",
        evidence: "docs/public/conformance/deepseek_v41_flash_h200_c3.json",
    },
    BatchInvariantCapability {
        kind: "dense",
        pattern: "blocks_dense_bf16",
        evidence: "crates/cocoon-engine/tests/f3_block_engine.rs::sprint2_b1_live_gpu_moe_bf16_fp8_rope_unit_offset_wy64_and_graphs",
    },
    BatchInvariantCapability {
        kind: "dense",
        pattern: "blocks_dense_fp8_b128",
        evidence: "crates/cocoon-engine/tests/f3_block_engine.rs::sprint2_b1_live_gpu_moe_bf16_fp8_rope_unit_offset_wy64_and_graphs",
    },
    BatchInvariantCapability {
        kind: "dense",
        pattern: "blocks_dense_nvfp4_g16",
        evidence: "crates/cocoon-nv/src/lib.rs::test_blocks_moe_fast_cpu_ref_and_invariance",
    },
    BatchInvariantCapability {
        kind: "dense",
        pattern: "portable_gguf_sm80",
        evidence: "crates/cocoon-engine/src/qwen4_gguf.rs::tests::sparkle22_gguf_live_sm120_e2e_parity_tiers_mtp_dflash2_and_ple",
    },
    // MoE kernel families
    BatchInvariantCapability {
        kind: "moe",
        pattern: "hopper_wgmma_moe_128",
        evidence: "docs/public/invariance/sparkle2_wp5_v2_raw_logits.json",
    },
    BatchInvariantCapability {
        kind: "moe",
        pattern: "hopper_wgmma_moe_128_tmpbf16",
        evidence: "docs/public/invariance/sparkle2_i1_http_open_loop_v3.json",
    },
    BatchInvariantCapability {
        kind: "moe",
        pattern: "hopper_wgmma_moe_128_tmpf32",
        evidence: "docs/public/invariance/sparkle2_wp5_v2_raw_logits.json",
    },
    BatchInvariantCapability {
        kind: "moe",
        pattern: "hopper_wgmma_moe_b32",
        evidence: "docs/public/capacity/qwen4_b32_i1_http_openloop_10k_c3.json",
    },
    BatchInvariantCapability {
        kind: "moe",
        pattern: "portable_gguf_moe_sm80",
        evidence: "crates/cocoon-engine/src/qwen4_gguf.rs::tests::sparkle22_gguf_live_sm120_e2e_parity_tiers_mtp_dflash2_and_ple",
    },
    BatchInvariantCapability {
        kind: "moe",
        pattern: "mapped_gguf_sm80",
        evidence: "crates/cocoon-engine/src/qwen4_gguf.rs::tests::sparkle22_gguf_live_sm120_e2e_parity_tiers_mtp_dflash2_and_ple",
    },
    BatchInvariantCapability {
        kind: "moe",
        pattern: "tiered_gguf_sm80",
        evidence: "crates/cocoon-engine/src/qwen4_gguf.rs::tests::sparkle22_gguf_live_sm120_e2e_parity_tiers_mtp_dflash2_and_ple",
    },
    BatchInvariantCapability {
        kind: "moe",
        pattern: "hopper_wgmma_moe_b32_tmpfp16",
        evidence: "docs/public/capacity/qwen4_b32_tmpfp16_i1_http_openloop_10k_c3.json",
    },
    BatchInvariantCapability {
        kind: "moe",
        pattern: "monomoe_fp8",
        evidence: "crates/cocoon-nv/src/lib.rs::test_wp5_kernel_row_independence_fuzz",
    },
    BatchInvariantCapability {
        kind: "moe",
        pattern: "grouped_tc_fp8",
        evidence: "crates/cocoon-nv/src/lib.rs::test_wp5_kernel_row_independence_fuzz",
    },
    BatchInvariantCapability {
        kind: "moe",
        pattern: "grouped_tc_nvfp4",
        evidence: "docs/public/benchmarks/cocoon_inkling2_invariance.json",
    },
    BatchInvariantCapability {
        kind: "moe",
        pattern: "tiered_grouped_nvfp4",
        evidence: "crates/cocoon-nv/src/lib.rs::test_wp5_tiered_moe_invariance_fuzz",
    },
    BatchInvariantCapability {
        kind: "moe",
        pattern: "tiered_grouped_nvfp4_i32",
        evidence: "crates/cocoon-nv/src/lib.rs::test_sm120_fast18_s8tc_v2_and_i32_moe_parity_and_speed",
    },
    BatchInvariantCapability {
        kind: "moe",
        pattern: "tiered_grouped_fp8",
        evidence: "crates/cocoon-nv/src/lib.rs::test_wp5_tiered_moe_invariance_fuzz",
    },
    BatchInvariantCapability {
        kind: "moe",
        pattern: "dense_no_moe",
        evidence: "docs/public/benchmarks/cocoon_gemma4_bf16_invariance.json",
    },
    BatchInvariantCapability {
        kind: "moe",
        pattern: "none",
        evidence: "crates/cocoon-engine/tests/f3_block_engine.rs::sprint2_b1_live_gpu_moe_bf16_fp8_rope_unit_offset_wy64_and_graphs",
    },
    BatchInvariantCapability {
        kind: "moe",
        pattern: "dsv41_exl3_grouped_slots_reduce8",
        evidence: "docs/public/conformance/dsv41_1214_exl3_2p9bpw_pro6000_s3_determinism_c2.json",
    },
    BatchInvariantCapability {
        kind: "moe",
        pattern: "sm120_mxfp4_sk4_tc_slots_reduce6",
        evidence: "docs/public/conformance/deepseek_v41_flash_h200_c3.json",
    },
    BatchInvariantCapability {
        kind: "moe",
        pattern: "mxfp4_prmt_sk4_tc_slots_reduce6",
        evidence: "docs/public/conformance/deepseek_v41_flash_h200_c3.json",
    },
    BatchInvariantCapability {
        kind: "moe",
        pattern: "blocks_moe_nvfp4",
        evidence: "crates/cocoon-nv/src/lib.rs::test_blocks_moe_fast_cpu_ref_and_invariance",
    },
    BatchInvariantCapability {
        kind: "moe",
        pattern: "blocks_moe_nvfp4_g16",
        evidence: "crates/cocoon-nv/src/lib.rs::test_blocks_moe_fast_cpu_ref_and_invariance",
    },
    BatchInvariantCapability {
        kind: "moe",
        pattern: "blocks_moe_bf16",
        evidence: "crates/cocoon-engine/tests/f3_block_engine.rs::sprint2_b1_live_gpu_moe_bf16_fp8_rope_unit_offset_wy64_and_graphs",
    },
    BatchInvariantCapability {
        kind: "moe",
        pattern: "blocks_moe_fp8_b128",
        evidence: "crates/cocoon-engine/tests/f3_block_engine.rs::sprint2_b1_live_gpu_moe_bf16_fp8_rope_unit_offset_wy64_and_graphs",
    },
    // GDN algorithms
    BatchInvariantCapability {
        kind: "gdn",
        pattern: "wy64_fixed",
        evidence: "docs/public/invariance/sparkle2_i1_http_open_loop_v3.json",
    },
    BatchInvariantCapability {
        kind: "gdn",
        pattern: "wy32_fixed",
        evidence: "crates/cocoon-nv/src/lib.rs::test_wp5_kernel_row_independence_fuzz",
    },
    BatchInvariantCapability {
        kind: "gdn",
        pattern: "step_f32_fixed",
        evidence: "docs/public/benchmarks/cocoon_sparkle27b_fp8_invariance.json",
    },
    BatchInvariantCapability {
        kind: "gdn",
        pattern: "none",
        evidence: "docs/public/benchmarks/cocoon_gemma4_bf16_invariance.json",
    },
];

fn lookup_capability_evidence(kind: &str, value: &str) -> Option<&'static str> {
    for entry in BATCH_INVARIANT_CAPABILITIES {
        if entry.kind != kind {
            continue;
        }
        let matched = if let Some(prefix) = entry.pattern.strip_suffix('*') {
            value.starts_with(prefix) && value.len() > prefix.len()
        } else {
            entry.pattern == value
        };
        if matched {
            return Some(entry.evidence);
        }
    }
    None
}

impl NumericProfile {
    /// Deterministic sorted-key canonical JSON representation covering every
    /// numerics-affecting field.
    pub fn canonical_json(&self) -> String {
        format!(
            concat!(
                "{{",
                "\"activation_precision\":{},",
                "\"active_env_overrides\":{},",
                "\"architecture\":{},",
                "\"cuda_driver_api\":{},",
                "\"dense_dtype\":{},",
                "\"drafter_id\":{},",
                "\"drafter_max_block\":{},",
                "\"drafter_weights_sha256\":{},",
                "\"gdn_algorithm\":{},",
                "\"gdn_chunk_size\":{},",
                "\"gdn_state_dtype\":{},",
                "\"gpu_arch\":{},",
                "\"gpu_name\":{},",
                "\"indexer_dtype\":{},",
                "\"kernel_family_attn\":{},",
                "\"kernel_family_dense\":{},",
                "\"kernel_family_gdn\":{},",
                "\"kernel_family_moe\":{},",
                "\"kernel_selection\":{},",
                "\"kv_dtype\":{},",
                "\"kv_splits\":{},",
                "\"mtp_depth\":{},",
                "\"nvidia_driver_version\":{},",
                "\"pdl_enabled\":{},",
                "\"prefill_chunk\":{},",
                "\"prefill_segmentation\":{},",
                "\"profile_name\":{},",
                "\"ptx_module_hashes\":{},",
                "\"runtime_m_branching\":{},",
                "\"sampler_variant\":{},",
                "\"split_k_rule\":{}",
                "}}"
            ),
            escape_json_str(&self.activation_precision),
            serialize_string_map(&self.active_env_overrides),
            escape_json_str(&self.architecture),
            escape_json_str(&self.cuda_driver_api),
            escape_json_str(&self.dense_dtype),
            escape_json_str(&self.drafter_id),
            self.drafter_max_block,
            escape_json_str(&self.drafter_weights_sha256),
            escape_json_str(&self.gdn_algorithm),
            self.gdn_chunk_size,
            escape_json_str(&self.gdn_state_dtype),
            escape_json_str(&self.gpu_arch),
            escape_json_str(&self.gpu_name),
            escape_json_str(&self.indexer_dtype),
            escape_json_str(&self.kernel_family_attn),
            escape_json_str(&self.kernel_family_dense),
            escape_json_str(&self.kernel_family_gdn),
            escape_json_str(&self.kernel_family_moe),
            escape_json_str(&self.kernel_selection),
            escape_json_str(&self.kv_dtype),
            self.kv_splits,
            self.mtp_depth,
            escape_json_str(&self.nvidia_driver_version),
            self.pdl_enabled,
            self.prefill_chunk,
            escape_json_str(&self.prefill_segmentation),
            escape_json_str(&self.profile_name),
            serialize_string_map(&self.ptx_module_hashes),
            self.runtime_m_branching,
            escape_json_str(&self.sampler_variant),
            escape_json_str(&self.split_k_rule),
        )
    }

    /// SHA-256 digest of [`Self::canonical_json`].
    pub fn numeric_profile_sha256(&self) -> String {
        sha256_hex(self.canonical_json().as_bytes())
    }

    /// Resolve the Rule R2 evidence citations backing batch-invariance for this profile,
    /// or return the exact fail-closed reason why this profile is NOT batch-invariant.
    pub fn batch_invariant_evidence(&self) -> Result<[&'static str; 5], String> {
        if self.build_dirty {
            return Err("dirty or unknown git build".to_string());
        }
        if self.profile_name != "attested" {
            return Err(format!("profile_name='{}' != 'attested'", self.profile_name));
        }
        if self.runtime_m_branching {
            return Err("runtime_m_branching=true".to_string());
        }
        if !matches!(self.kernel_selection.as_str(), "phase" | "single_family") {
            return Err(format!("unsupported kernel_selection='{}'", self.kernel_selection));
        }
        if self.prefill_segmentation != "canonical_64" {
            return Err(format!(
                "prefill_segmentation='{}' != 'canonical_64'",
                self.prefill_segmentation
            ));
        }
        // Rule R2: mtp_depth == 0 is universally batch-invariant; built-in `qwen4` MTP (`1..=3`,
        // `drafter_id == "mtp"`) is admitted based on clean-build (`git_dirty=false`) H200 raw-logprob
        // 0-ULP verification across T=0, T=1.0 >512 tok, cold/warm prefix cache, and live preemption
        // (`docs/public/benchmarks/h200_phase_b_spec_t1_preempt_cache_0ulp_c3.json`).
        let mtp_ok = (self.mtp_depth == 0 && self.drafter_id == "none")
            || ((1..=3).contains(&self.mtp_depth)
                && self.architecture == "qwen4"
                && self.drafter_id == "mtp");
        if !mtp_ok {
            return Err(format!(
                "unattested mtp_depth={} (architecture='{}', drafter_id='{}')",
                self.mtp_depth, self.architecture, self.drafter_id
            ));
        }
        for key in self.active_env_overrides.keys() {
            if matches!(
                classify_cocoon_env(key),
                EnvVarClass::Experimental | EnvVarClass::Unknown
            ) {
                return Err(format!("unattested env override '{key}'"));
            }
        }
        let drafter_ev = lookup_capability_evidence("drafter", &self.drafter_id)
            .ok_or_else(|| format!("unattested drafter_id='{}'", self.drafter_id))?;
        let arch_ev = lookup_capability_evidence("architecture", &self.architecture)
            .ok_or_else(|| format!("unattested architecture='{}'", self.architecture))?;
        let dense_ev = lookup_capability_evidence("dense", &self.kernel_family_dense)
            .ok_or_else(|| format!("unattested kernel_family_dense='{}'", self.kernel_family_dense))?;
        let moe_ev = lookup_capability_evidence("moe", &self.kernel_family_moe)
            .ok_or_else(|| format!("unattested kernel_family_moe='{}'", self.kernel_family_moe))?;
        let gdn_ev = lookup_capability_evidence("gdn", &self.gdn_algorithm)
            .ok_or_else(|| format!("unattested gdn_algorithm='{}'", self.gdn_algorithm))?;
        Ok([arch_ev, dense_ev, moe_ev, gdn_ev, drafter_ev])
    }

    /// Derived batch-invariance flag. Never a constant: true only when [`Self::batch_invariant_evidence`]
    /// succeeds across build hygiene, attested mode, zero runtime `m`-branching, canonical 64-token
    /// prefill segmentation, `mtp_depth == 0` (or evidence-backed `qwen4` built-in `mtp` `1..=3`),
    /// zero experimental/unknown env overrides, and evidence-backed capability entries in
    /// [`BATCH_INVARIANT_CAPABILITIES`].
    pub fn is_batch_invariant(&self) -> bool {
        self.batch_invariant_evidence().is_ok()
    }

    /// Derived quantization mode string combining weight dtype and activation precision.
    pub fn quant_mode_label(&self) -> String {
        format!("{}/{}", self.dense_dtype, self.activation_precision)
    }

    /// Derived CUDA API + target architecture label.
    pub fn cuda_label(&self) -> String {
        format!("cuda-{}-{}", self.cuda_driver_api, self.gpu_arch)
    }

    /// Verify this profile and current build against a signed external `attested_manifest.json` file (A3, R2),
    /// returning both the matched entry and the SHA-256 hex digest of the verified manifest bytes.
    pub fn check_signed_manifest_file_with_hash(
        &self,
        manifest_path: &Path,
    ) -> Result<(AttestedManifestEntry, String), String> {
        let raw = std::fs::read_to_string(manifest_path).map_err(|e| {
            format!(
                "cannot read signed attested manifest '{}': {e}",
                manifest_path.display()
            )
        })?;
        let manifest_sha = sha256_hex(raw.as_bytes());
        let entry = self.check_signed_manifest(&raw, ENGINE_BUILD_ID, RELEASE_MANIFEST_PUBKEY_PEM)?;
        Ok((entry, manifest_sha))
    }

    /// Verify this profile and current build against a signed external `attested_manifest.json` file (A3).
    pub fn check_signed_manifest_file(
        &self,
        manifest_path: &Path,
    ) -> Result<AttestedManifestEntry, String> {
        self.check_signed_manifest_file_with_hash(manifest_path)
            .map(|(entry, _)| entry)
    }

    /// Attach a verified manifest SHA-256 digest to this profile metadata (R2).
    pub fn apply_verified_manifest(&mut self, manifest_sha256: String) {
        self.manifest_verified = !manifest_sha256.is_empty();
        self.manifest_sha256 = manifest_sha256;
    }

    /// Verify this profile and `engine_build_id` against signed external manifest JSON and public key.
    pub fn check_signed_manifest(
        &self,
        raw_manifest_json: &str,
        engine_build_id: &str,
        pubkey_pem_or_hex: &str,
    ) -> Result<AttestedManifestEntry, String> {
        if self.build_dirty {
            return Err(format!(
                "dirty or unknown build (engine_build_id={engine_build_id}) cannot be attested"
            ));
        }
        if !self.is_batch_invariant() {
            return Err(format!(
                "profile '{}' (sha256={}) is not batch-invariant (runtime_m_branching={}, prefill_segmentation={}, mtp_depth={})",
                self.profile_name,
                self.numeric_profile_sha256(),
                self.runtime_m_branching,
                self.prefill_segmentation,
                self.mtp_depth,
            ));
        }
        let entries = verify_attested_manifest_json(raw_manifest_json, pubkey_pem_or_hex)?;
        let sha = self.numeric_profile_sha256();
        let mut saw_profile_with_different_build = false;
        for entry in entries {
            if entry.numeric_profile_sha256.eq_ignore_ascii_case(&sha) {
                if entry.engine_build_id.eq_ignore_ascii_case(engine_build_id) {
                    if entry.evidence_files.is_empty() {
                        return Err(format!(
                            "manifest entry for profile={sha} build={engine_build_id} lists no evidence_files"
                        ));
                    }
                    return Ok(entry);
                }
                saw_profile_with_different_build = true;
            }
        }
        if saw_profile_with_different_build {
            return Err(format!(
                "attested manifest matches numeric_profile_sha256={sha} but refuses engine_build_id={engine_build_id} (build identity mismatch)"
            ));
        }
        Err(format!(
            "(numeric_profile_sha256={sha}, engine_build_id={engine_build_id}) not found in signed attested manifest"
        ))
    }

    /// Render the `/health` JSON response body with all fields derived from this profile.
    pub fn health_json(&self, model_name: &str, max_batch: usize, vram_gib: f64) -> String {
        self.health_json_with_topology(model_name, max_batch, vram_gib, 1, "single_gpu")
    }

    /// Render the `/health` JSON response body including multi-GPU count and interconnect topology (Amendment 5 B4).
    pub fn health_json_with_topology(
        &self,
        model_name: &str,
        max_batch: usize,
        vram_gib: f64,
        gpu_count: usize,
        gpu_interconnect_topology: &str,
    ) -> String {
        self.health_json_with_edition(
            model_name,
            max_batch,
            vram_gib,
            gpu_count,
            gpu_interconnect_topology,
            "unified",
            &[],
        )
    }

    /// Render the `/health` JSON response body including edition and cargo features.
    #[allow(clippy::too_many_arguments)]
    pub fn health_json_with_edition(
        &self,
        model_name: &str,
        max_batch: usize,
        vram_gib: f64,
        gpu_count: usize,
        gpu_interconnect_topology: &str,
        edition: &str,
        cargo_features: &[&str],
    ) -> String {
        let sha = self.numeric_profile_sha256();
        let bi = self.is_batch_invariant();
        let feats_json = format!(
            "[{}]",
            cargo_features
                .iter()
                .map(|f| escape_json_str(f))
                .collect::<Vec<_>>()
                .join(",")
        );
        format!(
            concat!(
                "{{",
                "\"status\":\"ok\",",
                "\"engine\":\"cocoon\",",
                "\"version\":\"0.9.0-beta\",",
                "\"edition\":{},",
                "\"cargo_features\":{},",
                "\"engine_build_id\":{},",
                "\"git_commit\":{},",
                "\"git_dirty\":{},",
                "\"profile\":{},",
                "\"numeric_profile_sha256\":{},",
                "\"batch_invariant\":{},",
                "\"manifest_verified\":{},",
                "\"manifest_sha256\":{},",
                "\"max_batch\":{},",
                "\"gpu_count\":{},",
                "\"gpu_interconnect_topology\":{},",
                "\"model\":{},",
                "\"quant_mode\":{},",
                "\"kv_dtype\":{},",
                "\"indexer_dtype\":{},",
                "\"drafter_id\":{},",
                "\"drafter_weights_sha256\":{},",
                "\"drafter_max_block\":{},",
                "\"driver\":{},",
                "\"cuda\":{},",
                "\"vram_gib\":{:.2},",
                "\"ptx_module_hashes\":{}",
                "}}"
            ),
            escape_json_str(edition),
            feats_json,
            escape_json_str(ENGINE_BUILD_ID),
            escape_json_str(ENGINE_GIT_COMMIT),
            self.build_dirty,
            escape_json_str(&self.profile_name),
            escape_json_str(&sha),
            bi,
            self.manifest_verified,
            escape_json_str(&self.manifest_sha256),
            max_batch,
            gpu_count.max(1),
            escape_json_str(gpu_interconnect_topology),
            escape_json_str(model_name),
            escape_json_str(&self.quant_mode_label()),
            escape_json_str(&self.kv_dtype),
            escape_json_str(&self.indexer_dtype),
            escape_json_str(&self.drafter_id),
            escape_json_str(&self.drafter_weights_sha256),
            self.drafter_max_block,
            escape_json_str(&self.nvidia_driver_version),
            escape_json_str(&self.cuda_label()),
            vram_gib,
            serialize_string_map(&self.ptx_module_hashes),
        )
    }

    /// Render Prometheus gauge lines for `cocoon_batch_invariant`, `cocoon_manifest_verified`,
    /// and `cocoon_numeric_profile_info` derived from this profile (WP-3, R2).
    pub fn prometheus_lines(&self) -> String {
        let bi_num = if self.is_batch_invariant() { 1 } else { 0 };
        let mv_num = if self.manifest_verified { 1 } else { 0 };
        let sha = self.numeric_profile_sha256();
        let quant = self.quant_mode_label();
        let cuda = self.cuda_label();
        format!(
            "# HELP cocoon_batch_invariant Derived batch-invariance status of active numeric profile (1=invariant, 0=non-invariant)\n\
             # TYPE cocoon_batch_invariant gauge\n\
             cocoon_batch_invariant {bi_num}\n\
             # HELP cocoon_manifest_verified Whether a signed external attested manifest was verified at startup (1=verified, 0=unverified)\n\
             # TYPE cocoon_manifest_verified gauge\n\
             cocoon_manifest_verified {mv_num}\n\
             # HELP cocoon_numeric_profile_info Active resolved numeric profile and build identity\n\
             # TYPE cocoon_numeric_profile_info gauge\n\
             cocoon_numeric_profile_info{{profile=\"{}\",sha256=\"{}\",engine_build_id=\"{}\",dirty=\"{}\",manifest_verified=\"{}\",manifest_sha256=\"{}\",driver=\"{}\",cuda=\"{}\",quant_mode=\"{}\",kv_dtype=\"{}\",indexer_dtype=\"{}\",drafter_id=\"{}\",drafter_max_block=\"{}\"}} 1\n",
            self.profile_name,
            sha,
            ENGINE_BUILD_ID,
            self.build_dirty,
            self.manifest_verified,
            self.manifest_sha256,
            self.nvidia_driver_version,
            cuda,
            quant,
            self.kv_dtype,
            self.indexer_dtype,
            self.drafter_id,
            self.drafter_max_block,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse_json;

    fn sample_attested_profile() -> NumericProfile {
        let mut ptx = BTreeMap::new();
        ptx.insert("ptx_qwen4".into(), "1111111111111111".into());
        ptx.insert("ptx_hopper_wgmma".into(), "2222222222222222".into());
        NumericProfile {
            profile_name: "attested".into(),
            architecture: "qwen4".into(),
            kernel_family_dense: "hopper_wgmma_fp8_sk".into(),
            kernel_family_moe: "hopper_wgmma_moe_128".into(),
            kernel_family_attn: "paged_gqa_splitk_v2".into(),
            kernel_family_gdn: "wy64".into(),
            kernel_selection: "phase".into(),
            dense_dtype: "fp8_e4m3_b128".into(),
            drafter_id: "none".into(),
            drafter_weights_sha256: String::new(),
            drafter_max_block: 0,
            activation_precision: "W8A8".into(),
            gdn_algorithm: "wy64_fixed".into(),
            gdn_chunk_size: 64,
            gdn_state_dtype: "bf16".into(),
            split_k_rule: "hopper_sk_fixed".into(),
            kv_splits: 16,
            prefill_chunk: 8192,
            prefill_segmentation: "canonical_64".into(),
            runtime_m_branching: false,
            mtp_depth: 0,
            sampler_variant: "gpu_lse_splitmix64_exact".into(),
            kv_dtype: "bf16".into(),
            indexer_dtype: "dense_unindexed".into(),
            pdl_enabled: true,
            gpu_name: "NVIDIA H200 NVL".into(),
            gpu_arch: "sm_90".into(),
            cuda_driver_api: "13.0".into(),
            nvidia_driver_version: "580.178.04".into(),
            ptx_module_hashes: ptx,
            active_env_overrides: BTreeMap::new(),
            build_dirty: false,
            manifest_verified: false,
            manifest_sha256: String::new(),
        }
    }

    #[test]
    fn table_driven_every_field_changes_profile_hash() {
        let base = sample_attested_profile();
        let base_hash = base.numeric_profile_sha256();
        assert_eq!(base_hash.len(), 64);

        type Mutator = (&'static str, Box<dyn Fn(&mut NumericProfile)>);
        let cases: Vec<Mutator> = vec![
            ("profile_name", Box::new(|p| p.profile_name = "fast".into())),
            ("architecture", Box::new(|p| p.architecture = "qwen38".into())),
            ("kernel_family_dense", Box::new(|p| p.kernel_family_dense = "ada_fp8_hmma".into())),
            ("kernel_family_moe", Box::new(|p| p.kernel_family_moe = "monomoe_fp8".into())),
            ("kernel_family_attn", Box::new(|p| p.kernel_family_attn = "gqa_dense_f32".into())),
            ("kernel_family_gdn", Box::new(|p| p.kernel_family_gdn = "wy32".into())),
            ("kernel_selection", Box::new(|p| p.kernel_selection = "m_threshold".into())),
            ("dense_dtype", Box::new(|p| p.dense_dtype = "nvfp4_g16".into())),
            ("drafter_id", Box::new(|p| p.drafter_id = "dflash2_bf16".into())),
            ("drafter_weights_sha256", Box::new(|p| p.drafter_weights_sha256 = "f".repeat(64))),
            ("drafter_max_block", Box::new(|p| p.drafter_max_block = 8)),
            ("activation_precision", Box::new(|p| p.activation_precision = "W8A16".into())),
            ("gdn_algorithm", Box::new(|p| p.gdn_algorithm = "wy32_fixed".into())),
            ("gdn_chunk_size", Box::new(|p| p.gdn_chunk_size = 32)),
            ("gdn_state_dtype", Box::new(|p| p.gdn_state_dtype = "f32".into())),
            ("split_k_rule", Box::new(|p| p.split_k_rule = "none".into())),
            ("kv_splits", Box::new(|p| p.kv_splits = 8)),
            ("prefill_chunk", Box::new(|p| p.prefill_chunk = 4096)),
            ("prefill_segmentation", Box::new(|p| p.prefill_segmentation = "packed_srpt".into())),
            ("runtime_m_branching", Box::new(|p| p.runtime_m_branching = true)),
            ("mtp_depth", Box::new(|p| p.mtp_depth = 1)),
            ("sampler_variant", Box::new(|p| p.sampler_variant = "cpu_exact".into())),
            ("kv_dtype", Box::new(|p| p.kv_dtype = "nvfp4".into())),
            ("indexer_dtype", Box::new(|p| p.indexer_dtype = "fp8_qsa_r4_b2048".into())),
            ("pdl_enabled", Box::new(|p| p.pdl_enabled = false)),
            ("gpu_name", Box::new(|p| p.gpu_name = "NVIDIA RTX PRO 6000".into())),
            ("gpu_arch", Box::new(|p| p.gpu_arch = "sm_120".into())),
            ("cuda_driver_api", Box::new(|p| p.cuda_driver_api = "12.8".into())),
            ("nvidia_driver_version", Box::new(|p| p.nvidia_driver_version = "580.173.02".into())),
            (
                "ptx_module_hashes",
                Box::new(|p| {
                    p.ptx_module_hashes
                        .insert("ptx_hopper_wgmma".into(), "3333333333333333".into());
                }),
            ),
            (
                "active_env_overrides",
                Box::new(|p| {
                    p.active_env_overrides
                        .insert("COCOON_FP8_W8A16".into(), "1".into());
                }),
            ),
        ];

        for (label, mutate) in cases {
            let mut altered = base.clone();
            mutate(&mut altered);
            let h = altered.numeric_profile_sha256();
            assert_ne!(
                h, base_hash,
                "changing field '{label}' did not change numeric_profile_sha256"
            );
        }
    }

    #[test]
    fn batch_invariant_is_derived_across_profiles_and_health_and_metrics() {
        let attested = sample_attested_profile();
        assert!(attested.is_batch_invariant());

        let mut hopper_s4 = sample_attested_profile();
        hopper_s4.kernel_family_dense = "bf16_tc_hc_bf16xn_hbf16_qbf16".into();
        hopper_s4.kernel_family_moe = "hopper_wgmma_moe_128_tmpbf16".into();
        hopper_s4.kv_dtype = "fp8_e4m3".into();
        assert!(hopper_s4.is_batch_invariant());

        let mut hopper_b32 = hopper_s4.clone();
        hopper_b32.kernel_family_moe = "hopper_wgmma_moe_b32".into();
        assert!(hopper_b32.is_batch_invariant());

        let mut hopper_b32_fp16 = hopper_s4.clone();
        hopper_b32_fp16.kernel_family_moe = "hopper_wgmma_moe_b32_tmpfp16".into();
        assert!(hopper_b32_fp16.is_batch_invariant());

        let mut hopper_uncert = hopper_s4.clone();
        hopper_uncert.kernel_family_moe = "hopper_wgmma_moe_uncertified".into();
        assert!(!hopper_uncert.is_batch_invariant());

        let mut fast = sample_attested_profile();
        fast.profile_name = "fast".into();
        fast.runtime_m_branching = true;
        fast.prefill_segmentation = "packed_srpt".into();
        fast.mtp_depth = 1;
        assert!(!fast.is_batch_invariant());

        // Even under profile_name == "attested", flipping runtime_m_branching or mtp_depth invalidates it
        let mut with_mtp = sample_attested_profile();
        with_mtp.mtp_depth = 1;
        assert!(!with_mtp.is_batch_invariant());

        let mut with_m_branch = sample_attested_profile();
        with_m_branch.runtime_m_branching = true;
        assert!(!with_m_branch.is_batch_invariant());

        let mut with_exp = sample_attested_profile();
        with_exp
            .active_env_overrides
            .insert("COCOON_DECODE_FUSE_MOE".into(), "1".into());
        assert!(!with_exp.is_batch_invariant());

        // Verify /health JSON reflects derived fields truthfully for both profiles (including R2 manifest state)
        let h_att = parse_json(&attested.health_json("sparkle-2.0", 64, 59.5)).unwrap();
        assert_eq!(h_att.get("profile").and_then(|v| v.as_str()), Some("attested"));
        assert_eq!(h_att.get("batch_invariant").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(h_att.get("manifest_verified").and_then(|v| v.as_bool()), Some(false));
        assert_eq!(h_att.get("manifest_sha256").and_then(|v| v.as_str()), Some(""));
        assert_eq!(h_att.get("driver").and_then(|v| v.as_str()), Some("580.178.04"));
        assert_eq!(h_att.get("cuda").and_then(|v| v.as_str()), Some("cuda-13.0-sm_90"));
        assert_eq!(h_att.get("quant_mode").and_then(|v| v.as_str()), Some("fp8_e4m3_b128/W8A8"));
        assert_eq!(
            h_att.get("numeric_profile_sha256").and_then(|v| v.as_str()),
            Some(attested.numeric_profile_sha256().as_str())
        );

        let mut attested_mv = attested.clone();
        let fake_msha = "d".repeat(64);
        attested_mv.apply_verified_manifest(fake_msha.clone());
        assert_eq!(
            attested_mv.numeric_profile_sha256(),
            attested.numeric_profile_sha256(),
            "manifest metadata must not alter numeric_profile_sha256"
        );
        let h_mv = parse_json(&attested_mv.health_json("sparkle-2.0", 64, 59.5)).unwrap();
        assert_eq!(h_mv.get("manifest_verified").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(h_mv.get("manifest_sha256").and_then(|v| v.as_str()), Some(fake_msha.as_str()));
        let m_mv = attested_mv.prometheus_lines();
        assert!(m_mv.contains("cocoon_manifest_verified 1\n"));
        assert!(m_mv.contains(&format!("manifest_sha256=\"{fake_msha}\"")));

        let h_fast = parse_json(&fast.health_json("sparkle-2.0", 64, 59.5)).unwrap();
        assert_eq!(h_fast.get("profile").and_then(|v| v.as_str()), Some("fast"));
        assert_eq!(h_fast.get("batch_invariant").and_then(|v| v.as_bool()), Some(false));
        assert_eq!(h_fast.get("manifest_verified").and_then(|v| v.as_bool()), Some(false));

        // Verify Prometheus metrics reflect derived gauge 1 vs 0
        let m_att = attested.prometheus_lines();
        assert!(m_att.contains("cocoon_batch_invariant 1\n"));
        assert!(m_att.contains("cocoon_manifest_verified 0\n"));
        assert!(m_att.contains(&attested.numeric_profile_sha256()));

        let m_fast = fast.prometheus_lines();
        assert!(m_fast.contains("cocoon_batch_invariant 0\n"));
        assert!(m_fast.contains("cocoon_manifest_verified 0\n"));
        assert!(m_fast.contains(&fast.numeric_profile_sha256()));
    }

    #[test]
    fn attested_env_validation_and_manifest_gate() {
        let ok_vars = vec![
            ("COCOON_API_KEY", "secret"),
            ("COCOON_VRAM_HEADROOM_MIB", "14336"),
            ("COCOON_PROFILE_MODE", "attested"),
            ("PATH", "/usr/bin"),
        ];
        assert!(validate_attested_env_from(ok_vars).is_ok());

        let bad_vars = vec![
            ("COCOON_DECODE_FUSE_MOE", "1"),
            ("COCOON_UNREGISTERED_KNOB", "1"),
            ("COCOON_API_KEY", "ok"),
        ];
        let err = validate_attested_env_from(bad_vars).unwrap_err();
        assert_eq!(err.len(), 2);
        assert!(err[0].contains("COCOON_DECODE_FUSE_MOE"));
        assert!(err[1].contains("COCOON_UNREGISTERED_KNOB"));

        // Verify signed external manifest (A3): accepts matching (profile_sha, build_id),
        // refuses SAME profile_sha with DIFFERENT engine_build_id, refuses tampered JSON,
        // and refuses dirty builds (A2).
        let p = sample_attested_profile();
        let (pub_xy, priv_k) = crate::crypto::ecdsa_p256_generate_keypair().unwrap();
        let pub_pem = crate::crypto::ecdsa_p256_pubkey_to_pem(&pub_xy);
        let build_a = "a".repeat(64);
        let build_b = "b".repeat(64);
        let mut ev = BTreeMap::new();
        ev.insert("docs/public/benchmarks/test_v3.json".into(), "c".repeat(64));
        let entry = AttestedManifestEntry {
            numeric_profile_sha256: p.numeric_profile_sha256(),
            engine_build_id: build_a.clone(),
            evidence_files: ev,
        };
        let signed = sign_attested_manifest(std::slice::from_ref(&entry), "2026-12-08T22:30:00Z", &priv_k).unwrap();

        // Exact (profile_sha, build_a) accepted
        let verified = p.check_signed_manifest(&signed, &build_a, &pub_pem).unwrap();
        assert_eq!(verified.engine_build_id, build_a);
        assert_eq!(verified.numeric_profile_sha256, p.numeric_profile_sha256());

        // Same profile_sha, different engine_build_id MUST be refused
        let diff_build_err = p.check_signed_manifest(&signed, &build_b, &pub_pem).unwrap_err();
        assert!(
            diff_build_err.contains("build identity mismatch"),
            "unexpected error: {diff_build_err}"
        );

        // Tampered manifest content MUST be refused
        let tampered = signed.replace("2026-12-08T22:30:00Z", "2026-12-08T22:30:01Z");
        assert!(p.check_signed_manifest(&tampered, &build_a, &pub_pem).is_err());

        // Dirty build MUST force batch_invariant=false and be refused
        let mut dirty_p = sample_attested_profile();
        dirty_p.build_dirty = true;
        assert!(!dirty_p.is_batch_invariant());
        assert!(dirty_p.check_signed_manifest(&signed, &build_a, &pub_pem).is_err());

        // Embedded release public key must parse cleanly
        assert!(ecdsa_p256_parse_pubkey(RELEASE_MANIFEST_PUBKEY_PEM.as_bytes()).is_ok());
        assert_eq!(ENGINE_BUILD_ID.len(), 64);
    }

    #[test]
    fn sprint2_evidence_backed_capability_matrix_integrity_and_coverage() {
        // Every entry must cite a non-empty evidence path and (kind, pattern) must be unique.
        let mut seen = std::collections::HashSet::new();
        for cap in BATCH_INVARIANT_CAPABILITIES {
            assert!(!cap.kind.is_empty() && !cap.pattern.is_empty());
            assert!(
                !cap.evidence.is_empty()
                    && (cap.evidence.starts_with("docs/public/") || cap.evidence.starts_with("crates/")),
                "invalid evidence path for ({}, {}): {}",
                cap.kind,
                cap.pattern,
                cap.evidence
            );
            assert!(
                seen.insert((cap.kind, cap.pattern)),
                "duplicate capability entry ({}, {})",
                cap.kind,
                cap.pattern
            );
        }

        // Evidence-backed profiles for DeepSeek-V4.1 EXL3, DeepSeek-V4.1 MXFP4, Qwen4Exp, and BlockEngine B1
        let mut dsv = sample_attested_profile();
        dsv.architecture = "dsv41".into();
        dsv.kernel_family_dense = "exl3_tc".into();
        dsv.kernel_family_moe = "dsv41_exl3_grouped_slots_reduce8".into();
        dsv.gdn_algorithm = "none".into();
        assert!(dsv.is_batch_invariant(), "{:?}", dsv.batch_invariant_evidence());

        let mut blk = sample_attested_profile();
        blk.architecture = "block_engine_nova_moe".into();
        blk.kernel_family_dense = "blocks_dense_bf16".into();
        blk.kernel_family_moe = "blocks_moe_bf16".into();
        blk.gdn_algorithm = "wy64_fixed".into();
        assert!(blk.is_batch_invariant(), "{:?}", blk.batch_invariant_evidence());

        // Bare prefix `block_engine_` without model_type, uncertified drafter, and OLMoE MUST fail closed
        let mut bare_blk = blk.clone();
        bare_blk.architecture = "block_engine_".into();
        assert!(!bare_blk.is_batch_invariant());

        let mut with_drafter = blk.clone();
        with_drafter.drafter_id = "dflash2_bf16".into();
        assert!(!with_drafter.is_batch_invariant());

        let mut olmoe = sample_attested_profile();
        olmoe.architecture = "olmoe".into();
        assert!(!olmoe.is_batch_invariant());
    }

    #[test]
    fn item2_evidence_backed_qwen4_mtp_1_to_3_promotion_and_fail_closed_bounds() {
        for depth in 1..=3 {
            let mut p = sample_attested_profile();
            p.architecture = "qwen4".into();
            p.drafter_id = "mtp".into();
            p.drafter_max_block = depth + 1;
            p.mtp_depth = depth;
            let ev = p.batch_invariant_evidence().expect("qwen4 built-in MTP 1..=3 must be invariant");
            assert_eq!(
                ev[4],
                "docs/public/benchmarks/h200_phase_b_spec_t1_preempt_cache_0ulp_c3.json"
            );
            assert!(p.is_batch_invariant());
        }

        // Fail-closed bounds: depth > 3, mismatched drafter_id, non-qwen4 arch, dirty build, fast profile
        let mut depth4 = sample_attested_profile();
        depth4.drafter_id = "mtp".into();
        depth4.mtp_depth = 4;
        assert!(!depth4.is_batch_invariant());

        let mut depth0_mtp_id = sample_attested_profile();
        depth0_mtp_id.drafter_id = "mtp".into();
        depth0_mtp_id.mtp_depth = 0;
        assert!(!depth0_mtp_id.is_batch_invariant());

        let mut dflash = sample_attested_profile();
        dflash.drafter_id = "dflash2_bf16".into();
        dflash.mtp_depth = 3;
        assert!(!dflash.is_batch_invariant());

        let mut non_qwen4 = sample_attested_profile();
        non_qwen4.architecture = "qwen38".into();
        non_qwen4.drafter_id = "mtp".into();
        non_qwen4.mtp_depth = 3;
        assert!(!non_qwen4.is_batch_invariant());

        let mut dirty_mtp = sample_attested_profile();
        dirty_mtp.drafter_id = "mtp".into();
        dirty_mtp.mtp_depth = 3;
        dirty_mtp.build_dirty = true;
        assert!(!dirty_mtp.is_batch_invariant());

        let mut fast_mtp = sample_attested_profile();
        fast_mtp.profile_name = "fast".into();
        fast_mtp.drafter_id = "mtp".into();
        fast_mtp.mtp_depth = 3;
        assert!(!fast_mtp.is_batch_invariant());
    }
}
