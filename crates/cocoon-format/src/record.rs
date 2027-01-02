//! **Tier 1 Cryptographic Decision Record (`cocoon-record/3`) & Offline Verifier (`cocoon-format::record`)**
//!
//! Zero-dependency pure-Rust compliance & audit ledger designed for EU AI Act Art. 12 /
//! GDPR Art. 17 ("Right to Erasure" via per-subject AES-256-GCM crypto-shredding):
//! - **19-field `EngineFingerprint`** binding every decision to model identity (with explicit
//!   `model_hash_scope`), engine binary SHA-256, `numeric_profile_sha256`, architecture,
//!   derived quantization, derived KV dtype, batch/seq/TP/EP/spec config, GPU, real driver,
//!   and derived `batch_invariant`.
//! - **Hiding Commitments (WP-6):** Every record generates a fresh 256-bit random `commit_salt`
//!   stored exclusively inside the AES-256-GCM encrypted payload. All plaintext commitments
//!   (`request_commitment`, `response_commitment`, `prompt_tokens_commitment`,
//!   `output_tokens_commitment`, `logprobs_commitment`, `plaintext_commitment`) are keyed
//!   HMAC-SHA256 values under `commit_salt`. Without the DEK, guessed requests and low-entropy
//!   outcomes (such as `"APPROVED"` vs `"REJECTED"`) cannot be confirmed against the ledger.
//! - **Unlinkable Subject Reference:** On disk, each subject's DEK is addressed through
//!   `HMAC-SHA256(deployment_secret, subject_id)`. The ledger records only
//!   `subject_ref = "sref_" + HMAC-SHA256(DEK, "cocoon-subject-ref/3")[..32]`. Once the DEK is
//!   shredded, neither `ledger.jsonl` nor `deployment.secret` can link a guessed subject
//!   identifier to any ledger record.
//! - **Encrypted Metadata:** `finish_reason`, token lengths, and sampling hyperparameters
//!   (`temperature`, `top_p`, `top_k`, `seed`) are stored inside the encrypted payload rather
//!   than in plaintext.
//! - **Migration from `cocoon-record/2`:** `cocoon-record/3` is a breaking schema upgrade;
//!   v2 records used unkeyed `subject_key_id` and unsalted SHA-256 hashes and are rejected by
//!   the v3 verifier. Archive v2 ledgers separately before starting a v3 ledger directory.
//! - **Key Lifecycle Note:** Unlinking a file on an SSD or in a backup does not guarantee
//!   physical media erasure. Production deployments must keep `keys/` out of backups and wrap
//!   DEKs under a hardware-backed KEK (TPM/HSM).

use crate::crypto::{
    aes256_gcm_decrypt, aes256_gcm_encrypt, canonical_json, csprng_bytes, ct_eq,
    ecdsa_p256_parse_privkey, ecdsa_p256_public_from_private, ecdsa_p256_sign, ecdsa_p256_verify,
    hex_decode, hex_encode, hmac_sha256_hex, new_ulid, sha256_hex, Sha256,
};
use crate::json::{escape_json_str, parse_json, JsonValue};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const RECORD_SCHEMA: &str = "cocoon-record/3";
pub const CHECKPOINT_SCHEMA: &str = "cocoon-checkpoint/3";
pub const ANCHOR_SCHEMA: &str = "cocoon-anchor/3";
pub const GENESIS_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";
pub const HMAC_KEY_FILENAME: &str = "ledger_hmac.key";
pub const DEPLOYMENT_SECRET_FILENAME: &str = "deployment.secret";
pub const CHECKPOINT_FILENAME: &str = "checkpoint.json";

/// Engine fingerprint (audit binding for every recorded decision).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineFingerprint {
    pub model_sha256: String,
    pub model_hash_scope: String,
    pub binary_sha256: String,
    pub engine_build_id: String,
    pub git_dirty: bool,
    pub numeric_profile_sha256: String,
    pub engine_version: String,
    pub architecture: String,
    pub quant_mode: String,
    pub kv_dtype: String,
    pub prefill_chunk: usize,
    pub max_batch: usize,
    pub max_seq: usize,
    pub tp_size: usize,
    pub ep_size: usize,
    pub spec_config: String,
    pub gpu: String,
    pub driver: String,
    pub cuda: String,
    pub batch_invariant: bool,
    pub manifest_verified: bool,
    pub manifest_sha256: String,
    pub horizon_budget: i64,
    pub tokenizer_sha256: String,
    pub chat_template_sha256: String,
}

impl EngineFingerprint {
    pub fn to_json_string(&self) -> String {
        let chat_tpl_field = if self.chat_template_sha256.is_empty() {
            String::new()
        } else {
            format!("\"chat_template_sha256\":{},", escape_json_str(&self.chat_template_sha256))
        };
        let tok_field = if self.tokenizer_sha256.is_empty() {
            String::new()
        } else {
            format!("\"tokenizer_sha256\":{},", escape_json_str(&self.tokenizer_sha256))
        };
        format!(
            concat!(
                "{{",
                "\"architecture\":{},",
                "\"batch_invariant\":{},",
                "\"binary_sha256\":{},",
                "{}",
                "\"cuda\":{},",
                "\"driver\":{},",
                "\"engine_build_id\":{},",
                "\"engine_version\":{},",
                "\"ep_size\":{},",
                "\"git_dirty\":{},",
                "\"gpu\":{},",
                "\"horizon_budget\":{},",
                "\"kv_dtype\":{},",
                "\"manifest_sha256\":{},",
                "\"manifest_verified\":{},",
                "\"max_batch\":{},",
                "\"max_seq\":{},",
                "\"model_hash_scope\":{},",
                "\"model_sha256\":{},",
                "\"numeric_profile_sha256\":{},",
                "\"prefill_chunk\":{},",
                "\"quant_mode\":{},",
                "\"spec_config\":{},",
                "{}",
                "\"tp_size\":{}",
                "}}"
            ),
            escape_json_str(&self.architecture),
            self.batch_invariant,
            escape_json_str(&self.binary_sha256),
            chat_tpl_field,
            escape_json_str(&self.cuda),
            escape_json_str(&self.driver),
            escape_json_str(&self.engine_build_id),
            escape_json_str(&self.engine_version),
            self.ep_size,
            self.git_dirty,
            escape_json_str(&self.gpu),
            self.horizon_budget,
            escape_json_str(&self.kv_dtype),
            escape_json_str(&self.manifest_sha256),
            self.manifest_verified,
            self.max_batch,
            self.max_seq,
            escape_json_str(&self.model_hash_scope),
            escape_json_str(&self.model_sha256),
            escape_json_str(&self.numeric_profile_sha256),
            self.prefill_chunk,
            escape_json_str(&self.quant_mode),
            escape_json_str(&self.spec_config),
            tok_field,
            self.tp_size,
        )
    }

    pub fn fingerprint_sha256(&self) -> String {
        sha256_hex(self.to_json_string().as_bytes())
    }
}

#[derive(Clone, Debug)]
pub struct TokenLogprobRecord {
    pub token_id: u32,
    pub logprob: f32,
    pub top_logprobs: Vec<(u32, f32)>,
}

#[derive(Clone, Debug)]
pub struct EncryptedPayload {
    pub key_id: String,
    pub nonce_hex: String,
    pub ciphertext_hex: String,
    pub tag_hex: String,
    pub plaintext_commitment: String,
}

#[derive(Clone, Debug)]
pub struct RecordDraft {
    pub model: String,
    pub subject_id: String,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
    pub prompt_token_ids: Vec<u32>,
    pub output_token_ids: Vec<u32>,
    pub token_logprobs: Vec<TokenLogprobRecord>,
    pub finish_reason: String,
    pub raw_request_json: String,
    pub response_text: String,
    pub reasoning_text: String,
    pub tool_calls_json: String,
}

#[derive(Clone, Debug)]
pub struct RecordedEntry {
    pub record_id: String,
    pub seq: u64,
    pub state_root: String,
    pub root_hash: String,
    pub mac_hex: String,
    pub json_line: String,
}

/// Legacy v2 unkeyed subject identifier helper retained only for migration tests.
/// `cocoon-record/3` never writes this value to the ledger; it writes `derive_subject_ref(&dek)`
/// and locates DEK files via `derive_dek_slot_id(&deployment_secret, subject)`.
pub fn subject_key_id(subject: &str) -> String {
    let norm = if subject.is_empty() { "default" } else { subject };
    let h = sha256_hex(format!("cocoon-subject-key/1|{norm}").as_bytes());
    format!("subj_{}", &h[..32])
}

/// Derive the on-disk DEK filename stem using the deployment secret (never written to ledger).
pub fn derive_dek_slot_id(deployment_secret: &[u8; 32], subject: &str) -> String {
    let norm = if subject.is_empty() { "default" } else { subject };
    let h = hmac_sha256_hex(
        deployment_secret,
        format!("cocoon-dek-slot/3|{norm}").as_bytes(),
    );
    format!("dek_{}", &h[..32])
}

/// Derive the unlinkable ledger `subject_ref` directly from the subject's random 256-bit DEK.
/// Once the DEK is shredded, no party can recompute this reference from `subject_id`.
pub fn derive_subject_ref(dek: &[u8; 32]) -> String {
    let h = hmac_sha256_hex(dek, b"cocoon-subject-ref/3");
    format!("sref_{}", &h[..32])
}

fn hiding_commit(salt: &[u8; 32], domain: &str, data: &[u8]) -> String {
    let mut msg = Vec::with_capacity(domain.len() + 1 + data.len());
    msg.extend_from_slice(domain.as_bytes());
    msg.push(b'|');
    msg.extend_from_slice(data);
    hmac_sha256_hex(salt, &msg)
}

fn format_f32_compact(v: f32) -> String {
    if !v.is_finite() {
        return "0".into();
    }
    let r = ((v as f64) * 1_000_000.0).round() / 1_000_000.0;
    if r == 0.0 {
        "0".into()
    } else if r.fract() == 0.0 {
        format!("{}", r as i64)
    } else {
        format!("{r}")
    }
}

fn serialize_u32_array(vals: &[u32]) -> String {
    let mut s = String::from("[");
    for (i, &t) in vals.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&t.to_string());
    }
    s.push(']');
    s
}

fn serialize_logprobs_array(token_logprobs: &[TokenLogprobRecord]) -> String {
    let mut lps = String::from("[");
    for (i, tl) in token_logprobs.iter().enumerate() {
        if i > 0 {
            lps.push(',');
        }
        let mut tops = String::from("[");
        for (j, &(tid, lp)) in tl.top_logprobs.iter().enumerate() {
            if j > 0 {
                tops.push(',');
            }
            tops.push_str(&format!("[{tid},{}]", format_f32_compact(lp)));
        }
        tops.push(']');
        lps.push_str(&format!(
            "{{\"logprob\":{},\"token_id\":{},\"top_logprobs\":{}}}",
            format_f32_compact(tl.logprob),
            tl.token_id,
            tops,
        ));
    }
    lps.push(']');
    lps
}

/// Build non-PII plaintext `"state"` JSON containing ONLY salted hiding commitments.
/// Lengths, `finish_reason`, and sampling parameters reside inside the encrypted payload.
fn build_state_json_v3(
    prompt_tokens_commitment: &str,
    output_tokens_commitment: &str,
    logprobs_commitment: &str,
    request_commitment: &str,
    response_commitment: &str,
) -> String {
    format!(
        concat!(
            "{{",
            "\"logprobs_commitment\":{lc},",
            "\"output_tokens_commitment\":{oc},",
            "\"prompt_tokens_commitment\":{pc},",
            "\"request_commitment\":{reqc},",
            "\"response_commitment\":{respc}",
            "}}"
        ),
        lc = escape_json_str(logprobs_commitment),
        oc = escape_json_str(output_tokens_commitment),
        pc = escape_json_str(prompt_tokens_commitment),
        reqc = escape_json_str(request_commitment),
        respc = escape_json_str(response_commitment),
    )
}

fn hash_file_full_or_sampled(path: &Path, hasher: &mut Sha256, full_budget_left: &mut u64) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    let len = meta.len();
    hasher.update(&len.to_le_bytes());
    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    if len <= *full_budget_left {
        *full_budget_left -= len;
        let mut buf = vec![0u8; 65536];
        loop {
            match f.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => hasher.update(&buf[..n]),
                Err(_) => break,
            }
        }
        return true;
    }
    // Sampled weight digest: SafeTensors header (if present) + head, mid, and tail 64 KiB
    let mut chunk = vec![0u8; 65536];
    if let Ok(n) = f.read(&mut chunk) {
        hasher.update(&chunk[..n]);
        if path.extension().and_then(|e| e.to_str()) == Some("safetensors") && n >= 8 {
            let hdr_len = u64::from_le_bytes(chunk[..8].try_into().unwrap_or([0; 8]));
            if hdr_len > 0 && hdr_len <= 64 * 1024 * 1024 && 8 + hdr_len > n as u64 {
                let rem = (8 + hdr_len - n as u64) as usize;
                let mut rest = vec![0u8; rem.min(16 * 1024 * 1024)];
                if let Ok(nr) = f.read(&mut rest) {
                    hasher.update(&rest[..nr]);
                }
            }
        }
    }
    if len > 131072 {
        let mid = len / 2;
        if f.seek(SeekFrom::Start(mid)).is_ok() {
            if let Ok(n) = f.read(&mut chunk) {
                hasher.update(&chunk[..n]);
            }
        }
        if f.seek(SeekFrom::Start(len.saturating_sub(65536))).is_ok() {
            if let Ok(n) = f.read(&mut chunk) {
                hasher.update(&chunk[..n]);
            }
        }
    }
    false
}

/// Compute model identity digest `(sha256_hex, model_hash_scope)`.
pub fn hash_model_identity_with_scope(model_path: &Path) -> (String, String) {
    let mut hasher = Sha256::new();
    let mut full_budget = 64u64 * 1024 * 1024;
    let mut hashed_any_weight = false;
    let mut all_full = true;

    if model_path.is_dir() {
        for fname in ["config.json", "model.safetensors.index.json", "generation_config.json"] {
            let p = model_path.join(fname);
            if let Ok(bytes) = fs::read(&p) {
                hasher.update(fname.as_bytes());
                hasher.update(&[0u8]);
                hasher.update(&bytes);
                hasher.update(&[0u8]);
            }
        }
        let mut shards: Vec<PathBuf> = fs::read_dir(model_path)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| {
                matches!(
                    p.extension().and_then(|e| e.to_str()),
                    Some("safetensors" | "ccn" | "gguf" | "bin")
                )
            })
            .collect();
        shards.sort();
        for sp in shards {
            hashed_any_weight = true;
            if let Some(name) = sp.file_name().and_then(|n| n.to_str()) {
                hasher.update(name.as_bytes());
                hasher.update(&[0u8]);
            }
            if !hash_file_full_or_sampled(&sp, &mut hasher, &mut full_budget) {
                all_full = false;
            }
        }
    } else if model_path.is_file() {
        hashed_any_weight = true;
        if !hash_file_full_or_sampled(model_path, &mut hasher, &mut full_budget) {
            all_full = false;
        }
    } else {
        hasher.update(model_path.to_string_lossy().as_bytes());
        return (hex_encode(&hasher.finalize()), "path_fallback".into());
    }

    let scope = if hashed_any_weight && all_full {
        "full_weights_sha256"
    } else if hashed_any_weight {
        "manifest_and_sampled_weights_sha256"
    } else {
        "config_only_sha256"
    };
    (hex_encode(&hasher.finalize()), scope.into())
}

pub fn hash_model_identity(model_path: &Path) -> String {
    hash_model_identity_with_scope(model_path).0
}

/// Compute canonical SHA-256 digests `(tokenizer_sha256, chat_template_sha256)` for the
/// tokenizer and chat-template files alongside `model_path` so `cocoon-record/3` ledgers
/// cryptographically bind prompt tokenization and chat formatting rules.
/// Returns empty string for either component when no corresponding files exist.
pub fn hash_tokenizer_and_template(model_path: &Path) -> (String, String) {
    let dir = if model_path.is_dir() {
        Some(model_path)
    } else {
        model_path.parent()
    };
    let Some(dir) = dir else {
        return (String::new(), String::new());
    };

    let hash_group = |domain: &[u8], files: &[&str]| -> String {
        let mut hasher = Sha256::new();
        hasher.update(domain);
        hasher.update(&[0u8]);
        let mut found = false;
        for &fname in files {
            let p = dir.join(fname);
            if let Ok(bytes) = fs::read(&p) {
                found = true;
                hasher.update(fname.as_bytes());
                hasher.update(&[0u8]);
                hasher.update(&(bytes.len() as u64).to_le_bytes());
                hasher.update(&bytes);
                hasher.update(&[0u8]);
            }
        }
        if found {
            hex_encode(&hasher.finalize())
        } else {
            String::new()
        }
    };

    let tok_sha = hash_group(
        b"cocoon-tok/1",
        &[
            "merges.txt",
            "special_tokens_map.json",
            "tiktoken.model",
            "tokenizer.json",
            "tokenizer.model",
            "vocab.json",
        ],
    );
    let tpl_sha = hash_group(
        b"cocoon-chat-tpl/1",
        &[
            "chat_template.jinja",
            "chat_template.json",
            "tokenizer_config.json",
        ],
    );
    (tok_sha, tpl_sha)
}

/// Compute SHA-256 of the running binary executable (`std::env::current_exe()`).
pub fn hash_current_binary() -> String {
    if let Ok(exe) = std::env::current_exe() {
        if let Ok(bytes) = fs::read(&exe) {
            return sha256_hex(&bytes);
        }
    }
    sha256_hex(b"unknown-binary")
}

/// Write a sensitive key file with owner-only permissions (`0o600` on Unix).
fn write_secret_file(path: &Path, content: &[u8]) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        let mut f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(path)
            .map_err(|e| format!("create secret {}: {e}", path.display()))?;
        f.write_all(content)
            .map_err(|e| format!("write secret {}: {e}", path.display()))?;
        f.sync_all()
            .map_err(|e| format!("sync secret {}: {e}", path.display()))?;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let mut f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .map_err(|e| format!("create secret {}: {e}", path.display()))?;
        f.write_all(content)
            .map_err(|e| format!("write secret {}: {e}", path.display()))?;
        f.sync_all()
            .map_err(|e| format!("sync secret {}: {e}", path.display()))?;
        Ok(())
    }
}

fn tighten_dir_perms(dir: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
    }
}

fn parse_key_32(bytes: &[u8], path: &Path) -> Result<[u8; 32], String> {
    if bytes.len() == 32 {
        let mut k = [0u8; 32];
        k.copy_from_slice(bytes);
        return Ok(k);
    }
    if let Ok(s) = std::str::from_utf8(bytes) {
        let dec = hex_decode(s.trim())?;
        if dec.len() == 32 {
            let mut k = [0u8; 32];
            k.copy_from_slice(&dec);
            return Ok(k);
        }
    }
    Err(format!("invalid 256-bit key file at {}", path.display()))
}

pub fn load_hmac_key_from_dir(keys_dir: &Path) -> Result<Option<[u8; 32]>, String> {
    let p = keys_dir.join(HMAC_KEY_FILENAME);
    if !p.exists() {
        return Ok(None);
    }
    let bytes = fs::read(&p).map_err(|e| format!("read hmac key {}: {e}", p.display()))?;
    parse_key_32(&bytes, &p).map(Some)
}

fn load_or_create_secret(path: &Path) -> Result<[u8; 32], String> {
    if path.exists() {
        let bytes = fs::read(path).map_err(|e| format!("read secret {}: {e}", path.display()))?;
        parse_key_32(&bytes, path)
    } else {
        let mut k = [0u8; 32];
        csprng_bytes(&mut k)?;
        write_secret_file(path, hex_encode(&k).as_bytes())?;
        Ok(k)
    }
}

fn load_deployment_secret(keys_dir: &Path) -> Result<Option<[u8; 32]>, String> {
    let p = keys_dir.join(DEPLOYMENT_SECRET_FILENAME);
    if !p.exists() {
        return Ok(None);
    }
    let bytes = fs::read(&p).map_err(|e| format!("read deployment secret {}: {e}", p.display()))?;
    parse_key_32(&bytes, &p).map(Some)
}

/// Fixed-bucket AEAD plaintext envelope magic (`CPAD` + 4-byte BE length + payload + 0x00 padding).
const PAYLOAD_PAD_MAGIC: &[u8; 4] = b"CPAD";
const PAYLOAD_MIN_BUCKET_BYTES: usize = 1024;

/// Pad payload plaintext to a power-of-two bucket (`>= 1024` bytes) before AES-256-GCM encryption
/// so ciphertext length does not reveal exact request/response byte length (A5).
fn pad_payload_bucket(plain: &[u8]) -> Result<Vec<u8>, String> {
    if plain.len() > u32::MAX as usize - 8 {
        return Err("payload exceeds maximum padded bucket size".into());
    }
    let min_needed = 8usize.saturating_add(plain.len());
    let bucket = min_needed
        .next_power_of_two()
        .max(PAYLOAD_MIN_BUCKET_BYTES);
    let mut out = vec![0u8; bucket];
    out[0..4].copy_from_slice(PAYLOAD_PAD_MAGIC);
    out[4..8].copy_from_slice(&(plain.len() as u32).to_be_bytes());
    out[8..8 + plain.len()].copy_from_slice(plain);
    Ok(out)
}

/// Remove and validate fixed-bucket AEAD plaintext padding.
fn unpad_payload_bucket(pt: &[u8]) -> Result<&[u8], String> {
    if pt.len() < 8 || &pt[0..4] != PAYLOAD_PAD_MAGIC {
        return Err("decrypted payload missing CPAD bucket header".into());
    }
    let len = u32::from_be_bytes([pt[4], pt[5], pt[6], pt[7]]) as usize;
    let end = 8usize
        .checked_add(len)
        .ok_or_else(|| "decrypted payload length overflow".to_string())?;
    if end > pt.len() {
        return Err(format!(
            "decrypted payload length {len} exceeds bucket size {}",
            pt.len()
        ));
    }
    if pt[end..].iter().any(|&b| b != 0) {
        return Err("non-zero padding byte in decrypted payload bucket".into());
    }
    Ok(&pt[8..end])
}

/// Index all surviving subject DEK files in `keys_dir` by their DEK-derived `subject_ref`.
fn index_subject_deks(keys_dir: &Path) -> Result<BTreeMap<String, [u8; 32]>, String> {
    let mut map = BTreeMap::new();
    let Ok(rd) = fs::read_dir(keys_dir) else {
        return Ok(map);
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if !p.is_file() {
            continue;
        }
        let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if fname == HMAC_KEY_FILENAME || fname == DEPLOYMENT_SECRET_FILENAME {
            continue;
        }
        if !fname.ends_with(".key") {
            continue;
        }
        let raw = fs::read(&p).map_err(|e| format!("read key {}: {e}", p.display()))?;
        let dek = parse_key_32(&raw, &p)?;
        let sref = derive_subject_ref(&dek);
        map.insert(sref, dek);
    }
    Ok(map)
}

fn compute_record_mac(hmac_key: &[u8; 32], seq: u64, prev_root_hash: &str, root_hash: &str) -> String {
    hmac_sha256_hex(
        hmac_key,
        format!("cocoon-mac/3|{seq}|{prev_root_hash}|{root_hash}").as_bytes(),
    )
}

fn compute_checkpoint_mac(
    hmac_key: &[u8; 32],
    seq: u64,
    total_records: u64,
    head_root_hash: &str,
) -> String {
    hmac_sha256_hex(
        hmac_key,
        format!("cocoon-ckpt/3|{seq}|{total_records}|{head_root_hash}").as_bytes(),
    )
}

/// Append-only Tier 1 cryptographic ledger (`cocoon-record/3`) with per-subject
/// AES-256-GCM DEKs, unlinkable subject references, salted hiding commitments,
/// keyed HMAC-SHA256 signing, and checkpoint anchor.
pub struct RecordLedger {
    dir: PathBuf,
    ledger_path: PathBuf,
    checkpoint_path: PathBuf,
    keys_dir: PathBuf,
    hmac_key: [u8; 32],
    deployment_secret: [u8; 32],
    signing_key: Option<[u8; 96]>,
    external_anchor_path: Option<PathBuf>,
    fingerprint: EngineFingerprint,
    next_seq: u64,
    last_root_hash: String,
}

fn path_is_inside_dir(candidate: &Path, dir: &Path) -> bool {
    let dir_c = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let cand_c = if candidate.exists() {
        fs::canonicalize(candidate).unwrap_or_else(|_| candidate.to_path_buf())
    } else if let Some(parent) = candidate.parent() {
        let pc = fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
        if let Some(name) = candidate.file_name() {
            pc.join(name)
        } else {
            pc
        }
    } else {
        candidate.to_path_buf()
    };
    cand_c.starts_with(&dir_c)
}

pub fn checkpoint_signing_message(
    seq: u64,
    total_records: u64,
    head_root_hash: &str,
    updated_utc_ms: u64,
) -> Vec<u8> {
    format!("{CHECKPOINT_SCHEMA}|{seq}|{total_records}|{head_root_hash}|{updated_utc_ms}").into_bytes()
}

impl RecordLedger {
    pub fn open(dir: &Path, fingerprint: EngineFingerprint) -> Result<Self, String> {
        let env_hmac = std::env::var("COCOON_RECORD_HMAC_KEY").ok().and_then(|s| {
            let dec = hex_decode(s.trim()).ok()?;
            let arr: [u8; 32] = dec.try_into().ok()?;
            Some(arr)
        });
        Self::open_with_hmac_key(dir, fingerprint, env_hmac)
    }

    pub fn open_with_hmac_key(
        dir: &Path,
        fingerprint: EngineFingerprint,
        explicit_hmac_key: Option<[u8; 32]>,
    ) -> Result<Self, String> {
        let keys_dir = dir.join("keys");
        fs::create_dir_all(&keys_dir)
            .map_err(|e| format!("create record dir {}: {e}", dir.display()))?;
        tighten_dir_perms(&keys_dir);

        let hmac_key = if let Some(k) = explicit_hmac_key {
            k
        } else {
            load_or_create_secret(&keys_dir.join(HMAC_KEY_FILENAME))?
        };
        let deployment_secret =
            load_or_create_secret(&keys_dir.join(DEPLOYMENT_SECRET_FILENAME))?;

        let ledger_path = dir.join("ledger.jsonl");
        let checkpoint_path = dir.join(CHECKPOINT_FILENAME);

        let mut next_seq = 0u64;
        let mut last_root_hash = GENESIS_HASH.to_string();
        if ledger_path.exists() {
            let raw = fs::read_to_string(&ledger_path)
                .map_err(|e| format!("read existing ledger {}: {e}", ledger_path.display()))?;
            for (idx, line) in raw.lines().enumerate() {
                let t = line.trim();
                if t.is_empty() {
                    continue;
                }
                let jv = parse_json(t)
                    .map_err(|e| format!("corrupt ledger line {}: {e}", idx + 1))?;
                let schema = jv.get("schema").and_then(|v| v.as_str()).unwrap_or("");
                if schema != RECORD_SCHEMA {
                    return Err(format!(
                        "existing ledger line {} uses schema '{schema}'; archive it before opening '{RECORD_SCHEMA}'",
                        idx + 1
                    ));
                }
                let seq = jv
                    .get("seq")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| format!("missing seq on ledger line {}", idx + 1))?;
                let rh = jv
                    .get("root_hash")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| format!("missing root_hash on ledger line {}", idx + 1))?;
                next_seq = seq + 1;
                last_root_hash = rh.to_string();
            }
        }

        let mut ledger = Self {
            dir: dir.to_path_buf(),
            ledger_path,
            checkpoint_path,
            keys_dir,
            hmac_key,
            deployment_secret,
            signing_key: None,
            external_anchor_path: None,
            fingerprint,
            next_seq,
            last_root_hash,
        };
        if let Ok(sk_path) = std::env::var("COCOON_CHECKPOINT_SIGNING_KEY") {
            let trimmed = sk_path.trim();
            if !trimmed.is_empty() {
                ledger.set_signing_key_file(Path::new(trimmed))?;
            }
        }
        if let Ok(anc_path) = std::env::var("COCOON_EXTERNAL_ANCHOR_LOG") {
            let trimmed = anc_path.trim();
            if !trimmed.is_empty() {
                ledger.set_external_anchor_path(PathBuf::from(trimmed))?;
            }
        }
        Ok(ledger)
    }

    /// Attach an ECDSA P-256 checkpoint signing private key stored OUTSIDE the ledger directory.
    /// Rejects any key path located inside the ledger directory to prevent operator key co-location.
    pub fn set_signing_key_file(&mut self, priv_path: &Path) -> Result<[u8; 65], String> {
        if path_is_inside_dir(priv_path, &self.dir) {
            return Err(format!(
                "refusing ECDSA signing key inside ledger directory ({}); place private key outside {} or in TPM/HSM/KMS",
                priv_path.display(),
                self.dir.display()
            ));
        }
        let raw = fs::read(priv_path)
            .map_err(|e| format!("read ECDSA signing key {}: {e}", priv_path.display()))?;
        let priv96 = ecdsa_p256_parse_privkey(&raw)?;
        let pub65 = ecdsa_p256_public_from_private(&priv96);
        self.signing_key = Some(priv96);
        Ok(pub65)
    }

    /// Attach an in-memory ECDSA P-256 signing private key (`X(32) || Y(32) || D(32)`).
    pub fn set_signing_key(&mut self, priv96: [u8; 96]) {
        self.signing_key = Some(priv96);
    }

    /// Configure an external append-only anchor series JSONL file located OUTSIDE the ledger directory
    /// (for export to WORM storage, witness co-signers, or RFC 3161 timestamping).
    pub fn set_external_anchor_path(&mut self, path: PathBuf) -> Result<(), String> {
        if path_is_inside_dir(&path, &self.dir) {
            return Err(format!(
                "refusing external anchor log inside ledger directory ({}); export anchors outside {}",
                path.display(),
                self.dir.display()
            ));
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("create external anchor dir {}: {e}", parent.display()))?;
            }
        }
        self.external_anchor_path = Some(path);
        Ok(())
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn ledger_path(&self) -> &Path {
        &self.ledger_path
    }

    pub fn checkpoint_path(&self) -> &Path {
        &self.checkpoint_path
    }

    pub fn keys_dir(&self) -> &Path {
        &self.keys_dir
    }

    pub fn hmac_key(&self) -> &[u8; 32] {
        &self.hmac_key
    }

    pub fn fingerprint(&self) -> &EngineFingerprint {
        &self.fingerprint
    }

    fn load_or_create_subject_dek(&self, subject_id: &str) -> Result<([u8; 32], String), String> {
        let slot_id = derive_dek_slot_id(&self.deployment_secret, subject_id);
        let p = self.keys_dir.join(format!("{slot_id}.key"));
        let dek = if p.exists() {
            let bytes = fs::read(&p).map_err(|e| format!("read key {}: {e}", p.display()))?;
            parse_key_32(&bytes, &p)?
        } else {
            let mut key = [0u8; 32];
            csprng_bytes(&mut key)?;
            write_secret_file(&p, hex_encode(&key).as_bytes())?;
            key
        };
        let subject_ref = derive_subject_ref(&dek);
        Ok((dek, subject_ref))
    }

    /// Append one decision turn to `ledger.jsonl` and advance `checkpoint.json`.
    pub fn append(&mut self, draft: &RecordDraft) -> Result<RecordedEntry, String> {
        let record_id = new_ulid("rec_");
        let seq = self.next_seq;
        let prev_root_hash = self.last_root_hash.clone();
        let created_utc_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        let pt_json = serialize_u32_array(&draft.prompt_token_ids);
        let ot_json = serialize_u32_array(&draft.output_token_ids);
        let lps_json = serialize_logprobs_array(&draft.token_logprobs);
        let resp_canon = format!(
            "{{\"reasoning_content\":{},\"text\":{},\"tool_calls\":{}}}",
            escape_json_str(&draft.reasoning_text),
            escape_json_str(&draft.response_text),
            if draft.tool_calls_json.is_empty() { "[]" } else { &draft.tool_calls_json },
        );

        // Fresh 256-bit per-record hiding salt stored exclusively inside encrypted payload.
        let mut commit_salt = [0u8; 32];
        csprng_bytes(&mut commit_salt)?;
        let commit_salt_hex = hex_encode(&commit_salt);

        let prompt_tokens_commitment = hiding_commit(&commit_salt, "cocoon-commit/3|ptok", pt_json.as_bytes());
        let output_tokens_commitment = hiding_commit(&commit_salt, "cocoon-commit/3|otok", ot_json.as_bytes());
        let logprobs_commitment = hiding_commit(&commit_salt, "cocoon-commit/3|lp", lps_json.as_bytes());
        let request_commitment = hiding_commit(&commit_salt, "cocoon-commit/3|req", draft.raw_request_json.as_bytes());
        let response_commitment = hiding_commit(&commit_salt, "cocoon-commit/3|resp", resp_canon.as_bytes());

        // Encrypt ALL content, metadata (finish_reason, lengths, sampling params), and commit_salt
        // under the subject's 256-bit AES-256-GCM DEK; ledger stores only DEK-derived subject_ref.
        let (dek, subject_ref) = self.load_or_create_subject_dek(&draft.subject_id)?;
        let mut nonce = [0u8; 12];
        csprng_bytes(&mut nonce)?;
        let payload_plain = format!(
            concat!(
                "{{",
                "\"commit_salt_hex\":{salt},",
                "\"finish_reason\":{fr},",
                "\"logprob_len\":{ll},",
                "\"output_len\":{ol},",
                "\"output_token_ids\":{ot},",
                "\"prompt_len\":{pl},",
                "\"prompt_token_ids\":{pt},",
                "\"raw_request\":{req},",
                "\"reasoning_content\":{reas},",
                "\"response_text\":{resp},",
                "\"seed\":{seed},",
                "\"subject_id\":{subj},",
                "\"temperature\":{temp},",
                "\"token_logprobs\":{lps},",
                "\"tool_calls\":{tc},",
                "\"top_k\":{top_k},",
                "\"top_p\":{top_p}",
                "}}"
            ),
            salt = escape_json_str(&commit_salt_hex),
            fr = escape_json_str(&draft.finish_reason),
            ll = draft.token_logprobs.len(),
            ol = draft.output_token_ids.len(),
            ot = ot_json,
            pl = draft.prompt_token_ids.len(),
            pt = pt_json,
            req = escape_json_str(&draft.raw_request_json),
            reas = escape_json_str(&draft.reasoning_text),
            resp = escape_json_str(&draft.response_text),
            seed = draft.seed,
            subj = escape_json_str(&draft.subject_id),
            temp = format_f32_compact(draft.temperature),
            lps = lps_json,
            tc = if draft.tool_calls_json.is_empty() { "[]" } else { &draft.tool_calls_json },
            top_k = draft.top_k,
            top_p = format_f32_compact(draft.top_p),
        );
        let plaintext_commitment = hiding_commit(&commit_salt, "cocoon-commit/3|plain", payload_plain.as_bytes());
        let padded_plain = pad_payload_bucket(payload_plain.as_bytes())?;
        let aad = format!("{RECORD_SCHEMA}|{record_id}|{seq}|{subject_ref}");
        let (ct, tag) = aes256_gcm_encrypt(&dek, &nonce, aad.as_bytes(), &padded_plain);
        let enc = EncryptedPayload {
            key_id: subject_ref.clone(),
            nonce_hex: hex_encode(&nonce),
            ciphertext_hex: hex_encode(&ct),
            tag_hex: hex_encode(&tag),
            plaintext_commitment,
        };

        // 1. Canonical opaque state root (ONLY salted hiding commitments)
        let state_raw = build_state_json_v3(
            &prompt_tokens_commitment,
            &output_tokens_commitment,
            &logprobs_commitment,
            &request_commitment,
            &response_commitment,
        );
        let state_jv = parse_json(&state_raw).map_err(|e| format!("state json error: {e}"))?;
        let state_canon = canonical_json(&state_jv);
        let state_root = sha256_hex(format!("cocoon-state/3|{state_canon}").as_bytes());

        // 2. Full record body (unlinkable DEK-derived subject_ref, zero plaintext content/metadata)
        let body_raw = format!(
            concat!(
                "{{",
                "\"created_utc_ms\":{ts},",
                "\"encrypted_payload\":{{\"ciphertext_hex\":{ct},\"key_id\":{kid},\"nonce_hex\":{nonce},\"plaintext_commitment\":{pc},\"tag_hex\":{tag}}},",
                "\"fingerprint\":{fp},",
                "\"model\":{model},",
                "\"prev_root_hash\":{prev},",
                "\"record_id\":{rid},",
                "\"schema\":{sch},",
                "\"seq\":{seq},",
                "\"state\":{st},",
                "\"state_root\":{sr},",
                "\"subject_ref\":{sref}",
                "}}"
            ),
            ts = created_utc_ms,
            ct = escape_json_str(&enc.ciphertext_hex),
            kid = escape_json_str(&enc.key_id),
            nonce = escape_json_str(&enc.nonce_hex),
            pc = escape_json_str(&enc.plaintext_commitment),
            tag = escape_json_str(&enc.tag_hex),
            fp = self.fingerprint.to_json_string(),
            model = escape_json_str(&draft.model),
            prev = escape_json_str(&prev_root_hash),
            rid = escape_json_str(&record_id),
            sch = escape_json_str(RECORD_SCHEMA),
            seq = seq,
            st = state_canon,
            sr = escape_json_str(&state_root),
            sref = escape_json_str(&subject_ref),
        );
        let body_jv = parse_json(&body_raw).map_err(|e| format!("record body json error: {e}"))?;
        let body_canon = canonical_json(&body_jv);
        let root_hash = sha256_hex(format!("cocoon-record/3|{state_root}|{body_canon}").as_bytes());
        let mac_hex = compute_record_mac(&self.hmac_key, seq, &prev_root_hash, &root_hash);

        let mut full_map = match body_jv {
            JsonValue::Object(m) => m,
            _ => unreachable!(),
        };
        full_map.insert("root_hash".into(), JsonValue::String(root_hash.clone()));
        full_map.insert("mac_hex".into(), JsonValue::String(mac_hex.clone()));
        let json_line = canonical_json(&JsonValue::Object(full_map));

        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.ledger_path)
            .map_err(|e| format!("open ledger {}: {e}", self.ledger_path.display()))?;
        writeln!(f, "{json_line}").map_err(|e| format!("write ledger: {e}"))?;
        f.sync_all().map_err(|e| format!("sync ledger: {e}"))?;

        // 3. Advance signed checkpoint anchor (HMAC + optional OS-native ECDSA P-256)
        let total_records = seq + 1;
        let ckpt_mac = compute_checkpoint_mac(&self.hmac_key, seq, total_records, &root_hash);
        let asym_sig: Option<(String, String)> = if let Some(ref sk) = self.signing_key {
            let msg = checkpoint_signing_message(seq, total_records, &root_hash, created_utc_ms);
            let sig64 = ecdsa_p256_sign(sk, &msg)?;
            let pub65 = ecdsa_p256_public_from_private(sk);
            Some((hex_encode(&sig64), sha256_hex(&pub65)))
        } else {
            None
        };
        let ckpt_json = if let Some((ref sig_hex, ref pub_sha)) = asym_sig {
            format!(
                "{{\"ecdsa_p256_sig_hex\":{},\"head_root_hash\":{},\"mac_hex\":{},\"schema\":{},\"seq\":{},\"signer_pubkey_sha256\":{},\"total_records\":{},\"updated_utc_ms\":{}}}",
                escape_json_str(sig_hex),
                escape_json_str(&root_hash),
                escape_json_str(&ckpt_mac),
                escape_json_str(CHECKPOINT_SCHEMA),
                seq,
                escape_json_str(pub_sha),
                total_records,
                created_utc_ms,
            )
        } else {
            format!(
                "{{\"head_root_hash\":{},\"mac_hex\":{},\"schema\":{},\"seq\":{},\"total_records\":{},\"updated_utc_ms\":{}}}",
                escape_json_str(&root_hash),
                escape_json_str(&ckpt_mac),
                escape_json_str(CHECKPOINT_SCHEMA),
                seq,
                total_records,
                created_utc_ms,
            )
        };
        let tmp_ckpt = self.dir.join("checkpoint.json.tmp");
        fs::write(&tmp_ckpt, ckpt_json.as_bytes())
            .map_err(|e| format!("write checkpoint tmp: {e}"))?;
        let _ = fs::rename(&tmp_ckpt, &self.checkpoint_path).or_else(|_| {
            fs::write(&self.checkpoint_path, ckpt_json.as_bytes())
        });

        // 4. Optional external anchor series export (append-only JSONL outside ledger dir)
        if let Some(ref anc_path) = self.external_anchor_path {
            let anc_line = if let Some((ref sig_hex, ref pub_sha)) = asym_sig {
                format!(
                    "{{\"ecdsa_p256_sig_hex\":{},\"head_root_hash\":{},\"schema\":{},\"seq\":{},\"signer_pubkey_sha256\":{},\"total_records\":{},\"updated_utc_ms\":{}}}",
                    escape_json_str(sig_hex),
                    escape_json_str(&root_hash),
                    escape_json_str(ANCHOR_SCHEMA),
                    seq,
                    escape_json_str(pub_sha),
                    total_records,
                    created_utc_ms,
                )
            } else {
                format!(
                    "{{\"head_root_hash\":{},\"schema\":{},\"seq\":{},\"total_records\":{},\"updated_utc_ms\":{}}}",
                    escape_json_str(&root_hash),
                    escape_json_str(ANCHOR_SCHEMA),
                    seq,
                    total_records,
                    created_utc_ms,
                )
            };
            let mut af = OpenOptions::new()
                .create(true)
                .append(true)
                .open(anc_path)
                .map_err(|e| format!("open external anchor {}: {e}", anc_path.display()))?;
            writeln!(af, "{anc_line}")
                .map_err(|e| format!("write external anchor {}: {e}", anc_path.display()))?;
            af.sync_all()
                .map_err(|e| format!("sync external anchor {}: {e}", anc_path.display()))?;
        }

        self.next_seq = total_records;
        self.last_root_hash = root_hash.clone();

        Ok(RecordedEntry {
            record_id,
            seq,
            state_root,
            root_hash,
            mac_hex,
            json_line,
        })
    }
}

/// GDPR Art. 17 Crypto-Shredding: securely zero-overwrite and delete a subject's 256-bit DEK.
/// Accepts either a raw `subject_id` (located via `deployment.secret`), a `dek_<32 hex>` slot ID,
/// or a DEK-derived `sref_<32 hex>` ledger reference.
pub fn shred_subject_key(keys_dir: &Path, subject_id: &str) -> Result<PathBuf, String> {
    let target_path = if subject_id.starts_with("dek_")
        && subject_id.len() == 36
        && subject_id[4..].bytes().all(|b| b.is_ascii_hexdigit())
    {
        keys_dir.join(format!("{subject_id}.key"))
    } else if subject_id.starts_with("sref_")
        && subject_id.len() == 37
        && subject_id[5..].bytes().all(|b| b.is_ascii_hexdigit())
    {
        let mut found = None;
        if let Ok(rd) = fs::read_dir(keys_dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                let Some(fname) = p.file_name().and_then(|s| s.to_str()) else { continue };
                if !fname.ends_with(".key") || fname == HMAC_KEY_FILENAME {
                    continue;
                }
                if let Ok(raw) = fs::read(&p) {
                    if let Ok(dek) = parse_key_32(&raw, &p) {
                        if derive_subject_ref(&dek) == subject_id {
                            found = Some(p);
                            break;
                        }
                    }
                }
            }
        }
        found.ok_or_else(|| format!("subject ref '{subject_id}' not found in {}", keys_dir.display()))?
    } else {
        let Some(deploy_secret) = load_deployment_secret(keys_dir)? else {
            return Err(format!(
                "missing {} in {}",
                DEPLOYMENT_SECRET_FILENAME,
                keys_dir.display()
            ));
        };
        let slot_id = derive_dek_slot_id(&deploy_secret, subject_id);
        keys_dir.join(format!("{slot_id}.key"))
    };

    if !target_path.exists() {
        return Err(format!(
            "subject key for '{}' not found at {}",
            subject_id,
            target_path.display()
        ));
    }
    if let Ok(mut f) = OpenOptions::new().write(true).open(&target_path) {
        let _ = f.write_all(&[0u8; 64]);
        let _ = f.sync_all();
    }
    fs::remove_file(&target_path)
        .map_err(|e| format!("remove key {}: {e}", target_path.display()))?;
    Ok(target_path)
}

#[derive(Clone, Debug)]
pub struct VerifiedRecordInfo {
    pub seq: u64,
    pub record_id: String,
    pub subject_id: String,
    pub key_id: String,
    pub payload_status: String,
    pub decrypted_payload: Option<String>,
    pub output_tokens: usize,
    pub logprob_tokens: usize,
}

#[derive(Clone, Debug)]
pub struct VerifySummary {
    pub total_records: usize,
    pub chain_head_hash: String,
    pub distinct_fingerprints: usize,
    pub decrypted_verified: usize,
    pub crypto_shredded: usize,
    pub hmac_verified: bool,
    pub checkpoint_verified: bool,
    pub asymmetric_sig_verified: bool,
    pub external_anchor_verified: bool,
    pub external_anchors_checked: usize,
    pub records: Vec<VerifiedRecordInfo>,
}

/// Full verification options for `cocoon-record/3` ledgers (WP-6).
#[derive(Clone, Copy, Default)]
pub struct VerifyOptions<'a> {
    pub keys_dir: Option<&'a Path>,
    pub hmac_key: Option<&'a [u8; 32]>,
    pub checkpoint_json: Option<&'a str>,
    pub signing_pubkey: Option<&'a [u8; 65]>,
    pub anchor_series_jsonl: Option<&'a str>,
}

/// Strict default offline verification of a `cocoon-record/3` ledger (A5).
///
/// Refuses unanchored or operator-trust-only inputs (including truncated ledgers without
/// external anchoring, Appendix B probe `g1`). For full strict verification, call
/// [`verify_ledger_jsonl_strict`] with an auditor-supplied ECDSA P-256 public key and
/// external anchor series. For explicitly unauthenticated chain-only inspection, call
/// [`verify_ledger_jsonl_unauthenticated`].
pub fn verify_ledger_jsonl(
    _raw: &str,
    _keys_dir: Option<&Path>,
) -> Result<VerifySummary, String> {
    Err(
        "strict default verify_ledger_jsonl refuses unanchored/unauthenticated checks; \
         supply an auditor public key and external anchor series via verify_ledger_jsonl_strict, \
         or call verify_ledger_jsonl_unauthenticated explicitly for chain-only inspection"
            .into(),
    )
}

/// Strictly verify a `cocoon-record/3` ledger requiring chain integrity, auditor-supplied
/// ECDSA P-256 signature verification, AND external anchor series verification (A5).
pub fn verify_ledger_jsonl_strict(
    raw: &str,
    opts: &VerifyOptions<'_>,
) -> Result<VerifySummary, String> {
    let sum = verify_ledger_jsonl_v3(raw, opts)?;
    if !sum.asymmetric_sig_verified || !sum.external_anchor_verified {
        return Err(format!(
            "strict verification requires both auditor ECDSA P-256 signature (verified={}) \
             and external anchor series (verified={}); operator-local HMAC/checkpoint is PARTIAL only",
            sum.asymmetric_sig_verified, sum.external_anchor_verified
        ));
    }
    Ok(sum)
}

/// Explicitly unauthenticated / partial chain-only verification (does NOT detect tail truncation
/// or operator history regeneration without external anchors and an auditor public key).
pub fn verify_ledger_jsonl_unauthenticated(
    raw: &str,
    keys_dir: Option<&Path>,
) -> Result<VerifySummary, String> {
    let hmac_key = match keys_dir {
        Some(kd) => load_hmac_key_from_dir(kd)?,
        None => None,
    };
    verify_ledger_jsonl_ex(raw, keys_dir, hmac_key.as_ref(), None)
}

pub fn verify_ledger_jsonl_ex(
    raw: &str,
    keys_dir: Option<&Path>,
    hmac_key: Option<&[u8; 32]>,
    checkpoint_json: Option<&str>,
) -> Result<VerifySummary, String> {
    verify_ledger_jsonl_v3(
        raw,
        &VerifyOptions {
            keys_dir,
            hmac_key,
            checkpoint_json,
            signing_pubkey: None,
            anchor_series_jsonl: None,
        },
    )
}

pub fn verify_ledger_jsonl_v3(
    raw: &str,
    opts: &VerifyOptions<'_>,
) -> Result<VerifySummary, String> {
    let keys_dir = opts.keys_dir;
    let hmac_key = opts.hmac_key;
    let checkpoint_json = opts.checkpoint_json;
    let mut expected_seq = 0u64;
    let mut expected_prev = GENESIS_HASH.to_string();
    let mut seq_root_hashes: Vec<String> = Vec::new();
    let mut fps: HashSet<String> = HashSet::new();
    let mut decrypted_verified = 0usize;
    let mut crypto_shredded = 0usize;
    let mut records = Vec::new();
    let dek_index: Option<BTreeMap<String, [u8; 32]>> = match keys_dir {
        Some(kd) => Some(index_subject_deks(kd)?),
        None => None,
    };
    let hmac_verified = hmac_key.is_some();

    for (line_idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ln = line_idx + 1;
        let jv = parse_json(trimmed).map_err(|e| format!("line {ln}: invalid JSON: {e}"))?;
        let mut map = match jv {
            JsonValue::Object(m) => m,
            _ => return Err(format!("line {ln}: expected JSON object")),
        };

        let schema = map
            .get("schema")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("line {ln}: missing schema"))?
            .to_string();
        if schema != RECORD_SCHEMA {
            return Err(format!(
                "line {ln}: unsupported schema '{schema}' (expected '{RECORD_SCHEMA}')"
            ));
        }

        let seq = map
            .get("seq")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("line {ln}: missing seq"))?;
        if seq != expected_seq {
            return Err(format!(
                "line {ln}: sequence gap or reorder (expected seq={expected_seq}, got seq={seq})"
            ));
        }

        let record_id = map
            .get("record_id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("line {ln}: missing record_id"))?
            .to_string();
        let subject_ref_field = map
            .get("subject_ref")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("line {ln}: missing subject_ref"))?
            .to_string();

        let prev_hash = map
            .get("prev_root_hash")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("line {ln}: missing prev_root_hash"))?
            .to_string();
        if prev_hash != expected_prev {
            return Err(format!(
                "line {ln} ({record_id}): hash chain broken (prev_root_hash={prev_hash} != expected {expected_prev})"
            ));
        }

        let stored_state_root = map
            .get("state_root")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("line {ln}: missing state_root"))?
            .to_string();
        let (computed_state_root, pt_comm, ot_comm, lp_comm, req_comm, resp_comm) = {
            let state_val = map
                .get("state")
                .ok_or_else(|| format!("line {ln}: missing state"))?;
            let state_canon = canonical_json(state_val);
            let csr = sha256_hex(format!("cocoon-state/3|{state_canon}").as_bytes());
            let pc = state_val
                .get("prompt_tokens_commitment")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let oc = state_val
                .get("output_tokens_commitment")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let lc = state_val
                .get("logprobs_commitment")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let reqc = state_val
                .get("request_commitment")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let respc = state_val
                .get("response_commitment")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            (csr, pc, oc, lc, reqc, respc)
        };
        if stored_state_root != computed_state_root {
            return Err(format!(
                "line {ln} ({record_id}): state_root tampered (stored={stored_state_root} != computed={computed_state_root})"
            ));
        }

        let stored_root_hash = match map.remove("root_hash") {
            Some(JsonValue::String(s)) => s,
            _ => return Err(format!("line {ln} ({record_id}): missing root_hash")),
        };
        let stored_mac_hex = match map.remove("mac_hex") {
            Some(JsonValue::String(s)) => s,
            _ => return Err(format!("line {ln} ({record_id}): missing mac_hex")),
        };

        let body_canon = canonical_json(&JsonValue::Object(map.clone()));
        let computed_root_hash =
            sha256_hex(format!("cocoon-record/3|{computed_state_root}|{body_canon}").as_bytes());
        if stored_root_hash != computed_root_hash {
            return Err(format!(
                "line {ln} ({record_id}): root_hash tampered (stored={stored_root_hash} != computed={computed_root_hash})"
            ));
        }

        if let Some(hk) = hmac_key {
            let expected_mac = compute_record_mac(hk, seq, &prev_hash, &computed_root_hash);
            if !ct_eq(stored_mac_hex.as_bytes(), expected_mac.as_bytes()) {
                return Err(format!(
                    "line {ln} ({record_id}): HMAC-SHA256 signature invalid (ledger forged or wrong key)"
                ));
            }
        }

        if let Some(fp) = map.get("fingerprint") {
            fps.insert(sha256_hex(canonical_json(fp).as_bytes()));
        }

        // Verify AES-256-GCM encrypted payload or GDPR crypto-shredded tombstone
        let mut key_id_out = subject_ref_field.clone();
        let mut subject_display = subject_ref_field;
        let mut payload_status = "unencrypted".to_string();
        let mut decrypted_payload = None;
        let mut output_tokens = 0usize;
        let mut logprob_tokens = 0usize;

        if let Some(ep) = map.get("encrypted_payload").and_then(|v| v.as_obj()) {
            let kid = ep
                .get("key_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("line {ln}: missing encrypted_payload.key_id"))?
                .to_string();
            key_id_out = kid.clone();
            if let Some(ref idx_map) = dek_index {
                if let Some(&key) = idx_map.get(&kid) {
                    let nonce_b = hex_decode(
                        ep.get("nonce_hex")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| format!("line {ln}: missing nonce_hex"))?,
                    )?;
                    let ct_b = hex_decode(
                        ep.get("ciphertext_hex")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| format!("line {ln}: missing ciphertext_hex"))?,
                    )?;
                    let tag_b = hex_decode(
                        ep.get("tag_hex")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| format!("line {ln}: missing tag_hex"))?,
                    )?;
                    let pcomm = ep
                        .get("plaintext_commitment")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| format!("line {ln}: missing plaintext_commitment"))?;
                    if nonce_b.len() != 12 || tag_b.len() != 16 {
                        return Err(format!("line {ln}: bad AES-GCM nonce/tag length"));
                    }
                    let mut nonce = [0u8; 12];
                    nonce.copy_from_slice(&nonce_b);
                    let mut tag = [0u8; 16];
                    tag.copy_from_slice(&tag_b);
                    let aad = format!("{RECORD_SCHEMA}|{record_id}|{seq}|{kid}");
                    let pt_padded = aes256_gcm_decrypt(&key, &nonce, aad.as_bytes(), &ct_b, &tag)
                        .map_err(|e| format!("line {ln} ({record_id}): AES-GCM decrypt failed: {e}"))?;
                    let pt = unpad_payload_bucket(&pt_padded)
                        .map_err(|e| format!("line {ln} ({record_id}): {e}"))?;
                    let pt_str = String::from_utf8(pt.to_vec())
                        .map_err(|e| format!("line {ln}: decrypted payload utf8: {e}"))?;
                    let pt_jv = parse_json(&pt_str)
                        .map_err(|e| format!("line {ln}: decrypted payload json: {e}"))?;

                    let salt_hex = pt_jv
                        .get("commit_salt_hex")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| format!("line {ln}: decrypted payload missing commit_salt_hex"))?;
                    let salt_vec = hex_decode(salt_hex)?;
                    let commit_salt: [u8; 32] = salt_vec
                        .try_into()
                        .map_err(|_| format!("line {ln}: invalid commit_salt_hex length"))?;

                    // Verify hiding commitments using decrypted per-record salt
                    let actual_pcomm = hiding_commit(&commit_salt, "cocoon-commit/3|plain", pt);
                    if !ct_eq(actual_pcomm.as_bytes(), pcomm.as_bytes()) {
                        return Err(format!(
                            "line {ln} ({record_id}): decrypted plaintext_commitment mismatch"
                        ));
                    }
                    if let Some(s) = pt_jv.get("subject_id").and_then(|v| v.as_str()) {
                        subject_display = s.to_string();
                    }
                    output_tokens = pt_jv.get("output_len").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    logprob_tokens = pt_jv.get("logprob_len").and_then(|v| v.as_u64()).unwrap_or(0) as usize;

                    if let Some(pt_arr) = pt_jv.get("prompt_token_ids") {
                        let c = hiding_commit(&commit_salt, "cocoon-commit/3|ptok", canonical_json(pt_arr).as_bytes());
                        if !pt_comm.is_empty() && !ct_eq(c.as_bytes(), pt_comm.as_bytes()) {
                            return Err(format!("line {ln}: prompt_tokens_commitment mismatch"));
                        }
                    }
                    if let Some(ot_arr) = pt_jv.get("output_token_ids") {
                        let c = hiding_commit(&commit_salt, "cocoon-commit/3|otok", canonical_json(ot_arr).as_bytes());
                        if !ot_comm.is_empty() && !ct_eq(c.as_bytes(), ot_comm.as_bytes()) {
                            return Err(format!("line {ln}: output_tokens_commitment mismatch"));
                        }
                    }
                    if let Some(lp_arr) = pt_jv.get("token_logprobs") {
                        let c = hiding_commit(&commit_salt, "cocoon-commit/3|lp", canonical_json(lp_arr).as_bytes());
                        if !lp_comm.is_empty() && !ct_eq(c.as_bytes(), lp_comm.as_bytes()) {
                            return Err(format!("line {ln}: logprobs_commitment mismatch"));
                        }
                    }
                    if let Some(raw_req) = pt_jv.get("raw_request").and_then(|v| v.as_str()) {
                        let c = hiding_commit(&commit_salt, "cocoon-commit/3|req", raw_req.as_bytes());
                        if !req_comm.is_empty() && !ct_eq(c.as_bytes(), req_comm.as_bytes()) {
                            return Err(format!("line {ln}: request_commitment mismatch"));
                        }
                    }
                    if let (Some(resp_t), Some(reas_t), Some(tc_val)) = (
                        pt_jv.get("response_text").and_then(|v| v.as_str()),
                        pt_jv.get("reasoning_content").and_then(|v| v.as_str()),
                        pt_jv.get("tool_calls"),
                    ) {
                        let resp_canon = format!(
                            "{{\"reasoning_content\":{},\"text\":{},\"tool_calls\":{}}}",
                            escape_json_str(reas_t),
                            escape_json_str(resp_t),
                            canonical_json(tc_val),
                        );
                        let c = hiding_commit(&commit_salt, "cocoon-commit/3|resp", resp_canon.as_bytes());
                        if !resp_comm.is_empty() && !ct_eq(c.as_bytes(), resp_comm.as_bytes()) {
                            return Err(format!("line {ln}: response_commitment mismatch"));
                        }
                    }

                    decrypted_verified += 1;
                    payload_status = "decrypted_ok".into();
                    decrypted_payload = Some(pt_str);
                } else {
                    crypto_shredded += 1;
                    payload_status = "crypto_shredded".into();
                }
            } else {
                payload_status = "encrypted_key_unchecked".into();
            }
        }

        records.push(VerifiedRecordInfo {
            seq,
            record_id,
            subject_id: subject_display,
            key_id: key_id_out,
            payload_status,
            decrypted_payload,
            output_tokens,
            logprob_tokens,
        });
        seq_root_hashes.push(computed_root_hash.clone());
        expected_seq += 1;
        expected_prev = computed_root_hash;
    }

    if records.is_empty() {
        return Err("ledger is empty (0 records)".into());
    }

    let mut checkpoint_verified = false;
    let mut asymmetric_sig_verified = false;
    if let Some(ckpt_raw) = checkpoint_json {
        let cjv = parse_json(ckpt_raw.trim())
            .map_err(|e| format!("checkpoint invalid JSON: {e}"))?;
        let c_schema = cjv.get("schema").and_then(|v| v.as_str()).unwrap_or("");
        if c_schema != CHECKPOINT_SCHEMA {
            return Err(format!("unsupported checkpoint schema '{c_schema}'"));
        }
        let c_total = cjv
            .get("total_records")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| "checkpoint missing total_records".to_string())?;
        let c_seq = cjv
            .get("seq")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| "checkpoint missing seq".to_string())?;
        let c_head = cjv
            .get("head_root_hash")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "checkpoint missing head_root_hash".to_string())?;
        let c_mac = cjv
            .get("mac_hex")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "checkpoint missing mac_hex".to_string())?;
        let c_ts = cjv
            .get("updated_utc_ms")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| "checkpoint missing updated_utc_ms".to_string())?;

        if let Some(hk) = hmac_key {
            let expected_cmac = compute_checkpoint_mac(hk, c_seq, c_total, c_head);
            if !ct_eq(c_mac.as_bytes(), expected_cmac.as_bytes()) {
                return Err("checkpoint HMAC invalid (tampered or wrong key)".into());
            }
        }
        if let Some(pk65) = opts.signing_pubkey {
            let sig_hex = cjv
                .get("ecdsa_p256_sig_hex")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    "checkpoint missing ecdsa_p256_sig_hex (unsigned checkpoint rejected under --pubkey)".to_string()
                })?;
            let sig_vec = hex_decode(sig_hex)?;
            let sig64: [u8; 64] = sig_vec
                .try_into()
                .map_err(|_| "checkpoint ecdsa_p256_sig_hex must be 64 bytes (128 hex chars)".to_string())?;
            if let Some(psha) = cjv.get("signer_pubkey_sha256").and_then(|v| v.as_str()) {
                let expected_psha = sha256_hex(pk65);
                if !ct_eq(psha.as_bytes(), expected_psha.as_bytes()) {
                    return Err("checkpoint signer_pubkey_sha256 does not match provided --pubkey".into());
                }
            }
            let msg = checkpoint_signing_message(c_seq, c_total, c_head, c_ts);
            if !ecdsa_p256_verify(pk65, &msg, &sig64)? {
                return Err("checkpoint ECDSA P-256 signature INVALID (forged or regenerated ledger)".into());
            }
            asymmetric_sig_verified = true;
        }
        if c_total as usize != records.len() || c_head != expected_prev {
            return Err(format!(
                "ledger truncation or fork detected: checkpoint expects {} records (head {}), ledger has {} records (head {})",
                c_total,
                &c_head[..c_head.len().min(16)],
                records.len(),
                &expected_prev[..expected_prev.len().min(16)],
            ));
        }
        checkpoint_verified = true;
    }

    let mut external_anchor_verified = false;
    let mut external_anchors_checked = 0usize;
    if let Some(anc_raw) = opts.anchor_series_jsonl {
        let mut prev_seq: Option<u64> = None;
        let mut max_total: u64 = 0;
        for (idx, line) in anc_raw.lines().enumerate() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            let ln = idx + 1;
            let ajv = parse_json(t)
                .map_err(|e| format!("anchor series line {ln}: invalid JSON: {e}"))?;
            let asch = ajv.get("schema").and_then(|v| v.as_str()).unwrap_or("");
            if asch != ANCHOR_SCHEMA {
                return Err(format!("anchor series line {ln}: unsupported schema '{asch}'"));
            }
            let a_seq = ajv
                .get("seq")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| format!("anchor series line {ln}: missing seq"))?;
            let a_total = ajv
                .get("total_records")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| format!("anchor series line {ln}: missing total_records"))?;
            let a_head = ajv
                .get("head_root_hash")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("anchor series line {ln}: missing head_root_hash"))?;
            let a_ts = ajv
                .get("updated_utc_ms")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| format!("anchor series line {ln}: missing updated_utc_ms"))?;
            if let Some(ps) = prev_seq {
                if a_seq <= ps {
                    return Err(format!(
                        "anchor series line {ln}: non-monotonic seq {a_seq} <= previous {ps}"
                    ));
                }
            }
            if let Some(pk65) = opts.signing_pubkey {
                let sig_hex = ajv
                    .get("ecdsa_p256_sig_hex")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        format!("anchor series line {ln}: missing ecdsa_p256_sig_hex under --pubkey")
                    })?;
                let sig_vec = hex_decode(sig_hex)?;
                let sig64: [u8; 64] = sig_vec
                    .try_into()
                    .map_err(|_| format!("anchor series line {ln}: invalid ECDSA sig length"))?;
                let msg = checkpoint_signing_message(a_seq, a_total, a_head, a_ts);
                if !ecdsa_p256_verify(pk65, &msg, &sig64)? {
                    return Err(format!(
                        "anchor series line {ln}: ECDSA P-256 signature INVALID"
                    ));
                }
                asymmetric_sig_verified = true;
            }
            if (a_seq as usize) >= seq_root_hashes.len() {
                return Err(format!(
                    "ledger truncation detected against external anchor line {ln}: anchor seq={a_seq} (total_records={a_total}) exceeds ledger length {}",
                    seq_root_hashes.len()
                ));
            }
            if seq_root_hashes[a_seq as usize] != a_head {
                return Err(format!(
                    "ledger regeneration or fork detected against external anchor line {ln} at seq={a_seq}: anchored root {} != ledger root {}",
                    &a_head[..a_head.len().min(16)],
                    &seq_root_hashes[a_seq as usize][..16],
                ));
            }
            prev_seq = Some(a_seq);
            if a_total > max_total {
                max_total = a_total;
            }
            external_anchors_checked += 1;
        }
        if external_anchors_checked == 0 {
            return Err("external anchor series is empty (0 anchors)".into());
        }
        if (records.len() as u64) < max_total {
            return Err(format!(
                "ledger truncation detected against external anchor series: expects >= {max_total} records, ledger has {}",
                records.len()
            ));
        }
        external_anchor_verified = true;
    }

    if opts.signing_pubkey.is_some() && !asymmetric_sig_verified {
        return Err("signing --pubkey was provided but neither checkpoint nor anchor series was supplied to verify".into());
    }

    Ok(VerifySummary {
        total_records: records.len(),
        chain_head_hash: expected_prev,
        distinct_fingerprints: fps.len(),
        decrypted_verified,
        crypto_shredded,
        hmac_verified,
        checkpoint_verified,
        asymmetric_sig_verified,
        external_anchor_verified,
        external_anchors_checked,
        records,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_fp() -> EngineFingerprint {
        EngineFingerprint {
            model_sha256: sha256_hex(b"model-test"),
            model_hash_scope: "full_weights_sha256".into(),
            binary_sha256: sha256_hex(b"bin-test"),
            engine_build_id: crate::profile::ENGINE_BUILD_ID.to_string(),
            git_dirty: false,
            numeric_profile_sha256: sha256_hex(b"profile-test"),
            engine_version: "kvark-cocoon/0.9.0-beta".into(),
            architecture: "qwen4".into(),
            quant_mode: "fp8_e4m3_b128/W8A8".into(),
            kv_dtype: "bf16".into(),
            prefill_chunk: 128,
            max_batch: 8,
            max_seq: 4096,
            tp_size: 1,
            ep_size: 1,
            spec_config: "mtp=0".into(),
            gpu: "NVIDIA H200".into(),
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
    fn tier1_record_chain_tamper_and_gdpr_shred_end_to_end() {
        let dir = std::env::temp_dir().join(format!("cocoon_rec_v3_test_{}", new_ulid("")));
        let mut ledger = RecordLedger::open(&dir, test_fp()).unwrap();

        let d1 = RecordDraft {
            model: "Sparkle-2.0".into(),
            subject_id: "alice@eu".into(),
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: 42,
            prompt_token_ids: vec![13371, 24482, 35593],
            output_token_ids: vec![46604, 57715],
            token_logprobs: vec![
                TokenLogprobRecord {
                    token_id: 46604,
                    logprob: -0.0125,
                    top_logprobs: vec![(46604, -0.0125), (99112, -4.5)],
                },
                TokenLogprobRecord {
                    token_id: 57715,
                    logprob: -0.25,
                    top_logprobs: vec![(57715, -0.25)],
                },
            ],
            finish_reason: "stop".into(),
            raw_request_json: r#"{"messages":[{"role":"user","content":"Approve loan for Alice?"}]}"#.into(),
            response_text: "Approved.".into(),
            reasoning_text: "Checked score.".into(),
            tool_calls_json: "[]".into(),
        };
        let d2 = RecordDraft {
            subject_id: "alice_eu".into(),
            response_text: "Declined.".into(),
            ..d1.clone()
        };

        let e1 = ledger.append(&d1).unwrap();
        let e2 = ledger.append(&d2).unwrap();
        assert_eq!(e1.seq, 0);
        assert_eq!(e2.seq, 1);

        let raw = fs::read_to_string(ledger.ledger_path()).unwrap();
        let ckpt = fs::read_to_string(ledger.checkpoint_path()).unwrap();

        // Plaintext GDPR check: zero content, tokens, subject, or finish_reason/sampling metadata
        // Strip random AES-GCM ciphertext hex before scanning short numeric token IDs to avoid
        // false-positive 5-digit decimal matches inside random ciphertext bytes.
        let mut raw_no_ct = String::new();
        for line in raw.lines() {
            if let Some(pos) = line.find("\"payload_ciphertext_hex\":\"") {
                let start = pos + "\"payload_ciphertext_hex\":\"".len();
                if let Some(end_rel) = line[start..].find('"') {
                    raw_no_ct.push_str(&line[..start]);
                    raw_no_ct.push_str(&line[start + end_rel..]);
                    raw_no_ct.push('\n');
                    continue;
                }
            }
            raw_no_ct.push_str(line);
            raw_no_ct.push('\n');
        }
        assert!(!raw_no_ct.contains(":13371") && !raw_no_ct.contains("\"13371\""));
        assert!(!raw_no_ct.contains(":46604") && !raw_no_ct.contains("\"46604\""));
        assert!(!raw.contains("alice@eu"));
        assert!(!raw.contains("Approve loan"));
        assert!(!raw.contains("\"finish_reason\""));
        assert!(!raw.contains("\"temperature\""));
        assert!(!raw.contains("\"prompt_len\""));
        assert!(!raw.contains("\"output_len\""));

        // Full verification with HMAC + checkpoint anchor + both DEKs -> PASS
        let s1 = verify_ledger_jsonl_ex(&raw, Some(ledger.keys_dir()), Some(ledger.hmac_key()), Some(&ckpt)).unwrap();
        assert_eq!(s1.total_records, 2);
        assert_eq!(s1.decrypted_verified, 2);
        assert_eq!(s1.crypto_shredded, 0);
        assert!(s1.hmac_verified);
        assert!(s1.checkpoint_verified);
        assert_ne!(s1.records[0].key_id, s1.records[1].key_id);
        assert_eq!(s1.records[0].output_tokens, 2);
        assert!(s1.records[0].decrypted_payload.as_deref().unwrap().contains("13371"));

        // Single-byte tamper -> must fail
        let tampered = raw.replace("\"model\":\"Sparkle-2.0\"", "\"model\":\"Sparkle-9.9\"");
        assert!(verify_ledger_jsonl_ex(&tampered, Some(ledger.keys_dir()), Some(ledger.hmac_key()), Some(&ckpt)).is_err());

        // Tail truncation (drop last record) -> must fail against checkpoint anchor
        let truncated = raw.lines().next().unwrap();
        assert!(verify_ledger_jsonl_ex(truncated, Some(ledger.keys_dir()), Some(ledger.hmac_key()), Some(&ckpt)).is_err());

        // Unauthorized regeneration under wrong HMAC key -> must fail
        let wrong_hmac = [0xAAu8; 32];
        assert!(verify_ledger_jsonl_ex(&raw, Some(ledger.keys_dir()), Some(&wrong_hmac), Some(&ckpt)).is_err());

        // GDPR Art. 17 crypto-shred `alice@eu` -> `alice_eu` remains intact and decryptable
        shred_subject_key(ledger.keys_dir(), "alice@eu").unwrap();
        let s2 = verify_ledger_jsonl_ex(&raw, Some(ledger.keys_dir()), Some(ledger.hmac_key()), Some(&ckpt)).unwrap();
        assert_eq!(s2.total_records, 2);
        assert_eq!(s2.decrypted_verified, 1);
        assert_eq!(s2.crypto_shredded, 1);
        assert_eq!(s2.records[0].payload_status, "crypto_shredded");
        assert!(s2.records[0].decrypted_payload.is_none());
        assert_eq!(s2.records[1].payload_status, "decrypted_ok");
        assert_eq!(s2.records[1].subject_id, "alice_eu");

        let _ = fs::remove_dir_all(&dir);
    }

    /// Regression test reproducing Appendix A erasure probe:
    /// After shredding, an outsider with only `ledger.jsonl` (or even with `deployment.secret`)
    /// cannot confirm (a) subject, (b) guessed request, or (c) low-entropy outcome ("REJECTED"),
    /// and `finish_reason` / token lengths / sampling params are absent from plaintext.
    #[test]
    fn appendix_a_erasure_probe_finds_no_match() {
        let dir = std::env::temp_dir().join(format!("cocoon_wp6_probe_{}", new_ulid("")));
        let mut ledger = RecordLedger::open(&dir, test_fp()).unwrap();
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
        // Append a second identical record for the SAME subject to verify salted commitments
        // also hide equality across identical requests/responses.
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

        shred_subject_key(ledger.keys_dir(), "alice@example.eu").unwrap();
        let raw = fs::read_to_string(ledger.ledger_path()).unwrap();
        let lines: Vec<&str> = raw.lines().collect();
        assert_eq!(lines.len(), 2);

        let j0 = parse_json(lines[0]).unwrap();
        let j1 = parse_json(lines[1]).unwrap();

        // (a) Subject linkage: neither unkeyed subject_key_id nor deployment-secret slot matches subject_ref
        let sref = j0.get("subject_ref").and_then(|v| v.as_str()).unwrap();
        let unkeyed_guess = subject_key_id("alice@example.eu");
        assert_ne!(sref, unkeyed_guess);
        let deploy_secret = load_deployment_secret(ledger.keys_dir()).unwrap().unwrap();
        let slot_guess = derive_dek_slot_id(&deploy_secret, "alice@example.eu");
        assert_ne!(sref, slot_guess);
        assert!(j0.get("subject_key_id").is_none());

        // (b) Guessed request confirmation: unsalted sha256(request) must not match request_commitment
        let req_comm0 = j0.get("state").unwrap().get("request_commitment").and_then(|v| v.as_str()).unwrap();
        let req_comm1 = j1.get("state").unwrap().get("request_commitment").and_then(|v| v.as_str()).unwrap();
        assert_ne!(req_comm0, sha256_hex(request.as_bytes()));
        assert_ne!(req_comm0, req_comm1, "per-record salt must prevent cross-record equality leakage");

        // (c) Low-entropy outcome confirmation: APPROVED / REJECTED must not match response_commitment
        let resp_comm0 = j0.get("state").unwrap().get("response_commitment").and_then(|v| v.as_str()).unwrap();
        let resp_comm1 = j1.get("state").unwrap().get("response_commitment").and_then(|v| v.as_str()).unwrap();
        for cand in ["APPROVED", "REJECTED"] {
            let enc = format!("{{\"reasoning_content\":\"\",\"text\":\"{cand}\",\"tool_calls\":[]}}");
            assert_ne!(resp_comm0, sha256_hex(enc.as_bytes()));
            assert_ne!(resp_comm0, sha256_hex(cand.as_bytes()));
        }
        assert_ne!(resp_comm0, resp_comm1);

        // Plaintext metadata stripped: finish_reason, lengths, sampling params absent from clear ledger
        assert!(j0.get("finish_reason").is_none());
        assert!(!lines[0].contains("finish_reason"));
        assert!(!lines[0].contains("temperature"));
        assert!(!lines[0].contains("prompt_len"));
        assert!(!lines[0].contains("output_len"));

        // Unauthenticated chain-only inspection still works explicitly (while default strict API refuses)
        assert!(verify_ledger_jsonl(&raw, None).is_err());
        let v = verify_ledger_jsonl_unauthenticated(&raw, None).unwrap();
        assert_eq!(v.records[0].payload_status, "encrypted_key_unchecked");
        assert!(!v.hmac_verified);
        assert!(!v.checkpoint_verified);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn truncation_and_regeneration_detected() {
        let dir = std::env::temp_dir().join(format!("cocoon_wp6_trunc_{}", new_ulid("")));
        let mut ledger = RecordLedger::open(&dir, test_fp()).unwrap();
        for i in 0..3 {
            ledger
                .append(&RecordDraft {
                    model: "m".into(),
                    subject_id: format!("user-{i}@example.eu"),
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 0,
                    seed: i as u64,
                    prompt_token_ids: vec![1, 2, i as u32],
                    output_token_ids: vec![10 + i as u32],
                    token_logprobs: vec![],
                    finish_reason: "stop".into(),
                    raw_request_json: format!("{{\"i\":{i}}}"),
                    response_text: format!("resp-{i}"),
                    reasoning_text: "".into(),
                    tool_calls_json: "[]".into(),
                })
                .unwrap();
        }
        let raw = fs::read_to_string(ledger.ledger_path()).unwrap();
        let ckpt = fs::read_to_string(ledger.checkpoint_path()).unwrap();
        let orig_hmac = *ledger.hmac_key();

        // 3 -> 2 truncation fails against checkpoint
        let cut2: String = raw.lines().take(2).collect::<Vec<_>>().join("\n");
        assert!(verify_ledger_jsonl_ex(&cut2, Some(ledger.keys_dir()), Some(&orig_hmac), Some(&ckpt)).is_err());

        // Regenerated ledger in a fresh directory with a new HMAC key fails against original key/anchor
        let dir2 = std::env::temp_dir().join(format!("cocoon_wp6_regen_{}", new_ulid("")));
        let mut ledger2 = RecordLedger::open(&dir2, test_fp()).unwrap();
        for i in 0..3 {
            ledger2
                .append(&RecordDraft {
                    model: "m".into(),
                    subject_id: format!("user-{i}@example.eu"),
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 0,
                    seed: i as u64,
                    prompt_token_ids: vec![1, 2, i as u32],
                    output_token_ids: vec![99],
                    token_logprobs: vec![],
                    finish_reason: "stop".into(),
                    raw_request_json: format!("{{\"i\":{i}}}"),
                    response_text: "FORGED".into(),
                    reasoning_text: "".into(),
                    tool_calls_json: "[]".into(),
                })
                .unwrap();
        }
        let raw2 = fs::read_to_string(ledger2.ledger_path()).unwrap();
        assert!(verify_ledger_jsonl_ex(&raw2, Some(ledger2.keys_dir()), Some(&orig_hmac), Some(&ckpt)).is_err());

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&dir2);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn wp6_asymmetric_ecdsa_p256_external_anchor_and_regeneration_regression() {
        use crate::crypto::{ecdsa_p256_parse_pubkey, ecdsa_p256_pubkey_to_pem};

        let base = std::env::temp_dir().join(format!("cocoon_wp6_asym_{}", new_ulid("")));
        let ledger_dir = base.join("ledger");
        let ext_dir = base.join("external_witness");
        fs::create_dir_all(&ext_dir).unwrap();

        let (pub65, priv96) = crate::crypto::ecdsa_p256_generate_keypair().unwrap();
        let priv_path = ext_dir.join("signer_p256.priv");
        let pub_pem_path = ext_dir.join("signer_p256.pub.pem");
        let anchor_log = ext_dir.join("anchors.jsonl");
        fs::write(&priv_path, hex_encode(&priv96)).unwrap();
        fs::write(&pub_pem_path, ecdsa_p256_pubkey_to_pem(&pub65)).unwrap();

        let mut ledger = RecordLedger::open(&ledger_dir, test_fp()).unwrap();
        // Private signing key & external anchor log inside ledger dir MUST be rejected
        let bad_priv = ledger_dir.join("bad_priv.key");
        fs::write(&bad_priv, hex_encode(&priv96)).unwrap();
        assert!(ledger.set_signing_key_file(&bad_priv).is_err());
        assert!(ledger.set_external_anchor_path(ledger_dir.join("bad_anc.jsonl")).is_err());
        let _ = fs::remove_file(&bad_priv);

        // Attach external signing key & external WORM anchor log
        let loaded_pub = ledger.set_signing_key_file(&priv_path).unwrap();
        assert_eq!(loaded_pub, pub65);
        ledger.set_external_anchor_path(anchor_log.clone()).unwrap();

        for i in 0..3 {
            ledger
                .append(&RecordDraft {
                    model: "Sparkle-2.0".into(),
                    subject_id: format!("subj-{i}@example.eu"),
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 0,
                    seed: i as u64,
                    prompt_token_ids: vec![11, 22, i as u32],
                    output_token_ids: vec![900 + i as u32],
                    token_logprobs: vec![],
                    finish_reason: "stop".into(),
                    raw_request_json: format!("{{\"loan\":{i}}}"),
                    response_text: "REJECTED".into(),
                    reasoning_text: "".into(),
                    tool_calls_json: "[]".into(),
                })
                .unwrap();
        }

        let raw = fs::read_to_string(ledger.ledger_path()).unwrap();
        let ckpt = fs::read_to_string(ledger.checkpoint_path()).unwrap();
        let anc = fs::read_to_string(&anchor_log).unwrap();
        let pem_pub = ecdsa_p256_parse_pubkey(&fs::read(&pub_pem_path).unwrap()).unwrap();

        // 1. Valid ledger passes ECDSA P-256 checkpoint + external anchor series with NO HMAC key needed!
        let ok = verify_ledger_jsonl_v3(
            &raw,
            &VerifyOptions {
                keys_dir: None,
                hmac_key: None,
                checkpoint_json: Some(&ckpt),
                signing_pubkey: Some(&pem_pub),
                anchor_series_jsonl: Some(&anc),
            },
        )
        .unwrap();
        assert!(ok.asymmetric_sig_verified);
        assert!(ok.external_anchor_verified);
        assert_eq!(ok.external_anchors_checked, 3);

        // 2. Truncated ledger (3 -> 2) fails against external anchor series
        let cut2: String = raw.lines().take(2).collect::<Vec<_>>().join("\n");
        assert!(verify_ledger_jsonl_v3(
            &cut2,
            &VerifyOptions {
                keys_dir: None,
                hmac_key: None,
                checkpoint_json: None,
                signing_pubkey: Some(&pem_pub),
                anchor_series_jsonl: Some(&anc),
            },
        )
        .is_err());

        // 3. Operator rewrites entire ledger + HMAC key + checkpoint.json in a fresh dir (without external signer key):
        //    MUST fail both against --pubkey AND against external anchor series!
        let forged_dir = base.join("forged_ledger");
        let mut forged = RecordLedger::open(&forged_dir, test_fp()).unwrap();
        for i in 0..3 {
            forged
                .append(&RecordDraft {
                    model: "Sparkle-2.0".into(),
                    subject_id: format!("subj-{i}@example.eu"),
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 0,
                    seed: i as u64,
                    prompt_token_ids: vec![11, 22, i as u32],
                    output_token_ids: vec![999],
                    token_logprobs: vec![],
                    finish_reason: "stop".into(),
                    raw_request_json: format!("{{\"loan\":{i}}}"),
                    response_text: "APPROVED".into(),
                    reasoning_text: "".into(),
                    tool_calls_json: "[]".into(),
                })
                .unwrap();
        }
        let forged_raw = fs::read_to_string(forged.ledger_path()).unwrap();
        let forged_ckpt = fs::read_to_string(forged.checkpoint_path()).unwrap();
        // Fails against --pubkey (operator cannot forge P-256 signature)
        assert!(verify_ledger_jsonl_v3(
            &forged_raw,
            &VerifyOptions {
                keys_dir: Some(forged.keys_dir()),
                hmac_key: Some(forged.hmac_key()),
                checkpoint_json: Some(&forged_ckpt),
                signing_pubkey: Some(&pem_pub),
                anchor_series_jsonl: None,
            },
        )
        .is_err());
        // Fails against external anchor series (root_hash mismatch at seq=0)
        assert!(verify_ledger_jsonl_v3(
            &forged_raw,
            &VerifyOptions {
                keys_dir: Some(forged.keys_dir()),
                hmac_key: Some(forged.hmac_key()),
                checkpoint_json: None,
                signing_pubkey: Some(&pem_pub),
                anchor_series_jsonl: Some(&anc),
            },
        )
        .is_err());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn a5_ciphertext_bucket_padding_hides_payload_length() {
        let dir = std::env::temp_dir().join(format!("cocoon_a5_pad_{}", new_ulid("")));
        let mut ledger = RecordLedger::open(&dir, test_fp()).unwrap();
        let cases = [
            ("{\"q\":\"x\"}", "A"),
            ("{\"q\":\"loan 4471\"}", "APPROVED"),
            ("{\"q\":\"loan 4471\"}", "REJECTED"),
            ("{\"q\":\"longer natural language query for bucket parity check\"}", "This is a much longer assistant response staying inside the 1024-byte power-of-two bucket."),
        ];
        for (idx, (req, resp)) in cases.iter().enumerate() {
            ledger
                .append(&RecordDraft {
                    model: "Sparkle-2.0".into(),
                    subject_id: format!("pad-user-{idx}@example.eu"),
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 0,
                    seed: idx as u64,
                    prompt_token_ids: vec![1, 2, 3],
                    output_token_ids: vec![42],
                    token_logprobs: vec![],
                    finish_reason: "stop".into(),
                    raw_request_json: (*req).into(),
                    response_text: (*resp).into(),
                    reasoning_text: String::new(),
                    tool_calls_json: "[]".into(),
                })
                .unwrap();
        }
        let raw = fs::read_to_string(ledger.ledger_path()).unwrap();
        let ct_lens: Vec<usize> = raw
            .lines()
            .map(|l| {
                let jv = parse_json(l).unwrap();
                jv.get("encrypted_payload")
                    .and_then(|ep| ep.get("ciphertext_hex"))
                    .and_then(|s| s.as_str())
                    .unwrap()
                    .len()
            })
            .collect();
        assert_eq!(ct_lens.len(), 4);
        assert!(
            ct_lens.iter().all(|&len| len == 2048),
            "all payloads <= 1016 bytes must pad to identical 1024-byte (2048-hex) bucket, got {ct_lens:?}"
        );
        // Decryption verifies unpadding and commitments cleanly
        let sum = verify_ledger_jsonl_unauthenticated(&raw, Some(ledger.keys_dir())).unwrap();
        assert_eq!(sum.decrypted_verified, 4);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn a5_probes_g1_and_h1_regression() {
        let base = std::env::temp_dir().join(format!("cocoon_a5_probes_{}", new_ulid("")));
        let dir = base.join("ledger");
        let ext = base.join("external");
        fs::create_dir_all(&ext).unwrap();

        let (pub65, priv96) = crate::crypto::ecdsa_p256_generate_keypair().unwrap();
        let priv_path = ext.join("signing.priv");
        let anc_path = ext.join("anchors.jsonl");
        fs::write(&priv_path, hex_encode(&priv96)).unwrap();

        let mut ledger = RecordLedger::open(&dir, test_fp()).unwrap();
        ledger.set_signing_key_file(&priv_path).unwrap();
        ledger.set_external_anchor_path(anc_path.clone()).unwrap();
        for i in 0..3u64 {
            ledger
                .append(&RecordDraft {
                    model: "Sparkle-2.0".into(),
                    subject_id: format!("u{i}@example.eu"),
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 0,
                    seed: i,
                    prompt_token_ids: vec![1, 2],
                    output_token_ids: vec![9],
                    token_logprobs: vec![],
                    finish_reason: "stop".into(),
                    raw_request_json: format!("{{\"n\":{i}}}"),
                    response_text: "REJECTED".into(),
                    reasoning_text: String::new(),
                    tool_calls_json: "[]".into(),
                })
                .unwrap();
        }
        let raw = fs::read_to_string(ledger.ledger_path()).unwrap();
        let cut2: String = raw.lines().take(2).collect::<Vec<_>>().join("\n");

        // Probe g1: truncated ledger MUST be rejected by default verify_ledger_jsonl
        assert!(verify_ledger_jsonl(&cut2, None).is_err());
        assert!(verify_ledger_jsonl(&cut2, Some(ledger.keys_dir())).is_err());

        // Probe h1: attacker with stolen HMAC key forges history + local checkpoint ->
        // strict verification MUST reject operator-local-only HMAC+checkpoint!
        let forged_dir = base.join("forged");
        let mut forged = RecordLedger::open(&forged_dir, test_fp()).unwrap();
        forged
            .append(&RecordDraft {
                model: "Sparkle-2.0".into(),
                subject_id: "u0@example.eu".into(),
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                seed: 0,
                prompt_token_ids: vec![1, 2],
                output_token_ids: vec![10],
                token_logprobs: vec![],
                finish_reason: "stop".into(),
                raw_request_json: "{\"n\":0}".into(),
                response_text: "APPROVED".into(),
                reasoning_text: String::new(),
                tool_calls_json: "[]".into(),
            })
            .unwrap();
        let forged_raw = fs::read_to_string(forged.ledger_path()).unwrap();
        let forged_ckpt = fs::read_to_string(forged.checkpoint_path()).unwrap();
        assert!(
            verify_ledger_jsonl_strict(
                &forged_raw,
                &VerifyOptions {
                    keys_dir: Some(forged.keys_dir()),
                    hmac_key: Some(forged.hmac_key()),
                    checkpoint_json: Some(&forged_ckpt),
                    signing_pubkey: None,
                    anchor_series_jsonl: None,
                },
            )
            .is_err(),
            "probe h1: HMAC + local checkpoint only must fail strict verification"
        );
        // Full strict verification against auditor pubkey + external anchors passes on authentic ledger
        let anc = fs::read_to_string(&anc_path).unwrap();
        let ckpt = fs::read_to_string(ledger.checkpoint_path()).unwrap();
        let ok = verify_ledger_jsonl_strict(
            &raw,
            &VerifyOptions {
                keys_dir: Some(ledger.keys_dir()),
                hmac_key: Some(ledger.hmac_key()),
                checkpoint_json: Some(&ckpt),
                signing_pubkey: Some(&pub65),
                anchor_series_jsonl: Some(&anc),
            },
        )
        .unwrap();
        assert_eq!(ok.total_records, 3);
        assert!(ok.asymmetric_sig_verified && ok.external_anchor_verified);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn tokenizer_and_chat_template_binding_and_backward_compat() {
        // 1. Legacy empty fields omit keys cleanly so existing v3 fingerprints remain byte-identical.
        let fp_empty = test_fp();
        let j_empty = fp_empty.to_json_string();
        assert!(!j_empty.contains("tokenizer_sha256"));
        assert!(!j_empty.contains("chat_template_sha256"));

        // 2. Populated directory produces deterministic 64-hex digests and binds both into fingerprint_sha256.
        let dir = std::env::temp_dir().join(format!("cocoon_tok_bind_{}", new_ulid("")));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("tokenizer.json"), br#"{"version":"1.0","vocab":{"a":0}}"#).unwrap();
        fs::write(dir.join("chat_template.jinja"), b"{% for m in messages %}{{ m.content }}{% endfor %}").unwrap();

        let (tok_h1, tpl_h1) = hash_tokenizer_and_template(&dir);
        assert_eq!(tok_h1.len(), 64);
        assert_eq!(tpl_h1.len(), 64);

        let mut fp_bound = test_fp();
        fp_bound.tokenizer_sha256 = tok_h1.clone();
        fp_bound.chat_template_sha256 = tpl_h1.clone();
        let j_bound = fp_bound.to_json_string();
        assert!(j_bound.contains(&format!("\"chat_template_sha256\":\"{tpl_h1}\"")));
        assert!(j_bound.contains(&format!("\"tokenizer_sha256\":\"{tok_h1}\"")));
        // Canonical alphabetical key ordering preserved: binary_sha256 < chat_template_sha256 < cuda,
        // and spec_config < tokenizer_sha256 < tp_size.
        assert!(j_bound.find("\"binary_sha256\"").unwrap() < j_bound.find("\"chat_template_sha256\"").unwrap());
        assert!(j_bound.find("\"chat_template_sha256\"").unwrap() < j_bound.find("\"cuda\"").unwrap());
        assert!(j_bound.find("\"spec_config\"").unwrap() < j_bound.find("\"tokenizer_sha256\"").unwrap());
        assert!(j_bound.find("\"tokenizer_sha256\"").unwrap() < j_bound.find("\"tp_size\"").unwrap());
        assert_ne!(fp_bound.fingerprint_sha256(), fp_empty.fingerprint_sha256());

        // 3. Mutating chat_template.jinja by 1 byte changes chat_template_sha256 & fingerprint_sha256.
        fs::write(dir.join("chat_template.jinja"), b"{% for m in messages %}{{ m.content }}!{% endfor %}").unwrap();
        let (tok_h2, tpl_h2) = hash_tokenizer_and_template(&dir);
        assert_eq!(tok_h1, tok_h2);
        assert_ne!(tpl_h1, tpl_h2);
        let mut fp_mut = fp_bound.clone();
        fp_mut.chat_template_sha256 = tpl_h2;
        assert_ne!(fp_mut.fingerprint_sha256(), fp_bound.fingerprint_sha256());

        // 4. Ledger write + verify succeeds with bound fingerprint.
        let ledger_dir = dir.join("ledger");
        let mut ledger = RecordLedger::open(&ledger_dir, fp_bound).unwrap();
        ledger
            .append(&RecordDraft {
                model: "Test".into(),
                subject_id: "s1".into(),
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                seed: 1,
                prompt_token_ids: vec![1],
                output_token_ids: vec![2],
                token_logprobs: vec![],
                finish_reason: "stop".into(),
                raw_request_json: "{}".into(),
                response_text: "ok".into(),
                reasoning_text: String::new(),
                tool_calls_json: "[]".into(),
            })
            .unwrap();
        let raw = fs::read_to_string(ledger.ledger_path()).unwrap();
        let ver = verify_ledger_jsonl_unauthenticated(&raw, Some(ledger.keys_dir())).unwrap();
        assert_eq!(ver.total_records, 1);
        let _ = fs::remove_dir_all(&dir);
    }
}
