//! Enterprise Operations Hardening (`ops.rs`) — zero external Rust crates (`std` only).
//!
//! Provides:
//! - Dedicated Kubernetes liveness (`/live`, `/livez`) and readiness (`/ready`, `/readyz`) probe
//!   builders with fail-closed `503 Service Unavailable` draining on `SIGTERM`/`SIGINT`.
//! - End-to-end `X-Request-Id` validation/sanitization (`[A-Za-z0-9._-]`, `1..=128` bytes,
//!   mathematically free of CRLF header splitting and JSON breakout) and monotonic fallback IDs.
//! - Structured single-line NDJSON logging (`--log-format json` / `HIVE_LOG_FORMAT=json` /
//!   `COCOON_LOG_FORMAT=json`, default `text` unchanged) with exact RFC-3339 / ISO-8601 UTC
//!   timestamps and strict JSON string escaping.
//!
//! Formally verified in `proofs/enterprise_ops_probes_safety.lean`.

use cocoon_format::json::escape_json_str;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

/// Maximum accepted length (bytes) of a client-supplied `X-Request-Id` header.
pub const MAX_REQUEST_ID_LEN: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogFormat {
    Text,
    Json,
}

static GLOBAL_LOG_FORMAT: AtomicU8 = AtomicU8::new(0); // 0 = Text (default), 1 = Json
static SERVER_START_UNIX: OnceLock<u64> = OnceLock::new();

/// Record server startup timestamp once (idempotent).
pub fn mark_server_started() {
    let _ = SERVER_START_UNIX.get_or_init(current_unix_secs);
}

/// Whole seconds since server start (`0` if `mark_server_started` was not yet called).
pub fn server_uptime_secs() -> u64 {
    let start = *SERVER_START_UNIX.get_or_init(current_unix_secs);
    current_unix_secs().saturating_sub(start)
}

#[inline]
pub fn current_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// Parse `--log-format` / env value into `LogFormat`.
/// Defaults to `LogFormat::Text` when unset or empty; rejects unknown values fail-closed.
pub fn parse_log_format(val: Option<&str>) -> Result<LogFormat, String> {
    match val.map(str::trim) {
        None | Some("") | Some("text") | Some("TEXT") => Ok(LogFormat::Text),
        Some("json") | Some("JSON") => Ok(LogFormat::Json),
        Some(other) => Err(format!(
            "invalid log format '{other}' (expected 'text' or 'json')"
        )),
    }
}

/// Set process-wide log format (`Text` or `Json`).
pub fn init_log_format(fmt: LogFormat) {
    GLOBAL_LOG_FORMAT.store(
        match fmt {
            LogFormat::Text => 0,
            LogFormat::Json => 1,
        },
        Ordering::Relaxed,
    );
}

/// Read process-wide log format (default `LogFormat::Text`).
#[inline]
pub fn current_log_format() -> LogFormat {
    if GLOBAL_LOG_FORMAT.load(Ordering::Relaxed) == 1 {
        LogFormat::Json
    } else {
        LogFormat::Text
    }
}

/// Returns `true` iff `s` is a safe `X-Request-Id` value (`1..=128` ASCII bytes from
/// `[A-Za-z0-9._-]`), strictly preventing HTTP CRLF injection and JSON breakout.
/// Formally verified in `proofs/enterprise_ops_probes_safety.lean::request_id_byte_disjoint_from_injection`.
#[inline]
pub fn is_valid_request_id(s: &str) -> bool {
    let bytes = s.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= MAX_REQUEST_ID_LEN
        && bytes
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

/// Resolve an end-to-end request ID from an optional client `X-Request-Id` header.
/// Preserves valid client IDs verbatim; rejects malformed/oversized/unsafe headers and generates
/// a monotonic `req-<unix_secs>-<seq>` identifier instead.
pub fn resolve_request_id(client_hdr: Option<&str>) -> String {
    if let Some(raw) = client_hdr {
        let trimmed = raw.trim();
        if is_valid_request_id(trimmed) {
            return trimmed.to_string();
        }
    }
    let seq = crate::NEXT_REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("req-{}-{seq}", current_unix_secs())
}

/// Format an `X-Request-Id` HTTP response header line (sanitizing defensively if called directly).
pub fn request_id_header_line(req_id: &str) -> String {
    if is_valid_request_id(req_id) {
        format!("X-Request-Id: {req_id}\r\n")
    } else {
        let fallback = resolve_request_id(None);
        format!("X-Request-Id: {fallback}\r\n")
    }
}

/// Exact UTC ISO-8601 / RFC-3339 timestamp (`YYYY-MM-DDTHH:MM:SSZ`) using Howard Hinnant's
/// civil-from-days algorithm (zero external crates).
pub fn format_iso8601_utc(unix_secs: u64) -> String {
    let secs_of_day = unix_secs % 86_400;
    let hour = secs_of_day / 3600;
    let min = (secs_of_day % 3600) / 60;
    let sec = secs_of_day % 60;

    let z = (unix_secs / 86_400) as i64 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = y + if m <= 2 { 1 } else { 0 };
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

/// Typed field value for zero-dependency structured logging.
#[derive(Clone, Copy, Debug)]
pub enum LogFieldVal<'a> {
    Str(&'a str),
    U64(u64),
    Usize(usize),
    F64(f64),
    Bool(bool),
}

/// Format a single structured log line (NDJSON when `LogFormat::Json`, safe single-line key=value
/// when `LogFormat::Text`). Guarantees zero unescaped `\r`/`\n` in output (zero log forging).
pub fn format_log_line(
    fmt: LogFormat,
    unix_ts: u64,
    level: &str,
    event: &str,
    req_id: Option<&str>,
    fields: &[(&str, LogFieldVal<'_>)],
) -> String {
    let ts = format_iso8601_utc(unix_ts);
    match fmt {
        LogFormat::Json => {
            let mut out = String::with_capacity(192);
            let _ = write!(
                &mut out,
                "{{\"ts\":{},\"level\":{},\"event\":{}",
                escape_json_str(&ts),
                escape_json_str(level),
                escape_json_str(event)
            );
            if let Some(rid) = req_id {
                let _ = write!(&mut out, ",\"request_id\":{}", escape_json_str(rid));
            }
            for &(k, v) in fields {
                let _ = write!(&mut out, ",{}:", escape_json_str(k));
                match v {
                    LogFieldVal::Str(s) => out.push_str(&escape_json_str(s)),
                    LogFieldVal::U64(n) => {
                        let _ = write!(&mut out, "{n}");
                    }
                    LogFieldVal::Usize(n) => {
                        let _ = write!(&mut out, "{n}");
                    }
                    LogFieldVal::F64(x) => {
                        if x.is_finite() {
                            let _ = write!(&mut out, "{x:.3}");
                        } else {
                            out.push_str("null");
                        }
                    }
                    LogFieldVal::Bool(b) => out.push_str(if b { "true" } else { "false" }),
                }
            }
            out.push('}');
            out
        }
        LogFormat::Text => {
            let mut out = String::with_capacity(160);
            let _ = write!(&mut out, "[ops] ts={ts} level={level} event={event}");
            if let Some(rid) = req_id {
                let _ = write!(&mut out, " request_id={rid}");
            }
            for &(k, v) in fields {
                let _ = write!(&mut out, " {k}=");
                match v {
                    LogFieldVal::Str(s) => {
                        // Escape quotes/control chars even in text mode to prevent log forging.
                        let escaped = escape_json_str(s);
                        out.push_str(&escaped);
                    }
                    LogFieldVal::U64(n) => {
                        let _ = write!(&mut out, "{n}");
                    }
                    LogFieldVal::Usize(n) => {
                        let _ = write!(&mut out, "{n}");
                    }
                    LogFieldVal::F64(x) => {
                        if x.is_finite() {
                            let _ = write!(&mut out, "{x:.3}");
                        } else {
                            out.push_str("null");
                        }
                    }
                    LogFieldVal::Bool(b) => out.push_str(if b { "true" } else { "false" }),
                }
            }
            out
        }
    }
}

/// Emit an operational log line to `stderr` when JSON logging is active (or always when
/// `emit_in_text` is true). Keeps default `text` stderr completely quiet on probe traffic.
pub fn emit_ops_log(
    level: &str,
    event: &str,
    req_id: Option<&str>,
    fields: &[(&str, LogFieldVal<'_>)],
    emit_in_text: bool,
) {
    let fmt = current_log_format();
    if fmt == LogFormat::Text && !emit_in_text {
        return;
    }
    let line = format_log_line(fmt, current_unix_secs(), level, event, req_id, fields);
    eprintln!("{line}");
}

/// Extract numeric HTTP status code from a status phrase like `"200 OK"` -> `200`.
#[inline]
pub fn parse_http_status_code(status: &str) -> u64 {
    status
        .split_whitespace()
        .next()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(500)
}

/// Build `GET /live` / `GET /livez` JSON payload (always `200 OK`, zero lock contention).
pub fn live_probe_json(uptime_secs: u64) -> String {
    format!("{{\"status\":\"alive\",\"live\":true,\"uptime_secs\":{uptime_secs}}}")
}

/// Build `GET /ready` / `GET /readyz` HTTP status + JSON payload.
/// Returns `503 Service Unavailable` whenever `!model_loaded || draining`, and `200 OK` iff
/// `model_loaded && !draining` (proved in `proofs/enterprise_ops_probes_safety.lean`).
#[allow(clippy::too_many_arguments)]
pub fn ready_probe_response(
    model_loaded: bool,
    draining: bool,
    model: &str,
    profile_mode: &str,
    batch_invariant: bool,
    max_batch: usize,
    active_requests: usize,
    queued_requests: usize,
    uptime_secs: u64,
) -> (&'static str, String) {
    if !model_loaded {
        return (
            "503 Service Unavailable",
            format!(
                "{{\"status\":\"not_ready\",\"ready\":false,\"reason\":\"model_not_loaded\",\"model\":{},\"profile\":{},\"batch_invariant\":{},\"max_batch\":{max_batch},\"active_requests\":{active_requests},\"queued_requests\":{queued_requests},\"uptime_secs\":{uptime_secs}}}",
                escape_json_str(model),
                escape_json_str(profile_mode),
                batch_invariant
            ),
        );
    }
    if draining {
        return (
            "503 Service Unavailable",
            format!(
                "{{\"status\":\"draining\",\"ready\":false,\"reason\":\"shutdown_requested\",\"model\":{},\"profile\":{},\"batch_invariant\":{},\"max_batch\":{max_batch},\"active_requests\":{active_requests},\"queued_requests\":{queued_requests},\"uptime_secs\":{uptime_secs}}}",
                escape_json_str(model),
                escape_json_str(profile_mode),
                batch_invariant
            ),
        );
    }
    (
        "200 OK",
        format!(
            "{{\"status\":\"ready\",\"ready\":true,\"model\":{},\"profile\":{},\"batch_invariant\":{},\"max_batch\":{max_batch},\"active_requests\":{active_requests},\"queued_requests\":{queued_requests},\"uptime_secs\":{uptime_secs}}}",
            escape_json_str(model),
            escape_json_str(profile_mode),
            batch_invariant
        ),
    )
}
