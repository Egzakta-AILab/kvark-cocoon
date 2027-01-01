//! `cocoon-serve` — **Kvark Cocoon v0.9.0** (Apache-2.0) Streaming LLM Server & CLI.
//!
//! Build profiles (all Apache-2.0):
//! - **Default full build:** Single-GPU and multi-user batched serving, paged KV cache, shared
//!   prefix cache, Prometheus `/metrics`, encrypted decision ledger (`cocoon-record/3`),
//!   per-request Horizon thinking budgets, and multi-GPU expert-parallel hooks.
//! - **Minimal single-user build (`--no-default-features`):** Pure-Rust single-GPU single-stream
//!   server with tiered VRAM/RAM/disk offload, MTP self-speculation, and static Horizon budgets.

pub mod anthropic;
pub mod doctor;

use cocoon_core::BackendError;
use cocoon_core::CocoonBackend;
use cocoon_engine::dsv41::DeepSeekV41Engine;
use cocoon_engine::blocks::qwen4_exp::{Qwen4ExpBlockEngine, Qwen4ExpConfig};
use cocoon_engine::gemma4::{Gemma4Config, Gemma4Engine};
use cocoon_engine::inkling2::{Inkling2Config, Inkling2Engine};
use cocoon_engine::olmoe::{CartridgePolicy, DecodeMode, GenParams, GenStats, OlmoeEngine};
use cocoon_engine::qwen38::{Qwen38Config, Qwen38Engine};
use cocoon_engine::qwen4::BatchGenResult;
use cocoon_engine::qwen4::{Qwen4Config, Qwen4Engine};
use cocoon_engine::sampling::{SampleSpec, SampledToken};
use cocoon_format::crypto::{ct_eq, sha256_hex};
use cocoon_format::json::{escape_json_str, parse_json, JsonValue};
use cocoon_format::profile::{
    collect_all_cocoon_env, collect_numerics_env, current_build_is_clean, validate_attested_env,
    NumericProfile, ProfileMode, ENGINE_BUILD_ID, ENGINE_GIT_COMMIT, ENGINE_GIT_DIRTY,
};
use cocoon_format::record::{hash_current_binary, hash_model_identity_with_scope, EngineFingerprint};
use cocoon_nv::CocoonNvBackend;
use cocoon_tok::{
    parse_tool_calls_with_tools_ex, BpeTokenizer, ChatMessage, ChatToolCall, RichChatMessage,
    StreamDecoder, ToolChoice, ToolDef, ToolNameNormalization,
};
use std::env;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const COCOON_EDITION_CORE: &str = "Kvark Cocoon v0.9.1 (Apache-2.0, single-user)";

/// Extension hooks implemented by `cocoon-enterprise` in default full Apache-2.0 builds.
/// In minimal single-user builds (`--no-default-features`), batched and EP flags exit with a rebuild hint.
pub trait ServeHooks {
    fn run_ep_worker(&self, _nv: CocoonNvBackend, _cli: &CliArgs) -> bool {
        eprintln!("[kvark-cocoon] --ep-worker requires the default batched build (rebuild without --no-default-features).");
        std::process::exit(2);
    }
    fn attach_ep_master(&self, _eng: &mut DeepSeekV41Engine, _cli: &CliArgs) {
        eprintln!("[kvark-cocoon] --ep-peer requires the default batched build (rebuild without --no-default-features).");
        std::process::exit(2);
    }
    fn run_bench_batch(&self, _engine: &mut ActiveEngine, _tok: &BpeTokenizer, _cli: &CliArgs) -> bool {
        eprintln!("[kvark-cocoon] --bench-batch requires the default batched build (rebuild without --no-default-features).");
        std::process::exit(2);
    }
    fn run_batched_http_server(
        &self,
        listener: TcpListener,
        engine: ActiveEngine,
        tok: BpeTokenizer,
        model_name: String,
        cli: CliArgs,
        sec: HttpSecurityConfig,
    ) -> Option<(TcpListener, ActiveEngine, BpeTokenizer, String, CliArgs, HttpSecurityConfig)> {
        Some((listener, engine, tok, model_name, cli, sec))
    }
}

pub struct CoreHooks;
impl ServeHooks for CoreHooks {}


#[derive(Clone, Debug, Default)]
pub struct HttpSecurityConfig {
    pub api_key: Option<String>,
    pub admin_key: Option<String>,
    pub cors_origin: Option<String>,
}

impl HttpSecurityConfig {
    pub fn from_cli(cli: &CliArgs) -> Self {
        Self {
            api_key: cli
                .api_key
                .clone()
                .or_else(|| env::var("COCOON_API_KEY").ok().filter(|s| !s.is_empty())),
            admin_key: cli
                .admin_key
                .clone()
                .or_else(|| env::var("COCOON_ADMIN_KEY").ok().filter(|s| !s.is_empty())),
            cors_origin: cli
                .cors_origin
                .clone()
                .or_else(|| env::var("COCOON_CORS_ORIGIN").ok().filter(|s| !s.is_empty())),
        }
    }

    fn bearer_matches(auth_header: Option<&str>, expected: &str) -> bool {
        let Some(h) = auth_header else {
            return false;
        };
        let Some(tok) = h
            .strip_prefix("Bearer ")
            .or_else(|| h.strip_prefix("bearer "))
        else {
            return false;
        };
        ct_eq(tok.trim().as_bytes(), expected.as_bytes())
    }

    pub fn check_api_auth(&self, auth_header: Option<&str>) -> bool {
        match &self.api_key {
            Some(expected) => Self::bearer_matches(auth_header, expected),
            None => true,
        }
    }

    pub fn check_api_auth_with_x_api_key(
        &self,
        auth_header: Option<&str>,
        x_api_key: Option<&str>,
    ) -> bool {
        match &self.api_key {
            Some(expected) => {
                Self::bearer_matches(auth_header, expected)
                    || x_api_key
                        .map(|k| ct_eq(k.trim().as_bytes(), expected.as_bytes()))
                        .unwrap_or(false)
            }
            None => true,
        }
    }

    pub fn check_admin_auth(&self, auth_header: Option<&str>) -> Result<(), (&'static str, &'static str)> {
        let Some(ref expected) = self.admin_key else {
            return Err((
                "403 Forbidden",
                "{\"error\":\"admin endpoint disabled; configure --admin-key or COCOON_ADMIN_KEY\"}",
            ));
        };
        if Self::bearer_matches(auth_header, expected) {
            Ok(())
        } else {
            Err((
                "401 Unauthorized",
                "{\"error\":\"invalid or missing admin bearer token\"}",
            ))
        }
    }
}

pub static GLOBAL_CORS_ORIGIN: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
pub static VERIFIED_MANIFEST_SHA256: std::sync::OnceLock<String> = std::sync::OnceLock::new();
/// P0-b tool-call `Namespace.name` -> `name` normalization flag (ON by default for BFCL-92;
/// disable with `--no-normalize-tool-names` or `COCOON_NORMALIZE_TOOL_NAMES=0`).
pub static NORMALIZE_TOOL_NAMES: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(true);

pub fn parse_tool_name_norm_env(val: Option<&str>) -> bool {
    match val {
        Some(s) => {
            let l = s.trim().to_ascii_lowercase();
            !matches!(l.as_str(), "0" | "false" | "no" | "off")
        }
        None => true,
    }
}

/// Strip `?query` string from an HTTP request target before exact route matching.
#[inline]
pub fn route_path(raw_path: &str) -> &str {
    raw_path.split('?').next().unwrap_or(raw_path)
}

static SHUTDOWN_REQUESTED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn handle_shutdown_signal(_sig: std::ffi::c_int) {
    SHUTDOWN_REQUESTED.store(true, Ordering::Relaxed);
}

/// Install zero-dependency `SIGINT`/`SIGTERM` handlers that set the graceful shutdown flag.
pub fn install_shutdown_handlers() {
    #[cfg(unix)]
    {
        extern "C" {
            fn signal(sig: std::ffi::c_int, handler: extern "C" fn(std::ffi::c_int)) -> usize;
        }
        const SIGINT: std::ffi::c_int = 2;
        const SIGTERM: std::ffi::c_int = 15;
        // SAFETY: handle_shutdown_signal only executes an async-signal-safe atomic store.
        unsafe {
            let _ = signal(SIGINT, handle_shutdown_signal);
            let _ = signal(SIGTERM, handle_shutdown_signal);
        }
    }
}

#[inline]
pub fn shutdown_requested() -> bool {
    SHUTDOWN_REQUESTED.load(Ordering::Relaxed)
}

/// Request graceful shutdown programmatically (useful in tests and signal hooks).
#[inline]
pub fn request_shutdown() {
    SHUTDOWN_REQUESTED.store(true, Ordering::Relaxed);
}

#[cfg(test)]
pub fn reset_shutdown_flag_for_test() {
    SHUTDOWN_REQUESTED.store(false, Ordering::Relaxed);
}

/// Wait up to `timeout_ms` for a listening socket to become readable so accept loops
/// wake promptly on `SIGTERM`/`SIGINT` without polling overhead or changing blocking mode.
pub fn wait_listener_readable(listener: &TcpListener, timeout_ms: i32) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        #[repr(C)]
        struct PollFd {
            fd: std::ffi::c_int,
            events: std::ffi::c_short,
            revents: std::ffi::c_short,
        }
        extern "C" {
            fn poll(fds: *mut PollFd, nfds: usize, timeout: std::ffi::c_int) -> std::ffi::c_int;
        }
        const POLLIN: std::ffi::c_short = 1;
        let mut pfd = PollFd {
            fd: listener.as_raw_fd(),
            events: POLLIN,
            revents: 0,
        };
        // SAFETY: pfd points to one valid initialized PollFd for nfds=1.
        unsafe { poll(&mut pfd, 1, timeout_ms) > 0 }
    }
    #[cfg(not(unix))]
    {
        let _ = (listener, timeout_ms);
        true
    }
}

#[inline]
pub fn normalize_tool_names_enabled() -> bool {
    NORMALIZE_TOOL_NAMES.load(Ordering::Relaxed)
}

#[inline]
pub fn set_normalize_tool_names(enabled: bool) {
    NORMALIZE_TOOL_NAMES.store(enabled, Ordering::Relaxed);
}

/// Format optional response metadata field `,"x_cocoon_tool_name_normalizations":[...]` when non-empty.
pub fn format_tool_name_normalizations_field(norms: &[ToolNameNormalization]) -> String {
    if norms.is_empty() {
        return String::new();
    }
    let mut s = String::from(",\"x_cocoon_tool_name_normalizations\":[");
    for (i, n) in norms.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!(
            "{{\"original\":{},\"normalized\":{}}}",
            escape_json_str(&n.original),
            escape_json_str(&n.normalized)
        ));
    }
    s.push(']');
    s
}

/// Log every applied P0-b tool-call name normalization to stderr for auditability.
pub fn log_tool_name_normalizations(req_id: &str, norms: &[ToolNameNormalization]) {
    for n in norms {
        eprintln!(
            "[tool-norm] req_id={req_id} original={} -> normalized={}",
            n.original, n.normalized
        );
    }
}

pub fn cors_headers_block() -> String {
    if let Some(Some(origin)) = GLOBAL_CORS_ORIGIN.get() {
        format!(
            "Access-Control-Allow-Origin: {origin}\r\n\
             Access-Control-Allow-Headers: Content-Type, Authorization, X-Cocoon-Subject, x-api-key, anthropic-version\r\n\
             Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        )
    } else {
        String::new()
    }
}

const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const MAX_HTTP_HEADER_LINES: usize = 128;
pub const MAX_HTTP_BODY_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_ADMIN_BODY_BYTES: usize = 64 * 1024;
const HTTP_READ_TIMEOUT_SECS: u64 = 30;
const HTTP_WRITE_TIMEOUT_SECS: u64 = 120;

#[derive(Debug)]
pub struct ParsedHttpHead {
    pub method: String,
    pub path: String,
    pub content_len: usize,
    pub authorization: Option<String>,
    pub x_api_key: Option<String>,
    pub subject: Option<String>,
}

pub fn read_http_head<R: BufRead>(
    stream: &TcpStream,
    reader: &mut R,
) -> Result<Option<ParsedHttpHead>, (&'static str, &'static str)> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(HTTP_READ_TIMEOUT_SECS)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(HTTP_WRITE_TIMEOUT_SECS)));

    let mut req_line = String::new();
    let n0 = reader.read_line(&mut req_line).unwrap_or(0);
    if n0 == 0 {
        return Ok(None);
    }
    if n0 > 8192 {
        return Err(("414 URI Too Long", "{\"error\":\"request line too long\"}"));
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err(("400 Bad Request", "{\"error\":\"malformed request line\"}"));
    }
    let method = parts[0].to_string();
    let path = parts[1].to_string();
    let mut total_bytes = n0;
    let mut lines = 0usize;
    let mut content_len: Option<usize> = None;
    let mut authorization: Option<String> = None;
    let mut x_api_key: Option<String> = None;
    let mut subject: Option<String> = None;

    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).unwrap_or(0);
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        lines += 1;
        total_bytes += n;
        if lines > MAX_HTTP_HEADER_LINES || total_bytes > MAX_HTTP_HEADER_BYTES {
            return Err((
                "431 Request Header Fields Too Large",
                "{\"error\":\"headers exceed 64 KiB limit\"}",
            ));
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                let raw = v.trim();
                if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
                    return Err((
                        "400 Bad Request",
                        "{\"error\":\"invalid Content-Length header\"}",
                    ));
                }
                let parsed = raw.parse::<usize>().map_err(|_| {
                    (
                        "400 Bad Request",
                        "{\"error\":\"invalid Content-Length header\"}",
                    )
                })?;
                if let Some(prev) = content_len {
                    if prev != parsed {
                        return Err((
                            "400 Bad Request",
                            "{\"error\":\"conflicting Content-Length headers\"}",
                        ));
                    }
                }
                content_len = Some(parsed);
            } else if k.eq_ignore_ascii_case("authorization") {
                let s = v.trim();
                if !s.is_empty() {
                    authorization = Some(s.to_string());
                }
            } else if k.eq_ignore_ascii_case("x-api-key") {
                let s = v.trim();
                if !s.is_empty() {
                    x_api_key = Some(s.to_string());
                }
            } else if k.eq_ignore_ascii_case("x-cocoon-subject") {
                let s = v.trim();
                if !s.is_empty() {
                    subject = Some(s.to_string());
                }
            }
        }
    }

    Ok(Some(ParsedHttpHead {
        method,
        path,
        content_len: content_len.unwrap_or(0),
        authorization,
        x_api_key,
        subject,
    }))
}

/// Read an HTTP request body enforcing `max_body_bytes` BEFORE allocation.
pub fn read_http_body_limited<R: BufRead>(
    reader: &mut R,
    content_len: usize,
    max_body_bytes: usize,
) -> Result<Vec<u8>, (&'static str, &'static str)> {
    if content_len == 0 {
        Ok(Vec::new())
    } else if content_len > max_body_bytes {
        Err(("413 Payload Too Large", "{\"error\":\"body exceeds limit\"}"))
    } else {
        let mut buf = vec![0u8; content_len];
        if reader.read_exact(&mut buf).is_err() {
            Err(("400 Bad Request", "{\"error\":\"incomplete body\"}"))
        } else {
            Ok(buf)
        }
    }
}

/// Read HTTP request head + body using a single FD (`BufReader::new(stream)` without `try_clone`).
/// Returns `Ok(None)` on clean EOF, `Ok(Some((head, body_res)))` where `body_res` holds either the
/// request body bytes or a `(status, json_body)` error (e.g. `413` or `400`).
pub fn read_http_head_and_body(
    stream: &TcpStream,
    max_body_bytes: usize,
) -> Result<Option<(ParsedHttpHead, Result<Vec<u8>, (&'static str, &'static str)>)>, (&'static str, &'static str)> {
    let mut reader = BufReader::new(stream);
    let Some(head) = read_http_head(stream, &mut reader)? else {
        return Ok(None);
    };
    let body_res = read_http_body_limited(&mut reader, head.content_len, max_body_bytes);
    Ok(Some((head, body_res)))
}

/// Bind a TCP listener and, on Linux, raise its kernel listen backlog (up to `somaxconn`, e.g. 4096)
/// so high-concurrency bursts (256+ simultaneous connects) never drop SYNs at Rust std's default 128.
pub fn bind_tcp_listener_with_backlog(addr: &str, backlog: i32) -> std::io::Result<TcpListener> {
    let listener = TcpListener::bind(addr)?;
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn listen(sockfd: i32, backlog: i32) -> i32;
        }
        // SAFETY: Updating backlog on a valid listening TCP fd is explicitly supported on Linux.
        let _ = unsafe { listen(listener.as_raw_fd(), backlog) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = backlog;
    Ok(listener)
}

/// Query the process soft open-file-descriptor limit (`RLIMIT_NOFILE`) on Linux (`None` elsewhere).
pub fn soft_nofile_limit() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        #[repr(C)]
        struct RLimit {
            rlim_cur: u64,
            rlim_max: u64,
        }
        extern "C" {
            fn getrlimit(resource: i32, rlim: *mut RLimit) -> i32;
        }
        const RLIMIT_NOFILE: i32 = 7;
        let mut rl = RLimit { rlim_cur: 0, rlim_max: 0 };
        if unsafe { getrlimit(RLIMIT_NOFILE, &mut rl) } == 0 && rl.rlim_cur > 0 {
            return Some(rl.rlim_cur.min(usize::MAX as u64) as usize);
        }
    }
    None
}

pub enum ActiveEngine {
    Olmoe(OlmoeEngine),
    DeepSeekV41(DeepSeekV41Engine),
    Qwen4(Qwen4Engine),
    Qwen38(Qwen38Engine),
    Gemma4(Gemma4Engine),
    Inkling2(Inkling2Engine),
    Qwen4Exp(Qwen4ExpBlockEngine),
}

impl ActiveEngine {
    pub fn vram_allocated_bytes(&self) -> usize {
        match self {
            Self::Olmoe(e) => e.vram_allocated_bytes,
            Self::DeepSeekV41(e) => e.vram_allocated_bytes,
            Self::Qwen4(e) => e.vram_allocated_bytes,
            Self::Qwen38(e) => e.vram_allocated_bytes,
            Self::Gemma4(e) => e.vram_allocated_bytes,
            Self::Inkling2(e) => e.vram_allocated_bytes,
            Self::Qwen4Exp(e) => e.vram_allocated_bytes,
        }
    }

    pub fn gpu_count(&self) -> usize {
        match self {
            Self::Qwen4(e) => e.gpu_count(),
            Self::Qwen38(e) => e.gpu_count(),
            _ => 1,
        }
    }

    pub fn gpu_interconnect_topology(&self) -> &str {
        match self {
            Self::Qwen4(e) => e.gpu_interconnect_topology(),
            Self::Qwen38(e) => e.gpu_interconnect_topology(),
            _ => "single_gpu",
        }
    }

    pub fn eos_token_id(&self) -> u32 {
        match self {
            Self::Olmoe(e) => e.cfg.eos_token_id,
            Self::DeepSeekV41(e) => e.cfg.eos_token_id,
            Self::Qwen4(e) => e.cfg.eos_token_id,
            Self::Qwen38(e) => e.cfg.eos_token_id,
            Self::Gemma4(e) => e.cfg.eos_token_id,
            Self::Inkling2(e) => e.cfg.eos_token_id,
            Self::Qwen4Exp(e) => e.cfg.eos_token_id,
        }
    }

    pub fn pad_eos_token_id(&self) -> u32 {
        match self {
            Self::Qwen4(e) => e.cfg.pad_eos_token_id,
            Self::Qwen38(e) => e.cfg.pad_eos_token_id,
            Self::Gemma4(e) => e.cfg.pad_eos_token_id,
            Self::Inkling2(e) => e.cfg.pad_eos_token_id,
            Self::Qwen4Exp(e) => e.cfg.pad_eos_token_id,
            _ => self.eos_token_id(),
        }
    }

    pub fn default_think_budget(&self) -> Option<usize> {
        match self {
            Self::Qwen4(e) => e.think_budget,
            Self::Qwen38(e) => e.think_budget,
            _ => None,
        }
    }

    pub fn supports_batch(&self) -> bool {
        match self {
            Self::Qwen4(_) | Self::Qwen38(_) | Self::Gemma4(_) | Self::Inkling2(_) | Self::Qwen4Exp(_) => true,
            _ => false,
        }
    }

    pub fn default_prefill_wave_cap(&self) -> usize {
        match self {
            Self::Qwen38(_) | Self::Inkling2(_) | Self::Qwen4Exp(_) => 1,
            _ => 4,
        }
    }

    pub fn max_seq(&self) -> usize {
        match self {
            Self::Qwen4(e) => e.max_seq(),
            Self::Qwen38(e) => e.max_seq(),
            Self::Gemma4(e) => e.max_seq(),
            Self::Inkling2(e) => e.max_seq(),
            Self::Qwen4Exp(e) => e.max_seq(),
            _ => 2048,
        }
    }

    /// Effective per-slot sequence length supported by the active batch pool (for architectures
    /// whose contiguous batch KV pool caps `batch_kv_cap < max_seq`, such as `Inkling2` at high
    /// concurrency). Calling this after `batch_prepare_with_cap` prevents KV OOB writes.
    pub fn batch_max_seq(&self) -> usize {
        match self {
            Self::Inkling2(e) if e.max_batch() > 1 => e.batch_kv_cap(),
            _ => self.max_seq(),
        }
    }

    pub fn batch_prepare_with_cap(&mut self, req_max_batch: usize) -> Result<usize, BackendError> {
        match self {
            Self::Qwen4(e) => e.batch_prepare_with_cap(req_max_batch),
            Self::Qwen38(e) => e.batch_prepare_with_cap(req_max_batch),
            Self::Gemma4(e) => e.batch_prepare_with_cap(req_max_batch),
            Self::Inkling2(e) => e.batch_prepare_with_cap(req_max_batch),
            Self::Qwen4Exp(e) => e.batch_prepare_with_cap(req_max_batch),
            _ => Err(BackendError::Shape("batching unsupported for this engine".into())),
        }
    }

    pub fn max_batch(&self) -> usize {
        match self {
            Self::Qwen4(e) => {
                let b = e.max_batch();
                if b > 0 { b } else { 64 }
            }
            Self::Qwen38(e) => e.max_batch(),
            Self::Inkling2(e) => e.max_batch(),
            Self::Qwen4Exp(e) => e.max_batch(),
            Self::Gemma4(e) => e.max_batch(),
            _ => 1,
        }
    }

    pub fn batch_free_slot(&mut self, sid: usize) {
        match self {
            Self::Qwen4(e) => e.batch_free_slot(sid),
            Self::Qwen38(e) => e.batch_free_slot(sid),
            Self::Inkling2(e) => e.batch_free_slot(sid),
            Self::Qwen4Exp(e) => e.batch_free_slot(sid),
            _ => {}
        }
    }

    pub fn batch_try_restore_prefix(&mut self, sid: usize, prompt_tokens: &[u32]) -> Result<usize, BackendError> {
        match self {
            Self::Qwen4(e) => e.batch_try_restore_prefix(sid, prompt_tokens),
            _ => Ok(0),
        }
    }

    pub fn batch_snapshot_prefix(&mut self, sid: usize, prefix_tokens: &[u32]) -> Result<bool, BackendError> {
        match self {
            Self::Qwen4(e) => e.batch_snapshot_prefix(sid, prefix_tokens),
            _ => Ok(false),
        }
    }

    pub fn supports_prefix_cache(&self) -> bool {
        matches!(self, Self::Qwen4(_))
    }

    pub fn can_inline_prefix_snap(&self) -> bool {
        match self {
            Self::Qwen4(e) => e.can_inline_prefix_snap(),
            _ => false,
        }
    }

    pub fn batch_prefill_chunk_inline_snap_sampled(
        &mut self,
        sid: usize,
        tokens: &[u32],
        compute_logits: bool,
        spec: SampleSpec,
        step_idx: u64,
        inline_snap_prefix: Option<&[u32]>,
    ) -> Result<Option<SampledToken>, BackendError> {
        match self {
            Self::Qwen4(e) => e.batch_prefill_chunk_inline_snap_sampled(
                sid,
                tokens,
                compute_logits,
                spec,
                step_idx,
                inline_snap_prefix,
            ),
            _ => self.batch_prefill_chunk_sampled(sid, tokens, compute_logits, spec, step_idx),
        }
    }

    pub fn reset_prefix_cache(&mut self) -> (bool, usize, usize) {
        match self {
            Self::Qwen4(e) => {
                let (ev, blks) = e.reset_prefix_cache();
                (true, ev, blks)
            }
            Self::DeepSeekV41(e) => {
                e.reset_kv();
                (true, 0, 0)
            }
            _ => (false, 0, 0),
        }
    }

    pub fn kv_pool_stats(&self) -> (usize, usize, usize, usize) {
        match self {
            Self::Qwen4(e) => e.kv_pool_stats(),
            Self::Qwen38(e) => e.kv_pool_stats(),
            _ => (0, 0, 0, 0),
        }
    }

    pub fn batch_slot_pos(&self, sid: usize) -> usize {
        match self {
            Self::Qwen4(e) => e.batch_slot_pos(sid),
            _ => 0,
        }
    }

    pub fn batch_slot_blocks_held(&self, sid: usize) -> usize {
        match self {
            Self::Qwen4(e) => e.batch_slot_blocks_held(sid),
            _ => 0,
        }
    }

    pub fn batch_estimate_prefix_hit(&self, prompt_tokens: &[u32]) -> Option<(usize, usize, usize)> {
        match self {
            Self::Qwen4(e) => e.batch_estimate_prefix_hit(prompt_tokens),
            _ => None,
        }
    }

    pub fn batch_reset_slot(&mut self, sid: usize) -> Result<(), BackendError> {
        match self {
            Self::Qwen4(e) => e.batch_reset_slot(sid),
            Self::Qwen38(e) => e.batch_reset_slot(sid),
            Self::Gemma4(e) => e.batch_reset_slot(sid),
            Self::Inkling2(e) => e.batch_reset_slot(sid),
            Self::Qwen4Exp(e) => e.batch_reset_slot(sid),
            _ => Err(BackendError::Shape("batching unsupported for this engine".into())),
        }
    }

    pub fn batch_warmup_graphs(&mut self) -> Result<(), BackendError> {
        match self {
            Self::Qwen4(e) => e.batch_warmup_graphs(),
            _ => Ok(()),
        }
    }

    pub fn prefill_chunk(&self) -> usize {
        match self {
            Self::Qwen4(e) => e.prefill_chunk,
            Self::Qwen38(e) => e.prefill_chunk,
            Self::Gemma4(e) => e.prefill_chunk,
            Self::Inkling2(e) => e.prefill_chunk,
            Self::Qwen4Exp(e) => e.prefill_chunk,
            _ => 8,
        }
    }

    pub fn batch_prefill_chunk_sampled(
        &mut self,
        sid: usize,
        tokens: &[u32],
        compute_logits: bool,
        spec: SampleSpec,
        step_idx: u64,
    ) -> Result<Option<SampledToken>, BackendError> {
        match self {
            Self::Qwen4(e) => e.batch_prefill_chunk_sampled(sid, tokens, compute_logits, spec, step_idx),
            Self::Qwen38(e) => e.batch_prefill_chunk_sampled(sid, tokens, compute_logits, spec, step_idx),
            Self::Gemma4(e) => e.batch_prefill_chunk_sampled(sid, tokens, compute_logits, spec, step_idx),
            Self::Inkling2(e) => e.batch_prefill_chunk_sampled(sid, tokens, compute_logits, spec, step_idx),
            Self::Qwen4Exp(e) => e.batch_prefill_chunk_sampled(sid, tokens, compute_logits, spec, step_idx),
            _ => Err(BackendError::Shape("batching unsupported for this engine".into())),
        }
    }

    pub fn batch_prefill_packed_sampled(
        &mut self,
        items: &[(usize, &[u32], bool, SampleSpec, u64)],
    ) -> Result<Vec<Option<SampledToken>>, BackendError> {
        let no_snaps: Vec<Option<&[u32]>> = vec![None; items.len()];
        self.batch_prefill_packed_inline_snap_sampled(items, &no_snaps)
    }

    pub fn batch_prefill_packed_inline_snap_sampled(
        &mut self,
        items: &[(usize, &[u32], bool, SampleSpec, u64)],
        inline_snap_prefixes: &[Option<&[u32]>],
    ) -> Result<Vec<Option<SampledToken>>, BackendError> {
        match self {
            Self::Qwen4(e) => e.batch_prefill_packed_inline_snap_sampled(items, inline_snap_prefixes),
            Self::Qwen38(e) if !inline_snap_prefixes.iter().any(|p| p.is_some()) => {
                e.batch_prefill_packed_sampled(items)
            }
            Self::Inkling2(e) if !inline_snap_prefixes.iter().any(|p| p.is_some()) => {
                e.batch_prefill_packed_sampled(items)
            }
            _ => {
                let mut out = Vec::with_capacity(items.len());
                for (i, &(sid, tokens, compute_logits, spec, step_idx)) in items.iter().enumerate() {
                    let pfx = inline_snap_prefixes.get(i).copied().flatten();
                    out.push(self.batch_prefill_chunk_inline_snap_sampled(
                        sid,
                        tokens,
                        compute_logits,
                        spec,
                        step_idx,
                        pfx,
                    )?);
                }
                Ok(out)
            }
        }
    }

    pub fn batch_step_sampled(
        &mut self,
        sids: &[usize],
        tokens: &[u32],
        specs: &[SampleSpec],
        step_idxs: &[u64],
    ) -> Result<Vec<SampledToken>, BackendError> {
        match self {
            Self::Qwen4(e) => e.batch_step_sampled(sids, tokens, specs, step_idxs),
            Self::Qwen38(e) => e.batch_step_sampled(sids, tokens, specs, step_idxs),
            Self::Gemma4(e) => e.batch_step_sampled(sids, tokens, specs, step_idxs),
            Self::Inkling2(e) => e.batch_step_sampled(sids, tokens, specs, step_idxs),
            Self::Qwen4Exp(e) => e.batch_step_sampled(sids, tokens, specs, step_idxs),
            _ => Err(BackendError::Shape("batching unsupported for this engine".into())),
        }
    }

    pub fn batch_mtp_active(&self) -> bool {
        match self {
            Self::Qwen4(e) => e.batch_mtp_active(),
            Self::Qwen38(e) => e.batch_mtp_active(),
            _ => false,
        }
    }

    pub fn batch_spec_max_b(&self, any_lse: bool) -> usize {
        match self {
            Self::Qwen4(e) => e.batch_spec_max_b(any_lse),
            Self::Qwen38(e) => e.batch_spec_max_b(any_lse),
            _ => if any_lse { 4 } else { 16 },
        }
    }

    pub fn batch_spec_max_k(&self) -> usize {
        match self {
            Self::Qwen4(e) => e.batch_spec_max_k(),
            Self::Qwen38(e) => e.batch_spec_max_k(),
            _ => 0,
        }
    }

    pub fn batch_mtp_allow_step(&self, sids: &[usize], any_lse: bool) -> bool {
        match self {
            Self::Qwen4(e) => e.batch_mtp_allow_step(sids, any_lse),
            _ => self.batch_mtp_active() && sids.len() <= self.batch_spec_max_b(any_lse),
        }
    }

    pub fn observe_decode_step_timing(&mut self, b: usize, emitted_tokens: usize, is_mtp: bool, elapsed_ms: f64) {
        if let Self::Qwen4(e) = self {
            e.observe_decode_step_timing(b, emitted_tokens, is_mtp, elapsed_ms);
        }
    }

    pub fn spec_telemetry_json(&self) -> String {
        match self {
            Self::Qwen4(e) => e.spec_telemetry_json(),
            Self::Qwen38(e) => e.spec_telemetry_json(),
            _ => r#"{"drafter":"none","steps_total":0}"#.to_string(),
        }
    }

    pub fn reset_spec_telemetry(&mut self) {
        match self {
            Self::Qwen4(e) => e.reset_spec_telemetry(),
            Self::Qwen38(e) => e.reset_spec_telemetry(),
            _ => {}
        }
    }

    pub fn set_dflash2_prefill_skip_mask(&mut self, mask: [u64; 8]) {
        match self {
            Self::Qwen4(e) => e.dflash2_prefill_skip_mask = mask,
            Self::Qwen38(e) => e.dflash2_prefill_skip_mask = mask[0],
            _ => {}
        }
    }

    pub fn vram_prefix_snap_cap(&self) -> usize {
        match self {
            Self::Qwen4(e) => e.vram_prefix_snap_cap(),
            _ => usize::MAX,
        }
    }

    pub fn batch_step_sampled_mtp(
        &mut self,
        sids: &[usize],
        tokens: &[u32],
        specs: &[SampleSpec],
        step_idxs: &[u64],
        rem_budgets: &[usize],
    ) -> Result<(Vec<Vec<SampledToken>>, u64, u64), BackendError> {
        match self {
            Self::Qwen4(e) => e.batch_step_sampled_mtp(sids, tokens, specs, step_idxs, rem_budgets),
            Self::Qwen38(e) => e.batch_step_sampled_mtp(sids, tokens, specs, step_idxs, rem_budgets),
            _ => {
                let one = self.batch_step_sampled(sids, tokens, specs, step_idxs)?;
                Ok((one.into_iter().map(|t| vec![t]).collect(), 0, 0))
            }
        }
    }

    pub fn generate_batch(
        &mut self,
        reqs: &[(&[u32], usize, &[u32])],
    ) -> Result<(Vec<BatchGenResult>, f64), BackendError> {
        match self {
            Self::Qwen4(e) => e.generate_batch(reqs),
            Self::Qwen38(e) => e.generate_batch(reqs),
            Self::Gemma4(e) => e.generate_batch(reqs),
            Self::Inkling2(e) => e.generate_batch(reqs),
            Self::Qwen4Exp(e) => e.generate_batch(reqs),
            _ => Err(BackendError::Shape("batching unsupported for this engine".into())),
        }
    }

    /// Resolve the complete numeric profile for the active engine instance.
    pub fn numeric_profile(&self) -> NumericProfile {
        let mut prof = self.numeric_profile_raw();
        if let Some(msha) = VERIFIED_MANIFEST_SHA256.get() {
            prof.apply_verified_manifest(msha.clone());
        }
        prof
    }

    fn numeric_profile_raw(&self) -> NumericProfile {
        match self {
            Self::Qwen4(e) => e.numeric_profile(),
            Self::Qwen38(e) => {
                let caps = e.nv.capabilities();
                let (maj, min) = caps.compute_capability;
                let attested = e.nv.profile_mode == ProfileMode::Attested;
                let is_nvfp4 = e.spec.quant == cocoon_engine::model_spec::QuantScheme::NvFp4Group16;
                NumericProfile {
                    profile_name: e.nv.profile_mode.as_str().into(),
                    architecture: "qwen38".into(),
                    kernel_family_dense: if is_nvfp4 {
                        "nvfp4_tc".into()
                    } else if e.nv.use_hopper_wgmma {
                        "hopper_wgmma_fp8_sk".into()
                    } else if e.use_sm120_fp8_ktree() {
                        "sm120_fp8_ktree".into()
                    } else if e.nv.use_fp8_tc {
                        "sm80_fp8_tc".into()
                    } else {
                        "m8_scalar".into()
                    },
                    kernel_family_moe: "dense_no_moe".into(),
                    kernel_family_attn: if !e.nv.use_hopper_wgmma
                        && cocoon_nv::CocoonNvBackend::sm120_fast25_flash64_enabled()
                        && e.nv.fn_sm120_q38_gqa_flash_prefill_64q32k_tc.is_some()
                    {
                        "gqa_flash64q32k_tc".into()
                    } else {
                        "gqa_dense_f32".into()
                    },
                    kernel_family_gdn: if e.gdn_state_bf16 { "wy64_bf16_state".into() } else { "wy64_f32_state".into() },
                    kernel_selection: if attested { "phase" } else { "m_threshold" }.into(),
                    dense_dtype: if is_nvfp4 { "nvfp4_g16" } else { "fp8_e4m3_b128" }.into(),
                    drafter_id: if let Some(ref df) = e.dflash2 {
                        df.drafter_id_label()
                    } else if e.mtp_steps > 0 {
                        "mtp".into()
                    } else {
                        "none".into()
                    },
                    drafter_weights_sha256: if let Some(ref df) = e.dflash2 {
                        df.weights_sha256_str().to_string()
                    } else {
                        String::new()
                    },
                    drafter_max_block: if let Some(ref df) = e.dflash2 {
                        df.block_size() as u32
                    } else if e.mtp_steps > 0 {
                        (e.mtp_steps + 1) as u32
                    } else {
                        0
                    },
                    activation_precision: if is_nvfp4 {
                        let mxf4_dec = e.nv.mxf4_decode_active();
                        let w4a32_dec = !mxf4_dec && e.nv.w4a32_decode_active();
                        let dec_tag = if mxf4_dec {
                            "W4A4_mxf4_decode"
                        } else if w4a32_dec {
                            "W4A32_decode"
                        } else {
                            "W4A16_decode"
                        };
                        if e.nv.mxf4_xq_cap == 0 || e.nv.w4a8_dense_scope() != 0 {
                            if e.nv.fn_sm89_fp8_g128_gemm_128m64n_k64_2s.is_some()
                                && cocoon_nv::CocoonNvBackend::sm89_fp8_g128_prefill_enabled()
                            {
                                format!("W4A8_fp8g128_prefill+{dec_tag}")
                            } else if e.nv.fn_sm86_s8_g128_gemm_128m64n_k128_2s.is_some()
                                && cocoon_nv::CocoonNvBackend::sm86_s8_g128_prefill_enabled()
                            {
                                format!("W4A8_s8g128_prefill+{dec_tag}")
                            } else if e.nv.fn_sm86_s8_row_gemm_128m128n_k64_2s.is_some()
                                && cocoon_nv::CocoonNvBackend::sm86_s8_row_prefill_enabled()
                            {
                                format!("W4A8_s8row_prefill+{dec_tag}")
                            } else if mxf4_dec {
                                "W4A4_mxf4_decode".to_string()
                            } else if w4a32_dec {
                                "W4A32_decode".to_string()
                            } else {
                                "W4A16".to_string()
                            }
                        } else if mxf4_dec {
                            "W4A4_mxf4_decode".to_string()
                        } else if w4a32_dec {
                            "W4A32_decode".to_string()
                        } else {
                            "W4A16".to_string()
                        }
                    } else if e.nv.use_hopper_wgmma || e.use_sm120_fp8_ktree() {
                        "W8A8".to_string()
                    } else {
                        "W8A16".to_string()
                    },
                    gdn_algorithm: "wy64_fixed".into(),
                    gdn_chunk_size: 64,
                    gdn_state_dtype: if e.gdn_state_bf16 { "bf16".into() } else { "f32".into() },
                    split_k_rule: if is_nvfp4 {
                        if e.nv.mxf4_decode_active()
                            && cocoon_nv::CocoonNvBackend::sm120_mxf4_sk16_enabled()
                            && e.nv.mxf4_xq_cap >= 4096 * 20480
                            && e.nv.fn_sm120_mxf4_sk16_dec_bm8_bn16.is_some()
                        {
                            "coop_fixed_sk8_sk16"
                        } else if e.nv.mxf4_decode_active()
                            && cocoon_nv::CocoonNvBackend::sm120_mxf4_sk8_enabled()
                            && e.nv.fn_sm120_mxf4_sk8_dec_bm8_bn16.is_some()
                        {
                            "coop_fixed_sk8"
                        } else {
                            "coop_fixed"
                        }
                    } else if e.nv.use_hopper_wgmma {
                        "hopper_sk_fixed"
                    } else if e.use_sm120_fp8_ktree() {
                        "ktree8_canonical"
                    } else {
                        "none"
                    }
                    .into(),
                    kv_splits: 0,
                    prefill_chunk: e.prefill_chunk,
                    prefill_segmentation: if attested { "canonical_64" } else { "packed_srpt" }.into(),
                    runtime_m_branching: !attested,
                    mtp_depth: e.mtp_steps as u32,
                    sampler_variant: "gpu_lse_splitmix64_exact".into(),
                    kv_dtype: "bf16".into(),
                    indexer_dtype: "none".into(),
                    pdl_enabled: e.nv.drv.pdl_enabled(),
                    gpu_name: caps.name.clone(),
                    gpu_arch: format!("sm_{maj}{min}"),
                    cuda_driver_api: caps.cuda_driver_api.clone(),
                    nvidia_driver_version: caps.driver_version.clone(),
                    ptx_module_hashes: e.nv.ptx_module_hashes.clone(),
                    active_env_overrides: collect_numerics_env(),
                    build_dirty: !current_build_is_clean(),
                    manifest_verified: false,
                    manifest_sha256: String::new(),
                }
            }
            Self::Gemma4(e) => {
                let caps = e.nv.capabilities();
                let (maj, min) = caps.compute_capability;
                let attested = e.nv.profile_mode == ProfileMode::Attested;
                let dm = e.dense_mode_name();
                NumericProfile {
                    profile_name: e.nv.profile_mode.as_str().into(),
                    architecture: "gemma4".into(),
                    kernel_family_dense: if dm.contains("fp8") && e.nv.use_hopper_wgmma {
                        "hopper_wgmma_fp8_sk".into()
                    } else if dm.contains("nvfp4") {
                        "nvfp4_tc".into()
                    } else {
                        "bf16_tc".into()
                    },
                    kernel_family_moe: "dense_no_moe".into(),
                    kernel_family_attn: "g4_gqa_f32".into(),
                    kernel_family_gdn: "none".into(),
                    kernel_selection: if attested { "phase" } else { "m_threshold" }.into(),
                    dense_dtype: dm.into(),
                    drafter_id: "none".into(),
                    drafter_weights_sha256: String::new(),
                    drafter_max_block: 0,
                    activation_precision: if dm.contains("fp8") && e.nv.use_hopper_wgmma {
                        "W8A8"
                    } else if dm.contains("nvfp4") {
                        "W4A16"
                    } else {
                        "BF16"
                    }
                    .into(),
                    gdn_algorithm: "none".into(),
                    gdn_chunk_size: 0,
                    gdn_state_dtype: "none".into(),
                    split_k_rule: if e.nv.use_hopper_wgmma { "hopper_sk_fixed" } else { "none" }.into(),
                    kv_splits: 0,
                    prefill_chunk: e.prefill_chunk,
                    prefill_segmentation: if attested { "canonical_64" } else { "packed_srpt" }.into(),
                    runtime_m_branching: !attested,
                    mtp_depth: 0,
                    sampler_variant: "gpu_lse_splitmix64_exact".into(),
                    kv_dtype: "bf16".into(),
                    indexer_dtype: "none".into(),
                    pdl_enabled: e.nv.drv.pdl_enabled(),
                    gpu_name: caps.name.clone(),
                    gpu_arch: format!("sm_{maj}{min}"),
                    cuda_driver_api: caps.cuda_driver_api.clone(),
                    nvidia_driver_version: caps.driver_version.clone(),
                    ptx_module_hashes: e.nv.ptx_module_hashes.clone(),
                    active_env_overrides: collect_numerics_env(),
                    build_dirty: !current_build_is_clean(),
                    manifest_verified: false,
                    manifest_sha256: String::new(),
                }
            }
            Self::Inkling2(e) => {
                let caps = e.nv.capabilities();
                let (maj, min) = caps.compute_capability;
                let attested = e.nv.profile_mode == ProfileMode::Attested;
                NumericProfile {
                    profile_name: e.nv.profile_mode.as_str().into(),
                    architecture: "inkling2_loop".into(),
                    kernel_family_dense: "nvfp4_tc".into(),
                    kernel_family_moe: "grouped_tc_nvfp4".into(),
                    kernel_family_attn: "i2_gqa_rel_sink".into(),
                    kernel_family_gdn: "none".into(),
                    kernel_selection: if attested { "phase" } else { "m_threshold" }.into(),
                    dense_dtype: "nvfp4_mxfp8_hybrid".into(),
                    drafter_id: "none".into(),
                    drafter_weights_sha256: String::new(),
                    drafter_max_block: 0,
                    activation_precision: "W4A16".into(),
                    gdn_algorithm: "none".into(),
                    gdn_chunk_size: 0,
                    gdn_state_dtype: "none".into(),
                    split_k_rule: "none".into(),
                    kv_splits: 0,
                    prefill_chunk: e.prefill_chunk,
                    prefill_segmentation: if attested { "canonical_64" } else { "packed_srpt" }.into(),
                    runtime_m_branching: !attested,
                    mtp_depth: 0,
                    sampler_variant: "gpu_lse_splitmix64_exact".into(),
                    kv_dtype: "bf16".into(),
                    indexer_dtype: "none".into(),
                    pdl_enabled: e.nv.drv.pdl_enabled(),
                    gpu_name: caps.name.clone(),
                    gpu_arch: format!("sm_{maj}{min}"),
                    cuda_driver_api: caps.cuda_driver_api.clone(),
                    nvidia_driver_version: caps.driver_version.clone(),
                    ptx_module_hashes: e.nv.ptx_module_hashes.clone(),
                    active_env_overrides: collect_numerics_env(),
                    build_dirty: !current_build_is_clean(),
                    manifest_verified: false,
                    manifest_sha256: String::new(),
                }
            }
            Self::Qwen4Exp(e) => {
                let caps = e.nv.capabilities();
                let (maj, min) = caps.compute_capability;
                let attested = e.nv.profile_mode == ProfileMode::Attested;
                NumericProfile {
                    profile_name: e.nv.profile_mode.as_str().into(),
                    architecture: "qwen4_exp_blocks".into(),
                    kernel_family_dense: if e.nv.use_hopper_wgmma { "hopper_wgmma_bf16".into() } else { "bf16_m8".into() },
                    kernel_family_moe: "blocks_moe_nvfp4".into(),
                    kernel_family_attn: "q38_gqa_bf16".into(),
                    kernel_family_gdn: "wy64_fixed_gen".into(),
                    kernel_selection: if attested { "phase" } else { "m_threshold" }.into(),
                    dense_dtype: "bf16_dense+nvfp4_moe_g16".into(),
                    drafter_id: "none".into(),
                    drafter_weights_sha256: String::new(),
                    drafter_max_block: 0,
                    activation_precision: "BF16_dense+W4A16_moe".into(),
                    gdn_algorithm: "wy64_fixed".into(),
                    gdn_chunk_size: 64,
                    gdn_state_dtype: "f32".into(),
                    split_k_rule: "fixed".into(),
                    kv_splits: 0,
                    prefill_chunk: e.prefill_chunk,
                    prefill_segmentation: "canonical_64".into(),
                    runtime_m_branching: !attested,
                    mtp_depth: 0,
                    sampler_variant: "gpu_lse_splitmix64_exact".into(),
                    kv_dtype: "bf16".into(),
                    indexer_dtype: "qsa_bf16_b4_k512".into(),
                    pdl_enabled: e.nv.drv.pdl_enabled(),
                    gpu_name: caps.name.clone(),
                    gpu_arch: format!("sm_{maj}{min}"),
                    cuda_driver_api: caps.cuda_driver_api.clone(),
                    nvidia_driver_version: caps.driver_version.clone(),
                    ptx_module_hashes: e.nv.ptx_module_hashes.clone(),
                    active_env_overrides: collect_numerics_env(),
                    build_dirty: !current_build_is_clean(),
                    manifest_verified: false,
                    manifest_sha256: String::new(),
                }
            }
            Self::DeepSeekV41(e) => {
                let caps = e.nv.capabilities();
                let (maj, min) = caps.compute_capability;
                let attested = e.nv.profile_mode.is_attested();
                NumericProfile {
                    profile_name: e.nv.profile_mode.as_str().into(),
                    architecture: "dsv41".into(),
                    kernel_family_dense: "exl3_tc".into(),
                    kernel_family_moe: if e.cfg.num_experts_per_tok <= 8 {
                        "dsv41_exl3_grouped_slots_reduce8".into()
                    } else {
                        "exl3_grouped_tc".into()
                    },
                    kernel_family_attn: "dsv41_mqa_csa2".into(),
                    kernel_family_gdn: "none".into(),
                    kernel_selection: if attested { "phase".into() } else { "m_threshold".into() },
                    dense_dtype: "exl3".into(),
                    drafter_id: "none".into(),
                    drafter_weights_sha256: String::new(),
                    drafter_max_block: 0,
                    activation_precision: "W3A16".into(),
                    gdn_algorithm: "none".into(),
                    gdn_chunk_size: 0,
                    gdn_state_dtype: "none".into(),
                    split_k_rule: "none".into(),
                    kv_splits: 0,
                    prefill_chunk: 8,
                    prefill_segmentation: if attested { "canonical_8".into() } else { "packed_srpt".into() },
                    runtime_m_branching: !attested,
                    mtp_depth: 0,
                    sampler_variant: "greedy_argmax".into(),
                    kv_dtype: "bf16".into(),
                    indexer_dtype: "f32_csa2".into(),
                    pdl_enabled: e.nv.drv.pdl_enabled(),
                    gpu_name: caps.name.clone(),
                    gpu_arch: format!("sm_{maj}{min}"),
                    cuda_driver_api: caps.cuda_driver_api.clone(),
                    nvidia_driver_version: caps.driver_version.clone(),
                    ptx_module_hashes: e.nv.ptx_module_hashes.clone(),
                    active_env_overrides: collect_numerics_env(),
                    build_dirty: !current_build_is_clean(),
                    manifest_verified: false,
                    manifest_sha256: String::new(),
                }
            }
            Self::Olmoe(e) => {
                let caps = e.nv.capabilities();
                let (maj, min) = caps.compute_capability;
                NumericProfile {
                    profile_name: e.nv.profile_mode.as_str().into(),
                    architecture: "olmoe".into(),
                    kernel_family_dense: "tca_tbe_bf16".into(),
                    kernel_family_moe: "tca_tbe_zip_gemm".into(),
                    kernel_family_attn: "gqa_decode_f32".into(),
                    kernel_family_gdn: "none".into(),
                    kernel_selection: "m_threshold".into(),
                    dense_dtype: "bf16_tca_tbe".into(),
                    drafter_id: "none".into(),
                    drafter_weights_sha256: String::new(),
                    drafter_max_block: 0,
                    activation_precision: "BF16".into(),
                    gdn_algorithm: "none".into(),
                    gdn_chunk_size: 0,
                    gdn_state_dtype: "none".into(),
                    split_k_rule: "none".into(),
                    kv_splits: 0,
                    prefill_chunk: 1,
                    prefill_segmentation: "packed_srpt".into(),
                    runtime_m_branching: true,
                    mtp_depth: 0,
                    sampler_variant: "greedy_argmax".into(),
                    kv_dtype: "bf16".into(),
                    indexer_dtype: "none".into(),
                    pdl_enabled: e.nv.drv.pdl_enabled(),
                    gpu_name: caps.name.clone(),
                    gpu_arch: format!("sm_{maj}{min}"),
                    cuda_driver_api: caps.cuda_driver_api.clone(),
                    nvidia_driver_version: caps.driver_version.clone(),
                    ptx_module_hashes: e.nv.ptx_module_hashes.clone(),
                    active_env_overrides: collect_numerics_env(),
                    build_dirty: !current_build_is_clean(),
                    manifest_verified: false,
                    manifest_sha256: String::new(),
                }
            }
        }
    }

    pub fn build_fingerprint(&self, model_path: &Path, ep_size: usize, spec_k: usize) -> EngineFingerprint {
        let prof = self.numeric_profile();
        let (max_seq, spec_cfg, budget) = match self {
            Self::Qwen4(e) => (
                e.max_seq(),
                if let Some(ref df) = e.dflash2 {
                    format!("{}:block{}", df.drafter_id_label(), df.block_size())
                } else {
                    format!("mtp={}", e.mtp_steps)
                },
                e.think_budget.map(|b| b as i64).unwrap_or(-1),
            ),
            Self::Qwen38(e) => (
                e.max_seq(),
                if let Some(ref df) = e.dflash2 {
                    format!("{}:block{}", df.drafter_id_label(), df.block_size())
                } else {
                    format!("mtp={}", e.mtp_steps)
                },
                e.think_budget.map(|b| b as i64).unwrap_or(-1),
            ),
            Self::Gemma4(e) => (e.max_seq(), "none".into(), -1),
            Self::Inkling2(e) => (e.max_seq(), "none".into(), -1),
            Self::Qwen4Exp(e) => (e.max_seq(), "none".into(), -1),
            Self::DeepSeekV41(_) => (2048, "none".into(), -1),
            Self::Olmoe(_) => (2048, format!("spec_k={spec_k}"), -1),
        };
        let (model_sha256, model_hash_scope) = hash_model_identity_with_scope(model_path);
        EngineFingerprint {
            model_sha256,
            model_hash_scope,
            binary_sha256: hash_current_binary(),
            engine_build_id: ENGINE_BUILD_ID.to_string(),
            git_dirty: prof.build_dirty,
            numeric_profile_sha256: prof.numeric_profile_sha256(),
            engine_version: "kvark-cocoon/0.9.0-beta".into(),
            architecture: prof.architecture.clone(),
            quant_mode: prof.quant_mode_label(),
            kv_dtype: prof.kv_dtype.clone(),
            prefill_chunk: prof.prefill_chunk,
            max_batch: if self.supports_batch() { self.max_batch() } else { 1 },
            max_seq,
            tp_size: 1,
            ep_size: ep_size.max(1),
            spec_config: spec_cfg,
            gpu: prof.gpu_name.clone(),
            driver: prof.nvidia_driver_version.clone(),
            cuda: prof.cuda_label(),
            batch_invariant: prof.is_batch_invariant(),
            manifest_verified: prof.manifest_verified,
            manifest_sha256: prof.manifest_sha256.clone(),
            horizon_budget: budget,
        }
    }

    pub fn generate<F>(
        &mut self,
        prompt_tokens: &[u32],
        params: &GenParams,
        on_token: F,
    ) -> Result<GenStats, BackendError>
    where
        F: FnMut(u32) -> bool,
    {
        match self {
            Self::Olmoe(e) => e.generate(prompt_tokens, params, on_token),
            Self::DeepSeekV41(e) => e.generate(prompt_tokens, params, on_token),
            Self::Qwen4(e) => e.generate(prompt_tokens, params, on_token),
            Self::Qwen38(e) => e.generate(prompt_tokens, params, on_token),
            Self::Gemma4(e) => e.generate(prompt_tokens, params, on_token),
            Self::Inkling2(e) => e.generate(prompt_tokens, params, on_token),
            Self::Qwen4Exp(e) => e.generate(prompt_tokens, params, on_token),
        }
    }

    pub fn generate_sampled<F>(
        &mut self,
        prompt_tokens: &[u32],
        params: &GenParams,
        mut on_token: F,
    ) -> Result<GenStats, BackendError>
    where
        F: FnMut(SampledToken) -> bool,
    {
        match self {
            Self::Olmoe(e) => e.generate(prompt_tokens, params, |tid| on_token(SampledToken::greedy_only(tid))),
            Self::DeepSeekV41(e) => e.generate(prompt_tokens, params, |tid| on_token(SampledToken::greedy_only(tid))),
            Self::Qwen4(e) => e.generate_sampled(prompt_tokens, params, on_token),
            Self::Qwen38(e) => e.generate_sampled(prompt_tokens, params, on_token),
            Self::Gemma4(e) => e.generate_sampled(prompt_tokens, params, on_token),
            Self::Inkling2(e) => e.generate_sampled(prompt_tokens, params, on_token),
            Self::Qwen4Exp(e) => e.generate_sampled(prompt_tokens, params, on_token),
        }
    }

    pub fn reset_state(&mut self) -> Result<(), BackendError> {
        match self {
            Self::Qwen4(e) => e.reset_state(),
            Self::Qwen38(e) => e.reset_state(),
            Self::Gemma4(e) => e.reset_state(),
            Self::Inkling2(e) => e.reset_state(),
            Self::Qwen4Exp(e) => e.reset_state(),
            Self::DeepSeekV41(e) => {
                e.reset_kv();
                Ok(())
            }
            _ => Ok(()),
        }
    }

    pub fn eval_next_token_logits(&mut self, prompt_tokens: &[u32]) -> Result<Vec<f32>, BackendError> {
        match self {
            Self::Qwen4(e) => e.eval_next_token_logits(prompt_tokens),
            Self::Qwen38(e) => e.eval_next_token_logits(prompt_tokens),
            Self::Gemma4(e) => e.eval_next_token_logits(prompt_tokens),
            Self::Inkling2(e) => e.eval_next_token_logits(prompt_tokens),
            Self::Qwen4Exp(e) => e.eval_next_token_logits(prompt_tokens),
            Self::DeepSeekV41(e) => e.eval_next_token_logits(prompt_tokens),
            _ => Err(BackendError::Device(
                "eval_next_token_logits currently implemented for qwen4/qwen38/gemma4/inkling2/dsv41".into(),
            )),
        }
    }

    pub fn eval_next_token_logits_with_layer_dump(
        &mut self,
        prompt_tokens: &[u32],
    ) -> Result<(Vec<f32>, Vec<(String, Vec<f32>)>), BackendError> {
        match self {
            Self::Qwen4(e) => e.eval_next_token_logits_with_layer_dump(prompt_tokens),
            _ => Err(BackendError::Device(
                "eval_next_token_logits_with_layer_dump currently implemented for qwen4".into(),
            )),
        }
    }

    pub fn eval_all_position_logits(
        &mut self,
        prompt_tokens: &[u32],
        positions: &[usize],
    ) -> Result<Vec<(usize, Vec<f32>)>, BackendError> {
        match self {
            Self::Qwen4(e) => e.eval_all_position_logits(prompt_tokens, positions),
            _ => Err(BackendError::Device(
                "eval_all_position_logits currently implemented for qwen4".into(),
            )),
        }
    }

    pub fn eval_decode_path_logits(
        &mut self,
        prompt_tokens: &[u32],
        teacher_tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        match self {
            Self::Qwen4(e) => e.eval_decode_path_logits(prompt_tokens, teacher_tokens),
            Self::DeepSeekV41(e) => e.eval_decode_path_logits(prompt_tokens, teacher_tokens),
            _ => Err(BackendError::Device(
                "eval_decode_path_logits currently implemented for qwen4/dsv41".into(),
            )),
        }
    }

    pub fn eval_decode_trajectory_batch(
        &mut self,
        items: &[(&[u32], &[u32])],
        stride: usize,
        probe_ids: &[u32],
        wave_batch: usize,
    ) -> Result<Vec<Vec<cocoon_engine::sampling::TrajectoryProbePoint>>, BackendError> {
        match self {
            Self::Qwen38(e) => e.eval_decode_trajectory_batch(items, stride, probe_ids, wave_batch),
            Self::Qwen4(e) => e.eval_decode_trajectory_batch(items, stride, probe_ids, wave_batch),
            _ => Err(BackendError::Device(
                "eval_decode_trajectory_batch currently implemented for qwen38/qwen4".into(),
            )),
        }
    }

    pub fn eval_generate_logits_sha_batch(
        &mut self,
        items: &[(&[u32], usize, cocoon_engine::sampling::SampleSpec, &[u32])],
        wave_batch: usize,
    ) -> Result<Vec<cocoon_engine::sampling::GenLogitsShaResult>, BackendError> {
        match self {
            Self::Qwen38(e) => e.eval_generate_logits_sha_batch(items, wave_batch),
            Self::Qwen4(e) => e.eval_generate_logits_sha_batch(items, wave_batch),
            _ => Err(BackendError::Device(
                "eval_generate_logits_sha_batch currently implemented for qwen38/qwen4".into(),
            )),
        }
    }

    pub fn eval_qsa_selected_blocks(
        &mut self,
        prompt_tokens: &[u32],
    ) -> Result<Vec<(usize, Vec<u32>)>, BackendError> {
        match self {
            Self::Qwen4(e) => e.eval_qsa_selected_blocks(prompt_tokens),
            _ => Err(BackendError::Device(
                "eval_qsa_selected_blocks currently implemented for qwen4".into(),
            )),
        }
    }

    pub fn eval_teacher_forced_single_layer(
        &mut self,
        layer_idx: usize,
        h_in_f32: &[f32],
        seq_len: usize,
        ple_tokens: Option<&[u32]>,
    ) -> Result<(Vec<f32>, Vec<u32>, Vec<u32>), BackendError> {
        match self {
            Self::Qwen4(e) => e.eval_teacher_forced_single_layer(layer_idx, h_in_f32, seq_len, ple_tokens),
            _ => Err(BackendError::Device(
                "eval_teacher_forced_single_layer currently implemented for qwen4".into(),
            )),
        }
    }
}

#[derive(Clone)]
pub struct CliArgs {
    pub model: PathBuf,
    pub tokenizer_dir: PathBuf,
    pub engram_dir: Option<PathBuf>,
    pub host: String,
    pub port: u16,
    pub mode: DecodeMode,
    pub max_seq: usize,
    #[allow(dead_code)]
    pub max_batch: usize,
    pub lru_slots: usize,
    pub ram_slots: usize,
    pub explicit_ram_slots: bool,
    pub max_tokens: usize,
    pub temperature: f32,
    pub spec_k: usize,
    pub draft_top_k: usize,
    pub draft_bits: u8,
    pub cartridge: CartridgePolicy,
    pub prompts: Vec<String>,
    pub system_prompt: Option<String>,
    pub chat_mode: bool,
    pub verify_parity: bool,
    pub unified_memory: bool,
    pub load_cartridge: Option<PathBuf>,
    pub save_cartridge: Option<PathBuf>,
    #[allow(dead_code)]
    pub ep_worker: Option<String>,
    #[allow(dead_code)]
    pub ep_peer: Option<String>,
    #[allow(dead_code)]
    pub ep_split: usize,
    #[allow(dead_code)]
    pub ep_rank: usize,
    #[allow(dead_code)]
    pub ep_world: usize,
    #[allow(dead_code)]
    pub bench_batch: usize,
    #[allow(dead_code)]
    pub record_dir: Option<PathBuf>,
    pub api_key: Option<String>,
    pub admin_key: Option<String>,
    pub cors_origin: Option<String>,
    pub eval_tok: Option<PathBuf>,
    pub eval_logits: Option<PathBuf>,
    pub eval_trajectory: Option<PathBuf>,
    pub eval_trajectory_batch: usize,
    pub eval_generate: Option<PathBuf>,
    pub eval_gen_logits_sha: Option<PathBuf>,
    pub eval_out: Option<PathBuf>,
    pub eval_dump_layers: Option<PathBuf>,
    pub eval_qsa_blocks: Option<PathBuf>,
    pub eval_layer_tf_tcp: Option<String>,
    pub eval_wp5: Option<PathBuf>,
    pub eval_wp5_axes: Option<String>,
    pub eval_dflash2_s2: Option<PathBuf>,
    pub eval_all_positions: bool,
    pub eval_decode_steps: bool,
    pub profile: Option<String>,
    pub attested: bool,
    pub attested_manifest: Option<PathBuf>,
    pub thinking_answer_reserve: usize,
    pub normalize_tool_names: bool,
    pub dp_router: bool,
    pub dp_backends: Vec<String>,
    pub dp_affinity_slack: usize,
    pub topology_emulated: bool,
    pub eval_tp_mp: Option<PathBuf>,
    pub tp_mp_worker: bool,
    pub tp_rank: usize,
    pub tp_world: usize,
    pub tp_coord: Option<String>,
}

fn parse_mode(s: &str) -> DecodeMode {
    match s.to_ascii_lowercase().as_str() {
        "exact" | "exactk1" | "k1" => DecodeMode::ExactK1,
        "cartridge" | "cart" | "l1" => DecodeMode::CartridgeK1,
        "cartridge-spec" | "cart-spec" | "l1-spec" => DecodeMode::CartridgeSpec,
        "draft" | "draftonly" | "vram" => DecodeMode::DraftOnly,
        _ => DecodeMode::SpeculativeK8,
    }
}

fn parse_args() -> CliArgs {
    let args: Vec<String> = env::args().collect();
    let mut model = PathBuf::new();
    let mut tokenizer_dir = PathBuf::new();
    let mut engram_dir: Option<PathBuf> = None;
    let mut host = "127.0.0.1".to_string();
    let mut port = 8080u16;
    let mut mode = DecodeMode::SpeculativeK8;
    let mut max_seq = 2048usize;
    let mut max_batch = 0usize; // 0 => auto-size from GPU VRAM (up to 64 on H200/PRO 6000/Spark!)
    let mut lru_slots = 0usize; // 0 => auto (160 for OLMoE, auto-fit VRAM for DeepSeek-V4.1 & Qwen4!)
    let mut ram_slots = 1200usize; // ~16 GiB Host RAM LFU Tier-1 expert cache for DeepSeek-V4.1
    let mut explicit_ram_slots = false;
    let mut max_tokens = 128usize;
    let mut temperature = 0.0f32;
    let mut spec_k = 8usize;
    let mut draft_top_k = 0usize;
    let mut draft_bits = 4u8;
    let mut cartridge = CartridgePolicy::default();
    let mut explicit_eps = false;
    let mut explicit_top1_eps = false;
    let mut explicit_min_k = false;
    let mut explicit_mass_keep = false;
    let mut prompts: Vec<String> = Vec::new();
    let mut system_prompt: Option<String> = None;
    let mut chat_mode = false;
    let mut verify_parity = false;
    let mut unified_memory = false;
    let mut load_cartridge: Option<PathBuf> = None;
    let mut save_cartridge: Option<PathBuf> = None;
    let mut ep_worker: Option<String> = None;
    let mut ep_peer: Option<String> = None;
    let mut ep_split: usize = 176;
    let mut ep_rank: usize = 1;
    let mut ep_world: usize = 2;
    let mut bench_batch: usize = 0;
    let mut record_dir: Option<PathBuf> = None;
    let mut api_key: Option<String> = None;
    let mut admin_key: Option<String> = None;
    let mut cors_origin: Option<String> = None;
    let mut eval_tok: Option<PathBuf> = None;
    let mut eval_logits: Option<PathBuf> = None;
    let mut eval_trajectory: Option<PathBuf> = None;
    let mut eval_trajectory_batch: usize = 25;
    let mut eval_generate: Option<PathBuf> = None;
    let mut eval_gen_logits_sha: Option<PathBuf> = None;
    let mut eval_out: Option<PathBuf> = None;
    let mut eval_dump_layers: Option<PathBuf> = None;
    let mut eval_qsa_blocks: Option<PathBuf> = None;
    let mut eval_layer_tf_tcp: Option<String> = None;
    let mut eval_wp5: Option<PathBuf> = None;
    let mut eval_wp5_axes: Option<String> = None;
    let mut eval_dflash2_s2: Option<PathBuf> = None;
    let mut eval_all_positions = false;
    let mut eval_decode_steps = false;
    let mut profile: Option<String> = None;
    let mut attested = false;
    let mut attested_manifest: Option<PathBuf> = None;
    let mut thinking_answer_reserve: usize = env::var("COCOON_THINKING_ANSWER_RESERVE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let mut normalize_tool_names: bool =
        parse_tool_name_norm_env(env::var("COCOON_NORMALIZE_TOOL_NAMES").ok().as_deref());
    let mut dp_router = false;
    let mut dp_backends: Vec<String> = Vec::new();
    let mut dp_affinity_slack: usize = 8;
    let mut topology_emulated = false;
    let mut eval_tp_mp: Option<PathBuf> = None;
    let mut tp_mp_worker = false;
    let mut tp_rank: usize = 0;
    let mut tp_world: usize = 2;
    let mut tp_coord: Option<String> = None;
    let mut hf_revision: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => {
                i += 1;
                if i < args.len() {
                    model = PathBuf::from(&args[i]);
                }
            }
            "--tokenizer" | "-t" => {
                i += 1;
                if i < args.len() {
                    tokenizer_dir = PathBuf::from(&args[i]);
                }
            }
            "--host" => {
                i += 1;
                if i < args.len() {
                    host = args[i].clone();
                }
            }
            "--port" | "-p" => {
                i += 1;
                if i < args.len() {
                    port = args[i].parse().unwrap_or(8080);
                }
            }
            "--mode" => {
                i += 1;
                if i < args.len() {
                    mode = parse_mode(&args[i]);
                }
            }
            "--max-seq" => {
                i += 1;
                if i < args.len() {
                    max_seq = args[i].parse().unwrap_or(2048);
                }
            }
            "--max-batch" => {
                i += 1;
                if i < args.len() {
                    max_batch = args[i].parse().unwrap_or(0);
                }
            }
            "--lru-slots" => {
                i += 1;
                if i < args.len() {
                    lru_slots = args[i].parse().unwrap_or(0);
                }
            }
            "--ram-slots" => {
                i += 1;
                if i < args.len() {
                    ram_slots = args[i].parse().unwrap_or(1200);
                    explicit_ram_slots = true;
                }
            }
            "--engram-dir" => {
                i += 1;
                if i < args.len() {
                    engram_dir = Some(PathBuf::from(&args[i]));
                }
            }
            "--max-tokens" => {
                i += 1;
                if i < args.len() {
                    max_tokens = args[i].parse().unwrap_or(128);
                }
            }
            "--temp" | "--temperature" => {
                i += 1;
                if i < args.len() {
                    temperature = args[i].parse().unwrap_or(0.0);
                }
            }
            "--spec-k" => {
                i += 1;
                if i < args.len() {
                    spec_k = args[i].parse().unwrap_or(8);
                }
            }
            "--draft-topk" => {
                i += 1;
                if i < args.len() {
                    draft_top_k = args[i].parse().unwrap_or(0);
                }
            }
            "--draft-bits" => {
                i += 1;
                if i < args.len() {
                    draft_bits = args[i].parse().unwrap_or(4);
                }
            }
            "--eps" => {
                i += 1;
                if i < args.len() {
                    cartridge.locality_eps = args[i].parse().unwrap_or(0.55);
                    explicit_eps = true;
                }
            }
            "--top1-eps" => {
                i += 1;
                if i < args.len() {
                    cartridge.top1_eps = args[i].parse().unwrap_or(0.15);
                    explicit_top1_eps = true;
                }
            }
            "--min-k" => {
                i += 1;
                if i < args.len() {
                    cartridge.min_k = args[i].parse().unwrap_or(4);
                    explicit_min_k = true;
                }
            }
            "--mass-keep" => {
                i += 1;
                if i < args.len() {
                    cartridge.mass_keep = args[i].parse().unwrap_or(0.72);
                    explicit_mass_keep = true;
                }
            }
            "--no-anchor-top1" => {
                cartridge.anchor_top1 = false;
            }
            "--prompt" => {
                i += 1;
                if i < args.len() {
                    prompts.push(args[i].clone());
                }
            }
            "--system" => {
                i += 1;
                if i < args.len() {
                    system_prompt = Some(args[i].clone());
                }
            }
            "--chat" => {
                chat_mode = true;
            }
            "--verify-parity" => {
                verify_parity = true;
            }
            "--unified-memory" => {
                unified_memory = true;
            }
            "--load-cartridge" => {
                i += 1;
                if i < args.len() {
                    load_cartridge = Some(PathBuf::from(&args[i]));
                }
            }
            "--save-cartridge" => {
                i += 1;
                if i < args.len() {
                    save_cartridge = Some(PathBuf::from(&args[i]));
                }
            }
            "--ep-worker" => {
                i += 1;
                if i < args.len() {
                    ep_worker = Some(args[i].clone());
                }
            }
            "--ep-peer" => {
                i += 1;
                if i < args.len() {
                    ep_peer = Some(args[i].clone());
                }
            }
            "--ep-split" => {
                i += 1;
                if i < args.len() {
                    ep_split = args[i].parse().unwrap_or(176);
                }
            }
            "--ep-rank" => {
                i += 1;
                if i < args.len() {
                    ep_rank = args[i].parse().unwrap_or(1);
                }
            }
            "--ep-world" => {
                i += 1;
                if i < args.len() {
                    ep_world = args[i].parse().unwrap_or(2);
                }
            }
            "--bench-batch" => {
                i += 1;
                if i < args.len() {
                    bench_batch = args[i].parse().unwrap_or(8);
                }
            }
            "--record-dir" => {
                i += 1;
                if i < args.len() {
                    record_dir = Some(PathBuf::from(&args[i]));
                }
            }
            "--api-key" => {
                i += 1;
                if i < args.len() {
                    api_key = Some(args[i].clone());
                }
            }
            "--admin-key" => {
                i += 1;
                if i < args.len() {
                    admin_key = Some(args[i].clone());
                }
            }
            "--cors-origin" => {
                i += 1;
                if i < args.len() {
                    cors_origin = Some(args[i].clone());
                }
            }
            "--eval-tok" => {
                i += 1;
                if i < args.len() {
                    eval_tok = Some(PathBuf::from(&args[i]));
                }
            }
            "--eval-logits" => {
                i += 1;
                if i < args.len() {
                    eval_logits = Some(PathBuf::from(&args[i]));
                }
            }
            "--eval-trajectory" => {
                i += 1;
                if i < args.len() {
                    eval_trajectory = Some(PathBuf::from(&args[i]));
                }
            }
            "--eval-trajectory-batch" => {
                i += 1;
                if i < args.len() {
                    eval_trajectory_batch = args[i].parse().unwrap_or(25);
                }
            }
            "--eval-generate" => {
                i += 1;
                if i < args.len() {
                    eval_generate = Some(PathBuf::from(&args[i]));
                }
            }
            "--eval-gen-logits-sha" => {
                i += 1;
                if i < args.len() {
                    eval_gen_logits_sha = Some(PathBuf::from(&args[i]));
                }
            }
            "--eval-out" => {
                i += 1;
                if i < args.len() {
                    eval_out = Some(PathBuf::from(&args[i]));
                }
            }
            "--eval-dump-layers" => {
                i += 1;
                if i < args.len() {
                    eval_dump_layers = Some(PathBuf::from(&args[i]));
                }
            }
            "--eval-qsa-blocks" => {
                i += 1;
                if i < args.len() {
                    eval_qsa_blocks = Some(PathBuf::from(&args[i]));
                }
            }
            "--eval-layer-tf-tcp" => {
                i += 1;
                if i < args.len() {
                    eval_layer_tf_tcp = Some(args[i].clone());
                }
            }
            "--eval-wp5" => {
                i += 1;
                if i < args.len() {
                    eval_wp5 = Some(PathBuf::from(&args[i]));
                }
            }
            "--eval-wp5-axes" => {
                i += 1;
                if i < args.len() {
                    eval_wp5_axes = Some(args[i].clone());
                }
            }
            "--eval-dflash2-s2" => {
                i += 1;
                if i < args.len() {
                    eval_dflash2_s2 = Some(PathBuf::from(&args[i]));
                }
            }
            "--eval-all-positions" => {
                eval_all_positions = true;
            }
            "--eval-decode-steps" => {
                eval_decode_steps = true;
            }
            "--profile" => {
                i += 1;
                if i < args.len() {
                    profile = Some(args[i].clone());
                }
            }
            "--attested" => {
                attested = true;
            }
            "--attested-manifest" => {
                i += 1;
                if i < args.len() {
                    attested_manifest = Some(PathBuf::from(&args[i]));
                }
            }
            "--thinking-answer-reserve" => {
                i += 1;
                if i < args.len() {
                    thinking_answer_reserve = args[i].parse().unwrap_or(0);
                }
            }
            "--no-ledger" => {
                record_dir = None;
            }
            "--normalize-tool-names" => {
                normalize_tool_names = true;
            }
            "--no-normalize-tool-names" => {
                normalize_tool_names = false;
            }
            "--dp-router" => {
                dp_router = true;
            }
            "--dp-backends" => {
                i += 1;
                if i < args.len() {
                    for b in args[i].split(',') {
                        let s = b.trim();
                        if !s.is_empty() {
                            dp_backends.push(s.to_string());
                        }
                    }
                }
            }
            "--dp-affinity-slack" => {
                i += 1;
                if i < args.len() {
                    dp_affinity_slack = args[i].parse().unwrap_or(8);
                }
            }
            "--topology-emulated" => {
                topology_emulated = true;
            }
            "--eval-tp-mp" => {
                i += 1;
                if i < args.len() {
                    eval_tp_mp = Some(PathBuf::from(&args[i]));
                }
            }
            "--tp-mp-worker" => {
                tp_mp_worker = true;
            }
            "--tp-rank" => {
                i += 1;
                if i < args.len() {
                    tp_rank = args[i].parse().unwrap_or(0);
                }
            }
            "--tp-world" => {
                i += 1;
                if i < args.len() {
                    tp_world = args[i].parse().unwrap_or(2);
                }
            }
            "--tp-coord" => {
                i += 1;
                if i < args.len() {
                    tp_coord = Some(args[i].clone());
                }
            }
            "--pull" => {
                i += 1;
                if i < args.len() {
                    let raw = args[i].trim();
                    let uri = if raw.starts_with("hf://") {
                        raw.to_string()
                    } else {
                        format!("hf://{raw}")
                    };
                    model = PathBuf::from(uri);
                }
            }
            "--dflash2" => {
                i += 1;
                if i < args.len() {
                    let raw = args[i].trim();
                    let resolved = if let Some(hf_ref) = parse_hf_model_ref(raw) {
                        match ensure_hf_model_cached(&hf_ref) {
                            Ok(p) => p,
                            Err(err) => {
                                eprintln!(
                                    "[kvark-cocoon] error fetching --dflash2 {}: {err}",
                                    hf_ref.display_uri()
                                );
                                std::process::exit(1);
                            }
                        }
                    } else {
                        PathBuf::from(raw)
                    };
                    std::env::set_var("COCOON_DFLASH2_DIR", &resolved);
                }
            }
            "--revision" => {
                i += 1;
                if i < args.len() {
                    let rev = args[i].trim();
                    if !is_valid_hf_revision(rev) {
                        eprintln!(
                            "[kvark-cocoon] error: invalid --revision '{rev}' (expected ASCII [A-Za-z0-9._-], no '..' or leading '-'/'./')"
                        );
                        std::process::exit(2);
                    }
                    hf_revision = Some(rev.to_string());
                }
            }
            "--help" | "-h" => {
                print_usage();
                std::process::exit(0);
            }
            other if other.starts_with('-') => {
                eprintln!("[kvark-cocoon] error: unknown flag '{other}' (run --help for supported options)");
                std::process::exit(2);
            }
            _ => {}
        }
        i += 1;
    }

    if model.as_os_str().is_empty() && !dp_router {
        print_usage();
        std::process::exit(1);
    }
    if let Some(s) = model.to_str() {
        if let Some(mut hf_ref) = parse_hf_model_ref(s) {
            if hf_ref.revision.is_none() {
                hf_ref.revision = hf_revision.clone();
            }
            match ensure_hf_model_cached(&hf_ref) {
                Ok(local_path) => {
                    model = local_path;
                }
                Err(err) => {
                    eprintln!("[kvark-cocoon] error fetching {}: {err}", hf_ref.display_uri());
                    std::process::exit(1);
                }
            }
        }
    }
    // DeepSeek-V4.1 (384 experts, top-6) uses strict Rank #1 anchor + high-fidelity defaults
    // (`eps=0.25, min_k=5, mass_keep=0.85`) for zero-artifact prose & code unless overridden!
    if model.is_dir() {
        if !explicit_top1_eps {
            cartridge.top1_eps = 0.0;
        }
        if !explicit_eps {
            cartridge.locality_eps = 0.25;
        }
        if !explicit_min_k {
            cartridge.min_k = 5;
        }
        if !explicit_mass_keep {
            cartridge.mass_keep = 0.85;
        }
    }
    if tokenizer_dir.as_os_str().is_empty() {
        tokenizer_dir = if model.is_dir() {
            if model.join("backbone").join("tokenizer.json").exists() {
                model.join("backbone")
            } else {
                model.clone()
            }
        } else if model
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            model.clone()
        } else {
            model.parent().unwrap_or_else(|| Path::new(".")).to_path_buf()
        };
    }
    CliArgs {
        model,
        tokenizer_dir,
        engram_dir,
        host,
        port,
        mode,
        max_seq,
        max_batch,
        lru_slots,
        ram_slots,
        explicit_ram_slots,
        max_tokens,
        temperature,
        spec_k,
        draft_top_k,
        draft_bits,
        cartridge,
        prompts,
        system_prompt,
        chat_mode,
        verify_parity,
        unified_memory,
        load_cartridge,
        save_cartridge,
        ep_worker,
        ep_peer,
        ep_split,
        ep_rank,
        ep_world,
        bench_batch,
        record_dir,
        api_key,
        admin_key,
        cors_origin,
        eval_tok,
        eval_logits,
        eval_trajectory,
        eval_trajectory_batch,
        eval_generate,
        eval_gen_logits_sha,
        eval_out,
        eval_dump_layers,
        eval_qsa_blocks,
        eval_layer_tf_tcp,
        eval_wp5,
        eval_wp5_axes,
        eval_dflash2_s2,
        eval_all_positions,
        eval_decode_steps,
        profile,
        attested,
        attested_manifest,
        thinking_answer_reserve,
        normalize_tool_names,
        dp_router,
        dp_backends,
        dp_affinity_slack,
        topology_emulated,
        eval_tp_mp,
        tp_mp_worker,
        tp_rank,
        tp_world,
        tp_coord,
    }
}

/// Parsed `hf://<org>/<repo>[:<quant-tag>][@<revision>]` reference for reproducible model downloads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfModelRef {
    pub repo_id: String,
    pub quant_tag: Option<String>,
    pub revision: Option<String>,
}

impl HfModelRef {
    pub fn display_uri(&self) -> String {
        let mut s = format!("hf://{}", self.repo_id);
        if let Some(ref qt) = self.quant_tag {
            s.push(':');
            s.push_str(qt);
        }
        if let Some(ref rev) = self.revision {
            s.push('@');
            s.push_str(rev);
        }
        s
    }
}

pub fn is_valid_hf_revision(rev: &str) -> bool {
    !rev.is_empty()
        && rev.len() <= 128
        && !rev.starts_with('-')
        && !rev.starts_with('.')
        && !rev.contains("..")
        && rev
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

/// Parse and validate an `hf://<org>/<repo>[:<quant-tag>][@<revision>]` URI.
/// Rejects path traversal (`..`), leading `-`/`.`, whitespace, and shell metacharacters.
pub fn parse_hf_model_ref(raw: &str) -> Option<HfModelRef> {
    let rest = raw.strip_prefix("hf://")?.trim_end_matches('/');
    let (repo_and_tag, revision) = match rest.split_once('@') {
        Some((rp, rev)) => {
            if rev.contains('@') || !is_valid_hf_revision(rev) {
                return None;
            }
            (rp, Some(rev.to_string()))
        }
        None => (rest, None),
    };
    let (repo_part, quant_tag) = match repo_and_tag.split_once(':') {
        Some((rp, qt)) => {
            if qt.contains(':') || !is_valid_hf_revision(qt) {
                return None;
            }
            (rp, Some(qt.to_string()))
        }
        None => (repo_and_tag, None),
    };
    let mut parts = repo_part.split('/');
    let org = parts.next()?;
    let repo = parts.next()?;
    if parts.next().is_some() || org.is_empty() || repo.is_empty() {
        return None;
    }
    let valid_seg = |seg: &str| {
        !seg.starts_with('-')
            && !seg.starts_with('.')
            && !seg.contains("..")
            && seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    };
    if !valid_seg(org) || !valid_seg(repo) {
        return None;
    }
    Some(HfModelRef {
        repo_id: format!("{org}/{repo}"),
        quant_tag,
        revision,
    })
}

/// Backward-compatible wrapper returning `<org>/<repo>` for `hf://<org>/<repo>[:QUANT][@rev]`.
pub fn parse_hf_model_uri(raw: &str) -> Option<String> {
    parse_hf_model_ref(raw).map(|r| r.repo_id)
}

const HF_PULL_COMPLETE_MARKER: &str = ".cocoon_pull_complete.json";

fn cocoon_model_cache_dir(hf_ref: &HfModelRef) -> PathBuf {
    let base = env::var("COCOON_MODEL_CACHE")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = env::var("HOME")
                .or_else(|_| env::var("USERPROFILE"))
                .unwrap_or_else(|_| ".".to_string());
            PathBuf::from(home).join(".cache").join("cocoon").join("models")
        });
    let mut key = hf_ref.repo_id.replace('/', "__");
    if let Some(ref qt) = hf_ref.quant_tag {
        key.push_str("__q_");
        key.push_str(qt);
    }
    if let Some(ref rev) = hf_ref.revision {
        key.push_str("__rev_");
        key.push_str(rev);
    }
    base.join(key)
}

fn verify_safetensors_index_shards(base_dir: &Path, index_path: &Path) -> Result<(), String> {
    let raw = std::fs::read_to_string(index_path)
        .map_err(|e| format!("read {}: {e}", index_path.display()))?;
    let j = parse_json(&raw).map_err(|e| format!("parse {}: {e}", index_path.display()))?;
    let wm = j
        .get("weight_map")
        .and_then(|v| v.as_obj())
        .ok_or_else(|| format!("{} missing weight_map object", index_path.display()))?;
    if wm.is_empty() {
        return Err(format!("{} has empty weight_map", index_path.display()));
    }
    let mut shards: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for val in wm.values() {
        let Some(fname) = val.as_str() else {
            return Err(format!("{} has non-string weight_map shard entry", index_path.display()));
        };
        if fname.is_empty()
            || fname.contains("..")
            || fname.contains('/')
            || fname.contains('\\')
        {
            return Err(format!(
                "{} contains unsafe shard path '{fname}'",
                index_path.display()
            ));
        }
        shards.insert(fname.to_string());
    }
    let mut missing = Vec::new();
    for shard in &shards {
        let sp = base_dir.join(shard);
        let ok = std::fs::metadata(&sp)
            .map(|m| m.is_file() && m.len() > 0)
            .unwrap_or(false);
        if !ok {
            missing.push(shard.clone());
        }
    }
    if !missing.is_empty() {
        return Err(format!(
            "missing or empty weight shard(s) listed in {}: {}",
            index_path.display(),
            missing.join(", ")
        ));
    }
    Ok(())
}

/// Verify that a downloaded model directory contains both config and all required weight files
/// (every shard referenced by `model.safetensors.index.json`, a non-empty `.safetensors`/`.ccn`,
/// OR a self-contained non-empty `.gguf` file).
pub fn verify_hf_dir_weights(dir: &Path) -> Result<(), String> {
    // Self-contained GGUF download (zero external config.json/tokenizer.json required!)
    if let Ok(rd) = std::fs::read_dir(dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                && std::fs::metadata(&p)
                    .map(|m| m.is_file() && m.len() >= 24)
                    .unwrap_or(false)
            {
                return Ok(());
            }
        }
    }
    let has_root_cfg = dir.join("config.json").is_file();
    let has_bb_cfg = dir.join("backbone").join("config.json").is_file();
    if !has_root_cfg && !has_bb_cfg {
        return Err(format!("config.json missing in {}", dir.display()));
    }
    let root_idx = dir.join("model.safetensors.index.json");
    if root_idx.is_file() {
        return verify_safetensors_index_shards(dir, &root_idx);
    }
    let bb_idx = dir.join("backbone").join("model.safetensors.index.json");
    if bb_idx.is_file() {
        return verify_safetensors_index_shards(&dir.join("backbone"), &bb_idx);
    }
    // Single-file safetensors or packed .ccn checkpoint
    let rd = std::fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    for entry in rd.flatten() {
        let p = entry.path();
        if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
            if (ext.eq_ignore_ascii_case("safetensors") || ext.eq_ignore_ascii_case("ccn"))
                && std::fs::metadata(&p)
                    .map(|m| m.is_file() && m.len() > 0)
                    .unwrap_or(false)
            {
                return Ok(());
            }
        }
    }
    Err(format!(
        "no non-empty weight shards (.safetensors/.ccn) found in {}",
        dir.display()
    ))
}

/// Returns `true` ONLY when the completion sentinel exists AND every required config/weight shard
/// is present and non-empty (so interrupted downloads that wrote `config.json` never look complete).
pub fn is_hf_cache_complete(dir: &Path) -> bool {
    dir.join(HF_PULL_COMPLETE_MARKER).is_file() && verify_hf_dir_weights(dir).is_ok()
}

fn write_hf_pull_complete_marker(dir: &Path, hf_ref: &HfModelRef) -> Result<(), String> {
    let tmp = dir.join(format!("{HF_PULL_COMPLETE_MARKER}.tmp.{}", std::process::id()));
    let final_p = dir.join(HF_PULL_COMPLETE_MARKER);
    let rev_json = match &hf_ref.revision {
        Some(r) => escape_json_str(r),
        None => "null".to_string(),
    };
    let payload = format!(
        "{{\"repo_id\":{},\"revision\":{},\"verified_at_unix\":{}}}\n",
        escape_json_str(&hf_ref.repo_id),
        rev_json,
        unix_secs()
    );
    std::fs::write(&tmp, payload.as_bytes()).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, &final_p)
        .map_err(|e| format!("rename {} -> {}: {e}", tmp.display(), final_p.display()))
}

fn resolve_cached_hf_target(dst: &Path, hf_ref: &HfModelRef) -> PathBuf {
    if let Some(ref qt) = hf_ref.quant_tag {
        let qt_lc = qt.to_ascii_lowercase();
        if let Ok(rd) = std::fs::read_dir(dst) {
            let mut ggufs: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                })
                .collect();
            ggufs.sort();
            if let Some(exact) = ggufs.iter().find(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase()
                    .contains(&qt_lc)
            }) {
                return exact.clone();
            }
            if ggufs.len() == 1 {
                return ggufs.into_iter().next().unwrap();
            }
        }
    }
    dst.to_path_buf()
}

fn ensure_hf_model_cached(hf_ref: &HfModelRef) -> Result<PathBuf, String> {
    let dst = cocoon_model_cache_dir(hf_ref);
    if is_hf_cache_complete(&dst) {
        let target = resolve_cached_hf_target(&dst, hf_ref);
        eprintln!(
            "[kvark-cocoon] Using verified cached model {} at {}",
            hf_ref.display_uri(),
            target.display()
        );
        return Ok(target);
    }
    std::fs::create_dir_all(&dst).map_err(|e| format!("create {}: {e}", dst.display()))?;
    let dst_s = dst.to_string_lossy().to_string();
    eprintln!("[kvark-cocoon] Fetching {} -> {dst_s} ...", hf_ref.display_uri());

    let gguf_pattern: Option<String> = hf_ref.quant_tag.as_ref().map(|qt| {
        if qt.to_ascii_lowercase().ends_with(".gguf") {
            qt.clone()
        } else {
            format!("*{qt}*.gguf")
        }
    });
    let mut cli_args: Vec<String> = vec![
        "download".into(),
        hf_ref.repo_id.clone(),
        "--local-dir".into(),
        dst_s.clone(),
    ];
    if let Some(ref pat) = gguf_pattern {
        cli_args.push("--include".into());
        cli_args.push(pat.clone());
    }
    if let Some(ref rev) = hf_ref.revision {
        cli_args.push("--revision".into());
        cli_args.push(rev.clone());
    }
    let py_script = "import sys; from huggingface_hub import snapshot_download; kw = {'repo_id': sys.argv[1], 'local_dir': sys.argv[2]}; (kw.update({'revision': sys.argv[3]}) if len(sys.argv) > 3 and sys.argv[3] else None); (kw.update({'allow_patterns': [sys.argv[4]]}) if len(sys.argv) > 4 and sys.argv[4] else None); snapshot_download(**kw)";
    let py_args: Vec<String> = vec![
        "-c".into(),
        py_script.into(),
        hf_ref.repo_id.clone(),
        dst_s.clone(),
        hf_ref.revision.clone().unwrap_or_default(),
        gguf_pattern.clone().unwrap_or_default(),
    ];
    let candidates: [(&str, &[String]); 4] = [
        ("hf", &cli_args),
        ("huggingface-cli", &cli_args),
        ("python3", &py_args),
        ("python", &py_args),
    ];
    let mut last_err = String::from(
        "no downloader found (`hf`, `huggingface-cli`, or `python3` with `huggingface_hub`)",
    );
    for (prog, argv) in candidates {
        match std::process::Command::new(prog).args(argv).status() {
            Ok(st) if st.success() => match verify_hf_dir_weights(&dst) {
                Ok(()) => {
                    write_hf_pull_complete_marker(&dst, hf_ref)?;
                    let target = resolve_cached_hf_target(&dst, hf_ref);
                    eprintln!(
                        "[kvark-cocoon] Fetched & verified {} via `{prog}` into {}",
                        hf_ref.display_uri(),
                        target.display()
                    );
                    return Ok(target);
                }
                Err(v_err) => {
                    last_err = format!("`{prog}` succeeded but model verification failed: {v_err}");
                }
            },
            Ok(st) => {
                last_err = format!("`{prog}` exited with status {st}");
            }
            Err(_) => {}
        }
    }
    Err(last_err)
}

fn print_usage() {
    eprintln!(
        "Usage:\n\
         \x20 cocoon-serve doctor [--json]               Detect GPUs, PCIe link width, driver, and certified models\n\
         \x20 cocoon-serve setup [--json]                Show recommended model pull & launch commands for this hardware\n\
         \x20 cocoon-serve --model <model.gguf | model.ccn | dir | hf://org/repo[:QUANT]> [--tokenizer <dir>] [--dflash2 <path|hf://...>] [options]\n\
         Options:\n\
           --port <8080>           HTTP server port (OpenAI /v1/chat/completions & Anthropic /v1/messages)\n\
           --host <127.0.0.1>      Bind address\n\
           --pull <org/repo>       Fetch public Hugging Face repo into cache and serve immediately\n\
           --profile <attested|fast> Numeric execution profile (default: attested)\n\
           --attested              Refuse startup unless signed external attested_manifest.json verifies (profile_sha256, engine_build_id) and no experimental/unknown COCOON_* env vars are set\n\
           --attested-manifest <f> Path to signed external attested_manifest.json (or COCOON_ATTESTED_MANIFEST)\n\
           --api-key <token>       Require Authorization: Bearer <token> or x-api-key: <token> (or COCOON_API_KEY)\n\
           --admin-key <token>     Required Bearer token for POST /v1/records/shred (or COCOON_ADMIN_KEY)\n\
           --cors-origin <origin>  Optional Access-Control-Allow-Origin (default: none/disabled)\n\
           --mode <spec|exact|cartridge|cartridge-spec|draft> Decode engine mode (default: spec)\n\
           --lru-slots <0=auto>    Tier-0 VRAM hot expert LFU-LRU slots (0 = auto-size)\n\
           --ram-slots <1200>      Tier-1 Host RAM LFU expert cache slots (DeepSeek-V4.1)\n\
           --engram-dir <dir>      Optional Engram NVMe shard directory (DeepSeek-V4.1)\n\
           --draft-bits <4|2|0>    Stratum A precision (0 = no draft, max lossless VRAM slots!)\n\
           --eps <0.55>            L1-CARTRIDGE locality tie-break margin (0.0..0.85)\n\
           --top1-eps <0.15>       L1-CARTRIDGE conservative rank #1 tie-break guard\n\
           --min-k <4>             L1-CARTRIDGE minimum active experts (Dynamic Chen-Yao k)\n\
           --mass-keep <0.68>      L1-CARTRIDGE target probability mass fraction\n\
           --no-anchor-top1        Allow L1-CARTRIDGE soft tie-break on rank #1 expert too\n\
           --max-seq <2048>        Max KV-cache sequence length\n\
           --max-tokens <128>      Default max new tokens (CLI mode)\n\
           --temp <0.0>            Sampling temperature (0.0 = greedy)\n\
           --spec-k <8>            Speculative burst width K (2..8)\n\
           --draft-topk <0>        Stratum A draft experts (0 = full top_k, or e.g. 4 for Chen-Yao k/2)\n\
           --prompt \"...\"          Run one-shot CLI generation & print stats\n\
           --verify-parity         Run Exact K=1 vs Spec vs L1-CARTRIDGE vs Draft parity & speed test\n\
           --unified-memory        Force zero-copy Unified Memory arena (auto on DGX Spark GB10!)\n\
           --load-cartridge <f>    Pre-warm VRAM/RAM at boot from a 60 KB .cmap cartridge file\n\
           --save-cartridge <f>    Persist hot expert frequency map (60 KB .cmap) after run\n\
           --ep-worker <ip:port>   Run as EP=2 Pure-MoE Rank-1 Worker (e.g. 203.0.113.2:29500)\n\
           --ep-peer <ip:port>     Attach Master to EP=2 RoCE v2 Worker (0% disk, 100% VRAM!)\n\
           --ep-split <176>        Experts/layer on Rank 0 Master (Rank 1 holds ep_split..384)"
    );
}

pub fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn build_stop_ids(tok: &BpeTokenizer, cfg_eos: u32) -> Vec<u32> {
    let mut stops = vec![cfg_eos];
    if let Some(e) = tok.eos_id {
        if !stops.contains(&e) {
            stops.push(e);
        }
    }
    if tok.is_qwen4() || tok.is_qwen35_chatml() {
        for id in [248044u32, 248046u32] {
            if !stops.contains(&id) {
                stops.push(id);
            }
        }
    } else if tok.is_gemma4() {
        for id in [1u32, 106u32] {
            if !stops.contains(&id) {
                stops.push(id);
            }
        }
    } else if tok.is_inkling2() {
        for id in [
            tok.token_to_id("<|content_model_end_sampling|>").unwrap_or(200006),
            tok.token_to_id("<|endoftext|>").unwrap_or(199999),
        ] {
            if !stops.contains(&id) {
                stops.push(id);
            }
        }
    } else if tok.bos_id != Some(0) && !stops.contains(&0) {
        stops.push(0);
    }
    stops
}

fn print_stats(label: &str, st: &GenStats) {
    let tot = st.vram_hot_hits + st.vram_cold_misses;
    let vram_pct = if tot > 0 { 100.0 * st.vram_hot_hits as f64 / tot as f64 } else { 100.0 };
    let ram_pct = if tot > 0 { 100.0 * st.ram_hits as f64 / tot as f64 } else { 0.0 };
    let nvme_pct = if tot > 0 { 100.0 * st.nvme_misses as f64 / tot as f64 } else { 0.0 };
    let acc_str = if st.spec_drafted > 0 {
        let mean_len = if st.spec_steps > 0 {
            (st.spec_steps + st.spec_accepted) as f64 / st.spec_steps as f64
        } else {
            1.0
        };
        let p0 = if st.spec_pos_drafted[0] > 0 { st.spec_pos_accepted[0] as f64 / st.spec_pos_drafted[0] as f64 } else { 0.0 };
        let p1 = if st.spec_pos_drafted[1] > 0 { st.spec_pos_accepted[1] as f64 / st.spec_pos_drafted[1] as f64 } else { 0.0 };
        let p2 = if st.spec_pos_drafted[2] > 0 { st.spec_pos_accepted[2] as f64 / st.spec_pos_drafted[2] as f64 } else { 0.0 };
        format!(
            " | Spec alpha={:.1}% ({}/{}) mean_len={:.2} pos=({:.3},{:.3},{:.3})",
            100.0 * st.spec_accepted as f64 / st.spec_drafted as f64,
            st.spec_accepted,
            st.spec_drafted,
            mean_len,
            p0,
            p1,
            p2
        )
    } else {
        String::new()
    };
    let tier_str = if st.nvme_misses > 0 || st.ram_hits != st.vram_cold_misses {
        format!(
            "VRAM={:.1}% RAM={:.1}% NVMe={:.1}% ({}/{}/{})",
            vram_pct, ram_pct, nvme_pct, st.vram_hot_hits, st.ram_hits, st.nvme_misses
        )
    } else {
        format!("LRU hit={:.1}%", vram_pct)
    };
    let cache_str = if st.prefix_cached_tokens > 0 {
        format!(" [KV-cached {}/{}]", st.prefix_cached_tokens, st.prompt_tokens)
    } else {
        String::new()
    };
    println!(
        "[{label}] prompt={} tok{cache_str} ({:.1} ms, {:.1} tok/s) | gen={} tok ({:.1} ms, {:.2} tok/s) | PCIe={:.1} MiB | {tier_str}{acc_str}",
        st.prompt_tokens,
        st.prefill_ms,
        st.prefill_tok_s,
        st.generated_tokens,
        st.decode_ms,
        st.decode_tok_s,
        st.pcie_mib_total,
    );
}

/// Compute exact token boundary of leading `system` messages (if any) for `ring_ckpt` snapshotting.
pub fn system_prefix_checkpoint(tok: &BpeTokenizer, messages: &[ChatMessage], prompt_ids: &[u32]) -> Option<usize> {
    let sys_cnt = messages.iter().take_while(|m| m.role == "system").count();
    if sys_cnt == 0 {
        return None;
    }
    let sys_str = tok.format_chat_prompt(&messages[..sys_cnt], false);
    let sys_ids = tok.encode(&sys_str);
    let mut lcp = 0usize;
    let lim = sys_ids.len().min(prompt_ids.len().saturating_sub(1));
    while lcp < lim && sys_ids[lcp] == prompt_ids[lcp] {
        lcp += 1;
    }
    let even = lcp & !1;
    if even >= 2 { Some(even) } else { None }
}

fn run_verify_parity(engine: &mut OlmoeEngine, tok: &BpeTokenizer, cli: &CliArgs) {
    let user_prompt = cli.prompts.first().cloned().unwrap_or_else(|| {
        "Explain how Mixture-of-Experts language models work in three concise bullet points.".into()
    });
    let formatted = tok.format_chat_prompt(
        &[ChatMessage {
            role: "user".into(),
            content: user_prompt.clone(),
        }],
        true,
    );
    let prompt_ids = tok.encode(&formatted);
    let stop_ids = build_stop_ids(tok, engine.cfg.eos_token_id);

    println!("\n==========================================================================");
    println!("  COCOON REAL-MODEL PARITY & SPEED VERIFICATION (OLMoE-1B-7B)");
    println!("==========================================================================");
    println!("Prompt ({} tokens): {user_prompt}\n", prompt_ids.len());

    // 1. Exact K=1 (L0-EXACT bit-exact BF16)
    engine.reset_cache();
    let mut exact_ids = Vec::new();
    let mut dec = StreamDecoder::new();
    print!("[Exact K=1 Output] ");
    let _ = std::io::stdout().flush();
    let p_exact = GenParams {
        max_new_tokens: cli.max_tokens,
        temperature: 0.0,
        mode: DecodeMode::ExactK1,
        stop_token_ids: stop_ids.clone(),
        ..GenParams::default()
    };
    let st_exact = engine
        .generate(&prompt_ids, &p_exact, |tid| {
            exact_ids.push(tid);
            let piece = dec.push(tok, tid, true);
            print!("{piece}");
            let _ = std::io::stdout().flush();
            true
        })
        .expect("ExactK1 generation failed");
    println!("{}\n", dec.flush());
    print_stats("Exact K=1", &st_exact);

    // 2. L1-CARTRIDGE K=1 (100% Lossless BF16 Weights + Retro Locality-Aware Soft Tie-Breaking + Dynamic k!)
    engine.reset_cache();
    let mut cart_ids = Vec::new();
    let mut dec_c = StreamDecoder::new();
    print!(
        "\n[L1-CARTRIDGE K=1 (eps={:.2}, min_k={}, mass={:.2}, anchor_top1={}) Output] ",
        cli.cartridge.locality_eps,
        cli.cartridge.min_k,
        cli.cartridge.mass_keep,
        cli.cartridge.anchor_top1
    );
    let _ = std::io::stdout().flush();
    let p_cart = GenParams {
        max_new_tokens: cli.max_tokens,
        temperature: 0.0,
        mode: DecodeMode::CartridgeK1,
        cartridge: cli.cartridge,
        stop_token_ids: stop_ids.clone(),
        ..GenParams::default()
    };
    let st_cart = engine
        .generate(&prompt_ids, &p_cart, |tid| {
            cart_ids.push(tid);
            let piece = dec_c.push(tok, tid, true);
            print!("{piece}");
            let _ = std::io::stdout().flush();
            true
        })
        .expect("CartridgeK1 generation failed");
    println!("{}\n", dec_c.flush());
    print_stats("L1-CARTRIDGE K=1", &st_cart);

    if cli.draft_bits > 0 {
        // 3. Cocoon Self-Speculative K=8 (Stratum A VRAM Draft + Bit-Exact K=8 TCA-TBE Verify!)
        engine.reset_cache();
        let mut spec_ids = Vec::new();
        let mut dec2 = StreamDecoder::new();
        print!("\n[Cocoon Spec K={} Output] ", cli.spec_k);
        let _ = std::io::stdout().flush();
        let p_spec = GenParams {
            max_new_tokens: cli.max_tokens,
            temperature: 0.0,
            mode: DecodeMode::SpeculativeK8,
            spec_k: cli.spec_k,
            draft_top_k: cli.draft_top_k,
            stop_token_ids: stop_ids.clone(),
            ..GenParams::default()
        };
        let st_spec = engine
            .generate(&prompt_ids, &p_spec, |tid| {
                spec_ids.push(tid);
                let piece = dec2.push(tok, tid, true);
                print!("{piece}");
                let _ = std::io::stdout().flush();
                true
            })
            .expect("SpeculativeK8 generation failed");
        println!("{}\n", dec2.flush());
        print_stats("Cocoon Spec", &st_spec);

        // 4. L1-CARTRIDGE Speculative K=8 (Locality-Aware Stratum A Draft + Lossless BF16 K=8 Verify!)
        engine.reset_cache();
        let mut dec_cs = StreamDecoder::new();
        print!("\n[L1-CARTRIDGE Spec K={} Output] ", cli.spec_k);
        let _ = std::io::stdout().flush();
        let p_cart_spec = GenParams {
            max_new_tokens: cli.max_tokens,
            temperature: 0.0,
            mode: DecodeMode::CartridgeSpec,
            spec_k: cli.spec_k,
            draft_top_k: cli.draft_top_k,
            cartridge: cli.cartridge,
            stop_token_ids: stop_ids.clone(),
            ..GenParams::default()
        };
        let st_cart_spec = engine
            .generate(&prompt_ids, &p_cart_spec, |tid| {
                let piece = dec_cs.push(tok, tid, true);
                print!("{piece}");
                let _ = std::io::stdout().flush();
                true
            })
            .expect("CartridgeSpec generation failed");
        println!("{}\n", dec_cs.flush());
        print_stats("L1-CARTRIDGE Spec", &st_cart_spec);

        // 5. Pure-VRAM Stratum A Draft-Only (0 PCIe!)
        let mut dec3 = StreamDecoder::new();
        print!("\n[Stratum A VRAM-Only Draft Output] ");
        let _ = std::io::stdout().flush();
        let p_draft = GenParams {
            max_new_tokens: cli.max_tokens,
            temperature: 0.0,
            mode: DecodeMode::DraftOnly,
            draft_top_k: cli.draft_top_k,
            stop_token_ids: stop_ids,
            ..GenParams::default()
        };
        let st_draft = engine
            .generate(&prompt_ids, &p_draft, |tid| {
                let piece = dec3.push(tok, tid, true);
                print!("{piece}");
                let _ = std::io::stdout().flush();
                true
            })
            .expect("DraftOnly generation failed");
        println!("{}\n", dec3.flush());
        print_stats("VRAM Draft", &st_draft);

        let identical = exact_ids == spec_ids;
        println!("\n--------------------------------------------------------------------------");
        println!(
            "  TOKEN-FOR-TOKEN GREEDY PARITY (Exact K=1 vs Cocoon Spec K={}): {}",
            cli.spec_k,
            if identical {
                format!("PASS (100% IDENTICAL across all {} tokens!)", exact_ids.len())
            } else {
                format!(
                    "DIFF (exact len={}, spec len={})",
                    exact_ids.len(),
                    spec_ids.len()
                )
            }
        );
        println!(
            "  Exact K=1: {:.2} tok/s | Spec K={}: {:.2} tok/s ({:.2}x) | L1-CARTRIDGE K=1: {:.2} tok/s ({:.2}x) | L1-CARTRIDGE Spec: {:.2} tok/s ({:.2}x) | VRAM Draft: {:.2} tok/s",
            st_exact.decode_tok_s,
            cli.spec_k,
            st_spec.decode_tok_s,
            st_spec.decode_tok_s / st_exact.decode_tok_s.max(1e-6),
            st_cart.decode_tok_s,
            st_cart.decode_tok_s / st_exact.decode_tok_s.max(1e-6),
            st_cart_spec.decode_tok_s,
            st_cart_spec.decode_tok_s / st_exact.decode_tok_s.max(1e-6),
            st_draft.decode_tok_s
        );
    } else {
        println!("\n--------------------------------------------------------------------------");
        println!(
            "  Lossless Exact K=1: {:.2} tok/s | Lossless L1-CARTRIDGE K=1: {:.2} tok/s ({:.2}x speedup!)",
            st_exact.decode_tok_s,
            st_cart.decode_tok_s,
            st_cart.decode_tok_s / st_exact.decode_tok_s.max(1e-6)
        );
    }
    println!("==========================================================================");
}

pub fn write_http_json(stream: &mut TcpStream, status: &str, body: &str) {
    write_http_json_with_headers(stream, status, "", body);
}

pub fn write_http_json_with_headers(
    stream: &mut TcpStream,
    status: &str,
    extra_headers: &str,
    body: &str,
) {
    let cors = cors_headers_block();
    let resp = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: application/json\r\n\
         {cors}\
         {extra_headers}\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

pub fn sse_response_headers() -> String {
    let cors = cors_headers_block();
    format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: text/event-stream\r\n\
         Cache-Control: no-cache\r\n\
         {cors}\
         Transfer-Encoding: chunked\r\n\
         Connection: close\r\n\r\n"
    )
}

pub fn write_chunk(stream: &mut TcpStream, payload: &str) -> bool {
    let mut buf = Vec::with_capacity(payload.len() + 24);
    let _ = write!(&mut buf, "{:x}\r\n", payload.len());
    buf.extend_from_slice(payload.as_bytes());
    buf.extend_from_slice(b"\r\n");
    stream.write_all(&buf).is_ok()
}

pub static NEXT_REQ_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn split_think_content(full: &str) -> (String, Option<String>) {
    if full.contains("<|content_thinking|>")
        || full.contains("<|content_text|>")
        || full.contains("<|message_model|>")
    {
        let mut reasoning_parts: Vec<&str> = Vec::new();
        let mut vis = String::with_capacity(full.len());
        let mut pos = 0usize;
        let tag_think = "<|content_thinking|>";
        let tag_end = "<|end_message|>";
        while let Some(rel) = full[pos..].find(tag_think) {
            let start = pos + rel;
            vis.push_str(&full[pos..start]);
            let body_start = start + tag_think.len();
            if let Some(re) = full[body_start..].find(tag_end) {
                let seg = full[body_start..body_start + re].trim();
                if !seg.is_empty() {
                    reasoning_parts.push(seg);
                }
                pos = body_start + re + tag_end.len();
            } else {
                let seg = full[body_start..].trim();
                if !seg.is_empty() {
                    reasoning_parts.push(seg);
                }
                pos = full.len();
                break;
            }
        }
        vis.push_str(&full[pos..]);
        let cleaned = if vis.contains("<|content_invoke_tool_json|>") {
            vis.replace("<|content_text|>", "")
        } else {
            vis.replace("<|message_model|>", "")
                .replace("<|content_text|>", "")
                .replace("<|end_message|>", "")
        };
        let rea_opt = if reasoning_parts.is_empty() {
            None
        } else {
            Some(reasoning_parts.join("\n"))
        };
        return (cleaned.trim().to_string(), rea_opt);
    }
    if let Some(pos) = full.find("</think>") {
        let reasoning = full[..pos].trim_start_matches("<think>").trim().to_string();
        let visible = full[pos + "</think>".len()..].trim().to_string();
        let rea_opt = if reasoning.is_empty() {
            None
        } else {
            Some(reasoning)
        };
        if !visible.is_empty() || rea_opt.is_some() {
            return (visible, rea_opt);
        }
    }
    (full.to_string(), None)
}

pub fn apply_stop_strings(text: &str, stops: &[String]) -> (String, bool) {
    let mut best_pos: Option<usize> = None;
    for st in stops {
        if st.is_empty() {
            continue;
        }
        if let Some(p) = text.find(st.as_str()) {
            best_pos = Some(match best_pos {
                Some(prev) => prev.min(p),
                None => p,
            });
        }
    }
    if let Some(p) = best_pos {
        (text[..p].to_string(), true)
    } else {
        (text.to_string(), false)
    }
}

pub fn tail_prefix_len_for_tool_tag(s: &str) -> usize {
    let mut best = 0usize;
    for tag in ["<tool_call>", "<|content_invoke_tool_json|>"] {
        let max_k = s.len().min(tag.len() - 1);
        for k in (1..=max_k).rev() {
            if s.ends_with(&tag[..k]) {
                best = best.max(k);
                break;
            }
        }
    }
    best
}

fn format_bytes_array(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 4 + 2);
    s.push('[');
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&b.to_string());
    }
    s.push(']');
    s
}

pub fn format_single_logprob_entry(tok: &BpeTokenizer, st: &SampledToken) -> String {
    let raw_bytes = tok.token_bytes(st.token_id, false);
    let tok_str = String::from_utf8_lossy(&raw_bytes);
    let lp_raw = st.logprob.filter(|v| v.is_finite()).unwrap_or(0.0);
    // Match `cocoon_format::record::format_f32_compact` exactly (round-half-away-from-zero at 1e-6)
    // so dyadic halfway values like `-285/128 = -2.2265625` never diverge between HTTP responses and ledger records.
    let lp_q = ((lp_raw as f64) * 1_000_000.0).round() / 1_000_000.0;
    let lp = if lp_q == 0.0 { 0.0f64 } else { lp_q };
    let mut s = format!(
        "{{\"token\":{},\"logprob\":{lp:.6},\"bytes\":{},\"top_logprobs\":[",
        escape_json_str(&tok_str),
        format_bytes_array(&raw_bytes),
    );
    for (i, &(tid, tlp)) in st.top_logprobs.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let tb = tok.token_bytes(tid, false);
        let ts = String::from_utf8_lossy(&tb);
        let tlp_fin = if tlp.is_finite() { tlp } else { -100.0 };
        let tlp_q = ((tlp_fin as f64) * 1_000_000.0).round() / 1_000_000.0;
        let tlp_clean = if tlp_q == 0.0 { 0.0f64 } else { tlp_q };
        s.push_str(&format!(
            "{{\"token\":{},\"logprob\":{tlp_clean:.6},\"bytes\":{}}}",
            escape_json_str(&ts),
            format_bytes_array(&tb),
        ));
    }
    s.push_str("]}");
    s
}

pub fn format_openai_logprobs(tok: &BpeTokenizer, items: &[SampledToken]) -> String {
    let mut s = String::from(",\"logprobs\":{\"content\":[");
    for (i, st) in items.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format_single_logprob_entry(tok, st));
    }
    s.push_str("]}");
    s
}

pub fn format_openai_tool_calls_json(calls: &[ChatToolCall]) -> String {
    let mut s = String::from("[");
    for (i, c) in calls.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!(
            "{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
            escape_json_str(&c.id),
            escape_json_str(&c.name),
            escape_json_str(&c.arguments),
        ));
    }
    s.push(']');
    s
}

pub fn format_openai_tool_calls_delta_json(calls: &[ChatToolCall]) -> String {
    let mut s = String::from("[");
    for (i, c) in calls.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!(
            "{{\"index\":{i},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
            escape_json_str(&c.id),
            escape_json_str(&c.name),
            escape_json_str(&c.arguments),
        ));
    }
    s.push(']');
    s
}

pub struct ParsedChatReq {
    pub plain_messages: Vec<ChatMessage>,
    pub has_tools: bool,
    pub tools: Vec<ToolDef>,
    pub stream_sse: bool,
    pub include_usage: bool,
    pub max_new: usize,
    pub sample_spec: SampleSpec,
    #[allow(dead_code)]
    pub think_budget: Option<usize>,
    pub stop_strings: Vec<String>,
    pub mode: DecodeMode,
    pub prompt_ids: Vec<u32>,
    #[allow(dead_code)]
    pub prefix_snap_target: usize,
    #[allow(dead_code)]
    pub reusable_prefix_len: usize,
}

fn extract_message_content(val: Option<&JsonValue>) -> String {
    match val {
        Some(JsonValue::String(s)) => s.clone(),
        Some(JsonValue::Array(arr)) => {
            let mut out = String::new();
            for item in arr {
                if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                    out.push_str(t);
                }
            }
            out
        }
        _ => String::new(),
    }
}

pub fn parse_chat_completion_request(
    json: &JsonValue,
    tok: &BpeTokenizer,
    default_max: usize,
    default_temp: f32,
    default_mode: DecodeMode,
    default_think: Option<usize>,
    thinking_answer_reserve: usize,
) -> Result<ParsedChatReq, &'static str> {
    let mut rich_messages = Vec::new();
    let mut plain_messages = Vec::new();
    if let Some(arr) = json.get("messages").and_then(|v| v.as_arr()) {
        for m in arr {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let content = extract_message_content(m.get("content"));
            let tool_call_id = m
                .get("tool_call_id")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let name = m.get("name").and_then(|v| v.as_str()).map(|s| s.to_string());
            let mut tool_calls = Vec::new();
            if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_arr()) {
                for (idx, tc) in tcs.iter().enumerate() {
                    let id = tc
                        .get("id")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| format!("call_prev_{idx}"));
                    let fobj = tc.get("function").unwrap_or(tc);
                    let fname = fobj
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let fargs = match fobj.get("arguments") {
                        Some(JsonValue::String(s)) => s.clone(),
                        Some(other) => other.to_json_string(),
                        None => "{}".to_string(),
                    };
                    if !fname.is_empty() {
                        tool_calls.push(ChatToolCall {
                            id,
                            name: fname,
                            arguments: fargs,
                        });
                    }
                }
            }
            plain_messages.push(ChatMessage {
                role: role.to_string(),
                content: content.clone(),
            });
            rich_messages.push(RichChatMessage {
                role: role.to_string(),
                content,
                tool_calls,
                tool_call_id,
                name,
            });
        }
    }
    if rich_messages.is_empty() {
        return Err("missing messages");
    }

    let mut tools = Vec::new();
    if let Some(arr) = json.get("tools").and_then(|v| v.as_arr()) {
        for t in arr {
            let fobj = t.get("function").unwrap_or(t);
            let name = fobj
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if name.is_empty() {
                continue;
            }
            let raw_json = t.to_json_string();
            tools.push(ToolDef { name, raw_json });
        }
    }

    let tool_choice = match json.get("tool_choice") {
        Some(JsonValue::String(s)) => match s.as_str() {
            "none" => ToolChoice::None,
            "required" => ToolChoice::Required,
            _ => ToolChoice::Auto,
        },
        Some(JsonValue::Object(_)) => {
            if let Some(n) = json
                .get("tool_choice")
                .and_then(|v| v.get("function"))
                .and_then(|v| v.get("name"))
                .and_then(|v| v.as_str())
            {
                ToolChoice::Named(n.to_string())
            } else {
                ToolChoice::Auto
            }
        }
        _ => ToolChoice::Auto,
    };

    let reasoning_effort = json
        .get("reasoning_effort")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .or_else(|| {
            let direct_off = json.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false);
            let kwargs_off = json
                .get("chat_template_kwargs")
                .and_then(|k| k.get("enable_thinking"))
                .and_then(|v| v.as_bool())
                == Some(false);
            if direct_off || kwargs_off {
                Some("off".to_string())
            } else {
                None
            }
        });

    let stream_sse = json.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let include_usage = json
        .get("stream_options")
        .and_then(|v| v.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let max_new = json
        .get("max_tokens")
        .or_else(|| json.get("max_completion_tokens"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(default_max);
    let temperature = json
        .get("temperature")
        .and_then(|v| v.as_f64())
        .map(|v| (v as f32).max(0.0))
        .unwrap_or(default_temp);
    let top_p = json
        .get("top_p")
        .and_then(|v| v.as_f64())
        .map(|v| (v as f32).clamp(0.0, 1.0))
        .unwrap_or(1.0);
    let top_k = json
        .get("top_k")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(0);
    let seed = json
        .get("seed")
        .and_then(|v| v.as_u64())
        .unwrap_or_else(|| {
            if temperature <= 0.0 {
                42
            } else {
                let seq = NEXT_REQ_SEQ.fetch_add(1, Ordering::Relaxed);
                unix_secs().wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seq
            }
        });
    let top_logprobs = json
        .get("top_logprobs")
        .and_then(|v| v.as_u64())
        .map(|v| (v as usize).min(20))
        .unwrap_or(0);
    let want_logprobs =
        json.get("logprobs").and_then(|v| v.as_bool()).unwrap_or(false) || top_logprobs > 0;

    let think_budget = json
        .get("thinking_token_budget")
        .or_else(|| json.get("think_budget"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .filter(|&v| v > 0)
        .or(default_think)
        .or_else(|| {
            if thinking_answer_reserve > 0 && max_new > 128 {
                let eff_res = thinking_answer_reserve.min(max_new / 4).max(64);
                if max_new > eff_res + 64 {
                    Some(max_new - eff_res)
                } else {
                    None
                }
            } else {
                None
            }
        });

    let mut stop_strings = Vec::new();
    match json.get("stop") {
        Some(JsonValue::String(s)) if !s.is_empty() => stop_strings.push(s.clone()),
        Some(JsonValue::Array(arr)) => {
            for item in arr {
                if let Some(s) = item.as_str() {
                    if !s.is_empty() {
                        stop_strings.push(s.to_string());
                    }
                }
            }
        }
        _ => {}
    }

    let mode = json
        .get("mode")
        .and_then(|v| v.as_str())
        .map(parse_mode)
        .unwrap_or(default_mode);

    let has_tools = !tools.is_empty() && tool_choice != ToolChoice::None;
    let prompt_str = tok.format_chat_prompt_with_tools(
        &rich_messages,
        &tools,
        &tool_choice,
        reasoning_effort.as_deref(),
        true,
    );
    let prompt_ids = tok.encode(&prompt_str);
    // P0-c: compute strictly reusable prefix length BEFORE trailing chat-template generation suffix
    // (`<|im_end|>\n<|im_start|>assistant\n<think>...`) + 1-token BPE boundary guard, so returning waves
    // never capture `<|im_end|>` in the final 64-token snapshot block (fixes 64x32K & U[28K,36K] cliff).
    let chat_eos_id = tok.token_to_id("<|im_end|>").or(tok.eos_id).unwrap_or(248046);
    let reusable_prefix_len =
        cocoon_engine::blocks::prefix_index::reusable_prefix_end_pos(&prompt_ids, chat_eos_id);
    let prior_ids_opt: Option<Vec<u32>> = if rich_messages.len() >= 2 {
        let pref_str = tok.format_chat_prompt_with_tools(
            &rich_messages[..rich_messages.len() - 1],
            &tools,
            &tool_choice,
            reasoning_effort.as_deref(),
            false,
        );
        Some(tok.encode(&pref_str))
    } else {
        None
    };
    let prefix_snap_target = cocoon_engine::blocks::prefix_index::choose_chat_prefix_snap_target(
        &prompt_ids,
        chat_eos_id,
        prior_ids_opt.as_deref(),
        64,
        4096,
    );

    Ok(ParsedChatReq {
        plain_messages,
        has_tools,
        tools,
        stream_sse,
        include_usage,
        max_new,
        sample_spec: SampleSpec {
            temperature,
            top_p,
            top_k,
            seed,
            want_logprobs,
            top_logprobs,
        },
        think_budget,
        stop_strings,
        mode,
        prompt_ids,
        prefix_snap_target,
        reusable_prefix_len,
    })
}

fn handle_client(
    mut stream: TcpStream,
    engine: &mut ActiveEngine,
    tok: &BpeTokenizer,
    model_name: &str,
    default_cli: &CliArgs,
    sec: &HttpSecurityConfig,
) {
    let (head, body_res) = match read_http_head_and_body(&stream, MAX_HTTP_BODY_BYTES) {
        Ok(Some(pair)) => pair,
        Ok(None) => return,
        Err((st, body)) => {
            write_http_json(&mut stream, st, body);
            return;
        }
    };
    let method = head.method.as_str();
    let path = route_path(head.path.as_str());
    let content_len = head.content_len;

    if method == "OPTIONS" {
        write_http_json(&mut stream, "204 No Content", "");
        return;
    }

    if method == "GET" && path == "/health" {
        let prof = engine.numeric_profile();
        let vram_gib = engine.vram_allocated_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
        let body = prof.health_json_with_edition(
            model_name,
            1,
            vram_gib,
            engine.gpu_count(),
            engine.gpu_interconnect_topology(),
            "core",
            &[],
        );
        write_http_json(&mut stream, "200 OK", &body);
        return;
    }

    if !sec.check_api_auth_with_x_api_key(head.authorization.as_deref(), head.x_api_key.as_deref()) {
        let body = if path == "/v1/messages" || path == "/messages" {
            anthropic::format_anthropic_error_json("authentication_error", "invalid x-api-key or bearer token")
        } else {
            "{\"error\":\"unauthorized\"}".to_string()
        };
        write_http_json(&mut stream, "401 Unauthorized", &body);
        return;
    }

    if method == "GET" && path == "/v1/models" {
        let body = format!(
            "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":{},\"owned_by\":\"cocoon\"}}]}}",
            escape_json_str(model_name),
            unix_secs()
        );
        write_http_json(&mut stream, "200 OK", &body);
        return;
    }

    if method == "POST" && path == "/v1/chat/completions" {
        if content_len > MAX_HTTP_BODY_BYTES {
            write_http_json(&mut stream, "413 Payload Too Large", "{\"error\":\"body exceeds 4 MiB limit\"}");
            return;
        }
        let body_buf = match body_res {
            Ok(b) => b,
            Err((st, body)) => {
                write_http_json(&mut stream, st, body);
                return;
            }
        };
        let Ok(body_str) = std::str::from_utf8(&body_buf) else {
            write_http_json(&mut stream, "400 Bad Request", "{\"error\":\"invalid utf-8\"}");
            return;
        };
        let Ok(json) = parse_json(body_str) else {
            write_http_json(&mut stream, "400 Bad Request", "{\"error\":\"invalid json\"}");
            return;
        };

        let req = match parse_chat_completion_request(
            &json,
            tok,
            default_cli.max_tokens,
            default_cli.temperature,
            default_cli.mode,
            engine.default_think_budget(),
            default_cli.thinking_answer_reserve,
        ) {
            Ok(r) => r,
            Err(msg) => {
                let body = format!("{{\"error\":{}}}", escape_json_str(msg));
                write_http_json(&mut stream, "400 Bad Request", &body);
                return;
            }
        };

        let params = GenParams {
            max_new_tokens: req.max_new,
            temperature: req.sample_spec.temperature,
            top_p: req.sample_spec.top_p,
            top_k: req.sample_spec.top_k,
            seed: req.sample_spec.seed,
            want_logprobs: req.sample_spec.want_logprobs,
            top_logprobs: req.sample_spec.top_logprobs,
            mode: req.mode,
            spec_k: default_cli.spec_k,
            draft_top_k: default_cli.draft_top_k,
            cartridge: default_cli.cartridge,
            stop_token_ids: build_stop_ids(tok, engine.eos_token_id()),
            prefix_checkpoint_pos: system_prefix_checkpoint(tok, &req.plain_messages, &req.prompt_ids),
            think_budget: req.think_budget,
        };

        let req_id = format!("chatcmpl-cocoon-{}", unix_secs());
        let created = unix_secs();
        let want_logprobs = req.sample_spec.want_logprobs;

        if req.stream_sse {
            let hdr = sse_response_headers();
            if stream.write_all(hdr.as_bytes()).is_err() {
                return;
            }
            let mut dec_vis = StreamDecoder::new();
            let mut dec_rea = StreamDecoder::new();
            let think_open_id = tok.token_to_id("<think>").unwrap_or(248068);
            let think_close_id = tok.token_to_id("</think>").unwrap_or(248069);
            let i2_think_open = tok.token_to_id("<|content_thinking|>");
            let i2_end_msg = tok.token_to_id("<|end_message|>");
            let i2_text_open = tok.token_to_id("<|content_text|>");
            let mut in_think = req.prompt_ids.last() == Some(&think_open_id)
                || (req.prompt_ids.len() >= 2
                    && req.prompt_ids[req.prompt_ids.len() - 2] == think_open_id
                    && tok.decode(&[*req.prompt_ids.last().unwrap()], false) == "\n");
            let mut sent_role = false;
            let mut tool_buf = String::new();
            let mut in_tool = false;
            let mut vis_acc = String::new();
            let mut stop_hit = false;
            let res = engine.generate_sampled(&req.prompt_ids, &params, |st| {
                let tid = st.token_id;
                let is_ctrl_think = tid == think_open_id
                    || tid == think_close_id
                    || Some(tid) == i2_think_open
                    || (in_think && (Some(tid) == i2_end_msg || Some(tid) == i2_text_open));
                let is_rea = if tid == think_open_id || Some(tid) == i2_think_open {
                    in_think = true;
                    true
                } else if tid == think_close_id || (in_think && (Some(tid) == i2_end_msg || Some(tid) == i2_text_open)) {
                    in_think = false;
                    true
                } else {
                    in_think
                };
                let lp = if want_logprobs {
                    format!(",\"logprobs\":{{\"content\":[{}]}}", format_single_logprob_entry(tok, &st))
                } else {
                    String::new()
                };
                let piece = if is_ctrl_think {
                    String::new()
                } else if is_rea {
                    dec_rea.push(tok, tid, true)
                } else {
                    dec_vis.push_preserving_tool_tags(tok, tid, true, req.has_tools)
                };
                if is_rea {
                    if !piece.is_empty() || want_logprobs {
                        let role_part = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                        let delta = if piece.is_empty() {
                            format!("{{{}}}", role_part.trim_end_matches(','))
                        } else {
                            format!("{{{role_part}\"reasoning_content\":{}}}", escape_json_str(&piece))
                        };
                        let data = format!(
                            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{delta},\"finish_reason\":null{lp}}}]}}\n\n",
                            escape_json_str(&req_id),
                            escape_json_str(model_name),
                        );
                        return write_chunk(&mut stream, &data);
                    }
                    return true;
                }
                if !req.stop_strings.is_empty() && !piece.is_empty() {
                    vis_acc.push_str(&piece);
                    let (_, hit) = apply_stop_strings(&vis_acc, &req.stop_strings);
                    if hit {
                        stop_hit = true;
                        return false;
                    }
                }
                if req.has_tools {
                    tool_buf.push_str(&piece);
                    if !in_tool {
                        if let Some(pos) = tool_buf.find("<tool_call>").or_else(|| tool_buf.find("<|content_invoke_tool_json|>")) {
                            let before = tool_buf[..pos].to_string();
                            tool_buf = tool_buf[pos..].to_string();
                            in_tool = true;
                            if !before.is_empty() || want_logprobs {
                                let role_part = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                                let delta = if before.is_empty() {
                                    format!("{{{}}}", role_part.trim_end_matches(','))
                                } else {
                                    format!("{{{role_part}\"content\":{}}}", escape_json_str(&before))
                                };
                                let data = format!(
                                    "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{delta},\"finish_reason\":null{lp}}}]}}\n\n",
                                    escape_json_str(&req_id),
                                    escape_json_str(model_name),
                                );
                                return write_chunk(&mut stream, &data);
                            }
                            return true;
                        }
                        let keep = tail_prefix_len_for_tool_tag(&tool_buf);
                        let emit_len = tool_buf.len() - keep;
                        if emit_len > 0 || want_logprobs {
                            let out_piece = tool_buf[..emit_len].to_string();
                            tool_buf.drain(..emit_len);
                            let role_part = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                            let delta = if out_piece.is_empty() {
                                format!("{{{}}}", role_part.trim_end_matches(','))
                            } else {
                                format!("{{{role_part}\"content\":{}}}", escape_json_str(&out_piece))
                            };
                            let data = format!(
                                "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{delta},\"finish_reason\":null{lp}}}]}}\n\n",
                                escape_json_str(&req_id),
                                escape_json_str(model_name),
                            );
                            return write_chunk(&mut stream, &data);
                        }
                        return true;
                    }
                    if want_logprobs {
                        let role_part = if !sent_role { sent_role = true; "\"role\":\"assistant\"" } else { "" };
                        let data = format!(
                            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{{role_part}}},\"finish_reason\":null{lp}}}]}}\n\n",
                            escape_json_str(&req_id),
                            escape_json_str(model_name),
                        );
                        return write_chunk(&mut stream, &data);
                    }
                    return true;
                }
                if piece.is_empty() && !want_logprobs {
                    return true;
                }
                let role_part = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                let delta = if piece.is_empty() {
                    format!("{{{}}}", role_part.trim_end_matches(','))
                } else {
                    format!("{{{role_part}\"content\":{}}}", escape_json_str(&piece))
                };
                let data = format!(
                    "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{delta},\"finish_reason\":null{lp}}}]}}\n\n",
                    escape_json_str(&req_id),
                    escape_json_str(model_name),
                );
                write_chunk(&mut stream, &data)
            });
            let rem_rea = dec_rea.flush();
            if !rem_rea.is_empty() && !stop_hit {
                let role_part = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                let data = format!(
                    "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{{role_part}\"reasoning_content\":{}}},\"finish_reason\":null}}]}}\n\n",
                    escape_json_str(&req_id),
                    escape_json_str(model_name),
                    escape_json_str(&rem_rea)
                );
                let _ = write_chunk(&mut stream, &data);
            }
            let rem = dec_vis.flush();
            let mut finish_reason = if stop_hit { "stop" } else { "stop" };
            let mut tool_norm_field = String::new();
            if req.has_tools {
                tool_buf.push_str(&rem);
                let (cleaned, calls, norms) =
                    parse_tool_calls_with_tools_ex(&tool_buf, &req.tools, normalize_tool_names_enabled());
                if !norms.is_empty() {
                    log_tool_name_normalizations(&req_id, &norms);
                    tool_norm_field = format_tool_name_normalizations_field(&norms);
                }
                if !cleaned.is_empty() {
                    let role_part = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                    let data = format!(
                        "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{{role_part}\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                        escape_json_str(&req_id),
                        escape_json_str(model_name),
                        escape_json_str(&cleaned),
                    );
                    let _ = write_chunk(&mut stream, &data);
                }
                if !calls.is_empty() {
                    let role_part = if !sent_role { "\"role\":\"assistant\"," } else { "" };
                    let tc_json = format_openai_tool_calls_delta_json(&calls);
                    let data = format!(
                        "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{{role_part}\"tool_calls\":{tc_json}}},\"finish_reason\":null}}]}}\n\n",
                        escape_json_str(&req_id),
                        escape_json_str(model_name),
                    );
                    let _ = write_chunk(&mut stream, &data);
                    finish_reason = "tool_calls";
                }
            } else if !rem.is_empty() && !stop_hit {
                let data = format!(
                    "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                    escape_json_str(&req_id),
                    escape_json_str(model_name),
                    escape_json_str(&rem)
                );
                let _ = write_chunk(&mut stream, &data);
            }
            let done_chunk = if req.include_usage {
                if let Ok(ref st) = res {
                    let tot_toks = st.prompt_tokens + st.generated_tokens;
                    format!(
                        "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{finish_reason}\"}}]{tool_norm_field}}}\n\ndata: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}}}\n\ndata: [DONE]\n\n",
                        escape_json_str(&req_id),
                        escape_json_str(model_name),
                        escape_json_str(&req_id),
                        escape_json_str(model_name),
                        st.prompt_tokens,
                        st.generated_tokens,
                        tot_toks,
                        st.prefix_cached_tokens,
                    )
                } else {
                    format!(
                        "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{finish_reason}\"}}]{tool_norm_field}}}\n\ndata: [DONE]\n\n",
                        escape_json_str(&req_id),
                        escape_json_str(model_name)
                    )
                }
            } else {
                format!(
                    "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{finish_reason}\"}}]{tool_norm_field}}}\n\ndata: [DONE]\n\n",
                    escape_json_str(&req_id),
                    escape_json_str(model_name)
                )
            };
            let _ = write_chunk(&mut stream, &done_chunk);
            let _ = stream.write_all(b"0\r\n\r\n");
            let _ = stream.flush();
            if let Ok(st) = res {
                print_stats("SSE", &st);
            }
        } else {
            let mut vis_full = String::new();
            let mut rea_full = String::new();
            let mut dec_vis = StreamDecoder::new();
            let mut dec_rea = StreamDecoder::new();
            let mut sampled_items: Vec<SampledToken> = Vec::new();
            let think_open_id = tok.token_to_id("<think>").unwrap_or(248068);
            let think_close_id = tok.token_to_id("</think>").unwrap_or(248069);
            let i2_think_open = tok.token_to_id("<|content_thinking|>");
            let i2_end_msg = tok.token_to_id("<|end_message|>");
            let i2_text_open = tok.token_to_id("<|content_text|>");
            let mut in_think = req.prompt_ids.last() == Some(&think_open_id)
                || (req.prompt_ids.len() >= 2
                    && req.prompt_ids[req.prompt_ids.len() - 2] == think_open_id
                    && tok.decode(&[*req.prompt_ids.last().unwrap()], false) == "\n");
            match engine.generate_sampled(&req.prompt_ids, &params, |st| {
                let tid = st.token_id;
                if want_logprobs {
                    sampled_items.push(st);
                }
                let is_ctrl_think = tid == think_open_id
                    || tid == think_close_id
                    || Some(tid) == i2_think_open
                    || (in_think && (Some(tid) == i2_end_msg || Some(tid) == i2_text_open));
                let is_rea = if tid == think_open_id || Some(tid) == i2_think_open {
                    in_think = true;
                    true
                } else if tid == think_close_id || (in_think && (Some(tid) == i2_end_msg || Some(tid) == i2_text_open)) {
                    in_think = false;
                    true
                } else {
                    in_think
                };
                if is_ctrl_think {
                    return true;
                }
                if is_rea {
                    rea_full.push_str(&dec_rea.push(tok, tid, true));
                } else {
                    vis_full.push_str(&dec_vis.push_preserving_tool_tags(tok, tid, true, req.has_tools));
                    if !req.stop_strings.is_empty() {
                        let (_, hit) = apply_stop_strings(&vis_full, &req.stop_strings);
                        if hit {
                            return false;
                        }
                    }
                }
                true
            }) {
                Ok(st) => {
                    rea_full.push_str(&dec_rea.flush());
                    vis_full.push_str(&dec_vis.flush());
                    print_stats("HTTP", &st);
                    let (mut visible, reasoning) = if rea_full.is_empty() && vis_full.contains("</think>") {
                        split_think_content(&vis_full)
                    } else {
                        let rea_opt = if rea_full.is_empty() { None } else { Some(rea_full) };
                        (vis_full, rea_opt)
                    };
                    let (trimmed, hit_stop) = apply_stop_strings(&visible, &req.stop_strings);
                    if hit_stop {
                        visible = trimmed;
                    }
                    let mut finish_reason = if st.generated_tokens >= req.max_new && !hit_stop {
                        "length"
                    } else {
                        "stop"
                    };
                    let mut tool_calls_field = String::new();
                    let mut tool_norm_field = String::new();
                    let content_json = if req.has_tools {
                        let (cleaned, calls, norms) = parse_tool_calls_with_tools_ex(
                            &visible,
                            &req.tools,
                            normalize_tool_names_enabled(),
                        );
                        if !norms.is_empty() {
                            log_tool_name_normalizations(&req_id, &norms);
                            tool_norm_field = format_tool_name_normalizations_field(&norms);
                        }
                        if !calls.is_empty() {
                            finish_reason = "tool_calls";
                            tool_calls_field = format!(",\"tool_calls\":{}", format_openai_tool_calls_json(&calls));
                            if cleaned.is_empty() {
                                "null".to_string()
                            } else {
                                escape_json_str(&cleaned)
                            }
                        } else {
                            escape_json_str(&visible)
                        }
                    } else {
                        escape_json_str(&visible)
                    };
                    let reason_field = if let Some(ref r) = reasoning {
                        format!(",\"reasoning_content\":{}", escape_json_str(r))
                    } else {
                        String::new()
                    };
                    let lp_field = if want_logprobs {
                        format_openai_logprobs(tok, &sampled_items)
                    } else {
                        String::new()
                    };
                    let total_toks = st.prompt_tokens + st.generated_tokens;
                    let hit_rate = if st.vram_hot_hits + st.vram_cold_misses > 0 {
                        st.vram_hot_hits as f64 / (st.vram_hot_hits + st.vram_cold_misses) as f64
                    } else {
                        1.0
                    };
                    let spec_alpha = if st.spec_drafted > 0 {
                        st.spec_accepted as f64 / st.spec_drafted as f64
                    } else {
                        0.0
                    };
                    let prof = engine.numeric_profile();
                    let prof_sha = prof.numeric_profile_sha256();
                    let bi = prof.is_batch_invariant();
                    let body = format!(
                        "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\
                         \"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{content_json}{reason_field}{tool_calls_field}}},\"finish_reason\":\"{finish_reason}\"{lp_field}}}],\
                         \"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}},\
                         \"cocoon_stats\":{{\"prefill_ms\":{:.2},\"decode_ms\":{:.2},\"decode_tok_s\":{:.2},\"pcie_mib\":{:.2},\"vram_lru_hit_rate\":{:.4},\"spec_acceptance_rate\":{:.4},\"batch_invariant\":{bi},\"numeric_profile_sha256\":{}}}{tool_norm_field}}}",
                        escape_json_str(&req_id),
                        escape_json_str(model_name),
                        st.prompt_tokens,
                        st.generated_tokens,
                        total_toks,
                        st.prefix_cached_tokens,
                        st.prefill_ms,
                        st.decode_ms,
                        st.decode_tok_s,
                        st.pcie_mib_total,
                        hit_rate,
                        spec_alpha,
                        escape_json_str(&prof_sha),
                    );
                    write_http_json(&mut stream, "200 OK", &body);
                }
                Err(e) => {
                    let body = format!("{{\"error\":{}}}", escape_json_str(&e.to_string()));
                    write_http_json(&mut stream, "500 Internal Server Error", &body);
                }
            }
        }
        return;
    }

    if method == "POST" && (path == "/v1/messages" || path == "/messages") {
        if content_len > MAX_HTTP_BODY_BYTES {
            let body = anthropic::format_anthropic_error_json(
                "invalid_request_error",
                "body exceeds 16 MiB limit",
            );
            write_http_json(&mut stream, "413 Payload Too Large", &body);
            return;
        }
        let body_buf = match body_res {
            Ok(b) => b,
            Err((st, _)) => {
                let body = anthropic::format_anthropic_error_json("invalid_request_error", "incomplete body");
                write_http_json(&mut stream, st, &body);
                return;
            }
        };
        let Ok(body_str) = std::str::from_utf8(&body_buf) else {
            let body = anthropic::format_anthropic_error_json("invalid_request_error", "invalid utf-8");
            write_http_json(&mut stream, "400 Bad Request", &body);
            return;
        };
        let Ok(json) = parse_json(body_str) else {
            let body = anthropic::format_anthropic_error_json("invalid_request_error", "invalid json");
            write_http_json(&mut stream, "400 Bad Request", &body);
            return;
        };
        let req = match anthropic::parse_anthropic_messages_request(
            &json,
            tok,
            default_cli.max_tokens,
            default_cli.temperature,
            default_cli.mode,
            engine.default_think_budget(),
            default_cli.thinking_answer_reserve,
        ) {
            Ok(r) => r,
            Err(msg) => {
                let body = anthropic::format_anthropic_error_json("invalid_request_error", msg);
                write_http_json(&mut stream, "400 Bad Request", &body);
                return;
            }
        };
        let params = GenParams {
            max_new_tokens: req.max_new,
            temperature: req.sample_spec.temperature,
            top_p: req.sample_spec.top_p,
            top_k: req.sample_spec.top_k,
            seed: req.sample_spec.seed,
            want_logprobs: false,
            top_logprobs: 0,
            mode: req.mode,
            spec_k: default_cli.spec_k,
            draft_top_k: default_cli.draft_top_k,
            cartridge: default_cli.cartridge,
            stop_token_ids: build_stop_ids(tok, engine.eos_token_id()),
            prefix_checkpoint_pos: system_prefix_checkpoint(tok, &req.plain_messages, &req.prompt_ids),
            think_budget: req.think_budget,
        };
        let msg_id = format!(
            "msg_cocoon_{}_{}",
            unix_secs(),
            NEXT_REQ_SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let think_open_id = tok.token_to_id("<think>").unwrap_or(248068);
        let think_close_id = tok.token_to_id("</think>").unwrap_or(248069);
        let i2_think_open = tok.token_to_id("<|content_thinking|>");
        let i2_end_msg = tok.token_to_id("<|end_message|>");
        let i2_text_open = tok.token_to_id("<|content_text|>");
        let mut in_think = req.prompt_ids.last() == Some(&think_open_id)
            || (req.prompt_ids.len() >= 2
                && req.prompt_ids[req.prompt_ids.len() - 2] == think_open_id
                && tok.decode(&[*req.prompt_ids.last().unwrap()], false) == "\n");

        if req.stream_sse {
            let hdr = sse_response_headers();
            if stream.write_all(hdr.as_bytes()).is_err() {
                return;
            }
            let Some(mut sse) = anthropic::AnthropicSseState::start(
                &mut stream,
                &msg_id,
                model_name,
                req.prompt_ids.len(),
                0,
            ) else {
                return;
            };
            let mut dec_vis = StreamDecoder::new();
            let mut dec_rea = StreamDecoder::new();
            let mut tool_buf = String::new();
            let mut in_tool = false;
            let mut vis_acc = String::new();
            let mut matched_stop: Option<String> = None;
            let res = engine.generate_sampled(&req.prompt_ids, &params, |st| {
                let tid = st.token_id;
                let is_ctrl_think = tid == think_open_id
                    || tid == think_close_id
                    || Some(tid) == i2_think_open
                    || (in_think && (Some(tid) == i2_end_msg || Some(tid) == i2_text_open));
                let is_rea = if tid == think_open_id || Some(tid) == i2_think_open {
                    in_think = true;
                    true
                } else if tid == think_close_id
                    || (in_think && (Some(tid) == i2_end_msg || Some(tid) == i2_text_open))
                {
                    in_think = false;
                    true
                } else {
                    in_think
                };
                if is_ctrl_think {
                    return true;
                }
                if is_rea {
                    let piece = dec_rea.push(tok, tid, true);
                    return sse.emit_thinking(&mut stream, &piece);
                }
                let piece = dec_vis.push_preserving_tool_tags(tok, tid, true, req.has_tools);
                if !req.stop_strings.is_empty() && !piece.is_empty() {
                    vis_acc.push_str(&piece);
                    let (_, hit) = anthropic::apply_anthropic_stop_sequences(&vis_acc, &req.stop_strings);
                    if let Some(seq) = hit {
                        matched_stop = Some(seq);
                        return false;
                    }
                }
                if req.has_tools {
                    tool_buf.push_str(&piece);
                    if !in_tool {
                        if let Some(pos) = tool_buf
                            .find("<tool_call>")
                            .or_else(|| tool_buf.find("<|content_invoke_tool_json|>"))
                        {
                            let before = tool_buf[..pos].to_string();
                            tool_buf = tool_buf[pos..].to_string();
                            in_tool = true;
                            return sse.emit_text(&mut stream, &before);
                        }
                        let keep = tail_prefix_len_for_tool_tag(&tool_buf);
                        let emit_len = tool_buf.len() - keep;
                        if emit_len > 0 {
                            let out_piece = tool_buf[..emit_len].to_string();
                            tool_buf.drain(..emit_len);
                            return sse.emit_text(&mut stream, &out_piece);
                        }
                    }
                    return true;
                }
                sse.emit_text(&mut stream, &piece)
            });
            if matched_stop.is_none() {
                let rem_rea = dec_rea.flush();
                let _ = sse.emit_thinking(&mut stream, &rem_rea);
            }
            let rem = dec_vis.flush();
            let mut has_calls = false;
            if req.has_tools {
                tool_buf.push_str(&rem);
                let (cleaned, calls, norms) = parse_tool_calls_with_tools_ex(
                    &tool_buf,
                    &req.tools,
                    normalize_tool_names_enabled(),
                );
                if !norms.is_empty() {
                    log_tool_name_normalizations(&msg_id, &norms);
                }
                if !cleaned.is_empty() {
                    let _ = sse.emit_text(&mut stream, &cleaned);
                }
                if !calls.is_empty() {
                    has_calls = true;
                    let _ = sse.emit_tool_calls(&mut stream, &calls);
                }
            } else if !rem.is_empty() && matched_stop.is_none() {
                let _ = sse.emit_text(&mut stream, &rem);
            }
            let (out_toks, hit_len) = match res {
                Ok(ref st) => {
                    print_stats("ANTHROPIC-SSE", st);
                    (st.generated_tokens, st.generated_tokens >= req.max_new)
                }
                Err(_) => (0, false),
            };
            let finish_raw = if hit_len && matched_stop.is_none() { "length" } else { "stop" };
            let stop_reason = anthropic::map_anthropic_stop_reason(
                finish_raw,
                matched_stop.is_some(),
                has_calls,
            );
            sse.finish(&mut stream, stop_reason, matched_stop.as_deref(), out_toks);
        } else {
            let mut vis_full = String::new();
            let mut rea_full = String::new();
            let mut dec_vis = StreamDecoder::new();
            let mut dec_rea = StreamDecoder::new();
            match engine.generate_sampled(&req.prompt_ids, &params, |st| {
                let tid = st.token_id;
                let is_ctrl_think = tid == think_open_id
                    || tid == think_close_id
                    || Some(tid) == i2_think_open
                    || (in_think && (Some(tid) == i2_end_msg || Some(tid) == i2_text_open));
                let is_rea = if tid == think_open_id || Some(tid) == i2_think_open {
                    in_think = true;
                    true
                } else if tid == think_close_id
                    || (in_think && (Some(tid) == i2_end_msg || Some(tid) == i2_text_open))
                {
                    in_think = false;
                    true
                } else {
                    in_think
                };
                if is_ctrl_think {
                    return true;
                }
                if is_rea {
                    rea_full.push_str(&dec_rea.push(tok, tid, true));
                } else {
                    vis_full.push_str(&dec_vis.push_preserving_tool_tags(tok, tid, true, req.has_tools));
                    if !req.stop_strings.is_empty() {
                        let (_, hit) = apply_stop_strings(&vis_full, &req.stop_strings);
                        if hit {
                            return false;
                        }
                    }
                }
                true
            }) {
                Ok(st) => {
                    rea_full.push_str(&dec_rea.flush());
                    vis_full.push_str(&dec_vis.flush());
                    print_stats("ANTHROPIC-HTTP", &st);
                    let (mut visible, reasoning) = if rea_full.is_empty() && vis_full.contains("</think>") {
                        split_think_content(&vis_full)
                    } else {
                        let rea_opt = if rea_full.is_empty() { None } else { Some(rea_full) };
                        (vis_full, rea_opt)
                    };
                    let (trimmed, matched_stop) =
                        anthropic::apply_anthropic_stop_sequences(&visible, &req.stop_strings);
                    visible = trimmed;
                    let mut tool_norm_field = String::new();
                    let (final_text, calls) = if req.has_tools {
                        let (txt, cs, norms) = parse_tool_calls_with_tools_ex(
                            &visible,
                            &req.tools,
                            normalize_tool_names_enabled(),
                        );
                        if !norms.is_empty() {
                            log_tool_name_normalizations(&msg_id, &norms);
                            tool_norm_field = format_tool_name_normalizations_field(&norms);
                        }
                        (txt, cs)
                    } else {
                        (visible, Vec::new())
                    };
                    let finish_raw = if st.generated_tokens >= req.max_new && matched_stop.is_none() {
                        "length"
                    } else {
                        "stop"
                    };
                    let stop_reason = anthropic::map_anthropic_stop_reason(
                        finish_raw,
                        matched_stop.is_some(),
                        !calls.is_empty(),
                    );
                    let body = anthropic::format_anthropic_message_json(
                        &msg_id,
                        model_name,
                        reasoning.as_deref(),
                        &final_text,
                        &calls,
                        stop_reason,
                        matched_stop.as_deref(),
                        st.prompt_tokens,
                        st.generated_tokens,
                        st.prefix_cached_tokens,
                        &tool_norm_field,
                    );
                    write_http_json(&mut stream, "200 OK", &body);
                }
                Err(e) => {
                    let body = anthropic::format_anthropic_error_json("api_error", &e.to_string());
                    write_http_json(&mut stream, "500 Internal Server Error", &body);
                }
            }
        }
        return;
    }

    write_http_json(&mut stream, "404 Not Found", "{\"error\":\"not found\"}");
}

fn run_eval_tok(tok: &BpeTokenizer, in_path: &Path, out_path: &Path) {
    let raw = std::fs::read_to_string(in_path).unwrap_or_else(|e| {
        eprintln!("[eval-tok] Failed reading {}: {e}", in_path.display());
        std::process::exit(1);
    });
    let mut out = std::io::BufWriter::new(std::fs::File::create(out_path).unwrap_or_else(|e| {
        eprintln!("[eval-tok] Failed creating {}: {e}", out_path.display());
        std::process::exit(1);
    }));
    let t0 = Instant::now();
    let mut n = 0usize;
    for (idx, line) in raw.trim_start_matches('\u{feff}').lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let jv = parse_json(t).unwrap_or_else(|e| {
            eprintln!("[eval-tok] JSON parse error line {}: {e}", idx + 1);
            std::process::exit(1);
        });
        let id = jv
            .get("id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("p{idx}"));
        let text = if let Some(s) = jv.get("text").and_then(|v| v.as_str()) {
            s.to_string()
        } else if let Some(arr) = jv.get("messages").and_then(|v| v.as_arr()) {
            let mut msgs = Vec::with_capacity(arr.len());
            for m in arr {
                let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
                let content = m.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
                msgs.push(ChatMessage { role, content });
            }
            tok.format_chat_prompt(&msgs, true)
        } else {
            String::new()
        };
        let ids = tok.encode(&text);
        let decoded = tok.decode(&ids, false);
        let mut ids_s = String::from("[");
        for (k, &tid) in ids.iter().enumerate() {
            if k > 0 {
                ids_s.push(',');
            }
            ids_s.push_str(&tid.to_string());
        }
        ids_s.push(']');
        writeln!(
            out,
            "{{\"id\":{},\"token_ids\":{},\"decoded\":{}}}",
            escape_json_str(&id),
            ids_s,
            escape_json_str(&decoded)
        )
        .unwrap();
        n += 1;
    }
    out.flush().unwrap();
    println!(
        "[eval-tok] Encoded {n} prompts -> {} in {:.2}s",
        out_path.display(),
        t0.elapsed().as_secs_f64()
    );
}

fn sample_f3_positions(length: usize, n_pos: usize, min_pos: usize) -> Vec<usize> {
    let hi = length.saturating_sub(1);
    let lo = min_pos.min(hi);
    let mut seen = std::collections::HashSet::with_capacity(n_pos);
    let mut out = Vec::with_capacity(n_pos);
    let denom = n_pos.saturating_sub(1).max(1) as f64;
    for i in 0..n_pos {
        let mut p = (lo as f64 + ((hi - lo) as f64) * (i as f64) / denom).round_ties_even() as usize;
        while seen.contains(&p) && p < hi {
            p += 1;
        }
        seen.insert(p);
        out.push(p);
    }
    out
}

fn top_k_log_softmax(logits: &[f32], k: usize) -> Vec<(u32, f64)> {
    let mut max_l = f64::NEG_INFINITY;
    for &v in logits {
        let vf = v as f64;
        if vf > max_l {
            max_l = vf;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        sum_exp += ((v as f64) - max_l).exp();
    }
    let lse = max_l + sum_exp.ln();
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (vid, &v) in logits.iter().enumerate() {
        if top.len() < k || v > top[k - 1].1 {
            let pos = top
                .iter()
                .position(|&(oid, ov)| v > ov || (v == ov && (vid as u32) < oid))
                .unwrap_or(top.len());
            if pos < k {
                top.insert(pos, (vid as u32, v));
                if top.len() > k {
                    top.pop();
                }
            }
        }
    }
    top.into_iter().map(|(tid, v)| (tid, (v as f64) - lse)).collect()
}

fn format_v3_provenance_fields(engine: &ActiveEngine) -> String {
    let prof = engine.numeric_profile();
    let prof_sha = prof.numeric_profile_sha256();
    let prof_json = prof.canonical_json();
    let bin_sha = hash_current_binary();
    let env_map = collect_all_cocoon_env();
    let mut env_json = String::from("{");
    for (ei, (ek, ev)) in env_map.iter().enumerate() {
        if ei > 0 {
            env_json.push(',');
        }
        env_json.push_str(&escape_json_str(ek));
        env_json.push(':');
        env_json.push_str(&escape_json_str(ev));
    }
    env_json.push('}');
    let mut cmd_json = String::from("[");
    for (ci, ca) in env::args().enumerate() {
        if ci > 0 {
            cmd_json.push(',');
        }
        cmd_json.push_str(&escape_json_str(&ca));
    }
    cmd_json.push(']');
    format!(
        "\"engine_build_id\":{},\"git_commit\":{},\"dirty\":{},\"binary_sha256\":{},\"numeric_profile_sha256\":{},\"batch_invariant\":{},\"numeric_profile\":{prof_json},\"cocoon_env\":{env_json},\"command_line\":{cmd_json}",
        escape_json_str(ENGINE_BUILD_ID),
        escape_json_str(ENGINE_GIT_COMMIT),
        ENGINE_GIT_DIRTY,
        escape_json_str(&bin_sha),
        escape_json_str(&prof_sha),
        prof.is_batch_invariant(),
    )
}

fn run_eval_f3_json(engine: &mut ActiveEngine, in_path: &Path, out_path: &Path) {
    let raw_bytes = std::fs::read(in_path).unwrap_or_else(|e| {
        eprintln!("[eval-f3] Failed reading {}: {e}", in_path.display());
        std::process::exit(1);
    });
    let in_sha = sha256_hex(&raw_bytes);
    let raw = String::from_utf8(raw_bytes).unwrap_or_else(|e| {
        eprintln!("[eval-f3] Invalid UTF-8 in {}: {e}", in_path.display());
        std::process::exit(1);
    });
    let t0 = Instant::now();
    let mut recs_json = String::from("[");
    let mut n_docs = 0usize;
    let mut n_positions_total = 0usize;
    let mut bucket_val = 0usize;
    let mut distinct_top1: std::collections::HashSet<u32> = std::collections::HashSet::new();

    for (idx, line) in raw.trim_start_matches('\u{feff}').lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let jv = parse_json(t).unwrap_or_else(|e| {
            eprintln!("[eval-f3] JSON parse error line {}: {e}", idx + 1);
            std::process::exit(1);
        });
        let doc_id = jv
            .get("id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("doc_{idx}"));
        let ids: Vec<u32> = jv
            .get("token_ids")
            .and_then(|v| v.as_arr())
            .unwrap_or_else(|| {
                eprintln!("[eval-f3] Missing token_ids on line {}", idx + 1);
                std::process::exit(1);
            })
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as u32)
            .collect();
        if bucket_val == 0 {
            bucket_val = jv
                .get("bucket")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(ids.len());
        }
        let req_pos: Vec<usize> = match jv.get("positions").and_then(|v| v.as_arr()) {
            Some(a) if !a.is_empty() => a.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect(),
            _ => sample_f3_positions(ids.len(), 256, 2560),
        };
        let rows = engine.eval_all_position_logits(&ids, &req_pos).unwrap_or_else(|e| {
            eprintln!("[eval-f3] Engine error on doc {doc_id} (len={}): {e}", ids.len());
            std::process::exit(1);
        });
        if n_docs > 0 {
            recs_json.push(',');
        }
        let mut pos_s = String::from("[");
        let mut top1_s = String::from("[");
        let mut topk_s = String::from("[");
        for (ri, (gpos, logits)) in rows.into_iter().enumerate() {
            let top10 = top_k_log_softmax(&logits, 10);
            let t1 = top10[0].0;
            distinct_top1.insert(t1);
            if ri > 0 {
                pos_s.push(',');
                top1_s.push(',');
                topk_s.push(',');
            }
            pos_s.push_str(&gpos.to_string());
            top1_s.push_str(&t1.to_string());
            topk_s.push('[');
            for (ki, (tid, lp)) in top10.iter().enumerate() {
                if ki > 0 {
                    topk_s.push(',');
                }
                topk_s.push_str(&format!("[{tid},{lp:.6}]"));
            }
            topk_s.push(']');
            n_positions_total += 1;
        }
        pos_s.push(']');
        top1_s.push(']');
        topk_s.push(']');
        recs_json.push_str(&format!(
            "{{\"doc_id\":{},\"n_tokens\":{},\"positions\":{pos_s},\"top1_ids\":{top1_s},\"topk_logprobs\":{topk_s}}}",
            escape_json_str(&doc_id),
            ids.len(),
        ));
        n_docs += 1;
        if n_docs % 5 == 0 {
            eprintln!(
                "[eval-f3] bucket={bucket_val}: {n_docs} docs ({:.1}s, distinct_top1={})",
                t0.elapsed().as_secs_f64(),
                distinct_top1.len(),
            );
        }
    }
    recs_json.push(']');
    let elapsed_s = t0.elapsed().as_secs_f64();
    let prov = format_v3_provenance_fields(engine);
    let out_json = format!(
        "{{\"schema\":\"cocoon-f3-eval/3\",{prov},\"bucket\":{bucket_val},\"input_path\":{},\"input_sha256\":{},\"n_docs\":{n_docs},\"n_positions_total\":{n_positions_total},\"distinct_top1_count\":{},\"elapsed_s\":{elapsed_s:.2},\"records\":{recs_json}}}\n",
        escape_json_str(&in_path.display().to_string()),
        escape_json_str(&in_sha),
        distinct_top1.len(),
    );
    std::fs::write(out_path, out_json).unwrap_or_else(|e| {
        eprintln!("[eval-f3] Failed writing {}: {e}", out_path.display());
        std::process::exit(1);
    });
    println!(
        "[eval-f3] bucket={bucket_val} docs={n_docs} pos={n_positions_total} distinct_top1={} -> {} in {elapsed_s:.2}s",
        distinct_top1.len(),
        out_path.display(),
    );
}

fn run_eval_generate(
    engine: &mut ActiveEngine,
    tok: &BpeTokenizer,
    in_path: &Path,
    out_path: &Path,
    max_tokens: usize,
    temperature: f32,
) {
    let raw_bytes = std::fs::read(in_path).unwrap_or_else(|e| {
        eprintln!("[eval-gen] Failed reading {}: {e}", in_path.display());
        std::process::exit(1);
    });
    let in_sha = sha256_hex(&raw_bytes);
    let raw = String::from_utf8(raw_bytes).unwrap_or_else(|e| {
        eprintln!("[eval-gen] Invalid UTF-8 in {}: {e}", in_path.display());
        std::process::exit(1);
    });
    let stop_ids = build_stop_ids(tok, engine.eos_token_id());
    let params = GenParams {
        max_new_tokens: max_tokens,
        temperature,
        top_p: if temperature > 0.0 { 0.95 } else { 1.0 },
        top_k: if temperature > 0.0 { 20 } else { 0 },
        seed: 42,
        stop_token_ids: stop_ids,
        ..GenParams::default()
    };
    let t0 = Instant::now();
    let mut recs_json = String::from("[");
    let mut n_items = 0usize;
    let mut correct_count = 0usize;
    let mut sum_prefill_ms = 0.0f64;
    let mut sum_decode_tok_s = 0.0f64;
    let mut tot_gen_toks = 0u64;
    let mut tot_decode_ms = 0.0f64;
    let mut tot_spec_acc = 0u64;
    let mut tot_spec_drf = 0u64;
    let mut tot_spec_steps = 0u64;
    let mut tot_pos_drf = [0u64; 3];
    let mut tot_pos_acc = [0u64; 3];

    for (idx, line) in raw.trim_start_matches('\u{feff}').lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let jv = parse_json(t).unwrap_or_else(|e| {
            eprintln!("[eval-gen] JSON parse error line {}: {e}", idx + 1);
            std::process::exit(1);
        });
        let item_id = jv
            .get("id")
            .and_then(|v| v.as_u64())
            .map(|n| n.to_string())
            .or_else(|| jv.get("id").and_then(|v| v.as_str()).map(escape_json_str))
            .unwrap_or_else(|| idx.to_string());
        let stratum = jv.get("stratum").and_then(|v| v.as_u64()).unwrap_or(0);
        let depth_frac = jv.get("depth_frac").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let expected_code = jv
            .get("expected_code")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let ids: Vec<u32> = jv
            .get("token_ids")
            .and_then(|v| v.as_arr())
            .unwrap_or_else(|| {
                eprintln!("[eval-gen] Missing token_ids on line {}", idx + 1);
                std::process::exit(1);
            })
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as u32)
            .collect();

        engine.reset_state().unwrap_or_else(|e| {
            eprintln!("[eval-gen] reset_state error on item #{idx}: {e}");
            std::process::exit(1);
        });
        let mut gen_ids: Vec<u32> = Vec::with_capacity(max_tokens);
        let st = engine
            .generate_sampled(&ids, &params, |s| {
                gen_ids.push(s.token_id);
                true
            })
            .unwrap_or_else(|e| {
                eprintln!("[eval-gen] Engine error on item #{idx} (len={}): {e}", ids.len());
                std::process::exit(1);
            });
        let out_text = tok.decode(&gen_ids, false);
        let ok = !expected_code.is_empty() && out_text.contains(&expected_code);
        if ok {
            correct_count += 1;
        }
        sum_prefill_ms += st.prefill_ms;
        sum_decode_tok_s += st.decode_tok_s;
        tot_gen_toks += st.generated_tokens as u64;
        tot_decode_ms += st.decode_ms;
        tot_spec_acc += st.spec_accepted;
        tot_spec_drf += st.spec_drafted;
        tot_spec_steps += st.spec_steps;
        for pi in 0..3 {
            tot_pos_drf[pi] += st.spec_pos_drafted[pi];
            tot_pos_acc[pi] += st.spec_pos_accepted[pi];
        }

        if n_items > 0 {
            recs_json.push(',');
        }
        recs_json.push_str(&format!(
            "{{\"id\":{item_id},\"stratum\":{stratum},\"depth_frac\":{depth_frac:.4},\"n_tokens\":{},\"expected_code\":{},\"output_text\":{},\"correct\":{ok},\"generated_tokens\":{},\"prefill_ms\":{:.2},\"decode_ms\":{:.2},\"decode_tok_s\":{:.2}}}",
            ids.len(),
            escape_json_str(&expected_code),
            escape_json_str(&out_text),
            st.generated_tokens,
            st.prefill_ms,
            st.decode_ms,
            st.decode_tok_s,
        ));
        n_items += 1;
        if n_items % 10 == 0 || ids.len() >= 500_000 {
            eprintln!(
                "[eval-gen] {n_items} items: {correct_count}/{n_items} ({:.2}%) last_len={} prefill={:.1}ms dec={:.1}tok/s ({:.1}s)",
                100.0 * (correct_count as f64) / (n_items as f64),
                ids.len(),
                st.prefill_ms,
                st.decode_tok_s,
                t0.elapsed().as_secs_f64(),
            );
        }
    }
    recs_json.push(']');
    let elapsed_s = t0.elapsed().as_secs_f64();
    let acc_pct = 100.0 * (correct_count as f64) / (n_items.max(1) as f64);
    let mean_prefill_ms = sum_prefill_ms / (n_items.max(1) as f64);
    let mean_decode_tok_s = sum_decode_tok_s / (n_items.max(1) as f64);
    let agg_decode_tok_s = if tot_decode_ms > 0.0 { (tot_gen_toks as f64) * 1000.0 / tot_decode_ms } else { 0.0 };
    let mean_acc_len = if tot_spec_steps > 0 { (tot_spec_steps + tot_spec_acc) as f64 / tot_spec_steps as f64 } else { 1.0 };
    let p_acc: [f64; 3] = [
        if tot_pos_drf[0] > 0 { tot_pos_acc[0] as f64 / tot_pos_drf[0] as f64 } else { 0.0 },
        if tot_pos_drf[1] > 0 { tot_pos_acc[1] as f64 / tot_pos_drf[1] as f64 } else { 0.0 },
        if tot_pos_drf[2] > 0 { tot_pos_acc[2] as f64 / tot_pos_drf[2] as f64 } else { 0.0 },
    ];
    let prov = format_v3_provenance_fields(engine);
    let out_json = format!(
        "{{\"schema\":\"cocoon-f4-needle-eval/3\",{prov},\"input_path\":{},\"input_sha256\":{},\"max_tokens\":{max_tokens},\"temperature\":{temperature},\"n_items\":{n_items},\"correct\":{correct_count},\"accuracy_pct\":{acc_pct:.3},\"mean_prefill_ms\":{mean_prefill_ms:.2},\"mean_decode_tok_s\":{mean_decode_tok_s:.2},\"agg_decode_tok_s\":{agg_decode_tok_s:.2},\"spec_steps\":{tot_spec_steps},\"spec_drafted\":{tot_spec_drf},\"spec_accepted\":{tot_spec_acc},\"mean_acceptance_len\":{mean_acc_len:.4},\"per_pos_acceptance\":[{:.4},{:.4},{:.4}],\"elapsed_s\":{elapsed_s:.2},\"records\":{recs_json}}}\n",
        escape_json_str(&in_path.display().to_string()),
        escape_json_str(&in_sha),
        p_acc[0],
        p_acc[1],
        p_acc[2],
    );
    std::fs::write(out_path, out_json).unwrap_or_else(|e| {
        eprintln!("[eval-gen] Failed writing {}: {e}", out_path.display());
        std::process::exit(1);
    });
    println!(
        "[eval-gen] {correct_count}/{n_items} ({acc_pct:.2}%) mean_prefill={mean_prefill_ms:.1}ms agg_dec={agg_decode_tok_s:.1}tok/s mean_acc_len={mean_acc_len:.3} pos=({:.3},{:.3},{:.3}) -> {} in {elapsed_s:.2}s",
        p_acc[0],
        p_acc[1],
        p_acc[2],
        out_path.display(),
    );
}

fn run_eval_layer_tf_tcp(engine: &mut ActiveEngine, addr: &str) {
    let listener = std::net::TcpListener::bind(addr).unwrap_or_else(|e| {
        eprintln!("[eval-layer-tf] Failed binding {addr}: {e}");
        std::process::exit(1);
    });
    println!("[eval-layer-tf] READY listening on {addr}");
    let _ = std::io::stdout().flush();

    let (mut stream, peer) = listener.accept().unwrap_or_else(|e| {
        eprintln!("[eval-layer-tf] Accept failed: {e}");
        std::process::exit(1);
    });
    let _ = stream.set_nodelay(true);
    eprintln!("[eval-layer-tf] Connected client {peer}");

    let mut served = 0usize;
    let mut hdr = [0u8; 16];
    let mut raw_buf: Vec<u8> = Vec::new();
    let mut h_in_f32: Vec<f32> = Vec::new();
    let mut ple_toks: Vec<u32> = Vec::new();

    loop {
        if let Err(e) = stream.read_exact(&mut hdr) {
            eprintln!("[eval-layer-tf] Client closed after {served} calls ({e})");
            break;
        }
        let magic = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
        if magic == 0 {
            eprintln!("[eval-layer-tf] Clean shutdown requested after {served} calls");
            break;
        }
        if magic != 0x4631_5446 {
            eprintln!("[eval-layer-tf] Bad frame magic {magic:#010x}");
            std::process::exit(1);
        }
        let layer_idx = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
        let seq_len = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        let has_ple = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) != 0;

        let ple_opt = if has_ple {
            raw_buf.resize(seq_len * 4, 0u8);
            stream.read_exact(&mut raw_buf).unwrap();
            ple_toks.clear();
            ple_toks.reserve(seq_len);
            for ch in raw_buf.chunks_exact(4) {
                ple_toks.push(u32::from_le_bytes(ch.try_into().unwrap()));
            }
            Some(ple_toks.as_slice())
        } else {
            None
        };

        let n_f32 = seq_len * 8192;
        raw_buf.resize(n_f32 * 4, 0u8);
        stream.read_exact(&mut raw_buf).unwrap();
        h_in_f32.clear();
        h_in_f32.reserve(n_f32);
        for ch in raw_buf.chunks_exact(4) {
            h_in_f32.push(f32::from_le_bytes(ch.try_into().unwrap()));
        }

        match engine.eval_teacher_forced_single_layer(layer_idx, &h_in_f32, seq_len, ple_opt) {
            Ok((h_out, moe_eids, qsa_blocks)) => {
                let mut rhdr = [0u8; 16];
                rhdr[0..4].copy_from_slice(&1u32.to_le_bytes());
                rhdr[4..8].copy_from_slice(&(h_out.len() as u32).to_le_bytes());
                rhdr[8..12].copy_from_slice(&(moe_eids.len() as u32).to_le_bytes());
                rhdr[12..16].copy_from_slice(&(qsa_blocks.len() as u32).to_le_bytes());
                stream.write_all(&rhdr).unwrap();
                // SAFETY: Contiguous slices of primitive little-endian f32/u32 reinterpreted as bytes on x86_64/aarch64 LE.
                let hb = unsafe { std::slice::from_raw_parts(h_out.as_ptr() as *const u8, h_out.len() * 4) };
                let mb = unsafe { std::slice::from_raw_parts(moe_eids.as_ptr() as *const u8, moe_eids.len() * 4) };
                let qb = unsafe { std::slice::from_raw_parts(qsa_blocks.as_ptr() as *const u8, qsa_blocks.len() * 4) };
                stream.write_all(hb).unwrap();
                stream.write_all(mb).unwrap();
                if !qb.is_empty() {
                    stream.write_all(qb).unwrap();
                }
                stream.flush().unwrap();
                served += 1;
            }
            Err(e) => {
                eprintln!("[eval-layer-tf] Error on layer={layer_idx} seq={seq_len}: {e}");
                let rhdr = [0u8; 16];
                let _ = stream.write_all(&rhdr);
                let _ = stream.flush();
                std::process::exit(1);
            }
        }
    }
}

fn run_eval_logits(
    engine: &mut ActiveEngine,
    in_path: &Path,
    out_path: &Path,
    dump_layers_dir: Option<&Path>,
    all_positions: bool,
    decode_steps: bool,
) {
    if all_positions && out_path.extension().and_then(|e| e.to_str()) == Some("json") {
        run_eval_f3_json(engine, in_path, out_path);
        return;
    }
    let raw = std::fs::read_to_string(in_path).unwrap_or_else(|e| {
        eprintln!("[eval-logits] Failed reading {}: {e}", in_path.display());
        std::process::exit(1);
    });
    if let Some(dir) = dump_layers_dir {
        std::fs::create_dir_all(dir).unwrap_or_else(|e| {
            eprintln!("[eval-logits] Failed creating layer dump dir {}: {e}", dir.display());
            std::process::exit(1);
        });
    }
    let mut bin_out = std::io::BufWriter::new(std::fs::File::create(out_path).unwrap_or_else(|e| {
        eprintln!("[eval-logits] Failed creating {}: {e}", out_path.display());
        std::process::exit(1);
    }));
    let t0 = Instant::now();
    let mut vocab_size = 0usize;
    let mut top1_ids: Vec<u32> = Vec::new();
    let mut top1_logits: Vec<f32> = Vec::new();
    let mut emitted_positions: Vec<usize> = Vec::new();
    let mut n = 0usize;
    for (idx, line) in raw.trim_start_matches('\u{feff}').lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let jv = parse_json(t).unwrap_or_else(|e| {
            eprintln!("[eval-logits] JSON parse error line {}: {e}", idx + 1);
            std::process::exit(1);
        });
        let ids: Vec<u32> = jv
            .get("token_ids")
            .and_then(|v| v.as_arr())
            .unwrap_or_else(|| {
                eprintln!("[eval-logits] Missing token_ids on line {}", idx + 1);
                std::process::exit(1);
            })
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as u32)
            .collect();

        if decode_steps {
            let teacher: Vec<u32> = jv
                .get("teacher_tokens")
                .and_then(|v| v.as_arr())
                .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(0) as u32).collect())
                .unwrap_or_default();
            let steps = engine.eval_decode_path_logits(&ids, &teacher).unwrap_or_else(|e| {
                eprintln!("[eval-logits] Decode-path error on item #{idx}: {e}");
                std::process::exit(1);
            });
            for (si, logits) in steps.into_iter().enumerate() {
                if vocab_size == 0 {
                    vocab_size = logits.len();
                }
                let mut best_id = 0u32;
                let mut best_val = f32::NEG_INFINITY;
                for (vid, &val) in logits.iter().enumerate() {
                    if val > best_val {
                        best_val = val;
                        best_id = vid as u32;
                    }
                }
                top1_ids.push(best_id);
                top1_logits.push(best_val);
                emitted_positions.push(ids.len() - 1 + si);
                let byte_slice = unsafe {
                    std::slice::from_raw_parts(logits.as_ptr() as *const u8, logits.len() * 4)
                };
                bin_out.write_all(byte_slice).unwrap();
                n += 1;
            }
            continue;
        }

        if all_positions {
            let req_pos: Vec<usize> = jv
                .get("positions")
                .and_then(|v| v.as_arr())
                .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect())
                .unwrap_or_default();
            let rows = engine.eval_all_position_logits(&ids, &req_pos).unwrap_or_else(|e| {
                eprintln!("[eval-logits] All-position error on item #{idx}: {e}");
                std::process::exit(1);
            });
            for (gpos, logits) in rows {
                if vocab_size == 0 {
                    vocab_size = logits.len();
                }
                let mut best_id = 0u32;
                let mut best_val = f32::NEG_INFINITY;
                for (vid, &val) in logits.iter().enumerate() {
                    if val > best_val {
                        best_val = val;
                        best_id = vid as u32;
                    }
                }
                top1_ids.push(best_id);
                top1_logits.push(best_val);
                emitted_positions.push(gpos);
                let byte_slice = unsafe {
                    std::slice::from_raw_parts(logits.as_ptr() as *const u8, logits.len() * 4)
                };
                bin_out.write_all(byte_slice).unwrap();
                n += 1;
            }
            continue;
        }

        let logits = if let Some(dir) = dump_layers_dir {
            let (lg, dumps) = engine.eval_next_token_logits_with_layer_dump(&ids).unwrap_or_else(|e| {
                eprintln!("[eval-logits] Layer dump error on prompt #{idx} (len={}): {e}", ids.len());
                std::process::exit(1);
            });
            let pdir = dir.join(format!("p{idx}"));
            std::fs::create_dir_all(&pdir).unwrap();
            let mut manifest = String::from("{");
            for (di, (name, vec)) in dumps.iter().enumerate() {
                if di > 0 {
                    manifest.push(',');
                }
                let fpath = pdir.join(format!("{name}.f32"));
                let bytes = unsafe {
                    std::slice::from_raw_parts(vec.as_ptr() as *const u8, vec.len() * 4)
                };
                std::fs::write(&fpath, bytes).unwrap();
                manifest.push_str(&format!("\"{name}\":{}", vec.len()));
            }
            manifest.push_str("}\n");
            std::fs::write(pdir.join("manifest.json"), manifest).unwrap();
            lg
        } else {
            engine.eval_next_token_logits(&ids).unwrap_or_else(|e| {
                eprintln!("[eval-logits] Engine error on prompt #{idx} (len={}): {e}", ids.len());
                std::process::exit(1);
            })
        };
        if vocab_size == 0 {
            vocab_size = logits.len();
        }
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (vid, &val) in logits.iter().enumerate() {
            if val > best_val {
                best_val = val;
                best_id = vid as u32;
            }
        }
        top1_ids.push(best_id);
        top1_logits.push(best_val);
        let byte_slice = unsafe {
            std::slice::from_raw_parts(logits.as_ptr() as *const u8, logits.len() * 4)
        };
        bin_out.write_all(byte_slice).unwrap();
        n += 1;
        if n % 50 == 0 {
            eprintln!("[eval-logits] progress: {n} prompts ({:.1}s)", t0.elapsed().as_secs_f64());
        }
    }
    let _ = &emitted_positions;
    bin_out.flush().unwrap();
    let elapsed_s = t0.elapsed().as_secs_f64();
    let meta_path = PathBuf::from(format!("{}.meta.json", out_path.display()));
    let mut ids_s = String::from("[");
    let mut vals_s = String::from("[");
    for i in 0..top1_ids.len() {
        if i > 0 {
            ids_s.push(',');
            vals_s.push(',');
        }
        ids_s.push_str(&top1_ids[i].to_string());
        vals_s.push_str(&format!("{:.6}", top1_logits[i]));
    }
    ids_s.push(']');
    vals_s.push(']');
    let prof = engine.numeric_profile();
    let prof_sha = prof.numeric_profile_sha256();
    let prof_json = prof.canonical_json();
    let bin_sha = hash_current_binary();
    let env_map = collect_all_cocoon_env();
    let mut env_json = String::from("{");
    for (ei, (ek, ev)) in env_map.iter().enumerate() {
        if ei > 0 {
            env_json.push(',');
        }
        env_json.push_str(&escape_json_str(ek));
        env_json.push(':');
        env_json.push_str(&escape_json_str(ev));
    }
    env_json.push('}');
    let mut cmd_json = String::from("[");
    for (ci, ca) in env::args().enumerate() {
        if ci > 0 {
            cmd_json.push(',');
        }
        cmd_json.push_str(&escape_json_str(&ca));
    }
    cmd_json.push(']');
    let meta = format!(
        "{{\"n_prompts\":{n},\"vocab_size\":{vocab_size},\"elapsed_s\":{elapsed_s:.3},\"binary_sha256\":{},\"numeric_profile_sha256\":{},\"batch_invariant\":{},\"numeric_profile\":{prof_json},\"cocoon_env\":{env_json},\"command_line\":{cmd_json},\"top1_ids\":{ids_s},\"top1_logits\":{vals_s}}}\n",
        escape_json_str(&bin_sha),
        escape_json_str(&prof_sha),
        prof.is_batch_invariant(),
    );
    std::fs::write(&meta_path, meta).unwrap();
    println!(
        "[eval-logits] Evaluated {n} prompts (V={vocab_size}) -> {} in {elapsed_s:.2}s ({:.1} prompts/s)",
        out_path.display(),
        (n as f64) / elapsed_s.max(1e-6)
    );
}

fn run_eval_trajectory(engine: &mut ActiveEngine, in_path: &Path, out_path: &Path, wave_batch: usize) {
    let raw_bytes = std::fs::read(in_path).unwrap_or_else(|e| {
        eprintln!("[eval-trajectory] Failed reading {}: {e}", in_path.display());
        std::process::exit(1);
    });
    let in_sha = sha256_hex(&raw_bytes);
    let raw = String::from_utf8(raw_bytes).unwrap_or_else(|e| {
        eprintln!("[eval-trajectory] Invalid UTF-8 in {}: {e}", in_path.display());
        std::process::exit(1);
    });
    let mut ids_list: Vec<String> = Vec::new();
    let mut suites_list: Vec<String> = Vec::new();
    let mut prompts: Vec<Vec<u32>> = Vec::new();
    let mut teachers: Vec<Vec<u32>> = Vec::new();
    let mut stride = 256usize;
    let mut probe_ids: Vec<u32> = vec![248069, 248046, 248044];

    for (idx, line) in raw.trim_start_matches('\u{feff}').lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let jv = parse_json(t).unwrap_or_else(|e| {
            eprintln!("[eval-trajectory] JSON parse error line {}: {e}", idx + 1);
            std::process::exit(1);
        });
        let id = jv
            .get("id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("traj_{idx}"));
        let suite = jv
            .get("suite")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| "unknown".into());
        let p_ids: Vec<u32> = jv
            .get("token_ids")
            .and_then(|v| v.as_arr())
            .unwrap_or_else(|| {
                eprintln!("[eval-trajectory] Missing token_ids on line {}", idx + 1);
                std::process::exit(1);
            })
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as u32)
            .collect();
        let t_ids: Vec<u32> = jv
            .get("teacher_tokens")
            .and_then(|v| v.as_arr())
            .unwrap_or_else(|| {
                eprintln!("[eval-trajectory] Missing teacher_tokens on line {}", idx + 1);
                std::process::exit(1);
            })
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as u32)
            .collect();
        if let Some(s) = jv.get("stride").and_then(|v| v.as_u64()) {
            stride = (s as usize).max(1);
        }
        if let Some(pa) = jv.get("probe_ids").and_then(|v| v.as_arr()) {
            if !pa.is_empty() {
                probe_ids = pa.iter().map(|v| v.as_u64().unwrap_or(0) as u32).collect();
            }
        }
        ids_list.push(id);
        suites_list.push(suite);
        prompts.push(p_ids);
        teachers.push(t_ids);
    }

    let t0 = Instant::now();
    let pairs: Vec<(&[u32], &[u32])> = prompts
        .iter()
        .zip(teachers.iter())
        .map(|(p, t)| (p.as_slice(), t.as_slice()))
        .collect();
    let all_probes = engine
        .eval_decode_trajectory_batch(&pairs, stride, &probe_ids, wave_batch)
        .unwrap_or_else(|e| {
            eprintln!("[eval-trajectory] Engine error: {e}");
            std::process::exit(1);
        });
    let elapsed_s = t0.elapsed().as_secs_f64();

    let prof = engine.numeric_profile();
    let prof_sha = prof.numeric_profile_sha256();
    let prof_json = prof.canonical_json();
    let bin_sha = hash_current_binary();
    let env_map = collect_all_cocoon_env();
    let mut env_json = String::from("{");
    for (ei, (ek, ev)) in env_map.iter().enumerate() {
        if ei > 0 {
            env_json.push(',');
        }
        env_json.push_str(&escape_json_str(ek));
        env_json.push(':');
        env_json.push_str(&escape_json_str(ev));
    }
    env_json.push('}');

    let mut items_json = String::from("[");
    for (ii, probes) in all_probes.iter().enumerate() {
        if ii > 0 {
            items_json.push(',');
        }
        let mut pts_json = String::from("[");
        for (pi, pt) in probes.iter().enumerate() {
            if pi > 0 {
                pts_json.push(',');
            }
            let mut t20 = String::from("[");
            for (ki, &(tid, lp)) in pt.top20.iter().enumerate() {
                if ki > 0 {
                    t20.push(',');
                }
                t20.push_str(&format!("[{tid},{lp:.6}]"));
            }
            t20.push(']');
            let mut pr = String::from("{");
            for (ki, &(pid, lp)) in pt.probe_logprobs.iter().enumerate() {
                if ki > 0 {
                    pr.push(',');
                }
                let prob = if lp.is_finite() { (lp as f64).exp() } else { 0.0 };
                let lp_s = if lp.is_finite() { format!("{lp:.6}") } else { "-999.0".into() };
                pr.push_str(&format!("\"{pid}\":{{\"logprob\":{lp_s},\"prob\":{prob:.10e}}}"));
            }
            pr.push('}');
            pts_json.push_str(&format!(
                "{{\"step\":{},\"top1_id\":{},\"top20\":{t20},\"probe\":{pr}}}",
                pt.step, pt.top1_id
            ));
        }
        pts_json.push(']');
        items_json.push_str(&format!(
            "{{\"id\":{},\"suite\":{},\"n_prompt\":{},\"n_teacher\":{},\"probes\":{pts_json}}}",
            escape_json_str(&ids_list[ii]),
            escape_json_str(&suites_list[ii]),
            prompts[ii].len(),
            teachers[ii].len(),
        ));
    }
    items_json.push(']');

    let out_json = format!(
        "{{\"input_sha256\":{},\"n_trajectories\":{},\"stride\":{stride},\"wave_batch\":{wave_batch},\"elapsed_s\":{elapsed_s:.3},\"git_commit\":{},\"binary_sha256\":{},\"numeric_profile_sha256\":{},\"batch_invariant\":{},\"numeric_profile\":{prof_json},\"cocoon_env\":{env_json},\"per_item\":{items_json}}}\n",
        escape_json_str(&in_sha),
        items_list_len(ids_list.len()),
        escape_json_str(ENGINE_GIT_COMMIT),
        escape_json_str(&bin_sha),
        escape_json_str(&prof_sha),
        prof.is_batch_invariant(),
    );
    std::fs::write(out_path, out_json).unwrap_or_else(|e| {
        eprintln!("[eval-trajectory] Failed writing {}: {e}", out_path.display());
        std::process::exit(1);
    });
    println!(
        "[eval-trajectory] Evaluated {} trajectories (stride={stride}, wave_batch={wave_batch}) -> {} in {elapsed_s:.2}s",
        ids_list.len(),
        out_path.display()
    );
}

#[inline]
fn items_list_len(n: usize) -> usize {
    n
}

fn run_eval_gen_logits_sha(
    engine: &mut ActiveEngine,
    tok: &BpeTokenizer,
    in_path: &Path,
    out_path: &Path,
    default_max_tokens: usize,
    default_temp: f32,
    wave_batch: usize,
) {
    let raw_bytes = std::fs::read(in_path).unwrap_or_else(|e| {
        eprintln!("[eval-gen-logits-sha] Failed reading {}: {e}", in_path.display());
        std::process::exit(1);
    });
    let input_sha = cocoon_format::crypto::sha256_hex(&raw_bytes);
    let raw = String::from_utf8(raw_bytes).unwrap_or_else(|e| {
        eprintln!("[eval-gen-logits-sha] Invalid UTF-8 in {}: {e}", in_path.display());
        std::process::exit(1);
    });
    let stop_ids = build_stop_ids(tok, engine.eos_token_id());
    let mut ids_list: Vec<String> = Vec::new();
    let mut prompts_tok: Vec<Vec<u32>> = Vec::new();
    let mut max_news: Vec<usize> = Vec::new();
    let mut specs: Vec<cocoon_engine::sampling::SampleSpec> = Vec::new();
    for (idx, line) in raw.trim_start_matches('\u{feff}').lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let jv = parse_json(t).unwrap_or_else(|e| {
            eprintln!("[eval-gen-logits-sha] JSON parse error line {}: {e}", idx + 1);
            std::process::exit(1);
        });
        let id = jv
            .get("id")
            .and_then(|v| v.as_str())
            .map(String::from)
            .unwrap_or_else(|| format!("p_{idx}"));
        let p_ids: Vec<u32> = if let Some(arr) = jv.get("token_ids").and_then(|v| v.as_arr()) {
            arr.iter().map(|v| v.as_u64().unwrap_or(0) as u32).collect()
        } else if let Some(prompt_s) = jv.get("prompt").and_then(|v| v.as_str()) {
            let formatted = tok.format_chat_prompt(
                &[ChatMessage {
                    role: "user".into(),
                    content: prompt_s.to_string(),
                }],
                true,
            );
            tok.encode(&formatted)
        } else {
            eprintln!("[eval-gen-logits-sha] Missing prompt/token_ids on line {}", idx + 1);
            std::process::exit(1);
        };
        let max_new = jv
            .get("max_new_tokens")
            .or_else(|| jv.get("max_tokens"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(default_max_tokens);
        let temperature = jv
            .get("temperature")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(default_temp);
        let top_p = jv
            .get("top_p")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(1.0);
        let top_k = jv
            .get("top_k")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(0);
        let seed = jv
            .get("seed")
            .and_then(|v| v.as_u64())
            .unwrap_or(42);
        let spec = cocoon_engine::sampling::SampleSpec {
            temperature,
            top_p,
            top_k,
            seed,
            want_logprobs: false,
            top_logprobs: 0,
        };
        ids_list.push(id);
        prompts_tok.push(p_ids);
        max_news.push(max_new);
        specs.push(spec);
    }

    let tuples: Vec<(&[u32], usize, cocoon_engine::sampling::SampleSpec, &[u32])> = prompts_tok
        .iter()
        .enumerate()
        .map(|(i, p)| (p.as_slice(), max_news[i], specs[i], stop_ids.as_slice()))
        .collect();
    let t0 = Instant::now();
    let results = engine
        .eval_generate_logits_sha_batch(&tuples, wave_batch)
        .unwrap_or_else(|e| {
            eprintln!("[eval-gen-logits-sha] Engine error: {e}");
            std::process::exit(1);
        });
    let elapsed_s = t0.elapsed().as_secs_f64();
    let prof = engine.numeric_profile();
    let prof_sha = prof.numeric_profile_sha256();
    let mut comb_logits = cocoon_format::crypto::Sha256::new();
    let mut comb_text = cocoon_format::crypto::Sha256::new();
    let mut total_positions = 0usize;
    let mut total_tokens = 0usize;
    let mut items_json = String::from("[\n");
    for (idx, res) in results.iter().enumerate() {
        if idx > 0 {
            items_json.push_str(",\n");
        }
        let text = tok.decode(&res.token_ids, false);
        let text_sha = cocoon_format::crypto::sha256_hex(text.as_bytes());
        comb_logits.update(res.logits_sha256.as_bytes());
        comb_text.update(text_sha.as_bytes());
        total_positions += res.positions_hashed;
        total_tokens += res.token_ids.len();
        let toks_s: Vec<String> = res.token_ids.iter().map(|t| t.to_string()).collect();
        let pos_shas_s: Vec<String> = res
            .pos_logits_sha256
            .iter()
            .map(|h| escape_json_str(h))
            .collect();
        items_json.push_str(&format!(
            "  {{\"id\":{},\"prompt_tokens\":{},\"generated_tokens\":{},\"positions_hashed\":{},\"temperature\":{},\"seed\":{},\"logits_sha256\":{},\"text_sha256\":{},\"token_ids\":[{}],\"pos_logits_sha256\":[{}]}}",
            escape_json_str(&ids_list[idx]),
            prompts_tok[idx].len(),
            res.token_ids.len(),
            res.positions_hashed,
            specs[idx].temperature,
            specs[idx].seed,
            escape_json_str(&res.logits_sha256),
            escape_json_str(&text_sha),
            toks_s.join(","),
            pos_shas_s.join(","),
        ));
    }
    items_json.push_str("\n]");
    let combined_logits_sha = comb_logits.finalize_hex();
    let combined_text_sha = comb_text.finalize_hex();
    let out_json = format!(
        concat!(
            "{{\n",
            "  \"schema\": \"cocoon-eval-gen-logits-sha/1\",\n",
            "  \"hash_scope\": \"raw_f32_logits_every_position\",\n",
            "  \"input_sha256\": {},\n",
            "  \"n_prompts\": {},\n",
            "  \"total_positions_hashed\": {},\n",
            "  \"total_tokens_generated\": {},\n",
            "  \"elapsed_s\": {:.3},\n",
            "  \"combined_logits_sha256\": {},\n",
            "  \"combined_text_sha256\": {},\n",
            "  \"git_commit\": {},\n",
            "  \"git_dirty\": {},\n",
            "  \"engine_build_id\": {},\n",
            "  \"numeric_profile_sha256\": {},\n",
            "  \"batch_invariant\": {},\n",
            "  \"gpu_name\": {},\n",
            "  \"gpu_arch\": {},\n",
            "  \"nvidia_driver_version\": {},\n",
            "  \"gpu_count\": {},\n",
            "  \"gpu_interconnect_topology\": {},\n",
            "  \"items\": {}\n",
            "}}\n"
        ),
        escape_json_str(&input_sha),
        ids_list.len(),
        total_positions,
        total_tokens,
        elapsed_s,
        escape_json_str(&combined_logits_sha),
        escape_json_str(&combined_text_sha),
        escape_json_str(ENGINE_GIT_COMMIT),
        ENGINE_GIT_DIRTY,
        escape_json_str(ENGINE_BUILD_ID),
        escape_json_str(&prof_sha),
        prof.is_batch_invariant(),
        escape_json_str(&prof.gpu_name),
        escape_json_str(&prof.gpu_arch),
        escape_json_str(&prof.nvidia_driver_version),
        engine.gpu_count(),
        escape_json_str(engine.gpu_interconnect_topology()),
        items_json,
    );
    std::fs::write(out_path, out_json).unwrap_or_else(|e| {
        eprintln!("[eval-gen-logits-sha] Failed writing {}: {e}", out_path.display());
        std::process::exit(1);
    });
    println!(
        "[eval-gen-logits-sha] Hashed {total_positions} positions across {} prompts ({total_tokens} toks) -> {} in {elapsed_s:.2}s | combined_logits_sha256={combined_logits_sha} | combined_text_sha256={combined_text_sha}",
        ids_list.len(),
        out_path.display()
    );
}

pub fn run_main(edition: &str, hooks: &dyn ServeHooks) {
    let raw_args: Vec<String> = env::args().collect();
    if let Some(sub) = raw_args.get(1).map(|s| s.as_str()) {
        if matches!(sub, "doctor" | "--doctor" | "setup" | "--setup") {
            let json_mode = raw_args.iter().skip(2).any(|a| a == "--json");
            let setup_mode = matches!(sub, "setup" | "--setup");
            let rc = doctor::run_doctor(edition, json_mode, setup_mode);
            std::process::exit(rc);
        }
    }
    let cli = parse_args();
    set_normalize_tool_names(cli.normalize_tool_names);
    if cli.normalize_tool_names {
        eprintln!("[kvark-cocoon] P0-b tool-call namespace normalization ENABLED (default; disable with --no-normalize-tool-names)");
    } else {
        eprintln!("[kvark-cocoon] P0-b tool-call namespace normalization DISABLED (--no-normalize-tool-names)");
    }
    if cli.dp_router {
        let cfg = cocoon_engine::blocks::dp_router::DpRouterConfig {
            host: cli.host.clone(),
            port: cli.port,
            backends: cli
                .dp_backends
                .iter()
                .map(|s| cocoon_engine::blocks::dp_router::DpRouterConfig::normalize_backend_addr(s))
                .collect(),
            affinity_slack: cli.dp_affinity_slack,
            kv_spill_pct: 92.0,
            topology_emulated: cli.topology_emulated,
        };
        if let Err(e) = cocoon_engine::blocks::dp_router::run_dp_router(cfg) {
            eprintln!("[cocoon-dp-router] Fatal error: {e}");
            std::process::exit(1);
        }
        return;
    }
    if let Some(ref eval_tok_in) = cli.eval_tok {
        let tok = BpeTokenizer::from_dir(&cli.tokenizer_dir).unwrap_or_else(|e| {
            eprintln!("Failed to load tokenizer from {}: {e}", cli.tokenizer_dir.display());
            std::process::exit(1);
        });
        let out = cli
            .eval_out
            .clone()
            .unwrap_or_else(|| PathBuf::from("cocoon_tok_out.jsonl"));
        run_eval_tok(&tok, eval_tok_in, &out);
        return;
    }
    if let Some(ref prof_arg) = cli.profile {
        if ProfileMode::from_str_opt(prof_arg).is_none() {
            eprintln!("Invalid --profile '{prof_arg}': expected 'attested' or 'fast'");
            std::process::exit(1);
        }
        env::set_var("COCOON_PROFILE_MODE", prof_arg);
    }
    if cli.attested {
        env::set_var("COCOON_PROFILE_MODE", "attested");
        if let Err(rejected) = validate_attested_env() {
            eprintln!(
                "[kvark-cocoon] --attested refused startup due to disallowed COCOON_* env vars: {}",
                rejected.join(", ")
            );
            std::process::exit(1);
        }
    }
    // A2: Attested profile refuses to start on a dirty or unknown build unless the explicit
    // development override `COCOON_ALLOW_UNATTESTED_DEV=1` is set (which sets batch_invariant=false
    // and prints UNATTESTED BUILD). `--attested` never accepts dirty builds.
    let active_mode = ProfileMode::from_env();
    if active_mode == ProfileMode::Attested && !current_build_is_clean() {
        let dev_override = env::var("COCOON_ALLOW_UNATTESTED_DEV").ok().as_deref() == Some("1");
        if !dev_override || cli.attested {
            eprintln!(
                "[kvark-cocoon] attested profile refused startup on dirty or unknown build (git_commit={}, git_dirty={}, engine_build_id={}). Build from a clean commit or set COCOON_ALLOW_UNATTESTED_DEV=1 for unattested development.",
                ENGINE_GIT_COMMIT, ENGINE_GIT_DIRTY, ENGINE_BUILD_ID
            );
            std::process::exit(1);
        }
        eprintln!(
            "[kvark-cocoon] UNATTESTED BUILD: running attested profile on dirty/unknown build (git_commit={}, git_dirty={}, engine_build_id={}); batch_invariant=false",
            ENGINE_GIT_COMMIT, ENGINE_GIT_DIRTY, ENGINE_BUILD_ID
        );
    }
    if cli.unified_memory {
        env::set_var("COCOON_UNIFIED", "1");
    }
    let stage0_ordinal = env::var("COCOON_TP_GPUS")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| env::var("COCOON_PP_GPUS").ok())
        .and_then(|s| s.split(',').find_map(|p| p.trim().parse::<i32>().ok()))
        .unwrap_or(0);
    let lean_qwen4_gguf = cli
        .model
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false)
        && cocoon_engine::qwen4::Qwen4Config::is_qwen4_dir(&cli.model);
    let nv = CocoonNvBackend::init_with_profile(stage0_ordinal, lean_qwen4_gguf).unwrap_or_else(|e| {
        eprintln!("Failed to initialize NVIDIA GPU backend (device {stage0_ordinal}): {e}");
        std::process::exit(1);
    });
    println!("[kvark-cocoon] {edition}");
    if cli.tp_mp_worker {
        let Some(ref prompts_path) = cli.eval_tp_mp else {
            eprintln!("[eval-tp-mp] --tp-mp-worker requires --eval-tp-mp <prompts>");
            std::process::exit(2);
        };
        let Some(ref coord) = cli.tp_coord else {
            eprintln!("[eval-tp-mp] --tp-mp-worker requires --tp-coord <host:port>");
            std::process::exit(2);
        };
        if let Err(e) = cocoon_engine::blocks::tp_nvlink::run_tp_mp_worker(
            &nv,
            &cli.model,
            prompts_path,
            cli.tp_rank,
            cli.tp_world,
            coord,
        ) {
            eprintln!("[eval-tp-mp] worker rank={} failed: {e}", cli.tp_rank);
            std::process::exit(1);
        }
        return;
    }
    if let Some(ref prompts_path) = cli.eval_tp_mp {
        let out = cli
            .eval_out
            .clone()
            .unwrap_or_else(|| PathBuf::from("tp_mp_0ulp.json"));
        if let Err(e) = cocoon_engine::blocks::tp_nvlink::run_emulated_tp_mp_eval(
            &nv,
            &cli.model,
            prompts_path,
            &out,
        ) {
            eprintln!("[eval-tp-mp] coordinator failed: {e}");
            std::process::exit(1);
        }
        return;
    }
    if cli.ep_worker.is_some() {
        if hooks.run_ep_worker(nv, &cli) {
            return;
        }
        return;
    }
    let tok = BpeTokenizer::from_dir(&cli.tokenizer_dir).unwrap_or_else(|e| {
        eprintln!(
            "Failed to load tokenizer from {}: {e}",
            cli.tokenizer_dir.display()
        );
        std::process::exit(1);
    });
    let mut engine = if Qwen4Config::is_qwen4_dir(&cli.model) {
        let set_req_mb = env::var_os("COCOON_REQ_MAX_BATCH").is_none();
        if set_req_mb {
            env::set_var("COCOON_REQ_MAX_BATCH", cli.max_batch.to_string());
        }
        // Lean 4 `qwen4_sparkle22_gguf_v1132_fit_and_routing.lean` Thm 6:
        // Never waste 566-873 MiB VRAM loading blk.40 MTP weights in ExactK1 / spec_k <= 1 mode.
        let set_exact_mtp_off = (matches!(cli.mode, DecodeMode::ExactK1) || cli.spec_k <= 1)
            && env::var_os("COCOON_QWEN4_MTP").is_none();
        if set_exact_mtp_off {
            env::set_var("COCOON_QWEN4_MTP", "0");
        }
        let ram_opt = if cli.explicit_ram_slots { Some(cli.ram_slots) } else { None };
        let prewarm = cli.load_cartridge.is_none();
        let prefer_host_ple = cli.max_batch >= 128;
        let mut eng = Qwen4Engine::load_with_server_options(
            nv,
            &cli.model,
            cli.max_seq,
            cli.lru_slots,
            ram_opt,
            prewarm,
            prefer_host_ple,
        )
        .unwrap_or_else(|e| {
            eprintln!("Failed to load Qwen4 / Kvark-Sparkle-2.0 model {}: {e}", cli.model.display());
            std::process::exit(1);
        });
        if set_req_mb {
            env::remove_var("COCOON_REQ_MAX_BATCH");
        }
        if set_exact_mtp_off {
            env::remove_var("COCOON_QWEN4_MTP");
        }
        if matches!(cli.mode, DecodeMode::ExactK1) {
            eng.set_mtp_steps(0);
        } else if cli.spec_k >= 1 && cli.spec_k <= 4 {
            eng.set_mtp_steps(cli.spec_k - 1);
        }
        if let Some(ref cmap) = cli.load_cartridge {
            match eng.load_cartridge(cmap) {
                Ok((vl, rl, dt)) => println!(
                    "[cocoon-cartridge] Pre-warmed {vl} VRAM + {rl} RAM hot experts from {} in {dt:.2}s!",
                    cmap.display()
                ),
                Err(e) => eprintln!("[cocoon-cartridge] WARNING load failed: {e}"),
            }
        }
        ActiveEngine::Qwen4(eng)
    } else if cli.model.is_dir() && Qwen38Config::is_qwen38_dir(&cli.model) {
        let mut eng = Qwen38Engine::load(nv, &cli.model, cli.max_seq).unwrap_or_else(|e| {
            eprintln!("Failed to load Qwen3.8 / Kvark-Sparkle-1.x Dense model {}: {e}", cli.model.display());
            std::process::exit(1);
        });
        if matches!(cli.mode, DecodeMode::ExactK1) {
            eng.set_mtp_steps(0);
        } else if cli.spec_k >= 1 && cli.spec_k <= 4 {
            eng.set_mtp_steps(cli.spec_k - 1);
        }
        ActiveEngine::Qwen38(eng)
    } else if cli.model.is_dir() && Gemma4Config::is_gemma4_dir(&cli.model) {
        let eng = Gemma4Engine::load(nv, &cli.model, cli.max_seq).unwrap_or_else(|e| {
            eprintln!("Failed to load Google Gemma 4 model {}: {e}", cli.model.display());
            std::process::exit(1);
        });
        ActiveEngine::Gemma4(eng)
    } else if cli.model.is_dir() && Qwen4ExpConfig::is_qwen4_exp_next_dir(&cli.model) {
        let eng = Qwen4ExpBlockEngine::load(nv, &cli.model, cli.max_seq).unwrap_or_else(|e| {
            eprintln!("Failed to load Qwen3.8-Flash-Next block model {}: {e}", cli.model.display());
            std::process::exit(1);
        });
        ActiveEngine::Qwen4Exp(eng)
    } else if cli.model.is_dir() && Inkling2Config::is_inkling2_dir(&cli.model) {
        let eng = Inkling2Engine::load(nv, &cli.model, cli.max_seq).unwrap_or_else(|e| {
            eprintln!(
                "Failed to load Thinking Machines Inkling-2 model {}: {e}",
                cli.model.display()
            );
            std::process::exit(1);
        });
        ActiveEngine::Inkling2(eng)
    } else if cli.model.is_dir() {
        let backbone_dir = if cli.model.join("backbone").join("config.json").exists() {
            cli.model.join("backbone")
        } else {
            cli.model.clone()
        };
        let engram_dir = cli.engram_dir.clone().or_else(|| {
            let cand = cli.model.join("engram");
            if cand.is_dir() { Some(cand) } else { None }
        });
        let tok_map_json = backbone_dir.join("dsv41_token_map.json");
        let engram_map = tok.build_engram_token_map(if tok_map_json.exists() {
            Some(tok_map_json.as_path())
        } else {
            None
        });
        let eff_lru_slots = if cli.ep_peer.is_some() && cli.lru_slots == 0 {
            cli.ep_split * 40
        } else {
            cli.lru_slots
        };
        let mut eng = DeepSeekV41Engine::load(
            nv,
            &backbone_dir,
            engram_dir.as_deref(),
            engram_map,
            cli.max_seq,
            eff_lru_slots,
            cli.ram_slots,
        )
        .unwrap_or_else(|e| {
            eprintln!("Failed to load DeepSeek-V4.1 model {}: {e}", backbone_dir.display());
            std::process::exit(1);
        });
        if cli.ep_peer.is_some() {
            hooks.attach_ep_master(&mut eng, &cli);
        } else if let Some(ref cmap) = cli.load_cartridge {
            match eng.load_cartridge(cmap) {
                Ok((vl, rl, dt)) => println!(
                    "[cocoon-cartridge] Pre-warmed {vl} VRAM + {rl} RAM hot experts from {} in {dt:.2}s!",
                    cmap.display()
                ),
                Err(e) => eprintln!("[cocoon-cartridge] WARNING load failed: {e}"),
            }
        }
        ActiveEngine::DeepSeekV41(eng)
    } else {
        let olmoe_slots = if cli.lru_slots == 0 { 160 } else { cli.lru_slots };
        let eng = OlmoeEngine::load(nv, &cli.model, cli.max_seq, olmoe_slots, cli.draft_bits)
            .unwrap_or_else(|e| {
                eprintln!("Failed to load .ccn model {}: {e}", cli.model.display());
                std::process::exit(1);
            });
        ActiveEngine::Olmoe(eng)
    };

    let resolved_profile = engine.numeric_profile();
    let resolved_profile_sha = resolved_profile.numeric_profile_sha256();
    println!(
        "[kvark-cocoon] Resolved NumericProfile: profile={} | batch_invariant={} | sha256={} | engine_build_id={} | git_commit={} | dirty={} | arch={} | quant={} | kv={} | indexer={} | gdn={} (C={}) | prefill_chunk={} ({}) | mtp={} | pdl={} | gpu={} ({}) | driver={} | cuda={}",
        resolved_profile.profile_name,
        resolved_profile.is_batch_invariant(),
        resolved_profile_sha,
        ENGINE_BUILD_ID,
        ENGINE_GIT_COMMIT,
        resolved_profile.build_dirty,
        resolved_profile.architecture,
        resolved_profile.quant_mode_label(),
        resolved_profile.kv_dtype,
        resolved_profile.indexer_dtype,
        resolved_profile.gdn_algorithm,
        resolved_profile.gdn_chunk_size,
        resolved_profile.prefill_chunk,
        resolved_profile.prefill_segmentation,
        resolved_profile.mtp_depth,
        resolved_profile.pdl_enabled,
        resolved_profile.gpu_name,
        resolved_profile.gpu_arch,
        resolved_profile.nvidia_driver_version,
        resolved_profile.cuda_label(),
    );
    if cli.attested {
        let manifest_path = cli
            .attested_manifest
            .clone()
            .or_else(|| env::var("COCOON_ATTESTED_MANIFEST").ok().map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from("attested_manifest.json"));
        match resolved_profile.check_signed_manifest_file_with_hash(&manifest_path) {
            Ok((entry, msha)) => {
                let _ = VERIFIED_MANIFEST_SHA256.set(msha.clone());
                println!(
                    "[kvark-cocoon] --attested verified signed manifest {} (sha256={}, {} evidence files bound to build {})",
                    manifest_path.display(),
                    msha,
                    entry.evidence_files.len(),
                    entry.engine_build_id
                );
            }
            Err(reason) => {
                eprintln!("[kvark-cocoon] --attested refused startup: {reason}");
                std::process::exit(1);
            }
        }
    }

    if let Some(ref wp5_in) = cli.eval_wp5 {
        let out = cli
            .eval_out
            .clone()
            .unwrap_or_else(|| PathBuf::from("cocoon_wp5_invariance.json"));
        let axes_csv = cli
            .eval_wp5_axes
            .as_deref()
            .unwrap_or("1,2,3,4,5,6,7");
        run_eval_wp5(&mut engine, wp5_in, axes_csv, cli.max_batch, &out);
        return;
    }

    if let Some(ref qsa_in) = cli.eval_qsa_blocks {
        let out = cli
            .eval_out
            .clone()
            .unwrap_or_else(|| PathBuf::from("cocoon_qsa_blocks.json"));
        let raw = std::fs::read_to_string(qsa_in).unwrap_or_else(|e| {
            eprintln!("[eval-qsa-blocks] Failed reading {}: {e}", qsa_in.display());
            std::process::exit(1);
        });
        let mut items_json = String::from("[\n");
        let mut first = true;
        for (idx, line) in raw.trim_start_matches('\u{feff}').lines().enumerate() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            let jv = parse_json(t).unwrap_or_else(|e| {
                eprintln!("[eval-qsa-blocks] JSON parse error line {}: {e}", idx + 1);
                std::process::exit(1);
            });
            let id = jv.get("id").and_then(|v| v.as_str()).unwrap_or("item");
            let ids: Vec<u32> = jv
                .get("token_ids")
                .and_then(|v| v.as_arr())
                .unwrap_or_else(|| {
                    eprintln!("[eval-qsa-blocks] Missing token_ids on line {}", idx + 1);
                    std::process::exit(1);
                })
                .iter()
                .map(|v| v.as_u64().unwrap_or(0) as u32)
                .collect();
            let t0 = Instant::now();
            let layers = engine.eval_qsa_selected_blocks(&ids).unwrap_or_else(|e| {
                eprintln!("[eval-qsa-blocks] Engine error on {id} (len={}): {e}", ids.len());
                std::process::exit(1);
            });
            let dt = t0.elapsed().as_secs_f64();
            if !first {
                items_json.push_str(",\n");
            }
            first = false;
            items_json.push_str(&format!(
                "  {{\"id\":{},\"n_tokens\":{},\"elapsed_s\":{dt:.3},\"layers\":{{",
                escape_json_str(id),
                ids.len()
            ));
            for (li, (layer_idx, blocks)) in layers.iter().enumerate() {
                if li > 0 {
                    items_json.push(',');
                }
                items_json.push_str(&format!("\"{layer_idx}\":["));
                for (bi, b) in blocks.iter().enumerate() {
                    if bi > 0 {
                        items_json.push(',');
                    }
                    items_json.push_str(&b.to_string());
                }
                items_json.push(']');
            }
            items_json.push_str("}}");
            eprintln!("[eval-qsa-blocks] {id} (len={}): {} layers in {dt:.2}s", ids.len(), layers.len());
        }
        items_json.push_str("\n]\n");
        std::fs::write(&out, items_json).unwrap();
        return;
    }

    if let Some(ref tf_addr) = cli.eval_layer_tf_tcp {
        run_eval_layer_tf_tcp(&mut engine, tf_addr);
        return;
    }
    if let Some(ref s2_in) = cli.eval_dflash2_s2 {
        let out_path = cli.eval_out.clone().unwrap_or_else(|| PathBuf::from("eval_dflash2_s2_out.json"));
        let cmd_line = std::env::args().collect::<Vec<_>>().join(" ");
        run_eval_dflash2_s2(&mut engine, &tok, s2_in, &out_path, &cli.model, &cmd_line, cli.max_batch);
        return;
    }

    if let Some(ref eval_gen_in) = cli.eval_generate {
        let out = cli
            .eval_out
            .clone()
            .unwrap_or_else(|| PathBuf::from("cocoon_eval_generate.json"));
        run_eval_generate(&mut engine, &tok, eval_gen_in, &out, cli.max_tokens, cli.temperature);
        return;
    }

    if let Some(ref eval_gls_in) = cli.eval_gen_logits_sha {
        let out = cli
            .eval_out
            .clone()
            .unwrap_or_else(|| PathBuf::from("cocoon_eval_gen_logits_sha.json"));
        run_eval_gen_logits_sha(
            &mut engine,
            &tok,
            eval_gls_in,
            &out,
            cli.max_tokens,
            cli.temperature,
            cli.eval_trajectory_batch,
        );
        return;
    }

    if let Some(ref eval_traj_in) = cli.eval_trajectory {
        let out = cli
            .eval_out
            .clone()
            .unwrap_or_else(|| PathBuf::from("cocoon_trajectory.json"));
        run_eval_trajectory(&mut engine, eval_traj_in, &out, cli.eval_trajectory_batch);
        return;
    }

    if let Some(ref eval_logits_in) = cli.eval_logits {
        let out = cli
            .eval_out
            .clone()
            .unwrap_or_else(|| PathBuf::from("cocoon_logits.bin"));
        run_eval_logits(
            &mut engine,
            eval_logits_in,
            &out,
            cli.eval_dump_layers.as_deref(),
            cli.eval_all_positions,
            cli.eval_decode_steps,
        );
        return;
    }

    if cli.bench_batch > 0 {
        if hooks.run_bench_batch(&mut engine, &tok, &cli) {
            return;
        }
    }

    if cli.verify_parity {
        match &mut engine {
            ActiveEngine::Olmoe(e) => run_verify_parity(e, &tok, &cli),
            ActiveEngine::Qwen4(e) => {
                let user_prompt = cli.prompts.first().cloned().unwrap_or_else(|| {
                    "Explain how Mixture-of-Experts language models work in three concise bullet points.".into()
                });
                let formatted = tok.format_chat_prompt(
                    &[ChatMessage { role: "user".into(), content: user_prompt.clone() }],
                    true,
                );
                let prompt_ids = tok.encode(&formatted);
                let stop_ids = build_stop_ids(&tok, e.cfg.eos_token_id);
                println!("\n==========================================================================");
                println!("  COCOON REAL-MODEL PARITY & SPEED VERIFICATION (Qwen4 / Kvark-Sparkle-2.0)");
                println!("==========================================================================");
                println!("Prompt ({} tokens): {user_prompt}\n", prompt_ids.len());
                let mut exact_ids = Vec::new();
                let mut mtp3_ids = Vec::new();
                let mut stats_vec: Vec<(&str, GenStats)> = Vec::new();
                let runs: &[(&str, usize)] = if e.mtp_steps > 0 {
                    &[
                        ("L0-EXACT MTP=0 (K=1)", 0),
                        ("L0-EXACT MTP=1 (K=2)", 1),
                        ("L0-EXACT MTP=2 (K=3)", 2),
                        ("L0-EXACT MTP=3 (K=4)", 3),
                    ]
                } else {
                    &[("L0-EXACT MTP=0 (K=1)", 0)]
                };
                for &(label, k) in runs {
                    e.set_mtp_steps(k);
                    e.reset_state().expect("reset_state failed");
                    let mut ids_out = Vec::new();
                    let mut dec = StreamDecoder::new();
                    print!("\n[{label} Output] ");
                    let _ = std::io::stdout().flush();
                    let p = GenParams {
                        max_new_tokens: cli.max_tokens,
                        temperature: 0.0,
                        stop_token_ids: stop_ids.clone(),
                        ..GenParams::default()
                    };
                    let st = e.generate(&prompt_ids, &p, |tid| {
                        ids_out.push(tid);
                        print!("{}", dec.push(&tok, tid, true));
                        let _ = std::io::stdout().flush();
                        true
                    }).expect("Qwen4 generation failed");
                    println!("{}\n", dec.flush());
                    print_stats(label, &st);
                    if k == 0 {
                        exact_ids = ids_out;
                    } else if k == 3 {
                        mtp3_ids = ids_out;
                    }
                    stats_vec.push((label, st));
                }
                let base_tps = stats_vec[0].1.decode_tok_s.max(1e-6);
                println!("\n--------------------------------------------------------------------------");
                if !mtp3_ids.is_empty() {
                    let identical = exact_ids == mtp3_ids;
                    println!(
                        "  TOKEN-FOR-TOKEN GREEDY PARITY (MTP=0 vs MTP=3): {}",
                        if identical {
                            format!("PASS (100% IDENTICAL across all {} tokens!)", exact_ids.len())
                        } else {
                            let first_diff = exact_ids.iter().zip(mtp3_ids.iter()).position(|(a, b)| a != b);
                            format!(
                                "DIFF (exact len={}, mtp3 len={}, first_diff={first_diff:?})",
                                exact_ids.len(),
                                mtp3_ids.len()
                            )
                        }
                    );
                }
                for (label, st) in &stats_vec {
                    println!(
                        "  {:28}: {:6.2} tok/s ({:.2}x)",
                        label,
                        st.decode_tok_s,
                        st.decode_tok_s / base_tps
                    );
                }
                if !mtp3_ids.is_empty() {
                    // S8: Verify seed-exact sampled + logprobs parity (T=1.0, top_p=0.95, top_k=20, seed=42)
                    let p_samp = GenParams {
                        max_new_tokens: cli.max_tokens.min(128),
                        temperature: 1.0,
                        top_p: 0.95,
                        top_k: 20,
                        seed: 42,
                        want_logprobs: true,
                        top_logprobs: 5,
                        stop_token_ids: stop_ids.clone(),
                        ..GenParams::default()
                    };
                    e.set_mtp_steps(0);
                    e.reset_state().expect("reset_state failed");
                    let mut s0_out: Vec<SampledToken> = Vec::new();
                    let st_s0 = e.generate_sampled(&prompt_ids, &p_samp, |t| { s0_out.push(t); true }).expect("sampled MTP=0 failed");
                    e.set_mtp_steps(3);
                    e.reset_state().expect("reset_state failed");
                    let mut s3_out: Vec<SampledToken> = Vec::new();
                    let st_s3 = e.generate_sampled(&prompt_ids, &p_samp, |t| { s3_out.push(t); true }).expect("sampled MTP=3 failed");
                    let tok_eq = s0_out.len() == s3_out.len()
                        && s0_out.iter().zip(&s3_out).all(|(a, b)| a.token_id == b.token_id);
                    let lp_eq = tok_eq
                        && s0_out.iter().zip(&s3_out).all(|(a, b)| {
                            a.logprob.map(f32::to_bits) == b.logprob.map(f32::to_bits)
                                && a.top_logprobs.len() == b.top_logprobs.len()
                                && a.top_logprobs.iter().zip(&b.top_logprobs).all(|(x, y)| x.0 == y.0 && x.1.to_bits() == y.1.to_bits())
                        });
                    println!(
                        "  SAMPLED+LOGPROBS PARITY (T=1.0, seed=42, MTP=0 vs MTP=3): tok_eq={} lp_bit_eq={} ({} tokens) | MTP=0 {:.1} tok/s vs MTP=3 {:.1} tok/s ({:.2}x)",
                        tok_eq,
                        lp_eq,
                        s0_out.len(),
                        st_s0.decode_tok_s,
                        st_s3.decode_tok_s,
                        st_s3.decode_tok_s / st_s0.decode_tok_s.max(1e-6),
                    );
                    assert!(tok_eq && lp_eq, "S8 sampled+logprobs MTP parity mismatch");
                }
                println!("==========================================================================");
            }
            ActiveEngine::Qwen38(e) => {
                let user_prompt = cli.prompts.first().cloned().unwrap_or_else(|| {
                    "Explain how Mixture-of-Experts language models work in three concise bullet points.".into()
                });
                let formatted = tok.format_chat_prompt(
                    &[ChatMessage { role: "user".into(), content: user_prompt.clone() }],
                    true,
                );
                let prompt_ids = tok.encode(&formatted);
                let stop_ids = build_stop_ids(&tok, e.cfg.eos_token_id);
                println!("\n==========================================================================");
                println!("  COCOON REAL-MODEL PARITY & SPEED VERIFICATION (Qwen3.8 / Kvark-Sparkle-1.x Dense)");
                println!("==========================================================================");
                println!("Prompt ({} tokens): {user_prompt}\n", prompt_ids.len());
                let mut exact_ids = Vec::new();
                let mut mtp3_ids = Vec::new();
                let mut stats_vec: Vec<(&str, GenStats)> = Vec::new();
                let runs: &[(&str, usize)] = if e.cfg.has_mtp {
                    &[
                        ("L0-EXACT MTP=0 (K=1)", 0),
                        ("L0-EXACT MTP=1 (K=2)", 1),
                        ("L0-EXACT MTP=2 (K=3)", 2),
                        ("L0-EXACT MTP=3 (K=4)", 3),
                    ]
                } else {
                    &[("L0-EXACT MTP=0 (K=1)", 0)]
                };
                for &(label, k) in runs {
                    e.set_mtp_steps(k);
                    e.reset_state().expect("reset_state failed");
                    let mut ids_out = Vec::new();
                    let mut dec = StreamDecoder::new();
                    print!("\n[{label} Output] ");
                    let _ = std::io::stdout().flush();
                    let p = GenParams {
                        max_new_tokens: cli.max_tokens,
                        temperature: 0.0,
                        stop_token_ids: stop_ids.clone(),
                        ..GenParams::default()
                    };
                    let st = e.generate(&prompt_ids, &p, |tid| {
                        ids_out.push(tid);
                        print!("{}", dec.push(&tok, tid, true));
                        let _ = std::io::stdout().flush();
                        true
                    }).expect("Qwen38 generation failed");
                    println!("{}\n", dec.flush());
                    print_stats(label, &st);
                    if k == 0 {
                        exact_ids = ids_out;
                    } else if k == 3 {
                        mtp3_ids = ids_out;
                    }
                    stats_vec.push((label, st));
                }
                let base_tps = stats_vec[0].1.decode_tok_s.max(1e-6);
                println!("\n--------------------------------------------------------------------------");
                if !mtp3_ids.is_empty() {
                    let identical = exact_ids == mtp3_ids;
                    println!(
                        "  TOKEN-FOR-TOKEN GREEDY PARITY (MTP=0 vs MTP=3): {}",
                        if identical {
                            format!("PASS (100% IDENTICAL across all {} tokens!)", exact_ids.len())
                        } else {
                            let first_diff = exact_ids.iter().zip(mtp3_ids.iter()).position(|(a, b)| a != b);
                            format!(
                                "DIFF (exact len={}, mtp3 len={}, first_diff={first_diff:?})",
                                exact_ids.len(),
                                mtp3_ids.len()
                            )
                        }
                    );
                }
                for (label, st) in &stats_vec {
                    println!(
                        "  {:28}: {:6.2} tok/s ({:.2}x)",
                        label,
                        st.decode_tok_s,
                        st.decode_tok_s / base_tps
                    );
                }
                println!("==========================================================================");
            }
            ActiveEngine::Gemma4(e) => {
                let user_prompt = cli.prompts.first().cloned().unwrap_or_else(|| {
                    "Explain how Mixture-of-Experts language models work in three concise bullet points.".into()
                });
                let formatted = tok.format_chat_prompt(
                    &[ChatMessage { role: "user".into(), content: user_prompt.clone() }],
                    true,
                );
                let prompt_ids = tok.encode(&formatted);
                let stop_ids = build_stop_ids(&tok, e.cfg.eos_token_id);
                println!("\n==========================================================================");
                println!("  COCOON REAL-MODEL PARITY & SPEED VERIFICATION (Google Gemma 4)");
                println!("==========================================================================");
                println!("Prompt ({} tokens): {user_prompt}\n", prompt_ids.len());
                e.reset_state().expect("reset_state failed");
                let mut dec = StreamDecoder::new();
                print!("[Gemma-4 Output] ");
                let _ = std::io::stdout().flush();
                let p = GenParams {
                    max_new_tokens: cli.max_tokens,
                    temperature: 0.0,
                    stop_token_ids: stop_ids,
                    ..GenParams::default()
                };
                let st = e
                    .generate(&prompt_ids, &p, |tid| {
                        print!("{}", dec.push(&tok, tid, true));
                        let _ = std::io::stdout().flush();
                        true
                    })
                    .expect("Gemma4 generation failed");
                println!("{}\n", dec.flush());
                print_stats("Gemma-4 Exact", &st);
                println!("==========================================================================");
            }
            ActiveEngine::Inkling2(e) => {
                let user_prompt = cli.prompts.first().cloned().unwrap_or_else(|| {
                    "Explain how Mixture-of-Experts language models work in three concise bullet points.".into()
                });
                let formatted = tok.format_chat_prompt(
                    &[ChatMessage { role: "user".into(), content: user_prompt.clone() }],
                    true,
                );
                let prompt_ids = tok.encode(&formatted);
                let stop_ids = build_stop_ids(&tok, e.cfg.eos_token_id);
                let i2_think_open = tok.token_to_id("<|content_thinking|>");
                let i2_end_msg = tok.token_to_id("<|end_message|>");
                println!("\n==========================================================================");
                println!("  COCOON REAL-MODEL PARITY & SPEED VERIFICATION (Thinking Machines Inkling-2-Mini)");
                println!("==========================================================================");
                println!("Prompt ({} tokens): {user_prompt}\n", prompt_ids.len());
                e.reset_state().expect("reset_state failed");
                let mut dec = StreamDecoder::new();
                let mut in_think = false;
                print!("[Inkling-2 Output] ");
                let _ = std::io::stdout().flush();
                let p = GenParams {
                    max_new_tokens: cli.max_tokens,
                    temperature: 0.0,
                    stop_token_ids: stop_ids,
                    ..GenParams::default()
                };
                let st = e
                    .generate(&prompt_ids, &p, |tid| {
                        if Some(tid) == i2_think_open {
                            in_think = true;
                            print!("<think>\n");
                        } else if in_think && Some(tid) == i2_end_msg {
                            in_think = false;
                            print!("\n</think>\n");
                        } else {
                            print!("{}", dec.push(&tok, tid, true));
                        }
                        let _ = std::io::stdout().flush();
                        true
                    })
                    .expect("Inkling2 generation failed");
                println!("{}\n", dec.flush());
                print_stats("Inkling-2 Exact", &st);
                println!("==========================================================================");
            }
            ActiveEngine::Qwen4Exp(e) => {
                let user_prompt = cli.prompts.first().cloned().unwrap_or_else(|| {
                    "Explain how Mixture-of-Experts language models work in three concise bullet points.".into()
                });
                let formatted = tok.format_chat_prompt(
                    &[ChatMessage { role: "user".into(), content: user_prompt.clone() }],
                    true,
                );
                let prompt_ids = tok.encode(&formatted);
                let stop_ids = build_stop_ids(&tok, e.cfg.eos_token_id);
                e.reset_state().expect("reset_state failed");
                let mut dec = StreamDecoder::new();
                let p = GenParams {
                    max_new_tokens: cli.max_tokens,
                    temperature: 0.0,
                    stop_token_ids: stop_ids,
                    ..GenParams::default()
                };
                let st = e
                    .generate(&prompt_ids, &p, |tid| {
                        print!("{}", dec.push(&tok, tid, true));
                        let _ = std::io::stdout().flush();
                        true
                    })
                    .expect("Qwen4Exp generation failed");
                println!("{}\n", dec.flush());
                print_stats("Qwen3.8-Flash-Next (ModelSpec+blocks)", &st);
            }
            ActiveEngine::DeepSeekV41(e) => {
                let user_prompt = cli.prompts.first().cloned().unwrap_or_else(|| {
                    "Explain how Mixture-of-Experts language models work in three concise bullet points.".into()
                });
                let formatted = tok.format_chat_prompt(
                    &[ChatMessage { role: "user".into(), content: user_prompt.clone() }],
                    true,
                );
                let prompt_ids = tok.encode(&formatted);
                let stop_ids = build_stop_ids(&tok, e.cfg.eos_token_id);
                println!("\n==========================================================================");
                println!("  COCOON REAL-MODEL 4-MODE PARITY & SPEED VERIFICATION (DeepSeek-V4.1 748B)");
                println!("==========================================================================");
                println!("Prompt ({} tokens): {user_prompt}\n", prompt_ids.len());
                let mut exact_ids = Vec::new();
                let mut spec_ids = Vec::new();
                let mut stats_vec: Vec<(&str, GenStats)> = Vec::new();
                for (label, mode) in [
                    ("L0-EXACT K=1", DecodeMode::ExactK1),
                    ("L0-EXACT + DSpark Spec", DecodeMode::SpeculativeK8),
                    ("L1-CARTRIDGE K=1", DecodeMode::CartridgeK1),
                    ("L1-CARTRIDGE + DSpark Spec", DecodeMode::CartridgeSpec),
                ] {
                    e.reset_kv();
                    let mut ids_out = Vec::new();
                    let mut dec = StreamDecoder::new();
                    print!("\n[{label} Output] ");
                    let _ = std::io::stdout().flush();
                    let p = GenParams {
                        max_new_tokens: cli.max_tokens,
                        temperature: 0.0,
                        mode,
                        spec_k: cli.spec_k,
                        cartridge: cli.cartridge,
                        stop_token_ids: stop_ids.clone(),
                        ..GenParams::default()
                    };
                    let st = e.generate(&prompt_ids, &p, |tid| {
                        ids_out.push(tid);
                        print!("{}", dec.push(&tok, tid, true));
                        let _ = std::io::stdout().flush();
                        true
                    }).expect("DeepSeek-V4.1 generation failed");
                    println!("{}\n", dec.flush());
                    print_stats(label, &st);
                    if mode == DecodeMode::ExactK1 {
                        exact_ids = ids_out;
                    } else if mode == DecodeMode::SpeculativeK8 {
                        spec_ids = ids_out;
                    }
                    stats_vec.push((label, st));
                }
                let identical = exact_ids == spec_ids;
                let base_tps = stats_vec[0].1.decode_tok_s.max(1e-6);
                println!("\n--------------------------------------------------------------------------");
                println!(
                    "  TOKEN-FOR-TOKEN GREEDY PARITY (L0-EXACT K=1 vs DSpark Spec): {}",
                    if identical {
                        format!("PASS (100% IDENTICAL across all {} tokens!)", exact_ids.len())
                    } else {
                        let first_diff = exact_ids.iter().zip(spec_ids.iter()).position(|(a, b)| a != b);
                        format!(
                            "DIFF (exact len={}, spec len={}, first_diff={first_diff:?})",
                            exact_ids.len(),
                            spec_ids.len()
                        )
                    }
                );
                for (label, st) in &stats_vec {
                    println!(
                        "  {:28}: {:6.2} tok/s ({:.2}x)",
                        label,
                        st.decode_tok_s,
                        st.decode_tok_s / base_tps
                    );
                }
                println!("==========================================================================");
                if let Some(ref cmap) = cli.save_cartridge {
                    if let Err(err) = e.save_cartridge(cmap) {
                        eprintln!("[cocoon-cartridge] WARNING save failed: {err}");
                    } else {
                        println!("[cocoon-cartridge] Saved 60 KB expert heat-map to {}", cmap.display());
                    }
                }
            }
        }
        return;
    }

    if !cli.prompts.is_empty() {
        let stop_ids = build_stop_ids(&tok, engine.eos_token_id());
        let mut history: Vec<ChatMessage> = Vec::new();
        if let Some(ref sys) = cli.system_prompt {
            history.push(ChatMessage {
                role: "system".into(),
                content: sys.clone(),
            });
        }
        for (pi, prompt) in cli.prompts.iter().enumerate() {
            if cli.prompts.len() > 1 {
                println!("\n--- [TURN {}] {} ---", pi + 1, prompt);
            }
            let msgs: Vec<ChatMessage> = if cli.chat_mode {
                history.push(ChatMessage {
                    role: "user".into(),
                    content: prompt.clone(),
                });
                history.clone()
            } else {
                let mut m = Vec::new();
                if let Some(ref sys) = cli.system_prompt {
                    m.push(ChatMessage {
                        role: "system".into(),
                        content: sys.clone(),
                    });
                }
                m.push(ChatMessage {
                    role: "user".into(),
                    content: prompt.clone(),
                });
                m
            };
            let formatted = tok.format_chat_prompt(&msgs, true);
            let ids = tok.encode(&formatted);
            let params = GenParams {
                max_new_tokens: cli.max_tokens,
                temperature: cli.temperature,
                mode: cli.mode,
                spec_k: cli.spec_k,
                draft_top_k: cli.draft_top_k,
                cartridge: cli.cartridge,
                stop_token_ids: stop_ids.clone(),
                prefix_checkpoint_pos: system_prefix_checkpoint(&tok, &msgs, &ids),
                ..GenParams::default()
            };
            let mut dec = StreamDecoder::new();
            let mut reply_text = String::new();
            let i2_think_open = tok.token_to_id("<|content_thinking|>");
            let i2_end_msg = tok.token_to_id("<|end_message|>");
            let mut in_i2_think = false;
            let st = engine
                .generate(&ids, &params, |tid| {
                    if Some(tid) == i2_think_open {
                        in_i2_think = true;
                        print!("<think>\n");
                    } else if in_i2_think && Some(tid) == i2_end_msg {
                        in_i2_think = false;
                        print!("\n</think>\n");
                    } else {
                        let s = dec.push(&tok, tid, true);
                        if !in_i2_think {
                            reply_text.push_str(&s);
                        }
                        print!("{s}");
                    }
                    let _ = std::io::stdout().flush();
                    true
                })
                .expect("generation failed");
            let tail = dec.flush();
            reply_text.push_str(&tail);
            println!("{tail}\n");
            if cli.chat_mode {
                history.push(ChatMessage {
                    role: "assistant".into(),
                    content: reply_text,
                });
            }
            let lbl = if cli.prompts.len() > 1 {
                format!("CLI-T{}", pi + 1)
            } else {
                "CLI".to_string()
            };
            print_stats(&lbl, &st);
        }
        if let Some(ref cmap) = cli.save_cartridge {
            match &engine {
                ActiveEngine::DeepSeekV41(e) => {
                    if let Err(err) = e.save_cartridge(cmap) {
                        eprintln!("[cocoon-cartridge] WARNING save failed: {err}");
                    } else {
                        println!("[cocoon-cartridge] Saved 60 KB expert heat-map to {}", cmap.display());
                    }
                }
                ActiveEngine::Qwen4(e) => {
                    if let Err(err) = e.save_cartridge(cmap) {
                        eprintln!("[cocoon-cartridge] WARNING save failed: {err}");
                    } else {
                        println!("[cocoon-cartridge] Saved 40 KB expert heat-map to {}", cmap.display());
                    }
                }
                _ => {}
            }
        }
        return;
    }

    let model_name = if cli.model.is_dir() {
        cli.model.file_name()
    } else {
        cli.model.file_stem()
    }
    .and_then(|s| s.to_str())
    .unwrap_or("cocoon-moe")
    .to_string();
    let addr = format!("{}:{}", cli.host, cli.port);
    let listen_backlog: i32 = env::var("COCOON_LISTEN_BACKLOG")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096)
        .clamp(128, 65535);
    let listener = bind_tcp_listener_with_backlog(&addr, listen_backlog).unwrap_or_else(|e| {
        eprintln!("Failed to bind {addr}: {e}");
        std::process::exit(1);
    });
    let sec = HttpSecurityConfig::from_cli(&cli);
    let _ = GLOBAL_CORS_ORIGIN.set(sec.cors_origin.clone());
    println!(
        "[kvark-cocoon] Listening on http://{addr} | {edition} | model={model_name} | mode={:?} | auth={} | admin_key={} | cors={}",
        cli.mode,
        if sec.api_key.is_some() { "bearer" } else { "off" },
        if sec.admin_key.is_some() { "set" } else { "disabled" },
        sec.cors_origin.as_deref().unwrap_or("disabled"),
    );
    let (listener, mut engine, tok, model_name, cli, sec) = if engine.supports_batch() {
        match hooks.run_batched_http_server(listener, engine, tok, model_name, cli, sec) {
            Some(state) => state,
            None => return,
        }
    } else {
        (listener, engine, tok, model_name, cli, sec)
    };
    install_shutdown_handlers();
    while !shutdown_requested() {
        if !wait_listener_readable(&listener, 200) {
            continue;
        }
        match listener.accept() {
            Ok((conn, _)) => handle_client(conn, &mut engine, &tok, &model_name, &cli, &sec),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => std::thread::sleep(Duration::from_millis(2)),
        }
    }
    eprintln!("[kvark-cocoon] Shutdown signal received; exiting cleanly.");
}

fn wp5_hash_f32_logits(logits: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(logits.len() * 4);
    for &v in logits {
        bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    sha256_hex(&bytes)
}

fn wp5_diff_f32_bits(a: &[f32], b: &[f32]) -> (usize, u32) {
    let n = a.len().min(b.len());
    let mut mm = a.len().abs_diff(b.len());
    let mut max_ulp = 0u32;
    for i in 0..n {
        let ba = a[i].to_bits();
        let bb = b[i].to_bits();
        if ba != bb {
            mm += 1;
            let ulp = (ba as i32).wrapping_sub(bb as i32).unsigned_abs();
            if ulp > max_ulp {
                max_ulp = ulp;
            }
        }
    }
    (mm, max_ulp)
}

#[derive(Clone)]
struct Wp5Prompt {
    id: String,
    token_ids: Vec<u32>,
}

#[derive(Clone)]
struct Wp5Trace {
    toks: Vec<u32>,
    logprob_bits: Vec<u32>,
    logit_hashes: Vec<String>,
}

struct Wp5PairRecord {
    id: String,
    n_tokens: usize,
    config: String,
    tokens_equal: bool,
    logits_bit_equal: bool,
    logprobs_bit_equal: bool,
    bit_mismatches: usize,
    max_ulp: u32,
    ref_hash: String,
    cand_hash: String,
}

fn wp5_apply_horizon(tok: u32, in_think: &mut bool, think_cnt: &mut usize, budget: Option<usize>) -> u32 {
    if tok == 248068 {
        *in_think = true;
        *think_cnt = 0;
    } else if tok == 248069 {
        *in_think = false;
    } else if *in_think {
        *think_cnt += 1;
        if let Some(cap) = budget {
            if *think_cnt >= cap {
                *in_think = false;
                return 248069;
            }
        }
    }
    tok
}

fn wp5_prefill_slot_canonical(
    q4: &mut Qwen4Engine,
    sid: usize,
    prompt: &[u32],
    spec: SampleSpec,
    chunk_limit: usize,
) -> Result<(SampledToken, Vec<f32>), BackendError> {
    q4.batch_reset_slot(sid)?;
    let mut off = 0usize;
    let ch_lim = (chunk_limit / 64).max(1) * 64;
    while off < prompt.len() {
        let rem = prompt.len() - off;
        let take = if rem > ch_lim { ch_lim } else { rem };
        let is_last = off + take == prompt.len();
        let (mut toks, mut raw) = q4.batch_prefill_packed_raw_logits(&[(
            sid,
            &prompt[off..off + take],
            is_last,
            spec,
            0u64,
        )])?;
        off += take;
        if is_last {
            return Ok((toks.pop().unwrap().unwrap(), raw.pop().unwrap().unwrap()));
        }
    }
    Err(BackendError::Shape("empty prompt in wp5_prefill_slot_canonical".into()))
}

fn wp5_run_solo(
    q4: &mut Qwen4Engine,
    prompt: &[u32],
    spec: SampleSpec,
    n_decode: usize,
    think_budget: Option<usize>,
) -> Result<Wp5Trace, BackendError> {
    let (st0, l0) = wp5_prefill_slot_canonical(q4, 0, prompt, spec, 8192)?;
    let mut in_th = prompt.last() == Some(&248068);
    let mut th_cnt = 0usize;
    let t0 = wp5_apply_horizon(st0.token_id, &mut in_th, &mut th_cnt, think_budget);
    let mut toks = vec![t0];
    let mut lp_bits = vec![st0.logprob.map(|v| v.to_bits()).unwrap_or(0)];
    let mut hashes = vec![wp5_hash_f32_logits(&l0)];
    let mut cur = t0;
    for step in 0..n_decode {
        let mut svec = q4.batch_step_sampled(&[0], &[cur], &[spec], &[(step + 1) as u64])?;
        let raw = q4.batch_download_raw_logits(1)?;
        let st = svec.pop().unwrap();
        let tk = wp5_apply_horizon(st.token_id, &mut in_th, &mut th_cnt, think_budget);
        toks.push(tk);
        lp_bits.push(st.logprob.map(|v| v.to_bits()).unwrap_or(0));
        hashes.push(wp5_hash_f32_logits(&raw));
        cur = tk;
    }
    q4.batch_free_slot(0);
    Ok(Wp5Trace {
        toks,
        logprob_bits: lp_bits,
        logit_hashes: hashes,
    })
}

fn wp5_format_axis_json(name: &str, elapsed_s: f64, pairs: &[Wp5PairRecord]) -> String {
    let n = pairs.len();
    let tok_mm = pairs.iter().filter(|p| !p.tokens_equal).count();
    let bit_mm = pairs.iter().filter(|p| !p.logits_bit_equal).count();
    let lp_mm = pairs.iter().filter(|p| !p.logprobs_bit_equal).count();
    let max_ulp = pairs.iter().map(|p| p.max_ulp).max().unwrap_or(0);
    let ub95 = if n > 0 { 3.0 / (n as f64) } else { 1.0 };
    let mut s = format!(
        "    {}: {{\n      \"n_pairs\": {n},\n      \"token_mismatches\": {tok_mm},\n      \"logit_bit_mismatches\": {bit_mm},\n      \"logprob_bit_mismatches\": {lp_mm},\n      \"max_ulp\": {max_ulp},\n      \"upper_bound_95_3_over_n\": {ub95:.6},\n      \"all_bit_equal\": {},\n      \"elapsed_s\": {elapsed_s:.2},\n      \"pairs\": [\n",
        escape_json_str(name),
        tok_mm == 0 && bit_mm == 0 && lp_mm == 0
    );
    for (i, p) in pairs.iter().enumerate() {
        if i > 0 {
            s.push_str(",\n");
        }
        s.push_str(&format!(
            "        {{\"id\":{},\"n_tokens\":{},\"config\":{},\"tokens_equal\":{},\"logits_bit_equal\":{},\"logprobs_bit_equal\":{},\"bit_mismatches\":{},\"max_ulp\":{},\"ref_hash\":{},\"cand_hash\":{}}}",
            escape_json_str(&p.id),
            p.n_tokens,
            escape_json_str(&p.config),
            p.tokens_equal,
            p.logits_bit_equal,
            p.logprobs_bit_equal,
            p.bit_mismatches,
            p.max_ulp,
            escape_json_str(&p.ref_hash),
            escape_json_str(&p.cand_hash)
        ));
    }
    s.push_str("\n      ]\n    }");
    s
}

fn run_eval_wp5(engine: &mut ActiveEngine, prompts_path: &Path, axes_csv: &str, req_max_batch: usize, out_path: &Path) {
    let raw = std::fs::read_to_string(prompts_path).unwrap_or_else(|e| {
        eprintln!("[eval-wp5] Failed reading {}: {e}", prompts_path.display());
        std::process::exit(1);
    });
    let mut prompts: Vec<Wp5Prompt> = Vec::new();
    for (idx, line) in raw.trim_start_matches('\u{feff}').lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let jv = parse_json(t).unwrap_or_else(|e| {
            eprintln!("[eval-wp5] JSON parse error line {}: {e}", idx + 1);
            std::process::exit(1);
        });
        let id = jv
            .get("id")
            .and_then(|v| v.as_str())
            .unwrap_or("p")
            .to_string();
        let token_ids: Vec<u32> = jv
            .get("token_ids")
            .and_then(|v| v.as_arr())
            .unwrap_or_else(|| {
                eprintln!("[eval-wp5] Missing token_ids line {}", idx + 1);
                std::process::exit(1);
            })
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as u32)
            .collect();
        prompts.push(Wp5Prompt { id, token_ids });
    }
    let want_axis = |k: &str| -> bool {
        axes_csv
            .split(',')
            .any(|s| s.trim() == k || s.trim() == "all")
    };

    let np = engine.numeric_profile();
    let np_sha = np.numeric_profile_sha256();
    let np_json = np.canonical_json();
    let derived_bi = np.is_batch_invariant();
    let bin_sha = hash_current_binary();
    let all_env = collect_all_cocoon_env();
    let gpu_model = format!("{} ({})", np.gpu_name, np.gpu_arch);
    let drv_ver = np.nvidia_driver_version.clone();
    let ptx_hashes = np.ptx_module_hashes.clone();

    let ActiveEngine::Qwen4(q4) = engine else {
        eprintln!("[eval-wp5] Only Qwen4 engine is currently supported for --eval-wp5");
        std::process::exit(1);
    };
    let wp5_cap = req_max_batch.max(64);
    let cap = q4.batch_prepare_with_cap(wp5_cap).unwrap_or_else(|e| {
        eprintln!("[eval-wp5] batch_prepare_with_cap({wp5_cap}) failed: {e}");
        std::process::exit(1);
    });
    let vocab = q4.cfg.vocab_size;
    eprintln!(
        "[eval-wp5] Loaded {} prompts | cap={} | profile={} ({}) | bi={} | axes={}",
        prompts.len(),
        cap,
        np.profile_name,
        &np_sha[..12],
        derived_bi,
        axes_csv
    );

    let greedy_spec = SampleSpec::default();
    let mut axis_blocks: Vec<String> = Vec::new();
    let mut rng_state: u64 = 0xC0C0_0005_2026_1208;
    let mut next_u64 = || -> u64 {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        rng_state
    };

    // Cached greedy solo baseline (4 decode steps) reused by Axes 1 and 2
    let mut greedy_solo_4: Option<Vec<Wp5Trace>> = None;
    if want_axis("1") || want_axis("2") {
        let t0 = Instant::now();
        let mut refs = Vec::with_capacity(prompts.len());
        for (i, p) in prompts.iter().enumerate() {
            let tr = wp5_run_solo(q4, &p.token_ids, greedy_spec, 4, None).unwrap();
            refs.push(tr);
            if (i + 1) % 64 == 0 || i + 1 == prompts.len() {
                eprintln!("[eval-wp5] solo_ref4 {}/{} ({:.1}s)", i + 1, prompts.len(), t0.elapsed().as_secs_f64());
            }
        }
        greedy_solo_4 = Some(refs);
    }

    // Axis 1: Batch composition B in {2, 3, 5, 8, 9, 16, 33, 64}, random slot order & mixed lengths
    if want_axis("1") {
        let t0 = Instant::now();
        let refs = greedy_solo_4.as_ref().unwrap();
        let mut order: Vec<usize> = (0..prompts.len()).collect();
        for i in (1..order.len()).rev() {
            let j = (next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        // Axis 1: Batch composition B in {2..cap}, random slot order & mixed lengths.
        // When cap > 64 (e.g. --max-batch 256), explicitly exercises B = 256, 192, 128, 96, 65, 64, ...
        // cycling prompt indices if prompts.len() < b_req so every single slot in B = 256 is verified
        // bit-for-bit (0-ULP raw f32 logits) against its B = 1 solo reference!
        let batch_plan: &[usize] = if cap > 384 {
            &[448, 384, 320, 256, 192, 128, 96, 65, 64, 33, 16, 9, 8, 5, 3, 2]
        } else if cap > 256 {
            &[384, 320, 256, 192, 128, 96, 65, 64, 33, 16, 9, 8, 5, 3, 2]
        } else if cap > 64 {
            &[256, 192, 128, 96, 65, 64, 33, 16, 9, 8, 5, 3, 2]
        } else {
            &[2, 3, 5, 8, 9, 16, 33, 64, 64, 64, 33, 16, 3]
        };
        let mut pairs: Vec<Wp5PairRecord> = Vec::with_capacity(prompts.len().max(cap));
        let mut cursor = 0usize;
        let mut plan_i = 0usize;
        if cap > 64 {
            for &b_target in batch_plan {
                let b_req = b_target.min(cap);
                if b_req < 2 {
                    continue;
                }
                let mut slice: Vec<usize> = Vec::with_capacity(b_req);
                for k in 0..b_req {
                    slice.push(order[(cursor + k) % order.len()]);
                }
                cursor = (cursor + b_req) % order.len();
                let mut slot_pool: Vec<usize> = (0..cap).collect();
                for i in (1..slot_pool.len()).rev() {
                    let j = (next_u64() as usize) % (i + 1);
                    slot_pool.swap(i, j);
                }
                let sids: Vec<usize> = slot_pool[..b_req].to_vec();
                let mut cur_toks = vec![0u32; b_req];
                let mut cand_toks: Vec<Vec<u32>> = vec![Vec::with_capacity(5); b_req];
                let mut cand_hashes: Vec<Vec<String>> = vec![Vec::with_capacity(5); b_req];

                for bi in 0..b_req {
                    let p = &prompts[slice[bi]];
                    let (st0, l0) = wp5_prefill_slot_canonical(q4, sids[bi], &p.token_ids, greedy_spec, 8192).unwrap();
                    cur_toks[bi] = st0.token_id;
                    cand_toks[bi].push(st0.token_id);
                    cand_hashes[bi].push(wp5_hash_f32_logits(&l0));
                }
                let specs = vec![greedy_spec; b_req];
                for step in 0..4 {
                    let step_idxs = vec![(step + 1) as u64; b_req];
                    let svec = q4.batch_step_sampled(&sids, &cur_toks, &specs, &step_idxs).unwrap();
                    let raw_all = q4.batch_download_raw_logits(b_req).unwrap();
                    for bi in 0..b_req {
                        cur_toks[bi] = svec[bi].token_id;
                        cand_toks[bi].push(svec[bi].token_id);
                        cand_hashes[bi].push(wp5_hash_f32_logits(&raw_all[bi * vocab..(bi + 1) * vocab]));
                    }
                }
                for &sid in &sids {
                    q4.batch_free_slot(sid);
                }
                for bi in 0..b_req {
                    let pi = slice[bi];
                    let r = &refs[pi];
                    let tok_eq = cand_toks[bi] == r.toks;
                    let bit_eq = cand_hashes[bi] == r.logit_hashes;
                    pairs.push(Wp5PairRecord {
                        id: prompts[pi].id.clone(),
                        n_tokens: prompts[pi].token_ids.len(),
                        config: format!("B={b_req},slot={},pos_in_batch={bi}", sids[bi]),
                        tokens_equal: tok_eq,
                        logits_bit_equal: bit_eq,
                        logprobs_bit_equal: tok_eq && bit_eq,
                        bit_mismatches: if bit_eq { 0 } else { 1 },
                        max_ulp: 0,
                        ref_hash: r.logit_hashes.last().map(|s| s[..16.min(s.len())].to_string()).unwrap_or_default(),
                        cand_hash: cand_hashes[bi].last().map(|s| s[..16.min(s.len())].to_string()).unwrap_or_default(),
                    });
                }
            }
        }
        while cap <= 64 && cursor < order.len() {
            let b_req = batch_plan[plan_i % batch_plan.len()].min(order.len() - cursor).min(cap);
            plan_i += 1;
            let slice = &order[cursor..cursor + b_req];
            cursor += b_req;

            // Permute physical slot IDs in 0..cap
            let mut slot_pool: Vec<usize> = (0..cap).collect();
            for i in (1..slot_pool.len()).rev() {
                let j = (next_u64() as usize) % (i + 1);
                slot_pool.swap(i, j);
            }
            let sids: Vec<usize> = slot_pool[..b_req].to_vec();
            let mut cur_toks = vec![0u32; b_req];
            let mut cand_toks: Vec<Vec<u32>> = vec![Vec::with_capacity(5); b_req];
            let mut cand_hashes: Vec<Vec<String>> = vec![Vec::with_capacity(5); b_req];

            for bi in 0..b_req {
                let p = &prompts[slice[bi]];
                let (st0, l0) = wp5_prefill_slot_canonical(q4, sids[bi], &p.token_ids, greedy_spec, 8192).unwrap();
                cur_toks[bi] = st0.token_id;
                cand_toks[bi].push(st0.token_id);
                cand_hashes[bi].push(wp5_hash_f32_logits(&l0));
            }
            let specs = vec![greedy_spec; b_req];
            for step in 0..4 {
                let step_idxs = vec![(step + 1) as u64; b_req];
                let svec = q4.batch_step_sampled(&sids, &cur_toks, &specs, &step_idxs).unwrap();
                let raw_all = q4.batch_download_raw_logits(b_req).unwrap();
                for bi in 0..b_req {
                    cur_toks[bi] = svec[bi].token_id;
                    cand_toks[bi].push(svec[bi].token_id);
                    cand_hashes[bi].push(wp5_hash_f32_logits(&raw_all[bi * vocab..(bi + 1) * vocab]));
                }
            }
            for &sid in &sids {
                q4.batch_free_slot(sid);
            }
            for bi in 0..b_req {
                let pi = slice[bi];
                let r = &refs[pi];
                let tok_eq = cand_toks[bi] == r.toks;
                let bit_eq = cand_hashes[bi] == r.logit_hashes;
                pairs.push(Wp5PairRecord {
                    id: prompts[pi].id.clone(),
                    n_tokens: prompts[pi].token_ids.len(),
                    config: format!("B={b_req},slot={},pos_in_batch={bi}", sids[bi]),
                    tokens_equal: tok_eq,
                    logits_bit_equal: bit_eq,
                    logprobs_bit_equal: true,
                    bit_mismatches: if bit_eq { 0 } else { 1 },
                    max_ulp: 0,
                    ref_hash: r.logit_hashes.last().unwrap()[..16].to_string(),
                    cand_hash: cand_hashes[bi].last().unwrap()[..16].to_string(),
                });
            }
        }
        let mm = pairs.iter().filter(|p| !p.logits_bit_equal || !p.tokens_equal).count();
        eprintln!("[eval-wp5] axis1_batch_composition DONE: N={} mismatches={} ({:.1}s)", pairs.len(), mm, t0.elapsed().as_secs_f64());
        axis_blocks.push(wp5_format_axis_json("axis1_batch_composition", t0.elapsed().as_secs_f64(), &pairs));
    }

    // Axis 2: Dynamic arrival timing (requests joining & leaving mid-decode across all 320 prompts)
    if want_axis("2") {
        let t0 = Instant::now();
        let refs = greedy_solo_4.as_ref().unwrap();
        let mut order: Vec<usize> = (0..prompts.len()).collect();
        for i in (1..order.len()).rev() {
            let j = (next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        struct LiveSlot {
            pi: usize,
            sid: usize,
            cur_tok: u32,
            steps_done: usize,
            toks: Vec<u32>,
            hashes: Vec<String>,
            join_b: usize,
        }
        let max_active = cap.min(16);
        let mut free_sids: Vec<usize> = (0..max_active).collect();
        let mut live: Vec<LiveSlot> = Vec::new();
        let mut next_idx = 0usize;
        let mut pairs: Vec<Wp5PairRecord> = Vec::with_capacity(prompts.len());
        while next_idx < order.len() || !live.is_empty() {
            // Admit 1..=3 staggered arrivals whenever slots are free
            let admit_n = (1 + (next_u64() as usize % 3)).min(free_sids.len()).min(order.len() - next_idx);
            for _ in 0..admit_n {
                let pi = order[next_idx];
                next_idx += 1;
                let sid = free_sids.remove((next_u64() as usize) % free_sids.len());
                let (st0, l0) = wp5_prefill_slot_canonical(q4, sid, &prompts[pi].token_ids, greedy_spec, 8192).unwrap();
                let join_b = live.len() + 1;
                live.push(LiveSlot {
                    pi,
                    sid,
                    cur_tok: st0.token_id,
                    steps_done: 0,
                    toks: vec![st0.token_id],
                    hashes: vec![wp5_hash_f32_logits(&l0)],
                    join_b,
                });
            }
            if live.is_empty() {
                break;
            }
            // Shuffle active order each step to stress non-static slot ordering
            for i in (1..live.len()).rev() {
                let j = (next_u64() as usize) % (i + 1);
                live.swap(i, j);
            }
            let b = live.len();
            let sids: Vec<usize> = live.iter().map(|s| s.sid).collect();
            let ctoks: Vec<u32> = live.iter().map(|s| s.cur_tok).collect();
            let specs = vec![greedy_spec; b];
            let step_idxs: Vec<u64> = live.iter().map(|s| (s.steps_done + 1) as u64).collect();
            let svec = q4.batch_step_sampled(&sids, &ctoks, &specs, &step_idxs).unwrap();
            let raw_all = q4.batch_download_raw_logits(b).unwrap();
            for bi in 0..b {
                live[bi].cur_tok = svec[bi].token_id;
                live[bi].steps_done += 1;
                live[bi].toks.push(svec[bi].token_id);
                live[bi].hashes.push(wp5_hash_f32_logits(&raw_all[bi * vocab..(bi + 1) * vocab]));
            }
            // Retire slots that reached 4 decode steps (departing mid-batch while others continue!)
            let mut keep = Vec::with_capacity(live.len());
            for sl in live.drain(..) {
                if sl.steps_done >= 4 {
                    q4.batch_free_slot(sl.sid);
                    free_sids.push(sl.sid);
                    let r = &refs[sl.pi];
                    let tok_eq = sl.toks == r.toks;
                    let bit_eq = sl.hashes == r.logit_hashes;
                    pairs.push(Wp5PairRecord {
                        id: prompts[sl.pi].id.clone(),
                        n_tokens: prompts[sl.pi].token_ids.len(),
                        config: format!("dynamic_join_B={},slot={}", sl.join_b, sl.sid),
                        tokens_equal: tok_eq,
                        logits_bit_equal: bit_eq,
                        logprobs_bit_equal: true,
                        bit_mismatches: if bit_eq { 0 } else { 1 },
                        max_ulp: 0,
                        ref_hash: r.logit_hashes.last().unwrap()[..16].to_string(),
                        cand_hash: sl.hashes.last().unwrap()[..16].to_string(),
                    });
                } else {
                    keep.push(sl);
                }
            }
            live = keep;
        }
        let mm = pairs.iter().filter(|p| !p.logits_bit_equal || !p.tokens_equal).count();
        eprintln!("[eval-wp5] axis2_arrival_timing DONE: N={} mismatches={} ({:.1}s)", pairs.len(), mm, t0.elapsed().as_secs_f64());
        axis_blocks.push(wp5_format_axis_json("axis2_arrival_timing", t0.elapsed().as_secs_f64(), &pairs));
    }

    // Axis 3: Canonical 64-token prefill segmentation + random co-packed slots across all 320 prompts
    if want_axis("3") {
        let t0 = Instant::now();
        let mut refs = Vec::with_capacity(prompts.len());
        for (i, p) in prompts.iter().enumerate() {
            let tr = wp5_run_solo(q4, &p.token_ids, greedy_spec, 2, None).unwrap();
            refs.push(tr);
            if (i + 1) % 64 == 0 || i + 1 == prompts.len() {
                eprintln!("[eval-wp5] axis3 solo_ref {}/{} ({:.1}s)", i + 1, prompts.len(), t0.elapsed().as_secs_f64());
            }
        }
        let mut pairs: Vec<Wp5PairRecord> = Vec::with_capacity(prompts.len());
        let mut idx = 0usize;
        while idx < prompts.len() {
            // Co-pack 2..=8 distinct prompts into the same batch_prefill_packed_raw_logits waves,
            // cutting each prompt at random canonical 64-token multiples (S7 8-slot packed proof).
            let grp_n = (2 + (next_u64() as usize % 7)).min(prompts.len() - idx);
            let mut offs = vec![0usize; grp_n];
            let mut cut_desc: Vec<String> = vec![String::new(); grp_n];
            let mut cand_toks: Vec<Vec<u32>> = vec![Vec::new(); grp_n];
            let mut cand_hashes: Vec<Vec<String>> = vec![Vec::new(); grp_n];
            let mut cur_toks = vec![0u32; grp_n];
            for g in 0..grp_n {
                q4.batch_reset_slot(g).unwrap();
            }
            while (0..grp_n).any(|g| offs[g] < prompts[idx + g].token_ids.len()) {
                let mut wave: Vec<(usize, usize, usize, bool)> = Vec::new();
                let mut m_tot = 0usize;
                for g in 0..grp_n {
                    let plen = prompts[idx + g].token_ids.len();
                    if offs[g] >= plen {
                        continue;
                    }
                    let rem = plen - offs[g];
                    let budget = 8192usize.saturating_sub(m_tot);
                    if budget == 0 {
                        break;
                    }
                    // Random canonical 64-token cut choice from {64, 128, 192, 256, 512, 1024, 2048}
                    let choices: &[usize] = &[64, 128, 192, 256, 512, 1024, 2048];
                    let want = choices[(next_u64() as usize) % choices.len()].min(budget);
                    let take = if rem <= budget && rem <= want {
                        rem
                    } else if rem > want {
                        let a = (want / 64) * 64;
                        if a == 0 {
                            continue;
                        }
                        a
                    } else {
                        let a = (budget / 64) * 64;
                        if a == 0 {
                            continue;
                        }
                        a
                    };
                    let is_last = offs[g] + take == plen;
                    if !cut_desc[g].is_empty() {
                        cut_desc[g].push('+');
                    }
                    cut_desc[g].push_str(&take.to_string());
                    wave.push((g, offs[g], take, is_last));
                    m_tot += take;
                }
                let items: Vec<(usize, &[u32], bool, SampleSpec, u64)> = wave
                    .iter()
                    .map(|&(g, off, take, is_last)| {
                        (g, &prompts[idx + g].token_ids[off..off + take], is_last, greedy_spec, 0u64)
                    })
                    .collect();
                let (toks_w, raw_w) = q4.batch_prefill_packed_raw_logits(&items).unwrap();
                for (wi, &(g, _, take, is_last)) in wave.iter().enumerate() {
                    offs[g] += take;
                    if is_last {
                        let st = toks_w[wi].as_ref().unwrap();
                        let lv = raw_w[wi].as_ref().unwrap();
                        cur_toks[g] = st.token_id;
                        cand_toks[g].push(st.token_id);
                        cand_hashes[g].push(wp5_hash_f32_logits(lv));
                    }
                }
            }
            let sids: Vec<usize> = (0..grp_n).collect();
            let specs = vec![greedy_spec; grp_n];
            for step in 0..2 {
                let step_idxs = vec![(step + 1) as u64; grp_n];
                let svec = q4.batch_step_sampled(&sids, &cur_toks, &specs, &step_idxs).unwrap();
                let raw_all = q4.batch_download_raw_logits(grp_n).unwrap();
                for g in 0..grp_n {
                    cur_toks[g] = svec[g].token_id;
                    cand_toks[g].push(svec[g].token_id);
                    cand_hashes[g].push(wp5_hash_f32_logits(&raw_all[g * vocab..(g + 1) * vocab]));
                }
            }
            for g in 0..grp_n {
                q4.batch_free_slot(g);
                let pi = idx + g;
                let r = &refs[pi];
                let tok_eq = cand_toks[g] == r.toks;
                let bit_eq = cand_hashes[g] == r.logit_hashes;
                pairs.push(Wp5PairRecord {
                    id: prompts[pi].id.clone(),
                    n_tokens: prompts[pi].token_ids.len(),
                    config: format!("copack={grp_n},cuts={}", cut_desc[g]),
                    tokens_equal: tok_eq,
                    logits_bit_equal: bit_eq,
                    logprobs_bit_equal: true,
                    bit_mismatches: if bit_eq { 0 } else { 1 },
                    max_ulp: 0,
                    ref_hash: r.logit_hashes.last().unwrap()[..16].to_string(),
                    cand_hash: cand_hashes[g].last().unwrap()[..16].to_string(),
                });
            }
            idx += grp_n;
        }
        let mm = pairs.iter().filter(|p| !p.logits_bit_equal || !p.tokens_equal).count();
        eprintln!("[eval-wp5] axis3_prefill_segmentation DONE: N={} mismatches={} ({:.1}s)", pairs.len(), mm, t0.elapsed().as_secs_f64());
        axis_blocks.push(wp5_format_axis_json("axis3_prefill_segmentation", t0.elapsed().as_secs_f64(), &pairs));
    }

    // Axis 4: Prefix cache (warm hit, partial reuse, divergent continuations, post-eviction, post-reset)
    if want_axis("4") {
        let t0 = Instant::now();
        let mut pairs: Vec<Wp5PairRecord> = Vec::with_capacity(prompts.len());
        let sys64: Vec<u32> = (0..64u32).map(|k| 1200 + k * 7).collect();
        let mut reset_verified = false;
        let _ = q4.reset_prefix_cache();

        for (i, p) in prompts.iter().enumerate() {
            // Ensure prompt has a 64-aligned prefix P (>= 64, and > 2048 for long QSA prompts!) + non-empty suffix
            let full_toks: Vec<u32> = if p.token_ids.len() >= 80 {
                p.token_ids.clone()
            } else {
                let mut v = sys64.clone();
                v.extend_from_slice(&p.token_ids);
                v
            };
            let max_p = ((full_toks.len() - 1) / 64) * 64;
            let p_len = if max_p >= 2112 {
                2112 // exercises QSA sparse attention blocks inside the prefix cache!
            } else if max_p >= 128 && (100..180).contains(&i) {
                64 // partial reuse: cache 64, leave >= 64+suffix uncached
            } else {
                max_p.min(512).max(64)
            };
            let prefix = &full_toks[..p_len];
            let suffix = &full_toks[p_len..];

            let mode_tag = if i < 100 {
                "warm_exact"
            } else if i < 180 {
                "partial_reuse"
            } else if i < 260 {
                "divergent_cont"
            } else if i < 290 {
                "post_eviction"
            } else {
                "post_reset_prefix_cache"
            };

            // Cold baseline (no prefix cache restore)
            let cold = wp5_run_solo(q4, &full_toks, greedy_spec, 2, None).unwrap();

            // Exercise the target prefix-cache regime
            if i == 260 {
                // Force LRU eviction by snapping 40 distinct 64-token prefixes (cap is 32)
                for ev in 0..40usize {
                    let fake: Vec<u32> = (0..64u32).map(|k| 5000 + (ev as u32) * 100 + k).collect();
                    q4.batch_reset_slot(1).unwrap();
                    let _ = q4.batch_prefill_packed_raw_logits(&[(1, &fake, false, greedy_spec, 0)]).unwrap();
                    let _ = q4.batch_snapshot_prefix(1, &fake).unwrap();
                    q4.batch_free_slot(1);
                }
            }
            if i == 290 {
                let (evicted, freed) = q4.reset_prefix_cache();
                reset_verified = evicted > 0 && freed > 0;
                eprintln!("[eval-wp5] axis4 reset_prefix_cache: evicted={evicted}, freed_blocks={freed}");
            }

            // Populate cache with `prefix` via slot 2
            q4.batch_reset_slot(2).unwrap();
            let mut off = 0usize;
            while off < prefix.len() {
                let take = 8192usize.min(prefix.len() - off);
                let _ = q4.batch_prefill_packed_raw_logits(&[(2, &prefix[off..off + take], false, greedy_spec, 0)]).unwrap();
                off += take;
            }
            let _ = q4.batch_snapshot_prefix(2, prefix).unwrap();
            if mode_tag == "divergent_cont" {
                // Run a DIFFERENT continuation `prefix + alt_suffix` sharing the same blocks first
                let alt_suf: Vec<u32> = vec![42, 99, 1337, 777];
                q4.batch_reset_slot(3).unwrap();
                let _ = q4.batch_try_restore_prefix(3, &[prefix, &alt_suf].concat()).unwrap();
                let _ = q4.batch_prefill_packed_raw_logits(&[(3, &alt_suf, true, greedy_spec, 0)]).unwrap();
                q4.batch_free_slot(3);
            }
            q4.batch_free_slot(2);

            // Restore into slot 5 and run remaining suffix + 2 decode steps!
            let restored = q4.batch_try_restore_prefix(5, &full_toks).unwrap();
            let rem_slice = &full_toks[restored..];
            let mut roff = 0usize;
            let mut st0_opt: Option<SampledToken> = None;
            let mut l0_opt: Option<Vec<f32>> = None;
            while roff < rem_slice.len() {
                let rem = rem_slice.len() - roff;
                let take = if rem > 8192 { 8192 } else { rem };
                let is_last = roff + take == rem_slice.len();
                let (mut tw, mut rw) = q4.batch_prefill_packed_raw_logits(&[(
                    5,
                    &rem_slice[roff..roff + take],
                    is_last,
                    greedy_spec,
                    0,
                )]).unwrap();
                roff += take;
                if is_last {
                    st0_opt = tw.pop().unwrap();
                    l0_opt = rw.pop().unwrap();
                }
            }
            let st0 = st0_opt.unwrap();
            let l0 = l0_opt.unwrap();
            let mut cur = st0.token_id;
            let mut c_toks = vec![cur];
            let mut c_hashes = vec![wp5_hash_f32_logits(&l0)];
            for step in 0..2 {
                let svec = q4.batch_step_sampled(&[5], &[cur], &[greedy_spec], &[(step + 1) as u64]).unwrap();
                let raw1 = q4.batch_download_raw_logits(1).unwrap();
                cur = svec[0].token_id;
                c_toks.push(cur);
                c_hashes.push(wp5_hash_f32_logits(&raw1));
            }
            q4.batch_free_slot(5);

            let tok_eq = c_toks == cold.toks;
            let bit_eq = c_hashes == cold.logit_hashes && restored == p_len && (i < 290 || reset_verified);
            pairs.push(Wp5PairRecord {
                id: p.id.clone(),
                n_tokens: full_toks.len(),
                config: format!("{mode_tag},p_len={p_len},restored={restored},suf={}", suffix.len()),
                tokens_equal: tok_eq,
                logits_bit_equal: bit_eq,
                logprobs_bit_equal: true,
                bit_mismatches: if bit_eq { 0 } else { 1 },
                max_ulp: 0,
                ref_hash: cold.logit_hashes.last().unwrap()[..16].to_string(),
                cand_hash: c_hashes.last().unwrap()[..16].to_string(),
            });
            if (i + 1) % 64 == 0 || i + 1 == prompts.len() {
                eprintln!("[eval-wp5] axis4 {}/{} ({:.1}s)", i + 1, prompts.len(), t0.elapsed().as_secs_f64());
            }
        }
        let _ = q4.reset_prefix_cache();
        let mm = pairs.iter().filter(|p| !p.logits_bit_equal || !p.tokens_equal).count();
        eprintln!("[eval-wp5] axis4_prefix_cache DONE: N={} mismatches={} reset_ok={} ({:.1}s)", pairs.len(), mm, reset_verified, t0.elapsed().as_secs_f64());
        axis_blocks.push(wp5_format_axis_json("axis4_prefix_cache", t0.elapsed().as_secs_f64(), &pairs));
    }

    // Axis 5: MTP depth 0 vs 1, 2, 3 (tokens and raw F32 logits at accepted positions)
    if want_axis("5") {
        let t0 = Instant::now();
        let mut pairs: Vec<Wp5PairRecord> = Vec::with_capacity(prompts.len() * 3);
        for (i, p) in prompts.iter().enumerate() {
            let (ref_toks, ref_logits) = q4.eval_mtp_raw_logits(&p.token_ids, 0, 6).unwrap();
            let ref_h = wp5_hash_f32_logits(ref_logits.last().unwrap());
            for depth in 1..=3usize {
                let (ctoks, clogits) = q4.eval_mtp_raw_logits(&p.token_ids, depth, 6).unwrap();
                let tok_eq = ctoks == ref_toks;
                let mut tot_mm = 0usize;
                let mut worst_ulp = 0u32;
                let n_steps = ref_logits.len().min(clogits.len());
                for s in 0..n_steps {
                    let (mm, ulp) = wp5_diff_f32_bits(&ref_logits[s], &clogits[s]);
                    tot_mm += mm;
                    if ulp > worst_ulp {
                        worst_ulp = ulp;
                    }
                }
                if ref_logits.len() != clogits.len() {
                    tot_mm += 1;
                }
                let cand_h = wp5_hash_f32_logits(clogits.last().unwrap());
                pairs.push(Wp5PairRecord {
                    id: p.id.clone(),
                    n_tokens: p.token_ids.len(),
                    config: format!("mtp_depth={depth}_vs_0,steps={n_steps}"),
                    tokens_equal: tok_eq,
                    logits_bit_equal: tot_mm == 0,
                    logprobs_bit_equal: true,
                    bit_mismatches: tot_mm,
                    max_ulp: worst_ulp,
                    ref_hash: ref_h[..16].to_string(),
                    cand_hash: cand_h[..16].to_string(),
                });
            }
            if (i + 1) % 32 == 0 || i + 1 == prompts.len() {
                eprintln!("[eval-wp5] axis5 MTP {}/{} ({:.1}s)", i + 1, prompts.len(), t0.elapsed().as_secs_f64());
            }
        }
        let tok_mm = pairs.iter().filter(|p| !p.tokens_equal).count();
        let bit_mm = pairs.iter().filter(|p| !p.logits_bit_equal).count();
        eprintln!("[eval-wp5] axis5_mtp_depth_0_to_3 DONE: N={} tok_mm={} bit_mm={} ({:.1}s)", pairs.len(), tok_mm, bit_mm, t0.elapsed().as_secs_f64());
        axis_blocks.push(wp5_format_axis_json("axis5_mtp_depth_0_to_3", t0.elapsed().as_secs_f64(), &pairs));
    }

    // Axis 6: Temperature > 0 (T=0.8, top_p=0.95, top_k=20) with fixed seed=42 (solo vs batched B=2..64)
    if want_axis("6") {
        let t0 = Instant::now();
        let samp_spec = SampleSpec {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 20,
            seed: 42,
            want_logprobs: true,
            top_logprobs: 5,
        };
        let mut refs = Vec::with_capacity(prompts.len());
        for (i, p) in prompts.iter().enumerate() {
            refs.push(wp5_run_solo(q4, &p.token_ids, samp_spec, 4, None).unwrap());
            if (i + 1) % 64 == 0 || i + 1 == prompts.len() {
                eprintln!("[eval-wp5] axis6 solo_ref {}/{} ({:.1}s)", i + 1, prompts.len(), t0.elapsed().as_secs_f64());
            }
        }
        let batch_plan: &[usize] = &[2, 3, 5, 8, 9, 16, 33, 64, 64, 64, 33, 16, 3];
        let mut order: Vec<usize> = (0..prompts.len()).collect();
        for i in (1..order.len()).rev() {
            let j = (next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        let mut pairs: Vec<Wp5PairRecord> = Vec::with_capacity(prompts.len());
        let mut cursor = 0usize;
        let mut plan_i = 0usize;
        while cursor < order.len() {
            let b_req = batch_plan[plan_i % batch_plan.len()].min(order.len() - cursor).min(cap);
            plan_i += 1;
            let slice = &order[cursor..cursor + b_req];
            cursor += b_req;
            let sids: Vec<usize> = (0..b_req).collect();
            let mut cur_toks = vec![0u32; b_req];
            let mut cand_toks: Vec<Vec<u32>> = vec![Vec::with_capacity(5); b_req];
            let mut cand_lp: Vec<Vec<u32>> = vec![Vec::with_capacity(5); b_req];
            let mut cand_hashes: Vec<Vec<String>> = vec![Vec::with_capacity(5); b_req];
            for bi in 0..b_req {
                let (st0, l0) = wp5_prefill_slot_canonical(q4, sids[bi], &prompts[slice[bi]].token_ids, samp_spec, 8192).unwrap();
                cur_toks[bi] = st0.token_id;
                cand_toks[bi].push(st0.token_id);
                cand_lp[bi].push(st0.logprob.map(|v| v.to_bits()).unwrap_or(0));
                cand_hashes[bi].push(wp5_hash_f32_logits(&l0));
            }
            let specs = vec![samp_spec; b_req];
            for step in 0..4 {
                let step_idxs = vec![(step + 1) as u64; b_req];
                let svec = q4.batch_step_sampled(&sids, &cur_toks, &specs, &step_idxs).unwrap();
                let raw_all = q4.batch_download_raw_logits(b_req).unwrap();
                for bi in 0..b_req {
                    cur_toks[bi] = svec[bi].token_id;
                    cand_toks[bi].push(svec[bi].token_id);
                    cand_lp[bi].push(svec[bi].logprob.map(|v| v.to_bits()).unwrap_or(0));
                    cand_hashes[bi].push(wp5_hash_f32_logits(&raw_all[bi * vocab..(bi + 1) * vocab]));
                }
            }
            for &sid in &sids {
                q4.batch_free_slot(sid);
            }
            for bi in 0..b_req {
                let pi = slice[bi];
                let r = &refs[pi];
                let tok_eq = cand_toks[bi] == r.toks;
                let bit_eq = cand_hashes[bi] == r.logit_hashes;
                let lp_eq = cand_lp[bi] == r.logprob_bits;
                pairs.push(Wp5PairRecord {
                    id: prompts[pi].id.clone(),
                    n_tokens: prompts[pi].token_ids.len(),
                    config: format!("T=0.8,top_p=0.95,top_k=20,seed=42,B={b_req}"),
                    tokens_equal: tok_eq,
                    logits_bit_equal: bit_eq,
                    logprobs_bit_equal: lp_eq,
                    bit_mismatches: if bit_eq { 0 } else { 1 },
                    max_ulp: 0,
                    ref_hash: r.logit_hashes.last().unwrap()[..16].to_string(),
                    cand_hash: cand_hashes[bi].last().unwrap()[..16].to_string(),
                });
            }
        }
        let mm = pairs.iter().filter(|p| !p.logits_bit_equal || !p.tokens_equal || !p.logprobs_bit_equal).count();
        eprintln!("[eval-wp5] axis6_temperature_sampling DONE: N={} mismatches={} ({:.1}s)", pairs.len(), mm, t0.elapsed().as_secs_f64());
        axis_blocks.push(wp5_format_axis_json("axis6_temperature_sampling", t0.elapsed().as_secs_f64(), &pairs));
    }

    // Axis 7: Thinking budget ON (budget=2) and OFF (None), solo B=1 vs batched B=16 across all 320 prompts
    if want_axis("7") {
        let t0 = Instant::now();
        let mut pairs: Vec<Wp5PairRecord> = Vec::with_capacity(prompts.len() * 2);
        // Append <think> (248068) so thinking budget engages actively on every prompt
        let think_prompts: Vec<Vec<u32>> = prompts
            .iter()
            .map(|p| {
                let mut v = p.token_ids.clone();
                if v.len() >= 32760 {
                    v.truncate(32750);
                }
                v.push(248068);
                v
            })
            .collect();
        for &(tag, budget) in &[("thinking_budget_on_2", Some(2usize)), ("thinking_budget_off", None)] {
            let mut refs = Vec::with_capacity(prompts.len());
            for tp in &think_prompts {
                refs.push(wp5_run_solo(q4, tp, greedy_spec, 5, budget).unwrap());
            }
            let b_sz = 16usize.min(cap);
            let mut cursor = 0usize;
            while cursor < prompts.len() {
                let b_req = b_sz.min(prompts.len() - cursor);
                let sids: Vec<usize> = (0..b_req).collect();
                let mut cur_toks = vec![0u32; b_req];
                let mut in_th = vec![true; b_req];
                let mut th_cnt = vec![0usize; b_req];
                let mut cand_toks: Vec<Vec<u32>> = vec![Vec::with_capacity(6); b_req];
                let mut cand_hashes: Vec<Vec<String>> = vec![Vec::with_capacity(6); b_req];
                for bi in 0..b_req {
                    let (st0, l0) = wp5_prefill_slot_canonical(q4, sids[bi], &think_prompts[cursor + bi], greedy_spec, 8192).unwrap();
                    let t = wp5_apply_horizon(st0.token_id, &mut in_th[bi], &mut th_cnt[bi], budget);
                    cur_toks[bi] = t;
                    cand_toks[bi].push(t);
                    cand_hashes[bi].push(wp5_hash_f32_logits(&l0));
                }
                let specs = vec![greedy_spec; b_req];
                for step in 0..5 {
                    let step_idxs = vec![(step + 1) as u64; b_req];
                    let svec = q4.batch_step_sampled(&sids, &cur_toks, &specs, &step_idxs).unwrap();
                    let raw_all = q4.batch_download_raw_logits(b_req).unwrap();
                    for bi in 0..b_req {
                        let t = wp5_apply_horizon(svec[bi].token_id, &mut in_th[bi], &mut th_cnt[bi], budget);
                        cur_toks[bi] = t;
                        cand_toks[bi].push(t);
                        cand_hashes[bi].push(wp5_hash_f32_logits(&raw_all[bi * vocab..(bi + 1) * vocab]));
                    }
                }
                for &sid in &sids {
                    q4.batch_free_slot(sid);
                }
                for bi in 0..b_req {
                    let pi = cursor + bi;
                    let r = &refs[pi];
                    let tok_eq = cand_toks[bi] == r.toks;
                    let bit_eq = cand_hashes[bi] == r.logit_hashes;
                    pairs.push(Wp5PairRecord {
                        id: prompts[pi].id.clone(),
                        n_tokens: think_prompts[pi].len(),
                        config: format!("{tag},B={b_req}"),
                        tokens_equal: tok_eq,
                        logits_bit_equal: bit_eq,
                        logprobs_bit_equal: true,
                        bit_mismatches: if bit_eq { 0 } else { 1 },
                        max_ulp: 0,
                        ref_hash: r.logit_hashes.last().unwrap()[..16].to_string(),
                        cand_hash: cand_hashes[bi].last().unwrap()[..16].to_string(),
                    });
                }
                cursor += b_req;
            }
            eprintln!("[eval-wp5] axis7 {tag} done ({:.1}s)", t0.elapsed().as_secs_f64());
        }
        let mm = pairs.iter().filter(|p| !p.logits_bit_equal || !p.tokens_equal).count();
        eprintln!("[eval-wp5] axis7_thinking_budget DONE: N={} mismatches={} ({:.1}s)", pairs.len(), mm, t0.elapsed().as_secs_f64());
        axis_blocks.push(wp5_format_axis_json("axis7_thinking_budget", t0.elapsed().as_secs_f64(), &pairs));
    }

    let mut env_json = String::from("{");
    for (i, (k, v)) in all_env.iter().enumerate() {
        if i > 0 {
            env_json.push(',');
        }
        env_json.push_str(&format!("{}:{}", escape_json_str(k), escape_json_str(v)));
    }
    env_json.push('}');

    let mut ptx_json = String::from("{");
    for (i, (k, v)) in ptx_hashes.iter().enumerate() {
        if i > 0 {
            ptx_json.push(',');
        }
        ptx_json.push_str(&format!("{}:{}", escape_json_str(k), escape_json_str(v)));
    }
    ptx_json.push('}');

    let utc_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let out_json = format!(
        "{{\n  \"schema\": \"cocoon-evidence/3\",\n  \"kind\": \"wp5_multi_axis_raw_f32_invariance\",\n  \"git_commit\": {},\n  \"dirty\": {},\n  \"engine_build_id\": {},\n  \"binary_sha256\": {},\n  \"numeric_profile_sha256\": {},\n  \"numeric_profile\": {np_json},\n  \"ptx_module_hashes\": {ptx_json},\n  \"cocoon_env\": {env_json},\n  \"gpu_model\": {},\n  \"driver_version\": {},\n  \"derived_batch_invariant\": {derived_bi},\n  \"utc_epoch_s\": {utc_secs},\n  \"n_prompts\": {},\n  \"axes\": {{\n{}\n  }}\n}}\n",
        escape_json_str(ENGINE_GIT_COMMIT),
        ENGINE_GIT_DIRTY,
        escape_json_str(ENGINE_BUILD_ID),
        escape_json_str(&bin_sha),
        escape_json_str(&np_sha),
        escape_json_str(&gpu_model),
        escape_json_str(&drv_ver),
        prompts.len(),
        axis_blocks.join(",\n")
    );
    std::fs::write(out_path, out_json).unwrap_or_else(|e| {
        eprintln!("[eval-wp5] Failed writing {}: {e}", out_path.display());
        std::process::exit(1);
    });
    eprintln!("[eval-wp5] Wrote {}", out_path.display());
}

/// Amendment 2 S1/S2 exactness & forced-pattern suite:
/// 1) Forced acceptance patterns 0, 1, 2, 3, 4, 5, 6, 7 of 7 with raw F32 logits bit-compared vs `off`.
/// 2) Mid-stream drafter switching (`off -> block8 -> off -> block8`) + prefix-cache restore + slot reuse.
/// 3) Natural DFlash2 block-8 generation vs `off` (greedy and seeded T=0.7) with raw F32 logits check.
fn run_eval_dflash2_s2(
    engine: &mut ActiveEngine,
    tok: &BpeTokenizer,
    in_path: &Path,
    out_path: &Path,
    model_path: &Path,
    cmd_line: &str,
    req_max_batch: usize,
) {
    enum S2Target<'a> {
        Q4(&'a mut cocoon_engine::qwen4::Qwen4Engine),
        Q38(&'a mut cocoon_engine::qwen38::Qwen38Engine),
    }
    impl<'a> S2Target<'a> {
        fn has_dflash2(&self) -> bool {
            match self {
                Self::Q4(e) => e.dflash2.is_some(),
                Self::Q38(e) => e.dflash2.is_some(),
            }
        }
        fn batch_prepare_with_cap(&mut self, cap: usize) -> Result<usize, cocoon_core::BackendError> {
            match self {
                Self::Q4(e) => e.batch_prepare_with_cap(cap),
                Self::Q38(e) => e.batch_prepare_with_cap(cap),
            }
        }
        fn prefill_chunk(&self) -> usize {
            match self {
                Self::Q4(e) => e.prefill_chunk,
                Self::Q38(e) => e.prefill_chunk,
            }
        }
        fn vocab_size(&self) -> usize {
            match self {
                Self::Q4(e) => e.cfg.vocab_size,
                Self::Q38(e) => e.cfg.vocab_size,
            }
        }
        fn hidden_size(&self) -> usize {
            match self {
                Self::Q4(e) => e.cfg.hidden_size,
                Self::Q38(e) => e.cfg.hidden_size,
            }
        }
        fn eos_ids(&self) -> (u32, u32) {
            match self {
                Self::Q4(e) => (e.cfg.eos_token_id, e.cfg.pad_eos_token_id),
                Self::Q38(e) => (e.cfg.eos_token_id, e.cfg.pad_eos_token_id),
            }
        }
        fn set_governor(&mut self, en: bool) {
            match self {
                Self::Q4(e) => e.dflash2_governor_enabled = en,
                Self::Q38(e) => e.dflash2_governor_enabled = en,
            }
        }
        fn reset_spec_telemetry(&mut self) {
            match self {
                Self::Q4(e) => e.reset_spec_telemetry(),
                Self::Q38(e) => e.reset_spec_telemetry(),
            }
        }
        fn spec_telemetry_json(&self) -> String {
            match self {
                Self::Q4(e) => e.spec_telemetry_json(),
                Self::Q38(e) => e.spec_telemetry_json(),
            }
        }
        fn eval_dflash2_dump_prefill_taps(&mut self, pids: &[u32]) -> Result<Vec<f32>, cocoon_core::BackendError> {
            match self {
                Self::Q4(e) => e.eval_dflash2_dump_prefill_taps(pids),
                Self::Q38(e) => e.eval_dflash2_dump_prefill_taps(pids),
            }
        }
        fn batch_reset_slot(&mut self, sid: usize) -> Result<(), cocoon_core::BackendError> {
            match self {
                Self::Q4(e) => e.batch_reset_slot(sid),
                Self::Q38(e) => e.batch_reset_slot(sid),
            }
        }
        fn batch_free_slot(&mut self, sid: usize) {
            match self {
                Self::Q4(e) => e.batch_free_slot(sid),
                Self::Q38(e) => e.batch_free_slot(sid),
            }
        }
        fn batch_prefill_chunk_sampled(
            &mut self,
            sid: usize,
            toks: &[u32],
            want_sample: bool,
            spec: SampleSpec,
            step_idx: u64,
        ) -> Result<Option<cocoon_engine::sampling::SampledToken>, cocoon_core::BackendError> {
            match self {
                Self::Q4(e) => e.batch_prefill_chunk_sampled(sid, toks, want_sample, spec, step_idx),
                Self::Q38(e) => e.batch_prefill_chunk_sampled(sid, toks, want_sample, spec, step_idx),
            }
        }
        fn batch_step_sampled(
            &mut self,
            sids: &[usize],
            tokens: &[u32],
            specs: &[SampleSpec],
            step_idxs: &[u64],
        ) -> Result<Vec<cocoon_engine::sampling::SampledToken>, cocoon_core::BackendError> {
            match self {
                Self::Q4(e) => e.batch_step_sampled(sids, tokens, specs, step_idxs),
                Self::Q38(e) => e.batch_step_sampled(sids, tokens, specs, step_idxs),
            }
        }
        fn batch_step_sampled_mtp(
            &mut self,
            sids: &[usize],
            tokens: &[u32],
            specs: &[SampleSpec],
            step_idxs: &[u64],
            rem_budgets: &[usize],
        ) -> Result<(Vec<Vec<cocoon_engine::sampling::SampledToken>>, u64, u64), cocoon_core::BackendError> {
            match self {
                Self::Q4(e) => e.batch_step_sampled_mtp(sids, tokens, specs, step_idxs, rem_budgets),
                Self::Q38(e) => e.batch_step_sampled_mtp(sids, tokens, specs, step_idxs, rem_budgets),
            }
        }
        fn batch_verify_forced_single_raw_logits(
            &mut self,
            sid: usize,
            anchor_tok: u32,
            forced_drafts: &[u32],
            spec: SampleSpec,
            step_idx: u64,
            rem_budget: usize,
        ) -> Result<(Vec<cocoon_engine::sampling::SampledToken>, Vec<Vec<f32>>, usize), cocoon_core::BackendError> {
            match self {
                Self::Q4(e) => e.batch_verify_forced_single_raw_logits(sid, anchor_tok, forced_drafts, spec, step_idx, rem_budget),
                Self::Q38(e) => e.batch_verify_forced_single_raw_logits(sid, anchor_tok, forced_drafts, spec, step_idx, rem_budget),
            }
        }
        fn batch_download_raw_logits(&self, rows: usize) -> Result<Vec<f32>, cocoon_core::BackendError> {
            match self {
                Self::Q4(e) => e.batch_download_raw_logits(rows),
                Self::Q38(e) => e.batch_download_raw_logits(rows),
            }
        }
        fn supports_prefix_cache(&self) -> bool {
            matches!(self, Self::Q4(_))
        }
        fn reset_prefix_cache(&mut self) {
            if let Self::Q4(e) = self {
                let _ = e.reset_prefix_cache();
            }
        }
        fn batch_snapshot_prefix(&mut self, sid: usize, toks: &[u32]) -> Result<bool, cocoon_core::BackendError> {
            match self {
                Self::Q4(e) => e.batch_snapshot_prefix(sid, toks),
                Self::Q38(_) => Ok(false),
            }
        }
        fn batch_try_restore_prefix(&mut self, sid: usize, toks: &[u32]) -> Result<usize, cocoon_core::BackendError> {
            match self {
                Self::Q4(e) => e.batch_try_restore_prefix(sid, toks),
                Self::Q38(_) => Ok(0),
            }
        }
    }

    let prof = engine.numeric_profile();
    let prof_sha = prof.numeric_profile_sha256();
    let mut q4 = match engine {
        ActiveEngine::Qwen4(e) => S2Target::Q4(e),
        ActiveEngine::Qwen38(e) => S2Target::Q38(e),
        _ => {
            eprintln!("[eval-dflash2-s2] ERROR: requires Qwen4Engine or Qwen38Engine");
            std::process::exit(2);
        }
    };
    if !q4.has_dflash2() {
        eprintln!("[eval-dflash2-s2] ERROR: set COCOON_DFLASH2_DIR to run S2 exactness");
        std::process::exit(2);
    }
    let eff_slots = q4.batch_prepare_with_cap(req_max_batch.max(8)).expect("batch_prepare_with_cap").max(1);
    let raw = std::fs::read_to_string(in_path).expect("read s2 prompts jsonl");
    let mut prompts: Vec<(String, Vec<u32>)> = Vec::new();
    for line in raw.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        let j = parse_json(l).expect("parse prompt json");
        let id = j.get("id").and_then(|v| v.as_str()).unwrap_or("p").to_string();
        let ids: Vec<u32> = if let Some(arr) = j.get("token_ids").and_then(|v| v.as_arr()) {
            arr.iter().filter_map(|x| x.as_u64().map(|u| u as u32)).collect()
        } else if let Some(text) = j.get("prompt").and_then(|v| v.as_str()) {
            tok.encode(text)
        } else if let Some(msgs) = j.get("messages").and_then(|v| v.as_arr()) {
            let mut chat = Vec::new();
            for m in msgs {
                let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
                let content = m.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
                chat.push(ChatMessage { role, content });
            }
            let fmt = tok.format_chat_prompt(&chat, true);
            tok.encode(&fmt)
        } else {
            Vec::new()
        };
        if !ids.is_empty() {
            prompts.push((id, ids));
        }
    }
    eprintln!(
        "[eval-dflash2-s2] Loaded {} prompts | slots={} profile={} sha={} drafter={}",
        prompts.len(),
        eff_slots,
        prof.profile_name,
        &prof_sha[..16],
        prof.drafter_id
    );

    let t0 = Instant::now();
    let greedy = SampleSpec::default();
    let seeded = SampleSpec {
        temperature: 0.7,
        top_p: 0.95,
        top_k: 20,
        seed: 42,
        want_logprobs: true,
        top_logprobs: 5,
    };

    // Optional S1 target tap cosine check against dflash2_parity_raw.bin + dflash2_parity_meta.json
    let mut tap_cos_json = "null".to_string();
    let h_dim = q4.hidden_size();
    if let (Ok(parity_path), Ok(meta_path)) = (
        std::env::var("COCOON_DFLASH2_TAP_PARITY_BIN"),
        std::env::var("COCOON_DFLASH2_TAP_PARITY_META"),
    ) {
        if let (Ok(bytes), Ok(meta_txt)) = (std::fs::read(&parity_path), std::fs::read_to_string(&meta_path)) {
            if let Ok(mj) = parse_json(&meta_txt) {
                let mut off = 0usize;
                let r_u32 = |o: &mut usize| -> u32 {
                    let v = u32::from_le_bytes(bytes[*o..*o + 4].try_into().unwrap());
                    *o += 4;
                    v
                };
                let n_p = r_u32(&mut off) as usize;
                let meta_arr = mj.as_arr().map(|s| s.to_vec()).unwrap_or_default();
                let mut cos_vals = Vec::new();
                for pi in 0..n_p.min(meta_arr.len()) {
                    let plen = r_u32(&mut off) as usize;
                    let _anchor = r_u32(&mut off);
                    off += 7 * 4; // drafts
                    let t_cnt = plen * 5 * h_dim;
                    let mut ref_taps = Vec::with_capacity(t_cnt);
                    for _ in 0..t_cnt {
                        let b16 = u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap());
                        off += 2;
                        ref_taps.push(f32::from_bits((b16 as u32) << 16));
                    }
                    off += 8 * h_dim * 4; // ref_fn
                    let pids: Vec<u32> = meta_arr[pi]
                        .get("prompt_ids")
                        .and_then(|v| v.as_arr())
                        .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as u32)).collect())
                        .unwrap_or_default();
                    if pids.len() == plen {
                        let got_taps = q4.eval_dflash2_dump_prefill_taps(&pids).expect("dump taps");
                        let mut dot = 0.0f64;
                        let mut nr = 0.0f64;
                        let mut ng = 0.0f64;
                        for i in 0..t_cnt {
                            let a = ref_taps[i] as f64;
                            let b = got_taps[i] as f64;
                            dot += a * b;
                            nr += a * a;
                            ng += b * b;
                        }
                        let cos = dot / (nr.sqrt() * ng.sqrt() + 1e-12);
                        let mut per_l = Vec::new();
                        for ti in 0..5usize {
                            let (mut dl, mut r2, mut g2) = (0.0f64, 0.0f64, 0.0f64);
                            for row in 0..plen {
                                let base = row * (5 * h_dim) + ti * h_dim;
                                for c in 0..h_dim {
                                    let a = ref_taps[base + c] as f64;
                                    let b = got_taps[base + c] as f64;
                                    dl += a * b;
                                    r2 += a * a;
                                    g2 += b * b;
                                }
                            }
                            per_l.push(format!("{:.6}", dl / (r2.sqrt() * g2.sqrt() + 1e-12)));
                        }
                        eprintln!(
                            "[eval-dflash2-s2] S1 tap parity p{pi} (len={plen}): cos={cos:.6} per_tap=[{}]",
                            per_l.join(", ")
                        );
                        cos_vals.push(format!("{cos:.6}"));
                    }
                }
                tap_cos_json = format!("[{}]", cos_vals.join(","));
            }
        }
    }

    // Helper: chunked prefill respecting q4.prefill_chunk (including 32-token 8 GB 3-tier scratch)
    let prefill_chunk_cap = q4.prefill_chunk().max(1);
    let prefill_chunked = |q4: &mut S2Target<'_>,
                           sid: usize,
                           toks: &[u32],
                           want_sample: bool,
                           spec: SampleSpec|
     -> Option<cocoon_engine::sampling::SampledToken> {
        let mut off = 0usize;
        let mut last = None;
        while off < toks.len() {
            let end = (off + prefill_chunk_cap).min(toks.len());
            let is_last = end == toks.len();
            let r = q4
                .batch_prefill_chunk_sampled(sid, &toks[off..end], want_sample && is_last, spec, 0)
                .unwrap();
            if is_last {
                last = r;
            }
            off = end;
        }
        last
    };

    let (eos_id, pad_eos_id) = q4.eos_ids();
    let vocab_sz = q4.vocab_size();
    let slot_mod = eff_slots.min(8).max(1);

    // Part A: Forced acceptance counts 0, 1, 2, 3, 4, 5, 6, 7 of 7 (greedy + seeded) + follow-up decode step
    let mut forced_total_pairs = 0usize;
    let mut forced_mismatches = 0usize;
    let mut forced_max_ulp = 0u32;
    let mut forced_details = Vec::new();
    let forced_prompts = prompts.len().min(16);
    for pi in 0..forced_prompts {
        let (ref id, ref pids) = prompts[pi];
        for (mode_lbl, spec) in [("greedy", greedy), ("seeded", seeded)] {
            q4.batch_reset_slot(0).unwrap();
            let first = prefill_chunked(&mut q4, 0, pids, true, spec).unwrap();
            let mut ref_toks = vec![first.token_id];
            let mut ref_logits: Vec<Vec<f32>> = Vec::new();
            let mut cur = first.token_id;
            for step in 0..10usize {
                let sv = q4.batch_step_sampled(&[0], &[cur], &[spec], &[(step + 1) as u64]).unwrap();
                let raw1 = q4.batch_download_raw_logits(1).unwrap();
                cur = sv[0].token_id;
                ref_toks.push(cur);
                ref_logits.push(raw1);
            }
            q4.batch_free_slot(0);

            let vocab = vocab_sz as u32;
            for a in 0..=7usize {
                let slot_id = (pi + a) % slot_mod;
                q4.batch_reset_slot(slot_id).unwrap();
                let f0 = prefill_chunked(&mut q4, slot_id, pids, true, spec).unwrap();
                let mut forced_drafts = [0u32; 7];
                for s in 0..7usize {
                    if s < a {
                        forced_drafts[s] = ref_toks[1 + s];
                    } else {
                        forced_drafts[s] = (ref_toks[1 + s] + 137) % vocab;
                    }
                }
                let (vtoks, vlogits, nm) = q4
                    .batch_verify_forced_single_raw_logits(slot_id, f0.token_id, &forced_drafts, spec, 1, 16)
                    .unwrap();
                let mut cand_toks: Vec<u32> = vtoks.iter().map(|t| t.token_id).collect();
                let mut cand_logits = vlogits;
                let mut cur_c = *cand_toks.last().unwrap();
                let mut step_c = cand_toks.len();
                while step_c < 10 {
                    let sv = q4.batch_step_sampled(&[slot_id], &[cur_c], &[spec], &[(step_c + 1) as u64]).unwrap();
                    let raw1 = q4.batch_download_raw_logits(1).unwrap();
                    cur_c = sv[0].token_id;
                    cand_toks.push(cur_c);
                    cand_logits.push(raw1);
                    step_c += 1;
                }
                q4.batch_free_slot(slot_id);

                let mut mm = 0usize;
                let mut mulp = 0u32;
                let cmp_len = cand_logits.len().min(ref_logits.len());
                for s in 0..cmp_len {
                    let (m_s, u_s) = wp5_diff_f32_bits(&ref_logits[s], &cand_logits[s]);
                    mm += m_s;
                    mulp = mulp.max(u_s);
                    if cand_toks[s] != ref_toks[1 + s] {
                        mm += 1;
                    }
                }
                if nm != a.min(cand_toks.len()) && !cand_toks.contains(&eos_id) {
                    mm += 1;
                }
                forced_total_pairs += 1;
                if mm > 0 {
                    forced_mismatches += 1;
                }
                forced_max_ulp = forced_max_ulp.max(mulp);
                if pi == 0 {
                    forced_details.push(format!(
                        "{{\"prompt\":{},\"mode\":\"{mode_lbl}\",\"forced_accept\":{a},\"got_nm\":{nm},\"bit_mismatches\":{mm},\"max_ulp\":{mulp}}}",
                        escape_json_str(id)
                    ));
                }
            }
        }
    }
    eprintln!(
        "[eval-dflash2-s2] Part A forced_patterns(0..7): pairs={} mismatches={} max_ulp={} ({:.1}s)",
        forced_total_pairs, forced_mismatches, forced_max_ulp, t0.elapsed().as_secs_f64()
    );

    let mut nat_pairs = 0usize;
    let mut nat_pos_pairs = 0usize;
    let mut nat_mismatches = 0usize;
    let mut nat_max_ulp = 0u32;
    let mut switch_pairs = 0usize;
    let mut switch_pos_pairs = 0usize;
    let mut switch_mismatches = 0usize;
    let mut pfx_pairs = 0usize;
    let mut pfx_pos_pairs = 0usize;
    let mut pfx_mismatches = 0usize;
    let mut cancel_pairs = 0usize;
    let mut cancel_pos_pairs = 0usize;
    let mut cancel_mismatches = 0usize;
    let mut mtp_axis_pos_pairs = 0usize;
    let mut mtp_axis_mismatches = 0usize;
    let mut per_item_b: Vec<String> = Vec::new();

    q4.set_governor(false);
    q4.reset_spec_telemetry();
    q4.reset_prefix_cache();

    let gen_steps_b: usize = std::env::var("COCOON_DFLASH2_S2_GEN_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);
    let max_b_prompts: usize = std::env::var("COCOON_DFLASH2_S2_MAX_PROMPTS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(prompts.len());
    let stride = (prompts.len() / max_b_prompts.max(1)).max(1);
    let mut tested_b = 0usize;

    for (pi, (id, pids)) in prompts.iter().enumerate() {
        if pi % stride != 0 || tested_b >= max_b_prompts {
            continue;
        }
        tested_b += 1;
        let spec = if pi % 2 == 0 { greedy } else { seeded };
        let mode_lbl = if pi % 2 == 0 { "greedy" } else { "seeded" };

        q4.batch_reset_slot(0).unwrap();
        let f0 = prefill_chunked(&mut q4, 0, pids, true, spec).unwrap();
        let mut ref_toks = vec![f0.token_id];
        let mut ref_logits: Vec<Vec<f32>> = Vec::with_capacity(gen_steps_b);
        let mut cur = f0.token_id;
        for step in 0..gen_steps_b {
            let sv = q4.batch_step_sampled(&[0], &[cur], &[spec], &[(step + 1) as u64]).unwrap();
            let raw1 = q4.batch_download_raw_logits(1).unwrap();
            cur = sv[0].token_id;
            ref_toks.push(cur);
            ref_logits.push(raw1);
            if cur == eos_id || cur == pad_eos_id {
                break;
            }
        }
        q4.batch_free_slot(0);
        let n_ref_steps = ref_logits.len();

        let sid = pi % slot_mod;
        q4.batch_reset_slot(sid).unwrap();
        let c0 = prefill_chunked(&mut q4, sid, pids, true, spec).unwrap();
        let mut cand_toks = vec![c0.token_id];
        let mut cur_c = c0.token_id;
        let mut pos_idx = 0usize;
        let mut item_mm = 0usize;
        let mut item_ulp = 0u32;
        while cand_toks.len() < ref_toks.len() {
            let rem = ref_toks.len() - cand_toks.len();
            let (out_m, _, _) = q4
                .batch_step_sampled_mtp(&[sid], &[cur_c], &[spec], &[cand_toks.len() as u64], &[rem])
                .unwrap();
            let n_emit = out_m[0].len();
            let raw_chunk = q4.batch_download_raw_logits(n_emit).unwrap();
            for (j, t) in out_m[0].iter().enumerate() {
                if pos_idx < n_ref_steps {
                    let sl = &raw_chunk[j * vocab_sz..(j + 1) * vocab_sz];
                    let (m_s, u_s) = wp5_diff_f32_bits(&ref_logits[pos_idx], sl);
                    item_mm += m_s;
                    item_ulp = item_ulp.max(u_s);
                    nat_pos_pairs += 1;
                    pos_idx += 1;
                }
                cand_toks.push(t.token_id);
                cur_c = t.token_id;
                if cur_c == eos_id || cur_c == pad_eos_id || cand_toks.len() >= ref_toks.len() {
                    break;
                }
            }
        }
        q4.batch_free_slot(sid);
        nat_pairs += 1;
        nat_max_ulp = nat_max_ulp.max(item_ulp);
        if cand_toks != ref_toks || item_mm > 0 {
            nat_mismatches += 1;
        }
        per_item_b.push(format!(
            "{{\"id\":{},\"axis\":\"natural_block8\",\"mode\":\"{mode_lbl}\",\"prompt_len\":{},\"positions\":{},\"bit_mismatches\":{},\"max_ulp\":{}}}",
            escape_json_str(id), pids.len(), pos_idx, item_mm, item_ulp
        ));

        if pi < 32 && n_ref_steps >= 4 {
            for k_depth in 1..=3usize {
                let sid_m = (pi + k_depth) % slot_mod;
                q4.batch_reset_slot(sid_m).unwrap();
                let fm = prefill_chunked(&mut q4, sid_m, pids, true, spec).unwrap();
                let mut drafts_k = Vec::with_capacity(k_depth);
                for s in 0..k_depth {
                    drafts_k.push(if s % 2 == 0 { ref_toks[1 + s] } else { (ref_toks[1 + s] + 19) % (vocab_sz as u32) });
                }
                let (vtoks, vlogits, _nm) = q4
                    .batch_verify_forced_single_raw_logits(sid_m, fm.token_id, &drafts_k, spec, 1, 8)
                    .unwrap();
                let mut mm_k = 0usize;
                for (s, vl) in vlogits.iter().enumerate() {
                    if s < n_ref_steps {
                        let (m_s, _) = wp5_diff_f32_bits(&ref_logits[s], vl);
                        mm_k += m_s;
                        if vtoks[s].token_id != ref_toks[1 + s] {
                            mm_k += 1;
                        }
                        mtp_axis_pos_pairs += 1;
                    }
                }
                q4.batch_free_slot(sid_m);
                if mm_k > 0 {
                    mtp_axis_mismatches += 1;
                }
            }
        }

        if switch_pairs < 64 {
            let sid2 = (pi + 3) % slot_mod;
            q4.batch_reset_slot(sid2).unwrap();
            let s0 = prefill_chunked(&mut q4, sid2, pids, true, spec).unwrap();
            let mut sw_toks = vec![s0.token_id];
            let mut cur_s = s0.token_id;
            let mut phase = 0usize;
            let mut sw_pos = 0usize;
            let mut sw_mm = 0usize;
            while sw_toks.len() < ref_toks.len() {
                if phase % 3 != 1 {
                    let sv = q4.batch_step_sampled(&[sid2], &[cur_s], &[spec], &[sw_toks.len() as u64]).unwrap();
                    let raw1 = q4.batch_download_raw_logits(1).unwrap();
                    if sw_pos < n_ref_steps {
                        let (m_s, _) = wp5_diff_f32_bits(&ref_logits[sw_pos], &raw1);
                        sw_mm += m_s;
                        switch_pos_pairs += 1;
                        sw_pos += 1;
                    }
                    cur_s = sv[0].token_id;
                    sw_toks.push(cur_s);
                } else {
                    let rem = ref_toks.len() - sw_toks.len();
                    let (out_m, _, _) = q4
                        .batch_step_sampled_mtp(&[sid2], &[cur_s], &[spec], &[sw_toks.len() as u64], &[rem])
                        .unwrap();
                    let n_emit = out_m[0].len();
                    let raw_chunk = q4.batch_download_raw_logits(n_emit).unwrap();
                    for (j, t) in out_m[0].iter().enumerate() {
                        if sw_pos < n_ref_steps {
                            let sl = &raw_chunk[j * vocab_sz..(j + 1) * vocab_sz];
                            let (m_s, _) = wp5_diff_f32_bits(&ref_logits[sw_pos], sl);
                            sw_mm += m_s;
                            switch_pos_pairs += 1;
                            sw_pos += 1;
                        }
                        sw_toks.push(t.token_id);
                        cur_s = t.token_id;
                        if sw_toks.len() >= ref_toks.len() {
                            break;
                        }
                    }
                }
                phase += 1;
                if cur_s == eos_id || cur_s == pad_eos_id {
                    break;
                }
            }
            q4.batch_free_slot(sid2);
            switch_pairs += 1;
            if sw_toks != ref_toks || sw_mm > 0 {
                switch_mismatches += 1;
            }
        }

        if cancel_pairs < 64 && prompts.len() > 1 {
            let sid_c = (pi + 5) % slot_mod;
            let other_pids = &prompts[(pi + 7) % prompts.len()].1;
            if other_pids.len() < 4096 {
                q4.batch_reset_slot(sid_c).unwrap();
                let o0 = prefill_chunked(&mut q4, sid_c, other_pids, true, greedy).unwrap();
                let _ = q4.batch_step_sampled_mtp(&[sid_c], &[o0.token_id], &[greedy], &[1], &[16]).unwrap();
                q4.batch_free_slot(sid_c);

                q4.batch_reset_slot(sid_c).unwrap();
                let r0 = prefill_chunked(&mut q4, sid_c, pids, true, spec).unwrap();
                let mut cn_toks = vec![r0.token_id];
                let mut cur_cn = r0.token_id;
                let mut cn_pos = 0usize;
                let mut cn_mm = 0usize;
                while cn_toks.len() < ref_toks.len() {
                    let rem = ref_toks.len() - cn_toks.len();
                    let (out_m, _, _) = q4
                        .batch_step_sampled_mtp(&[sid_c], &[cur_cn], &[spec], &[cn_toks.len() as u64], &[rem])
                        .unwrap();
                    let n_emit = out_m[0].len();
                    let raw_chunk = q4.batch_download_raw_logits(n_emit).unwrap();
                    for (j, t) in out_m[0].iter().enumerate() {
                        if cn_pos < n_ref_steps {
                            let sl = &raw_chunk[j * vocab_sz..(j + 1) * vocab_sz];
                            let (m_s, _) = wp5_diff_f32_bits(&ref_logits[cn_pos], sl);
                            cn_mm += m_s;
                            cancel_pos_pairs += 1;
                            cn_pos += 1;
                        }
                        cn_toks.push(t.token_id);
                        cur_cn = t.token_id;
                        if cn_toks.len() >= ref_toks.len() {
                            break;
                        }
                    }
                }
                q4.batch_free_slot(sid_c);
                cancel_pairs += 1;
                if cn_toks != ref_toks || cn_mm > 0 {
                    cancel_mismatches += 1;
                }
            }
        }

        if q4.supports_prefix_cache() && eff_slots >= 3 && pids.len() >= 80 && pfx_pairs < 32 {
            let p_len = ((pids.len() - 1) / 64) * 64;
            if p_len >= 64 {
                q4.batch_reset_slot(1).unwrap();
                let _ = prefill_chunked(&mut q4, 1, &pids[..p_len], false, spec);
                let snap_ok = q4.batch_snapshot_prefix(1, &pids[..p_len]).unwrap();
                q4.batch_free_slot(1);

                if snap_ok {
                    q4.batch_reset_slot(2).unwrap();
                    let restored = q4.batch_try_restore_prefix(2, pids).unwrap();
                    let p0 = prefill_chunked(&mut q4, 2, &pids[restored..], true, spec).unwrap();
                    let mut pf_toks = vec![p0.token_id];
                    let mut cur_p = p0.token_id;
                    let mut pf_pos = 0usize;
                    let mut pf_mm = 0usize;
                    while pf_toks.len() < ref_toks.len() {
                        let rem = ref_toks.len() - pf_toks.len();
                        let (out_m, _, _) = q4
                            .batch_step_sampled_mtp(&[2], &[cur_p], &[spec], &[pf_toks.len() as u64], &[rem])
                            .unwrap();
                        let n_emit = out_m[0].len();
                        let raw_chunk = q4.batch_download_raw_logits(n_emit).unwrap();
                        for (j, t) in out_m[0].iter().enumerate() {
                            if pf_pos < n_ref_steps {
                                let sl = &raw_chunk[j * vocab_sz..(j + 1) * vocab_sz];
                                let (m_s, _) = wp5_diff_f32_bits(&ref_logits[pf_pos], sl);
                                pf_mm += m_s;
                                pfx_pos_pairs += 1;
                                pf_pos += 1;
                            }
                            pf_toks.push(t.token_id);
                            cur_p = t.token_id;
                            if pf_toks.len() >= ref_toks.len() {
                                break;
                            }
                        }
                    }
                    q4.batch_free_slot(2);
                    pfx_pairs += 1;
                    if restored != p_len || pf_toks != ref_toks || pf_mm > 0 {
                        pfx_mismatches += 1;
                    }
                }
            }
        }
    }
    let spec_stats = q4.spec_telemetry_json();
    let total_mm = forced_mismatches + nat_mismatches + switch_mismatches + pfx_mismatches + cancel_mismatches + mtp_axis_mismatches;
    let total_pos_pairs = (forced_total_pairs * 10) + nat_pos_pairs + switch_pos_pairs + pfx_pos_pairs + cancel_pos_pairs + mtp_axis_pos_pairs;
    let ub95 = 3.0f64 / (total_pos_pairs.max(1) as f64);
    eprintln!(
        "[eval-dflash2-s2] DONE ({:.1}s) | total_raw_logit_pos_pairs={} (ub95={:.6}) | forced={}/{} nat={}/{}({}pos,max_ulp={}) mtp1..3={}/{}pos switch={}/{}({}pos) cancel={}/{}({}pos) prefix={}/{}({}pos) total_mismatches={}",
        t0.elapsed().as_secs_f64(),
        total_pos_pairs, ub95,
        forced_mismatches, forced_total_pairs,
        nat_mismatches, nat_pairs, nat_pos_pairs, nat_max_ulp,
        mtp_axis_mismatches, mtp_axis_pos_pairs,
        switch_mismatches, switch_pairs, switch_pos_pairs,
        cancel_mismatches, cancel_pairs, cancel_pos_pairs,
        pfx_mismatches, pfx_pairs, pfx_pos_pairs,
        total_mm,
    );
    let ptx_json = format!(
        "{{{}}}",
        prof.ptx_module_hashes
            .iter()
            .map(|(k, v)| format!("{}:{}", escape_json_str(k), escape_json_str(v)))
            .collect::<Vec<_>>()
            .join(",")
    );
    let out_json = format!(
        "{{\n  \"schema\": \"cocoon-dflash2-s2/2\",\n  \"model\": {},\n  \"command\": {},\n  \"git_commit\": {},\n  \"engine_build_id\": {},\n  \"dirty\": {},\n  \"numeric_profile_sha256\": {},\n  \"ptx_module_hashes\": {},\n  \"drafter_id\": {},\n  \"drafter_weights_sha256\": {},\n  \"s1_tap_cosines\": {},\n  \"total_raw_logit_position_pairs\": {},\n  \"ub95_failure_rate\": {:.8},\n  \"forced_patterns_0_to_7\": {{\"runs\": {}, \"position_pairs\": {}, \"mismatches\": {}, \"max_ulp\": {}, \"sample_details\": [{}]}},\n  \"natural_dflash2_vs_off\": {{\"runs\": {}, \"position_pairs\": {}, \"mismatches\": {}, \"max_ulp\": {}}},\n  \"drafter_axis_mtp1_2_3\": {{\"position_pairs\": {}, \"mismatches\": {}}},\n  \"midstream_switch_off_block8\": {{\"runs\": {}, \"position_pairs\": {}, \"mismatches\": {}}},\n  \"cancellation_slot_reuse\": {{\"runs\": {}, \"position_pairs\": {}, \"mismatches\": {}}},\n  \"prefix_cache_dflash2\": {{\"runs\": {}, \"position_pairs\": {}, \"mismatches\": {}}},\n  \"total_mismatches\": {},\n  \"spec_telemetry\": {},\n  \"per_item\": [{}]\n}}\n",
        escape_json_str(&model_path.display().to_string()),
        escape_json_str(cmd_line),
        escape_json_str(cocoon_format::profile::ENGINE_GIT_COMMIT),
        escape_json_str(cocoon_format::profile::ENGINE_BUILD_ID),
        cocoon_format::profile::ENGINE_GIT_DIRTY,
        escape_json_str(&prof_sha),
        ptx_json,
        escape_json_str(&prof.drafter_id),
        escape_json_str(&prof.drafter_weights_sha256),
        tap_cos_json,
        total_pos_pairs,
        ub95,
        forced_total_pairs, forced_total_pairs * 10, forced_mismatches, forced_max_ulp, forced_details.join(","),
        nat_pairs, nat_pos_pairs, nat_mismatches, nat_max_ulp,
        mtp_axis_pos_pairs, mtp_axis_mismatches,
        switch_pairs, switch_pos_pairs, switch_mismatches,
        cancel_pairs, cancel_pos_pairs, cancel_mismatches,
        pfx_pairs, pfx_pos_pairs, pfx_mismatches,
        total_mm,
        spec_stats,
        per_item_b.join(","),
    );
    std::fs::write(out_path, out_json).expect("write eval_dflash2_s2 output");
    if total_mm > 0 {
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn send_raw_http(payload: &[u8]) -> Result<Option<ParsedHttpHead>, (&'static str, &'static str)> {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let bytes = payload.to_vec();
        let client = std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            let _ = s.write_all(&bytes);
            let _ = s.flush();
        });
        let (stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let res = read_http_head(&stream, &mut reader);
        client.join().unwrap();
        res
    }

    #[test]
    fn http_head_parser_handles_valid_malformed_and_oversized_headers() {
        // Valid POST with Authorization and X-Cocoon-Subject
        let head = send_raw_http(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 42\r\nAuthorization: Bearer top-secret\r\nX-Cocoon-Subject: alice@example.eu\r\n\r\n",
        )
        .unwrap()
        .unwrap();
        assert_eq!(head.method, "POST");
        assert_eq!(head.path, "/v1/chat/completions");
        assert_eq!(head.content_len, 42);
        assert_eq!(head.authorization.as_deref(), Some("Bearer top-secret"));
        assert_eq!(head.subject.as_deref(), Some("alice@example.eu"));

        // Malformed request line (single token) -> 400 Bad Request
        let (st_bad, _) = send_raw_http(b"BROKEN\r\n\r\n").unwrap_err();
        assert_eq!(st_bad, "400 Bad Request");

        // Request line > 8192 bytes -> 414 URI Too Long
        let long_uri = format!("GET /{} HTTP/1.1\r\n\r\n", "a".repeat(8300));
        let (st_uri, _) = send_raw_http(long_uri.as_bytes()).unwrap_err();
        assert_eq!(st_uri, "414 URI Too Long");

        // Headers > 64 KiB -> 431 Request Header Fields Too Large
        let mut huge_hdrs = String::from("GET /health HTTP/1.1\r\n");
        for i in 0..20 {
            huge_hdrs.push_str(&format!("X-Pad-{i}: {}\r\n", "x".repeat(4096)));
        }
        huge_hdrs.push_str("\r\n");
        let (st_hdr, _) = send_raw_http(huge_hdrs.as_bytes()).unwrap_err();
        assert_eq!(st_hdr, "431 Request Header Fields Too Large");

        // > 128 header lines -> 431 Request Header Fields Too Large
        let mut many_hdrs = String::from("GET /health HTTP/1.1\r\n");
        for i in 0..135 {
            many_hdrs.push_str(&format!("X-H-{i}: 1\r\n"));
        }
        many_hdrs.push_str("\r\n");
        let (st_many, _) = send_raw_http(many_hdrs.as_bytes()).unwrap_err();
        assert_eq!(st_many, "431 Request Header Fields Too Large");
    }

    #[test]
    fn http_security_auth_matrix_and_cors_defaults() {
        let open_cfg = HttpSecurityConfig::default();
        assert!(open_cfg.check_api_auth(None));
        // Admin endpoint MUST be disabled (403 Forbidden) unless --admin-key is set
        let (st_403, _) = open_cfg.check_admin_auth(Some("Bearer anything")).unwrap_err();
        assert_eq!(st_403, "403 Forbidden");

        let locked = HttpSecurityConfig {
            api_key: Some("api-tok-123".into()),
            admin_key: Some("adm-tok-999".into()),
            cors_origin: None,
        };
        assert!(!locked.check_api_auth(None));
        assert!(!locked.check_api_auth(Some("Basic api-tok-123")));
        assert!(!locked.check_api_auth(Some("Bearer wrong")));
        assert!(locked.check_api_auth(Some("Bearer api-tok-123")));
        assert!(locked.check_api_auth(Some("bearer api-tok-123")));
        assert!(locked.check_api_auth_with_x_api_key(None, Some("api-tok-123")));
        assert!(!locked.check_api_auth_with_x_api_key(None, Some("wrong")));

        let head_anth = send_raw_http(
            b"POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nx-api-key: api-tok-123\r\nanthropic-version: 2023-06-01\r\n\r\n",
        )
        .unwrap()
        .unwrap();
        assert_eq!(head_anth.path, "/v1/messages");
        assert_eq!(head_anth.x_api_key.as_deref(), Some("api-tok-123"));
        assert!(locked.check_api_auth_with_x_api_key(
            head_anth.authorization.as_deref(),
            head_anth.x_api_key.as_deref()
        ));

        let (st_401, _) = locked.check_admin_auth(Some("Bearer api-tok-123")).unwrap_err();
        assert_eq!(st_401, "401 Unauthorized");
        assert!(locked.check_admin_auth(Some("Bearer adm-tok-999")).is_ok());
    }

    #[test]
    fn think_splitter_stop_strings_and_sse_framing() {
        let (vis, reas) = split_think_content("<think>step 1</think>final answer");
        assert_eq!(vis, "final answer");
        assert_eq!(reas.as_deref(), Some("step 1"));

        let (vis2, reas2) = split_think_content(
            "<|message_model|><|content_thinking|>plan<|end_message|><|content_text|>result<|end_message|>",
        );
        assert_eq!(vis2, "result");
        assert_eq!(reas2.as_deref(), Some("plan"));

        let (cut, stopped) = apply_stop_strings("hello STOP world", &["END".into(), "STOP".into()]);
        assert_eq!(cut, "hello ");
        assert!(stopped);

        assert_eq!(tail_prefix_len_for_tool_tag("abc<tool_ca"), 8);
        assert_eq!(tail_prefix_len_for_tool_tag("plain text"), 0);
    }

    #[test]
    fn f3_position_sampling_and_log_softmax_top10() {
        let pos = sample_f3_positions(8192, 256, 2560);
        assert_eq!(pos.len(), 256);
        assert_eq!(pos[0], 2560);
        assert_eq!(pos[255], 8191);
        for w in pos.windows(2) {
            assert!(w[0] < w[1]);
        }
        let logits = [0.0f32, 2.0, 2.0, -1.0, 5.0];
        let top = top_k_log_softmax(&logits, 3);
        assert_eq!(top.len(), 3);
        assert_eq!(top[0].0, 4);
        assert_eq!(top[1].0, 1);
        assert_eq!(top[2].0, 2);
        let z = (0.0f64).exp() + 2.0 * (2.0f64).exp() + (-1.0f64).exp() + (5.0f64).exp();
        assert!((top[0].1 - (5.0 - z.ln())).abs() < 1e-12);
    }

    #[test]
    fn w5_fuzz_http_and_sse_parsers_std_only_zero_panics() {
        let mut st = 0x4779_55E0u64;
        let mut next = || -> u64 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            st
        };
        let sse_tokens = [
            "<think>", "</think>", "<tool_call>", "</tool_call>",
            "<|content_thinking|>", "<|content_text|>", "<|end_message|>",
            "\n", "\r\n", "STOP", "  ", "čćžšđ", "x",
        ];
        for _ in 0..1500 {
            let mut s = String::new();
            let n = (next() % 18) as usize;
            for _ in 0..n {
                s.push_str(sse_tokens[(next() as usize) % sse_tokens.len()]);
            }
            let _ = split_think_content(&s);
            let _ = apply_stop_strings(&s, &["STOP".into(), "</tool_call>".into()]);
            let _ = tail_prefix_len_for_tool_tag(&s);
        }
        // Fuzz raw HTTP head parser with adversarial/truncated/injected frames
        let bad_frames: &[&[u8]] = &[
            b"",
            b"\r\n\r\n",
            b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: -5\r\n\r\n",
            b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 99999999999999999999\r\n\r\n",
            b"GET /health HTTP/1.1\r\nBadHeaderNoColon\r\n\r\n",
            b"\xff\xfe\xfd\x00\r\n\r\n",
        ];
        for frame in bad_frames {
            let _ = send_raw_http(frame);
        }
    }

    #[test]
    fn w5_hf_model_uri_parser_and_validation() {
        assert_eq!(
            parse_hf_model_uri("hf://Qwen/Qwen4-35B-A3B-FP8").as_deref(),
            Some("Qwen/Qwen4-35B-A3B-FP8")
        );
        assert_eq!(
            parse_hf_model_uri("hf://RadixArk/Qwen4-35B-A3B-Dflash2/").as_deref(),
            Some("RadixArk/Qwen4-35B-A3B-Dflash2")
        );
        // Reject local paths, path traversal, shell metacharacters, flag injection
        assert!(parse_hf_model_uri("/models/qwen4").is_none());
        assert!(parse_hf_model_uri("hf://../etc/passwd").is_none());
        assert!(parse_hf_model_uri("hf://org/repo;rm -rf /").is_none());
        assert!(parse_hf_model_uri("hf://-flag/repo").is_none());
        assert!(parse_hf_model_uri("hf://org/repo/extra").is_none());
        assert!(parse_hf_model_uri("hf://onlyone").is_none());
    }

    #[test]
    fn logprob_formatting_matches_ledger_half_away_from_zero() {
        // Dyadic halfway values observed in Stack A6 Arm 2 cross-GPU replay (seq=146 idx=12057, seq=168 idx=3101):
        // -285/128 = -2.2265625 and -589/128 = -4.6015625 must round half-away-from-zero (-2.226563 / -4.601563)
        // identically to cocoon_format::record::format_f32_compact.
        let tok = BpeTokenizer::from_json_str(
            r#"{"model":{"vocab":{"a":0},"merges":[]},"added_tokens":[]}"#,
        )
        .unwrap();
        let st1 = SampledToken {
            token_id: 0,
            logprob: Some(-285.0f32 / 128.0f32),
            top_logprobs: vec![(0, -589.0f32 / 128.0f32)],
        };
        let s1 = format_single_logprob_entry(&tok, &st1);
        assert!(s1.contains("\"logprob\":-2.226563,"), "got: {s1}");
        assert!(s1.contains("\"logprob\":-4.601563,"), "got: {s1}");
        let st0 = SampledToken {
            token_id: 0,
            logprob: Some(-0.0f32),
            top_logprobs: vec![(0, -1e-8f32)],
        };
        let s0 = format_single_logprob_entry(&tok, &st0);
        assert!(s0.contains("\"logprob\":0.000000,"), "got: {s0}");
    }

    #[test]
    fn route_path_strips_query_string() {
        assert_eq!(route_path("/health?verbose=1"), "/health");
        assert_eq!(route_path("/v1/chat/completions?foo=bar&baz=2"), "/v1/chat/completions");
        assert_eq!(route_path("/v1/models"), "/v1/models");
        assert_eq!(route_path("/v1/messages?"), "/v1/messages");
    }

    #[test]
    fn content_length_strict_parsing_rejects_invalid_and_conflicting_duplicates() {
        let (st_neg, _) = send_raw_http(
            b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: -5\r\n\r\n",
        )
        .unwrap_err();
        assert_eq!(st_neg, "400 Bad Request");

        let (st_alpha, _) = send_raw_http(
            b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: abc\r\n\r\n",
        )
        .unwrap_err();
        assert_eq!(st_alpha, "400 Bad Request");

        let (st_empty, _) = send_raw_http(
            b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length:   \r\n\r\n",
        )
        .unwrap_err();
        assert_eq!(st_empty, "400 Bad Request");

        let (st_plus, _) = send_raw_http(
            b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: +12\r\n\r\n",
        )
        .unwrap_err();
        assert_eq!(st_plus, "400 Bad Request");

        let (st_overflow, _) = send_raw_http(
            b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 999999999999999999999999\r\n\r\n",
        )
        .unwrap_err();
        assert_eq!(st_overflow, "400 Bad Request");

        let (st_conflict, _) = send_raw_http(
            b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 10\r\nContent-Length: 20\r\n\r\n",
        )
        .unwrap_err();
        assert_eq!(st_conflict, "400 Bad Request");

        let dup_ok = send_raw_http(
            b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 12\r\nContent-Length: 12\r\n\r\n",
        )
        .unwrap()
        .unwrap();
        assert_eq!(dup_ok.content_len, 12);
    }

    #[test]
    fn tool_name_normalization_defaults_on_with_opt_out() {
        assert!(parse_tool_name_norm_env(None));
        assert!(parse_tool_name_norm_env(Some("1")));
        assert!(parse_tool_name_norm_env(Some("true")));
        assert!(!parse_tool_name_norm_env(Some("0")));
        assert!(!parse_tool_name_norm_env(Some("false")));
        assert!(!parse_tool_name_norm_env(Some("no")));
        assert!(!parse_tool_name_norm_env(Some("off")));
        assert!(NORMALIZE_TOOL_NAMES.load(Ordering::Relaxed));
    }

    #[test]
    fn graceful_shutdown_flag_and_listener_wait() {
        reset_shutdown_flag_for_test();
        assert!(!shutdown_requested());
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        assert!(!wait_listener_readable(&listener, 10));
        request_shutdown();
        assert!(shutdown_requested());
        reset_shutdown_flag_for_test();
    }

    #[test]
    fn sparkle22_gguf_hf_pull_quant_uri_and_detection() {
        let r1 = parse_hf_model_ref("hf://Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF:UD-Q4_K_XL").unwrap();
        assert_eq!(r1.repo_id, "Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF");
        assert_eq!(r1.quant_tag.as_deref(), Some("UD-Q4_K_XL"));
        assert_eq!(r1.revision, None);
        assert_eq!(r1.display_uri(), "hf://Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF:UD-Q4_K_XL");

        let r2 = parse_hf_model_ref("hf://Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF:DFlash2-Q8_0@main").unwrap();
        assert_eq!(r2.repo_id, "Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF");
        assert_eq!(r2.quant_tag.as_deref(), Some("DFlash2-Q8_0"));
        assert_eq!(r2.revision.as_deref(), Some("main"));
        assert_eq!(
            r2.display_uri(),
            "hf://Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF:DFlash2-Q8_0@main"
        );

        let cache_dir = cocoon_model_cache_dir(&r1);
        assert!(cache_dir.to_string_lossy().contains("Egzakta__Kvark-Sparkle-2.2-35B-A3B-GGUF__q_UD-Q4_K_XL"));

        // Reject malformed or traversal quant tags
        assert!(parse_hf_model_ref("hf://Egzakta/Repo:../evil").is_none());
        assert!(parse_hf_model_ref("hf://Egzakta/Repo:-flag").is_none());
        assert!(parse_hf_model_ref("hf://Egzakta/Repo:a:b").is_none());
        assert!(parse_hf_model_ref("hf://Egzakta/Repo:").is_none());

        // verify_hf_dir_weights accepts a single self-contained .gguf directory (no config.json)
        let base = std::env::temp_dir().join(format!("cocoon_gguf_verify_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let gp = base.join("Kvark-Sparkle-2.2-35B-A3B-UD-Q4_K_XL.gguf");
        std::fs::write(&gp, [b'G', b'G', b'U', b'F', 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        assert!(verify_hf_dir_weights(&base).is_ok());
        assert_eq!(resolve_cached_hf_target(&base, &r1), gp);
        let _ = std::fs::remove_dir_all(&base);
    }
}

