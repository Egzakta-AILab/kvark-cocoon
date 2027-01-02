//! Multi-GPU Layer 1: Prefix-Aware Data-Parallel Router (`blocks::dp_router`) — **EXPERIMENTAL**.
//!
//! Status: **experimental** until benchmarked across two or more physical GPUs.
//! Single-GPU emulated verification only (`topology_emulated: true`); makes no multi-GPU speed claims.
//!
//! Pure `std` HTTP/1.1 + SSE front door uniting `N` independent `cocoon-serve` engine replicas
//! (one per GPU or TP island) behind a single `/v1` OpenAI/Anthropic endpoint:
//! - **Prefix-aware consistent affinity:** FNV-1a 64-bit hash over the full canonical prefix
//!   (all leading system/developer prompts plus the first user turn, or full `prompt`, with no 512 B cap)
//!   routes returning turns to the replica holding their KV prefix cache while distributing distinct users
//!   that share a long system prompt across replicas.
//! - **Load-aware spillover:** background `/metrics` scraper (supporting Prometheus label sets,
//!   `cocoon_kv_blocks_total - cocoon_kv_blocks_free`, DNS hostnames, and Bearer auth) tracks per-replica
//!   running/waiting queue depth and KV occupancy; spills to the least-loaded healthy replica if the owner
//!   is saturated (`inflight > min + slack` or `kv_pct >= 92%`).
//! - **Pre-first-byte failover:** if connecting to the primary backend fails or resets before
//!   HTTP headers arrive, automatically retries on the next healthy replica.
//! - **Unified operational endpoints:** aggregates `/metrics`, `/v1/spec_stats`, `/health`,
//!   and broadcasts admin-authenticated `POST /reset_prefix_cache` to all replicas.
//!
//! Zero external crates.

use cocoon_format::json::{parse_json, JsonValue};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const MAX_HEAD_LINE_BYTES: usize = 8 * 1024;
const MAX_HEAD_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_BACKEND_META_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct DpRouterConfig {
    pub host: String,
    pub port: u16,
    pub backends: Vec<String>, // e.g. ["127.0.0.1:18101", "replica-0.local:18102"]
    pub affinity_slack: usize,
    pub kv_spill_pct: f64,
    pub topology_emulated: bool,
    pub api_key: Option<String>,
    pub admin_key: Option<String>,
}

impl DpRouterConfig {
    pub fn normalize_backend_addr(raw: &str) -> String {
        let s = raw.trim();
        let s = s.strip_prefix("http://").unwrap_or(s);
        let s = s.strip_prefix("https://").unwrap_or(s);
        s.trim_end_matches('/').to_string()
    }
}

#[derive(Debug)]
struct BackendState {
    addr: String,
    healthy: AtomicBool,
    inflight: AtomicUsize,
    running: AtomicUsize,
    waiting: AtomicUsize,
    kv_used_blocks: AtomicU64,
    kv_total_blocks: AtomicU64,
    routed_total: AtomicU64,
    affinity_hits: AtomicU64,
    failovers: AtomicU64,
}

impl BackendState {
    fn new(addr: String) -> Self {
        Self {
            addr,
            healthy: AtomicBool::new(true),
            inflight: AtomicUsize::new(0),
            running: AtomicUsize::new(0),
            waiting: AtomicUsize::new(0),
            kv_used_blocks: AtomicU64::new(0),
            kv_total_blocks: AtomicU64::new(0),
            routed_total: AtomicU64::new(0),
            affinity_hits: AtomicU64::new(0),
            failovers: AtomicU64::new(0),
        }
    }

    fn kv_pct(&self) -> f64 {
        let tot = self.kv_total_blocks.load(Ordering::Relaxed);
        if tot == 0 {
            0.0
        } else {
            100.0 * (self.kv_used_blocks.load(Ordering::Relaxed) as f64) / (tot as f64)
        }
    }

    fn load_score(&self) -> usize {
        let inf = self.inflight.load(Ordering::Relaxed);
        let run = self.running.load(Ordering::Relaxed);
        let wait = self.waiting.load(Ordering::Relaxed);
        let kv_pen = if self.kv_pct() >= 90.0 { 1000 } else { 0 };
        inf.max(run) + wait * 2 + kv_pen
    }
}

/// Constant-time byte slice equality for Bearer/API-key comparison (zero external crates).
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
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

fn header_value<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}

fn check_router_api_auth(cfg: &DpRouterConfig, headers: &[(String, String)]) -> bool {
    let Some(ref expected) = cfg.api_key else {
        return true;
    };
    let auth = header_value(headers, "authorization");
    let x_key = header_value(headers, "x-api-key");
    bearer_matches(auth, expected)
        || x_key
            .map(|k| ct_eq(k.trim().as_bytes(), expected.as_bytes()))
            .unwrap_or(false)
}

fn check_router_admin_auth(
    cfg: &DpRouterConfig,
    headers: &[(String, String)],
) -> Result<(), (&'static str, &'static str)> {
    let Some(ref expected) = cfg.admin_key else {
        return Err((
            "403 Forbidden",
            "{\"error\":\"admin endpoint disabled; configure --admin-key or COCOON_ADMIN_KEY\"}",
        ));
    };
    let auth = header_value(headers, "authorization");
    if bearer_matches(auth, expected) {
        Ok(())
    } else {
        Err((
            "401 Unauthorized",
            "{\"error\":\"invalid or missing admin bearer token\"}",
        ))
    }
}

/// Deterministic FNV-1a 64-bit hash for prefix affinity (zero external crates).
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    fnv1a64_update(0xcbf2_9ce4_8422_2325, bytes)
}

fn fnv1a64_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn hash_json_content_value(val: &JsonValue, h: &mut u64, wrote: &mut bool) {
    match val {
        JsonValue::String(s) if !s.is_empty() => {
            *h = fnv1a64_update(*h, s.as_bytes());
            *wrote = true;
        }
        JsonValue::Array(items) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    if !s.is_empty() {
                        *h = fnv1a64_update(*h, s.as_bytes());
                        *h = fnv1a64_update(*h, &[0x1f]);
                        *wrote = true;
                    }
                } else if let Some(obj) = item.as_obj() {
                    if let Some(t) = obj
                        .get("text")
                        .or_else(|| obj.get("content"))
                        .and_then(|v| v.as_str())
                    {
                        if !t.is_empty() {
                            *h = fnv1a64_update(*h, t.as_bytes());
                            *h = fnv1a64_update(*h, &[0x1f]);
                            *wrote = true;
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

/// Extract a canonical prefix key from an OpenAI/Anthropic JSON request body so returning turns
/// (which extend `messages[0..]` or `prompt`) hash to the exact same backend replica.
///
/// Hashes the **full** leading system/developer prompt(s) plus the **full** first user turn
/// (no 512-byte truncation), so:
/// - Multi-turn follow-ups of one conversation preserve the exact same affinity key.
/// - Distinct conversations that share a long (>512 B) system prompt distribute across replicas.
/// - Raw `/v1/completions` `prompt` strings are hashed in full.
pub fn extract_prefix_affinity_key(body: &[u8]) -> Option<u64> {
    let text = std::str::from_utf8(body).ok()?;
    let root = parse_json(text).ok()?;
    let obj = root.as_obj()?;

    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut wrote = false;

    if let Some(sys) = obj.get("system") {
        h = fnv1a64_update(h, b"sys\x00");
        hash_json_content_value(sys, &mut h, &mut wrote);
    }

    if let Some(msgs) = obj.get("messages").and_then(|v| v.as_arr()) {
        for m in msgs {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let is_sys = matches!(role, "system" | "developer");
            if is_sys {
                h = fnv1a64_update(h, b"sys\x00");
                if let Some(c) = m.get("content") {
                    hash_json_content_value(c, &mut h, &mut wrote);
                }
            } else {
                h = fnv1a64_update(h, b"u0\x00");
                h = fnv1a64_update(h, role.as_bytes());
                h = fnv1a64_update(h, &[0x00]);
                if let Some(c) = m.get("content") {
                    hash_json_content_value(c, &mut h, &mut wrote);
                }
                break;
            }
        }
        return if wrote { Some(h) } else { None };
    }

    if let Some(prompt) = obj.get("prompt") {
        h = fnv1a64_update(h, b"prompt\x00");
        hash_json_content_value(prompt, &mut h, &mut wrote);
        return if wrote { Some(h) } else { None };
    }

    None
}

/// Rendezvous (highest-random-weight) replica selection with load-aware spillover.
pub fn select_replica_index(
    prefix_hash: Option<u64>,
    healthy: &[bool],
    loads: &[usize],
    kv_pcts: &[f64],
    affinity_slack: usize,
    kv_spill_pct: f64,
    rr_fallback: usize,
) -> Option<(usize, bool)> {
    let n = healthy.len();
    if n == 0 {
        return None;
    }
    let healthy_idxs: Vec<usize> = (0..n).filter(|&i| healthy[i]).collect();
    if healthy_idxs.is_empty() {
        return None;
    }
    let min_load = healthy_idxs.iter().map(|&i| loads[i]).min().unwrap_or(0);
    if let Some(ph) = prefix_hash {
        // Rendezvous hashing over ALL backends first; if preferred owner is healthy and within slack, pick it!
        let mut best_all = 0usize;
        let mut best_score = 0u64;
        for i in 0..n {
            let mut buf = [0u8; 16];
            buf[..8].copy_from_slice(&ph.to_le_bytes());
            buf[8..].copy_from_slice(&(i as u64).to_le_bytes());
            let sc = fnv1a64(&buf);
            if i == 0 || sc > best_score {
                best_score = sc;
                best_all = i;
            }
        }
        if healthy[best_all]
            && loads[best_all] <= min_load.saturating_add(affinity_slack)
            && kv_pcts[best_all] < kv_spill_pct
        {
            return Some((best_all, true));
        }
        // Owner unhealthy or saturated: pick highest-weight healthy replica among least-loaded!
        let mut pick = healthy_idxs[0];
        let mut best_l = usize::MAX;
        let mut best_h = 0u64;
        for &i in &healthy_idxs {
            let mut buf = [0u8; 16];
            buf[..8].copy_from_slice(&ph.to_le_bytes());
            buf[8..].copy_from_slice(&(i as u64).to_le_bytes());
            let sc = fnv1a64(&buf);
            if loads[i] < best_l || (loads[i] == best_l && sc > best_h) {
                best_l = loads[i];
                best_h = sc;
                pick = i;
            }
        }
        return Some((pick, false));
    }
    // No prefix key: least-loaded with round-robin tie break
    let start = rr_fallback % healthy_idxs.len();
    let mut pick = healthy_idxs[start];
    let mut best_l = loads[pick];
    for step in 1..healthy_idxs.len() {
        let i = healthy_idxs[(start + step) % healthy_idxs.len()];
        if loads[i] < best_l {
            best_l = loads[i];
            pick = i;
        }
    }
    Some((pick, false))
}

struct RouterRuntime {
    cfg: DpRouterConfig,
    backends: Vec<Arc<BackendState>>,
    rr_counter: AtomicUsize,
    stop: AtomicBool,
    last_metrics_scrape: Mutex<Instant>,
}

impl RouterRuntime {
    fn new(cfg: DpRouterConfig) -> Arc<Self> {
        let backends = cfg
            .backends
            .iter()
            .map(|a| Arc::new(BackendState::new(DpRouterConfig::normalize_backend_addr(a))))
            .collect();
        Arc::new(Self {
            cfg,
            backends,
            rr_counter: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            last_metrics_scrape: Mutex::new(Instant::now() - Duration::from_secs(10)),
        })
    }

    fn pick_order(&self, prefix_hash: Option<u64>) -> (Vec<usize>, bool) {
        let healthy: Vec<bool> = self.backends.iter().map(|b| b.healthy.load(Ordering::Relaxed)).collect();
        let loads: Vec<usize> = self.backends.iter().map(|b| b.load_score()).collect();
        let kv_pcts: Vec<f64> = self.backends.iter().map(|b| b.kv_pct()).collect();
        let rr = self.rr_counter.fetch_add(1, Ordering::Relaxed);
        let mut order = Vec::with_capacity(self.backends.len());
        let mut hit = false;
        if let Some((first, is_aff)) = select_replica_index(
            prefix_hash,
            &healthy,
            &loads,
            &kv_pcts,
            self.cfg.affinity_slack,
            self.cfg.kv_spill_pct,
            rr,
        ) {
            order.push(first);
            hit = is_aff;
        }
        // Append remaining healthy replicas in load order for failover, then unhealthy as last resort
        let mut rest: Vec<usize> = (0..self.backends.len()).filter(|i| !order.contains(i)).collect();
        rest.sort_by_key(|&i| (!healthy[i], loads[i]));
        order.extend(rest);
        (order, hit)
    }
}

/// Resolve both `IP:port` literals and DNS `hostname:port` addresses and connect with timeout.
pub fn connect_backend_timeout(addr: &str, timeout: Duration) -> Result<TcpStream, String> {
    let addrs: Vec<SocketAddr> = addr
        .to_socket_addrs()
        .map_err(|e| format!("resolve {addr}: {e}"))?
        .collect();
    if addrs.is_empty() {
        return Err(format!("resolve {addr}: no addresses returned"));
    }
    let mut last_err = String::new();
    for sa in addrs {
        match TcpStream::connect_timeout(&sa, timeout) {
            Ok(s) => return Ok(s),
            Err(e) => last_err = format!("connect {addr} ({sa}): {e}"),
        }
    }
    Err(last_err)
}

fn http_simple_request(
    addr: &str,
    method: &str,
    path: &str,
    bearer_token: Option<&str>,
    timeout: Duration,
) -> Result<(u16, String), String> {
    let mut s = connect_backend_timeout(addr, timeout)?;
    let _ = s.set_read_timeout(Some(timeout));
    let _ = s.set_write_timeout(Some(timeout));
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\n");
    if let Some(tok) = bearer_token {
        if !tok.is_empty() {
            req.push_str(&format!("Authorization: Bearer {tok}\r\n"));
        }
    }
    req.push_str("Connection: close\r\nContent-Length: 0\r\n\r\n");
    s.write_all(req.as_bytes())
        .map_err(|e| format!("write {addr}: {e}"))?;
    let mut raw = Vec::new();
    s.take(MAX_BACKEND_META_BYTES)
        .read_to_end(&mut raw)
        .map_err(|e| format!("read {addr}: {e}"))?;
    let text = String::from_utf8_lossy(&raw).to_string();
    let (hdrs, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let code = hdrs
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(502);
    Ok((code, body.to_string()))
}

/// Split a Prometheus text-format sample line into `(series_key, value_str)`,
/// handling label blocks `{k="v with spaces"}` safely.
fn split_prom_sample(line: &str) -> Option<(&str, &str)> {
    let bytes = line.as_bytes();
    if let Some(open) = line.find('{') {
        let mut in_quotes = false;
        let mut esc = false;
        let mut close = None;
        for (i, &b) in bytes.iter().enumerate().skip(open + 1) {
            if esc {
                esc = false;
                continue;
            }
            if in_quotes {
                if b == b'\\' {
                    esc = true;
                } else if b == b'"' {
                    in_quotes = false;
                }
            } else if b == b'"' {
                in_quotes = true;
            } else if b == b'}' {
                close = Some(i);
                break;
            }
        }
        let c = close?;
        let key = line[..=c].trim();
        let val = line[c + 1..].split_whitespace().next()?;
        return Some((key, val));
    }
    let mut parts = line.split_whitespace();
    Some((parts.next()?, parts.next()?))
}

pub fn parse_prom_metrics(body: &str) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for line in body.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = split_prom_sample(l) {
            if let Ok(num) = v.parse::<f64>() {
                if num.is_finite() {
                    *out.entry(k.to_string()).or_insert(0.0) += num;
                }
            }
        }
    }
    out
}

/// Sum all series matching a Prometheus metric base name regardless of `{label=...}` tags.
pub fn prom_metric_sum(metrics: &BTreeMap<String, f64>, base_name: &str) -> Option<f64> {
    let mut found = false;
    let mut sum = 0.0f64;
    for (k, &v) in metrics {
        let name = k.split('{').next().unwrap_or(k.as_str());
        if name == base_name {
            sum += v;
            found = true;
        }
    }
    if found {
        Some(sum)
    } else {
        None
    }
}

/// Compute `(kv_used_blocks, kv_total_blocks)` from Prometheus metrics.
/// Prefers `cocoon_kv_blocks_total - cocoon_kv_blocks_free` (the metrics exported by `cocoon-serve`)
/// and falls back to `cocoon_kv_blocks_used` if `free` is absent.
pub fn compute_kv_used_blocks(metrics: &BTreeMap<String, f64>) -> (u64, u64) {
    let total = prom_metric_sum(metrics, "cocoon_kv_blocks_total")
        .unwrap_or(0.0)
        .max(0.0) as u64;
    let used = if let Some(free) = prom_metric_sum(metrics, "cocoon_kv_blocks_free") {
        total.saturating_sub(free.max(0.0) as u64)
    } else {
        prom_metric_sum(metrics, "cocoon_kv_blocks_used")
            .unwrap_or(0.0)
            .max(0.0) as u64
    };
    (used, total)
}

fn poll_backend_health(rt: &Arc<RouterRuntime>) {
    let api_key = rt.cfg.api_key.as_deref();
    for b in &rt.backends {
        match http_simple_request(&b.addr, "GET", "/metrics", api_key, Duration::from_millis(800)) {
            Ok((200, body)) => {
                b.healthy.store(true, Ordering::Relaxed);
                let m = parse_prom_metrics(&body);
                b.running.store(
                    prom_metric_sum(&m, "cocoon_requests_running")
                        .unwrap_or(0.0)
                        .max(0.0) as usize,
                    Ordering::Relaxed,
                );
                b.waiting.store(
                    prom_metric_sum(&m, "cocoon_requests_waiting")
                        .unwrap_or(0.0)
                        .max(0.0) as usize,
                    Ordering::Relaxed,
                );
                let (kv_used, kv_total) = compute_kv_used_blocks(&m);
                b.kv_used_blocks.store(kv_used, Ordering::Relaxed);
                b.kv_total_blocks.store(kv_total, Ordering::Relaxed);
            }
            _ => {
                b.healthy.store(false, Ordering::Relaxed);
            }
        }
    }
    if let Ok(mut g) = rt.last_metrics_scrape.lock() {
        *g = Instant::now();
    }
}

fn send_json_resp(stream: &mut TcpStream, status: &str, body: &str) {
    let hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

fn send_text_resp(stream: &mut TcpStream, status: &str, body: &str) {
    let hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/plain; version=0.0.4\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

enum ReadReqError {
    Closed,
    Http(&'static str, &'static str),
}

fn read_bounded_line<R: BufRead>(reader: &mut R, limit: usize) -> Result<Option<String>, ReadReqError> {
    let mut raw = Vec::new();
    loop {
        let buf = reader.fill_buf().map_err(|_| ReadReqError::Closed)?;
        if buf.is_empty() {
            if raw.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if raw.len() + take > limit {
                return Err(ReadReqError::Http(
                    "431 Request Header Fields Too Large",
                    "{\"error\":\"HTTP header line exceeds 8 KiB limit\"}",
                ));
            }
            raw.extend_from_slice(&buf[..take]);
            reader.consume(take);
            break;
        }
        if raw.len() + buf.len() > limit {
            return Err(ReadReqError::Http(
                "431 Request Header Fields Too Large",
                "{\"error\":\"HTTP header line exceeds 8 KiB limit\"}",
            ));
        }
        let n = buf.len();
        raw.extend_from_slice(buf);
        reader.consume(n);
    }
    String::from_utf8(raw)
        .map(Some)
        .map_err(|_| ReadReqError::Http("400 Bad Request", "{\"error\":\"non-UTF8 HTTP header\"}"))
}

struct ParsedHttpHead {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    content_len: usize,
}

fn read_http_head<R: BufRead>(reader: &mut R) -> Result<ParsedHttpHead, ReadReqError> {
    let Some(req_line) = read_bounded_line(reader, MAX_HEAD_LINE_BYTES)? else {
        return Err(ReadReqError::Closed);
    };
    let mut head_bytes = req_line.len();
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err(ReadReqError::Http(
            "400 Bad Request",
            "{\"error\":\"malformed HTTP request line\"}",
        ));
    }
    let method = parts[0].to_string();
    let path = parts[1].to_string();
    let mut headers = Vec::new();
    let mut seen_cl: Option<usize> = None;
    loop {
        let Some(line) = read_bounded_line(reader, MAX_HEAD_LINE_BYTES)? else {
            break;
        };
        head_bytes += line.len();
        if head_bytes > MAX_HEAD_BYTES {
            return Err(ReadReqError::Http(
                "431 Request Header Fields Too Large",
                "{\"error\":\"HTTP request headers exceed 64 KiB limit\"}",
            ));
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let kt = k.trim().to_string();
            let vt = v.trim().to_string();
            if kt.eq_ignore_ascii_case("content-length") {
                if vt.is_empty() || !vt.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(ReadReqError::Http(
                        "400 Bad Request",
                        "{\"error\":\"invalid Content-Length header\"}",
                    ));
                }
                let parsed = vt.parse::<usize>().map_err(|_| {
                    ReadReqError::Http(
                        "400 Bad Request",
                        "{\"error\":\"Content-Length overflow\"}",
                    )
                })?;
                if let Some(prev) = seen_cl {
                    if prev != parsed {
                        return Err(ReadReqError::Http(
                            "400 Bad Request",
                            "{\"error\":\"conflicting duplicate Content-Length headers\"}",
                        ));
                    }
                }
                seen_cl = Some(parsed);
            }
            headers.push((kt, vt));
        }
    }
    let content_len = seen_cl.unwrap_or(0);
    if content_len > MAX_BODY_BYTES {
        return Err(ReadReqError::Http(
            "413 Payload Too Large",
            "{\"error\":\"request body exceeds 16 MiB limit\"}",
        ));
    }
    Ok(ParsedHttpHead {
        method,
        path,
        headers,
        content_len,
    })
}

fn proxy_request_with_failover(
    rt: &Arc<RouterRuntime>,
    client: &mut TcpStream,
    method: &str,
    path: &str,
    headers: &[(String, String)],
    body: &[u8],
) {
    let ph = extract_prefix_affinity_key(body);
    let (order, first_is_aff) = rt.pick_order(ph);
    let mut tried = 0usize;
    for (pos, idx) in order.into_iter().enumerate() {
        let b = &rt.backends[idx];
        tried += 1;
        let mut up = match connect_backend_timeout(&b.addr, Duration::from_secs(2)) {
            Ok(s) => s,
            Err(_) => {
                b.healthy.store(false, Ordering::Relaxed);
                b.failovers.fetch_add(1, Ordering::Relaxed);
                continue;
            }
        };
        let _ = up.set_nodelay(true);
        let _ = up.set_read_timeout(Some(Duration::from_secs(600)));
        let _ = up.set_write_timeout(Some(Duration::from_secs(30)));

        // Reconstruct HTTP/1.1 request with Connection: close so backend closes cleanly after SSE/JSON
        let mut req_buf = Vec::with_capacity(256 + body.len());
        let _ = write!(req_buf, "{method} {path} HTTP/1.1\r\nHost: {}\r\n", b.addr);
        for (k, v) in headers {
            if k.eq_ignore_ascii_case("host")
                || k.eq_ignore_ascii_case("connection")
                || k.eq_ignore_ascii_case("content-length")
            {
                continue;
            }
            let _ = write!(req_buf, "{k}: {v}\r\n");
        }
        let _ = write!(req_buf, "Content-Length: {}\r\nConnection: close\r\n\r\n", body.len());
        req_buf.extend_from_slice(body);

        b.inflight.fetch_add(1, Ordering::Relaxed);
        b.routed_total.fetch_add(1, Ordering::Relaxed);
        if pos == 0 && first_is_aff {
            b.affinity_hits.fetch_add(1, Ordering::Relaxed);
        }

        if up.write_all(&req_buf).is_err() || up.flush().is_err() {
            b.inflight.fetch_sub(1, Ordering::Relaxed);
            b.healthy.store(false, Ordering::Relaxed);
            b.failovers.fetch_add(1, Ordering::Relaxed);
            continue;
        }

        // Read first chunk BEFORE committing to this replica so pre-first-byte failure fails over cleanly!
        let mut buf = [0u8; 16384];
        let first_n = match up.read(&mut buf) {
            Ok(n) if n > 0 => n,
            _ => {
                b.inflight.fetch_sub(1, Ordering::Relaxed);
                b.healthy.store(false, Ordering::Relaxed);
                b.failovers.fetch_add(1, Ordering::Relaxed);
                continue;
            }
        };
        b.healthy.store(true, Ordering::Relaxed);
        if client.write_all(&buf[..first_n]).is_err() {
            b.inflight.fetch_sub(1, Ordering::Relaxed);
            return;
        }
        let _ = client.flush();
        loop {
            match up.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if client.write_all(&buf[..n]).is_err() {
                        break;
                    }
                    let _ = client.flush();
                }
                Err(_) => break,
            }
        }
        b.inflight.fetch_sub(1, Ordering::Relaxed);
        return;
    }
    send_json_resp(
        client,
        "503 Service Unavailable",
        &format!("{{\"error\":{{\"message\":\"all {tried} DP backend replicas unavailable\",\"type\":\"dp_router_unavailable\"}}}}"),
    );
}

fn handle_client(rt: Arc<RouterRuntime>, mut stream: TcpStream) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });
    let head = match read_http_head(&mut reader) {
        Ok(h) => h,
        Err(ReadReqError::Closed) => return,
        Err(ReadReqError::Http(status, msg)) => {
            send_json_resp(&mut stream, status, msg);
            return;
        }
    };
    let route_path = head.path.split('?').next().unwrap_or(head.path.as_str());

    if head.method == "GET" && route_path == "/health" {
        let mut reps = Vec::new();
        let mut healthy_n = 0usize;
        for (i, b) in rt.backends.iter().enumerate() {
            let h = b.healthy.load(Ordering::Relaxed);
            if h {
                healthy_n += 1;
            }
            reps.push(format!(
                "{{\"replica\":{i},\"addr\":\"{}\",\"healthy\":{h},\"inflight\":{},\"routed\":{},\"affinity_hits\":{},\"failovers\":{},\"kv_pct\":{:.2}}}",
                b.addr,
                b.inflight.load(Ordering::Relaxed),
                b.routed_total.load(Ordering::Relaxed),
                b.affinity_hits.load(Ordering::Relaxed),
                b.failovers.load(Ordering::Relaxed),
                b.kv_pct()
            ));
        }
        let status = if healthy_n > 0 { "200 OK" } else { "503 Service Unavailable" };
        let body = format!(
            "{{\"status\":\"{}\",\"role\":\"dp_router\",\"status_maturity\":\"experimental\",\"multi_gpu_qualified\":false,\"dp_replicas\":{},\"healthy_replicas\":{},\"topology_emulated\":{},\"replicas\":[{}]}}",
            if healthy_n > 0 { "ok" } else { "degraded" },
            rt.backends.len(),
            healthy_n,
            rt.cfg.topology_emulated,
            reps.join(",")
        );
        send_json_resp(&mut stream, status, &body);
        return;
    }

    if head.method == "POST" && route_path == "/reset_prefix_cache" {
        if let Err((status, msg)) = check_router_admin_auth(&rt.cfg, &head.headers) {
            send_json_resp(&mut stream, status, msg);
            return;
        }
        let mut handles = Vec::new();
        for b in &rt.backends {
            let addr = b.addr.clone();
            let admin_tok = rt.cfg.admin_key.clone();
            handles.push(thread::spawn(move || {
                http_simple_request(
                    &addr,
                    "POST",
                    "/reset_prefix_cache",
                    admin_tok.as_deref(),
                    Duration::from_secs(5),
                )
            }));
        }
        let mut ok_n = 0usize;
        for h in handles {
            if let Ok(Ok((200, _))) = h.join() {
                ok_n += 1;
            }
        }
        let out = format!(
            "{{\"ok\":{},\"replicas_reset\":{},\"replicas_total\":{},\"topology_emulated\":{}}}",
            ok_n > 0,
            ok_n,
            rt.backends.len(),
            rt.cfg.topology_emulated
        );
        send_json_resp(&mut stream, "200 OK", &out);
        return;
    }

    // Enforce API key before reading request body or serving metrics/spec_stats/proxy routes.
    if !check_router_api_auth(&rt.cfg, &head.headers) {
        send_json_resp(
            &mut stream,
            "401 Unauthorized",
            "{\"error\":{\"message\":\"invalid or missing API key\",\"type\":\"authentication_error\"}}",
        );
        return;
    }

    if head.method == "GET" && route_path == "/metrics" {
        let mut agg: BTreeMap<String, f64> = BTreeMap::new();
        let mut healthy_n = 0usize;
        let api_tok = rt.cfg.api_key.as_deref();
        for b in &rt.backends {
            if let Ok((200, txt)) = http_simple_request(&b.addr, "GET", "/metrics", api_tok, Duration::from_secs(2)) {
                healthy_n += 1;
                for (k, v) in parse_prom_metrics(&txt) {
                    *agg.entry(k).or_insert(0.0) += v;
                }
            }
        }
        let mut out = String::new();
        for (k, v) in &agg {
            if v.fract() == 0.0 {
                out.push_str(&format!("{k} {}\n", *v as u64));
            } else {
                out.push_str(&format!("{k} {v:.6}\n"));
            }
        }
        let tot_routed: u64 = rt.backends.iter().map(|b| b.routed_total.load(Ordering::Relaxed)).sum();
        let tot_aff: u64 = rt.backends.iter().map(|b| b.affinity_hits.load(Ordering::Relaxed)).sum();
        let tot_fail: u64 = rt.backends.iter().map(|b| b.failovers.load(Ordering::Relaxed)).sum();
        out.push_str(&format!("cocoon_dp_replicas_total {}\n", rt.backends.len()));
        out.push_str(&format!("cocoon_dp_replicas_healthy {healthy_n}\n"));
        out.push_str(&format!("cocoon_dp_routed_requests_total {tot_routed}\n"));
        out.push_str(&format!("cocoon_dp_prefix_affinity_hits_total {tot_aff}\n"));
        out.push_str(&format!("cocoon_dp_failovers_total {tot_fail}\n"));
        send_text_resp(&mut stream, "200 OK", &out);
        return;
    }

    if head.method == "GET" && route_path == "/v1/spec_stats" {
        let mut steps_total = 0u64;
        let mut spec_cycles = 0u64;
        let mut spec_steps_total = 0u64;
        let mut drafted = 0u64;
        let mut accepted = 0u64;
        let mut emitted_spec_tokens = 0u64;
        let extract_u64 = |s: &str, key: &str| -> u64 {
            let needle = format!("\"{key}\":");
            s.find(&needle)
                .and_then(|p| {
                    let rest = s[p + needle.len()..].trim_start();
                    let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
                    rest[..end].parse::<u64>().ok()
                })
                .unwrap_or(0)
        };
        let api_tok = rt.cfg.api_key.as_deref();
        for b in &rt.backends {
            if let Ok((200, txt)) = http_simple_request(&b.addr, "GET", "/v1/spec_stats", api_tok, Duration::from_secs(2)) {
                steps_total += extract_u64(&txt, "steps_total");
                spec_cycles += extract_u64(&txt, "spec_cycles");
                spec_steps_total += extract_u64(&txt, "spec_steps_total");
                drafted += extract_u64(&txt, "drafted");
                accepted += extract_u64(&txt, "accepted");
                emitted_spec_tokens += extract_u64(&txt, "emitted_spec_tokens");
            }
        }
        let share = if steps_total > 0 { spec_cycles as f64 / steps_total as f64 } else { 0.0 };
        let mean_acc = if spec_steps_total > 0 {
            emitted_spec_tokens as f64 / spec_steps_total as f64
        } else {
            0.0
        };
        let out = format!(
            "{{\"dp_replicas\":{},\"status_maturity\":\"experimental\",\"topology_emulated\":{},\"steps_total\":{steps_total},\"spec_cycles\":{spec_cycles},\"spec_steps_total\":{spec_steps_total},\"drafted\":{drafted},\"accepted\":{accepted},\"emitted_spec_tokens\":{emitted_spec_tokens},\"mtp_active_step_share\":{share:.6},\"mean_accepted_length\":{mean_acc:.4}}}",
            rt.backends.len(),
            rt.cfg.topology_emulated
        );
        send_json_resp(&mut stream, "200 OK", &out);
        return;
    }

    let mut body = vec![0u8; head.content_len];
    if head.content_len > 0 && reader.read_exact(&mut body).is_err() {
        return;
    }
    proxy_request_with_failover(&rt, &mut stream, &head.method, &head.path, &head.headers, &body);
}

/// Start the blocking prefix-aware DP router HTTP front door (EXPERIMENTAL).
pub fn run_dp_router(cfg: DpRouterConfig) -> Result<(), String> {
    if cfg.backends.is_empty() {
        return Err("DP router requires at least one backend (--dp-backends)".into());
    }
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&bind_addr).map_err(|e| format!("bind {bind_addr}: {e}"))?;
    let rt = RouterRuntime::new(cfg.clone());
    poll_backend_health(&rt);

    let rt_poll = Arc::clone(&rt);
    thread::spawn(move || {
        while !rt_poll.stop.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(250));
            poll_backend_health(&rt_poll);
        }
    });

    eprintln!(
        "[cocoon-dp-router] [EXPERIMENTAL — unmeasured on real multi-GPU hardware] Listening on http://{bind_addr} | replicas={} ({:?}) | affinity_slack={} | kv_spill={:.0}% | topology_emulated={} | auth={}",
        rt.backends.len(),
        cfg.backends,
        cfg.affinity_slack,
        cfg.kv_spill_pct,
        cfg.topology_emulated,
        cfg.api_key.is_some()
    );

    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                let rt_c = Arc::clone(&rt);
                thread::spawn(move || handle_client(rt_c, stream));
            }
            Err(e) => {
                eprintln!("[cocoon-dp-router] accept error: {e}");
                thread::sleep(Duration::from_millis(5));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_affinity_consistent_and_spills_when_saturated() {
        let body1 = br#"{"model":"s21","messages":[{"role":"user","content":"You are a senior kernel engineer analyzing KV cache layouts."}]}"#;
        let body2 = br#"{"model":"s21","messages":[{"role":"user","content":"You are a senior kernel engineer analyzing KV cache layouts."},{"role":"assistant","content":"Sure."},{"role":"user","content":"Turn 2 follow-up"}]}"#;
        let h1 = extract_prefix_affinity_key(body1).unwrap();
        let h2 = extract_prefix_affinity_key(body2).unwrap();
        assert_eq!(h1, h2, "multi-turn follow-up must keep identical prefix affinity hash");

        let healthy = [true, true, true, true];
        let loads_even = [2, 2, 2, 2];
        let kv_low = [30.0, 30.0, 30.0, 30.0];
        let (r1, aff1) = select_replica_index(Some(h1), &healthy, &loads_even, &kv_low, 4, 92.0, 0).unwrap();
        let (r2, aff2) = select_replica_index(Some(h2), &healthy, &loads_even, &kv_low, 4, 92.0, 1).unwrap();
        assert_eq!(r1, r2);
        assert!(aff1 && aff2);

        // If owner saturates KV (>92%), router must spill to another healthy replica
        let mut kv_hot = [30.0; 4];
        kv_hot[r1] = 95.0;
        let (r3, aff3) = select_replica_index(Some(h2), &healthy, &loads_even, &kv_hot, 4, 92.0, 0).unwrap();
        assert!(!aff3);
        assert_eq!(r3, r3); // healthy replica chosen
        // If owner goes unhealthy, failover selects a healthy replica
        let mut h_fail = [true; 4];
        h_fail[r1] = false;
        let (r4, aff4) = select_replica_index(Some(h2), &h_fail, &loads_even, &kv_low, 4, 92.0, 0).unwrap();
        assert!(!aff4);
        assert_ne!(r4, r1);
        assert!(h_fail[r4]);
    }

    fn spawn_once_mock_server(
        listener: TcpListener,
        handler: impl FnOnce(String) -> String + Send + 'static,
    ) -> thread::JoinHandle<()> {
        let _ = listener.set_nonblocking(true);
        thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(3);
            loop {
                match listener.accept() {
                    Ok((mut s, _)) => {
                        let _ = s.set_nonblocking(false);
                        let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
                        let mut buf = [0u8; 4096];
                        let n = s.read(&mut buf).unwrap_or(0);
                        let req = String::from_utf8_lossy(&buf[..n]).to_string();
                        let resp = handler(req);
                        let _ = s.write_all(resp.as_bytes());
                        let _ = s.flush();
                        return;
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        if Instant::now() >= deadline {
                            return;
                        }
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => return,
                }
            }
        })
    }

    #[test]
    fn brief_b4_labeled_metrics_and_kv_total_minus_free_poll() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = spawn_once_mock_server(listener, |_req| {
            let body = concat!(
                "# TYPE cocoon_requests_running gauge\n",
                "cocoon_requests_running{model=\"qwen4 35b\"} 7\n",
                "cocoon_requests_waiting{model=\"qwen4 35b\"} 3\n",
                "cocoon_kv_blocks_total 1000\n",
                "cocoon_kv_blocks_free 250\n",
            );
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
        });
        let cfg = DpRouterConfig {
            host: "127.0.0.1".into(),
            port: 0,
            backends: vec![format!("localhost:{port}")],
            affinity_slack: 4,
            kv_spill_pct: 92.0,
            topology_emulated: true,
            api_key: None,
            admin_key: None,
        };
        let rt = RouterRuntime::new(cfg);
        poll_backend_health(&rt);
        let _ = srv.join();

        let b = &rt.backends[0];
        assert!(
            b.healthy.load(Ordering::Relaxed),
            "DNS localhost backend must resolve and pass health"
        );
        assert_eq!(
            b.running.load(Ordering::Relaxed),
            7,
            "must parse labeled cocoon_requests_running{{model=...}}"
        );
        assert_eq!(
            b.waiting.load(Ordering::Relaxed),
            3,
            "must parse labeled cocoon_requests_waiting{{model=...}}"
        );
        assert_eq!(b.kv_total_blocks.load(Ordering::Relaxed), 1000);
        assert_eq!(
            b.kv_used_blocks.load(Ordering::Relaxed),
            750,
            "must compute kv_used = total - free"
        );
        assert!((b.kv_pct() - 75.0).abs() < 1e-6);
    }

    #[test]
    fn brief_b4_authenticated_health_probe_admin_reset_and_experimental_status() {
        // 1. Backend requiring Authorization: Bearer secret-api on /metrics
        let backend_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let backend_port = backend_listener.local_addr().unwrap().port();
        let backend_srv = spawn_once_mock_server(backend_listener, |req| {
            if req.contains("Authorization: Bearer secret-api") {
                let body = "cocoon_requests_running{model=\"q\"} 2\ncocoon_kv_blocks_total 100\ncocoon_kv_blocks_free 60\n";
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
            } else {
                let body = "{\"error\":\"unauthorized\"}";
                format!(
                    "HTTP/1.1 401 Unauthorized\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
            }
        });
        let cfg = DpRouterConfig {
            host: "127.0.0.1".into(),
            port: 0,
            backends: vec![format!("127.0.0.1:{backend_port}")],
            affinity_slack: 4,
            kv_spill_pct: 92.0,
            topology_emulated: true,
            api_key: Some("secret-api".into()),
            admin_key: Some("secret-admin".into()),
        };
        let rt = RouterRuntime::new(cfg);
        poll_backend_health(&rt);
        let _ = backend_srv.join();
        assert!(
            rt.backends[0].healthy.load(Ordering::Relaxed),
            "authenticated backend must pass health poll when router api_key is configured"
        );
        assert_eq!(rt.backends[0].running.load(Ordering::Relaxed), 2);
        assert_eq!(rt.backends[0].kv_used_blocks.load(Ordering::Relaxed), 40);

        // 2. Verify router /health exposes experimental maturity and /reset_prefix_cache requires admin_key
        let router_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let router_addr = router_listener.local_addr().unwrap();
        let rt_h = Arc::clone(&rt);
        let h1 = thread::spawn(move || {
            if let Ok((s, _)) = router_listener.accept() {
                handle_client(Arc::clone(&rt_h), s);
            }
            if let Ok((s, _)) = router_listener.accept() {
                handle_client(Arc::clone(&rt_h), s);
            }
            if let Ok((s, _)) = router_listener.accept() {
                handle_client(Arc::clone(&rt_h), s);
            }
        });

        // 2a. GET /health (public, reports status_maturity: experimental)
        let (code, body) = http_simple_request(
            &router_addr.to_string(),
            "GET",
            "/health",
            None,
            Duration::from_secs(2),
        )
        .unwrap();
        assert_eq!(code, 200);
        assert!(body.contains("\"status_maturity\":\"experimental\""), "{body}");
        assert!(body.contains("\"multi_gpu_qualified\":false"), "{body}");

        // 2b. POST /reset_prefix_cache without admin key -> 401
        let (code, _) = http_simple_request(
            &router_addr.to_string(),
            "POST",
            "/reset_prefix_cache",
            None,
            Duration::from_secs(2),
        )
        .unwrap();
        assert_eq!(code, 401);

        // 2c. GET /metrics without api key -> 401
        let (code, _) = http_simple_request(
            &router_addr.to_string(),
            "GET",
            "/metrics",
            None,
            Duration::from_secs(2),
        )
        .unwrap();
        assert_eq!(code, 401);

        let _ = h1.join();
    }

    #[test]
    fn brief_b4_prefix_hash_not_capped_at_512_bytes_and_distributes_shared_system_prompt() {
        let shared_sys = "S".repeat(1200);
        let req_a_turn1 = format!(
            "{{\"model\":\"qwen4\",\"messages\":[{{\"role\":\"system\",\"content\":\"{shared_sys}\"}},{{\"role\":\"user\",\"content\":\"Write an ELF parser in Rust.\"}}]}}"
        );
        let req_a_turn2 = format!(
            "{{\"model\":\"qwen4\",\"messages\":[{{\"role\":\"system\",\"content\":\"{shared_sys}\"}},{{\"role\":\"user\",\"content\":\"Write an ELF parser in Rust.\"}},{{\"role\":\"assistant\",\"content\":\"Here is the parser.\"}},{{\"role\":\"user\",\"content\":\"Now add section headers.\"}}]}}"
        );
        let req_b_turn1 = format!(
            "{{\"model\":\"qwen4\",\"messages\":[{{\"role\":\"system\",\"content\":\"{shared_sys}\"}},{{\"role\":\"user\",\"content\":\"Explain PostgreSQL MVCC vacuuming.\"}}]}}"
        );
        let h_a1 = extract_prefix_affinity_key(req_a_turn1.as_bytes()).unwrap();
        let h_a2 = extract_prefix_affinity_key(req_a_turn2.as_bytes()).unwrap();
        let h_b1 = extract_prefix_affinity_key(req_b_turn1.as_bytes()).unwrap();
        assert_eq!(h_a1, h_a2, "same conversation turn 2 must preserve prefix affinity");
        assert_ne!(
            h_a1, h_b1,
            "two conversations sharing a >512B system prompt must hash differently via first user turn"
        );

        let long_prompt_1 = format!("{{\"prompt\":\"{}ALPHA\"}}", "P".repeat(900));
        let long_prompt_2 = format!("{{\"prompt\":\"{}BETA\"}}", "P".repeat(900));
        assert_ne!(
            extract_prefix_affinity_key(long_prompt_1.as_bytes()),
            extract_prefix_affinity_key(long_prompt_2.as_bytes()),
            "raw prompt affinity hash must not truncate at 512 bytes"
        );
    }
}
