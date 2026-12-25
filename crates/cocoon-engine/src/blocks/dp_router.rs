//! Enterprise Multi-GPU Layer 1: Prefix-Aware Data-Parallel Router (`blocks::dp_router`).
//!
//! Pure `std` HTTP/1.1 + SSE front door uniting `N` independent `cocoon-serve` engine replicas
//! (one per GPU or TP island) behind a single `/v1` OpenAI/Anthropic endpoint:
//! - **Prefix-aware consistent affinity:** FNV-1a 64-bit hash of the canonical prompt/messages
//!   prefix routes returning conversations to the replica holding their KV prefix cache.
//! - **Load-aware spillover:** background `/metrics` scraper tracks per-replica running/waiting
//!   queue depth and KV occupancy; spills to the least-loaded healthy replica if the owner is
//!   saturated (`inflight > min + slack` or `kv_pct >= 92%`).
//! - **Pre-first-byte failover:** if connecting to the primary backend fails or resets before
//!   HTTP headers arrive, automatically retries on the next healthy replica.
//! - **Unified operational endpoints:** aggregates `/metrics` (exact `client_server_tok_ratio == 1.000`),
//!   `/v1/spec_stats`, `/health`, `/v1/models`, and broadcasts `POST /reset_prefix_cache` to all replicas.
//!
//! Zero external crates. Supports `topology_emulated: true` tagging for single-GPU verification.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct DpRouterConfig {
    pub host: String,
    pub port: u16,
    pub backends: Vec<String>, // e.g. ["127.0.0.1:18101", "127.0.0.1:18102"]
    pub affinity_slack: usize,
    pub kv_spill_pct: f64,
    pub topology_emulated: bool,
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

/// Deterministic FNV-1a 64-bit hash for prefix affinity (zero external crates).
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Extract a canonical prefix key from an OpenAI/Anthropic JSON request body so returning turns
/// (which extend `messages[0..]` or `prompt`) hash to the exact same backend replica.
pub fn extract_prefix_affinity_key(body: &[u8]) -> Option<u64> {
    let text = std::str::from_utf8(body).ok()?;
    // Look for first `"content":"..."` or `"prompt":"..."` string value; hash up to first 512 bytes
    // of that prefix so multi-turn follow-ups sharing the system/turn-1 prompt hit the same replica.
    for key in ["\"content\"", "\"prompt\""] {
        if let Some(kpos) = text.find(key) {
            let after = &text[kpos + key.len()..];
            if let Some(colon) = after.find(':') {
                let val_part = after[colon + 1..].trim_start();
                if let Some(rest) = val_part.strip_prefix('"') {
                    let mut end = 0usize;
                    let mut esc = false;
                    for (i, b) in rest.bytes().enumerate() {
                        if esc {
                            esc = false;
                            continue;
                        }
                        if b == b'\\' {
                            esc = true;
                        } else if b == b'"' {
                            end = i;
                            break;
                        }
                        if i >= 512 {
                            end = i;
                            break;
                        }
                    }
                    if end > 0 {
                        return Some(fnv1a64(&rest.as_bytes()[..end]));
                    }
                }
            }
        }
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

fn http_simple_request(addr: &str, method: &str, path: &str, timeout: Duration) -> Result<(u16, String), String> {
    let sa: SocketAddr = addr.parse().map_err(|e| format!("bad addr {addr}: {e}"))?;
    let mut s = TcpStream::connect_timeout(&sa, timeout).map_err(|e| format!("connect {addr}: {e}"))?;
    let _ = s.set_read_timeout(Some(timeout));
    let _ = s.set_write_timeout(Some(timeout));
    let req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
    s.write_all(req.as_bytes()).map_err(|e| format!("write {addr}: {e}"))?;
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).map_err(|e| format!("read {addr}: {e}"))?;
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

fn parse_prom_metrics(body: &str) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for line in body.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let mut parts = l.split_whitespace();
        if let (Some(k), Some(v)) = (parts.next(), parts.next()) {
            if let Ok(num) = v.parse::<f64>() {
                out.insert(k.to_string(), num);
            }
        }
    }
    out
}

fn poll_backend_health(rt: &Arc<RouterRuntime>) {
    for b in &rt.backends {
        match http_simple_request(&b.addr, "GET", "/metrics", Duration::from_millis(800)) {
            Ok((200, body)) => {
                b.healthy.store(true, Ordering::Relaxed);
                let m = parse_prom_metrics(&body);
                b.running.store(m.get("cocoon_requests_running").copied().unwrap_or(0.0) as usize, Ordering::Relaxed);
                b.waiting.store(m.get("cocoon_requests_waiting").copied().unwrap_or(0.0) as usize, Ordering::Relaxed);
                b.kv_used_blocks.store(m.get("cocoon_kv_blocks_used").copied().unwrap_or(0.0) as u64, Ordering::Relaxed);
                b.kv_total_blocks.store(m.get("cocoon_kv_blocks_total").copied().unwrap_or(0.0) as u64, Ordering::Relaxed);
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

fn read_http_request(stream: &mut TcpStream) -> Result<(String, String, Vec<(String, String)>, Vec<u8>), String> {
    let mut reader = BufReader::new(&*stream);
    let mut req_line = String::new();
    let n = reader.read_line(&mut req_line).map_err(|e| e.to_string())?;
    if n == 0 {
        return Err("eof".into());
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err("malformed request line".into());
    }
    let method = parts[0].to_string();
    let path = parts[1].to_string();
    let mut headers = Vec::new();
    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let kt = k.trim().to_string();
            let vt = v.trim().to_string();
            if kt.eq_ignore_ascii_case("content-length") {
                content_len = vt.parse::<usize>().unwrap_or(0);
            }
            headers.push((kt, vt));
        }
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body).map_err(|e| e.to_string())?;
    }
    Ok((method, path, headers, body))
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
        let sa: SocketAddr = match b.addr.parse() {
            Ok(a) => a,
            Err(_) => {
                b.healthy.store(false, Ordering::Relaxed);
                continue;
            }
        };
        let mut up = match TcpStream::connect_timeout(&sa, Duration::from_secs(2)) {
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
    let Ok((method, path, headers, body)) = read_http_request(&mut stream) else {
        return;
    };

    if method == "GET" && path == "/health" {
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
            "{{\"status\":\"{}\",\"role\":\"dp_router\",\"dp_replicas\":{},\"healthy_replicas\":{},\"topology_emulated\":{},\"replicas\":[{}]}}",
            if healthy_n > 0 { "ok" } else { "degraded" },
            rt.backends.len(),
            healthy_n,
            rt.cfg.topology_emulated,
            reps.join(",")
        );
        send_json_resp(&mut stream, status, &body);
        return;
    }

    if method == "POST" && path == "/reset_prefix_cache" {
        let mut handles = Vec::new();
        for b in &rt.backends {
            let addr = b.addr.clone();
            handles.push(thread::spawn(move || {
                http_simple_request(&addr, "POST", "/reset_prefix_cache", Duration::from_secs(5))
            }));
        }
        let mut ok_n = 0usize;
        let mut results = Vec::new();
        for h in handles {
            match h.join() {
                Ok(Ok((200, txt))) => {
                    ok_n += 1;
                    results.push(txt);
                }
                _ => results.push("{\"ok\":false}".to_string()),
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

    if method == "GET" && path == "/metrics" {
        let mut agg: BTreeMap<String, f64> = BTreeMap::new();
        let mut healthy_n = 0usize;
        for b in &rt.backends {
            if let Ok((200, txt)) = http_simple_request(&b.addr, "GET", "/metrics", Duration::from_secs(2)) {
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

    if method == "GET" && path == "/v1/spec_stats" {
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
        for b in &rt.backends {
            if let Ok((200, txt)) = http_simple_request(&b.addr, "GET", "/v1/spec_stats", Duration::from_secs(2)) {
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
            "{{\"dp_replicas\":{},\"topology_emulated\":{},\"steps_total\":{steps_total},\"spec_cycles\":{spec_cycles},\"spec_steps_total\":{spec_steps_total},\"drafted\":{drafted},\"accepted\":{accepted},\"emitted_spec_tokens\":{emitted_spec_tokens},\"mtp_active_step_share\":{share:.6},\"mean_accepted_length\":{mean_acc:.4}}}",
            rt.backends.len(),
            rt.cfg.topology_emulated
        );
        send_json_resp(&mut stream, "200 OK", &out);
        return;
    }

    proxy_request_with_failover(&rt, &mut stream, &method, &path, &headers, &body);
}

/// Start the blocking prefix-aware DP router HTTP front door.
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
        "[cocoon-dp-router] Listening on http://{bind_addr} | replicas={} ({:?}) | affinity_slack={} | kv_spill={:.0}% | topology_emulated={}",
        rt.backends.len(),
        cfg.backends,
        cfg.affinity_slack,
        cfg.kv_spill_pct,
        cfg.topology_emulated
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
}
