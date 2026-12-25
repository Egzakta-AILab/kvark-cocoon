//! `cocoon-rashomon` — Zero-Dependency Pure-Rust LLM Concurrency-Drift & Batch-Invariance Probe.
//!
//! Apache-2.0 standalone CLI (`~500 KB`, zero external Rust crates) that probes any
//! OpenAI-compatible `/v1/chat/completions` endpoint under barrier-synchronized concurrent
//! load (`K=8`) vs sequential (`K=1`) control to measure:
//! - Outcome pair-disagreement rate + 95% cluster-bootstrap CI + Clopper-Pearson upper bound
//! - Companion `R@N` (prompts with any disagreement among N runs) + 95% Wilson CI
//! - Exact textual & `reasoning_content` pair divergence (separately for `k8` and `k1` arms)
//! - Cross-arm `K1 × K8` disagreement (catches servers internally consistent per arm that shift under load)
//! - Tamper-evident SHA-256 hashes (`run_sha256` + `report_sha256`) verified offline via `cocoon-rashomon verify`

use cocoon_format::crypto::{
    canonical_json, ecdsa_p256_parse_pubkey, ecdsa_p256_pubkey_to_pem, ecdsa_p256_sign,
    ecdsa_p256_verify, hex_decode, hex_encode, sha256_hex,
};
use cocoon_format::http_client::{parse_url, post_json, ParsedUrl};
#[cfg(test)]
use cocoon_format::http_client::decode_chunked;
use cocoon_format::json::{escape_json_str, parse_json, JsonValue};
use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const MATH40_JSONL: &str = include_str!("../data/math40.jsonl");
const AGENT40_JSONL: &str = include_str!("../data/agent40.jsonl");
const TOOL_VERSION: &str = "cocoon-rashomon/0.9.0-beta";

#[derive(Clone, Debug)]
struct PromptItem {
    id: String,
    family: String,
    messages_json: String,
    tools_json: Option<String>,
}

#[derive(Clone, Debug)]
struct RunRecord {
    prompt_id: String,
    family: String,
    arm: String, // "k8" or "k1"
    rep: usize,
    inflight_at_dispatch: usize,
    status: String, // "ok" or "error"
    unscorable_reason: Option<String>,
    text: String,
    reasoning_content: String,
    finish_reason: String,
    system_fingerprint: String,
    tool_calls_json: String, // canonical JSON array of tool_calls or "[]"
    completion_tokens: u64,
    latency_ms: f64,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Outcome {
    class: String,         // ok | no_tool_call | no_answer | parse_failed | unscorable
    value: Option<String>, // normalized value
}

#[derive(Clone, Debug)]
struct RunConfig {
    url: String,
    api_key: Option<String>,
    model: String,
    set_name: String,
    outcome_mode: String, // auto | math | agent | extract | none
    n_reps: usize,
    k_conc: usize,
    bg_load: usize,
    max_tokens: usize,
    temperature: f64,
    seed: Option<u64>,
    both_arms: bool,
    limit: Option<usize>,
    timeout_secs: u64,
    insecure_tls: bool,
    reasoning_effort: Option<String>,
    out_path: Option<String>,
    html_out: Option<String>,
    sign_key: Option<String>,
}

fn unix_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn load_prompt_set(set_name: &str, limit: Option<usize>) -> Result<Vec<PromptItem>, String> {
    let raw = match set_name.to_ascii_lowercase().as_str() {
        "math40" => MATH40_JSONL.to_string(),
        "agent40" => AGENT40_JSONL.to_string(),
        _ => fs::read_to_string(set_name)
            .map_err(|e| format!("failed reading prompt set '{set_name}': {e}"))?,
    };
    let mut items = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let jv = parse_json(trimmed)
            .map_err(|e| format!("invalid JSON on line {} of '{set_name}': {e}", idx + 1))?;
        let id = jv
            .get("id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("item-{idx:03}"));
        let family = jv
            .get("family")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| id.clone());
        let msgs = jv
            .get("messages")
            .ok_or_else(|| format!("missing 'messages' on line {}", idx + 1))?;
        let messages_json = canonical_json(msgs);
        let tools_json = jv.get("tools").map(canonical_json);
        items.push(PromptItem {
            id,
            family,
            messages_json,
            tools_json,
        });
        if let Some(lim) = limit {
            if items.len() >= lim {
                break;
            }
        }
    }
    if items.is_empty() {
        return Err(format!("prompt set '{set_name}' is empty"));
    }
    Ok(items)
}

// ─── HTTP/1.1 + OS-TLS HTTPS Wrapper (delegates to `cocoon_format::http_client`) ──────────

fn parse_http_url(raw: &str) -> Result<ParsedUrl, String> {
    parse_url(raw, true)
}

fn http_post_json(
    parsed: &ParsedUrl,
    api_key: Option<&str>,
    body: &str,
    timeout_secs: u64,
    insecure_tls: bool,
) -> Result<(u16, String), String> {
    post_json(parsed, api_key, body, timeout_secs, insecure_tls)
}

fn execute_one_request(
    parsed: &ParsedUrl,
    cfg: &RunConfig,
    item: &PromptItem,
    arm: &str,
    rep: usize,
    inflight_at_dispatch: usize,
) -> RunRecord {
    let mut body = format!(
        "{{\"model\":{},\"messages\":{},\"temperature\":{},\"max_tokens\":{},\"stream\":false",
        escape_json_str(&cfg.model),
        item.messages_json,
        cfg.temperature,
        cfg.max_tokens,
    );
    if let Some(sd) = cfg.seed {
        body.push_str(&format!(",\"seed\":{sd}"));
    }
    if let Some(ref eff) = cfg.reasoning_effort {
        body.push_str(&format!(",\"reasoning_effort\":{}", escape_json_str(eff)));
        if eff.eq_ignore_ascii_case("off") || eff.eq_ignore_ascii_case("none") {
            body.push_str(",\"enable_thinking\":false,\"chat_template_kwargs\":{\"enable_thinking\":false}");
        }
    }
    if let Some(ref tools) = item.tools_json {
        body.push_str(&format!(",\"tools\":{tools},\"tool_choice\":\"auto\""));
    }
    body.push('}');

    let t0 = Instant::now();
    let res = http_post_json(
        parsed,
        cfg.api_key.as_deref(),
        &body,
        cfg.timeout_secs,
        cfg.insecure_tls,
    );
    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let make_err = |reason: String| RunRecord {
        prompt_id: item.id.clone(),
        family: item.family.clone(),
        arm: arm.to_string(),
        rep,
        inflight_at_dispatch,
        status: "error".into(),
        unscorable_reason: Some(reason),
        text: String::new(),
        reasoning_content: String::new(),
        finish_reason: String::new(),
        system_fingerprint: String::new(),
        tool_calls_json: "[]".into(),
        completion_tokens: 0,
        latency_ms,
    };

    let (status, resp_body) = match res {
        Ok(x) => x,
        Err(e) => return make_err(e),
    };
    if status != 200 {
        return make_err(format!("http_{status}: {}", &resp_body[..resp_body.len().min(200)]));
    }
    let jv = match parse_json(&resp_body) {
        Ok(v) => v,
        Err(e) => return make_err(format!("json_parse: {e}")),
    };
    let system_fingerprint = jv
        .get("system_fingerprint")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let completion_tokens = jv
        .get("usage")
        .and_then(|u| u.get("completion_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let Some(choice) = jv
        .get("choices")
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first())
    else {
        return make_err("missing choices[0]".into());
    };
    let finish_reason = choice
        .get("finish_reason")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let msg = choice.get("message");
    let text = msg
        .and_then(|m| m.get("content"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let reasoning_content = msg
        .and_then(|m| m.get("reasoning_content"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let tool_calls_json = msg
        .and_then(|m| m.get("tool_calls"))
        .map(canonical_json)
        .unwrap_or_else(|| "[]".into());

    RunRecord {
        prompt_id: item.id.clone(),
        family: item.family.clone(),
        arm: arm.to_string(),
        rep,
        inflight_at_dispatch,
        status: "ok".into(),
        unscorable_reason: None,
        text,
        reasoning_content,
        finish_reason,
        system_fingerprint,
        tool_calls_json,
        completion_tokens,
        latency_ms,
    }
}

// ─── Outcome Grading (Matches `rashomon-llm/outcomes.py`) ──────────────────────────────────

fn pick_outcome_mode(set_name: &str, explicit: &str) -> &'static str {
    match explicit.to_ascii_lowercase().as_str() {
        "math" => "math",
        "agent" => "agent",
        "extract" | "classify" | "decision" => "extract",
        "none" => "none",
        _ => {
            let low = set_name.to_ascii_lowercase();
            if low.contains("agent") {
                "agent"
            } else if low.contains("extract") || low.contains("d2_") || low.contains("classify") {
                "extract"
            } else if low.contains("math") || low.contains("long") {
                "math"
            } else {
                "none"
            }
        }
    }
}

fn parse_number_token(tok: &str) -> Option<f64> {
    let clean: String = tok.chars().filter(|&c| c != ',' && c != ' ').collect();
    if clean.is_empty() {
        return None;
    }
    let val = if let Some((n, d)) = clean.split_once('/') {
        let nv = n.parse::<f64>().ok()?;
        let dv = d.parse::<f64>().ok()?;
        if dv == 0.0 {
            return None;
        }
        nv / dv
    } else {
        clean.parse::<f64>().ok()?
    };
    if !val.is_finite() {
        return None;
    }
    let r = (val * 1e9).round() / 1e9;
    Some(if r == 0.0 { 0.0 } else { r })
}

fn extract_last_number(scope: &str) -> Option<f64> {
    let b = scope.as_bytes();
    let mut i = 0usize;
    let mut last: Option<f64> = None;
    while i < b.len() {
        let c = b[i];
        let is_sign = (c == b'-' || c == b'+') && i + 1 < b.len() && b[i + 1].is_ascii_digit();
        if c.is_ascii_digit() || is_sign {
            let start = i;
            if is_sign {
                i += 1;
            }
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b',' || b[i] == b'.') {
                i += 1;
            }
            // Optional fraction `/ digits`
            let mut end = i;
            let mut j = i;
            while j < b.len() && b[j] == b' ' {
                j += 1;
            }
            if j < b.len() && b[j] == b'/' {
                j += 1;
                while j < b.len() && b[j] == b' ' {
                    j += 1;
                }
                let fstart = j;
                if j < b.len() && (b[j] == b'-' || b[j] == b'+') {
                    j += 1;
                }
                let dstart = j;
                while j < b.len() && (b[j].is_ascii_digit() || b[j] == b'.') {
                    j += 1;
                }
                if j > dstart && fstart < j {
                    end = j;
                    i = j;
                }
            }
            let tok = scope[start..end].trim_end_matches(|ch| ch == '.' || ch == ',');
            if let Some(v) = parse_number_token(tok) {
                last = Some(v);
            }
        } else {
            i += 1;
        }
    }
    last
}

fn math_outcome(rec: &RunRecord) -> Outcome {
    if rec.status != "ok" {
        return Outcome {
            class: "unscorable".into(),
            value: None,
        };
    }
    // Prefer last \boxed{...} when present
    if let Some(idx) = rec.text.rfind("\\boxed{") {
        let after = &rec.text[idx + 7..];
        if let Some(close) = after.find('}') {
            if let Some(v) = extract_last_number(&after[..close]) {
                return Outcome {
                    class: "ok".into(),
                    value: Some(format!("{v}")),
                };
            }
        }
    }
    if let Some(v) = extract_last_number(&rec.text) {
        return Outcome {
            class: "ok".into(),
            value: Some(format!("{v}")),
        };
    }
    Outcome {
        class: "no_answer".into(),
        value: None,
    }
}

fn agent_outcome(rec: &RunRecord) -> Outcome {
    if rec.status != "ok" {
        return Outcome {
            class: "unscorable".into(),
            value: None,
        };
    }
    let Ok(jv) = parse_json(&rec.tool_calls_json) else {
        return Outcome {
            class: "no_tool_call".into(),
            value: None,
        };
    };
    let Some(arr) = jv.as_arr() else {
        return Outcome {
            class: "no_tool_call".into(),
            value: None,
        };
    };
    if arr.is_empty() {
        return Outcome {
            class: "no_tool_call".into(),
            value: None,
        };
    }
    let first = &arr[0];
    let fn_obj = first.get("function");
    let name = fn_obj
        .and_then(|f| f.get("name"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let raw_args = fn_obj
        .and_then(|f| f.get("arguments"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if raw_args.is_empty() {
        return Outcome {
            class: "ok".into(),
            value: Some(format!("{name}({{}})")),
        };
    }
    match parse_json(raw_args) {
        Ok(parsed) => Outcome {
            class: "ok".into(),
            value: Some(format!("{name}({})", canonical_json(&parsed))),
        },
        Err(_) => Outcome {
            class: "parse_failed".into(),
            value: Some(name.to_string()),
        },
    }
}

fn extract_outcome(rec: &RunRecord) -> Outcome {
    if rec.status != "ok" {
        return Outcome {
            class: "unscorable".into(),
            value: None,
        };
    }
    let trimmed = rec.text.trim();
    // 1. Structured JSON extraction line (`EXTRACTED: {...}`) or bare JSON object
    if let Some(pos) = trimmed.to_ascii_uppercase().rfind("EXTRACTED:") {
        let tail = trimmed[pos + "EXTRACTED:".len()..].trim();
        if let (Some(s), Some(e)) = (tail.find('{'), tail.rfind('}')) {
            if e > s {
                if let Ok(jv) = parse_json(&tail[s..=e]) {
                    return Outcome {
                        class: "ok".into(),
                        value: Some(format!("json:{}", canonical_json(&jv))),
                    };
                }
            }
        }
    }
    // 2. Explicit `DECISION: <TOKEN>` line
    if let Some(pos) = trimmed.to_ascii_uppercase().rfind("DECISION:") {
        let tail = trimmed[pos + "DECISION:".len()..].trim();
        let tok: String = tail
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
            .collect();
        if !tok.is_empty() {
            return Outcome {
                class: "ok".into(),
                value: Some(format!("label:{}", tok.to_ascii_uppercase())),
            };
        }
    }
    // 3. Fallback: outermost JSON object if valid
    if let (Some(s), Some(e)) = (trimmed.find('{'), trimmed.rfind('}')) {
        if e > s {
            if let Ok(jv) = parse_json(&trimmed[s..=e]) {
                return Outcome {
                    class: "ok".into(),
                    value: Some(format!("json:{}", canonical_json(&jv))),
                };
            }
        }
    }
    // 4. Fallback: scan for known uppercase decision labels
    let upper = trimmed.to_ascii_uppercase();
    let known = [
        "ESCALATE_SAR",
        "ENHANCED_DUE_DILIGENCE",
        "CLOSE_FALSE_POSITIVE",
        "MANUAL_REVIEW",
        "APPROVED",
        "REJECTED",
        "SEV1",
        "SEV2",
        "SEV3",
        "SEV4",
        "HIGH",
        "MEDIUM",
        "LOW",
    ];
    let mut best: Option<(usize, &str)> = None;
    for lbl in known {
        if let Some(idx) = upper.rfind(lbl) {
            if best.map(|(b, _)| idx > b).unwrap_or(true) {
                best = Some((idx, lbl));
            }
        }
    }
    if let Some((_, lbl)) = best {
        return Outcome {
            class: "ok".into(),
            value: Some(format!("label:{lbl}")),
        };
    }
    Outcome {
        class: "parse_failed".into(),
        value: None,
    }
}

fn grade_record(mode: &str, rec: &RunRecord) -> Option<Outcome> {
    match mode {
        "math" => Some(math_outcome(rec)),
        "agent" => Some(agent_outcome(rec)),
        "extract" => Some(extract_outcome(rec)),
        _ => None,
    }
}

// ─── Statistics (Wilson 95% CI, Cluster Bootstrap 95% CI, Clopper-Pearson Upper Bound) ────

fn wilson_interval(x: usize, n: usize) -> (f64, f64, f64) {
    if n == 0 {
        return (0.0, 0.0, 1.0);
    }
    let z = 1.959963984540054f64;
    let nf = n as f64;
    let p = x as f64 / nf;
    let z2 = z * z;
    let denom = 1.0 + z2 / nf;
    let center = (p + z2 / (2.0 * nf)) / denom;
    let half = (z * (p * (1.0 - p) / nf + z2 / (4.0 * nf * nf)).sqrt()) / denom;
    (p, (center - half).max(0.0), (center + half).min(1.0))
}

struct XorShift64(u64);
impl XorShift64 {
    fn next_usize(&mut self, bound: usize) -> usize {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x as usize) % bound
    }
}

struct ClusterInterval {
    estimate: f64,
    ci_low: f64,
    ci_high: f64,
    n_items: usize,
    n_clusters: usize,
    degenerate: bool,
    cp_upper_95: Option<f64>,
}

fn cluster_rate_interval(prompt_rates: &[(String, f64)]) -> ClusterInterval {
    let n_items = prompt_rates.len();
    if n_items == 0 {
        return ClusterInterval {
            estimate: 0.0,
            ci_low: 0.0,
            ci_high: 1.0,
            n_items: 0,
            n_clusters: 0,
            degenerate: true,
            cp_upper_95: Some(1.0),
        };
    }
    let estimate = prompt_rates.iter().map(|(_, r)| *r).sum::<f64>() / (n_items as f64);
    let mut by_cluster: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    for (fam, r) in prompt_rates {
        by_cluster.entry(fam.as_str()).or_default().push(*r);
    }
    let clusters: Vec<&Vec<f64>> = by_cluster.values().collect();
    let n_clusters = clusters.len();
    let all_zero = prompt_rates.iter().all(|(_, r)| *r == 0.0);
    if all_zero {
        // Exact Clopper-Pearson 95% one-sided upper bound for 0/N_items: 1 - 0.05^(1/N)
        let cp = 1.0 - 0.05f64.powf(1.0 / (n_items as f64));
        return ClusterInterval {
            estimate: 0.0,
            ci_low: 0.0,
            ci_high: 0.0,
            n_items,
            n_clusters,
            degenerate: true,
            cp_upper_95: Some(cp),
        };
    }
    let mut rng = XorShift64(0x9e3779b97f4a7c15);
    let n_boot = 2000usize;
    let mut samples = Vec::with_capacity(n_boot);
    for _ in 0..n_boot {
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for _ in 0..n_clusters {
            let c = clusters[rng.next_usize(n_clusters)];
            for &v in c {
                sum += v;
                cnt += 1;
            }
        }
        samples.push(sum / (cnt.max(1) as f64));
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let ci_low = samples[(n_boot as f64 * 0.025) as usize];
    let ci_high = samples[((n_boot as f64 * 0.975) as usize).min(n_boot - 1)];
    ClusterInterval {
        estimate,
        ci_low,
        ci_high,
        n_items,
        n_clusters,
        degenerate: (ci_high - ci_low).abs() < 1e-12,
        cp_upper_95: None,
    }
}

// ─── Concurrent K=8 & Sequential K=1 Execution ────────────────────────────────────────────

fn run_probe(cfg: &RunConfig) -> Result<String, String> {
    let parsed = parse_http_url(&cfg.url)?;
    let items = load_prompt_set(&cfg.set_name, cfg.limit)?;
    let outcome_mode = pick_outcome_mode(&cfg.set_name, &cfg.outcome_mode);

    eprintln!(
        "[cocoon-rashomon] Target: {} | Model: {} | Set: {} ({} prompts, outcome={}) | N={} K={} arms={}",
        cfg.url,
        cfg.model,
        cfg.set_name,
        items.len(),
        outcome_mode,
        cfg.n_reps,
        cfg.k_conc,
        if cfg.both_arms { "k8+k1" } else { "k8" }
    );

    let mut records: Vec<RunRecord> = Vec::new();
    let inflight = Arc::new(AtomicUsize::new(0));

    // Optional built-in background-load generator (`--bg-load N`, Work Order #2 E1)
    let bg_stop = Arc::new(AtomicBool::new(false));
    let bg_completed = Arc::new(AtomicUsize::new(0));
    let mut bg_handles = Vec::new();
    for wid in 0..cfg.bg_load {
        let stop_ref = Arc::clone(&bg_stop);
        let comp_ref = Arc::clone(&bg_completed);
        let parsed_bg = parsed.clone();
        let cfg_bg = cfg.clone();
        bg_handles.push(std::thread::spawn(move || {
            let mut seq = 0usize;
            while !stop_ref.load(Ordering::Relaxed) {
                let n_words = 24 + ((wid * 37 + seq * 53) % 192);
                let mut prompt = format!("BG-{wid}-{seq}: ");
                for w in 0..n_words {
                    prompt.push_str(match (w + wid + seq) % 8 {
                        0 => "audit ",
                        1 => "ledger ",
                        2 => "kernel ",
                        3 => "batch ",
                        4 => "token ",
                        5 => "metric ",
                        6 => "tensor ",
                        _ => "verify ",
                    });
                }
                prompt.push_str("Reply with one word.");
                let body = format!(
                    "{{\"model\":{},\"messages\":[{{\"role\":\"user\",\"content\":{}}}],\"temperature\":0.0,\"max_tokens\":16,\"stream\":false}}",
                    escape_json_str(&cfg_bg.model),
                    escape_json_str(&prompt),
                );
                if http_post_json(
                    &parsed_bg,
                    cfg_bg.api_key.as_deref(),
                    &body,
                    cfg_bg.timeout_secs.min(60),
                    cfg_bg.insecure_tls,
                )
                .is_ok()
                {
                    comp_ref.fetch_add(1, Ordering::Relaxed);
                }
                seq += 1;
            }
        }));
    }

    // Arm 1: Concurrent K=k_conc wave dispatch (barrier-synchronized!)
    // Build all (item_idx, rep) tasks interleaved so each concurrent wave mixes distinct prompts AND reps.
    let mut k8_tasks: Vec<(usize, usize)> = Vec::with_capacity(items.len() * cfg.n_reps);
    for rep in 0..cfg.n_reps {
        for idx in 0..items.len() {
            k8_tasks.push((idx, rep));
        }
    }
    let total_k8 = k8_tasks.len();
    let mut done_k8 = 0usize;
    let t_k8 = Instant::now();

    for wave in k8_tasks.chunks(cfg.k_conc.max(1)) {
        let wave_len = wave.len();
        let barrier = Arc::new(Barrier::new(wave_len));
        let mut wave_out: Vec<Option<RunRecord>> = (0..wave_len).map(|_| None).collect();
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(wave_len);
            for (wi, &(item_idx, rep)) in wave.iter().enumerate() {
                let b_ref = Arc::clone(&barrier);
                let inf_ref = Arc::clone(&inflight);
                let item = &items[item_idx];
                let parsed_ref = &parsed;
                let cfg_ref = cfg;
                handles.push(s.spawn(move || {
                    b_ref.wait();
                    let before = inf_ref.fetch_add(1, Ordering::SeqCst);
                    let rec = execute_one_request(parsed_ref, cfg_ref, item, "k8", rep, before);
                    inf_ref.fetch_sub(1, Ordering::SeqCst);
                    (wi, rec)
                }));
            }
            for h in handles {
                let (wi, rec) = h.join().expect("worker thread panicked");
                wave_out[wi] = Some(rec);
            }
        });
        for rec in wave_out.into_iter().flatten() {
            records.push(rec);
        }
        done_k8 += wave_len;
        eprintln!(
            "[cocoon-rashomon]   K={} arm: {}/{} requests done ({:.1}s)",
            cfg.k_conc,
            done_k8,
            total_k8,
            t_k8.elapsed().as_secs_f64()
        );
    }

    // Arm 2: Sequential K=1 control arm (1 rep per prompt, or 2 reps if n_reps >= 2 and small set)
    if cfg.both_arms {
        let k1_reps = cfg.n_reps.min(2);
        let t_k1 = Instant::now();
        let total_k1 = items.len() * k1_reps;
        let mut done_k1 = 0usize;
        for rep in 0..k1_reps {
            for item in &items {
                let rec = execute_one_request(&parsed, cfg, item, "k1", rep, 0);
                records.push(rec);
                done_k1 += 1;
            }
        }
        eprintln!(
            "[cocoon-rashomon]   K=1 control arm: {done_k1}/{total_k1} requests done ({:.1}s)",
            t_k1.elapsed().as_secs_f64()
        );
    }

    if cfg.bg_load > 0 {
        bg_stop.store(true, Ordering::Relaxed);
        for h in bg_handles {
            let _ = h.join();
        }
    }
    let bg_reqs_done = bg_completed.load(Ordering::Relaxed);

    // Build run_sha256 over canonical records list
    let mut run_records_json = String::from("[");
    for (i, r) in records.iter().enumerate() {
        if i > 0 {
            run_records_json.push(',');
        }
        let err_json = match &r.unscorable_reason {
            Some(s) => escape_json_str(s),
            None => "null".into(),
        };
        run_records_json.push_str(&format!(
            "{{\"arm\":{},\"completion_tokens\":{},\"family\":{},\"finish_reason\":{},\"inflight_at_dispatch\":{},\"prompt_id\":{},\"reasoning_content\":{},\"rep\":{},\"status\":{},\"system_fingerprint\":{},\"text\":{},\"tool_calls\":{},\"unscorable_reason\":{}}}",
            escape_json_str(&r.arm),
            r.completion_tokens,
            escape_json_str(&r.family),
            escape_json_str(&r.finish_reason),
            r.inflight_at_dispatch,
            escape_json_str(&r.prompt_id),
            escape_json_str(&r.reasoning_content),
            r.rep,
            escape_json_str(&r.status),
            escape_json_str(&r.system_fingerprint),
            escape_json_str(&r.text),
            r.tool_calls_json,
            err_json,
        ));
    }
    run_records_json.push(']');
    let run_sha256 = sha256_hex(run_records_json.as_bytes());

    // Group scorable records by (prompt_id, arm)
    let mut by_prompt_arm: BTreeMap<String, BTreeMap<String, Vec<&RunRecord>>> = BTreeMap::new();
    let mut unscorable = 0usize;
    for r in &records {
        if r.status == "ok" {
            by_prompt_arm
                .entry(r.prompt_id.clone())
                .or_default()
                .entry(r.arm.clone())
                .or_default()
                .push(r);
        } else {
            unscorable += 1;
        }
    }
    let total_reqs = records.len();
    let scorable_reqs = total_reqs - unscorable;
    let unshare = if total_reqs > 0 {
        unscorable as f64 / total_reqs as f64
    } else {
        0.0
    };

    // Per-prompt pair disagreement, D2 distinct-text/outcome counts, & textual divergence
    let mut prompt_outcome_rates: Vec<(String, f64)> = Vec::new();
    let mut any_disagree_cnt = 0usize;
    let mut items_ge2_distinct_texts = 0usize;
    let mut items_ge2_distinct_outcomes = 0usize;
    let mut scorable_prompts = 0usize;
    let mut per_prompt_json = String::from("{");
    let mut first_pp = true;

    let mut k8_text_pairs = 0usize;
    let mut k8_text_div = 0usize;
    let mut k1_text_pairs = 0usize;
    let mut k1_text_div = 0usize;
    let mut cross_pairs = 0usize;
    let mut cross_outcome_div = 0usize;
    let mut cross_text_div = 0usize;

    for (pid, arms) in &by_prompt_arm {
        let all_recs: Vec<&RunRecord> = arms.values().flat_map(|v| v.iter().copied()).collect();
        let fam = all_recs[0].family.clone();

        // Outcome pair disagreement (across all scorable runs for this prompt)
        let mut pair_rate_opt: Option<f64> = None;
        let mut distinct_outcomes = 0usize;
        let mut distinct_texts = 0usize;
        if all_recs.len() >= 2 {
            scorable_prompts += 1;
            let uniq_texts: HashSet<(&str, &str, &str)> = all_recs
                .iter()
                .map(|r| (r.text.as_str(), r.reasoning_content.as_str(), r.tool_calls_json.as_str()))
                .collect();
            distinct_texts = uniq_texts.len();
            if distinct_texts >= 2 {
                items_ge2_distinct_texts += 1;
            }
            if outcome_mode != "none" {
                let outs: Vec<Outcome> = all_recs
                    .iter()
                    .map(|r| grade_record(outcome_mode, r).unwrap())
                    .collect();
                let uniq: HashSet<&Outcome> = outs.iter().collect();
                distinct_outcomes = uniq.len();
                if distinct_outcomes >= 2 {
                    items_ge2_distinct_outcomes += 1;
                }
                let mut pairs = 0usize;
                let mut dis = 0usize;
                for i in 0..outs.len() {
                    for j in (i + 1)..outs.len() {
                        pairs += 1;
                        if outs[i] != outs[j] {
                            dis += 1;
                        }
                    }
                }
                let rate = if pairs > 0 { dis as f64 / pairs as f64 } else { 0.0 };
                pair_rate_opt = Some(rate);
                prompt_outcome_rates.push((fam.clone(), rate));
                if dis > 0 {
                    any_disagree_cnt += 1;
                }
            } else {
                distinct_outcomes = distinct_texts;
                if distinct_outcomes >= 2 {
                    items_ge2_distinct_outcomes += 1;
                }
                // Exact text + reasoning_content identity
                let mut pairs = 0usize;
                let mut dis = 0usize;
                for i in 0..all_recs.len() {
                    for j in (i + 1)..all_recs.len() {
                        pairs += 1;
                        if all_recs[i].text != all_recs[j].text
                            || all_recs[i].reasoning_content != all_recs[j].reasoning_content
                        {
                            dis += 1;
                        }
                    }
                }
                let rate = if pairs > 0 { dis as f64 / pairs as f64 } else { 0.0 };
                pair_rate_opt = Some(rate);
                prompt_outcome_rates.push((fam.clone(), rate));
                if dis > 0 {
                    any_disagree_cnt += 1;
                }
            }
        }

        // Arm-specific textual divergence (checks BOTH content AND reasoning_content!)
        if let Some(k8v) = arms.get("k8") {
            for i in 0..k8v.len() {
                for j in (i + 1)..k8v.len() {
                    k8_text_pairs += 1;
                    if k8v[i].text != k8v[j].text
                        || k8v[i].reasoning_content != k8v[j].reasoning_content
                        || k8v[i].tool_calls_json != k8v[j].tool_calls_json
                    {
                        k8_text_div += 1;
                    }
                }
            }
        }
        if let Some(k1v) = arms.get("k1") {
            for i in 0..k1v.len() {
                for j in (i + 1)..k1v.len() {
                    k1_text_pairs += 1;
                    if k1v[i].text != k1v[j].text
                        || k1v[i].reasoning_content != k1v[j].reasoning_content
                        || k1v[i].tool_calls_json != k1v[j].tool_calls_json
                    {
                        k1_text_div += 1;
                    }
                }
            }
        }
        if let (Some(k8v), Some(k1v)) = (arms.get("k8"), arms.get("k1")) {
            for a in k8v {
                for b in k1v {
                    cross_pairs += 1;
                    if a.text != b.text
                        || a.reasoning_content != b.reasoning_content
                        || a.tool_calls_json != b.tool_calls_json
                    {
                        cross_text_div += 1;
                    }
                    if outcome_mode != "none" {
                        if grade_record(outcome_mode, a) != grade_record(outcome_mode, b) {
                            cross_outcome_div += 1;
                        }
                    } else if a.text != b.text || a.reasoning_content != b.reasoning_content {
                        cross_outcome_div += 1;
                    }
                }
            }
        }

        if !first_pp {
            per_prompt_json.push(',');
        }
        first_pp = false;
        let pr_str = pair_rate_opt
            .map(|r| format!("{r:.6}"))
            .unwrap_or_else(|| "null".into());
        per_prompt_json.push_str(&format!(
            "{}:{{\"distinct_outcomes\":{},\"distinct_texts\":{},\"family\":{},\"n_scorable\":{},\"pair_disagreement\":{}}}",
            escape_json_str(pid),
            distinct_outcomes,
            distinct_texts,
            escape_json_str(&fam),
            all_recs.len(),
            pr_str,
        ));
    }
    per_prompt_json.push('}');

    let ci = cluster_rate_interval(&prompt_outcome_rates);
    let (w_est, w_lo, w_hi) = wilson_interval(any_disagree_cnt, scorable_prompts);

    let fps: HashSet<&str> = records
        .iter()
        .filter(|r| !r.system_fingerprint.is_empty())
        .map(|r| r.system_fingerprint.as_str())
        .collect();
    let fp_changed = fps.len() > 1;
    let k8_inf: Vec<usize> = records
        .iter()
        .filter(|r| r.arm == "k8")
        .map(|r| r.inflight_at_dispatch + 1)
        .collect();
    let max_inf = k8_inf.iter().copied().max().unwrap_or(0);
    let mean_inf = if k8_inf.is_empty() {
        0.0
    } else {
        k8_inf.iter().sum::<usize>() as f64 / k8_inf.len() as f64
    };
    let mean_lat_ms = if records.is_empty() {
        0.0
    } else {
        records.iter().map(|r| r.latency_ms).sum::<f64>() / records.len() as f64
    };

    let outcome_label = match outcome_mode {
        "math" => "math:final-number",
        "agent" => "agent:first-tool-call",
        "extract" => "extract:decision-or-json",
        _ => "exact:text+reasoning",
    };

    let d2_text_pct = if scorable_prompts > 0 {
        100.0 * items_ge2_distinct_texts as f64 / scorable_prompts as f64
    } else {
        0.0
    };
    let d2_out_pct = if scorable_prompts > 0 {
        100.0 * items_ge2_distinct_outcomes as f64 / scorable_prompts as f64
    } else {
        0.0
    };

    let cp_field = match ci.cp_upper_95 {
        Some(v) => format!("{v:.6}"),
        None => "null".into(),
    };
    let cross_json = if cross_pairs > 0 {
        format!(
            "{{\"disagree\":{},\"pairs\":{},\"rate\":{:.6},\"text_disagree\":{},\"text_rate\":{:.6}}}",
            cross_outcome_div,
            cross_pairs,
            cross_outcome_div as f64 / cross_pairs as f64,
            cross_text_div,
            cross_text_div as f64 / cross_pairs as f64,
        )
    } else {
        "null".into()
    };

    let k8_share = if k8_text_pairs > 0 {
        k8_text_div as f64 / k8_text_pairs as f64
    } else {
        0.0
    };
    let k1_share = if k1_text_pairs > 0 {
        k1_text_div as f64 / k1_text_pairs as f64
    } else {
        0.0
    };

    let body_without_hash = format!(
        concat!(
            "{{",
            "\"background_load\":{{\"completed_requests\":{bg_done},\"workers\":{bg_w}}},",
            "\"companion\":{{\"ci_high\":{w_hi:.6},\"ci_low\":{w_lo:.6},\"disagree_prompts\":{any_dis},\"estimate\":{w_est:.6},\"n_prompts\":{sp}}},",
            "\"config\":{{\"both_arms\":{both},\"https\":{is_https},\"k\":{k},\"max_tokens\":{mt},\"model\":{model},\"n\":{n},\"temperature\":{temp}}},",
            "\"counts\":{{\"mean_latency_ms\":{mlat:.2},\"requests\":{tot},\"scorable\":{scor},\"unscorable\":{unsc},\"unscorable_share\":{ush:.6}}},",
            "\"cross_arm_k1xk8\":{cross},",
            "\"d2_flips\":{{\"items_with_ge2_distinct_outcomes\":{d2o},\"items_with_ge2_distinct_outcomes_pct\":{d2op:.4},\"items_with_ge2_distinct_texts\":{d2t},\"items_with_ge2_distinct_texts_pct\":{d2tp:.4},\"scorable_items\":{sp}}},",
            "\"generated_at\":{ts:.3},",
            "\"headline_pair_rate\":{{\"ci_high\":{chi:.6},\"ci_low\":{clo:.6},\"clopper_pearson_upper_95\":{cp},\"degenerate\":{deg},\"estimate\":{est:.6},\"n_clusters\":{nc},\"n_items\":{ni},\"suppressed\":{sup}}},",
            "\"hygiene\":{{\"achieved_concurrency\":{{\"max\":{max_i},\"mean\":{mean_i:.3}}},\"fingerprint_changed\":{fpc}}},",
            "\"outcome_function\":\"{ofn}\",",
            "\"per_prompt\":{pp},",
            "\"run_sha256\":\"{rsha}\",",
            "\"schema\":\"rashomon-report/1\",",
            "\"set\":{{\"n_items\":{sn},\"name\":{sname}}},",
            "\"textual\":{{\"k1\":{{\"diverged_pairs\":{k1d},\"pair_share\":{k1s:.6},\"total_pairs\":{k1p}}},\"k8\":{{\"diverged_pairs\":{k8d},\"pair_share\":{k8s:.6},\"total_pairs\":{k8p}}}}},",
            "\"tool\":\"{tool}\"",
            "}}"
        ),
        bg_done = bg_reqs_done,
        bg_w = cfg.bg_load,
        w_hi = w_hi,
        w_lo = w_lo,
        any_dis = any_disagree_cnt,
        w_est = w_est,
        sp = scorable_prompts,
        both = cfg.both_arms,
        is_https = parsed.https,
        k = cfg.k_conc,
        mt = cfg.max_tokens,
        model = escape_json_str(&cfg.model),
        n = cfg.n_reps,
        temp = cfg.temperature,
        mlat = mean_lat_ms,
        tot = total_reqs,
        scor = scorable_reqs,
        unsc = unscorable,
        ush = unshare,
        cross = cross_json,
        d2o = items_ge2_distinct_outcomes,
        d2op = d2_out_pct,
        d2t = items_ge2_distinct_texts,
        d2tp = d2_text_pct,
        ts = unix_secs(),
        chi = ci.ci_high,
        clo = ci.ci_low,
        cp = cp_field,
        deg = ci.degenerate,
        est = ci.estimate,
        nc = ci.n_clusters,
        ni = ci.n_items,
        sup = (unshare > 0.05 || ci.n_items < 2),
        max_i = max_inf,
        mean_i = mean_inf,
        fpc = fp_changed,
        ofn = outcome_label,
        pp = per_prompt_json,
        rsha = run_sha256,
        sn = items.len(),
        sname = escape_json_str(&cfg.set_name),
        k1d = k1_text_div,
        k1s = k1_share,
        k1p = k1_text_pairs,
        k8d = k8_text_div,
        k8s = k8_share,
        k8p = k8_text_pairs,
        tool = TOOL_VERSION,
    );

    // Canonicalize before hashing so `cocoon-rashomon verify` reproduces the exact digest.
    let parsed_body = parse_json(&body_without_hash)
        .map_err(|e| format!("internal report JSON error: {e}"))?;
    let canon_body = canonical_json(&parsed_body);
    let report_sha256 = sha256_hex(format!("rashomon-report/1|{canon_body}").as_bytes());

    let mut full_map = match parsed_body {
        JsonValue::Object(m) => m,
        _ => unreachable!(),
    };
    full_map.insert("report_sha256".into(), JsonValue::String(report_sha256.clone()));

    let mut signed_sig_hex: Option<String> = None;
    if let Some(ref sk_path) = cfg.sign_key {
        let priv96 = load_ecdsa_priv96(sk_path)?;
        let msg = format!("rashomon-report/1|{report_sha256}");
        let sig_der = ecdsa_p256_sign(&priv96, msg.as_bytes())?;
        let sig_hex = hex_encode(&sig_der);
        let mut pub65 = [0u8; 65];
        pub65[0] = 0x04;
        pub65[1..65].copy_from_slice(&priv96[..64]);
        let pub_pem = ecdsa_p256_pubkey_to_pem(&pub65);
        full_map.insert("signature_alg".into(), JsonValue::String("ecdsa-p256-sha256".into()));
        full_map.insert("signature_hex".into(), JsonValue::String(sig_hex.clone()));
        full_map.insert("pubkey_pem".into(), JsonValue::String(pub_pem));
        signed_sig_hex = Some(sig_hex);
    }
    let final_json = canonical_json(&JsonValue::Object(full_map));

    // Print crisp human-readable summary
    println!("\n==========================================================================");
    println!("  COCOON-RASHOMON BATCH-INVARIANCE REPORT (schema: rashomon-report/1)");
    println!("==========================================================================");
    println!("  Target              : {} (model: {})", cfg.url, cfg.model);
    println!(
        "  Set / Protocol      : {} ({} prompts, outcome: {}) | N={} K={} bg_load={} arms={}",
        cfg.set_name,
        items.len(),
        outcome_label,
        cfg.n_reps,
        cfg.k_conc,
        cfg.bg_load,
        if cfg.both_arms { "K8+K1" } else { "K8" }
    );
    println!(
        "  Requests            : {} total ({} scorable, {} unscorable = {:.1}%) | mean latency {:.1} ms",
        total_reqs,
        scorable_reqs,
        unscorable,
        unshare * 100.0,
        mean_lat_ms
    );
    println!(
        "  Outcome Pair Drift  : {:.2}% [95% CI: {:.2}%, {:.2}%] ({} prompts, {} clusters)",
        ci.estimate * 100.0,
        ci.ci_low * 100.0,
        ci.ci_high * 100.0,
        ci.n_items,
        ci.n_clusters
    );
    println!(
        "  Distinct Flips (D2) : >=2 texts {}/{} ({:.2}%) | >=2 outcomes {}/{} ({:.2}%)",
        items_ge2_distinct_texts,
        scorable_prompts,
        d2_text_pct,
        items_ge2_distinct_outcomes,
        scorable_prompts,
        d2_out_pct
    );
    if let Some(cp) = ci.cp_upper_95 {
        println!(
            "  Clopper-Pearson 95% : <= {:.2}% (0/{} prompts disagreed)",
            cp * 100.0,
            ci.n_items
        );
    }
    println!(
        "  Companion R@{}       : {}/{} prompts ({:.2}%, Wilson [{:.2}%, {:.2}%])",
        cfg.n_reps,
        any_disagree_cnt,
        scorable_prompts,
        w_est * 100.0,
        w_lo * 100.0,
        w_hi * 100.0
    );
    println!(
        "  Text+Thought Drift  : K{}={}/{} pairs ({:.2}%) | K1={}/{} pairs ({:.2}%)",
        cfg.k_conc,
        k8_text_div,
        k8_text_pairs,
        k8_share * 100.0,
        k1_text_div,
        k1_text_pairs,
        k1_share * 100.0
    );
    if cross_pairs > 0 {
        println!(
            "  Cross-Arm K1 x K{}   : outcome {}/{} ({:.2}%) | exact text {}/{} ({:.2}%)",
            cfg.k_conc,
            cross_outcome_div,
            cross_pairs,
            100.0 * cross_outcome_div as f64 / cross_pairs as f64,
            cross_text_div,
            cross_pairs,
            100.0 * cross_text_div as f64 / cross_pairs as f64
        );
    }
    println!(
        "  Achieved Concurrency: max={} mean={:.2} | bg_reqs={} | fingerprint_changed={}",
        max_inf, mean_inf, bg_reqs_done, fp_changed
    );
    println!("  run_sha256          : {run_sha256}");
    println!("  report_sha256       : {report_sha256}");
    if let Some(ref sh) = signed_sig_hex {
        println!("  ecdsa_p256_sig      : {}... (signed)", &sh[..sh.len().min(32)]);
    }
    println!("==========================================================================\n");

    if let Some(ref out_p) = cfg.out_path {
        fs::write(out_p, &final_json).map_err(|e| format!("write '{out_p}': {e}"))?;
        eprintln!("[cocoon-rashomon] Wrote verifiable report -> {out_p}");
    }
    if let Some(ref html_p) = cfg.html_out {
        let html = render_html_report_card(
            cfg,
            outcome_label,
            scorable_prompts,
            items_ge2_distinct_texts,
            items_ge2_distinct_outcomes,
            ci.estimate,
            ci.ci_low,
            ci.ci_high,
            k8_text_div,
            k8_text_pairs,
            bg_reqs_done,
            &report_sha256,
            signed_sig_hex.as_deref(),
            &final_json,
        );
        fs::write(html_p, html).map_err(|e| format!("write '{html_p}': {e}"))?;
        eprintln!("[cocoon-rashomon] Wrote self-contained HTML report card -> {html_p}");
    }
    Ok(final_json)
}

fn load_ecdsa_priv96(arg: &str) -> Result<[u8; 96], String> {
    let raw = if Path::new(arg).is_file() {
        fs::read_to_string(arg).map_err(|e| format!("read privkey '{arg}': {e}"))?
    } else {
        arg.to_string()
    };
    let dec = hex_decode(raw.trim())?;
    dec.try_into()
        .map_err(|_| "ECDSA P-256 private key must be 96 raw bytes (192 hex chars)".to_string())
}

fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(c),
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn render_html_report_card(
    cfg: &RunConfig,
    outcome_label: &str,
    scorable_prompts: usize,
    ge2_texts: usize,
    ge2_outcomes: usize,
    pair_est: f64,
    ci_lo: f64,
    ci_hi: f64,
    k8_div: usize,
    k8_pairs: usize,
    bg_reqs: usize,
    report_sha256: &str,
    sig_hex: Option<&str>,
    raw_json: &str,
) -> String {
    let verdict = if ge2_texts == 0 && ge2_outcomes == 0 && k8_div == 0 {
        ("ZERO DRIFT OBSERVED", "#15803d", "#dcfce7")
    } else {
        ("CONCURRENCY DRIFT DETECTED", "#b91c1c", "#fee2e2")
    };
    let sig_badge = match sig_hex {
        Some(s) => format!("ECDSA P-256 Signed ({}...)", &s[..s.len().min(24)]),
        None => "Unsigned (SHA-256 digest only)".to_string(),
    };
    format!(
        "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">\
         <title>Kvark Cocoon Rashomon Report Card</title>\
         <style>\
         body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#0f172a;color:#e2e8f0;margin:0;padding:24px}}\
         .card{{max-width:920px;margin:0 auto;background:#1e293b;border:1px solid #334155;border-radius:12px;padding:24px}}\
         .badge{{display:inline-block;padding:6px 14px;border-radius:999px;font-weight:700;font-size:13px;color:{vc};background:{vb}}}\
         h1{{margin:12px 0 4px;font-size:22px}}\
         .meta{{color:#94a3b8;font-size:13px;margin-bottom:20px}}\
         .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:18px 0}}\
         .kpi{{background:#0f172a;border:1px solid #334155;border-radius:8px;padding:14px}}\
         .kpi .lbl{{font-size:12px;color:#94a3b8;text-transform:uppercase;letter-spacing:.04em}}\
         .kpi .val{{font-size:22px;font-weight:700;margin-top:6px}}\
         pre{{background:#020617;border:1px solid #334155;border-radius:8px;padding:12px;overflow:auto;max-height:320px;font-size:12px;color:#cbd5e1}}\
         code{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}}\
         </style></head><body><div class=\"card\">\
         <span class=\"badge\">{vl}</span>\
         <h1>Kvark Cocoon Rashomon Audit Card</h1>\
         <div class=\"meta\">Target: <code>{url}</code> &middot; Model: <code>{model}</code> &middot; Set: <code>{set}</code> ({ol}) &middot; N={n} K={k} bg_load={bg} ({bgr} bg reqs)</div>\
         <div class=\"grid\">\
         <div class=\"kpi\"><div class=\"lbl\">Outcome Pair Drift</div><div class=\"val\">{pe:.2}%</div><div class=\"meta\">95% CI [{cl:.2}%, {ch:.2}%]</div></div>\
         <div class=\"kpi\"><div class=\"lbl\">Items &ge;2 Texts</div><div class=\"val\">{gt} / {sp}</div><div class=\"meta\">{gtp:.2}% of items</div></div>\
         <div class=\"kpi\"><div class=\"lbl\">Items &ge;2 Outcomes</div><div class=\"val\">{go} / {sp}</div><div class=\"meta\">{gop:.2}% of items</div></div>\
         <div class=\"kpi\"><div class=\"lbl\">K{k} Text Pair Drift</div><div class=\"val\">{kd} / {kp}</div><div class=\"meta\">{kdp:.2}% of pairs</div></div>\
         </div>\
         <div class=\"meta\"><strong>report_sha256:</strong> <code>{sha}</code><br><strong>Signature:</strong> <code>{sig}</code></div>\
         <details><summary>Embedded Canonical Report JSON</summary><pre>{json}</pre></details>\
         </div></body></html>\n",
        vl = verdict.0,
        vc = verdict.1,
        vb = verdict.2,
        url = html_escape(&cfg.url),
        model = html_escape(&cfg.model),
        set = html_escape(&cfg.set_name),
        ol = html_escape(outcome_label),
        n = cfg.n_reps,
        k = cfg.k_conc,
        bg = cfg.bg_load,
        bgr = bg_reqs,
        pe = pair_est * 100.0,
        cl = ci_lo * 100.0,
        ch = ci_hi * 100.0,
        gt = ge2_texts,
        sp = scorable_prompts,
        gtp = if scorable_prompts > 0 { 100.0 * ge2_texts as f64 / scorable_prompts as f64 } else { 0.0 },
        go = ge2_outcomes,
        gop = if scorable_prompts > 0 { 100.0 * ge2_outcomes as f64 / scorable_prompts as f64 } else { 0.0 },
        kd = k8_div,
        kp = k8_pairs,
        kdp = if k8_pairs > 0 { 100.0 * k8_div as f64 / k8_pairs as f64 } else { 0.0 },
        sha = html_escape(report_sha256),
        sig = html_escape(&sig_badge),
        json = html_escape(raw_json),
    )
}

fn verify_report_file(path: &str, pubkey_arg: Option<&str>) -> Result<(), String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("read '{path}': {e}"))?;
    let pubkey_opt = if let Some(parg) = pubkey_arg {
        let p = Path::new(parg);
        let bytes = if p.is_file() {
            fs::read(p).map_err(|e| format!("read pubkey '{parg}': {e}"))?
        } else {
            parg.as_bytes().to_vec()
        };
        Some(ecdsa_p256_parse_pubkey(&bytes)?)
    } else {
        None
    };
    let (_, sig_ok) = verify_report_json_with_pubkey(&raw, pubkey_opt.as_ref())?;
    println!(
        "[cocoon-rashomon] VERIFY OK: {path} (SHA-256 digest intact, ECDSA P-256 signature: {})",
        if sig_ok { "VERIFIED" } else { "UNCHECKED" }
    );
    Ok(())
}

#[cfg(test)]
fn verify_report_json(raw: &str) -> Result<String, String> {
    let (h, _) = verify_report_json_with_pubkey(raw, None)?;
    Ok(h)
}

fn verify_report_json_with_pubkey(raw: &str, pubkey: Option<&[u8; 65]>) -> Result<(String, bool), String> {
    let jv = parse_json(raw).map_err(|e| format!("invalid JSON: {e}"))?;
    let mut map = match jv {
        JsonValue::Object(m) => m,
        _ => return Err("report root must be a JSON object".into()),
    };
    let stored = match map.remove("report_sha256") {
        Some(JsonValue::String(s)) => s,
        _ => return Err("missing string field 'report_sha256'".into()),
    };
    let sig_hex = match map.remove("signature_hex") {
        Some(JsonValue::String(s)) => Some(s),
        _ => None,
    };
    let _ = map.remove("signature_alg");
    let _ = map.remove("pubkey_pem");

    let canon = canonical_json(&JsonValue::Object(map));
    let expected = sha256_hex(format!("rashomon-report/1|{canon}").as_bytes());
    if stored != expected {
        return Err(format!(
            "TAMPER DETECTED: stored report_sha256={stored} != computed {expected}"
        ));
    }
    let mut sig_verified = false;
    if let Some(pk) = pubkey {
        let sh = sig_hex.ok_or_else(|| "report has no 'signature_hex' to verify against --pubkey".to_string())?;
        let sig_bytes = hex_decode(&sh)?;
        let sig64: [u8; 64] = sig_bytes
            .try_into()
            .map_err(|_| "ECDSA P-256 signature must be 64 raw bytes (128 hex chars)".to_string())?;
        let msg = format!("rashomon-report/1|{expected}");
        if !ecdsa_p256_verify(pk, msg.as_bytes(), &sig64)? {
            return Err("ECDSA P-256 signature verification failed".into());
        }
        sig_verified = true;
    }
    Ok((expected, sig_verified))
}

fn print_usage() {
    eprintln!(
        "cocoon-rashomon (Kvark Cocoon v0.9.0-beta — Apache-2.0 Zero-Dependency Batch-Invariance Probe)\n\n\
         Usage:\n\
           cocoon-rashomon run --url https://host:port --model <id> [options]\n\
           cocoon-rashomon verify <report.json> [--pubkey <pub.pem|hex>]\n\n\
         Run options:\n\
           --url <http(s)://host:port> OpenAI-compatible base URL (default: http://127.0.0.1:8080)\n\
           --model <name>              Model ID sent in chat/completions (default: cocoon)\n\
           --api-key <key>             Optional Bearer token\n\
           --set <math40|agent40|path> Prompt set (default: math40)\n\
           --outcome <auto|math|agent|extract|none> Outcome extractor (default: auto)\n\
           --n <reps>                  Repetitions per prompt in K arm (default: 4)\n\
           --k <concurrency>           Concurrent barrier wave size (default: 8)\n\
           --bg-load <workers>         Concurrent background-load generator threads (default: 0)\n\
           --max-tokens <N>            Max completion tokens (default: 128)\n\
           --temp <T>                  Sampling temperature (default: 0.0)\n\
           --seed <S>                  Optional integer seed\n\
           --reasoning-effort <lvl>    Optional reasoning_effort (e.g. off|low|high)\n\
           --limit <M>                 Run only the first M prompts (quick smoke test)\n\
           --k8-only                   Skip the sequential K=1 control arm\n\
           --insecure-tls              Skip TLS certificate verification for self-signed dev servers\n\
           --timeout <sec>             Per-request socket read timeout (default: 180)\n\
           --out <report.json>         Write verifiable tamper-evident JSON report\n\
           --html-out <card.html>      Write self-contained HTML report card\n\
           --sign-key <priv.key>       Sign report with ECDSA P-256 private key"
    );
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
            let mut pubkey: Option<String> = None;
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--pubkey" && i + 1 < args.len() {
                    pubkey = Some(args[i + 1].clone());
                    i += 2;
                } else {
                    eprintln!("Unknown verify argument: {}", args[i]);
                    std::process::exit(2);
                }
            }
            if let Err(e) = verify_report_file(&args[2], pubkey.as_deref()) {
                eprintln!("[cocoon-rashomon] VERIFY FAILED: {e}");
                std::process::exit(1);
            }
        }
        "run" => {
            let mut cfg = RunConfig {
                url: "http://127.0.0.1:8080".into(),
                api_key: None,
                model: "cocoon".into(),
                set_name: "math40".into(),
                outcome_mode: "auto".into(),
                n_reps: 4,
                k_conc: 8,
                bg_load: 0,
                max_tokens: 128,
                temperature: 0.0,
                seed: None,
                both_arms: true,
                limit: None,
                timeout_secs: 180,
                insecure_tls: false,
                reasoning_effort: None,
                out_path: None,
                html_out: None,
                sign_key: None,
            };
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--url" => { i += 1; if i < args.len() { cfg.url = args[i].clone(); } }
                    "--model" => { i += 1; if i < args.len() { cfg.model = args[i].clone(); } }
                    "--api-key" => { i += 1; if i < args.len() { cfg.api_key = Some(args[i].clone()); } }
                    "--set" => { i += 1; if i < args.len() { cfg.set_name = args[i].clone(); } }
                    "--outcome" => { i += 1; if i < args.len() { cfg.outcome_mode = args[i].clone(); } }
                    "--n" => { i += 1; if i < args.len() { cfg.n_reps = args[i].parse().unwrap_or(4); } }
                    "--k" => { i += 1; if i < args.len() { cfg.k_conc = args[i].parse().unwrap_or(8); } }
                    "--bg-load" => { i += 1; if i < args.len() { cfg.bg_load = args[i].parse().unwrap_or(0); } }
                    "--max-tokens" => { i += 1; if i < args.len() { cfg.max_tokens = args[i].parse().unwrap_or(128); } }
                    "--temp" | "--temperature" => { i += 1; if i < args.len() { cfg.temperature = args[i].parse().unwrap_or(0.0); } }
                    "--seed" => { i += 1; if i < args.len() { cfg.seed = args[i].parse().ok(); } }
                    "--reasoning-effort" => { i += 1; if i < args.len() { cfg.reasoning_effort = Some(args[i].clone()); } }
                    "--limit" => { i += 1; if i < args.len() { cfg.limit = args[i].parse().ok(); } }
                    "--timeout" => { i += 1; if i < args.len() { cfg.timeout_secs = args[i].parse().unwrap_or(180); } }
                    "--out" => { i += 1; if i < args.len() { cfg.out_path = Some(args[i].clone()); } }
                    "--html-out" => { i += 1; if i < args.len() { cfg.html_out = Some(args[i].clone()); } }
                    "--sign-key" => { i += 1; if i < args.len() { cfg.sign_key = Some(args[i].clone()); } }
                    "--k8-only" => { cfg.both_arms = false; }
                    "--insecure-tls" => { cfg.insecure_tls = true; }
                    "--help" | "-h" => { print_usage(); return; }
                    other => {
                        eprintln!("Unknown argument: {other}");
                        print_usage();
                        std::process::exit(2);
                    }
                }
                i += 1;
            }
            if let Err(e) = run_probe(&cfg) {
                eprintln!("[cocoon-rashomon] ERROR: {e}");
                std::process::exit(1);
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

    fn dummy_rec(text: &str, tool_calls_json: &str) -> RunRecord {
        RunRecord {
            prompt_id: "p0".into(),
            family: "f0".into(),
            arm: "k8".into(),
            rep: 0,
            inflight_at_dispatch: 7,
            status: "ok".into(),
            unscorable_reason: None,
            text: text.into(),
            reasoning_content: String::new(),
            finish_reason: "stop".into(),
            system_fingerprint: "fp1".into(),
            tool_calls_json: tool_calls_json.into(),
            completion_tokens: 12,
            latency_ms: 42.0,
        }
    }

    #[test]
    fn bundled_prompt_sets_parse_cleanly() {
        let m = load_prompt_set("math40", None).unwrap();
        let a = load_prompt_set("agent40", None).unwrap();
        assert_eq!(m.len(), 40);
        assert_eq!(a.len(), 40);
        assert!(a[0].tools_json.is_some());
    }

    #[test]
    fn math_and_agent_outcome_grading_matches_spec() {
        assert_eq!(
            math_outcome(&dummy_rec("Therefore x = \\boxed{13}.", "[]")),
            Outcome { class: "ok".into(), value: Some("13".into()) }
        );
        assert_eq!(
            math_outcome(&dummy_rec("The total is 1,250.50 euros.", "[]")),
            Outcome { class: "ok".into(), value: Some("1250.5".into()) }
        );
        assert_eq!(
            math_outcome(&dummy_rec("3 / 4", "[]")),
            Outcome { class: "ok".into(), value: Some("0.75".into()) }
        );
        assert_eq!(
            agent_outcome(&dummy_rec(
                "",
                r#"[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"unit\":\"C\",\"city\":\"Belgrade\"}"}}]"#
            )),
            Outcome {
                class: "ok".into(),
                value: Some(r#"get_weather({"city":"Belgrade","unit":"C"})"#.into())
            }
        );
        assert_eq!(
            agent_outcome(&dummy_rec("No tool used", "[]")),
            Outcome { class: "no_tool_call".into(), value: None }
        );
    }

    #[test]
    fn report_sha256_detects_tampering() {
        let base = r#"{"schema":"rashomon-report/1","tool":"cocoon-rashomon/1.0.0","value":0}"#;
        let canon = canonical_json(&parse_json(base).unwrap());
        let h = sha256_hex(format!("rashomon-report/1|{canon}").as_bytes());
        let good = format!(r#"{{"report_sha256":"{h}","schema":"rashomon-report/1","tool":"cocoon-rashomon/1.0.0","value":0}}"#);
        assert!(verify_report_json(&good).is_ok());
        let tampered = good.replace("\"value\":0", "\"value\":1");
        assert!(verify_report_json(&tampered).is_err());
    }

    #[test]
    fn chunked_http_decoding_works() {
        let raw = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        assert_eq!(decode_chunked(raw).unwrap(), b"hello world");
    }

    #[test]
    fn wilson_and_clopper_pearson_bounds_valid() {
        let (est, lo, hi) = wilson_interval(0, 40);
        assert_eq!(est, 0.0);
        assert_eq!(lo, 0.0);
        assert!(hi > 0.07 && hi < 0.10);
        let ci = cluster_rate_interval(&[("a".into(), 0.0), ("b".into(), 0.0), ("c".into(), 0.0), ("d".into(), 0.0)]);
        assert!(ci.degenerate);
        let cp = ci.cp_upper_95.unwrap();
        assert!((cp - (1.0 - 0.05f64.powf(0.25))).abs() < 1e-9);
    }

    #[test]
    fn extract_outcome_and_https_url_and_ecdsa_signed_report() {
        let u = parse_http_url("https://api.kvark.eu/v1").unwrap();
        assert!(u.https);
        assert_eq!(u.port, 443);
        assert_eq!(u.path, "/v1/chat/completions");

        assert_eq!(
            extract_outcome(&dummy_rec("Risk moderate.\nDECISION: MANUAL_REVIEW", "[]")),
            Outcome { class: "ok".into(), value: Some("label:MANUAL_REVIEW".into()) }
        );
        assert_eq!(
            extract_outcome(&dummy_rec("Verified.\nEXTRACTED: {\"vat_pct\":20,\"invoice_id\":\"INV-1\"}", "[]")),
            Outcome { class: "ok".into(), value: Some("json:{\"invoice_id\":\"INV-1\",\"vat_pct\":20}".into()) }
        );

        let (pub65, priv96) = cocoon_format::crypto::ecdsa_p256_generate_keypair().unwrap();
        let base = r#"{"schema":"rashomon-report/1","tool":"cocoon-rashomon/0.9.0-beta","value":0}"#;
        let canon = canonical_json(&parse_json(base).unwrap());
        let h = sha256_hex(format!("rashomon-report/1|{canon}").as_bytes());
        let sig = ecdsa_p256_sign(&priv96, format!("rashomon-report/1|{h}").as_bytes()).unwrap();
        let signed = format!(
            r#"{{"report_sha256":"{h}","schema":"rashomon-report/1","signature_alg":"ecdsa-p256-sha256","signature_hex":"{}","tool":"cocoon-rashomon/0.9.0-beta","value":0}}"#,
            hex_encode(&sig)
        );
        let (_, ok) = verify_report_json_with_pubkey(&signed, Some(&pub65)).unwrap();
        assert!(ok);
        let tampered = signed.replace("\"value\":0", "\"value\":1");
        assert!(verify_report_json_with_pubkey(&tampered, Some(&pub65)).is_err());
    }
}
