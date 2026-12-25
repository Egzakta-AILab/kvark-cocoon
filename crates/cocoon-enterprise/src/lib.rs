//! **Kvark Cocoon Batched Serving & Observability Hooks** (`cocoon-enterprise`, Apache-2.0).
//!
//! Provides the default full-featured serving hooks wired into `cocoon-serve`:
//! - Batch-invariant continuous batching (V8 Paged-KV pool, prefix cache)
//! - Multi-GPU expert parallelism (`EP=2/4/8` over SHM PCIe and 200GbE RoCE v2 RDMA)
//! - Tier 1 HMAC-SHA256 signed decision ledger writer and GDPR Art. 17 `/v1/records/shred`
//! - Live Prometheus `/metrics` and per-request Horizon thinking budgets

use cocoon_engine::blocks::serve_sched::{
    active_slot_pending_reserve, admission_net_blocks, blocks_needed_for_end_pos,
    is_kv_exhaustion_err, select_preemption_victim, OverloadPolicy, SlotKvInfo,
};
use cocoon_engine::dsv41::{DeepSeekV41Engine, DeepSeekV41EpWorker};
use cocoon_engine::olmoe::DecodeMode;
use cocoon_engine::sampling::{SampleSpec, SampledToken};
use cocoon_format::json::{escape_json_str, parse_json};
use cocoon_format::record::{shred_subject_key, RecordDraft, RecordLedger, TokenLogprobRecord};
use cocoon_nv::CocoonNvBackend;
use cocoon_serve_core::{
    anthropic, apply_stop_strings, build_stop_ids, format_openai_logprobs,
    format_openai_tool_calls_delta_json, format_openai_tool_calls_json, format_single_logprob_entry,
    format_tool_name_normalizations_field, install_shutdown_handlers, log_tool_name_normalizations,
    normalize_tool_names_enabled, parse_chat_completion_request, read_http_body_limited,
    read_http_head, route_path, shutdown_requested, soft_nofile_limit, sse_response_headers,
    split_think_content, tail_prefix_len_for_tool_tag, unix_secs, wait_listener_readable,
    write_chunk, write_http_json, write_http_json_with_headers, ActiveEngine, CliArgs,
    HttpSecurityConfig, ServeHooks, MAX_ADMIN_BODY_BYTES, MAX_HTTP_BODY_BYTES, NEXT_REQ_SEQ,
};
use cocoon_tok::{parse_tool_calls_with_tools_ex, BpeTokenizer, ChatMessage, StreamDecoder};
use std::collections::VecDeque;
use std::env;
use std::io::{BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

pub struct EnterpriseHooks;

impl ServeHooks for EnterpriseHooks {
    fn run_ep_worker(&self, nv: CocoonNvBackend, cli: &CliArgs) -> bool {
        let Some(ref bind_addr) = cli.ep_worker else {
            return false;
        };
        let backbone_dir = if cli.model.join("backbone").join("config.json").exists() {
            cli.model.join("backbone")
        } else {
            cli.model.clone()
        };
        if let Err(e) = DeepSeekV41EpWorker::run(
            nv,
            &backbone_dir,
            bind_addr,
            cli.ep_split,
            cli.ep_rank,
            cli.ep_world,
            cli.max_seq,
        ) {
            eprintln!("[cocoon-ep-worker] Fatal error: {e}");
            std::process::exit(1);
        }
        true
    }

    fn attach_ep_master(&self, eng: &mut DeepSeekV41Engine, cli: &CliArgs) {
        if let Some(ref peer) = cli.ep_peer {
            if let Err(e) = eng.attach_ep_master(peer, cli.ep_split) {
                eprintln!("[cocoon-ep-master] Failed to attach EP worker(s) {peer}: {e}");
                std::process::exit(1);
            }
        }
    }

    fn run_bench_batch(&self, engine: &mut ActiveEngine, tok: &BpeTokenizer, cli: &CliArgs) -> bool {
        if engine.supports_batch() {
            let max_b_req = cli.bench_batch.min(256);
            let allocated_cap = engine
                .batch_prepare_with_cap(cli.max_batch.max(max_b_req))
                .expect("batch_prepare_with_cap failed");
            let max_b = max_b_req.min(allocated_cap);
            let stop_ids = build_stop_ids(&tok, engine.eos_token_id());
            let base_prompts = [
                "Explain how Mixture-of-Experts language models work in three concise bullet points.",
                "What is 17 * 23 + 41? Give only the final number after reasoning.",
                "Write a 3-line Rust function that reverses a string slice.",
                "List three differences between TCP and RDMA RoCE v2.",
            ];
            let encoded: Vec<Vec<u32>> = base_prompts
                .iter()
                .map(|p| {
                    let s = tok.format_chat_prompt(
                        &[ChatMessage { role: "user".into(), content: (*p).into() }],
                        true,
                    );
                    tok.encode(&s)
                })
                .collect();
            println!("\n==========================================================================");
            println!("  COCOON V8 PAGED-KV CONTINUOUS BATCHING BENCHMARK (B=1..={max_b}, max_seq={})", engine.max_seq());
            println!("==========================================================================");
            // Reference B=1 outputs for first 4 unique prompts
            let mut ref_b1: Vec<Vec<u32>> = Vec::new();
            for p_ids in encoded.iter() {
                let (res, _) = engine
                    .generate_batch(&[(p_ids.as_slice(), cli.max_tokens, stop_ids.as_slice())])
                    .expect("B=1 ref failed");
                ref_b1.push(res[0].token_ids.clone());
            }
            for b in [1usize, 2, 4, 8, 16, 32, 64, 128, 256] {
                if b > max_b {
                    continue;
                }
                let reqs: Vec<(&[u32], usize, &[u32])> = (0..b)
                    .map(|i| (encoded[i % 4].as_slice(), cli.max_tokens, stop_ids.as_slice()))
                    .collect();
                let (res, wall_ms) = engine.generate_batch(&reqs).expect("generate_batch failed");
                let total_gen: usize = res.iter().map(|r| r.token_ids.len()).sum();
                let dec_ms = res.iter().map(|r| r.decode_ms).fold(0.0f64, f64::max).max(1e-6);
                let agg_tps = total_gen as f64 * 1000.0 / dec_ms;
                let per_user_tps = agg_tps / (b as f64);
                let mut exact_matches = 0usize;
                for i in 0..b {
                    if res[i].token_ids == ref_b1[i % 4] {
                        exact_matches += 1;
                    }
                }
                println!(
                    "  [BATCH B={b:2}] agg={agg_tps:7.2} tok/s ({per_user_tps:6.2} tok/s/user) | total_gen={total_gen:5} tok ({dec_ms:6.1} ms decode, {wall_ms:6.1} ms wall) | B=1 BIT-EXACT PARITY: {exact_matches}/{b}"
                );
            }
            if engine.batch_mtp_active() {
                println!("--------------------------------------------------------------------------");
                println!("  BATCHED MTP SPECULATIVE BENCH & SEED-EXACT PARITY (B=1, 4, 8, 32)");
                println!("--------------------------------------------------------------------------");
                let eos = engine.eos_token_id();
                let pad_eos = engine.pad_eos_token_id();
                let run_batch_loop = |eng: &mut ActiveEngine,
                                      b: usize,
                                      spec: SampleSpec,
                                      use_mtp: bool,
                                      max_new: usize|
                 -> (Vec<Vec<SampledToken>>, f64, u64, u64) {
                    let mut out: Vec<Vec<SampledToken>> = vec![Vec::new(); b];
                    let mut cur: Vec<Option<u32>> = vec![None; b];
                    for sid in 0..b {
                        eng.batch_reset_slot(sid).expect("batch_reset_slot failed");
                        let p = &encoded[sid % 4];
                        let first = eng
                            .batch_prefill_chunk_sampled(sid, p, true, spec, 0)
                            .expect("batch_prefill_chunk_sampled failed")
                            .expect("missing first token");
                        let tid = first.token_id;
                        if tid != eos && tid != pad_eos && !stop_ids.contains(&tid) {
                            out[sid].push(first);
                            if out[sid].len() < max_new {
                                cur[sid] = Some(tid);
                            }
                        }
                    }
                    let t_dec = Instant::now();
                    let mut tot_drf = 0u64;
                    let mut tot_acc = 0u64;
                    loop {
                        let mut sids = Vec::new();
                        let mut toks = Vec::new();
                        let mut specs = Vec::new();
                        let mut idxs = Vec::new();
                        let mut rems = Vec::new();
                        for sid in 0..b {
                            if let Some(t) = cur[sid] {
                                sids.push(sid);
                                toks.push(t);
                                specs.push(spec);
                                idxs.push(out[sid].len() as u64);
                                rems.push(max_new.saturating_sub(out[sid].len()).max(1));
                            }
                        }
                        if sids.is_empty() {
                            break;
                        }
                        if use_mtp {
                            let (step_out, drf, acc) = eng
                                .batch_step_sampled_mtp(&sids, &toks, &specs, &idxs, &rems)
                                .expect("batch_step_sampled_mtp failed");
                            tot_drf += drf;
                            tot_acc += acc;
                            for (bi, &sid) in sids.iter().enumerate() {
                                let mut done = false;
                                let mut last_t = toks[bi];
                                for st in &step_out[bi] {
                                    let tid = st.token_id;
                                    if tid == eos || tid == pad_eos || stop_ids.contains(&tid) {
                                        done = true;
                                        break;
                                    }
                                    out[sid].push(st.clone());
                                    last_t = tid;
                                    if out[sid].len() >= max_new {
                                        done = true;
                                        break;
                                    }
                                }
                                cur[sid] = if done { None } else { Some(last_t) };
                            }
                        } else {
                            let step_out = eng
                                .batch_step_sampled(&sids, &toks, &specs, &idxs)
                                .expect("batch_step_sampled failed");
                            for (bi, &sid) in sids.iter().enumerate() {
                                let st = &step_out[bi];
                                let tid = st.token_id;
                                if tid == eos || tid == pad_eos || stop_ids.contains(&tid) {
                                    cur[sid] = None;
                                } else {
                                    out[sid].push(st.clone());
                                    cur[sid] = if out[sid].len() >= max_new { None } else { Some(tid) };
                                }
                            }
                        }
                    }
                    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                    for sid in 0..b {
                        eng.batch_free_slot(sid);
                    }
                    (out, dec_ms, tot_drf, tot_acc)
                };

                let modes = [
                    ("greedy", SampleSpec::default(), cli.max_tokens),
                    (
                        "T=1.0+lp",
                        SampleSpec {
                            temperature: 1.0,
                            top_p: 0.95,
                            top_k: 20,
                            seed: 42,
                            want_logprobs: true,
                            top_logprobs: 5,
                        },
                        cli.max_tokens.min(64),
                    ),
                ];
                for &(mlbl, spec, mnew) in &modes {
                    for &b in &[1usize, 4, 8, 32] {
                        if b > max_b {
                            continue;
                        }
                        // Warmup 1 short step so graph capture time is excluded from steady-state decode.
                        let _ = run_batch_loop(engine, b, spec, false, 4);
                        let (ref_out, ms_base, _, _) = run_batch_loop(engine, b, spec, false, mnew);
                        let _ = run_batch_loop(engine, b, spec, true, 4);
                        let (mtp_out, ms_mtp, drf, acc) = run_batch_loop(engine, b, spec, true, mnew);
                        let tot_tok: usize = mtp_out.iter().map(|v| v.len()).sum();
                        let base_tps = (tot_tok as f64) * 1000.0 / ms_base.max(1e-6);
                        let mtp_tps = (tot_tok as f64) * 1000.0 / ms_mtp.max(1e-6);
                        let alpha = if drf > 0 { 100.0 * (acc as f64) / (drf as f64) } else { 0.0 };
                        let mut tok_eq = 0usize;
                        let mut lp_eq = 0usize;
                        for i in 0..b {
                            let te = ref_out[i].len() == mtp_out[i].len()
                                && ref_out[i].iter().zip(&mtp_out[i]).all(|(x, y)| x.token_id == y.token_id);
                            let le = te
                                && ref_out[i].iter().zip(&mtp_out[i]).all(|(x, y)| {
                                    x.logprob.map(f32::to_bits) == y.logprob.map(f32::to_bits)
                                        && x.top_logprobs.len() == y.top_logprobs.len()
                                        && x.top_logprobs.iter().zip(&y.top_logprobs).all(|(p, q)| p.0 == q.0 && p.1.to_bits() == q.1.to_bits())
                                });
                            if te { tok_eq += 1; }
                            if le { lp_eq += 1; }
                        }
                        println!(
                            "  [MTP {mlbl:8} B={b:2}] base={base_tps:7.2} -> mtp={mtp_tps:7.2} tok/s ({:.2}x) | alpha={alpha:5.1}% ({acc}/{drf}) | parity tok={tok_eq}/{b} lp={lp_eq}/{b}",
                            mtp_tps / base_tps.max(1e-6),
                        );
                        assert_eq!(tok_eq, b, "Batched MTP token parity mismatch ({mlbl} B={b})");
                        assert_eq!(lp_eq, b, "Batched MTP logprob bit parity mismatch ({mlbl} B={b})");
                    }
                }
            }
            println!("==========================================================================");
            return true;
        }

        false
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
        enterprise_server::run_continuous_batched_http_server(listener, engine, tok, model_name, cli, sec);
        None
    }
}

mod enterprise_server {
    use super::*;

pub struct ServerMetrics {
    running: AtomicUsize,
    waiting: AtomicUsize,
    max_batch: AtomicUsize,
    kv_blocks_total: AtomicUsize,
    kv_blocks_free: AtomicUsize,
    kv_blocks_evictable: AtomicUsize,
    prefix_entries: AtomicUsize,
    prefix_hits_total: AtomicU64,
    prefix_tokens_saved_total: AtomicU64,
    tokens_total: AtomicU64,
    steps_total: AtomicU64,
    decode_only_steps_total: AtomicU64,
    batch_slots_sum_total: AtomicU64,
    queue_time_us_total: AtomicU64,
    prefill_time_us_total: AtomicU64,
    prefill_while_emitting_us_total: AtomicU64,
    cohort_flushes_total: AtomicU64,
    decode_time_us_total: AtomicU64,
    requests_total: AtomicU64,
    rejected_429_total: AtomicU64,
    rejected_fd_503_total: AtomicU64,
    http_conns_active: AtomicUsize,
    preemptions_total: AtomicU64,
    ledger_append_failures_total: AtomicU64,
    b_steps: Vec<AtomicU64>,
    b_decode_us: Vec<AtomicU64>,
}

impl ServerMetrics {
    fn new(max_batch: usize) -> Self {
        let mut b_steps = Vec::with_capacity(max_batch + 1);
        let mut b_decode_us = Vec::with_capacity(max_batch + 1);
        for _ in 0..=max_batch {
            b_steps.push(AtomicU64::new(0));
            b_decode_us.push(AtomicU64::new(0));
        }
        Self {
            running: AtomicUsize::new(0),
            waiting: AtomicUsize::new(0),
            max_batch: AtomicUsize::new(max_batch),
            kv_blocks_total: AtomicUsize::new(0),
            kv_blocks_free: AtomicUsize::new(0),
            kv_blocks_evictable: AtomicUsize::new(0),
            prefix_entries: AtomicUsize::new(0),
            prefix_hits_total: AtomicU64::new(0),
            prefix_tokens_saved_total: AtomicU64::new(0),
            tokens_total: AtomicU64::new(0),
            steps_total: AtomicU64::new(0),
            decode_only_steps_total: AtomicU64::new(0),
            batch_slots_sum_total: AtomicU64::new(0),
            queue_time_us_total: AtomicU64::new(0),
            prefill_time_us_total: AtomicU64::new(0),
            prefill_while_emitting_us_total: AtomicU64::new(0),
            cohort_flushes_total: AtomicU64::new(0),
            decode_time_us_total: AtomicU64::new(0),
            requests_total: AtomicU64::new(0),
            rejected_429_total: AtomicU64::new(0),
            rejected_fd_503_total: AtomicU64::new(0),
            http_conns_active: AtomicUsize::new(0),
            preemptions_total: AtomicU64::new(0),
            ledger_append_failures_total: AtomicU64::new(0),
            b_steps,
            b_decode_us,
        }
    }

    fn format_prometheus(
        &self,
        model_name: &str,
        vram_gib: f64,
        profile: &cocoon_format::profile::NumericProfile,
    ) -> String {
        let r = self.running.load(Ordering::Relaxed);
        let w = self.waiting.load(Ordering::Relaxed);
        let mb = self.max_batch.load(Ordering::Relaxed);
        let kv_tot = self.kv_blocks_total.load(Ordering::Relaxed);
        let kv_free = self.kv_blocks_free.load(Ordering::Relaxed);
        let kv_rec = self.kv_blocks_evictable.load(Ordering::Relaxed);
        let pref_e = self.prefix_entries.load(Ordering::Relaxed);
        let pref_h = self.prefix_hits_total.load(Ordering::Relaxed);
        let pref_t = self.prefix_tokens_saved_total.load(Ordering::Relaxed);
        let tok = self.tokens_total.load(Ordering::Relaxed);
        let steps = self.steps_total.load(Ordering::Relaxed);
        let dec_steps = self.decode_only_steps_total.load(Ordering::Relaxed);
        let batch_slots_sum = self.batch_slots_sum_total.load(Ordering::Relaxed);
        let queue_us = self.queue_time_us_total.load(Ordering::Relaxed);
        let prefill_us = self.prefill_time_us_total.load(Ordering::Relaxed);
        let pf_emit_us = self.prefill_while_emitting_us_total.load(Ordering::Relaxed);
        let cohort_flushes = self.cohort_flushes_total.load(Ordering::Relaxed);
        let decode_us = self.decode_time_us_total.load(Ordering::Relaxed);
        let reqs = self.requests_total.load(Ordering::Relaxed);
        let rej429 = self.rejected_429_total.load(Ordering::Relaxed);
        let rej503 = self.rejected_fd_503_total.load(Ordering::Relaxed);
        let conns = self.http_conns_active.load(Ordering::Relaxed);
        let preempts = self.preemptions_total.load(Ordering::Relaxed);
        let ledger_fails = self.ledger_append_failures_total.load(Ordering::Relaxed);
        let mut s = format!(
            "# HELP cocoon_requests_running Currently executing requests in GPU batch\n\
             # TYPE cocoon_requests_running gauge\n\
             cocoon_requests_running{{model=\"{model_name}\"}} {r}\n\
             vllm:num_requests_running{{model_name=\"{model_name}\"}} {r}\n\
             # HELP cocoon_requests_waiting Queued requests waiting for a free slot\n\
             # TYPE cocoon_requests_waiting gauge\n\
             cocoon_requests_waiting{{model=\"{model_name}\"}} {w}\n\
             vllm:num_requests_waiting{{model_name=\"{model_name}\"}} {w}\n\
             # HELP cocoon_max_batch Maximum concurrent sessions configured\n\
             # TYPE cocoon_max_batch gauge\n\
             cocoon_max_batch {mb}\n\
             # HELP cocoon_kv_blocks_total Total 64-token Paged KV blocks allocated\n\
             # TYPE cocoon_kv_blocks_total gauge\n\
             cocoon_kv_blocks_total {kv_tot}\n\
             # HELP cocoon_kv_blocks_free Currently free 64-token Paged KV blocks\n\
             # TYPE cocoon_kv_blocks_free gauge\n\
             cocoon_kv_blocks_free {kv_free}\n\
             # HELP cocoon_kv_blocks_reclaimable Strictly reclaimable prefix-cache 64-token KV blocks (zero active slot refs)\n\
             # TYPE cocoon_kv_blocks_reclaimable gauge\n\
             cocoon_kv_blocks_reclaimable {kv_rec}\n\
             # HELP cocoon_prefix_cache_entries Active cached prefix entries\n\
             # TYPE cocoon_prefix_cache_entries gauge\n\
             cocoon_prefix_cache_entries {pref_e}\n\
             # HELP cocoon_prefix_cache_hits_total Total prefix cache hits\n\
             # TYPE cocoon_prefix_cache_hits_total counter\n\
             cocoon_prefix_cache_hits_total {pref_h}\n\
             # HELP cocoon_prefix_cache_tokens_saved_total Total prompt prefill tokens skipped via prefix cache\n\
             # TYPE cocoon_prefix_cache_tokens_saved_total counter\n\
             cocoon_prefix_cache_tokens_saved_total {pref_t}\n\
             # HELP cocoon_tokens_generated_total Total generated tokens\n\
             # TYPE cocoon_tokens_generated_total counter\n\
             cocoon_tokens_generated_total {tok}\n\
             # HELP cocoon_decode_steps_total Total GPU batch forward steps\n\
             # TYPE cocoon_decode_steps_total counter\n\
             cocoon_decode_steps_total {steps}\n\
             # HELP cocoon_decode_only_steps_total Total decode-phase GPU steps\n\
             # TYPE cocoon_decode_only_steps_total counter\n\
             cocoon_decode_only_steps_total {dec_steps}\n\
             # HELP cocoon_batch_slots_sum_total Cumulative active slots across decode steps\n\
             # TYPE cocoon_batch_slots_sum_total counter\n\
             cocoon_batch_slots_sum_total {batch_slots_sum}\n\
             # HELP cocoon_queue_time_us_total Cumulative request wait time in scheduler queue (microseconds)\n\
             # TYPE cocoon_queue_time_us_total counter\n\
             cocoon_queue_time_us_total {queue_us}\n\
             # HELP cocoon_prefill_time_us_total Cumulative GPU worker wall time in prefill passes (microseconds)\n\
             # TYPE cocoon_prefill_time_us_total counter\n\
             cocoon_prefill_time_us_total {prefill_us}\n\
             # HELP cocoon_prefill_while_emitting_us_total Prefill wall time spent while >=1 slot had already emitted token 1 (microseconds)\n\
             # TYPE cocoon_prefill_while_emitting_us_total counter\n\
             cocoon_prefill_while_emitting_us_total {pf_emit_us}\n\
             # HELP cocoon_cohort_flushes_total Bounded startup cohorts flushed together after prefill drain\n\
             # TYPE cocoon_cohort_flushes_total counter\n\
             cocoon_cohort_flushes_total {cohort_flushes}\n\
             # HELP cocoon_decode_time_us_total Cumulative GPU worker wall time in decode steps (microseconds)\n\
             # TYPE cocoon_decode_time_us_total counter\n\
             cocoon_decode_time_us_total {decode_us}\n\
             # HELP cocoon_requests_completed_total Total completed requests\n\
             # TYPE cocoon_requests_completed_total counter\n\
             cocoon_requests_completed_total {reqs}\n\
             # HELP cocoon_requests_rejected_429_total Requests rejected with HTTP 429 due to KV pool high-water mark\n\
             # TYPE cocoon_requests_rejected_429_total counter\n\
             cocoon_requests_rejected_429_total {rej429}\n\
             # HELP cocoon_http_connections_active Currently open HTTP client connections\n\
             # TYPE cocoon_http_connections_active gauge\n\
             cocoon_http_connections_active {conns}\n\
             # HELP cocoon_requests_rejected_fd_503_total Connections rejected cleanly with HTTP 503 due to open-file-descriptor ceiling\n\
             # TYPE cocoon_requests_rejected_fd_503_total counter\n\
             cocoon_requests_rejected_fd_503_total {rej503}\n\
             # HELP cocoon_preemptions_total Single-slot KV-pressure preemptions requeued cleanly without cutting streams\n\
             # TYPE cocoon_preemptions_total counter\n\
             cocoon_preemptions_total {preempts}\n\
             vllm:num_preemptions_total{{model_name=\"{model_name}\"}} {preempts}\n\
             # HELP cocoon_ledger_append_failures_total Decision ledger append failures\n\
             # TYPE cocoon_ledger_append_failures_total counter\n\
             cocoon_ledger_append_failures_total {ledger_fails}\n\
             # HELP cocoon_vram_allocated_gib Allocated GPU VRAM in GiB\n\
             # TYPE cocoon_vram_allocated_gib gauge\n\
             cocoon_vram_allocated_gib {vram_gib:.3}\n\
             {prof_prom}",
            prof_prom = profile.prometheus_lines(),
        );
        for b in 1..self.b_steps.len() {
            let c = self.b_steps[b].load(Ordering::Relaxed);
            let du = self.b_decode_us[b].load(Ordering::Relaxed);
            if b <= 8 || c > 0 {
                s.push_str(&format!("cocoon_batch_size_steps_total{{b=\"{b}\"}} {c}\n"));
                s.push_str(&format!("cocoon_batch_size_decode_us_total{{b=\"{b}\"}} {du}\n"));
            }
        }
        s
    }
}

enum StreamEvent {
    Token { sampled: SampledToken, is_reasoning: bool },
    Done {
        prompt_tokens: usize,
        cached_tokens: usize,
        gen_tokens: usize,
        finish_reason: &'static str,
        prefill_ms: f64,
        decode_ms: f64,
        horizon_forced: bool,
    },
    Error(String),
}

struct ResumedSlotState {
    orig_prompt_len: usize,
    orig_prefix_cached_tokens: usize,
    emitted_ids: Vec<u32>,
    in_think: bool,
    think_cnt: usize,
    horizon_forced: bool,
    started_at: Instant,
    first_tok_at: Option<Instant>,
}

struct StreamHttpJob {
    prompt_ids: Vec<u32>,
    prefix_snap_target: usize,
    reusable_prefix_len: usize,
    max_new: usize,
    stop_ids: Vec<u32>,
    think_budget: Option<usize>,
    sample_spec: SampleSpec,
    enqueued_at: Instant,
    tx: mpsc::Sender<StreamEvent>,
    resumed: Option<ResumedSlotState>,
}

/// Tracks 64-token-aligned rolling block hashes of recent prompts so single-message
/// requests snapshot a prefix only when a shared prefix exists across recent or
/// queued requests (avoids splitting cold unique prompts into a second prefill wave).
struct PrefixHistory {
    ring: VecDeque<Vec<u64>>,
    cap: usize,
}

impl PrefixHistory {
    fn new(cap: usize) -> Self {
        Self {
            ring: VecDeque::with_capacity(cap),
            cap,
        }
    }

    fn clear(&mut self) {
        self.ring.clear();
    }

    fn block_hashes(tokens: &[u32]) -> Vec<u64> {
        let n_blks = tokens.len() / 64;
        let mut out = Vec::with_capacity(n_blks);
        let mut h: u64 = 0xcbf29ce484222325;
        for b in 0..n_blks {
            for &t in &tokens[b * 64..(b + 1) * 64] {
                h ^= t as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            out.push(h);
        }
        out
    }

    fn longest_shared_with(&self, cand: &[u64], queued_others: &[Vec<u64>]) -> usize {
        let mut best_blks = 0usize;
        for prev in self.ring.iter().chain(queued_others.iter()) {
            let lim = cand.len().min(prev.len());
            let mut matched = 0usize;
            while matched < lim && cand[matched] == prev[matched] {
                matched += 1;
            }
            if matched > best_blks {
                best_blks = matched;
            }
        }
        best_blks * 64
    }

    fn record(&mut self, hashes: Vec<u64>) {
        if hashes.is_empty() {
            return;
        }
        if self.ring.len() >= self.cap {
            self.ring.pop_front();
        }
        self.ring.push_back(hashes);
    }
}

struct SchedulerQueue {
    jobs: VecDeque<StreamHttpJob>,
    reset_prefix_reqs: Vec<mpsc::Sender<(bool, usize, usize)>>,
    pending_http: usize,
    last_enqueue_at: Option<Instant>,
}

/// RAII tracker for HTTP inference requests currently reading/parsing/tokenizing before enqueue.
/// Prevents `active_count == 0` idle admission from firing wave 1 while sibling threads of a
/// simultaneous burst are still mid-tokenization (eliminates 4+4 / 2+6 split-wave TPOT inflation).
struct PendingHttpGuard {
    queue: Arc<(Mutex<SchedulerQueue>, Condvar)>,
    armed: bool,
}

impl PendingHttpGuard {
    fn enter(queue: &Arc<(Mutex<SchedulerQueue>, Condvar)>) -> Self {
        let (lock, _) = &**queue;
        let mut st = lock.lock().unwrap();
        st.pending_http += 1;
        Self {
            queue: Arc::clone(queue),
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PendingHttpGuard {
    fn drop(&mut self) {
        if self.armed {
            let (lock, cvar) = &*self.queue;
            let mut st = lock.lock().unwrap();
            st.pending_http = st.pending_http.saturating_sub(1);
            if st.pending_http == 0 {
                cvar.notify_one();
            }
        }
    }
}

/// Pure arrival-aware idle admission wait decision (operational timing only, 0-ULP neutral).
/// - Lone request (`pending_http == 0`, `queued == 1`): waits at most `quiet_gap` (default 0.5 ms).
/// - Concurrent burst (`pending_http > 0`): waits until all in-flight HTTP handlers enqueue (or
///   `queued >= max_batch`) bounded by `gather_cap` (default 4 ms).
pub(crate) fn idle_admission_wait_remaining(
    now: Instant,
    first_enq: Instant,
    last_enq: Instant,
    queued: usize,
    pending_http: usize,
    max_batch: usize,
    quiet_gap: Duration,
    gather_cap: Duration,
) -> Option<Duration> {
    if queued >= max_batch || gather_cap.is_zero() {
        return None;
    }
    let hard_deadline = first_enq + gather_cap;
    if now >= hard_deadline {
        return None;
    }
    if pending_http > 0 {
        return Some(hard_deadline.saturating_duration_since(now));
    }
    let quiet_deadline = (last_enq + quiet_gap).min(hard_deadline);
    if now >= quiet_deadline {
        None
    } else {
        Some(quiet_deadline.saturating_duration_since(now))
    }
}

/// Whether a freshly admitted idle cohort of `2..=8` short prompts (`<= max_prompt_toks`) should
/// drain all cohort prefill passes before flushing their buffered first tokens together.
/// Never triggers for lone requests (`B=1`), long prompts (`ttft_2k`, `64x2K`), or large bursts.
pub(crate) fn should_enable_startup_cohort(
    was_idle: bool,
    admitted_prompt_lens: &[usize],
    any_queued_long: bool,
    max_prompt_toks: usize,
) -> bool {
    was_idle
        && max_prompt_toks > 0
        && (2..=8).contains(&admitted_prompt_lens.len())
        && !any_queued_long
        && admitted_prompt_lens.iter().all(|&l| l > 0 && l <= max_prompt_toks)
}

struct ActiveSlot {
    prompt_ids: Vec<u32>,
    orig_prompt_len: usize,
    prefix_cached_tokens: usize,
    prefix_snap_target: usize,
    prefill_idx: usize,
    prefill_waves_waited: usize,
    in_startup_cohort: bool,
    pending_first: Option<SampledToken>,
    cur_tok: u32,
    gen_count: usize,
    emitted_ids: Vec<u32>,
    admit_seq: u64,
    max_new: usize,
    stop_ids: Vec<u32>,
    think_budget: Option<usize>,
    sample_spec: SampleSpec,
    in_think: bool,
    think_cnt: usize,
    horizon_forced: bool,
    started_at: Instant,
    first_tok_at: Option<Instant>,
    tx: mpsc::Sender<StreamEvent>,
}

fn collect_slot_kv_infos(active: &[Option<ActiveSlot>], engine: &ActiveEngine) -> Vec<SlotKvInfo> {
    let mut infos = Vec::new();
    for (sid, slot_opt) in active.iter().enumerate() {
        if let Some(ref slot) = slot_opt {
            infos.push(SlotKvInfo {
                sid,
                blocks_held: engine.batch_slot_blocks_held(sid),
                gen_count: slot.gen_count,
                prefill_idx: slot.prefill_idx,
                prompt_len: slot.prompt_ids.len(),
                admit_seq: slot.admit_seq,
            });
        }
    }
    infos
}

fn preempt_active_slot(
    victim_sid: usize,
    active: &mut [Option<ActiveSlot>],
    engine: &mut ActiveEngine,
    queue: &Arc<(Mutex<SchedulerQueue>, Condvar)>,
    metrics: &ServerMetrics,
) -> bool {
    let Some(slot) = active[victim_sid].take() else {
        return false;
    };
    engine.batch_free_slot(victim_sid);
    metrics.preemptions_total.fetch_add(1, Ordering::Relaxed);
    let mut recompute_prompt = slot.prompt_ids[..slot.orig_prompt_len.min(slot.prompt_ids.len())].to_vec();
    recompute_prompt.extend_from_slice(&slot.emitted_ids);
    let resumed = ResumedSlotState {
        orig_prompt_len: slot.orig_prompt_len,
        orig_prefix_cached_tokens: slot.prefix_cached_tokens,
        emitted_ids: slot.emitted_ids,
        in_think: slot.in_think,
        think_cnt: slot.think_cnt,
        horizon_forced: slot.horizon_forced,
        started_at: slot.started_at,
        first_tok_at: slot.first_tok_at,
    };
    let job = StreamHttpJob {
        prompt_ids: recompute_prompt,
        prefix_snap_target: 0,
        reusable_prefix_len: 0,
        max_new: slot.max_new,
        stop_ids: slot.stop_ids,
        think_budget: slot.think_budget,
        sample_spec: slot.sample_spec,
        enqueued_at: Instant::now(),
        tx: slot.tx,
        resumed: Some(resumed),
    };
    let (lock, _) = &**queue;
    let mut st = lock.lock().unwrap();
    st.jobs.push_front(job);
    metrics.waiting.store(st.jobs.len(), Ordering::Relaxed);
    drop(st);
    let rem_active = active.iter().filter(|s| s.is_some()).count();
    metrics.running.store(rem_active, Ordering::Relaxed);
    true
}

fn ensure_step_kv_headroom(
    needed_blks: usize,
    protected_sids: &[usize],
    active: &mut [Option<ActiveSlot>],
    engine: &mut ActiveEngine,
    queue: &Arc<(Mutex<SchedulerQueue>, Condvar)>,
    metrics: &ServerMetrics,
) -> Vec<usize> {
    let mut preempted = Vec::new();
    if needed_blks == 0 {
        return preempted;
    }
    loop {
        let (kt, kf, _, krec) = engine.kv_pool_stats();
        if kt == 0 || kf.saturating_add(krec) >= needed_blks {
            break;
        }
        let infos = collect_slot_kv_infos(active, engine);
        let Some(victim) = select_preemption_victim(&infos, protected_sids) else {
            break;
        };
        if !preempt_active_slot(victim, active, engine, queue, metrics) {
            break;
        }
        preempted.push(victim);
    }
    preempted
}

/// Age-weighted SRPT priority key for pending prefill slots (S7 starvation bound).
/// Every wave a slot waits without being scheduled reduces its effective remaining length by
/// `2048` tokens, and after `>= 8` skipped waves it is promoted to priority 0 so long prompts
/// cannot starve behind streams of short prompts.
pub(crate) fn rank_pending_prefill_slot(rem_tokens: usize, waves_waited: usize) -> usize {
    if waves_waited >= 8 {
        0
    } else {
        rem_tokens.saturating_sub(waves_waited.saturating_mul(2048))
    }
}

/// Full sort key for pending prefill slots: in-progress slots (`prefill_idx > 0`) always
/// finish before unstarted slots (`prefill_idx == 0`) so age promotion (`waves_waited >= 8`)
/// cannot preempt a partially prefilled long prompt and delay its first token.
pub(crate) fn pending_prefill_sort_key(
    prefill_idx: usize,
    rem_tokens: usize,
    waves_waited: usize,
    sid: usize,
) -> (u8, usize, usize, usize) {
    let in_prog: u8 = if prefill_idx > 0 { 0 } else { 1 };
    let eff = rank_pending_prefill_slot(rem_tokens, waves_waited);
    (in_prog, eff, rem_tokens, sid)
}

/// Canonical 64-token prefix-cache snapshot target for an admitted prompt (W0.3 / D-006).
/// Prefers the longest shared prefix seen in recent history or peer requests; otherwise, for
/// long single-turn prompts (`aligned >= auto_snap_min`, default 4096) with at least 512 uncached
/// aligned tokens, snapshots at `(prompt_len / 64) * 64` so subsequent multi-turn follow-ups
/// restore bit-identical prefill state without splitting short cold bursts or tiny follow-up deltas.
/// Whether a single-slot final wave can capture its canonical 64-token prefix snapshot inline
/// without splitting off a tiny `< 64`-token tail forward pass.
pub(crate) fn should_inline_prefix_snap(
    can_inline: bool,
    packed_empty: bool,
    pending_count: usize,
    prefill_chunk: usize,
    prefill_idx: usize,
    take: usize,
    prompt_len: usize,
    prefix_snap_target: usize,
) -> bool {
    can_inline
        && packed_empty
        && prefix_snap_target >= 64
        && prefix_snap_target % 64 == 0
        && prefill_idx < prefix_snap_target
        && prefill_idx + take > prefix_snap_target
        && prefill_idx + take == prompt_len
        && (prefix_snap_target - prefill_idx) >= 64
        && (prefix_snap_target - prefill_idx) % 64 == 0
        && (pending_count == 1 || prefill_chunk.saturating_sub(take) < 512)
}

pub(crate) fn resolve_prefix_snap_target(
    prompt_len: usize,
    restored: usize,
    shared: usize,
    auto_snap_min: usize,
) -> usize {
    if shared >= 64 && shared > restored && shared <= prompt_len {
        return shared;
    }
    if auto_snap_min >= 64 {
        let aligned = (prompt_len / 64) * 64;
        if aligned >= auto_snap_min && aligned.saturating_sub(restored) >= auto_snap_min.min(512) {
            return aligned;
        }
    }
    0
}

/// KV block pool admission check (S7): rejects with `Err(retry_after_secs)` when the pool
/// exceeds `high_water_pct` while requests are running or queued (never drops or silently OOMs).
pub(crate) fn check_kv_admission(
    kv_total: usize,
    kv_free: usize,
    queued_blocks: usize,
    need_blocks: usize,
    running: usize,
    waiting: usize,
    max_batch: usize,
    high_water_pct: usize,
) -> Result<(), u64> {
    if kv_total == 0 || (running == 0 && waiting == 0) {
        return Ok(());
    }
    let hw_pct = high_water_pct.clamp(1, 100);
    let hw_blocks = (kv_total.saturating_mul(hw_pct)) / 100;
    let used_blocks = kv_total.saturating_sub(kv_free);
    let projected = used_blocks
        .saturating_add(queued_blocks)
        .saturating_add(need_blocks);
    if projected > hw_blocks {
        let retry_after = (1 + waiting / max_batch.max(1)).clamp(1, 30) as u64;
        Err(retry_after)
    } else {
        Ok(())
    }
}

pub fn run_continuous_batched_http_server(
    listener: TcpListener,
    mut engine: ActiveEngine,
    tok: BpeTokenizer,
    model_name: String,
    cli: CliArgs,
    sec: HttpSecurityConfig,
) {
    let max_batch = match engine.batch_prepare_with_cap(cli.max_batch) {
        Ok(cap) => cap,
        Err(e) => {
            eprintln!("[cocoon-serve] Failed to allocate dynamic batch pool: {e}");
            std::process::exit(1);
        }
    };
    let tok = Arc::new(tok);
    let model_name = Arc::new(model_name);
    let metrics = Arc::new(ServerMetrics::new(max_batch));
    let (kv_tot0, kv_free0, pref_e0, pref_b0) = engine.kv_pool_stats();
    metrics.kv_blocks_total.store(kv_tot0, Ordering::Relaxed);
    metrics.kv_blocks_free.store(kv_free0, Ordering::Relaxed);
    metrics.kv_blocks_evictable.store(pref_b0, Ordering::Relaxed);
    metrics.prefix_entries.store(pref_e0, Ordering::Relaxed);
    let vram_gib = engine.vram_allocated_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    let gpu_count = engine.gpu_count();
    let gpu_topology = Arc::new(engine.gpu_interconnect_topology().to_string());
    let eos_id = engine.eos_token_id();
    let pad_eos_id = engine.pad_eos_token_id();
    let default_think_budget = engine.default_think_budget();
    let max_seq = engine.batch_max_seq();
    let profile = Arc::new(engine.numeric_profile());
    let profile_sha = profile.numeric_profile_sha256();
    let canonical_64_prefill = profile.prefill_segmentation == "canonical_64";
    let fp = engine.build_fingerprint(
        &cli.model,
        if cli.ep_peer.is_some() { cli.ep_world } else { 1 },
        cli.spec_k,
    );
    let fp_sha = fp.fingerprint_sha256();
    let sys_fp = Arc::new(format!("cocoon-{}", &fp_sha[..16]));
    let ledger: Option<Arc<Mutex<RecordLedger>>> = if let Some(ref rdir) = cli.record_dir {
        match RecordLedger::open(rdir, fp) {
            Ok(l) => {
                println!(
                    "[cocoon-record] Decision ledger active -> {} (fp={}, profile_sha={})",
                    l.ledger_path().display(),
                    &fp_sha[..16],
                    &profile_sha[..16],
                );
                Some(Arc::new(Mutex::new(l)))
            }
            Err(e) => {
                eprintln!("[cocoon-record] Failed to open record ledger at {}: {e}", rdir.display());
                std::process::exit(1);
            }
        }
    } else {
        None
    };
    let default_max_tokens = cli.max_tokens;
    let default_temp = cli.temperature;
    let default_mode = cli.mode;
    let thinking_answer_reserve = cli.thinking_answer_reserve;
    let wait_ms: u64 = env::var("COCOON_BATCH_WAIT_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let cohort_quiet_us: u64 = env::var("COCOON_COHORT_QUIET_US")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2500);
    let cohort_gather_cap_ms: u64 = env::var("COCOON_COHORT_GATHER_CAP_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let cohort_max_prompt_toks: usize = env::var("COCOON_COHORT_MAX_PROMPT_TOKS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);
    let queue: Arc<(Mutex<SchedulerQueue>, Condvar)> = Arc::new((
        Mutex::new(SchedulerQueue {
            jobs: VecDeque::new(),
            reset_prefix_reqs: Vec::new(),
            pending_http: 0,
            last_enqueue_at: None,
        }),
        Condvar::new(),
    ));

    // Accept thread spawns per-connection HTTP/SSE handlers; main thread owns CUDA context!
    let q_acc = Arc::clone(&queue);
    let tok_acc = Arc::clone(&tok);
    let mn_acc = Arc::clone(&model_name);
    let met_acc = Arc::clone(&metrics);
    let prof_acc = Arc::clone(&profile);
    let sfp_acc = Arc::clone(&sys_fp);
    let led_acc = ledger.clone();
    let spec_stats_json: Arc<Mutex<String>> = Arc::new(Mutex::new(engine.spec_telemetry_json()));
    let sp_acc = Arc::clone(&spec_stats_json);
    let topo_acc = Arc::clone(&gpu_topology);
    let sec_acc = Arc::new(sec);
    let soft_nofile = soft_nofile_limit().unwrap_or(65_536);
    let env_max_conns: Option<usize> = env::var("COCOON_MAX_HTTP_CONNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&v| v > 0);
    // Reserve 64 FDs for listening socket, CUDA/DRM handles, logs, and ledger files so accept()
    // returns clean HTTP 503 BEFORE hitting kernel EMFILE silent drops.
    let soft_conn_cap = env_max_conns
        .unwrap_or(soft_nofile.saturating_sub(64).max(16))
        .min(soft_nofile.saturating_sub(32).max(8));
    install_shutdown_handlers();
    std::thread::spawn(move || {
        struct ActiveConnGuard(Arc<ServerMetrics>);
        impl Drop for ActiveConnGuard {
            fn drop(&mut self) {
                self.0.http_conns_active.fetch_sub(1, Ordering::Relaxed);
            }
        }
        let mut last_emfile_log = Instant::now() - Duration::from_secs(10);
        while !shutdown_requested() {
            if !wait_listener_readable(&listener, 200) {
                continue;
            }
            match listener.accept() {
                Ok((mut conn, _)) => {
                    let _ = conn.set_nodelay(true);
                    let cur = met_acc.http_conns_active.fetch_add(1, Ordering::Relaxed) + 1;
                    if cur > soft_conn_cap {
                        met_acc.http_conns_active.fetch_sub(1, Ordering::Relaxed);
                        met_acc.rejected_fd_503_total.fetch_add(1, Ordering::Relaxed);
                        // Drain any queued request bytes before closing so Linux sends FIN (not RST)
                        // and the client cleanly receives the HTTP 503 response.
                        let _ = conn.set_read_timeout(Some(Duration::from_millis(5)));
                        let mut drain = [0u8; 2048];
                        let _ = std::io::Read::read(&mut conn, &mut drain);
                        write_http_json_with_headers(
                            &mut conn,
                            "503 Service Unavailable",
                            "Retry-After: 1\r\n",
                            "{\"error\":{\"message\":\"server open-file-descriptor/connection ceiling reached; raise ulimit -n (recommended 65536) or retry\",\"type\":\"server_error\",\"code\":\"fd_limit_reached\"}}",
                        );
                        let _ = conn.shutdown(std::net::Shutdown::Write);
                        let _ = std::io::Read::read(&mut conn, &mut drain);
                        continue;
                    }
                    let q = Arc::clone(&q_acc);
                    let t = Arc::clone(&tok_acc);
                    let mn = Arc::clone(&mn_acc);
                    let m = Arc::clone(&met_acc);
                    let prof = Arc::clone(&prof_acc);
                    let sfp = Arc::clone(&sfp_acc);
                    let led = led_acc.clone();
                    let sp = Arc::clone(&sp_acc);
                    let topo = Arc::clone(&topo_acc);
                    let sc = Arc::clone(&sec_acc);
                    std::thread::spawn(move || {
                        let _guard = ActiveConnGuard(Arc::clone(&m));
                        handle_continuous_http_conn(
                            conn,
                            q,
                            &t,
                            &mn,
                            &m,
                            &sp,
                            &prof,
                            &sfp,
                            led,
                            &sc,
                            vram_gib,
                            gpu_count,
                            &topo,
                            eos_id,
                            default_max_tokens,
                            default_temp,
                            default_mode,
                            default_think_budget,
                            thinking_answer_reserve,
                        );
                    });
                }
                Err(e) => {
                    let code = e.raw_os_error();
                    let is_fd_exhaust = matches!(code, Some(23) | Some(24)); // ENFILE / EMFILE
                    if is_fd_exhaust {
                        met_acc.rejected_fd_503_total.fetch_add(1, Ordering::Relaxed);
                        if last_emfile_log.elapsed() >= Duration::from_secs(2) {
                            eprintln!(
                                "[cocoon-serve] WARNING accept() hit FD limit ({e}); active_conns={}, soft_nofile={soft_nofile}. Raise `ulimit -n 65536`.",
                                met_acc.http_conns_active.load(Ordering::Relaxed),
                            );
                            last_emfile_log = Instant::now();
                        }
                        std::thread::sleep(Duration::from_millis(5));
                    } else if e.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    } else {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                }
            }
        }
        eprintln!("[cocoon-serve] Accept loop stopping after shutdown signal.");
        let (_, cvar) = &*q_acc;
        cvar.notify_all();
    });

    if let Err(e) = engine.batch_warmup_graphs() {
        eprintln!("[cocoon-serve] Graph warmup skipped: {e}");
    }
    let prefill_chunk = engine.prefill_chunk();
    println!(
        "[cocoon-serve] Continuous HTTP/SSE scheduler active (profile={}, batch_invariant={}, numeric_profile_sha256={}, driver={}, cuda={}, quant={}, kv={}, indexer={}, segmentation={}, max_batch={max_batch}, max_seq={max_seq}, prefill_chunk={prefill_chunk}, kv_blocks={kv_tot0}, wait={wait_ms}ms)",
        profile.profile_name,
        profile.is_batch_invariant(),
        profile_sha,
        profile.nvidia_driver_version,
        profile.cuda_label(),
        profile.quant_mode_label(),
        profile.kv_dtype,
        profile.indexer_dtype,
        profile.prefill_segmentation,
    );

    let mut active: Vec<Option<ActiveSlot>> = (0..max_batch).map(|_| None).collect();
    let mut next_admit_seq: u64 = 1;
    let mut prefix_history = PrefixHistory::new(512.max(max_batch * 2));
    let mut sids = Vec::with_capacity(max_batch);
    let mut step_toks = Vec::with_capacity(max_batch);
    let mut step_specs = Vec::with_capacity(max_batch);
    let mut step_idxs = Vec::with_capacity(max_batch);
    let prefill_wave_cap: usize = std::env::var("COCOON_PREFILL_WAVE_CAP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| if max_batch >= 128 { 1 } else { engine.default_prefill_wave_cap() });
    let active_prefill_chunk: usize = std::env::var("COCOON_ACTIVE_PREFILL_CHUNK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| {
            if max_batch >= 256 {
                prefill_chunk
            } else if max_batch >= 128 {
                prefill_chunk.min(8192)
            } else {
                prefill_chunk
            }
        })
        .clamp(64, prefill_chunk);
    let prefill_coalesce_toks: usize = std::env::var("COCOON_PREFILL_COALESCE_TOKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(if max_batch >= 256 { 8192 } else if max_batch >= 128 { 2048 } else { 0 });
    let prefill_coalesce_ms: u64 = std::env::var("COCOON_PREFILL_COALESCE_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(if max_batch >= 256 { 500 } else { 180 });
    let prefix_auto_snap_min: usize = std::env::var("COCOON_PREFIX_AUTO_SNAP_MIN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);
    let mut prefill_burst = 0usize;

    let think_open_id = tok.token_to_id("<think>").unwrap_or(248068);
    let think_close_id = tok.token_to_id("</think>").unwrap_or(248069);
    let i2_think_open = tok.token_to_id("<|content_thinking|>");
    let i2_end_msg = tok.token_to_id("<|end_message|>");
    let i2_text_open = tok.token_to_id("<|content_text|>");
    let emit_slot_token = |slot_opt: &mut Option<ActiveSlot>, mut sampled: SampledToken, metrics: &ServerMetrics| -> bool {
        let mut finished: Option<&'static str> = None;
        if let Some(ref mut slot) = slot_opt {
            if slot.first_tok_at.is_none() {
                slot.first_tok_at = Some(Instant::now());
            }
            if slot.max_new == 0 {
                finished = Some("length");
            } else {
                let raw_tok = sampled.token_id;
                let mut tok_out = raw_tok;
                let is_reasoning_tok;
                if raw_tok == think_open_id || Some(raw_tok) == i2_think_open {
                    slot.in_think = true;
                    slot.think_cnt = 0;
                    is_reasoning_tok = true;
                } else if raw_tok == think_close_id
                    || (slot.in_think && (Some(raw_tok) == i2_end_msg || Some(raw_tok) == i2_text_open))
                {
                    slot.in_think = false;
                    is_reasoning_tok = true;
                } else if slot.in_think {
                    slot.think_cnt += 1;
                    if let Some(cap) = slot.think_budget {
                        if slot.think_cnt >= cap {
                            slot.in_think = false;
                            slot.horizon_forced = true;
                            tok_out = i2_end_msg.unwrap_or(think_close_id);
                            is_reasoning_tok = true;
                        } else {
                            is_reasoning_tok = true;
                        }
                    } else {
                        is_reasoning_tok = true;
                    }
                } else {
                    is_reasoning_tok = false;
                }
                sampled.token_id = tok_out;

                if tok_out == eos_id || tok_out == pad_eos_id || slot.stop_ids.contains(&tok_out) {
                    finished = Some("stop");
                } else {
                    slot.gen_count += 1;
                    slot.cur_tok = tok_out;
                    slot.emitted_ids.push(tok_out);
                    metrics.tokens_total.fetch_add(1, Ordering::Relaxed);
                    if slot
                        .tx
                        .send(StreamEvent::Token {
                            sampled,
                            is_reasoning: is_reasoning_tok,
                        })
                        .is_err()
                    {
                        finished = Some("stop");
                    } else if slot.gen_count >= slot.max_new {
                        finished = Some("length");
                    }
                }
            }
        }
        if let Some(reason) = finished {
            if let Some(slot) = slot_opt.take() {
                let now = Instant::now();
                let prefill_ms = slot
                    .first_tok_at
                    .unwrap_or(now)
                    .duration_since(slot.started_at)
                    .as_secs_f64()
                    * 1000.0;
                let decode_ms = now
                    .duration_since(slot.first_tok_at.unwrap_or(now))
                    .as_secs_f64()
                    * 1000.0;
                metrics.requests_total.fetch_add(1, Ordering::Relaxed);
                let _ = slot.tx.send(StreamEvent::Done {
                    prompt_tokens: slot.orig_prompt_len,
                    cached_tokens: slot.prefix_cached_tokens,
                    gen_tokens: slot.gen_count,
                    finish_reason: reason,
                    prefill_ms,
                    decode_ms,
                    horizon_forced: slot.horizon_forced,
                });
            }
            true
        } else {
            false
        }
    };

    loop {
        let mut active_count = active.iter().filter(|s| s.is_some()).count();
        metrics.running.store(active_count, Ordering::Relaxed);
        let (kv_tot, kv_free, pref_e, pref_b) = engine.kv_pool_stats();
        metrics.kv_blocks_total.store(kv_tot, Ordering::Relaxed);
        metrics.kv_blocks_free.store(kv_free, Ordering::Relaxed);
        metrics.kv_blocks_evictable.store(pref_b, Ordering::Relaxed);
        metrics.prefix_entries.store(pref_e, Ordering::Relaxed);

        // 1. Wait for work or control commands if completely idle, then pop quickly & drop mutex!
        let was_idle = active_count == 0;
        let cohort_frozen = active
            .iter()
            .any(|s| s.as_ref().is_some_and(|sl| sl.in_startup_cohort));
        let mut pending_resets: Vec<mpsc::Sender<(bool, usize, usize)>> = Vec::new();
        let mut to_admit: Vec<(usize, StreamHttpJob)> = Vec::new();
        let mut peer_prompts_snapshot: Vec<Vec<u32>> = Vec::new();
        let mut any_queued_long = false;
        {
            let (lock, cvar) = &*queue;
            let mut st = lock.lock().unwrap();
            if was_idle {
                while st.jobs.is_empty() && st.reset_prefix_reqs.is_empty() {
                    if shutdown_requested() {
                        drop(st);
                        let drain_deadline = Instant::now() + Duration::from_secs(5);
                        while metrics.http_conns_active.load(Ordering::Relaxed) > 0
                            && Instant::now() < drain_deadline
                        {
                            std::thread::sleep(Duration::from_millis(10));
                        }
                        eprintln!("[cocoon-serve] Scheduler drained and exited cleanly.");
                        return;
                    }
                    let (nst, _) = cvar.wait_timeout(st, Duration::from_millis(200)).unwrap();
                    st = nst;
                }
                if st.reset_prefix_reqs.is_empty() && wait_ms > 0 && st.jobs.len() < max_batch {
                    let first_enq = st
                        .jobs
                        .front()
                        .map(|j| j.enqueued_at)
                        .unwrap_or_else(Instant::now);
                    let gather_cap = Duration::from_millis(cohort_gather_cap_ms.max(wait_ms));
                    while st.reset_prefix_reqs.is_empty() {
                        let now = Instant::now();
                        let last_enq = st.last_enqueue_at.unwrap_or(first_enq);
                        let all_short_queued = cohort_max_prompt_toks > 0
                            && st.jobs.iter().all(|j| j.prompt_ids.len() <= cohort_max_prompt_toks);
                        let quiet_gap = Duration::from_micros(if all_short_queued {
                            cohort_quiet_us
                        } else {
                            cohort_quiet_us.min(500)
                        });
                        let Some(rem) = idle_admission_wait_remaining(
                            now,
                            first_enq,
                            last_enq,
                            st.jobs.len(),
                            st.pending_http,
                            max_batch,
                            quiet_gap,
                            gather_cap,
                        ) else {
                            break;
                        };
                        let (nst, _) = cvar.wait_timeout(st, rem).unwrap();
                        st = nst;
                    }
                }
            }
            if !st.reset_prefix_reqs.is_empty() {
                pending_resets.append(&mut st.reset_prefix_reqs);
            }
            // Process prefix cache resets BEFORE admitting new jobs!
            if !pending_resets.is_empty() {
                drop(st);
                let (supported, evicted, freed_blocks) = engine.reset_prefix_cache();
                prefix_history.clear();
                for reply in pending_resets.drain(..) {
                    let _ = reply.send((supported, evicted, freed_blocks));
                }
                let (kt, kf, pe, pb) = engine.kv_pool_stats();
                metrics.kv_blocks_total.store(kt, Ordering::Relaxed);
                metrics.kv_blocks_free.store(kf, Ordering::Relaxed);
                metrics.kv_blocks_evictable.store(pb, Ordering::Relaxed);
                metrics.prefix_entries.store(pe, Ordering::Relaxed);
                st = lock.lock().unwrap();
            }

            // Pop newly queued requests quickly under the queue mutex (KV restore/hashing runs outside!).
            if !cohort_frozen {
                let (kt, kf, _, kv_reclaimable) = engine.kv_pool_stats();
                let kv_avail = kf.saturating_add(kv_reclaimable);
                let mut proj_active = active_count;
                let mut proj_need_blks: usize = active
                    .iter()
                    .enumerate()
                    .filter_map(|(sid, s)| {
                        s.as_ref().map(|sl| {
                            active_slot_pending_reserve(
                                sl.prompt_ids.len(),
                                engine.batch_slot_blocks_held(sid),
                                sl.gen_count,
                                sl.max_new,
                            )
                        })
                    })
                    .sum();
                let mut pinned_entries_this_tick: Vec<usize> = Vec::new();
                for sid in 0..max_batch {
                    if active[sid].is_none() {
                        if let Some(front) = st.jobs.front() {
                            if kt > 0 && proj_active > 0 {
                                let est_hit = engine.batch_estimate_prefix_hit(&front.prompt_ids);
                                let already_pinned = match est_hit {
                                    Some((eidx, matched_blks, cur_pinned)) => {
                                        if pinned_entries_this_tick.contains(&eidx) {
                                            matched_blks
                                        } else {
                                            cur_pinned
                                        }
                                    }
                                    None => 0,
                                };
                                let emitted_so_far = front
                                    .resumed
                                    .as_ref()
                                    .map(|r| r.emitted_ids.len())
                                    .unwrap_or(0);
                                let rem_new = front.max_new.saturating_sub(emitted_so_far);
                                let need_blks = admission_net_blocks(
                                    front.prompt_ids.len(),
                                    rem_new,
                                    already_pinned,
                                );
                                // Reserve 2 global safety blocks so decoding slots never hit a race.
                                if kv_avail < proj_need_blks.saturating_add(need_blks).saturating_add(2) {
                                    break;
                                }
                                if let Some((eidx, _, _)) = est_hit {
                                    if !pinned_entries_this_tick.contains(&eidx) {
                                        pinned_entries_this_tick.push(eidx);
                                    }
                                }
                                proj_need_blks = proj_need_blks.saturating_add(need_blks);
                            }
                        } else {
                            break;
                        }
                        if let Some(job) = st.jobs.pop_front() {
                            to_admit.push((sid, job));
                            proj_active += 1;
                        }
                    }
                }
                any_queued_long = st
                    .jobs
                    .iter()
                    .any(|j| j.prompt_ids.len() > cohort_max_prompt_toks);
                if engine.supports_prefix_cache() && !to_admit.is_empty() {
                    peer_prompts_snapshot = st
                        .jobs
                        .iter()
                        .take(8)
                        .map(|j| {
                            let rlen = j.reusable_prefix_len.min(j.prompt_ids.len());
                            j.prompt_ids[..rlen].to_vec()
                        })
                        .collect();
                }
            }
            metrics.waiting.store(st.jobs.len(), Ordering::Relaxed);
        }

        // Complete admission (KV prefix restore / hashing) OUTSIDE the queue mutex!
        let mut admitted_sids: Vec<usize> = Vec::with_capacity(to_admit.len());
        let mut admitted_lens: Vec<usize> = Vec::with_capacity(to_admit.len());
        let peer_hashes: Vec<Vec<u64>> = if engine.supports_prefix_cache() && !to_admit.is_empty() {
            to_admit
                .iter()
                .map(|(_, j)| {
                    let rlen = j.reusable_prefix_len.min(j.prompt_ids.len());
                    PrefixHistory::block_hashes(&j.prompt_ids[..rlen])
                })
                .chain(
                    peer_prompts_snapshot
                        .iter()
                        .map(|p| PrefixHistory::block_hashes(p)),
                )
                .collect()
        } else {
            Vec::new()
        };
        for (idx, (sid, job)) in to_admit.into_iter().enumerate() {
            let q_us = job.enqueued_at.elapsed().as_micros().min(u64::MAX as u128) as u64;
            metrics.queue_time_us_total.fetch_add(q_us, Ordering::Relaxed);
            if job.prompt_ids.is_empty() {
                let _ = job.tx.send(StreamEvent::Error("empty prompt".into()));
                continue;
            }
            let orig_prompt_len = job
                .resumed
                .as_ref()
                .map(|r| r.orig_prompt_len)
                .unwrap_or(job.prompt_ids.len());
            if orig_prompt_len + job.max_new + 4 >= max_seq {
                let _ = job.tx.send(StreamEvent::Error(format!(
                    "prompt ({}) + max_tokens ({}) exceeds max_seq ({max_seq})",
                    orig_prompt_len,
                    job.max_new
                )));
                continue;
            }
            let restored = match engine.batch_try_restore_prefix(sid, &job.prompt_ids) {
                Ok(n) => n,
                Err(err) => {
                    let _ = job.tx.send(StreamEvent::Error(err.to_string()));
                    continue;
                }
            };
            if restored > 0 {
                if job.resumed.is_none() {
                    metrics.prefix_hits_total.fetch_add(1, Ordering::Relaxed);
                    metrics
                        .prefix_tokens_saved_total
                        .fetch_add(restored as u64, Ordering::Relaxed);
                }
            } else if let Err(err) = engine.batch_reset_slot(sid) {
                let _ = job.tx.send(StreamEvent::Error(err.to_string()));
                continue;
            }
            let start_think = job.prompt_ids.last() == Some(&think_open_id)
                || (job.prompt_ids.len() >= 2
                    && job.prompt_ids[job.prompt_ids.len() - 2] == think_open_id
                    && tok.decode(&[*job.prompt_ids.last().unwrap()], false) == "\n");
            let cand_hashes = if idx < peer_hashes.len() {
                peer_hashes[idx].clone()
            } else {
                let rlen = job.reusable_prefix_len.min(job.prompt_ids.len());
                PrefixHistory::block_hashes(&job.prompt_ids[..rlen])
            };
            let mut eff_snap_target = if engine.supports_prefix_cache() && job.resumed.is_none() {
                job.prefix_snap_target
            } else {
                0
            };
            if engine.supports_prefix_cache()
                && job.resumed.is_none()
                && eff_snap_target == 0
                && !cand_hashes.is_empty()
            {
                let other_peers: Vec<Vec<u64>> = peer_hashes
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != idx)
                    .map(|(_, h)| h.clone())
                    .collect();
                let shared = prefix_history.longest_shared_with(&cand_hashes, &other_peers);
                let reusable_len = job.reusable_prefix_len.min(job.prompt_ids.len());
                eff_snap_target = resolve_prefix_snap_target(
                    reusable_len,
                    restored,
                    shared,
                    prefix_auto_snap_min,
                );
            }
            if job.resumed.is_none() {
                prefix_history.record(cand_hashes);
            }
            let plen = job.prompt_ids.len();
            let admit_seq = next_admit_seq;
            next_admit_seq += 1;
            let (
                slot_cached,
                slot_emitted,
                slot_in_think,
                slot_think_cnt,
                slot_horizon_forced,
                slot_started_at,
                slot_first_tok_at,
            ) = if let Some(r) = job.resumed {
                (
                    r.orig_prefix_cached_tokens,
                    r.emitted_ids,
                    r.in_think,
                    r.think_cnt,
                    r.horizon_forced,
                    r.started_at,
                    r.first_tok_at,
                )
            } else {
                (restored, Vec::new(), start_think, 0, false, Instant::now(), None)
            };
            let slot_gen_count = slot_emitted.len();
            active[sid] = Some(ActiveSlot {
                prompt_ids: job.prompt_ids,
                orig_prompt_len,
                prefix_cached_tokens: slot_cached,
                prefix_snap_target: eff_snap_target,
                prefill_idx: restored,
                prefill_waves_waited: 0,
                in_startup_cohort: false,
                pending_first: None,
                cur_tok: slot_emitted.last().copied().unwrap_or(0),
                gen_count: slot_gen_count,
                emitted_ids: slot_emitted,
                admit_seq,
                max_new: job.max_new,
                stop_ids: job.stop_ids,
                think_budget: job.think_budget,
                sample_spec: job.sample_spec,
                in_think: slot_in_think,
                think_cnt: slot_think_cnt,
                horizon_forced: slot_horizon_forced,
                started_at: slot_started_at,
                first_tok_at: slot_first_tok_at,
                tx: job.tx,
            });
            active_count += 1;
            admitted_sids.push(sid);
            admitted_lens.push(plen);
        }
        if should_enable_startup_cohort(
            was_idle,
            &admitted_lens,
            any_queued_long,
            cohort_max_prompt_toks,
        ) {
            for &sid in &admitted_sids {
                if let Some(ref mut slot) = active[sid] {
                    slot.in_startup_cohort = true;
                }
            }
        }
        metrics.running.store(active_count, Ordering::Relaxed);
        if active_count == 0 {
            continue;
        }

        // 2a. S7 Packed Prefill Scheduler (up to 8 slots totaling <= prefill_chunk tokens):
        // - Age-weighted SRPT ordering guarantees a bounded wait for long prompts.
        // - In Attested mode (`canonical_64_prefill`), every non-final segment is aligned to a
        //   64-token boundary while co-packing up to 8 slots into one forward pass (0-ULP proved
        //   by WP-5 Axis 3).
        // - Decode priority: when any slot is ready to decode, run at most `prefill_wave_cap`
        //   (default 1) prefill wave before executing a decode step so TPOT stays bounded.
        let mut pending_sids: Vec<(u8, usize, usize, usize)> = Vec::new();
        let mut n_decoding = 0usize;
        let mut pending_toks_sum = 0usize;
        let mut max_pending_wait_ms = 0u64;
        for sid in 0..max_batch {
            if let Some(ref slot) = active[sid] {
                if slot.prefill_idx < slot.prompt_ids.len() {
                    let rem = slot.prompt_ids.len() - slot.prefill_idx;
                    pending_toks_sum += rem;
                    let w_ms = slot.started_at.elapsed().as_millis().min(u64::MAX as u128) as u64;
                    if w_ms > max_pending_wait_ms {
                        max_pending_wait_ms = w_ms;
                    }
                    pending_sids.push(pending_prefill_sort_key(
                        slot.prefill_idx,
                        rem,
                        slot.prefill_waves_waited,
                        sid,
                    ));
                } else {
                    n_decoding += 1;
                }
            }
        }
        let mut has_decoding = n_decoding > 0;
        let defer_tiny_prefill = has_decoding
            && prefill_coalesce_toks > 0
            && pending_toks_sum < prefill_coalesce_toks
            && max_pending_wait_ms < prefill_coalesce_ms;
        if !pending_sids.is_empty() && !defer_tiny_prefill {
            let step_prefill_chunk = if has_decoding {
                active_prefill_chunk
            } else {
                prefill_chunk
            };
            pending_sids.sort_unstable();
            let max_pack_slots = max_batch;
            // (sid, chunk, is_last, spec, snap_after, inline_snap_target)
            let mut packed_meta: Vec<(usize, Vec<u32>, bool, SampleSpec, bool, Option<usize>)> = Vec::new();
            let mut packed_sids: Vec<usize> = Vec::new();
            let mut packed_toks = 0usize;
            let mut inline_snap_job: Option<(usize, Vec<u32>, SampleSpec, usize)> = None;
            let can_inline_snap = engine.can_inline_prefix_snap();
            let vram_snap_cap = engine.vram_prefix_snap_cap();
            let mut inline_snap_cnt = 0usize;
            for (_, _, _, sid) in &pending_sids {
                let sid = *sid;
                if packed_meta.len() >= max_pack_slots {
                    break;
                }
                let slot = active[sid].as_ref().unwrap();
                let rem = slot.prompt_ids.len() - slot.prefill_idx;
                let budget = step_prefill_chunk.saturating_sub(packed_toks);
                if budget == 0 {
                    break;
                }
                // If we already packed >=1 slot and this slot would only partially fit a tiny tail,
                // only pack it if the whole remaining chunk fits or budget >= 512 tokens.
                if !packed_meta.is_empty() && rem > budget && budget < 512 {
                    continue;
                }
                let mut take = budget.min(rem);
                if canonical_64_prefill && rem > take && step_prefill_chunk >= 64 {
                    // Canonical 64-token segmentation: never cut a non-final prefill segment
                    // except at an absolute multiple of 64 tokens.
                    let aligned = (take / 64) * 64;
                    if aligned == 0 {
                        continue;
                    }
                    take = aligned;
                }
                if should_inline_prefix_snap(
                    can_inline_snap,
                    packed_meta.is_empty(),
                    pending_sids.len(),
                    step_prefill_chunk,
                    slot.prefill_idx,
                    take,
                    slot.prompt_ids.len(),
                    slot.prefix_snap_target,
                ) {
                    let next_idx = slot.prefill_idx + take;
                    let chunk = slot.prompt_ids[slot.prefill_idx..next_idx].to_vec();
                    packed_sids.push(sid);
                    inline_snap_job = Some((sid, chunk, slot.sample_spec, slot.prefix_snap_target));
                    break;
                }
                let mut inline_snap_target: Option<usize> = None;
                if slot.prefix_snap_target >= 64
                    && slot.prefill_idx < slot.prefix_snap_target
                    && slot.prefill_idx + take > slot.prefix_snap_target
                {
                    let snap_local = slot.prefix_snap_target - slot.prefill_idx;
                    if can_inline_snap
                        && inline_snap_cnt < vram_snap_cap
                        && slot.prefix_snap_target % 64 == 0
                        && slot.prefill_idx + take == slot.prompt_ids.len()
                        && snap_local >= 64
                        && snap_local % 64 == 0
                    {
                        // Zero-split inline prefix snapshot inside the packed forward pass!
                        inline_snap_target = Some(slot.prefix_snap_target);
                        inline_snap_cnt += 1;
                    } else {
                        take = snap_local;
                    }
                }
                let next_idx = slot.prefill_idx + take;
                let chunk = slot.prompt_ids[slot.prefill_idx..next_idx].to_vec();
                let snap_after = inline_snap_target.is_none()
                    && slot.prefix_snap_target >= 64
                    && next_idx == slot.prefix_snap_target;
                let is_last = next_idx == slot.prompt_ids.len();
                packed_toks += take;
                packed_sids.push(sid);
                packed_meta.push((sid, chunk, is_last, slot.sample_spec, snap_after, inline_snap_target));
                if packed_toks >= step_prefill_chunk {
                    break;
                }
            }
            for &(_, _, _, sid) in &pending_sids {
                if let Some(ref mut slot) = active[sid] {
                    if packed_sids.contains(&sid) {
                        slot.prefill_waves_waited = 0;
                    } else {
                        slot.prefill_waves_waited = slot.prefill_waves_waited.saturating_add(1);
                    }
                }
            }
            let any_emitting_before_pf = active
                .iter()
                .any(|s| s.as_ref().is_some_and(|sl| sl.first_tok_at.is_some()));
            metrics.steps_total.fetch_add(1, Ordering::Relaxed);
            let t_prefill_pass = Instant::now();
            if let Some((sid, chunk_vec, spec, snap_target)) = inline_snap_job {
                let need_blks = blocks_needed_for_end_pos(
                    engine.batch_slot_blocks_held(sid),
                    engine.batch_slot_pos(sid) + chunk_vec.len(),
                );
                let preempted = ensure_step_kv_headroom(
                    need_blks,
                    &[sid],
                    &mut active,
                    &mut engine,
                    &queue,
                    &metrics,
                );
                if preempted.contains(&sid) || active[sid].is_none() {
                    continue;
                }
                let step_idx = active[sid].as_ref().map(|s| s.gen_count as u64).unwrap_or(0);
                let prefix_slice: Vec<u32> = active[sid]
                    .as_ref()
                    .map(|s| s.prompt_ids[..snap_target].to_vec())
                    .unwrap_or_default();
                match engine.batch_prefill_chunk_inline_snap_sampled(
                    sid,
                    &chunk_vec,
                    true,
                    spec,
                    step_idx,
                    Some(&prefix_slice),
                ) {
                    Ok(pred_opt) => {
                        if let Some(ref mut slot) = active[sid] {
                            slot.prefill_idx += chunk_vec.len();
                        }
                        if let Some(st) = pred_opt {
                            if active[sid].as_ref().is_some_and(|sl| sl.in_startup_cohort) {
                                active[sid].as_mut().unwrap().pending_first = Some(st);
                            } else if emit_slot_token(&mut active[sid], st, &metrics) {
                                engine.batch_free_slot(sid);
                            } else {
                                has_decoding = true;
                            }
                        }
                    }
                    Err(err) => {
                        let msg = err.to_string();
                        if is_kv_exhaustion_err(&msg)
                            && active.iter().filter(|s| s.is_some()).count() > 1
                        {
                            let infos = collect_slot_kv_infos(&active, &engine);
                            if let Some(victim) = select_preemption_victim(&infos, &[sid]) {
                                preempt_active_slot(victim, &mut active, &mut engine, &queue, &metrics);
                                continue;
                            }
                        }
                        if let Some(slot) = active[sid].take() {
                            let _ = slot.tx.send(StreamEvent::Error(msg));
                        }
                        engine.batch_free_slot(sid);
                    }
                }
            } else {
                // Pre-check exact KV headroom for packed prefill wave; shrink wave first, then
                // preempt ONE single victim slot if needed (NEVER abort sibling slots!).
                let (kt_pf, kf_pf, _, krec_pf) = engine.kv_pool_stats();
                if kt_pf > 0 && !packed_meta.is_empty() {
                    let avail_pf = kf_pf.saturating_add(krec_pf);
                    let mut cum_need = 0usize;
                    let mut keep_n = 0usize;
                    for (sid, ch, _, _, _, _) in &packed_meta {
                        let slot_need = blocks_needed_for_end_pos(
                            engine.batch_slot_blocks_held(*sid),
                            engine.batch_slot_pos(*sid) + ch.len(),
                        );
                        if keep_n > 0 && cum_need.saturating_add(slot_need) > avail_pf {
                            break;
                        }
                        cum_need = cum_need.saturating_add(slot_need);
                        keep_n += 1;
                    }
                    if keep_n < packed_meta.len() {
                        packed_meta.truncate(keep_n);
                    }
                    if cum_need > avail_pf {
                        let prot: Vec<usize> = packed_meta.iter().map(|(s, ..)| *s).collect();
                        let preempted = ensure_step_kv_headroom(
                            cum_need,
                            &prot,
                            &mut active,
                            &mut engine,
                            &queue,
                            &metrics,
                        );
                        if !preempted.is_empty() {
                            packed_meta.retain(|(s, ..)| !preempted.contains(s) && active[*s].is_some());
                        }
                    }
                }
                if packed_meta.is_empty() {
                    continue;
                }
                let active_long_cnt = active
                    .iter()
                    .filter(|o| o.as_ref().map(|s| s.prompt_ids.len() >= 16384).unwrap_or(false))
                    .count();
                let mut df_skip_mask: [u64; 8] = [0u64; 8];
                for (sid, ch, _, _, snap_after, inline_snap) in &packed_meta {
                    if !*snap_after && inline_snap.is_none() {
                        let rem_after = active[*sid]
                            .as_ref()
                            .map(|s| s.prompt_ids.len().saturating_sub(s.prefill_idx + ch.len()))
                            .unwrap_or(0);
                        if rem_after >= 2048 || active_long_cnt >= 4 {
                            df_skip_mask[(*sid / 64).min(7)] |= 1u64 << (*sid & 63);
                        }
                    }
                }
                engine.set_dflash2_prefill_skip_mask(df_skip_mask);
                let packed_refs: Vec<(usize, &[u32], bool, SampleSpec, u64)> = packed_meta
                    .iter()
                    .map(|(sid, ch, is_last, spec, _, _)| {
                        let step_idx = active[*sid].as_ref().map(|s| s.gen_count as u64).unwrap_or(0);
                        (*sid, ch.as_slice(), *is_last, *spec, step_idx)
                    })
                    .collect();
                let inline_snap_vecs: Vec<Option<Vec<u32>>> = packed_meta
                    .iter()
                    .map(|(sid, _, _, _, _, target_opt)| {
                        target_opt.and_then(|t| active[*sid].as_ref().map(|s| s.prompt_ids[..t].to_vec()))
                    })
                    .collect();
                let inline_snap_refs: Vec<Option<&[u32]>> = inline_snap_vecs
                    .iter()
                    .map(|v| v.as_deref())
                    .collect();
                match engine.batch_prefill_packed_inline_snap_sampled(&packed_refs, &inline_snap_refs) {
                    Ok(preds) => {
                        for ((sid, chunk_vec, _, _, snap_after, _), pred_opt) in
                            packed_meta.into_iter().zip(preds.into_iter())
                        {
                            if let Some(ref mut slot) = active[sid] {
                                slot.prefill_idx += chunk_vec.len();
                            }
                            if snap_after {
                                if let Some(ref slot) = active[sid] {
                                    let _ = engine.batch_snapshot_prefix(
                                        sid,
                                        &slot.prompt_ids[..slot.prefill_idx],
                                    );
                                }
                            }
                            if let Some(st) = pred_opt {
                                if active[sid].as_ref().is_some_and(|sl| sl.in_startup_cohort) {
                                    active[sid].as_mut().unwrap().pending_first = Some(st);
                                } else if emit_slot_token(&mut active[sid], st, &metrics) {
                                    engine.batch_free_slot(sid);
                                } else {
                                    has_decoding = true;
                                }
                            }
                        }
                    }
                    Err(err) => {
                        let msg = err.to_string();
                        if is_kv_exhaustion_err(&msg)
                            && active.iter().filter(|s| s.is_some()).count() > 1
                        {
                            let infos = collect_slot_kv_infos(&active, &engine);
                            let prot: Vec<usize> = packed_meta.iter().map(|(s, ..)| *s).collect();
                            if let Some(victim) = select_preemption_victim(&infos, &prot) {
                                preempt_active_slot(victim, &mut active, &mut engine, &queue, &metrics);
                                continue;
                            }
                        }
                        for (sid, _, _, _, _, _) in packed_meta {
                            if let Some(slot) = active[sid].take() {
                                let _ = slot.tx.send(StreamEvent::Error(msg.clone()));
                            }
                            engine.batch_free_slot(sid);
                        }
                    }
                }
            }
            let pf_us = t_prefill_pass.elapsed().as_micros().min(u64::MAX as u128) as u64;
            metrics.prefill_time_us_total.fetch_add(pf_us, Ordering::Relaxed);
            if any_emitting_before_pf {
                metrics
                    .prefill_while_emitting_us_total
                    .fetch_add(pf_us, Ordering::Relaxed);
            }
            let cohort_still_prefilling = active.iter().any(|s| {
                s.as_ref()
                    .is_some_and(|sl| sl.in_startup_cohort && sl.prefill_idx < sl.prompt_ids.len())
            });
            if cohort_still_prefilling {
                continue;
            }
            let mut flushed_cohort = false;
            for sid in 0..max_batch {
                if active[sid].as_ref().is_some_and(|sl| sl.in_startup_cohort) {
                    flushed_cohort = true;
                    let pf_tok = {
                        let sl = active[sid].as_mut().unwrap();
                        sl.in_startup_cohort = false;
                        sl.pending_first.take()
                    };
                    if let Some(tok_st) = pf_tok {
                        if emit_slot_token(&mut active[sid], tok_st, &metrics) {
                            engine.batch_free_slot(sid);
                        } else {
                            has_decoding = true;
                        }
                    }
                }
            }
            if flushed_cohort {
                metrics.cohort_flushes_total.fetch_add(1, Ordering::Relaxed);
            }
            prefill_burst += 1;
            let more_prefills = active
                .iter()
                .any(|s| s.as_ref().is_some_and(|sl| sl.prefill_idx < sl.prompt_ids.len()));
            // If no slots are ready to decode yet, keep draining prefill waves; once any slot
            // is decoding, honor `prefill_wave_cap` (Qwen4=4, Qwen3.8/Inkling=1) to run a decode step next.
            if more_prefills && (!has_decoding || prefill_burst < prefill_wave_cap) {
                continue;
            }
        }
        prefill_burst = 0;

        // 2b. Build ONE unified CUDA-graphed decode step across ALL currently-decoding slots (`B = 1..=max_batch`)!
        sids.clear();
        step_toks.clear();
        step_specs.clear();
        step_idxs.clear();
        for sid in 0..max_batch {
            if let Some(ref slot) = active[sid] {
                if slot.prefill_idx >= slot.prompt_ids.len()
                    && slot.pending_first.is_none()
                    && !slot.in_startup_cohort
                {
                    sids.push(sid);
                    step_toks.push(slot.cur_tok);
                    step_specs.push(slot.sample_spec);
                    step_idxs.push(slot.gen_count as u64);
                }
            }
        }
        if sids.is_empty() {
            continue;
        }
        // Pre-check exact KV block headroom before decode step; preempt single victims cleanly if
        // live decode growth saturates the pool (NEVER kill sibling slots or cut streams!).
        let any_lse_pre = step_specs.iter().any(|sp| sp.needs_lse());
        let extra_toks_pre = if engine.batch_mtp_allow_step(&sids, any_lse_pre) {
            1 + engine.batch_spec_max_k()
        } else {
            1
        };
        loop {
            let (kt_d, kf_d, _, krec_d) = engine.kv_pool_stats();
            if kt_d == 0 || sids.is_empty() {
                break;
            }
            let need_dec: usize = sids
                .iter()
                .map(|&sid| {
                    blocks_needed_for_end_pos(
                        engine.batch_slot_blocks_held(sid),
                        engine.batch_slot_pos(sid) + extra_toks_pre,
                    )
                })
                .sum();
            if kf_d.saturating_add(krec_d) >= need_dec {
                break;
            }
            let infos = collect_slot_kv_infos(&active, &engine);
            let Some(victim) = select_preemption_victim(&infos, &sids) else {
                break;
            };
            if !preempt_active_slot(victim, &mut active, &mut engine, &queue, &metrics) {
                break;
            }
            if let Some(pos) = sids.iter().position(|&s| s == victim) {
                sids.remove(pos);
                step_toks.remove(pos);
                step_specs.remove(pos);
                step_idxs.remove(pos);
            }
        }
        if sids.is_empty() {
            continue;
        }
        let b = sids.len();
        metrics.steps_total.fetch_add(1, Ordering::Relaxed);
        metrics.decode_only_steps_total.fetch_add(1, Ordering::Relaxed);
        metrics.batch_slots_sum_total.fetch_add(b as u64, Ordering::Relaxed);
        if b < metrics.b_steps.len() {
            metrics.b_steps[b].fetch_add(1, Ordering::Relaxed);
        }
        let t_decode_step = Instant::now();

        let any_lse = step_specs.iter().any(|sp| sp.needs_lse());
        let think_pad = engine.batch_spec_max_k() + 1;
        let use_batch_mtp = engine.batch_mtp_allow_step(&sids, any_lse)
            && sids.iter().all(|&sid| {
                active[sid]
                    .as_ref()
                    .map(|s| {
                        !s.in_think
                            || s.think_budget
                                .map(|cap| s.think_cnt + think_pad < cap)
                                .unwrap_or(true)
                    })
                    .unwrap_or(false)
            });

        let mut step_emitted_tokens = b;
        if use_batch_mtp {
            let rem_budgets: Vec<usize> = sids
                .iter()
                .map(|&sid| {
                    active[sid]
                        .as_ref()
                        .map(|s| s.max_new.saturating_sub(s.gen_count).max(1))
                        .unwrap_or(1)
                })
                .collect();
            let (preds_multi, _, _) = match engine.batch_step_sampled_mtp(
                &sids,
                &step_toks,
                &step_specs,
                &step_idxs,
                &rem_budgets,
            ) {
                Ok(p) => p,
                Err(err) => {
                    let msg = err.to_string();
                    if is_kv_exhaustion_err(&msg)
                        && active.iter().filter(|s| s.is_some()).count() > 1
                    {
                        let infos = collect_slot_kv_infos(&active, &engine);
                        if let Some(victim) = select_preemption_victim(&infos, &[]) {
                            preempt_active_slot(victim, &mut active, &mut engine, &queue, &metrics);
                            continue;
                        }
                    }
                    for sid in 0..max_batch {
                        if let Some(slot) = active[sid].take() {
                            let _ = slot.tx.send(StreamEvent::Error(msg.clone()));
                        }
                        engine.batch_free_slot(sid);
                    }
                    continue;
                }
            };
            step_emitted_tokens = preds_multi.iter().map(|v| v.len().max(1)).sum();
            *spec_stats_json.lock().unwrap() = engine.spec_telemetry_json();
            for (bi, &sid) in sids.iter().enumerate() {
                for tok in preds_multi[bi].iter().cloned() {
                    if emit_slot_token(&mut active[sid], tok, &metrics) {
                        engine.batch_free_slot(sid);
                        break;
                    }
                }
            }
        } else {
            let preds = match engine.batch_step_sampled(&sids, &step_toks, &step_specs, &step_idxs) {
                Ok(p) => p,
                Err(err) => {
                    let msg = err.to_string();
                    if is_kv_exhaustion_err(&msg)
                        && active.iter().filter(|s| s.is_some()).count() > 1
                    {
                        let infos = collect_slot_kv_infos(&active, &engine);
                        if let Some(victim) = select_preemption_victim(&infos, &[]) {
                            preempt_active_slot(victim, &mut active, &mut engine, &queue, &metrics);
                            continue;
                        }
                    }
                    for sid in 0..max_batch {
                        if let Some(slot) = active[sid].take() {
                            let _ = slot.tx.send(StreamEvent::Error(msg.clone()));
                        }
                        engine.batch_free_slot(sid);
                    }
                    continue;
                }
            };
            // 3. Emit newly generated tokens LIVE to each SSE handler & free finished slots immediately
            for (bi, &sid) in sids.iter().enumerate() {
                if emit_slot_token(&mut active[sid], preds[bi].clone(), &metrics) {
                    engine.batch_free_slot(sid);
                }
            }
            if engine.batch_mtp_active()
                && ((metrics.decode_only_steps_total.load(Ordering::Relaxed) & 31) == 0
                    || active.iter().all(|s| s.is_none()))
            {
                *spec_stats_json.lock().unwrap() = engine.spec_telemetry_json();
            }
        }
        let dc_us = t_decode_step.elapsed().as_micros().min(u64::MAX as u128) as u64;
        engine.observe_decode_step_timing(b, step_emitted_tokens, use_batch_mtp, dc_us as f64 / 1000.0);
        metrics.decode_time_us_total.fetch_add(dc_us, Ordering::Relaxed);
        if b < metrics.b_decode_us.len() {
            metrics.b_decode_us[b].fetch_add(dc_us, Ordering::Relaxed);
        }
    }
}

fn append_ledger_record(
    ledger: &Option<Arc<Mutex<RecordLedger>>>,
    metrics: &ServerMetrics,
    draft: RecordDraft,
) -> Result<String, String> {
    let Some(ref led) = ledger else {
        return Ok(String::new());
    };
    match led.lock().unwrap().append(&draft) {
        Ok(ent) => Ok(format!(
            ",\"cocoon_record\":{{\"record_id\":{},\"seq\":{},\"state_root\":{},\"root_hash\":{}}}",
            escape_json_str(&ent.record_id),
            ent.seq,
            escape_json_str(&ent.state_root),
            escape_json_str(&ent.root_hash),
        )),
        Err(e) => {
            metrics.ledger_append_failures_total.fetch_add(1, Ordering::Relaxed);
            let msg = format!("decision ledger append failed: {e}");
            eprintln!("[cocoon-record] ERROR {msg}");
            Err(msg)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_record_draft(
    model_name: &str,
    subject_id: &str,
    spec: &SampleSpec,
    prompt_token_ids: &[u32],
    sampled_items: &[SampledToken],
    finish_reason: &str,
    raw_request_json: &str,
    response_text: &str,
    reasoning_text: &str,
    tool_calls_json: &str,
) -> RecordDraft {
    RecordDraft {
        model: model_name.to_string(),
        subject_id: subject_id.to_string(),
        temperature: spec.temperature,
        top_p: spec.top_p,
        top_k: spec.top_k,
        seed: spec.seed,
        prompt_token_ids: prompt_token_ids.to_vec(),
        output_token_ids: sampled_items.iter().map(|s| s.token_id).collect(),
        token_logprobs: sampled_items
            .iter()
            .map(|s| TokenLogprobRecord {
                token_id: s.token_id,
                logprob: s.logprob.unwrap_or(0.0),
                top_logprobs: s.top_logprobs.clone(),
            })
            .collect(),
        finish_reason: finish_reason.to_string(),
        raw_request_json: raw_request_json.to_string(),
        response_text: response_text.to_string(),
        reasoning_text: reasoning_text.to_string(),
        tool_calls_json: tool_calls_json.to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_continuous_http_conn(
    mut stream: TcpStream,
    queue: Arc<(Mutex<SchedulerQueue>, Condvar)>,
    tok: &BpeTokenizer,
    model_name: &str,
    metrics: &ServerMetrics,
    spec_stats_json: &Arc<Mutex<String>>,
    profile: &cocoon_format::profile::NumericProfile,
    sys_fp: &str,
    ledger: Option<Arc<Mutex<RecordLedger>>>,
    sec: &HttpSecurityConfig,
    vram_gib: f64,
    gpu_count: usize,
    gpu_topology: &str,
    eos_id: u32,
    default_max_tokens: usize,
    default_temp: f32,
    default_mode: DecodeMode,
    default_think_budget: Option<usize>,
    thinking_answer_reserve: usize,
) {
    let mut reader = BufReader::new(&stream);
    let head = match read_http_head(&stream, &mut reader) {
        Ok(Some(h)) => h,
        Ok(None) => return,
        Err((st, body)) => {
            write_http_json(&mut stream, st, body);
            return;
        }
    };
    let method = head.method.as_str();
    let path = route_path(head.path.as_str());
    let content_len = head.content_len;
    let header_subject = head.subject.clone();

    if method == "OPTIONS" {
        write_http_json(&mut stream, "204 No Content", "");
        return;
    }
    if method == "GET" && path == "/health" {
        let mb = metrics.max_batch.load(Ordering::Relaxed);
        let body = profile.health_json_with_edition(
            model_name,
            mb,
            vram_gib,
            gpu_count,
            gpu_topology,
            "enterprise",
            &["enterprise"],
        );
        write_http_json(&mut stream, "200 OK", &body);
        return;
    }
    if method == "POST" && path == "/v1/records/shred" {
        if let Err((st, body)) = sec.check_admin_auth(head.authorization.as_deref()) {
            write_http_json(&mut stream, st, body);
            return;
        }
        let Some(ref led) = ledger else {
            write_http_json(&mut stream, "400 Bad Request", "{\"error\":\"recording not enabled (--record-dir)\"}");
            return;
        };
        if content_len > MAX_ADMIN_BODY_BYTES {
            write_http_json(&mut stream, "413 Payload Too Large", "{\"error\":\"body exceeds 64 KiB limit\"}");
            return;
        }
        let body_buf = match read_http_body_limited(&mut reader, content_len, MAX_ADMIN_BODY_BYTES) {
            Ok(b) => b,
            Err((st, body)) => {
                write_http_json(&mut stream, st, body);
                return;
            }
        };
        if body_buf.len() > MAX_ADMIN_BODY_BYTES {
            write_http_json(&mut stream, "413 Payload Too Large", "{\"error\":\"body exceeds 64 KiB limit\"}");
            return;
        }
        let Ok(body_str) = std::str::from_utf8(&body_buf) else {
            write_http_json(&mut stream, "400 Bad Request", "{\"error\":\"invalid utf-8\"}");
            return;
        };
        let subject = parse_json(body_str)
            .ok()
            .and_then(|j| j.get("subject").and_then(|v| v.as_str()).map(|s| s.to_string()))
            .unwrap_or_default();
        if subject.is_empty() {
            write_http_json(&mut stream, "400 Bad Request", "{\"error\":\"missing 'subject'\"}");
            return;
        }
        let guard = led.lock().unwrap();
        match shred_subject_key(guard.keys_dir(), &subject) {
            Ok(_) => {
                let body = format!(
                    "{{\"status\":\"shredded\",\"subject\":{},\"gdpr_art17\":true}}",
                    escape_json_str(&subject)
                );
                write_http_json(&mut stream, "200 OK", &body);
            }
            Err(e) => {
                let body = format!("{{\"error\":{}}}", escape_json_str(&e));
                write_http_json(&mut stream, "404 Not Found", &body);
            }
        }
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
    if method == "GET" && path == "/v1/spec_stats" {
        let body = spec_stats_json.lock().unwrap().clone();
        write_http_json(&mut stream, "200 OK", &body);
        return;
    }
    let body_res = read_http_body_limited(&mut reader, content_len, MAX_HTTP_BODY_BYTES);
    if method == "GET" && path == "/metrics" {
        let body = metrics.format_prometheus(model_name, vram_gib, profile);
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
        return;
    }
    if method == "POST" && (path == "/reset_prefix_cache" || path == "/flush_cache") {
        let (tx, rx) = mpsc::channel();
        {
            let (lock, cvar) = &*queue;
            let mut st = lock.lock().unwrap();
            st.reset_prefix_reqs.push(tx);
            cvar.notify_one();
        }
        match rx.recv_timeout(Duration::from_secs(10)) {
            Ok((supported, evicted, freed_blocks)) => {
                let body = format!(
                    "{{\"status\":\"ok\",\"prefix_cache_enabled\":{supported},\"reset\":{supported},\"evicted_entries\":{evicted},\"freed_kv_blocks\":{freed_blocks},\"freed_kv_tokens\":{}}}",
                    freed_blocks * 64
                );
                write_http_json(&mut stream, "200 OK", &body);
            }
            Err(_) => {
                write_http_json(&mut stream, "504 Gateway Timeout", "{\"error\":\"prefix cache reset timed out\"}");
            }
        }
        return;
    }
    if method == "GET" && (path == "/v1/models" || path == "/models") {
        let body = format!(
            "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":{},\"owned_by\":\"egzakta-cocoon\"}}]}}",
            escape_json_str(model_name),
            unix_secs()
        );
        write_http_json(&mut stream, "200 OK", &body);
        return;
    }
    if method == "GET" && (path == "/v1/version" || path == "/version") {
        let body = "{\"version\":\"kvark-cocoon/0.9.0-beta\",\"engine\":\"cocoon\"}";
        write_http_json(&mut stream, "200 OK", body);
        return;
    }
    if method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions") {
        let mut pending_guard = PendingHttpGuard::enter(&queue);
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
            default_max_tokens,
            default_temp,
            default_mode,
            default_think_budget,
            thinking_answer_reserve,
        ) {
            Ok(r) => r,
            Err(msg) => {
                let body = format!("{{\"error\":{}}}", escape_json_str(msg));
                write_http_json(&mut stream, "400 Bad Request", &body);
                return;
            }
        };
        let stop_ids = build_stop_ids(tok, eos_id);
        let want_logprobs = req.sample_spec.want_logprobs;
        let recording_on = ledger.is_some();
        let subject_id = header_subject
            .or_else(|| json.get("user").and_then(|v| v.as_str()).map(|s| s.to_string()))
            .unwrap_or_else(|| "default".to_string());
        let mut sched_spec = req.sample_spec;
        if recording_on {
            sched_spec.want_logprobs = true;
            if sched_spec.top_logprobs < 5 {
                sched_spec.top_logprobs = 5;
            }
        }
        let prompt_ids_for_record = if recording_on {
            req.prompt_ids.clone()
        } else {
            Vec::new()
        };

        let sse_prompt_len = req.prompt_ids.len();
        let (tx, rx) = mpsc::channel();
        {
            let (lock, cvar) = &*queue;
            let mut st = lock.lock().unwrap();
            let overload_policy = OverloadPolicy::from_env();
            if overload_policy == OverloadPolicy::Reject429 {
                let hw_pct: usize = env::var("COCOON_KV_HIGH_WATER_PCT")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(90);
                let kv_tot = metrics.kv_blocks_total.load(Ordering::Relaxed);
                let kv_free = metrics.kv_blocks_free.load(Ordering::Relaxed);
                let kv_evictable = metrics.kv_blocks_evictable.load(Ordering::Relaxed);
                let kv_avail = kv_free.saturating_add(kv_evictable).min(kv_tot);
                let running = metrics.running.load(Ordering::Relaxed);
                let max_b = metrics.max_batch.load(Ordering::Relaxed);
                let queued_blks: usize = st
                    .jobs
                    .iter()
                    .map(|j| (j.prompt_ids.len() + 63) / 64 + 1)
                    .sum();
                let need_blks = (req.prompt_ids.len() + 63) / 64 + 1;
                if let Err(retry_after) = check_kv_admission(
                    kv_tot,
                    kv_avail,
                    queued_blks,
                    need_blks,
                    running,
                    st.jobs.len(),
                    max_b,
                    hw_pct,
                ) {
                    drop(st);
                    metrics.rejected_429_total.fetch_add(1, Ordering::Relaxed);
                    let hdrs = format!("Retry-After: {retry_after}\r\n");
                    let body = format!(
                        "{{\"error\":{{\"message\":\"KV block pool above high-water mark ({hw_pct}%); retry after {retry_after}s\",\"type\":\"rate_limit_error\",\"code\":\"kv_pool_saturated\"}}}}"
                    );
                    write_http_json_with_headers(&mut stream, "429 Too Many Requests", &hdrs, &body);
                    return;
                }
            } else if st.jobs.len() >= OverloadPolicy::max_queue_depth() {
                drop(st);
                let body = "{\"error\":{\"message\":\"scheduler queue depth limit reached\",\"type\":\"server_error\",\"code\":\"queue_full\"}}";
                write_http_json_with_headers(&mut stream, "503 Service Unavailable", "Retry-After: 1\r\n", body);
                return;
            }
            let enq_now = Instant::now();
            st.jobs.push_back(StreamHttpJob {
                prompt_ids: req.prompt_ids,
                prefix_snap_target: req.prefix_snap_target,
                reusable_prefix_len: req.reusable_prefix_len,
                max_new: req.max_new,
                stop_ids,
                think_budget: req.think_budget,
                sample_spec: sched_spec,
                enqueued_at: enq_now,
                tx,
                resumed: None,
            });
            st.last_enqueue_at = Some(enq_now);
            st.pending_http = st.pending_http.saturating_sub(1);
            pending_guard.disarm();
            metrics.waiting.store(st.jobs.len(), Ordering::Relaxed);
            cvar.notify_one();
        }

        let req_id = format!("chatcmpl-cocoon-{}", unix_secs());
        let created = unix_secs();
        let think_open_id = tok.token_to_id("<think>").unwrap_or(248068);
        let think_close_id = tok.token_to_id("</think>").unwrap_or(248069);

        if req.stream_sse {
            let hdr = sse_response_headers();
            if stream.write_all(hdr.as_bytes()).is_err() {
                return;
            }
            let mut dec_vis = StreamDecoder::new();
            let mut dec_rea = StreamDecoder::new();
            let mut sent_role = false;
            let mut tool_buf = String::new();
            let mut in_tool = false;
            let mut vis_acc = String::new();
            let mut rea_full = String::new();
            let mut sampled_items: Vec<SampledToken> = Vec::new();
            let mut sse_gen_count = 0usize;
            loop {
                match rx.recv_timeout(Duration::from_secs(15)) {
                    Ok(StreamEvent::Token { sampled, is_reasoning }) => {
                        sse_gen_count += 1;
                        let tid = sampled.token_id;
                        if recording_on {
                            sampled_items.push(sampled.clone());
                        }
                        let lp = if want_logprobs {
                            format!(",\"logprobs\":{{\"content\":[{}]}}", format_single_logprob_entry(tok, &sampled))
                        } else {
                            String::new()
                        };
                        if is_reasoning {
                            let piece = if tid == think_open_id || tid == think_close_id {
                                String::new()
                            } else {
                                dec_rea.push(tok, tid, true)
                            };
                            if recording_on && !piece.is_empty() {
                                rea_full.push_str(&piece);
                            }
                            if !piece.is_empty() || want_logprobs {
                                let role_part = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                                let delta = if piece.is_empty() {
                                    format!("{{{}}}", role_part.trim_end_matches(','))
                                } else {
                                    format!("{{{role_part}\"reasoning_content\":{}}}", escape_json_str(&piece))
                                };
                                let data = format!(
                                    "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"system_fingerprint\":\"{sys_fp}\",\"choices\":[{{\"index\":0,\"delta\":{delta},\"finish_reason\":null{lp}}}]}}\n\n",
                                    escape_json_str(&req_id),
                                    escape_json_str(model_name),
                                );
                                if !write_chunk(&mut stream, &data) {
                                    return;
                                }
                            }
                        } else {
                            let piece = dec_vis.push_preserving_tool_tags(tok, tid, true, req.has_tools);
                            if (!req.stop_strings.is_empty() || recording_on) && !piece.is_empty() {
                                vis_acc.push_str(&piece);
                                if !req.stop_strings.is_empty() {
                                    let (_, hit) = apply_stop_strings(&vis_acc, &req.stop_strings);
                                    if hit {
                                        // Drop rx so scheduler releases slot immediately!
                                        break;
                                    }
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
                                                "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"system_fingerprint\":\"{sys_fp}\",\"choices\":[{{\"index\":0,\"delta\":{delta},\"finish_reason\":null{lp}}}]}}\n\n",
                                                escape_json_str(&req_id),
                                                escape_json_str(model_name),
                                            );
                                            if !write_chunk(&mut stream, &data) {
                                                return;
                                            }
                                        }
                                        continue;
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
                                            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"system_fingerprint\":\"{sys_fp}\",\"choices\":[{{\"index\":0,\"delta\":{delta},\"finish_reason\":null{lp}}}]}}\n\n",
                                            escape_json_str(&req_id),
                                            escape_json_str(model_name),
                                        );
                                        if !write_chunk(&mut stream, &data) {
                                            return;
                                        }
                                    }
                                    continue;
                                }
                                if want_logprobs {
                                    let role_part = if !sent_role { sent_role = true; "\"role\":\"assistant\"" } else { "" };
                                    let data = format!(
                                        "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"system_fingerprint\":\"{sys_fp}\",\"choices\":[{{\"index\":0,\"delta\":{{{role_part}}},\"finish_reason\":null{lp}}}]}}\n\n",
                                        escape_json_str(&req_id),
                                        escape_json_str(model_name),
                                    );
                                    if !write_chunk(&mut stream, &data) {
                                        return;
                                    }
                                }
                                continue;
                            }
                            if !piece.is_empty() || want_logprobs {
                                let role_part = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                                let delta = if piece.is_empty() {
                                    format!("{{{}}}", role_part.trim_end_matches(','))
                                } else {
                                    format!("{{{role_part}\"content\":{}}}", escape_json_str(&piece))
                                };
                                let data = format!(
                                    "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"system_fingerprint\":\"{sys_fp}\",\"choices\":[{{\"index\":0,\"delta\":{delta},\"finish_reason\":null{lp}}}]}}\n\n",
                                    escape_json_str(&req_id),
                                    escape_json_str(model_name),
                                );
                                if !write_chunk(&mut stream, &data) {
                                    return;
                                }
                            }
                        }
                    }
                    Ok(StreamEvent::Done {
                        prompt_tokens,
                        cached_tokens,
                        gen_tokens,
                        mut finish_reason,
                        ..
                    }) => {
                        let rem_rea = dec_rea.flush();
                        if recording_on && !rem_rea.is_empty() {
                            rea_full.push_str(&rem_rea);
                        }
                        if !rem_rea.is_empty() {
                            let role_part = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                            let data = format!(
                                "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"system_fingerprint\":\"{sys_fp}\",\"choices\":[{{\"index\":0,\"delta\":{{{role_part}\"reasoning_content\":{}}},\"finish_reason\":null}}]}}\n\n",
                                escape_json_str(&req_id),
                                escape_json_str(model_name),
                                escape_json_str(&rem_rea),
                            );
                            let _ = write_chunk(&mut stream, &data);
                        }
                        let rem = dec_vis.flush();
                        if recording_on && !rem.is_empty() {
                            vis_acc.push_str(&rem);
                        }
                        let mut tool_norm_field = String::new();
                        let mut tool_calls_raw = "[]".to_string();
                        let mut recorded_vis = vis_acc.clone();
                        if req.has_tools {
                            tool_buf.push_str(&rem);
                            let (cleaned, calls, norms) = parse_tool_calls_with_tools_ex(
                                &tool_buf,
                                &req.tools,
                                normalize_tool_names_enabled(),
                            );
                            if !norms.is_empty() {
                                log_tool_name_normalizations(&req_id, &norms);
                                tool_norm_field = format_tool_name_normalizations_field(&norms);
                            }
                            if !cleaned.is_empty() {
                                let role_part = if !sent_role { sent_role = true; "\"role\":\"assistant\"," } else { "" };
                                let data = format!(
                                    "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"system_fingerprint\":\"{sys_fp}\",\"choices\":[{{\"index\":0,\"delta\":{{{role_part}\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                                    escape_json_str(&req_id),
                                    escape_json_str(model_name),
                                    escape_json_str(&cleaned),
                                );
                                let _ = write_chunk(&mut stream, &data);
                            }
                            if !calls.is_empty() {
                                let role_part = if !sent_role { "\"role\":\"assistant\"," } else { "" };
                                let tc_json = format_openai_tool_calls_delta_json(&calls);
                                tool_calls_raw = format_openai_tool_calls_json(&calls);
                                recorded_vis = cleaned;
                                let data = format!(
                                    "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"system_fingerprint\":\"{sys_fp}\",\"choices\":[{{\"index\":0,\"delta\":{{{role_part}\"tool_calls\":{tc_json}}},\"finish_reason\":null}}]}}\n\n",
                                    escape_json_str(&req_id),
                                    escape_json_str(model_name),
                                );
                                let _ = write_chunk(&mut stream, &data);
                                finish_reason = "tool_calls";
                            }
                        } else if !rem.is_empty() {
                            let data = format!(
                                "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"system_fingerprint\":\"{sys_fp}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                                escape_json_str(&req_id),
                                escape_json_str(model_name),
                                escape_json_str(&rem),
                            );
                            let _ = write_chunk(&mut stream, &data);
                        }
                        let record_field = if recording_on {
                            let draft = build_record_draft(
                                model_name,
                                &subject_id,
                                &req.sample_spec,
                                &prompt_ids_for_record,
                                &sampled_items,
                                finish_reason,
                                body_str,
                                &recorded_vis,
                                &rea_full,
                                &tool_calls_raw,
                            );
                            match append_ledger_record(&ledger, metrics, draft) {
                                Ok(rf) => rf,
                                Err(msg) => {
                                    let err_data = format!(
                                        "data: {{\"error\":{{\"message\":{},\"type\":\"server_error\",\"code\":\"ledger_append_failed\"}}}}\n\ndata: [DONE]\n\n",
                                        escape_json_str(&msg),
                                    );
                                    let _ = write_chunk(&mut stream, &err_data);
                                    let _ = stream.write_all(b"0\r\n\r\n");
                                    let _ = stream.flush();
                                    return;
                                }
                            }
                        } else {
                            String::new()
                        };
                        let done_data = format!(
                            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"system_fingerprint\":\"{sys_fp}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{finish_reason}\"}}],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{gen_tokens},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{cached_tokens}}}}}{record_field}{tool_norm_field}}}\n\ndata: [DONE]\n\n",
                            escape_json_str(&req_id),
                            escape_json_str(model_name),
                            prompt_tokens + gen_tokens
                        );
                        let _ = write_chunk(&mut stream, &done_data);
                        let _ = stream.write_all(b"0\r\n\r\n");
                        let _ = stream.flush();
                        return;
                    }
                    Ok(StreamEvent::Error(e)) => {
                        let err_data = format!("data: {{\"error\":{}}}\n\ndata: [DONE]\n\n", escape_json_str(&e));
                        let _ = write_chunk(&mut stream, &err_data);
                        let _ = stream.write_all(b"0\r\n\r\n");
                        let _ = stream.flush();
                        return;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if !write_chunk(&mut stream, ": keepalive\n\n") {
                            return;
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => return,
                }
            }
            rea_full.push_str(&dec_rea.flush());
            vis_acc.push_str(&dec_vis.flush());
            let (trimmed, _) = apply_stop_strings(&vis_acc, &req.stop_strings);
            let record_field = if recording_on {
                let draft = build_record_draft(
                    model_name,
                    &subject_id,
                    &req.sample_spec,
                    &prompt_ids_for_record,
                    &sampled_items,
                    "stop",
                    body_str,
                    &trimmed,
                    &rea_full,
                    "[]",
                );
                match append_ledger_record(&ledger, metrics, draft) {
                    Ok(rf) => rf,
                    Err(msg) => {
                        let err_data = format!(
                            "data: {{\"error\":{{\"message\":{},\"type\":\"server_error\",\"code\":\"ledger_append_failed\"}}}}\n\ndata: [DONE]\n\n",
                            escape_json_str(&msg),
                        );
                        let _ = write_chunk(&mut stream, &err_data);
                        let _ = stream.write_all(b"0\r\n\r\n");
                        let _ = stream.flush();
                        return;
                    }
                }
            } else {
                String::new()
            };
            let done_data = format!(
                "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"system_fingerprint\":\"{sys_fp}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{sse_prompt_len},\"completion_tokens\":{sse_gen_count},\"total_tokens\":{}}}{record_field}}}\n\ndata: [DONE]\n\n",
                escape_json_str(&req_id),
                escape_json_str(model_name),
                sse_prompt_len + sse_gen_count,
            );
            let _ = write_chunk(&mut stream, &done_data);
            let _ = stream.write_all(b"0\r\n\r\n");
            let _ = stream.flush();
        } else {
            let mut sampled_items: Vec<SampledToken> = Vec::new();
            let mut dec_vis = StreamDecoder::new();
            let mut dec_rea = StreamDecoder::new();
            let mut vis_full = String::new();
            let mut rea_full = String::new();
            loop {
                match rx.recv() {
                    Ok(StreamEvent::Token { sampled, is_reasoning }) => {
                        let tid = sampled.token_id;
                        if want_logprobs || recording_on {
                            sampled_items.push(sampled);
                        }
                        if is_reasoning {
                            if tid != think_open_id && tid != think_close_id {
                                rea_full.push_str(&dec_rea.push(tok, tid, true));
                            }
                        } else {
                            vis_full.push_str(&dec_vis.push_preserving_tool_tags(tok, tid, true, req.has_tools));
                            if !req.stop_strings.is_empty() {
                                let (_, hit) = apply_stop_strings(&vis_full, &req.stop_strings);
                                if hit {
                                    break;
                                }
                            }
                        }
                    }
                    Ok(StreamEvent::Done {
                        prompt_tokens,
                        cached_tokens,
                        gen_tokens,
                        mut finish_reason,
                        prefill_ms,
                        decode_ms,
                        horizon_forced,
                    }) => {
                        rea_full.push_str(&dec_rea.flush());
                        vis_full.push_str(&dec_vis.flush());
                        let (mut visible, reasoning) = if rea_full.is_empty() && vis_full.contains("</think>") {
                            split_think_content(&vis_full)
                        } else {
                            let rea_opt = if rea_full.is_empty() { None } else { Some(rea_full) };
                            (vis_full, rea_opt)
                        };
                        let (trimmed, hit_stop) = apply_stop_strings(&visible, &req.stop_strings);
                        if hit_stop {
                            visible = trimmed;
                            finish_reason = "stop";
                        }
                        let mut tool_calls_field = String::new();
                        let mut tool_calls_raw = "[]".to_string();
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
                                tool_calls_raw = format_openai_tool_calls_json(&calls);
                                tool_calls_field = format!(",\"tool_calls\":{tool_calls_raw}");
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
                        let record_field = if recording_on {
                            let draft = build_record_draft(
                                model_name,
                                &subject_id,
                                &req.sample_spec,
                                &prompt_ids_for_record,
                                &sampled_items,
                                finish_reason,
                                body_str,
                                &visible,
                                reasoning.as_deref().unwrap_or(""),
                                &tool_calls_raw,
                            );
                            match append_ledger_record(&ledger, metrics, draft) {
                                Ok(rf) => rf,
                                Err(msg) => {
                                    let body = format!(
                                        "{{\"error\":{{\"message\":{},\"type\":\"server_error\",\"code\":\"ledger_append_failed\"}}}}",
                                        escape_json_str(&msg),
                                    );
                                    write_http_json(&mut stream, "500 Internal Server Error", &body);
                                    return;
                                }
                            }
                        } else {
                            String::new()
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
                        let bi = profile.is_batch_invariant();
                        let prof_sha = profile.numeric_profile_sha256();
                        let body = format!(
                            "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\"system_fingerprint\":\"{sys_fp}\",\
                             \"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{content_json}{reason_field}{tool_calls_field}}},\"finish_reason\":\"{finish_reason}\"{lp_field}}}],\
                             \"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{gen_tokens},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{cached_tokens}}}}},\
                             \"cocoon_stats\":{{\"prefill_ms\":{prefill_ms:.2},\"decode_ms\":{decode_ms:.2},\"batch_invariant\":{bi},\"numeric_profile_sha256\":{},\"horizon_forced\":{horizon_forced}}}{record_field}{tool_norm_field}}}",
                            escape_json_str(&req_id),
                            escape_json_str(model_name),
                            prompt_tokens + gen_tokens,
                            escape_json_str(&prof_sha),
                        );
                        write_http_json(&mut stream, "200 OK", &body);
                        return;
                    }
                    Ok(StreamEvent::Error(e)) => {
                        let body = format!("{{\"error\":{}}}", escape_json_str(&e));
                        write_http_json(&mut stream, "500 Internal Server Error", &body);
                        return;
                    }
                    Err(_) => {
                        write_http_json(&mut stream, "500 Internal Server Error", "{\"error\":\"scheduler closed\"}");
                        return;
                    }
                }
            }
            rea_full.push_str(&dec_rea.flush());
            vis_full.push_str(&dec_vis.flush());
            let (mut visible, reasoning) = if rea_full.is_empty() && vis_full.contains("</think>") {
                split_think_content(&vis_full)
            } else {
                let rea_opt = if rea_full.is_empty() { None } else { Some(rea_full) };
                (vis_full, rea_opt)
            };
            let (trimmed, _) = apply_stop_strings(&visible, &req.stop_strings);
            visible = trimmed;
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
            let record_field = if recording_on {
                let draft = build_record_draft(
                    model_name,
                    &subject_id,
                    &req.sample_spec,
                    &prompt_ids_for_record,
                    &sampled_items,
                    "stop",
                    body_str,
                    &visible,
                    reasoning.as_deref().unwrap_or(""),
                    "[]",
                );
                match append_ledger_record(&ledger, metrics, draft) {
                    Ok(rf) => rf,
                    Err(msg) => {
                        let body = format!(
                            "{{\"error\":{{\"message\":{},\"type\":\"server_error\",\"code\":\"ledger_append_failed\"}}}}",
                            escape_json_str(&msg),
                        );
                        write_http_json(&mut stream, "500 Internal Server Error", &body);
                        return;
                    }
                }
            } else {
                String::new()
            };
            let body = format!(
                "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\"system_fingerprint\":\"{sys_fp}\",\
                 \"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}{reason_field}}},\"finish_reason\":\"stop\"{lp_field}}}],\
                 \"usage\":{{\"prompt_tokens\":{sse_prompt_len},\"completion_tokens\":{},\"total_tokens\":{}}}{record_field}}}",
                escape_json_str(&req_id),
                escape_json_str(model_name),
                escape_json_str(&visible),
                sampled_items.len(),
                sse_prompt_len + sampled_items.len(),
            );
            write_http_json(&mut stream, "200 OK", &body);
        }
        return;
    }
    if method == "POST" && (path == "/v1/messages" || path == "/messages") {
        let mut pending_guard = PendingHttpGuard::enter(&queue);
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
            default_max_tokens,
            default_temp,
            default_mode,
            default_think_budget,
            thinking_answer_reserve,
        ) {
            Ok(r) => r,
            Err(msg) => {
                let body = anthropic::format_anthropic_error_json("invalid_request_error", msg);
                write_http_json(&mut stream, "400 Bad Request", &body);
                return;
            }
        };
        let stop_ids = build_stop_ids(tok, eos_id);
        let recording_on = ledger.is_some();
        let subject_id = header_subject
            .or_else(|| {
                json.get("metadata")
                    .and_then(|m| m.get("user_id"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
            })
            .unwrap_or_else(|| "default".to_string());
        let mut sched_spec = req.sample_spec;
        if recording_on {
            sched_spec.want_logprobs = true;
            if sched_spec.top_logprobs < 5 {
                sched_spec.top_logprobs = 5;
            }
        }
        let prompt_ids_for_record = if recording_on {
            req.prompt_ids.clone()
        } else {
            Vec::new()
        };
        let prompt_len = req.prompt_ids.len();

        let (tx, rx) = mpsc::channel();
        {
            let (lock, cvar) = &*queue;
            let mut st = lock.lock().unwrap();
            let overload_policy = OverloadPolicy::from_env();
            if overload_policy == OverloadPolicy::Reject429 {
                let hw_pct: usize = env::var("COCOON_KV_HIGH_WATER_PCT")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(90);
                let kv_tot = metrics.kv_blocks_total.load(Ordering::Relaxed);
                let kv_free = metrics.kv_blocks_free.load(Ordering::Relaxed);
                let kv_evictable = metrics.kv_blocks_evictable.load(Ordering::Relaxed);
                let kv_avail = kv_free.saturating_add(kv_evictable).min(kv_tot);
                let running = metrics.running.load(Ordering::Relaxed);
                let max_b = metrics.max_batch.load(Ordering::Relaxed);
                let queued_blks: usize = st
                    .jobs
                    .iter()
                    .map(|j| (j.prompt_ids.len() + 63) / 64 + 1)
                    .sum();
                let need_blks = (req.prompt_ids.len() + 63) / 64 + 1;
                if let Err(retry_after) = check_kv_admission(
                    kv_tot,
                    kv_avail,
                    queued_blks,
                    need_blks,
                    running,
                    st.jobs.len(),
                    max_b,
                    hw_pct,
                ) {
                    drop(st);
                    metrics.rejected_429_total.fetch_add(1, Ordering::Relaxed);
                    let hdrs = format!("Retry-After: {retry_after}\r\n");
                    let body = anthropic::format_anthropic_error_json(
                        "rate_limit_error",
                        &format!("KV block pool above high-water mark ({hw_pct}%); retry after {retry_after}s"),
                    );
                    write_http_json_with_headers(&mut stream, "429 Too Many Requests", &hdrs, &body);
                    return;
                }
            } else if st.jobs.len() >= OverloadPolicy::max_queue_depth() {
                drop(st);
                let body = anthropic::format_anthropic_error_json(
                    "overloaded_error",
                    "scheduler queue depth limit reached",
                );
                write_http_json_with_headers(&mut stream, "503 Service Unavailable", "Retry-After: 1\r\n", &body);
                return;
            }
            let enq_now = Instant::now();
            st.jobs.push_back(StreamHttpJob {
                prompt_ids: req.prompt_ids,
                prefix_snap_target: req.prefix_snap_target,
                reusable_prefix_len: req.reusable_prefix_len,
                max_new: req.max_new,
                stop_ids,
                think_budget: req.think_budget,
                sample_spec: sched_spec,
                enqueued_at: enq_now,
                tx,
                resumed: None,
            });
            st.last_enqueue_at = Some(enq_now);
            st.pending_http = st.pending_http.saturating_sub(1);
            pending_guard.disarm();
            metrics.waiting.store(st.jobs.len(), Ordering::Relaxed);
            cvar.notify_one();
        }

        let msg_id = format!(
            "msg_cocoon_{}_{}",
            unix_secs(),
            NEXT_REQ_SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let think_open_id = tok.token_to_id("<think>").unwrap_or(248068);
        let think_close_id = tok.token_to_id("</think>").unwrap_or(248069);

        if req.stream_sse {
            let hdr = sse_response_headers();
            if stream.write_all(hdr.as_bytes()).is_err() {
                return;
            }
            let Some(mut sse) = anthropic::AnthropicSseState::start(
                &mut stream,
                &msg_id,
                model_name,
                prompt_len,
                0,
            ) else {
                return;
            };
            let mut dec_vis = StreamDecoder::new();
            let mut dec_rea = StreamDecoder::new();
            let mut tool_buf = String::new();
            let mut in_tool = false;
            let mut vis_acc = String::new();
            let mut rea_full = String::new();
            let mut sampled_items: Vec<SampledToken> = Vec::new();
            let matched_stop: Option<String>;
            let mut gen_count = 0usize;
            loop {
                match rx.recv_timeout(Duration::from_secs(15)) {
                    Ok(StreamEvent::Token { sampled, is_reasoning }) => {
                        gen_count += 1;
                        let tid = sampled.token_id;
                        if recording_on {
                            sampled_items.push(sampled);
                        }
                        if is_reasoning {
                            if tid != think_open_id && tid != think_close_id {
                                let piece = dec_rea.push(tok, tid, true);
                                if recording_on && !piece.is_empty() {
                                    rea_full.push_str(&piece);
                                }
                                if !sse.emit_thinking(&mut stream, &piece) {
                                    return;
                                }
                            }
                        } else {
                            let piece = dec_vis.push_preserving_tool_tags(tok, tid, true, req.has_tools);
                            if (!req.stop_strings.is_empty() || recording_on) && !piece.is_empty() {
                                vis_acc.push_str(&piece);
                                if !req.stop_strings.is_empty() {
                                    let (_, hit) = anthropic::apply_anthropic_stop_sequences(
                                        &vis_acc,
                                        &req.stop_strings,
                                    );
                                    if let Some(seq) = hit {
                                        matched_stop = Some(seq);
                                        break;
                                    }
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
                                        if !sse.emit_text(&mut stream, &before) {
                                            return;
                                        }
                                        continue;
                                    }
                                    let keep = tail_prefix_len_for_tool_tag(&tool_buf);
                                    let emit_len = tool_buf.len() - keep;
                                    if emit_len > 0 {
                                        let out_piece = tool_buf[..emit_len].to_string();
                                        tool_buf.drain(..emit_len);
                                        if !sse.emit_text(&mut stream, &out_piece) {
                                            return;
                                        }
                                    }
                                }
                                continue;
                            }
                            if !sse.emit_text(&mut stream, &piece) {
                                return;
                            }
                        }
                    }
                    Ok(StreamEvent::Done {
                        gen_tokens,
                        finish_reason,
                        ..
                    }) => {
                        let rem_rea = dec_rea.flush();
                        if recording_on && !rem_rea.is_empty() {
                            rea_full.push_str(&rem_rea);
                        }
                        let _ = sse.emit_thinking(&mut stream, &rem_rea);
                        let rem = dec_vis.flush();
                        if recording_on && !rem.is_empty() {
                            vis_acc.push_str(&rem);
                        }
                        let mut has_calls = false;
                        let mut tool_calls_raw = "[]".to_string();
                        let mut recorded_vis = vis_acc.clone();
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
                                tool_calls_raw = format_openai_tool_calls_json(&calls);
                                recorded_vis = cleaned;
                                let _ = sse.emit_tool_calls(&mut stream, &calls);
                            }
                        } else if !rem.is_empty() {
                            let _ = sse.emit_text(&mut stream, &rem);
                        }
                        let stop_reason = anthropic::map_anthropic_stop_reason(
                            finish_reason,
                            false,
                            has_calls,
                        );
                        if recording_on {
                            let draft = build_record_draft(
                                model_name,
                                &subject_id,
                                &req.sample_spec,
                                &prompt_ids_for_record,
                                &sampled_items,
                                stop_reason,
                                body_str,
                                &recorded_vis,
                                &rea_full,
                                &tool_calls_raw,
                            );
                            if let Err(msg) = append_ledger_record(&ledger, metrics, draft) {
                                let err_ev = format!(
                                    "event: error\ndata: {}\n\n",
                                    anthropic::format_anthropic_error_json("api_error", &msg)
                                );
                                let _ = write_chunk(&mut stream, &err_ev);
                                let _ = stream.write_all(b"0\r\n\r\n");
                                let _ = stream.flush();
                                return;
                            }
                        }
                        sse.finish(&mut stream, stop_reason, None, gen_tokens);
                        return;
                    }
                    Ok(StreamEvent::Error(e)) => {
                        let err_ev = format!(
                            "event: error\ndata: {}\n\n",
                            anthropic::format_anthropic_error_json("api_error", &e)
                        );
                        let _ = write_chunk(&mut stream, &err_ev);
                        let _ = stream.write_all(b"0\r\n\r\n");
                        let _ = stream.flush();
                        return;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if !write_chunk(&mut stream, "event: ping\ndata: {\"type\":\"ping\"}\n\n") {
                            return;
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => return,
                }
            }
            rea_full.push_str(&dec_rea.flush());
            vis_acc.push_str(&dec_vis.flush());
            let (trimmed, _) =
                anthropic::apply_anthropic_stop_sequences(&vis_acc, &req.stop_strings);
            if recording_on {
                let draft = build_record_draft(
                    model_name,
                    &subject_id,
                    &req.sample_spec,
                    &prompt_ids_for_record,
                    &sampled_items,
                    "stop_sequence",
                    body_str,
                    &trimmed,
                    &rea_full,
                    "[]",
                );
                if let Err(msg) = append_ledger_record(&ledger, metrics, draft) {
                    let err_ev = format!(
                        "event: error\ndata: {}\n\n",
                        anthropic::format_anthropic_error_json("api_error", &msg)
                    );
                    let _ = write_chunk(&mut stream, &err_ev);
                    let _ = stream.write_all(b"0\r\n\r\n");
                    let _ = stream.flush();
                    return;
                }
            }
            sse.finish(
                &mut stream,
                "stop_sequence",
                matched_stop.as_deref(),
                gen_count,
            );
        } else {
            let mut sampled_items: Vec<SampledToken> = Vec::new();
            let mut dec_vis = StreamDecoder::new();
            let mut dec_rea = StreamDecoder::new();
            let mut vis_full = String::new();
            let mut rea_full = String::new();
            loop {
                match rx.recv() {
                    Ok(StreamEvent::Token { sampled, is_reasoning }) => {
                        let tid = sampled.token_id;
                        if recording_on {
                            sampled_items.push(sampled);
                        }
                        if is_reasoning {
                            if tid != think_open_id && tid != think_close_id {
                                rea_full.push_str(&dec_rea.push(tok, tid, true));
                            }
                        } else {
                            vis_full.push_str(&dec_vis.push_preserving_tool_tags(tok, tid, true, req.has_tools));
                            if !req.stop_strings.is_empty() {
                                let (_, hit) = apply_stop_strings(&vis_full, &req.stop_strings);
                                if hit {
                                    break;
                                }
                            }
                        }
                    }
                    Ok(StreamEvent::Done {
                        prompt_tokens,
                        cached_tokens,
                        gen_tokens,
                        finish_reason,
                        ..
                    }) => {
                        rea_full.push_str(&dec_rea.flush());
                        vis_full.push_str(&dec_vis.flush());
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
                        let stop_reason = anthropic::map_anthropic_stop_reason(
                            finish_reason,
                            matched_stop.is_some(),
                            !calls.is_empty(),
                        );
                        let record_field = if recording_on {
                            let tool_calls_raw = format_openai_tool_calls_json(&calls);
                            let draft = build_record_draft(
                                model_name,
                                &subject_id,
                                &req.sample_spec,
                                &prompt_ids_for_record,
                                &sampled_items,
                                stop_reason,
                                body_str,
                                &final_text,
                                reasoning.as_deref().unwrap_or(""),
                                &tool_calls_raw,
                            );
                            match append_ledger_record(&ledger, metrics, draft) {
                                Ok(rf) => rf,
                                Err(msg) => {
                                    let body = anthropic::format_anthropic_error_json("api_error", &msg);
                                    write_http_json(&mut stream, "500 Internal Server Error", &body);
                                    return;
                                }
                            }
                        } else {
                            String::new()
                        };
                        let extra_fields = format!("{record_field}{tool_norm_field}");
                        let body = anthropic::format_anthropic_message_json(
                            &msg_id,
                            model_name,
                            reasoning.as_deref(),
                            &final_text,
                            &calls,
                            stop_reason,
                            matched_stop.as_deref(),
                            prompt_tokens,
                            gen_tokens,
                            cached_tokens,
                            &extra_fields,
                        );
                        write_http_json(&mut stream, "200 OK", &body);
                        return;
                    }
                    Ok(StreamEvent::Error(e)) => {
                        let body = anthropic::format_anthropic_error_json("api_error", &e);
                        write_http_json(&mut stream, "500 Internal Server Error", &body);
                        return;
                    }
                    Err(_) => {
                        let body = anthropic::format_anthropic_error_json("api_error", "scheduler closed");
                        write_http_json(&mut stream, "500 Internal Server Error", &body);
                        return;
                    }
                }
            }
            rea_full.push_str(&dec_rea.flush());
            vis_full.push_str(&dec_vis.flush());
            let (mut visible, reasoning) = if rea_full.is_empty() && vis_full.contains("</think>") {
                split_think_content(&vis_full)
            } else {
                let rea_opt = if rea_full.is_empty() { None } else { Some(rea_full) };
                (vis_full, rea_opt)
            };
            let (trimmed, matched_stop) =
                anthropic::apply_anthropic_stop_sequences(&visible, &req.stop_strings);
            visible = trimmed;
            let record_field = if recording_on {
                let draft = build_record_draft(
                    model_name,
                    &subject_id,
                    &req.sample_spec,
                    &prompt_ids_for_record,
                    &sampled_items,
                    "stop_sequence",
                    body_str,
                    &visible,
                    reasoning.as_deref().unwrap_or(""),
                    "[]",
                );
                match append_ledger_record(&ledger, metrics, draft) {
                    Ok(rf) => rf,
                    Err(msg) => {
                        let body = anthropic::format_anthropic_error_json("api_error", &msg);
                        write_http_json(&mut stream, "500 Internal Server Error", &body);
                        return;
                    }
                }
            } else {
                String::new()
            };
            let body = anthropic::format_anthropic_message_json(
                &msg_id,
                model_name,
                reasoning.as_deref(),
                &visible,
                &[],
                "stop_sequence",
                matched_stop.as_deref(),
                prompt_len,
                sampled_items.len(),
                0,
                &record_field,
            );
            write_http_json(&mut stream, "200 OK", &body);
        }
        return;
    }
    write_http_json(&mut stream, "404 Not Found", "{\"error\":\"not found\"}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use cocoon_format::profile::NumericProfile;
    use std::collections::BTreeMap;

    fn make_profile(profile_name: &str, runtime_m_branching: bool, seg: &str, mtp: u32) -> NumericProfile {
        let mut ptx = BTreeMap::new();
        ptx.insert("ptx_qwen4".into(), "aaaa1111".into());
        NumericProfile {
            profile_name: profile_name.into(),
            architecture: "qwen4".into(),
            kernel_family_dense: "hopper_wgmma_fp8_sk".into(),
            kernel_family_moe: "hopper_wgmma_moe_128".into(),
            kernel_family_attn: "paged_gqa_splitk_v2".into(),
            kernel_family_gdn: "wy64".into(),
            kernel_selection: if runtime_m_branching { "m_threshold" } else { "phase" }.into(),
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
            prefill_segmentation: seg.into(),
            runtime_m_branching,
            mtp_depth: mtp,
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
    fn enterprise_metrics_and_health_derive_profile_invariance() {
        let metrics = ServerMetrics::new(64);
        let attested = make_profile("attested", false, "canonical_64", 0);
        let fast = make_profile("fast", true, "packed_srpt", 1);

        let prom_att = metrics.format_prometheus("sparkle-2.0", 59.5, &attested);
        assert!(prom_att.contains("cocoon_batch_invariant 1\n"));
        assert!(prom_att.contains("cocoon_manifest_verified 0\n"));
        assert!(prom_att.contains("profile=\"attested\""));
        assert!(prom_att.contains("driver=\"580.178.04\""));

        let prom_fast = metrics.format_prometheus("sparkle-2.0", 59.5, &fast);
        assert!(prom_fast.contains("cocoon_batch_invariant 0\n"));
        assert!(prom_fast.contains("profile=\"fast\""));

        let health_att = parse_json(&attested.health_json("sparkle-2.0", 64, 59.5)).unwrap();
        assert_eq!(health_att.get("batch_invariant").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(
            health_att.get("numeric_profile_sha256").and_then(|v| v.as_str()),
            Some(attested.numeric_profile_sha256().as_str())
        );

        let health_fast = parse_json(&fast.health_json("sparkle-2.0", 64, 59.5)).unwrap();
        assert_eq!(health_fast.get("batch_invariant").and_then(|v| v.as_bool()), Some(false));
        assert_ne!(
            attested.numeric_profile_sha256(),
            fast.numeric_profile_sha256()
        );
    }

    #[test]
    fn s7_age_weighted_srpt_prevents_long_prompt_starvation() {
        // Fresh short prompt (512 tok) beats fresh long prompt (16384 tok)
        assert!(rank_pending_prefill_slot(512, 0) < rank_pending_prefill_slot(16384, 0));
        // After 8 skipped waves, even a 131072-token prompt is promoted to priority 0
        assert_eq!(rank_pending_prefill_slot(131072, 8), 0);
        assert!(rank_pending_prefill_slot(131072, 8) < rank_pending_prefill_slot(512, 0));
        // Gradual aging reduces effective length by 2048 per wave
        assert_eq!(rank_pending_prefill_slot(5000, 2), 904);
        // In-progress slot (prefill_idx > 0) must not be preempted by an unstarted slot
        // that reached waves_waited >= 8 (fixes 29x39K cold mid-prefill preemption).
        let in_prog = pending_prefill_sort_key(16384, 22616, 0, 5);
        let unstarted_aged = pending_prefill_sort_key(0, 39000, 12, 1);
        assert!(in_prog < unstarted_aged);
        // Among unstarted slots, aged slot still beats fresh short slot.
        let fresh_short = pending_prefill_sort_key(0, 512, 0, 0);
        assert!(unstarted_aged < fresh_short);
    }

    #[test]
    fn s7_kv_admission_returns_429_with_retry_after_above_high_water() {
        // Idle server always admits a valid request
        assert_eq!(check_kv_admission(1000, 1000, 0, 950, 0, 0, 64, 90), Ok(()));
        // Normal load below 90% high-water admits cleanly (e.g. 64x2K = 2048/4096 blocks)
        assert_eq!(check_kv_admission(4096, 2500, 500, 33, 32, 16, 64, 90), Ok(()));
        // Projected blocks exceeding 90% of 1000 (= 900) rejects with Retry-After >= 1s
        let rej = check_kv_admission(1000, 150, 40, 33, 16, 4, 64, 90);
        assert!(matches!(rej, Err(secs) if (1..=30).contains(&secs)));
        // Queued overload pushes Retry-After higher when waiting > max_batch
        let rej2 = check_kv_admission(1000, 50, 100, 33, 64, 192, 64, 90);
        assert_eq!(rej2, Err(4));
        // Evictable prefix-cache blocks count as available capacity (prevents bogus 429 on cold 32K waves)
        let kv_tot = 20_736usize;
        let kv_free_raw = 200usize;
        let kv_evictable = 16_400usize;
        let kv_avail = kv_free_raw.saturating_add(kv_evictable).min(kv_tot);
        assert_eq!(check_kv_admission(kv_tot, kv_avail, 512, 513, 8, 1, 32, 90), Ok(()));
    }

    #[test]
    fn s7_prefix_history_skips_cold_burst_and_detects_shared_prefix() {
        let mut hist = PrefixHistory::new(16);
        // 1. Cold unique burst: 4 distinct 200-token prompts share 0 prefix blocks
        for i in 0u32..4 {
            let toks: Vec<u32> = (0..200).map(|k| i * 1000 + k).collect();
            let h = PrefixHistory::block_hashes(&toks);
            assert_eq!(hist.longest_shared_with(&h, &[]), 0);
            hist.record(h);
        }
        // 2. Concurrent shared 512-token system prompt discovered immediately via queued peers
        let sys: Vec<u32> = (10_000..10_512).collect();
        let mut s0 = sys.clone();
        s0.extend(0..150);
        let mut s1 = sys.clone();
        s1.extend(500..650);
        let h0 = PrefixHistory::block_hashes(&s0);
        let h1 = PrefixHistory::block_hashes(&s1);
        assert_eq!(hist.longest_shared_with(&h0, &[h1.clone()]), 512);
        hist.record(h0);
        // 3. Follow-up turn extending s0 detects the full 640-token aligned prior turn
        let mut s0_t2 = s0.clone();
        s0_t2.extend(900..990);
        let h0_t2 = PrefixHistory::block_hashes(&s0_t2);
        assert_eq!(hist.longest_shared_with(&h0_t2, &[]), 640);
        hist.clear();
        assert_eq!(hist.longest_shared_with(&h0_t2, &[]), 0);
    }

    #[test]
    fn w03_auto_prefix_snapshot_rules() {
        // Short 2K cold burst (< 4096): no auto-snapshot (avoids wave splitting on 64x2K)
        assert_eq!(resolve_prefix_snap_target(2030, 0, 0, 4096), 0);
        // Shared prefix still wins even for short prompts
        assert_eq!(resolve_prefix_snap_target(2030, 0, 512, 4096), 512);
        // Long 39K unique Turn 1 prompt: auto-snapshots at canonical 64-token boundary
        assert_eq!(resolve_prefix_snap_target(38607, 0, 0, 4096), 38592);
        // Warm Turn 2 (+103 tokens): delta < 512 so no split
        assert_eq!(resolve_prefix_snap_target(38695, 38592, 38592, 4096), 0);
        // Later multi-turn (+600 tokens accumulated): re-snapshots at new 64-token boundary
        assert_eq!(resolve_prefix_snap_target(39200, 38592, 38592, 4096), 39168);
        // Explicitly disabled (auto_snap_min = 0)
        assert_eq!(resolve_prefix_snap_target(38607, 0, 0, 0), 0);

        // Zero-split inline prefix snapshot selection:
        // 8K solo request (8142 tokens, snap at 8128): inline snapshot fires!
        assert!(should_inline_prefix_snap(true, true, 1, 8192, 0, 8142, 8142, 8128));
        // 32K final wave (24576..32546 = 7970 tokens, snap at 32512): inline fires even with peers (rem budget 222 < 512)
        assert!(should_inline_prefix_snap(true, true, 4, 8192, 24576, 7970, 32546, 32512));
        // Multi-slot wave where peer slots can still co-pack (>= 512 budget left): keep split-packing
        assert!(!should_inline_prefix_snap(true, true, 4, 8192, 32768, 5839, 38607, 38592));
        // Already aligned to 64 (snap == prompt_len): normal snap_after path
        assert!(!should_inline_prefix_snap(true, true, 1, 8192, 0, 8192, 8192, 8192));
        // Unsupported backend/non-Hopper: fall back to split
        assert!(!should_inline_prefix_snap(false, true, 1, 8192, 0, 8142, 8142, 8128));
    }

    #[test]
    fn a8_b4_server_metrics_prometheus_fields() {
        let m = ServerMetrics::new(24);
        m.decode_only_steps_total.fetch_add(100, Ordering::Relaxed);
        m.batch_slots_sum_total.fetch_add(1850, Ordering::Relaxed);
        m.queue_time_us_total.fetch_add(12_345, Ordering::Relaxed);
        m.prefill_time_us_total.fetch_add(450_000, Ordering::Relaxed);
        m.decode_time_us_total.fetch_add(1_550_000, Ordering::Relaxed);
        let prof = make_profile("attested", false, "canonical_64", 0);
        let prom = m.format_prometheus("qwen38-test", 42.5, &prof);
        assert!(prom.contains("cocoon_decode_only_steps_total 100\n"));
        assert!(prom.contains("cocoon_batch_slots_sum_total 1850\n"));
        assert!(prom.contains("cocoon_queue_time_us_total 12345\n"));
        assert!(prom.contains("cocoon_prefill_time_us_total 450000\n"));
        assert!(prom.contains("cocoon_decode_time_us_total 1550000\n"));
        assert!(prom.contains("cocoon_prefill_while_emitting_us_total 0\n"));
        assert!(prom.contains("cocoon_cohort_flushes_total 0\n"));
        assert!(prom.contains("cocoon_preemptions_total 0\n"));
        assert!(prom.contains("cocoon_kv_blocks_reclaimable 0\n"));
        assert!(prom.contains("cocoon_batch_size_decode_us_total{b=\"8\"} 0\n"));
    }

    #[test]
    fn admission_gate_coalesces_staggered_b8_without_delaying_lone_request() {
        let t0 = Instant::now();
        let quiet = Duration::from_micros(500);
        let cap = Duration::from_millis(4);

        // 1. Lone request (pending_http == 0) waits <= 0.5 ms (never hits 4 ms cap)
        assert_eq!(
            idle_admission_wait_remaining(t0, t0, t0, 1, 0, 8, quiet, cap),
            Some(quiet)
        );
        assert_eq!(
            idle_admission_wait_remaining(t0 + quiet, t0, t0, 1, 0, 8, quiet, cap),
            None
        );

        // 2. Active sibling parse threads (pending_http > 0) hold until cap or max_batch
        assert!(idle_admission_wait_remaining(t0 + Duration::from_millis(1), t0, t0, 3, 5, 8, quiet, cap).is_some());
        assert_eq!(
            idle_admission_wait_remaining(t0 + Duration::from_millis(1), t0, t0, 8, 0, 8, quiet, cap),
            None
        );
        assert_eq!(
            idle_admission_wait_remaining(t0 + cap, t0, t0, 4, 4, 8, quiet, cap),
            None
        );

        // 3. Startup cohort policy: 2..=8 short prompts enabled; lone / >512 / >8 disabled
        assert!(should_enable_startup_cohort(true, &[80, 96, 110, 120, 90, 85, 100, 105], false, 512));
        assert!(!should_enable_startup_cohort(true, &[80], false, 512)); // B=1 immediate
        assert!(!should_enable_startup_cohort(true, &[2048, 2048], false, 512)); // long prompts immediate
        assert!(!should_enable_startup_cohort(true, &[80, 90], true, 512)); // queued long prompt disables
        assert!(!should_enable_startup_cohort(false, &[80, 90], false, 512)); // non-idle immediate
        assert!(!should_enable_startup_cohort(true, &[80; 16], false, 512)); // >8 burst immediate

        // 4. Multi-threaded mock-latency test: 8 threads enter before 2 ms stagger -> 1 cohort of 8!
        let q: Arc<(Mutex<SchedulerQueue>, Condvar)> = Arc::new((
            Mutex::new(SchedulerQueue {
                jobs: VecDeque::new(),
                reset_prefix_reqs: Vec::new(),
                pending_http: 0,
                last_enqueue_at: None,
            }),
            Condvar::new(),
        ));
        let start_bar = Arc::new(std::sync::Barrier::new(8));
        let mut handles = Vec::new();
        for i in 0..8usize {
            let qc = Arc::clone(&q);
            let bar = Arc::clone(&start_bar);
            handles.push(std::thread::spawn(move || {
                // All 8 enter POST concurrently, then take staggered 0..2.1 ms to parse & tokenize!
                let mut g = PendingHttpGuard::enter(&qc);
                bar.wait();
                std::thread::sleep(Duration::from_micros((i as u64) * 300));
                let (tx, _rx) = mpsc::channel();
                let now = Instant::now();
                let (lock, cvar) = &*qc;
                let mut st = lock.lock().unwrap();
                st.jobs.push_back(StreamHttpJob {
                    prompt_ids: vec![1u32; 96],
                    prefix_snap_target: 0,
                    reusable_prefix_len: 64,
                    max_new: 16,
                    stop_ids: Vec::new(),
                    think_budget: None,
                    sample_spec: SampleSpec::default(),
                    enqueued_at: now,
                    tx,
                    resumed: None,
                });
                st.last_enqueue_at = Some(now);
                st.pending_http = st.pending_http.saturating_sub(1);
                g.disarm();
                cvar.notify_one();
            }));
        }
        let admitted = {
            let (lock, cvar) = &*q;
            let mut st = lock.lock().unwrap();
            while st.jobs.is_empty() {
                st = cvar.wait(st).unwrap();
            }
            let first_enq = st.jobs.front().unwrap().enqueued_at;
            let gather_cap = Duration::from_millis(20);
            loop {
                let now = Instant::now();
                let last_enq = st.last_enqueue_at.unwrap_or(first_enq);
                let Some(rem) = idle_admission_wait_remaining(
                    now,
                    first_enq,
                    last_enq,
                    st.jobs.len(),
                    st.pending_http,
                    8,
                    Duration::from_micros(500),
                    gather_cap,
                ) else {
                    break;
                };
                let (nst, _) = cvar.wait_timeout(st, rem).unwrap();
                st = nst;
            }
            st.jobs.len()
        };
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(admitted, 8, "all 8 staggered HTTP threads must coalesce into 1 prefill wave");
        assert_eq!(q.0.lock().unwrap().pending_http, 0);

        // 5. RAII Drop on early parse error decrements pending_http cleanly
        {
            let _g = PendingHttpGuard::enter(&q);
            assert_eq!(q.0.lock().unwrap().pending_http, 1);
        }
        assert_eq!(q.0.lock().unwrap().pending_http, 0);
    }

    #[test]
    fn spec_stats_requires_auth_and_shred_rejects_oversized_before_reading_body() {
        use std::io::Read;
        use cocoon_format::crypto::{new_ulid, sha256_hex};
        use cocoon_format::record::EngineFingerprint;

        let dir = std::env::temp_dir().join(format!("cocoon_ent_http_{}", new_ulid("")));
        let fp = EngineFingerprint {
            model_sha256: sha256_hex(b"m"),
            model_hash_scope: "test".into(),
            binary_sha256: sha256_hex(b"b"),
            engine_build_id: cocoon_format::profile::ENGINE_BUILD_ID.to_string(),
            git_dirty: false,
            numeric_profile_sha256: sha256_hex(b"p"),
            engine_version: "0.9.0".into(),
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
            driver: "580".into(),
            cuda: "cuda-13.0-sm_90".into(),
            batch_invariant: true,
            manifest_verified: false,
            manifest_sha256: String::new(),
            horizon_budget: -1,
        };
        let ledger = Arc::new(Mutex::new(RecordLedger::open(&dir, fp).unwrap()));
        let prof = make_profile("attested", false, "canonical_64", 0);
        let tok = BpeTokenizer::from_json_str(
            r#"{"model":{"vocab":{"a":0},"merges":[]},"added_tokens":[]}"#,
        )
        .unwrap();
        let metrics = ServerMetrics::new(4);
        let spec_stats = Arc::new(Mutex::new(r#"{"drafter":"none","steps_total":7}"#.to_string()));
        let sec = HttpSecurityConfig {
            api_key: Some("api-secret".into()),
            admin_key: Some("admin-secret".into()),
            cors_origin: None,
        };
        let q: Arc<(Mutex<SchedulerQueue>, Condvar)> = Arc::new((
            Mutex::new(SchedulerQueue {
                jobs: VecDeque::new(),
                reset_prefix_reqs: Vec::new(),
                pending_http: 0,
                last_enqueue_at: None,
            }),
            Condvar::new(),
        ));

        let send_req = |req_bytes: &[u8]| -> String {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let payload = req_bytes.to_vec();
            let th = std::thread::spawn(move || {
                let mut cli = TcpStream::connect(addr).unwrap();
                let _ = cli.set_read_timeout(Some(Duration::from_secs(2)));
                let _ = cli.write_all(&payload);
                let _ = cli.flush();
                let mut out = String::new();
                let _ = cli.read_to_string(&mut out);
                out
            });
            let (conn, _) = listener.accept().unwrap();
            handle_continuous_http_conn(
                conn,
                Arc::clone(&q),
                &tok,
                "m",
                &metrics,
                &spec_stats,
                &prof,
                "cocoon-test",
                Some(Arc::clone(&ledger)),
                &sec,
                1.0,
                1,
                "single_gpu",
                0,
                16,
                0.0,
                DecodeMode::ExactK1,
                None,
                0,
            );
            th.join().unwrap()
        };

        // 1. GET /v1/spec_stats without auth -> 401 Unauthorized
        let r_unauth = send_req(b"GET /v1/spec_stats HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(r_unauth.starts_with("HTTP/1.1 401"), "got: {r_unauth}");

        // 2. GET /v1/spec_stats?verbose=1 with valid auth -> 200 OK
        let r_auth = send_req(
            b"GET /v1/spec_stats?verbose=1 HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer api-secret\r\n\r\n",
        );
        assert!(r_auth.starts_with("HTTP/1.1 200"), "got: {r_auth}");
        assert!(r_auth.contains("steps_total"));

        // 3. POST /v1/records/shred with Content-Length > 64 KiB and NO body bytes sent -> immediate 413
        let r_shred_big = send_req(
            b"POST /v1/records/shred HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer admin-secret\r\nContent-Length: 100000\r\n\r\n",
        );
        assert!(r_shred_big.starts_with("HTTP/1.1 413"), "got: {r_shred_big}");

        // 4. Ledger append failure counter exposed in Prometheus and incremented on error
        let bad_dir = dir.join("removed");
        let bad_fp = EngineFingerprint {
            model_sha256: sha256_hex(b"m"),
            model_hash_scope: "test".into(),
            binary_sha256: sha256_hex(b"b"),
            engine_build_id: cocoon_format::profile::ENGINE_BUILD_ID.to_string(),
            git_dirty: false,
            numeric_profile_sha256: sha256_hex(b"p"),
            engine_version: "0.9.0".into(),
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
            driver: "580".into(),
            cuda: "cuda-13.0-sm_90".into(),
            batch_invariant: true,
            manifest_verified: false,
            manifest_sha256: String::new(),
            horizon_budget: -1,
        };
        let bad_led = RecordLedger::open(&bad_dir, bad_fp).unwrap();
        let bad_led_path = bad_led.ledger_path().to_path_buf();
        let bad_led_arc = Some(Arc::new(Mutex::new(bad_led)));
        let _ = std::fs::remove_dir_all(&bad_dir);
        let _ = std::fs::write(&bad_dir, b"not-a-dir");
        let _ = bad_led_path;
        let draft = build_record_draft(
            "m",
            "alice@example.eu",
            &SampleSpec::default(),
            &[1, 2],
            &[],
            "stop",
            "{}",
            "hi",
            "",
            "[]",
        );
        let res = append_ledger_record(&bad_led_arc, &metrics, draft);
        assert!(res.is_err(), "expected ledger append failure when dir replaced by file");
        assert_eq!(metrics.ledger_append_failures_total.load(Ordering::Relaxed), 1);
        let prom = metrics.format_prometheus("m", 1.0, &prof);
        assert!(prom.contains("cocoon_ledger_append_failures_total 1"), "got: {prom}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}

}
