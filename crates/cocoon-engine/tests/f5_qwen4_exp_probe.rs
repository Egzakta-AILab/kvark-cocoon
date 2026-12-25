//! Work Order #3 Amendment 7 Section F5 read-only probe:
//! Tests whether `Qwen4ExpBlockEngine::load` can load `Qwen4-35B-A3B` (FP8 or NVFP4),
//! and if it can, compares raw next-token F32 logits against `Qwen4Engine` monolith on
//! 200 prompts from the frozen F2 set (report only; no tuning).

use cocoon_engine::blocks::qwen4_exp::{Qwen4ExpBlockEngine, Qwen4ExpConfig};
use cocoon_engine::qwen4::Qwen4Engine;
use cocoon_format::json::parse_json;
use cocoon_nv::CocoonNvBackend;
use std::path::Path;

fn cosine_and_kl(a: &[f32], b: &[f32]) -> (f64, f64, f32, usize, usize, bool, bool) {
    let n = a.len().min(b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_abs = 0.0f32;
    let mut max_a = f32::NEG_INFINITY;
    let mut max_b = f32::NEG_INFINITY;
    let mut arg_a = 0usize;
    let mut arg_b = 0usize;
    for i in 0..n {
        let va = a[i];
        let vb = b[i];
        dot += (va as f64) * (vb as f64);
        na += (va as f64) * (va as f64);
        nb += (vb as f64) * (vb as f64);
        let d = (va - vb).abs();
        if d > max_abs {
            max_abs = d;
        }
        if va > max_a {
            max_a = va;
            arg_a = i;
        }
        if vb > max_b {
            max_b = vb;
            arg_b = i;
        }
    }
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
    // KL(p_monolith || p_block) where b = monolith reference, a = block engine
    let mut sum_ea = 0.0f64;
    let mut sum_eb = 0.0f64;
    for i in 0..n {
        sum_ea += ((a[i] - max_a) as f64).exp();
        sum_eb += ((b[i] - max_b) as f64).exp();
    }
    let lse_a = (max_a as f64) + sum_ea.ln();
    let lse_b = (max_b as f64) + sum_eb.ln();
    let mut kl = 0.0f64;
    for i in 0..n {
        let log_pb = (b[i] as f64) - lse_b;
        let pb = log_pb.exp();
        if pb > 1e-12 {
            let log_pa = (a[i] as f64) - lse_a;
            kl += pb * (log_pb - log_pa);
        }
    }
    let mut top5_b = [0usize; 5];
    let mut top5_v = [f32::NEG_INFINITY; 5];
    for i in 0..n {
        let v = b[i];
        if v > top5_v[4] {
            top5_v[4] = v;
            top5_b[4] = i;
            let mut k = 4;
            while k > 0 && top5_v[k] > top5_v[k - 1] {
                top5_v.swap(k, k - 1);
                top5_b.swap(k, k - 1);
                k -= 1;
            }
        }
    }
    let top5_hit = top5_b.contains(&arg_a);
    let exact_0ulp = a[..n].iter().zip(&b[..n]).all(|(x, y)| x.to_bits() == y.to_bits());
    (cos, kl.max(0.0), max_abs, arg_a, arg_b, top5_hit, exact_0ulp)
}

#[test]
#[ignore]
fn test_f5_qwen4_exp_block_vs_monolith_200_f2() {
    let model_dir_s = std::env::var("COCOON_F5_MODEL_DIR").expect("set COCOON_F5_MODEL_DIR");
    let tok_jsonl = std::env::var("COCOON_F5_TOKENS_JSONL").expect("set COCOON_F5_TOKENS_JSONL");
    let out_json = std::env::var("COCOON_F5_OUT").unwrap_or_else(|_| "/tmp/f5_probe_out.json".into());
    let model_dir = Path::new(&model_dir_s);

    let auto_detect = Qwen4ExpConfig::is_qwen4_exp_next_dir(model_dir);
    println!("[F5] model_dir={model_dir_s} is_qwen4_exp_next_dir={auto_detect}");

    let mut prompts: Vec<(String, Vec<u32>)> = Vec::new();
    for line in std::fs::read_to_string(&tok_jsonl).expect("read tok jsonl").lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        let v = parse_json(l).expect("parse json line");
        let id = v.get("id").and_then(|x| x.as_str()).unwrap_or("p").to_string();
        let ids: Vec<u32> = v
            .get("token_ids")
            .and_then(|x| x.as_arr())
            .expect("token_ids arr")
            .iter()
            .map(|x| x.as_u64().expect("u64 tok") as u32)
            .collect();
        prompts.push((id, ids));
    }
    let n_p = prompts.len().min(200);
    println!("[F5] Loaded {n_p} tokenized F2 prompts");

    let nv1 = CocoonNvBackend::init(0).expect("CUDA init 1");
    let block_res = Qwen4ExpBlockEngine::load(nv1, model_dir, 2048);
    let mut block_engine = match block_res {
        Ok(e) => {
            println!("[F5] Qwen4ExpBlockEngine::load SUCCEEDED (vram={:.2} GiB)", e.vram_allocated_bytes as f64 / 1e9);
            e
        }
        Err(e) => {
            let msg = format!("{e}");
            println!("[F5] Qwen4ExpBlockEngine::load FAILED: {msg}");
            let doc = format!(
                "{{\"model_dir\":\"{}\",\"auto_detect\":{},\"block_engine_loaded\":false,\"load_error\":{:?}}}\n",
                model_dir_s, auto_detect, msg
            );
            std::fs::write(&out_json, doc).expect("write out");
            return;
        }
    };

    let mut block_logits: Vec<Vec<f32>> = Vec::with_capacity(n_p);
    for (idx, (_, ids)) in prompts[..n_p].iter().enumerate() {
        block_engine.reset_state().expect("block reset");
        let lg = block_engine.eval_next_token_logits(ids).expect("block eval");
        block_logits.push(lg);
        if (idx + 1) % 50 == 0 {
            println!("[F5] Block engine evaluated {}/{}", idx + 1, n_p);
        }
    }
    drop(block_engine);

    let nv2 = CocoonNvBackend::init(0).expect("CUDA init 2");
    let mut mono = Qwen4Engine::load(nv2, model_dir, 2048).expect("Qwen4Engine::load");
    let mut top1_hits = 0usize;
    let mut top5_hits = 0usize;
    let mut exact_hits = 0usize;
    let mut sum_cos = 0.0f64;
    let mut min_cos = 1.0f64;
    let mut sum_kl = 0.0f64;
    let mut max_kl = 0.0f64;
    let mut worst_abs = 0.0f32;
    let mut per_item_lines: Vec<String> = Vec::with_capacity(n_p);

    for (idx, (pid, ids)) in prompts[..n_p].iter().enumerate() {
        mono.reset_state().expect("mono reset");
        let ml = mono.eval_next_token_logits(ids).expect("mono eval");
        let (cos, kl, max_abs, arg_blk, arg_mono, top5_ok, ex0) = cosine_and_kl(&block_logits[idx], &ml);
        let t1 = arg_blk == arg_mono;
        if t1 { top1_hits += 1; }
        if top5_ok { top5_hits += 1; }
        if ex0 { exact_hits += 1; }
        sum_cos += cos;
        if cos < min_cos { min_cos = cos; }
        sum_kl += kl;
        if kl > max_kl { max_kl = kl; }
        if max_abs > worst_abs { worst_abs = max_abs; }
        per_item_lines.push(format!(
            "{{\"id\":{:?},\"n_tokens\":{},\"arg_block\":{},\"arg_monolith\":{},\"top1_match\":{},\"top5_match\":{},\"exact_0ulp\":{},\"cosine\":{:.8},\"kl_mono_to_block\":{:.8},\"max_abs_diff\":{:.6}}}",
            pid, ids.len(), arg_blk, arg_mono, t1, top5_ok, ex0, cos, kl, max_abs
        ));
        if (idx + 1) % 50 == 0 {
            println!("[F5] Monolith compared {}/{} (top1={}/{}, mean_cos={:.6}, mean_kl={:.6})",
                idx + 1, n_p, top1_hits, idx + 1, sum_cos / ((idx + 1) as f64), sum_kl / ((idx + 1) as f64));
        }
    }
    let nf = n_p as f64;
    let doc = format!(
        "{{\n  \"model_dir\": {:?},\n  \"auto_detect_is_qwen4_exp_next_dir\": {},\n  \"block_engine_loaded\": true,\n  \"n_prompts\": {},\n  \"top1_match_count\": {},\n  \"top1_match_pct\": {:.3},\n  \"top5_match_count\": {},\n  \"top5_match_pct\": {:.3},\n  \"exact_0ulp_count\": {},\n  \"mean_cosine\": {:.8},\n  \"min_cosine\": {:.8},\n  \"mean_kl_monolith_to_block\": {:.8},\n  \"max_kl_monolith_to_block\": {:.8},\n  \"max_abs_logit_diff\": {:.6},\n  \"per_item\": [\n    {}\n  ]\n}}\n",
        model_dir_s,
        auto_detect,
        n_p,
        top1_hits,
        100.0 * (top1_hits as f64) / nf,
        top5_hits,
        100.0 * (top5_hits as f64) / nf,
        exact_hits,
        sum_cos / nf,
        min_cos,
        sum_kl / nf,
        max_kl,
        worst_abs,
        per_item_lines.join(",\n    ")
    );
    std::fs::write(&out_json, doc).expect("write f5 out");
    println!(
        "[F5 DONE] n={} top1={}/{} ({:.2}%) top5={}/{} ({:.2}%) 0ulp={} mean_cos={:.6} min_cos={:.6} mean_kl={:.6} max_abs={:.4} -> {}",
        n_p, top1_hits, n_p, 100.0 * (top1_hits as f64) / nf, top5_hits, n_p, 100.0 * (top5_hits as f64) / nf,
        exact_hits, sum_cos / nf, min_cos, sum_kl / nf, worst_abs, out_json
    );
}
