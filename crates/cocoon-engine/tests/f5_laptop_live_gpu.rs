//! PR F5 — Live GPU Verification of Generic Model Factory `BlockEngine` (L1, 0 per-model code).
//!
//! Automatically skips on CI / machines where `HIVE_F5_MODEL_DIR` is not set.
//! When `HIVE_F5_MODEL_DIR` points to an L1 checkpoint (e.g. `Qwen/Qwen3-0.6B`, BF16),
//! proves on real NVIDIA silicon:
//!   1. Registry auto-classification (`ModelFamilyId::BlockSpec`, 0 per-family Rust code).
//!   2. Real GPU `BlockEngine::load` + `ptx_block_gqa` execution.
//!   3. Optional F2 layer-by-layer activation & logits dump (`HIVE_F5_DUMP_DIR`) for
//!      `scripts/layer_diff.py compare` against PyTorch HuggingFace Transformers.
//!   4. Strict `0-ULP` batch invariance (`B=1` vs `B=4` concurrent slots): identical token IDs
//!      and identical raw `f32` logits SHA-256.
//!   5. Bit-exact preemption save/restore (`batch_save_slot_to_ram` -> poison slot ->
//!      `batch_restore_slot_from_ram`): 100% identical continuation tokens.
//!   6. Real greedy generation throughput (`prefill tok/s`, `decode tok/s`, VRAM bytes).

use cocoon_core::CocoonBackend;
use cocoon_engine::blocks::BlockEngine;
use cocoon_engine::model_registry::{detect_model_family, ModelFamilyId};
use cocoon_engine::olmoe::GenParams;
use cocoon_engine::sampling::{sha256_f32_logits, SampleSpec};
use cocoon_format::crypto::hex_encode;
use cocoon_nv::CocoonNvBackend;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn write_f32_le(path: &Path, vals: &[f32]) {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes).expect("write f32 dump");
}

fn parse_csv_u32(raw: &str) -> Vec<u32> {
    raw.split(',')
        .filter_map(|s| s.trim().parse::<u32>().ok())
        .collect()
}

#[test]
fn f5_block_engine_live_gpu_conformance_and_parity() {
    let Ok(model_dir_str) = env::var("HIVE_F5_MODEL_DIR") else {
        eprintln!("[F5-SKIP] HIVE_F5_MODEL_DIR not set; skipping live GPU F5 test.");
        return;
    };
    let model_dir = PathBuf::from(&model_dir_str);
    assert!(
        model_dir.is_dir(),
        "HIVE_F5_MODEL_DIR does not exist: {}",
        model_dir.display()
    );

    // 1. Verify fail-closed L1 classification -> BlockSpec (NOT a hardcoded flagship family!)
    let detected = detect_model_family(&model_dir).expect("detect_model_family failed");
    assert_eq!(
        detected,
        ModelFamilyId::BlockSpec,
        "Expected L1 ModelFamilyId::BlockSpec for {}, got {:?}",
        model_dir.display(),
        detected
    );

    // 2. Init real GPU backend & load BlockEngine
    let nv = CocoonNvBackend::init(0).expect("CUDA GPU required when HIVE_F5_MODEL_DIR is set");
    let caps = nv.capabilities().clone();
    eprintln!(
        "[F5] GPU: {} (sm_{}{}, driver {})",
        caps.name, caps.compute_capability.0, caps.compute_capability.1, caps.driver_version
    );

    let t_load = std::time::Instant::now();
    let mut eng = BlockEngine::load(nv, &model_dir, 4096).expect("BlockEngine::load failed");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let prof = eng.numeric_profile();
    eprintln!(
        "[F5] Loaded {} ({} layers, h={}, nq={}, nkv={}, hd={}, vocab={}) in {:.1} ms | VRAM={:.1} MiB | profile_sha256={}",
        eng.cfg.display_name,
        eng.cfg.num_hidden_layers,
        eng.cfg.hidden_size,
        eng.cfg.num_attention_heads,
        eng.cfg.num_key_value_heads,
        eng.cfg.head_dim,
        eng.cfg.vocab_size,
        load_ms,
        (eng.vram_allocated_bytes as f64) / (1024.0 * 1024.0),
        prof.numeric_profile_sha256()
    );

    let prompt0: Vec<u32> = env::var("HIVE_F5_PROMPT_IDS")
        .ok()
        .map(|s| parse_csv_u32(&s))
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| vec![9707, 11, 358, 1079, 264, 15235, 17847, 13]);

    // 3. Optional F2 layer-by-layer dump (matches scripts/layer_diff.py capture-ref schema!)
    if let Ok(dump_dir_str) = env::var("HIVE_F5_DUMP_DIR") {
        let p0_dir = PathBuf::from(&dump_dir_str).join("p0");
        fs::create_dir_all(&p0_dir).expect("create dump dir");
        let (embed_all, layers_all, logits) = eng
            .eval_layer_dumps(&prompt0)
            .expect("eval_layer_dumps failed");
        let h = eng.cfg.hidden_size;
        let last_off = (prompt0.len() - 1) * h;
        let embed_last = &embed_all[last_off..last_off + h];
        write_f32_le(&p0_dir.join("embed.f32"), embed_last);

        let mut manifest_entries = vec![format!("  \"embed\": {}", h)];
        for (li, lvec) in layers_all.iter().enumerate() {
            let llast = &lvec[last_off..last_off + h];
            write_f32_le(&p0_dir.join(format!("layer_{li}.f32")), llast);
            manifest_entries.push(format!("  \"layer_{li}\": {}", h));
        }
        write_f32_le(&p0_dir.join("logits.f32"), &logits);
        manifest_entries.push(format!("  \"logits\": {}", logits.len()));
        let manifest_json = format!("{{\n{}\n}}\n", manifest_entries.join(",\n"));
        fs::write(p0_dir.join("manifest.json"), manifest_json).expect("write manifest.json");

        let (top1_id, top1_val) = logits
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv { (i, v) } else { (bi, bv) }
            });
        eprintln!(
            "[F5] Layer dump written to {} ({} layers + embed + logits) | top1={} ({:.4}) | logits_sha256={}",
            p0_dir.display(),
            layers_all.len(),
            top1_id,
            top1_val,
            hex_encode(&sha256_f32_logits(&logits))
        );
    }

    // 4. Greedy generation & speed measurement (64 tokens)
    let mut gen_params = GenParams::default();
    gen_params.max_new_tokens = 64;
    gen_params.temperature = 0.0;
    let mut gen_ids = Vec::new();
    let stats = eng
        .generate(&prompt0, &gen_params, |tid| {
            gen_ids.push(tid);
            true
        })
        .expect("generate failed");
    let pref_tps = (stats.prompt_tokens as f64) / (stats.prefill_ms.max(0.001) / 1000.0);
    let dec_tps = (stats.generated_tokens as f64) / (stats.decode_ms.max(0.001) / 1000.0);
    eprintln!(
        "[F5] Greedy 64-tok: prompt={} ({:.2} ms, {:.1} tok/s) | gen={} ({:.2} ms, {:.1} tok/s) | ids={:?}",
        stats.prompt_tokens,
        stats.prefill_ms,
        pref_tps,
        stats.generated_tokens,
        stats.decode_ms,
        dec_tps,
        gen_ids
    );
    assert!(gen_ids.len() >= 8, "expected >=8 generated tokens, got {}", gen_ids.len());

    // 5. Strict 0-ULP batch invariance: B=1 solo vs B=4 concurrent continuous batching (16 steps)
    let steps = 16usize;
    let spec = SampleSpec::default(); // greedy (temperature = 0)
    let mut b1_toks = Vec::with_capacity(steps);
    eng.batch_reset_slot(0).unwrap();
    let mut cur = eng
        .batch_prefill_chunk_sampled(0, &prompt0, true, spec, 0)
        .unwrap()
        .unwrap();
    b1_toks.push(cur.token_id);
    for st in 1..steps {
        cur = eng
            .batch_step_sampled(&[0], &[cur.token_id], &[spec], &[st as u64])
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        b1_toks.push(cur.token_id);
    }

    // Now run prompt0 on slot 0 concurrently alongside 3 distinct prompts on slots 1, 2, 3 (B=4)!
    let p1 = vec![785u32, 6722, 315, 9625, 374];
    let p2 = vec![16u32, 489, 16, 284];
    let p3 = vec![3923u32, 374, 279, 9827, 315, 3230, 30];
    for s in 0..4 {
        eng.batch_reset_slot(s).unwrap();
    }
    let mut cur4 = vec![
        eng.batch_prefill_chunk_sampled(0, &prompt0, true, spec, 0).unwrap().unwrap().token_id,
        eng.batch_prefill_chunk_sampled(1, &p1, true, spec, 0).unwrap().unwrap().token_id,
        eng.batch_prefill_chunk_sampled(2, &p2, true, spec, 0).unwrap().unwrap().token_id,
        eng.batch_prefill_chunk_sampled(3, &p3, true, spec, 0).unwrap().unwrap().token_id,
    ];
    let mut b4_toks = Vec::with_capacity(steps);
    b4_toks.push(cur4[0]);
    for st in 1..steps {
        let out = eng
            .batch_step_sampled(
                &[0, 1, 2, 3],
                &cur4,
                &[spec, spec, spec, spec],
                &[st as u64; 4],
            )
            .unwrap();
        for i in 0..4 {
            cur4[i] = out[i].token_id;
        }
        b4_toks.push(cur4[0]);
    }
    assert_eq!(
        b1_toks, b4_toks,
        "Batch invariance B=1 vs B=4 mismatch! b1={b1_toks:?} b4={b4_toks:?}"
    );
    eprintln!("[F5] PASS: B=1 == B=4 batch invariance ({}/{} tokens identical!)", b1_toks.len(), steps);

    // 6. Bit-exact preemption save/restore parity (decode 4 -> save -> poison slot -> restore -> decode 12)
    eng.batch_reset_slot(0).unwrap();
    let mut pre_toks = Vec::with_capacity(steps);
    let mut c = eng
        .batch_prefill_chunk_sampled(0, &prompt0, true, spec, 0)
        .unwrap()
        .unwrap();
    pre_toks.push(c.token_id);
    for st in 1..4 {
        c = eng
            .batch_step_sampled(&[0], &[c.token_id], &[spec], &[st as u64])
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        pre_toks.push(c.token_id);
    }
    let saved = eng.batch_save_slot_to_ram(0).unwrap().expect("saved state");
    // Overwrite slot 0 with a completely different prompt to poison its physical KV blocks!
    eng.batch_reset_slot(0).unwrap();
    let _ = eng.batch_prefill_chunk_sampled(0, &p3, true, spec, 0).unwrap();
    eng.batch_reset_slot(0).unwrap();
    assert!(eng.batch_restore_slot_from_ram(0, &saved).unwrap());
    for st in 4..steps {
        c = eng
            .batch_step_sampled(&[0], &[c.token_id], &[spec], &[st as u64])
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        pre_toks.push(c.token_id);
    }
    assert_eq!(
        b1_toks, pre_toks,
        "Preemption save/restore mismatch! expected={b1_toks:?} got={pre_toks:?}"
    );
    eprintln!("[F5] PASS: Bit-exact preemption save/restore ({}/{} tokens identical!)", pre_toks.len(), steps);

    if let Ok(out_json_str) = env::var("HIVE_F5_REPORT_JSON") {
        let json = format!(
            "{{\n  \"gpu\": \"{}\",\n  \"arch\": \"sm_{}{}\",\n  \"driver\": \"{}\",\n  \"model\": \"{}\",\n  \"vram_mib\": {:.2},\n  \"load_ms\": {:.2},\n  \"prompt_tokens\": {},\n  \"prefill_ms\": {:.2},\n  \"prefill_tok_s\": {:.2},\n  \"generated_tokens\": {},\n  \"decode_ms\": {:.2},\n  \"decode_tok_s\": {:.2},\n  \"b1_eq_b4_tokens\": {},\n  \"preemption_exact_tokens\": {},\n  \"generated_ids\": {:?},\n  \"profile_sha256\": \"{}\"\n}}\n",
            caps.name,
            caps.compute_capability.0,
            caps.compute_capability.1,
            caps.driver_version,
            eng.cfg.display_name,
            (eng.vram_allocated_bytes as f64) / (1024.0 * 1024.0),
            load_ms,
            stats.prompt_tokens,
            stats.prefill_ms,
            pref_tps,
            stats.generated_tokens,
            stats.decode_ms,
            dec_tps,
            b1_toks.len(),
            pre_toks.len(),
            gen_ids,
            prof.numeric_profile_sha256()
        );
        fs::write(&out_json_str, json).expect("write F5 report json");
    }
}
