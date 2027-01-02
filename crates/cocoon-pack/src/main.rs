//! `cocoon-pack` — Zero-Dependency Streaming HuggingFace / SafeTensors / GGUF -> `.ccn` Converter CLI.
//!
//! Supports:
//! - Full HuggingFace model directories (`config.json` + `model.safetensors.index.json` multi-shard
//!   OR single `model.safetensors`) — streams shard-by-shard in O(shard) RAM!
//! - Standalone `.safetensors` or `.gguf` files.
//!
//! Packing policy (following `moe-serving` & Cocoon architecture):
//! - Attention / Norm / Router / Embedding / LM Head -> exact `DenseBf16` (Tier-0 VRAM, 0 loss).
//! - Routed MoE Expert 2D matrices (`cols % 128 == 0`) -> **Stratum A** (2-bit Lloyd-Max skeleton,
//!   7.11x smaller) + **Stratum B** (`L0-EXACT` bit-exact lossless TCA-TBE, ~28-30% smaller).

use cocoon_format::archive::{AttentionKind, CcnArchiveWriter, CcnModelConfig};
use cocoon_format::gguf::GgufFile;
use cocoon_format::json::parse_json;
use cocoon_format::safetensors::SafeTensorsFile;
use cocoon_format::{StratumATensor, TcaTbeTensor, GROUP_SIZE};
use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn is_routed_expert_tensor(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    (lower.contains(".experts.") || lower.contains("ffn_gate_exps") || lower.contains("ffn_up_exps"))
        && !lower.contains("router")
        && !lower.ends_with("mlp.gate.weight")
}

fn parse_hf_config(dir: &Path) -> Result<CcnModelConfig, Box<dyn std::error::Error>> {
    let cfg_path = dir.join("config.json");
    if !cfg_path.exists() {
        return Ok(CcnModelConfig::default());
    }
    let text = fs::read_to_string(&cfg_path)?;
    let j = parse_json(&text)?;

    let num_layers = j.get("num_hidden_layers").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let hidden_dim = j.get("hidden_size").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let intermediate_dim = j
        .get("moe_intermediate_size")
        .or_else(|| j.get("intermediate_size"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as u32;
    let num_heads = j.get("num_attention_heads").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let num_kv_heads = j
        .get("num_key_value_heads")
        .and_then(|v| v.as_u64())
        .unwrap_or(num_heads as u64) as u32;
    let head_dim = j
        .get("head_dim")
        .and_then(|v| v.as_u64())
        .map(|v| v as u32)
        .unwrap_or_else(|| hidden_dim.checked_div(num_heads).unwrap_or(0));
    let num_experts = j
        .get("num_experts")
        .or_else(|| j.get("num_local_experts"))
        .or_else(|| j.get("n_routed_experts"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as u32;
    let top_k = j
        .get("num_experts_per_tok")
        .or_else(|| j.get("num_experts_per_token"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as u32;
    let vocab_size = j.get("vocab_size").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let rms_norm_eps = j.get("rms_norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-5) as f32;
    let rope_theta = j.get("rope_theta").and_then(|v| v.as_f64()).unwrap_or(10000.0) as f32;
    let eos_token_id = j.get("eos_token_id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let bos_token_id = j
        .get("bos_token_id")
        .and_then(|v| v.as_u64())
        .unwrap_or(eos_token_id as u64) as u32;
    let norm_topk_prob = j.get("norm_topk_prob").and_then(|v| v.as_bool()).unwrap_or(false);
    let tie_word_embeddings = j
        .get("tie_word_embeddings")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let max_position_embeddings = j
        .get("max_position_embeddings")
        .and_then(|v| v.as_u64())
        .unwrap_or(4096) as u32;
    let model_type = j.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
    let qk_norm = model_type == "olmoe" || model_type == "qwen3_moe";

    Ok(CcnModelConfig {
        num_layers,
        hidden_dim,
        intermediate_dim,
        num_heads,
        num_kv_heads,
        head_dim,
        num_experts,
        top_k,
        vocab_size,
        attention_kind: AttentionKind::GqaRope,
        mla_every_n: 1,
        rms_norm_eps,
        rope_theta,
        eos_token_id,
        bos_token_id,
        qk_norm,
        norm_topk_prob,
        tie_word_embeddings,
        max_position_embeddings,
    })
}

fn collect_shard_paths(dir: &Path) -> Result<Vec<PathBuf>, Box<dyn std::error::Error>> {
    let idx_path = dir.join("model.safetensors.index.json");
    if idx_path.exists() {
        let text = fs::read_to_string(&idx_path)?;
        let j = parse_json(&text)?;
        let wm = j
            .get("weight_map")
            .and_then(|v| v.as_obj())
            .ok_or("missing weight_map in model.safetensors.index.json")?;
        let mut names = BTreeSet::new();
        for val in wm.values() {
            if let Some(s) = val.as_str() {
                names.insert(s.to_string());
            }
        }
        return Ok(names.into_iter().map(|n| dir.join(n)).collect());
    }
    let single = dir.join("model.safetensors");
    if single.exists() {
        return Ok(vec![single]);
    }
    Err(format!("No model.safetensors or model.safetensors.index.json in {}", dir.display()).into())
}

fn convert_safetensors_shards(
    shards: &[PathBuf],
    cfg: CcnModelConfig,
    out_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    println!(
        "[cocoon-pack] Model config: L={} H={} I={} heads={}/{} hd={} E={} top_k={} vocab={} qk_norm={} norm_topk={}",
        cfg.num_layers,
        cfg.hidden_dim,
        cfg.intermediate_dim,
        cfg.num_heads,
        cfg.num_kv_heads,
        cfg.head_dim,
        cfg.num_experts,
        cfg.top_k,
        cfg.vocab_size,
        cfg.qk_norm,
        cfg.norm_topk_prob
    );

    let mut writer = CcnArchiveWriter::create(out_path, cfg)?;
    let mut raw_total = 0u64;
    let mut sa_total = 0u64;
    let mut sb_total = 0u64;
    let mut dense_total = 0u64;
    let mut expert_count = 0usize;
    let mut dense_count = 0usize;

    for (si, shard_path) in shards.iter().enumerate() {
        let st = SafeTensorsFile::open(shard_path)?;
        println!(
            "[cocoon-pack] Shard {}/{}: {} ({} tensors)",
            si + 1,
            shards.len(),
            shard_path.file_name().unwrap_or_default().to_string_lossy(),
            st.tensors.len()
        );

        let mut done_in_shard = 0usize;
        for (name, entry) in &st.tensors {
            let Ok((shape, bf16)) = st.read_as_bf16(name) else {
                println!("  [skip] {name} (dtype={:?})", entry.dtype);
                continue;
            };
            raw_total += (bf16.len() * 2) as u64;
            if is_routed_expert_tensor(name) && shape.len() == 2 && shape[1] % GROUP_SIZE == 0 {
                let (rows, cols) = (shape[0], shape[1]);
                let sa = StratumATensor::from_bf16(&bf16, rows, cols)?;
                let sb = TcaTbeTensor::encode_bf16(&bf16, rows, cols)?;
                sa_total += sa.byte_size() as u64;
                sb_total += sb.byte_size() as u64;
                writer.add_expert_stratum_a(format!("{name}.stratum_a"), &sa)?;
                writer.add_expert_stratum_b(format!("{name}.stratum_b"), &sb)?;
                expert_count += 1;
            } else {
                let rows = shape.first().copied().unwrap_or(1);
                let cols = if shape.len() > 1 {
                    shape[1..].iter().product()
                } else {
                    1
                };
                dense_total += (bf16.len() * 2) as u64;
                writer.add_dense_bf16(name, rows, cols, &bf16)?;
                dense_count += 1;
            }
            done_in_shard += 1;
            if done_in_shard.is_multiple_of(256) || done_in_shard == st.tensors.len() {
                println!(
                    "  [shard {}/{}] {}/{} tensors ({:.1}s elapsed | Raw {:.2} GiB -> SA {:.2} GiB, SB {:.2} GiB)",
                    si + 1,
                    shards.len(),
                    done_in_shard,
                    st.tensors.len(),
                    t0.elapsed().as_secs_f64(),
                    raw_total as f64 / (1024.0 * 1024.0 * 1024.0),
                    sa_total as f64 / (1024.0 * 1024.0 * 1024.0),
                    sb_total as f64 / (1024.0 * 1024.0 * 1024.0),
                );
            }
        }
    }

    let final_bytes = writer.finish()?;
    println!(
        "[cocoon-pack] DONE {} ({:.2} GiB) in {:.2}s | Dense: {} ({:.2} GiB) | Experts: {} (Stratum A {:.2} GiB + Stratum B L0-Exact {:.2} GiB vs Raw {:.2} GiB)",
        out_path.display(),
        final_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        t0.elapsed().as_secs_f64(),
        dense_count,
        dense_total as f64 / (1024.0 * 1024.0 * 1024.0),
        expert_count,
        sa_total as f64 / (1024.0 * 1024.0 * 1024.0),
        sb_total as f64 / (1024.0 * 1024.0 * 1024.0),
        raw_total as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    Ok(())
}

fn convert_gguf(in_path: &Path, out_path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let gguf = GgufFile::open(in_path)?;
    println!(
        "[cocoon-pack] Opened GGUF v{}: {} ({} tensors, {} metadata keys)",
        gguf.version,
        in_path.display(),
        gguf.tensors.len(),
        gguf.metadata.len()
    );

    let cfg = CcnModelConfig::default();
    let mut writer = CcnArchiveWriter::create(out_path, cfg)?;
    let mut converted = 0usize;

    for name in gguf.tensors.keys() {
        let Ok((dims, bf16)) = gguf.read_as_bf16(name) else {
            continue;
        };
        if is_routed_expert_tensor(name) && dims.len() == 2 && dims[0] % GROUP_SIZE == 0 {
            let (cols, rows) = (dims[0], dims[1]);
            let sa = StratumATensor::from_bf16(&bf16, rows, cols)?;
            let sb = TcaTbeTensor::encode_bf16(&bf16, rows, cols)?;
            writer.add_expert_stratum_a(format!("{name}.stratum_a"), &sa)?;
            writer.add_expert_stratum_b(format!("{name}.stratum_b"), &sb)?;
        } else {
            let rows = dims.last().copied().unwrap_or(1);
            let cols = if dims.len() > 1 {
                dims[..dims.len() - 1].iter().product()
            } else {
                1
            };
            writer.add_dense_bf16(name, rows, cols, &bf16)?;
        }
        converted += 1;
    }

    let final_bytes = writer.finish()?;
    println!(
        "[cocoon-pack] Converted {converted} GGUF tensors -> {} ({:.2} MiB) in {:.2}s",
        out_path.display(),
        final_bytes as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: cocoon-pack <hf_model_dir | input.safetensors | input.gguf> <output.ccn>");
        std::process::exit(1);
    }
    let in_path = Path::new(&args[1]);
    let out_path = Path::new(&args[2]);

    let res = if in_path.is_dir() {
        parse_hf_config(in_path).and_then(|cfg| {
            let shards = collect_shard_paths(in_path)?;
            convert_safetensors_shards(&shards, cfg, out_path)
        })
    } else {
        let ext = in_path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "safetensors" => {
                let parent = in_path.parent().unwrap_or_else(|| Path::new("."));
                let cfg = parse_hf_config(parent).unwrap_or_default();
                convert_safetensors_shards(&[in_path.to_path_buf()], cfg, out_path)
            }
            "gguf" => convert_gguf(in_path, out_path),
            _ => {
                eprintln!("Unsupported input '{:?}' (expected HF dir, .safetensors, or .gguf)", in_path);
                std::process::exit(1);
            }
        }
    };
    if let Err(e) = res {
        eprintln!("cocoon-pack error: {e}");
        std::process::exit(1);
    }
}
