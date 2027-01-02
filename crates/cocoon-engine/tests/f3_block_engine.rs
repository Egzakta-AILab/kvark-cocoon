//! TDD Tests for Factory F3 Generic `BlockEngine` (`blocks::block_engine`).
//!
//! Written BEFORE implementation per Brief C Rule 3:
//! 1. Dense GQA + SwiGLU from generic HF config.json: streaming, continuous batching
//!    (`B=1` vs `B=4` bit-exact invariance), paged KV accounting, and preemption save/restore
//!    producing bit-exact identical continuation.
//! 2. Sliding-window GQA (`window=4`) + GeGLU: verifies strict sliding window isolation,
//!    preemption parity, and BF16 / FP8-b128 / NVFP4-g16 execution plan support.
//! 3. Hybrid GDN + Dense GQA + Routed MoE: verifies GDN recurrent state + Conv1D + MoE
//!    routing + preemption save/restore bit-exact parity.
//! 4. `Qwen3.8-Flash-Next` (`qwen4_exp`) `ModelSpec` validation + `model_registry` L1
//!    `BlockSpec` fallback detection without hijacking any flagship engine.
//! 5. Paged KV block conservation and fail-closed exhaustion error.

use cocoon_engine::blocks::block_engine::{
    BlockExecutionPlan, BlockModelConfig, CpuBlockModel, CpuBlockSession, CpuPagedKvPool,
};
use cocoon_engine::blocks::paged_batch::KV_BLOCK_TOKENS;
use cocoon_engine::blocks::qwen4_exp::Qwen4ExpConfig;
use cocoon_engine::model_registry::{detect_model_family, ModelFamilyId};
use cocoon_engine::model_spec::{LayerFfnKind, LayerMixerKind, ModelSpec, QuantScheme};
use std::fs;
use std::path::PathBuf;

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "cocoon_f3_{}_{}_{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn f3_dense_gqa_swiglu_streaming_batch_invariance_and_preemption_parity() {
    let cfg_json = r#"{
        "model_type": "generic_llama_test",
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "intermediate_size": 32,
        "hidden_act": "silu",
        "vocab_size": 48,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "eos_token_id": 47
    }"#;
    let bcfg = BlockModelConfig::from_json_str(cfg_json, QuantScheme::Bf16).expect("parse dense GQA");
    let spec = bcfg.to_model_spec();
    let plan = BlockExecutionPlan::from_spec(&spec, &bcfg).expect("plan dense GQA");
    assert_eq!(plan.num_attn_layers, 2);
    assert_eq!(plan.num_linear_layers, 0);
    assert!(matches!(spec.layers[0].mixer, LayerMixerKind::DenseGqa));
    assert!(matches!(spec.layers[0].ffn, LayerFfnKind::DenseSwiGlu { intermediate_size: 32 }));

    let model = CpuBlockModel::synthetic_deterministic(bcfg.clone(), 0xF3_0001);
    let prompt_a: Vec<u32> = vec![1, 5, 11, 2, 9, 17, 3];
    let prompt_b: Vec<u32> = vec![4, 8, 12, 16, 20];

    // 1. Streaming single-sequence reference continuation (prefill + 6 decode steps)
    let mut ref_sess = CpuBlockSession::new(&model, 4, 256, 32).expect("ref session");
    let s0 = ref_sess.batch_alloc_slot().unwrap();
    let first_logits = ref_sess.prefill_slot(s0, &prompt_a).expect("prefill a");
    let mut ref_toks = vec![CpuBlockSession::argmax(&first_logits)];
    let mut ref_logits_seq = vec![first_logits];
    for _ in 0..5 {
        let last = *ref_toks.last().unwrap();
        let next_l = ref_sess.decode_batch(&[s0], &[last]).expect("decode step");
        ref_toks.push(CpuBlockSession::argmax(&next_l[0]));
        ref_logits_seq.push(next_l[0].clone());
    }
    assert_eq!(ref_sess.batch_slot_pos(s0), prompt_a.len() + 5);

    // 2. Continuous batching invariance: B=1 reference MUST equal B=4 batched execution bit-for-bit!
    let mut bat_sess = CpuBlockSession::new(&model, 4, 256, 32).expect("batch session");
    let ba = bat_sess.batch_alloc_slot().unwrap();
    let bb = bat_sess.batch_alloc_slot().unwrap();
    let bc = bat_sess.batch_alloc_slot().unwrap();
    let bd = bat_sess.batch_alloc_slot().unwrap();
    let la0 = bat_sess.prefill_slot(ba, &prompt_a).unwrap();
    let lb0 = bat_sess.prefill_slot(bb, &prompt_b).unwrap();
    let lc0 = bat_sess.prefill_slot(bc, &prompt_a).unwrap();
    let ld0 = bat_sess.prefill_slot(bd, &prompt_b).unwrap();
    assert_eq!(la0, ref_logits_seq[0], "prefill logits must match bit-exact");
    assert_eq!(lc0, ref_logits_seq[0], "duplicate slot prefill must match bit-exact");
    let mut cur = [
        CpuBlockSession::argmax(&la0),
        CpuBlockSession::argmax(&lb0),
        CpuBlockSession::argmax(&lc0),
        CpuBlockSession::argmax(&ld0),
    ];
    for step in 0..5 {
        let out = bat_sess.decode_batch(&[ba, bb, bc, bd], &cur).unwrap();
        assert_eq!(out[0], ref_logits_seq[step + 1], "B=4 slot 0 step {step} must equal B=1 bit-exact");
        assert_eq!(out[2], ref_logits_seq[step + 1], "B=4 slot 2 step {step} must equal B=1 bit-exact");
        for i in 0..4 {
            cur[i] = CpuBlockSession::argmax(&out[i]);
        }
    }

    // 3. Preemption save -> free -> overwrite slot with unrelated sequence -> restore -> BIT-EXACT continuation!
    let mut pre_sess = CpuBlockSession::new(&model, 2, 256, 16).expect("preempt session");
    let ps = pre_sess.batch_alloc_slot().unwrap();
    let pl0 = pre_sess.prefill_slot(ps, &prompt_a).unwrap();
    let mut p_toks = vec![CpuBlockSession::argmax(&pl0)];
    for step in 0..2 {
        let out = pre_sess.decode_batch(&[ps], &[*p_toks.last().unwrap()]).unwrap();
        assert_eq!(out[0], ref_logits_seq[step + 1]);
        p_toks.push(CpuBlockSession::argmax(&out[0]));
    }
    let blocks_before_save = pre_sess.batch_slot_blocks_held(ps);
    assert!(blocks_before_save >= 1);
    let saved = pre_sess.batch_save_slot_to_ram(ps).expect("save slot").expect("some state");
    pre_sess.batch_free_slot(ps);
    assert_eq!(pre_sess.batch_slot_blocks_held(ps), 0);

    // Clobber the exact same physical slot with a different prompt
    let reused = pre_sess.batch_alloc_slot().unwrap();
    assert_eq!(reused, ps);
    let _ = pre_sess.prefill_slot(reused, &prompt_b).unwrap();
    let _ = pre_sess.decode_batch(&[reused], &[7]).unwrap();
    pre_sess.batch_free_slot(reused);

    // Restore original preempted slot and finish steps 2..5 -> MUST be bit-exact identical!
    let rs = pre_sess.batch_alloc_slot().unwrap();
    assert!(pre_sess.batch_restore_slot_from_ram(rs, &saved).expect("restore slot"));
    assert_eq!(pre_sess.batch_slot_pos(rs), saved.pos);
    assert_eq!(pre_sess.batch_slot_blocks_held(rs), blocks_before_save);
    for step in 2..5 {
        let out = pre_sess.decode_batch(&[rs], &[*p_toks.last().unwrap()]).unwrap();
        assert_eq!(
            out[0],
            ref_logits_seq[step + 1],
            "post-preemption step {step} must be BIT-EXACT identical to uninterrupted run"
        );
        p_toks.push(CpuBlockSession::argmax(&out[0]));
    }
    assert_eq!(p_toks, ref_toks);
}

#[test]
fn f3_sliding_window_gqa_geglu_window_mask_and_quant_formats() {
    let cfg_json = r#"{
        "model_type": "generic_sliding_geglu",
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "intermediate_size": 32,
        "hidden_act": "gelu_pytorch_tanh",
        "sliding_window": 3,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "vocab_size": 40,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "eos_token_id": 39
    }"#;
    // Validate all three F3 quantization schemes (BF16, FP8-b128, NVFP4-g16)
    for quant in [QuantScheme::Bf16, QuantScheme::Fp8Block128, QuantScheme::NvFp4Group16] {
        let bcfg = BlockModelConfig::from_json_str(cfg_json, quant).expect("parse sliding GeGLU");
        let spec = bcfg.to_model_spec();
        let plan = BlockExecutionPlan::from_spec(&spec, &bcfg).expect("plan sliding GeGLU");
        assert_eq!(plan.quant, quant);
        assert!(matches!(spec.layers[0].mixer, LayerMixerKind::SlidingGqa { window: 3 }));
        assert!(matches!(spec.layers[0].ffn, LayerFfnKind::DenseGeGlu { intermediate_size: 32 }));
    }

    // Verify sliding window executes & preserves bit-exact preemption parity
    let bcfg = BlockModelConfig::from_json_str(cfg_json, QuantScheme::Fp8Block128).unwrap();
    let model = CpuBlockModel::synthetic_deterministic(bcfg, 0xF3_0002);
    let prompt: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8];
    let mut s_ref = CpuBlockSession::new(&model, 2, 128, 16).unwrap();
    let slot = s_ref.batch_alloc_slot().unwrap();
    let l0 = s_ref.prefill_slot(slot, &prompt).unwrap();
    let t0 = CpuBlockSession::argmax(&l0);
    let l1 = s_ref.decode_batch(&[slot], &[t0]).unwrap()[0].clone();

    let mut s_pre = CpuBlockSession::new(&model, 2, 128, 16).unwrap();
    let p0 = s_pre.batch_alloc_slot().unwrap();
    let pl0 = s_pre.prefill_slot(p0, &prompt).unwrap();
    assert_eq!(pl0, l0);
    let snap = s_pre.batch_save_slot_to_ram(p0).unwrap().unwrap();
    s_pre.batch_free_slot(p0);
    let p1 = s_pre.batch_alloc_slot().unwrap();
    assert!(s_pre.batch_restore_slot_from_ram(p1, &snap).unwrap());
    let pl1 = s_pre.decode_batch(&[p1], &[t0]).unwrap()[0].clone();
    assert_eq!(pl1, l1, "sliding GQA + GeGLU preemption must be bit-exact");
}

#[test]
fn f3_hybrid_gdn_gqa_moe_model_spec_and_recurrent_preemption() {
    let cfg_json = r#"{
        "model_type": "generic_hybrid_gdn_moe",
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4,
        "layer_types": ["linear_attention", "full_attention"],
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 16,
        "shared_expert_intermediate_size": 16,
        "norm_topk_prob": true,
        "vocab_size": 48,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "eos_token_id": 47
    }"#;
    let bcfg = BlockModelConfig::from_json_str(cfg_json, QuantScheme::NvFp4Group16).expect("parse hybrid GDN+MoE");
    let spec = bcfg.to_model_spec();
    let plan = BlockExecutionPlan::from_spec(&spec, &bcfg).expect("plan hybrid GDN+MoE");
    assert_eq!(plan.num_linear_layers, 1);
    assert_eq!(plan.num_attn_layers, 1);
    assert!(matches!(spec.layers[0].mixer, LayerMixerKind::GatedDeltaNet));
    assert!(matches!(spec.layers[1].mixer, LayerMixerKind::DenseGqa));
    assert!(matches!(
        spec.layers[0].ffn,
        LayerFfnKind::RoutedMoe { num_experts: 8, top_k: 2, intermediate_size: 16, has_shared: true }
    ));

    let model = CpuBlockModel::synthetic_deterministic(bcfg, 0xF3_0003);
    let prompt: Vec<u32> = vec![3, 14, 15, 9, 26, 5];

    let mut s_ref = CpuBlockSession::new(&model, 2, 128, 16).unwrap();
    let r0 = s_ref.batch_alloc_slot().unwrap();
    let rl0 = s_ref.prefill_slot(r0, &prompt).unwrap();
    let rt0 = CpuBlockSession::argmax(&rl0);
    let rl1 = s_ref.decode_batch(&[r0], &[rt0]).unwrap()[0].clone();
    let rt1 = CpuBlockSession::argmax(&rl1);
    let rl2 = s_ref.decode_batch(&[r0], &[rt1]).unwrap()[0].clone();

    let mut s_pre = CpuBlockSession::new(&model, 2, 128, 16).unwrap();
    let ps = s_pre.batch_alloc_slot().unwrap();
    let pl0 = s_pre.prefill_slot(ps, &prompt).unwrap();
    assert_eq!(pl0, rl0);
    let pl1 = s_pre.decode_batch(&[ps], &[rt0]).unwrap()[0].clone();
    assert_eq!(pl1, rl1);

    // Save BOTH GDN recurrent state + Conv1D ring + Paged KV, overwrite slot, then restore!
    let snap = s_pre.batch_save_slot_to_ram(ps).unwrap().unwrap();
    assert_eq!(snap.linear_layers.len(), 1);
    assert_eq!(snap.full_layers.len(), 1);
    s_pre.batch_free_slot(ps);

    let junk = s_pre.batch_alloc_slot().unwrap();
    let _ = s_pre.prefill_slot(junk, &[20, 21, 22, 23]).unwrap();
    s_pre.batch_free_slot(junk);

    let rs = s_pre.batch_alloc_slot().unwrap();
    assert!(s_pre.batch_restore_slot_from_ram(rs, &snap).unwrap());
    let pl2 = s_pre.decode_batch(&[rs], &[rt1]).unwrap()[0].clone();
    assert_eq!(pl2, rl2, "GDN + DenseGQA + MoE preemption continuation must be BIT-EXACT");
}

#[test]
fn f3_qwen38_flash_next_spec_validation_and_registry_block_routing() {
    let q38_next_json = r#"{
        "model_type": "qwen4_exp",
        "text_config": {
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "hc_count": 4,
            "hc_lowrank": 320,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "vocab_size": 248320,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2560,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "norm_topk_prob": true,
            "eos_token_id": 248044
        }
    }"#;
    let qcfg = Qwen4ExpConfig::from_json_str(q38_next_json).expect("parse Qwen3.8-Flash-Next");
    let qspec = ModelSpec::from_qwen4_exp(&qcfg);
    assert_eq!(qspec.layers.len(), 48);
    assert_eq!(qspec.hidden_size, 2560);
    // BlockExecutionPlan accepts Qwen3.8-Flash-Next ModelSpec metadata cleanly
    let bcfg = BlockModelConfig::from_qwen4_exp(&qcfg);
    let plan = BlockExecutionPlan::from_spec(&qspec, &bcfg).expect("validate Qwen3.8-Flash-Next plan");
    assert_eq!(plan.num_linear_layers, 36);
    assert_eq!(plan.num_attn_layers, 12);

    // Registry detection: unregistered L1 model routes to BlockSpec; registered Qwen4 stays Qwen4!
    let dir_l1 = unique_tmp_dir("l1_block");
    fs::write(
        dir_l1.join("config.json"),
        r#"{
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 2048,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "intermediate_size": 8192,
            "hidden_act": "silu",
            "vocab_size": 32000
        }"#,
    )
    .unwrap();
    assert_eq!(detect_model_family(&dir_l1).unwrap(), ModelFamilyId::BlockSpec);

    // L3 unsupported activation must NOT match BlockSpec (fail-closed!)
    let dir_l3 = unique_tmp_dir("l3_reject");
    fs::write(
        dir_l3.join("config.json"),
        r#"{
            "model_type": "exotic_net",
            "hidden_size": 2048,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "intermediate_size": 8192,
            "hidden_act": "relu_squared_exotic",
            "vocab_size": 32000
        }"#,
    )
    .unwrap();
    assert!(detect_model_family(&dir_l3).is_err());

    let _ = fs::remove_dir_all(&dir_l1);
    let _ = fs::remove_dir_all(&dir_l3);
}

#[test]
fn f3_paged_kv_block_conservation_and_exhaustion_fail_closed() {
    let mut pool = CpuPagedKvPool::new(2, 256, 2, 2, 4, 4);
    assert_eq!(pool.stats(), (4, 4));
    // Slot 0 allocates 2 blocks (65 tokens -> ceil(65/64) = 2)
    pool.ensure_tokens(0, KV_BLOCK_TOKENS + 1).unwrap();
    assert_eq!(pool.slot_blocks_held(0), 2);
    assert_eq!(pool.stats(), (4, 2));
    // Slot 1 allocates 2 blocks (128 tokens)
    pool.ensure_tokens(1, KV_BLOCK_TOKENS * 2).unwrap();
    assert_eq!(pool.stats(), (4, 0));
    // Requesting a 3rd block for slot 0 MUST fail closed (OOM instead of silent corruption)
    assert!(pool.ensure_tokens(0, KV_BLOCK_TOKENS * 2 + 1).is_err());
    // Free slot 1 -> restores 2 blocks cleanly
    pool.free_slot(1);
    assert_eq!(pool.stats(), (4, 2));
    assert_eq!(pool.slot_blocks_held(0) + pool.slot_blocks_held(1) + pool.stats().1, 4);
}

#[test]
fn sprint2_b1_block_engine_gpu_validation_rope_tables_and_fail_closed_bounds() {
    use cocoon_engine::blocks::BlockEngine;

    // 1. Proved B1 GPU Routed MoE (`E <= 1024, K <= 16`) passes validation;
    //    out-of-bounds shapes (`E > 1024`, `K > 16`, NVFP4 unaligned) fail closed.
    let moe_ok_json = r#"{
        "model_type": "generic_moe_b1",
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 128,
        "vocab_size": 64
    }"#;
    let moe_cfg = BlockModelConfig::from_json_str(moe_ok_json, QuantScheme::Bf16).unwrap();
    let moe_spec = moe_cfg.to_model_spec();
    BlockEngine::validate_gpu_support(&moe_cfg, &moe_spec)
        .expect("B1 GPU RoutedMoE within proved bounds must pass");
    let dir_moe = unique_tmp_dir("b1_ok_moe");
    fs::write(dir_moe.join("config.json"), moe_ok_json).unwrap();
    assert!(BlockModelConfig::is_block_spec_dir(&dir_moe));
    let _ = fs::remove_dir_all(&dir_moe);

    let moe_oob_json = r#"{
        "model_type": "generic_moe_oob",
        "hidden_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "num_experts": 2048,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 128,
        "vocab_size": 64
    }"#;
    let oob_cfg = BlockModelConfig::from_json_str(moe_oob_json, QuantScheme::Bf16).unwrap();
    let oob_spec = oob_cfg.to_model_spec();
    assert!(BlockEngine::validate_gpu_support(&oob_cfg, &oob_spec).is_err());

    // 2. Supported B1 RoPE scaling (`default`, `linear`, `yarn`, `llama3`, `proportional`) succeed
    //    and produce finite, distinct tables matching HF formulas.
    let mut table_p8: Vec<(&str, f32)> = Vec::new();
    for rt in ["default", "linear", "yarn", "llama3", "proportional"] {
        let factor = if rt == "default" { 1.0 } else { 4.0 };
        let rope_json = format!(
            r#"{{
                "model_type": "generic_rope_{rt}",
                "hidden_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "intermediate_size": 128,
                "vocab_size": 64,
                "max_position_embeddings": 8192,
                "rope_theta": 500000.0,
                "rope_scaling": {{
                    "rope_type": "{rt}",
                    "factor": {factor},
                    "original_max_position_embeddings": 2048
                }}
            }}"#
        );
        let cfg = BlockModelConfig::from_json_str(&rope_json, QuantScheme::Bf16).unwrap();
        let spec = cfg.to_model_spec();
        BlockEngine::validate_gpu_support(&cfg, &spec)
            .unwrap_or_else(|e| panic!("B1 RoPE '{rt}' should pass: {e}"));
        let (cos, sin) = BlockEngine::build_rope_cos_sin_tables(&cfg, 16)
            .unwrap_or_else(|e| panic!("build_rope_cos_sin_tables('{rt}') failed: {e}"));
        assert_eq!(cos.len(), 16 * 8);
        assert_eq!(sin.len(), 16 * 8);
        assert!(cos.iter().all(|v| v.is_finite()) && sin.iter().all(|v| v.is_finite()));
        table_p8.push((rt, cos[8 * 8 + 3]));
    }
    // Linear (factor=4) must differ from default at position 8
    assert!((table_p8[0].1 - table_p8[1].1).abs() > 1e-4, "linear RoPE must scale frequencies: {table_p8:?}");

    // Multimodal `mrope` and unknown `rope_type` MUST still fail closed!
    for bad_rt in ["mrope", "exotic_rope_v9"] {
        let bad_json = format!(
            r#"{{
                "model_type": "generic_rope_{bad_rt}",
                "hidden_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "intermediate_size": 128,
                "vocab_size": 64,
                "rope_scaling": {{"rope_type": "{bad_rt}", "factor": 2.0}}
            }}"#
        );
        let cfg = BlockModelConfig::from_json_str(&bad_json, QuantScheme::Bf16).unwrap();
        let spec = cfg.to_model_spec();
        assert!(BlockEngine::validate_gpu_support(&cfg, &spec).is_err(), "{bad_rt} must fail closed");
        assert!(BlockEngine::build_rope_cos_sin_tables(&cfg, 16).is_err(), "{bad_rt} table must fail closed");
    }

    // 3. GDN Chunkwise WY-64 prefill m > 1 is enabled for d=128; d != 128 fails closed.
    BlockEngine::validate_gdn_step_dispatch(16, false).expect("GDN WY64 prefill m=16 allowed");
    BlockEngine::validate_gdn_step_dispatch(4, true).expect("GDN batched decode m=4 allowed");
    assert!(BlockEngine::validate_gdn_step_dispatch(0, false).is_err());
    BlockEngine::validate_gdn_layer_dims(2, 4, 128, 128).expect("GDN d=128 allowed");
    assert!(BlockEngine::validate_gdn_layer_dims(2, 4, 64, 64).is_err());
}

#[test]
fn sprint2_b1_live_gpu_moe_bf16_fp8_rope_unit_offset_wy64_and_graphs() {
    use cocoon_engine::blocks::BlockEngine;
    use cocoon_engine::sampling::SampleSpec;
    use cocoon_nv::CocoonNvBackend;

    let Ok(nv) = CocoonNvBackend::init(0) else {
        if std::env::var("COCOON_REQUIRE_GPU").ok().as_deref() == Some("1") {
            panic!("COCOON_REQUIRE_GPU=1 set but CUDA unavailable");
        }
        eprintln!("[gpu-test-skip] sprint2_b1_live_gpu_moe_bf16_fp8_rope_unit_offset_wy64_and_graphs");
        return;
    };

    // Helper: write a real SafeTensors shard from named (dtype, shape, raw_bytes) entries.
    fn write_safetensors_file(path: &std::path::Path, entries: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut hdr = String::from("{");
        let mut off = 0usize;
        for (i, (name, dtype, shape, raw)) in entries.iter().enumerate() {
            if i > 0 {
                hdr.push(',');
            }
            let shape_s = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
            let end = off + raw.len();
            hdr.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_s}],\"data_offsets\":[{off},{end}]}}"
            ));
            off = end;
        }
        hdr.push('}');
        let mut out = Vec::with_capacity(8 + hdr.len() + off);
        out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        out.extend_from_slice(hdr.as_bytes());
        for (_, _, _, raw) in entries {
            out.extend_from_slice(raw);
        }
        fs::write(path, out).unwrap();
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let b = ((v.to_bits().wrapping_add(0x7FFF).wrapping_add((v.to_bits() >> 16) & 1)) >> 16) as u16;
            out.extend_from_slice(&b.to_le_bytes());
        }
        out
    }

    let mut rng_st = 0xB1_5A2E_2026u64;
    let mut next_f32 = |scale: f32| -> f32 {
        rng_st = rng_st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((rng_st >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };
    let mut rand_vec = |n: usize, scale: f32| -> Vec<f32> {
        (0..n).map(|_| next_f32(scale)).collect()
    };

    // ------------------------------------------------------------------------
    // Case A: BF16 Routed MoE (E=8, K=2, H=64, I=128) + Gated Shared Expert +
    //         YaRN RoPE + UnitOffset RMSNorm + CUDA Graph capture/replay + 0-ULP B=1==B=4!
    // ------------------------------------------------------------------------
    let (h, inter, sh_inter, ne, tk, nq, nkv, hd, vocab) = (64usize, 128usize, 64usize, 8usize, 2usize, 4usize, 2usize, 16usize, 64usize);
    let dir_bf16 = unique_tmp_dir("b1_live_gpu_moe_bf16");
    fs::write(
        dir_bf16.join("config.json"),
        format!(
            r#"{{
                "model_type": "gemma_moe_b1_test",
                "hidden_size": {h},
                "num_hidden_layers": 1,
                "num_attention_heads": {nq},
                "num_key_value_heads": {nkv},
                "head_dim": {hd},
                "intermediate_size": {inter},
                "num_experts": {ne},
                "num_experts_per_tok": {tk},
                "moe_intermediate_size": {inter},
                "shared_expert_intermediate_size": {sh_inter},
                "norm_topk_prob": true,
                "vocab_size": {vocab},
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "rope_scaling": {{"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 128}},
                "tie_word_embeddings": false
            }}"#
        ),
    )
    .unwrap();

    let mut owned_names: Vec<String> = Vec::new();
    let mut specs_data: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut push_bf16 = |name: String, shape: Vec<usize>, scale: f32| {
        let n: usize = shape.iter().product();
        let raw = bf16_bytes(&rand_vec(n, scale));
        specs_data.push((name, "BF16", shape, raw));
    };
    push_bf16("model.embed_tokens.weight".into(), vec![vocab, h], 0.2);
    push_bf16("model.norm.weight".into(), vec![h], 0.05);
    push_bf16("lm_head.weight".into(), vec![vocab, h], 0.1);
    push_bf16("model.layers.0.input_layernorm.weight".into(), vec![h], 0.05);
    push_bf16("model.layers.0.post_attention_layernorm.weight".into(), vec![h], 0.05);
    push_bf16("model.layers.0.self_attn.q_proj.weight".into(), vec![nq * hd, h], 0.08);
    push_bf16("model.layers.0.self_attn.k_proj.weight".into(), vec![nkv * hd, h], 0.08);
    push_bf16("model.layers.0.self_attn.v_proj.weight".into(), vec![nkv * hd, h], 0.08);
    push_bf16("model.layers.0.self_attn.o_proj.weight".into(), vec![h, nq * hd], 0.08);
    push_bf16("model.layers.0.mlp.gate.weight".into(), vec![ne, h], 0.15);
    for e in 0..ne {
        push_bf16(format!("model.layers.0.mlp.experts.{e}.gate_proj.weight"), vec![inter, h], 0.08);
        push_bf16(format!("model.layers.0.mlp.experts.{e}.up_proj.weight"), vec![inter, h], 0.08);
        push_bf16(format!("model.layers.0.mlp.experts.{e}.down_proj.weight"), vec![h, inter], 0.08);
    }
    push_bf16("model.layers.0.mlp.shared_expert.gate_proj.weight".into(), vec![sh_inter, h], 0.08);
    push_bf16("model.layers.0.mlp.shared_expert.up_proj.weight".into(), vec![sh_inter, h], 0.08);
    push_bf16("model.layers.0.mlp.shared_expert.down_proj.weight".into(), vec![h, sh_inter], 0.08);
    push_bf16("model.layers.0.mlp.shared_expert_gate.weight".into(), vec![1, h], 0.1);
    owned_names.extend(specs_data.iter().map(|x| x.0.clone()));
    let entries_ref: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = specs_data
        .iter()
        .enumerate()
        .map(|(i, (_, dt, sh, raw))| (owned_names[i].as_str(), *dt, sh.clone(), raw.clone()))
        .collect();
    write_safetensors_file(&dir_bf16.join("model.safetensors"), &entries_ref);

    let mut eng = BlockEngine::load(nv, &dir_bf16, 256).expect("BlockEngine::load BF16 MoE failed");
    assert_eq!(eng.cfg.norm_kind, cocoon_engine::blocks::RmsNormKind::UnitOffset);
    // Single-slot prefill + 2 decode steps (first captures CUDA graph B=1, second replays!)
    let prompt = [3u32, 7, 11, 19];
    let mut greedy = SampleSpec::default();
    greedy.want_logprobs = true;
    let t0 = eng.batch_prefill_chunk_sampled(0, &prompt, true, greedy, 0).unwrap().unwrap();
    let d1 = eng.batch_step_sampled(&[0], &[t0.token_id], &[greedy], &[1]).unwrap();
    let d2 = eng.batch_step_sampled(&[0], &[d1[0].token_id], &[greedy], &[2]).unwrap();
    assert!(d1[0].logprob.unwrap().is_finite() && d2[0].logprob.unwrap().is_finite());

    // 0-ULP Batch-Invariance check: run prompt in slot 2 alongside 3 noisy sibling slots at B=4!
    for sid in 0..4 {
        eng.batch_reset_slot(sid).unwrap();
    }
    let _ = eng.batch_prefill_chunk_sampled(0, &[1, 2, 3], false, greedy, 0).unwrap();
    let _ = eng.batch_prefill_chunk_sampled(1, &[5, 6, 7, 8, 9], false, greedy, 0).unwrap();
    let t0_b4 = eng.batch_prefill_chunk_sampled(2, &prompt, true, greedy, 0).unwrap().unwrap();
    let _ = eng.batch_prefill_chunk_sampled(3, &[13, 14], false, greedy, 0).unwrap();
    assert_eq!(t0_b4.token_id, t0.token_id, "prefill token mismatch");
    let b4_step1 = eng
        .batch_step_sampled(
            &[0, 1, 2, 3],
            &[4, 10, t0_b4.token_id, 15],
            &[greedy, greedy, greedy, greedy],
            &[1, 1, 1, 1],
        )
        .unwrap();
    assert_eq!(
        b4_step1[2].token_id, d1[0].token_id,
        "BF16 MoE B=4 slot-2 token must match B=1!"
    );
    assert_eq!(
        b4_step1[2].logprob.unwrap().to_bits(),
        d1[0].logprob.unwrap().to_bits(),
        "BF16 MoE B=4 slot-2 logprob must be 0-ULP identical to B=1!"
    );
    drop(eng);
    let _ = fs::remove_dir_all(&dir_bf16);

    // ------------------------------------------------------------------------
    // Case B: FP8-b128 Routed MoE (E=8, K=2, H=128, I=128) + Llama3 RoPE + 0-ULP B=1==B=4!
    // ------------------------------------------------------------------------
    let nv2 = CocoonNvBackend::init(0).unwrap();
    let (h2, inter2) = (128usize, 128usize);
    let dir_fp8 = unique_tmp_dir("b1_live_gpu_moe_fp8");
    fs::write(
        dir_fp8.join("config.json"),
        format!(
            r#"{{
                "model_type": "nova_fp8_moe_b1",
                "hidden_size": {h2},
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "intermediate_size": {inter2},
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": {inter2},
                "norm_topk_prob": true,
                "vocab_size": 64,
                "rms_norm_eps": 1e-6,
                "rope_theta": 500000.0,
                "rope_scaling": {{"rope_type": "llama3", "factor": 8.0, "original_max_position_embeddings": 8192}},
                "quantization_config": {{"quant_method": "fp8"}},
                "tie_word_embeddings": false
            }}"#
        ),
    )
    .unwrap();
    let mut fp8_data: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut push_bf16_2 = |dst: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>, name: String, shape: Vec<usize>, scale: f32| {
        let n: usize = shape.iter().product();
        dst.push((name, "BF16", shape, bf16_bytes(&rand_vec(n, scale))));
    };
    let push_fp8 = |dst: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>, name_base: String, rows: usize, cols: usize| {
        // Valid positive/negative E4M3FN byte values (non-NaN)
        let w: Vec<u8> = (0..rows * cols)
            .map(|i| {
                let sign = if (i * 7 + rows) % 2 == 0 { 0u8 } else { 0x80u8 };
                sign | (0x28 + ((i * 13 + cols) % 16) as u8)
            })
            .collect();
        let sr = rows.div_ceil(128);
        let sc = cols.div_ceil(128);
        let mut s_bytes = Vec::with_capacity(sr * sc * 4);
        for _ in 0..(sr * sc) {
            s_bytes.extend_from_slice(&0.05f32.to_le_bytes());
        }
        dst.push((format!("{name_base}.weight"), "F8_E4M3", vec![rows, cols], w));
        dst.push((format!("{name_base}.weight_scale_inv"), "F32", vec![sr, sc], s_bytes));
    };
    push_bf16_2(&mut fp8_data, "model.embed_tokens.weight".into(), vec![64, h2], 0.2);
    push_bf16_2(&mut fp8_data, "model.norm.weight".into(), vec![h2], 0.1);
    push_bf16_2(&mut fp8_data, "lm_head.weight".into(), vec![64, h2], 0.1);
    push_bf16_2(&mut fp8_data, "model.layers.0.input_layernorm.weight".into(), vec![h2], 0.1);
    push_bf16_2(&mut fp8_data, "model.layers.0.post_attention_layernorm.weight".into(), vec![h2], 0.1);
    push_fp8(&mut fp8_data, "model.layers.0.self_attn.q_proj".into(), 128, h2);
    push_fp8(&mut fp8_data, "model.layers.0.self_attn.k_proj".into(), 64, h2);
    push_fp8(&mut fp8_data, "model.layers.0.self_attn.v_proj".into(), 64, h2);
    push_fp8(&mut fp8_data, "model.layers.0.self_attn.o_proj".into(), h2, 128);
    push_bf16_2(&mut fp8_data, "model.layers.0.mlp.gate.weight".into(), vec![8, h2], 0.15);
    for e in 0..8 {
        push_fp8(&mut fp8_data, format!("model.layers.0.mlp.experts.{e}.gate_proj"), inter2, h2);
        push_fp8(&mut fp8_data, format!("model.layers.0.mlp.experts.{e}.up_proj"), inter2, h2);
        push_fp8(&mut fp8_data, format!("model.layers.0.mlp.experts.{e}.down_proj"), h2, inter2);
    }
    let fp8_names: Vec<String> = fp8_data.iter().map(|x| x.0.clone()).collect();
    let fp8_ref: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = fp8_data
        .iter()
        .enumerate()
        .map(|(i, (_, dt, sh, raw))| (fp8_names[i].as_str(), *dt, sh.clone(), raw.clone()))
        .collect();
    write_safetensors_file(&dir_fp8.join("model.safetensors"), &fp8_ref);

    let mut eng_fp8 = BlockEngine::load(nv2, &dir_fp8, 256).expect("BlockEngine::load FP8 MoE failed");
    let fp8_t0 = eng_fp8.batch_prefill_chunk_sampled(0, &[2, 5, 9], true, greedy, 0).unwrap().unwrap();
    let fp8_b1 = eng_fp8.batch_step_sampled(&[0], &[fp8_t0.token_id], &[greedy], &[1]).unwrap();
    for sid in 0..4 {
        eng_fp8.batch_reset_slot(sid).unwrap();
    }
    let _ = eng_fp8.batch_prefill_chunk_sampled(0, &[1, 3], false, greedy, 0).unwrap();
    let fp8_t0_s1 = eng_fp8.batch_prefill_chunk_sampled(1, &[2, 5, 9], true, greedy, 0).unwrap().unwrap();
    let _ = eng_fp8.batch_prefill_chunk_sampled(2, &[4, 6, 8, 10], false, greedy, 0).unwrap();
    let _ = eng_fp8.batch_prefill_chunk_sampled(3, &[7], false, greedy, 0).unwrap();
    let fp8_b4 = eng_fp8
        .batch_step_sampled(
            &[0, 1, 2, 3],
            &[11, fp8_t0_s1.token_id, 12, 13],
            &[greedy, greedy, greedy, greedy],
            &[1, 1, 1, 1],
        )
        .unwrap();
    assert_eq!(fp8_b4[1].token_id, fp8_b1[0].token_id);
    assert_eq!(
        fp8_b4[1].logprob.unwrap().to_bits(),
        fp8_b1[0].logprob.unwrap().to_bits(),
        "FP8-b128 MoE B=4 slot-1 logprob must be 0-ULP identical to B=1!"
    );
    drop(eng_fp8);
    let _ = fs::remove_dir_all(&dir_fp8);

    // ------------------------------------------------------------------------
    // Case C: Hybrid GDN (Chunkwise WY-64 m=16 prefill!) + Dense GQA BF16
    // ------------------------------------------------------------------------
    let nv3 = CocoonNvBackend::init(0).unwrap();
    let dir_gdn = unique_tmp_dir("b1_live_gpu_gdn_wy64");
    let (hg, nk, nv_h, dk, dv) = (128usize, 2usize, 4usize, 128usize, 128usize);
    let qkv_d = nk * dk * 2 + nv_h * dv; // 1024
    let v_d = nv_h * dv; // 512
    fs::write(
        dir_gdn.join("config.json"),
        format!(
            r#"{{
                "model_type": "nova_gdn_wy64_b1",
                "hidden_size": {hg},
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "intermediate_size": 256,
                "linear_num_key_heads": {nk},
                "linear_num_value_heads": {nv_h},
                "linear_key_head_dim": {dk},
                "linear_value_head_dim": {dv},
                "linear_conv_kernel_dim": 4,
                "layer_types": ["linear_attention", "full_attention"],
                "vocab_size": 64,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "tie_word_embeddings": false
            }}"#
        ),
    )
    .unwrap();
    let mut gdn_data: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut push_g = |name: String, shape: Vec<usize>, scale: f32| {
        let n: usize = shape.iter().product();
        gdn_data.push((name, "BF16", shape, bf16_bytes(&rand_vec(n, scale))));
    };
    push_g("model.embed_tokens.weight".into(), vec![64, hg], 0.2);
    push_g("model.norm.weight".into(), vec![hg], 0.1);
    push_g("lm_head.weight".into(), vec![64, hg], 0.1);
    // Layer 0: GDN linear attention
    push_g("model.layers.0.input_layernorm.weight".into(), vec![hg], 0.1);
    push_g("model.layers.0.post_attention_layernorm.weight".into(), vec![hg], 0.1);
    push_g("model.layers.0.linear_attn.in_proj_qkv.weight".into(), vec![qkv_d, hg], 0.05);
    push_g("model.layers.0.linear_attn.in_proj_z.weight".into(), vec![v_d, hg], 0.05);
    push_g("model.layers.0.linear_attn.in_proj_a.weight".into(), vec![nv_h, hg], 0.05);
    push_g("model.layers.0.linear_attn.in_proj_b.weight".into(), vec![nv_h, hg], 0.05);
    push_g("model.layers.0.linear_attn.conv1d.weight".into(), vec![qkv_d, 1, 4], 0.1);
    push_g("model.layers.0.linear_attn.A_log".into(), vec![nv_h], 0.5);
    push_g("model.layers.0.linear_attn.dt_bias".into(), vec![nv_h], 0.1);
    push_g("model.layers.0.linear_attn.norm.weight".into(), vec![dv], 0.5);
    push_g("model.layers.0.linear_attn.out_proj.weight".into(), vec![hg, v_d], 0.05);
    push_g("model.layers.0.mlp.gate_proj.weight".into(), vec![256, hg], 0.05);
    push_g("model.layers.0.mlp.up_proj.weight".into(), vec![256, hg], 0.05);
    push_g("model.layers.0.mlp.down_proj.weight".into(), vec![hg, 256], 0.05);
    // Layer 1: Dense GQA
    push_g("model.layers.1.input_layernorm.weight".into(), vec![hg], 0.1);
    push_g("model.layers.1.post_attention_layernorm.weight".into(), vec![hg], 0.1);
    push_g("model.layers.1.self_attn.q_proj.weight".into(), vec![128, hg], 0.05);
    push_g("model.layers.1.self_attn.k_proj.weight".into(), vec![64, hg], 0.05);
    push_g("model.layers.1.self_attn.v_proj.weight".into(), vec![64, hg], 0.05);
    push_g("model.layers.1.self_attn.o_proj.weight".into(), vec![hg, 128], 0.05);
    push_g("model.layers.1.mlp.gate_proj.weight".into(), vec![256, hg], 0.05);
    push_g("model.layers.1.mlp.up_proj.weight".into(), vec![256, hg], 0.05);
    push_g("model.layers.1.mlp.down_proj.weight".into(), vec![hg, 256], 0.05);
    let gdn_names: Vec<String> = gdn_data.iter().map(|x| x.0.clone()).collect();
    let gdn_ref: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = gdn_data
        .iter()
        .enumerate()
        .map(|(i, (_, dt, sh, raw))| (gdn_names[i].as_str(), *dt, sh.clone(), raw.clone()))
        .collect();
    write_safetensors_file(&dir_gdn.join("model.safetensors"), &gdn_ref);

    let mut eng_gdn = BlockEngine::load(nv3, &dir_gdn, 256).expect("BlockEngine::load GDN WY64 failed");
    let long_prompt: Vec<u32> = (0..16u32).map(|i| (i * 3 + 1) % 64).collect();
    // Run m=16 Chunkwise WY-64 prefill in one chunk!
    let logits_wy = eng_gdn.eval_next_token_logits(&long_prompt).expect("GDN WY64 m=16 prefill failed");
    assert_eq!(logits_wy.len(), 64);
    assert!(logits_wy.iter().all(|v| v.is_finite()), "GDN WY64 produced non-finite logits");
    // Compare against 16 sequential m=1 steps to prove exact Chunkwise WY-64 numerical parity!
    eng_gdn.batch_reset_slot(0).unwrap();
    let mut last_seq_tok = None;
    for (idx, &tok) in long_prompt.iter().enumerate() {
        let is_last = idx + 1 == long_prompt.len();
        last_seq_tok = eng_gdn
            .batch_prefill_chunk_sampled(0, &[tok], is_last, greedy, 0)
            .unwrap();
    }
    let wy_argmax = logits_wy
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    assert_eq!(
        wy_argmax,
        last_seq_tok.unwrap().token_id,
        "GDN Chunkwise WY-64 m=16 argmax must match sequential m=1 stepping!"
    );
    drop(eng_gdn);
    let _ = fs::remove_dir_all(&dir_gdn);
}

#[test]
fn sprint2_b2_mla_dsa_grouped_sigmoid_cpu_validation_and_preemption() {
    use cocoon_engine::blocks::block_engine::BlockMoeScoring;
    use cocoon_engine::blocks::BlockEngine;

    // 1. GLM-5.3-Flash style config (MLA + Decoupled DSA + first_k_dense_replace + Grouped Sigmoid MoE + YaRN)
    let glm_json = r#"{
        "model_type": "glm_moe_dsa",
        "hidden_size": 32,
        "intermediate_size": 64,
        "moe_intermediate_size": 32,
        "num_hidden_layers": 2,
        "first_k_dense_replace": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "q_lora_rank": 16,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 8,
        "v_head_dim": 8,
        "rope_interleave": true,
        "index_n_heads": 4,
        "index_head_dim": 16,
        "index_topk": 4,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "n_group": 4,
        "topk_group": 2,
        "scoring_func": "sigmoid",
        "norm_topk_prob": true,
        "routed_scaling_factor": 2.5,
        "vocab_size": 48,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 64,
            "mscale": 1.0,
            "mscale_all_dim": 1.0
        }
    }"#;
    let cfg = BlockModelConfig::from_json_str(glm_json, QuantScheme::Bf16).expect("parse GLM-5 B2");
    assert!(cfg.has_mla() && cfg.has_dsa());
    assert_eq!(cfg.moe_scoring, BlockMoeScoring::Sigmoid);
    assert_eq!(cfg.shared_expert_intermediate_size, 32);
    let spec = cfg.to_model_spec();
    assert!(matches!(spec.layers[0].ffn, LayerFfnKind::DenseSwiGlu { intermediate_size: 64 }));
    assert!(matches!(
        spec.layers[1].ffn,
        LayerFfnKind::RoutedMoe { num_experts: 8, top_k: 2, intermediate_size: 32, has_shared: true }
    ));
    let plan = BlockExecutionPlan::from_spec(&spec, &cfg).expect("plan GLM-5 B2");
    assert_eq!(plan.num_mla_layers, 2);
    assert!(plan.has_dsa);
    BlockEngine::validate_gpu_support(&cfg, &spec).expect("validate GLM-5 B2 GPU support");

    // 2. CPU f64 uncompressed reference: B=1 == B=4 invariance + bit-exact preemption across DSA active regime (seq > 4)
    let model = CpuBlockModel::synthetic_deterministic(cfg, 0xB2_0001);
    let prompt: Vec<u32> = vec![1, 5, 9, 13, 17, 21, 25, 29, 33]; // len=9 > index_topk=4
    let mut s_ref = CpuBlockSession::new(&model, 4, 128, 16).unwrap();
    let r0 = s_ref.batch_alloc_slot().unwrap();
    let l0 = s_ref.prefill_slot(r0, &prompt).unwrap();
    let t0 = CpuBlockSession::argmax(&l0);
    let l1 = s_ref.decode_batch(&[r0], &[t0]).unwrap()[0].clone();
    let t1 = CpuBlockSession::argmax(&l1);
    let l2 = s_ref.decode_batch(&[r0], &[t1]).unwrap()[0].clone();

    let mut s_pre = CpuBlockSession::new(&model, 2, 128, 16).unwrap();
    let p0 = s_pre.batch_alloc_slot().unwrap();
    assert_eq!(s_pre.prefill_slot(p0, &prompt).unwrap(), l0);
    assert_eq!(s_pre.decode_batch(&[p0], &[t0]).unwrap()[0], l1);
    let snap = s_pre.batch_save_slot_to_ram(p0).unwrap().unwrap();
    s_pre.batch_free_slot(p0);
    let junk = s_pre.batch_alloc_slot().unwrap();
    let _ = s_pre.prefill_slot(junk, &[2, 4, 6, 8, 10, 12]).unwrap();
    s_pre.batch_free_slot(junk);
    let r1 = s_pre.batch_alloc_slot().unwrap();
    assert!(s_pre.batch_restore_slot_from_ram(r1, &snap).unwrap());
    assert_eq!(
        s_pre.decode_batch(&[r1], &[t1]).unwrap()[0],
        l2,
        "B2 MLA+DSA+GroupedSigmoidMoE CPU preemption must be bit-exact"
    );

    // 3. Fail-closed negative checks: DeepSeek-V4.1 Engram stays excluded; out-of-bounds B2 dims fail closed
    assert!(BlockModelConfig::from_json_str(
        r#"{"model_type":"deepseek_v4","hidden_size":64,"num_hidden_layers":1,"num_attention_heads":4,"vocab_size":64}"#,
        QuantScheme::Bf16
    ).is_err());
    assert!(BlockModelConfig::from_json_str(
        r#"{"model_type":"deepseek_v3","hidden_size":64,"num_hidden_layers":1,"num_attention_heads":4,"kv_lora_rank":32,"vocab_size":64}"#,
        QuantScheme::Bf16
    ).is_err());
    let oob_mla = BlockModelConfig::from_json_str(
        r#"{"model_type":"glm_moe_dsa","hidden_size":64,"num_hidden_layers":1,"num_attention_heads":4,"kv_lora_rank":2048,"qk_nope_head_dim":32,"qk_rope_head_dim":16,"v_head_dim":32,"vocab_size":64}"#,
        QuantScheme::Bf16
    ).unwrap();
    assert!(BlockEngine::validate_gpu_support(&oob_mla, &oob_mla.to_model_spec()).is_err());
    let oob_dsa = BlockModelConfig::from_json_str(
        r#"{"model_type":"glm_moe_dsa","hidden_size":64,"num_hidden_layers":1,"num_attention_heads":4,"kv_lora_rank":64,"qk_nope_head_dim":32,"qk_rope_head_dim":16,"v_head_dim":32,"index_n_heads":4,"index_head_dim":32,"index_topk":4096,"vocab_size":64}"#,
        QuantScheme::Bf16
    ).unwrap();
    assert!(BlockEngine::validate_gpu_support(&oob_dsa, &oob_dsa.to_model_spec()).is_err());
    let oob_grp = BlockModelConfig::from_json_str(
        r#"{"model_type":"deepseek_v3","hidden_size":64,"num_hidden_layers":1,"num_attention_heads":4,"kv_lora_rank":64,"qk_nope_head_dim":32,"qk_rope_head_dim":16,"v_head_dim":32,"n_routed_experts":64,"num_experts_per_tok":8,"n_group":64,"topk_group":4,"scoring_func":"sigmoid","vocab_size":64}"#,
        QuantScheme::Bf16
    ).unwrap();
    assert!(BlockEngine::validate_gpu_support(&oob_grp, &oob_grp.to_model_spec()).is_err());
}

#[test]
fn sprint2_b2_live_gpu_mla_dsa_grouped_sigmoid_parity_bi_preempt_prefix_and_graphs() {
    use cocoon_engine::blocks::BlockEngine;
    use cocoon_engine::sampling::SampleSpec;
    use cocoon_nv::CocoonNvBackend;

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-30)
    }

    let Ok(nv) = CocoonNvBackend::init(0) else {
        if std::env::var("COCOON_REQUIRE_GPU").ok().as_deref() == Some("1") {
            panic!("COCOON_REQUIRE_GPU=1 set but CUDA unavailable");
        }
        eprintln!("[gpu-test-skip] sprint2_b2_live_gpu_mla_dsa_grouped_sigmoid_parity_bi_preempt_prefix_and_graphs");
        return;
    };
    assert!(
        nv.fn_blocks_mla_paged_attn_split.is_some()
            && nv.fn_blocks_dsa_topk_select.is_some()
            && nv.fn_blocks_moe_router_grouped_sigmoid_topk.is_some(),
        "ptx_blocks_mla_b2 must load cleanly on SM80+ GPU"
    );

    let mut greedy = SampleSpec::default();
    greedy.want_logprobs = true;

    // ------------------------------------------------------------------------
    // Case A: DeepSeek-V3 / Kimi-K2 Absorbed Latent MLA + YaRN RoPE +
    //         first_k_dense_replace=1 + Grouped Sigmoid+Bias MoE (E=8, K=2, G=4, KG=2) + shared_experts
    // ------------------------------------------------------------------------
    let dsv3_json = r#"{
        "model_type": "deepseek_v3",
        "hidden_size": 64,
        "intermediate_size": 128,
        "moe_intermediate_size": 64,
        "num_hidden_layers": 2,
        "first_k_dense_replace": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "q_lora_rank": 32,
        "kv_lora_rank": 32,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 16,
        "v_head_dim": 16,
        "rope_interleave": true,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "n_group": 4,
        "topk_group": 2,
        "scoring_func": "sigmoid",
        "norm_topk_prob": true,
        "routed_scaling_factor": 2.5,
        "vocab_size": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 64,
            "mscale": 1.0,
            "mscale_all_dim": 1.0
        },
        "tie_word_embeddings": false
    }"#;
    let cfg_a = BlockModelConfig::from_json_str(dsv3_json, QuantScheme::Bf16).unwrap();
    let cpu_a = CpuBlockModel::synthetic_deterministic(cfg_a, 0xB2_AA01);
    let dir_a = unique_tmp_dir("b2_live_gpu_mla_dsv3");
    cpu_a.write_safetensors_dir(&dir_a).unwrap();

    let prompt_a: Vec<u32> = vec![3, 11, 19, 27, 35, 43, 51, 7, 15];
    let mut cpu_sess_a = CpuBlockSession::new(&cpu_a, 2, 256, 16).unwrap();
    let cs0 = cpu_sess_a.batch_alloc_slot().unwrap();
    let cpu_logits_a = cpu_sess_a.prefill_slot(cs0, &prompt_a).unwrap();
    let cpu_tok0_a = CpuBlockSession::argmax(&cpu_logits_a);
    let cpu_dec1_a = cpu_sess_a.decode_batch(&[cs0], &[cpu_tok0_a]).unwrap()[0].clone();
    let cpu_tok1_a = CpuBlockSession::argmax(&cpu_dec1_a);

    let mut eng_a = BlockEngine::load(nv, &dir_a, 256).expect("BlockEngine::load B2 MLA failed");
    let prof_a = eng_a.numeric_profile();
    assert_eq!(prof_a.kernel_family_attn, "block_mla_paged_bf16");
    assert_eq!(prof_a.kernel_family_moe, "blocks_moe_grouped_sigmoid_bf16");
    assert_eq!(prof_a.kv_dtype, "bf16_latent_paged_64");
    assert_eq!(prof_a.kv_splits, 16);
    assert_eq!(prof_a.indexer_dtype, "none");

    // 1. Exact uncompressed f64 CPU vs GPU Absorbed MLA numerical parity
    let gpu_logits_a = eng_a.eval_next_token_logits(&prompt_a).unwrap();
    let cos_a = cosine_sim(&cpu_logits_a, &gpu_logits_a);
    let gpu_tok0_a = CpuBlockSession::argmax(&gpu_logits_a);
    eprintln!("[B2-GPU-MLA] DeepSeek-V3/Kimi-K2 parity: cos={cos_a:.6} cpu_tok={cpu_tok0_a} gpu_tok={gpu_tok0_a}");
    assert!(cos_a >= 0.9995, "GPU Absorbed MLA must match uncompressed f64 CPU ref (cos={cos_a})");
    assert_eq!(gpu_tok0_a, cpu_tok0_a, "GPU Absorbed MLA argmax must match CPU reference");

    // 2. Decode with CUDA Graph capture (step 1) & replay (step 2)
    eng_a.batch_reset_slot(0).unwrap();
    let t0_a = eng_a.batch_prefill_chunk_sampled(0, &prompt_a, true, greedy, 0).unwrap().unwrap();
    assert_eq!(t0_a.token_id, cpu_tok0_a);
    let d1_a = eng_a.batch_step_sampled(&[0], &[t0_a.token_id], &[greedy], &[1]).unwrap();
    let d2_a = eng_a.batch_step_sampled(&[0], &[d1_a[0].token_id], &[greedy], &[2]).unwrap();
    assert_eq!(d1_a[0].token_id, cpu_tok1_a, "MLA decode step 1 argmax must match CPU reference");

    // 3. 0-ULP B=1 == B=4 Batch Invariance (with CUDA Graph capture at B=4)
    for sid in 0..4 {
        eng_a.batch_reset_slot(sid).unwrap();
    }
    let _ = eng_a.batch_prefill_chunk_sampled(0, &[1, 2, 3], false, greedy, 0).unwrap();
    let _ = eng_a.batch_prefill_chunk_sampled(1, &[5, 6, 7, 8, 9], false, greedy, 0).unwrap();
    let t0_b4 = eng_a.batch_prefill_chunk_sampled(2, &prompt_a, true, greedy, 0).unwrap().unwrap();
    let _ = eng_a.batch_prefill_chunk_sampled(3, &[13, 14], false, greedy, 0).unwrap();
    let b4_s1 = eng_a
        .batch_step_sampled(&[0, 1, 2, 3], &[4, 10, t0_b4.token_id, 15], &[greedy; 4], &[1; 4])
        .unwrap();
    assert_eq!(b4_s1[2].token_id, d1_a[0].token_id);
    assert_eq!(
        b4_s1[2].logprob.unwrap().to_bits(),
        d1_a[0].logprob.unwrap().to_bits(),
        "B2 MLA+GroupedSigmoidMoE B=4 must be 0-ULP identical to B=1"
    );

    // 4. 0-ULP Preemption Save/Restore on Latent KV Pool
    eng_a.batch_reset_slot(0).unwrap();
    let pt0 = eng_a.batch_prefill_chunk_sampled(0, &prompt_a, true, greedy, 0).unwrap().unwrap();
    let pd1 = eng_a.batch_step_sampled(&[0], &[pt0.token_id], &[greedy], &[1]).unwrap();
    let snap_a = eng_a.batch_save_slot_to_ram(0).unwrap().unwrap();
    eng_a.batch_free_slot(0);
    // Clobber physical blocks with unrelated prompt
    let _ = eng_a.batch_prefill_chunk_sampled(0, &[60, 61, 62, 63, 59, 58, 57], true, greedy, 0).unwrap();
    eng_a.batch_free_slot(0);
    assert!(eng_a.batch_restore_slot_from_ram(0, &snap_a).unwrap());
    let pd2 = eng_a.batch_step_sampled(&[0], &[pd1[0].token_id], &[greedy], &[2]).unwrap();
    assert_eq!(pd2[0].token_id, d2_a[0].token_id);
    assert_eq!(
        pd2[0].logprob.unwrap().to_bits(),
        d2_a[0].logprob.unwrap().to_bits(),
        "B2 MLA preemption save/restore must be 0-ULP identical"
    );

    // 5. 0-ULP Zero-Copy PrefixCache Warm == Cold (70-token prompt -> 64-token latent block reused)
    assert!(eng_a.supports_prefix_cache());
    eng_a.reset_prefix_cache();
    let long_p: Vec<u32> = (0..70u32).map(|i| (i * 5 + 1) % 64).collect();
    eng_a.batch_reset_slot(0).unwrap();
    let cold_t = eng_a.batch_prefill_chunk_sampled(0, &long_p, true, greedy, 0).unwrap().unwrap();
    let cold_d = eng_a.batch_step_sampled(&[0], &[cold_t.token_id], &[greedy], &[1]).unwrap();
    eng_a.batch_reset_slot(1).unwrap();
    let restored = eng_a.batch_try_restore_prefix(1, &long_p).unwrap();
    assert_eq!(restored, 64, "MLA PrefixCache must restore 64-token latent block zero-copy");
    let warm_t = eng_a
        .batch_prefill_chunk_sampled(1, &long_p[restored..], true, greedy, 0)
        .unwrap()
        .unwrap();
    let warm_d = eng_a.batch_step_sampled(&[1], &[warm_t.token_id], &[greedy], &[1]).unwrap();
    assert_eq!(
        warm_t.logprob.unwrap().to_bits(),
        cold_t.logprob.unwrap().to_bits(),
        "B2 MLA PrefixCache Warm prefill must be 0-ULP identical to Cold"
    );
    assert_eq!(
        warm_d[0].logprob.unwrap().to_bits(),
        cold_d[0].logprob.unwrap().to_bits(),
        "B2 MLA PrefixCache Warm decode must be 0-ULP identical to Cold"
    );
    drop(eng_a);
    let _ = fs::remove_dir_all(&dir_a);

    // ------------------------------------------------------------------------
    // Case B: GLM-5.3-Flash / DeepSeek-V3.2 Absorbed MLA + Active Decoupled DSA
    //         (index_n_heads=4, index_head_dim=32, index_topk=4, split-half RoPE) +
    //         Grouped Sigmoid+Bias MoE -> verify BOTH dense short-circuit (seq=3 <= 4)
    //         AND active sparse DSA (seq=10 > 4) vs exact uncompressed f64 CPU ref!
    // ------------------------------------------------------------------------
    let nv2 = CocoonNvBackend::init(0).unwrap();
    let glm_json = r#"{
        "model_type": "glm_moe_dsa",
        "hidden_size": 64,
        "intermediate_size": 128,
        "moe_intermediate_size": 64,
        "num_hidden_layers": 2,
        "first_k_dense_replace": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "q_lora_rank": 32,
        "kv_lora_rank": 32,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 16,
        "v_head_dim": 16,
        "rope_interleave": false,
        "index_n_heads": 4,
        "index_head_dim": 32,
        "index_topk": 4,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "n_group": 1,
        "topk_group": 1,
        "scoring_func": "sigmoid",
        "norm_topk_prob": true,
        "routed_scaling_factor": 2.0,
        "vocab_size": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false
    }"#;
    let cfg_b = BlockModelConfig::from_json_str(glm_json, QuantScheme::Bf16).unwrap();
    let cpu_b = CpuBlockModel::synthetic_deterministic(cfg_b, 0xB2_BB02);
    let dir_b = unique_tmp_dir("b2_live_gpu_mla_dsa_glm5");
    cpu_b.write_safetensors_dir(&dir_b).unwrap();

    let mut eng_b = BlockEngine::load(nv2, &dir_b, 256).expect("BlockEngine::load B2 MLA+DSA failed");
    let prof_b = eng_b.numeric_profile();
    assert_eq!(prof_b.kernel_family_attn, "block_mla_dsa_paged_bf16");
    assert_eq!(prof_b.indexer_dtype, "dsa_bf16_topk");

    // Regime 1: Short prompt (len=3 <= index_topk=4 -> dense short-circuit)
    let short_b: Vec<u32> = vec![2, 14, 28];
    let mut cs_short = CpuBlockSession::new(&cpu_b, 2, 256, 16).unwrap();
    let s_sh = cs_short.batch_alloc_slot().unwrap();
    let cpu_sh = cs_short.prefill_slot(s_sh, &short_b).unwrap();
    let gpu_sh = eng_b.eval_next_token_logits(&short_b).unwrap();
    let cos_sh = cosine_sim(&cpu_sh, &gpu_sh);
    eprintln!("[B2-GPU-DSA] Short-circuit (seq=3<=4) parity: cos={cos_sh:.6}");
    assert!(cos_sh >= 0.9995, "DSA short-circuit parity failed: cos={cos_sh}");

    // Regime 2: Active sparse DSA (len=10 > index_topk=4 -> Lightning Indexer + Top-4 + bitonic sort!)
    let prompt_b: Vec<u32> = vec![1, 6, 12, 18, 24, 30, 36, 42, 48, 54];
    let mut cs_b = CpuBlockSession::new(&cpu_b, 2, 256, 16).unwrap();
    let sb0 = cs_b.batch_alloc_slot().unwrap();
    let cpu_logits_b = cs_b.prefill_slot(sb0, &prompt_b).unwrap();
    let cpu_tok0_b = CpuBlockSession::argmax(&cpu_logits_b);
    let cpu_dec1_b = cs_b.decode_batch(&[sb0], &[cpu_tok0_b]).unwrap()[0].clone();
    let cpu_tok1_b = CpuBlockSession::argmax(&cpu_dec1_b);

    let gpu_logits_b = eng_b.eval_next_token_logits(&prompt_b).unwrap();
    let cos_b = cosine_sim(&cpu_logits_b, &gpu_logits_b);
    let gpu_tok0_b = CpuBlockSession::argmax(&gpu_logits_b);
    eprintln!("[B2-GPU-DSA] Active Top-4 (seq=10>4) parity: cos={cos_b:.6} cpu_tok={cpu_tok0_b} gpu_tok={gpu_tok0_b}");
    assert!(cos_b >= 0.9990, "GPU Active Decoupled DSA parity failed: cos={cos_b}");
    assert_eq!(gpu_tok0_b, cpu_tok0_b, "GPU Active Decoupled DSA argmax must match CPU reference");

    // Active DSA decode + 0-ULP B=1==B=4 + 0-ULP Preemption (verifies both latent & DSA key pools!)
    eng_b.batch_reset_slot(0).unwrap();
    let bt0 = eng_b.batch_prefill_chunk_sampled(0, &prompt_b, true, greedy, 0).unwrap().unwrap();
    let bd1 = eng_b.batch_step_sampled(&[0], &[bt0.token_id], &[greedy], &[1]).unwrap();
    let bd2 = eng_b.batch_step_sampled(&[0], &[bd1[0].token_id], &[greedy], &[2]).unwrap();
    assert_eq!(bd1[0].token_id, cpu_tok1_b, "Active DSA decode step 1 argmax must match CPU ref");

    for sid in 0..4 {
        eng_b.batch_reset_slot(sid).unwrap();
    }
    let _ = eng_b.batch_prefill_chunk_sampled(0, &[1, 2, 3, 4, 5, 6], false, greedy, 0).unwrap();
    let bt0_b4 = eng_b.batch_prefill_chunk_sampled(1, &prompt_b, true, greedy, 0).unwrap().unwrap();
    let _ = eng_b.batch_prefill_chunk_sampled(2, &[9, 10], false, greedy, 0).unwrap();
    let _ = eng_b.batch_prefill_chunk_sampled(3, &[20, 21, 22, 23, 24, 25, 26], false, greedy, 0).unwrap();
    let b4_dsa = eng_b
        .batch_step_sampled(&[0, 1, 2, 3], &[7, bt0_b4.token_id, 11, 27], &[greedy; 4], &[1; 4])
        .unwrap();
    assert_eq!(
        b4_dsa[1].logprob.unwrap().to_bits(),
        bd1[0].logprob.unwrap().to_bits(),
        "Active Decoupled DSA B=4 must be 0-ULP identical to B=1"
    );

    eng_b.batch_reset_slot(0).unwrap();
    let pt0_b = eng_b.batch_prefill_chunk_sampled(0, &prompt_b, true, greedy, 0).unwrap().unwrap();
    let pd1_b = eng_b.batch_step_sampled(&[0], &[pt0_b.token_id], &[greedy], &[1]).unwrap();
    let snap_b = eng_b.batch_save_slot_to_ram(0).unwrap().unwrap();
    eng_b.batch_free_slot(0);
    let _ = eng_b.batch_prefill_chunk_sampled(0, &[60, 59, 58, 57, 56, 55, 54], true, greedy, 0).unwrap();
    eng_b.batch_free_slot(0);
    assert!(eng_b.batch_restore_slot_from_ram(0, &snap_b).unwrap());
    let pd2_b = eng_b.batch_step_sampled(&[0], &[pd1_b[0].token_id], &[greedy], &[2]).unwrap();
    assert_eq!(
        pd2_b[0].logprob.unwrap().to_bits(),
        bd2[0].logprob.unwrap().to_bits(),
        "Active Decoupled DSA preemption save/restore must be 0-ULP identical"
    );
    drop(eng_b);
    let _ = fs::remove_dir_all(&dir_b);
}

#[test]
fn sprint2_b3_gemma4_moe_ple_kv_sharing_cpu_and_fail_closed() {
    use cocoon_engine::blocks::block_engine::BlockLayerRoute;
    use cocoon_engine::blocks::{BlockEngine, RmsNormKind};
    use cocoon_engine::gemma4::Gemma4Config;

    // 1. Flagship Gemma4Config::is_gemma4_dir routing split:
    //    dense Gemma-4 -> flagship L0; MoE / PLE / KV-shared -> BlockEngine B3 (L1)
    let dir_dense = unique_tmp_dir("b3_route_dense");
    fs::write(
        dir_dense.join("config.json"),
        r#"{"model_type":"gemma4_text","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"vocab_size":64}"#,
    )
    .unwrap();
    assert!(Gemma4Config::is_gemma4_dir(&dir_dense), "Dense Gemma-4 must stay on flagship Gemma4Engine");
    let _ = fs::remove_dir_all(&dir_dense);

    for (tag, extra) in [
        ("moe", r#","enable_moe_block":true,"num_experts":8,"top_k_experts":2"#),
        ("ple", r#","hidden_size_per_layer_input":32,"vocab_size_per_layer_input":64"#),
        ("kvs", r#","num_kv_shared_layers":1"#),
    ] {
        let d = unique_tmp_dir(&format!("b3_route_{tag}"));
        fs::write(
            d.join("config.json"),
            format!(r#"{{"model_type":"gemma4_text","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"vocab_size":64{extra}}}"#),
        )
        .unwrap();
        assert!(!Gemma4Config::is_gemma4_dir(&d), "Gemma-4 {tag} must defer to BlockEngine B3");
        let _ = fs::remove_dir_all(&d);
    }

    // 2. Gemma-4-E4B config parsing + Standard RMSNorm (NOT UnitOffset) + KV-sharing physical pool savings
    let e4b_json = r#"{
        "model_type": "gemma4_text",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_global_key_value_heads": 1,
        "head_dim": 64,
        "global_head_dim": 128,
        "attention_k_eq_v": true,
        "sliding_window": 4,
        "num_kv_shared_layers": 2,
        "use_double_wide_mlp": true,
        "hidden_size_per_layer_input": 16,
        "vocab_size_per_layer_input": 48,
        "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25}
        },
        "hidden_activation": "gelu_pytorch_tanh",
        "final_logit_softcapping": 30.0,
        "vocab_size": 48,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true
    }"#;
    let cfg = BlockModelConfig::from_json_str(e4b_json, QuantScheme::Bf16).expect("parse Gemma-4 E4B");
    assert_eq!(cfg.norm_kind, RmsNormKind::Standard, "Gemma-4 uses direct Standard RMSNorm (not 1+w)");
    assert!(cfg.use_v_norm && cfg.attn_scale_one && cfg.has_layer_scalar && cfg.has_ple());
    assert_eq!(cfg.layer_dense_intermediate(0), 64);
    assert_eq!(cfg.layer_dense_intermediate(2), 128, "use_double_wide_mlp must double shared-layer dense MLP");
    let spec = cfg.to_model_spec();
    let plan = BlockExecutionPlan::from_spec(&spec, &cfg).expect("plan Gemma-4 E4B");
    assert_eq!(plan.num_attn_layers, 2, "4 layers with 2 KV-shared layers must allocate only 2 physical KV pools");
    assert!(matches!(plan.routes[0], BlockLayerRoute::Attention { attn_idx: 0, kv_shared: false, is_full: false, head_dim: 64, nkv: 2, .. }));
    assert!(matches!(plan.routes[1], BlockLayerRoute::Attention { attn_idx: 1, kv_shared: false, is_full: true, head_dim: 128, nkv: 1, .. }));
    assert!(matches!(plan.routes[2], BlockLayerRoute::Attention { attn_idx: 0, kv_shared: true, is_full: false, head_dim: 64, nkv: 2, .. }));
    assert!(matches!(plan.routes[3], BlockLayerRoute::Attention { attn_idx: 1, kv_shared: true, is_full: true, head_dim: 128, nkv: 1, .. }));
    BlockEngine::validate_gpu_support(&cfg, &spec).expect("validate Gemma-4 E4B GPU support");

    // 3. Exact f64 CPU preemption on PLE + KV-sharing + heterogeneous head_dim
    let model = CpuBlockModel::synthetic_deterministic(cfg, 0xB3_0001);
    let prompt: Vec<u32> = vec![1, 5, 9, 13, 17, 21, 25];
    let mut s_ref = CpuBlockSession::new(&model, 2, 128, 16).unwrap();
    let r0 = s_ref.batch_alloc_slot().unwrap();
    let l0 = s_ref.prefill_slot(r0, &prompt).unwrap();
    let t0 = CpuBlockSession::argmax(&l0);
    let l1 = s_ref.decode_batch(&[r0], &[t0]).unwrap()[0].clone();
    let t1 = CpuBlockSession::argmax(&l1);
    let l2 = s_ref.decode_batch(&[r0], &[t1]).unwrap()[0].clone();

    let mut s_pre = CpuBlockSession::new(&model, 2, 128, 16).unwrap();
    let p0 = s_pre.batch_alloc_slot().unwrap();
    assert_eq!(s_pre.prefill_slot(p0, &prompt).unwrap(), l0);
    assert_eq!(s_pre.decode_batch(&[p0], &[t0]).unwrap()[0], l1);
    let snap = s_pre.batch_save_slot_to_ram(p0).unwrap().unwrap();
    s_pre.batch_free_slot(p0);
    let junk = s_pre.batch_alloc_slot().unwrap();
    let _ = s_pre.prefill_slot(junk, &[2, 4, 6, 8, 10]).unwrap();
    s_pre.batch_free_slot(junk);
    let r1 = s_pre.batch_alloc_slot().unwrap();
    assert!(s_pre.batch_restore_slot_from_ram(r1, &snap).unwrap());
    assert_eq!(
        s_pre.decode_batch(&[r1], &[t1]).unwrap()[0],
        l2,
        "B3 Gemma-4 PLE+KV-sharing CPU preemption must be bit-exact"
    );

    // 4. Fail-closed negative checks: head_dim > 512, num_kv_shared_layers >= num_layers, ple_dim > 1024
    let oob_hd = BlockModelConfig::from_json_str(
        r#"{"model_type":"gemma4_text","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"head_dim":256,"global_head_dim":768,"sliding_window":4,"layer_types":["sliding_attention","full_attention"],"vocab_size":64}"#,
        QuantScheme::Bf16,
    ).unwrap();
    assert!(BlockEngine::validate_gpu_support(&oob_hd, &oob_hd.to_model_spec()).is_err());

    let oob_kvs = BlockModelConfig::from_json_str(
        r#"{"model_type":"gemma4_text","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"head_dim":128,"sliding_window":4,"num_kv_shared_layers":2,"layer_types":["sliding_attention","sliding_attention"],"vocab_size":64}"#,
        QuantScheme::Bf16,
    ).unwrap();
    assert!(BlockEngine::validate_gpu_support(&oob_kvs, &oob_kvs.to_model_spec()).is_err());
    assert!(BlockExecutionPlan::from_spec(&oob_kvs.to_model_spec(), &oob_kvs).is_err());

    let oob_ple = BlockModelConfig::from_json_str(
        r#"{"model_type":"gemma4_text","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"head_dim":128,"hidden_size_per_layer_input":2048,"vocab_size":64}"#,
        QuantScheme::Bf16,
    ).unwrap();
    assert!(BlockEngine::validate_gpu_support(&oob_ple, &oob_ple.to_model_spec()).is_err());
}

#[test]
fn sprint2_b3_live_gpu_gemma4_26b_a4b_and_e4b_parity_bi_preempt_prefix_graphs() {
    use cocoon_engine::blocks::BlockEngine;
    use cocoon_engine::sampling::SampleSpec;
    use cocoon_nv::CocoonNvBackend;

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-30)
    }

    let Ok(nv) = CocoonNvBackend::init(0) else {
        if std::env::var("COCOON_REQUIRE_GPU").ok().as_deref() == Some("1") {
            panic!("COCOON_REQUIRE_GPU=1 set but CUDA unavailable");
        }
        eprintln!("[gpu-test-skip] sprint2_b3_live_gpu_gemma4_26b_a4b_and_e4b_parity_bi_preempt_prefix_graphs");
        return;
    };
    assert!(
        nv.fn_blocks_gqa_prep_hd512_paged.is_some()
            && nv.fn_blocks_gqa_paged_attn_hd512_split.is_some()
            && nv.fn_blocks_gqa_paged_attn_hd512_merge.is_some()
            && nv.fn_blocks_gemma4_router_prep.is_some()
            && nv.fn_blocks_moe_router_softmax_topk_scaled.is_some()
            && nv.fn_blocks_ple_blend.is_some()
            && nv.fn_blocks_ple_gelu_mul.is_some()
            && nv.fn_blocks_vec_scale_inplace.is_some(),
        "ptx_blocks_gemma4_b3 must load cleanly on SM80+ GPU"
    );

    let mut greedy = SampleSpec::default();
    greedy.want_logprobs = true;

    // ------------------------------------------------------------------------
    // Case A: Gemma-4-26B-A4B layout
    //   Layer 0: sliding_attention (W=4, hd=128, nkv=2, full RoPE) + Parallel Dense GeGLU + 3D Fused GeGLU MoE (E=8, K=2)
    //   Layer 1: full_attention (hd=512, nkv=1, k_eq_v=true, proportional RoPE 0.25, v_norm, softcap=50.0) + Parallel Dense+MoE
    //   Plus layer_scalar, final_logit_softcapping=30.0, tied sqrt(H) embeddings
    // ------------------------------------------------------------------------
    let g4_moe_json = r#"{
        "model_type": "gemma4_text",
        "hidden_size": 64,
        "intermediate_size": 128,
        "moe_intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_global_key_value_heads": 1,
        "head_dim": 128,
        "global_head_dim": 512,
        "attention_k_eq_v": true,
        "sliding_window": 4,
        "enable_moe_block": true,
        "num_experts": 8,
        "top_k_experts": 2,
        "layer_types": ["sliding_attention", "full_attention"],
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25}
        },
        "hidden_activation": "gelu_pytorch_tanh",
        "attn_logit_softcapping": 50.0,
        "final_logit_softcapping": 30.0,
        "vocab_size": 64,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true
    }"#;
    let cfg_a = BlockModelConfig::from_json_str(g4_moe_json, QuantScheme::Bf16).unwrap();
    let cpu_a = CpuBlockModel::synthetic_deterministic(cfg_a, 0xB3_AA01);
    let dir_a = unique_tmp_dir("b3_live_gpu_gemma4_26b_a4b");
    cpu_a.write_safetensors_dir(&dir_a).unwrap();

    let prompt_a: Vec<u32> = vec![3, 11, 19, 27, 35, 43, 51, 7, 15];
    let mut cpu_sess_a = CpuBlockSession::new(&cpu_a, 2, 256, 16).unwrap();
    let cs0 = cpu_sess_a.batch_alloc_slot().unwrap();
    let cpu_logits_a = cpu_sess_a.prefill_slot(cs0, &prompt_a).unwrap();
    let cpu_tok0_a = CpuBlockSession::argmax(&cpu_logits_a);
    let cpu_dec1_a = cpu_sess_a.decode_batch(&[cs0], &[cpu_tok0_a]).unwrap()[0].clone();
    let cpu_tok1_a = CpuBlockSession::argmax(&cpu_dec1_a);

    let mut eng_a = BlockEngine::load(nv, &dir_a, 256).expect("BlockEngine::load B3 Gemma-4 MoE failed");
    let prof_a = eng_a.numeric_profile();
    assert_eq!(prof_a.kernel_family_attn, "block_gqa_hd512_paged_bf16");
    assert_eq!(prof_a.kernel_family_moe, "blocks_gemma4_parallel_moe_bf16");
    assert_eq!(prof_a.kv_splits, 16);

    let gpu_logits_a = eng_a.eval_next_token_logits(&prompt_a).unwrap();
    let cos_a = cosine_sim(&cpu_logits_a, &gpu_logits_a);
    let gpu_tok0_a = CpuBlockSession::argmax(&gpu_logits_a);
    eprintln!("[B3-GPU-G4-MoE] Gemma-4-26B-A4B (hd=128/512, k_eq_v, v_norm, softcap, parallel MoE): cos={cos_a:.6} cpu_tok={cpu_tok0_a} gpu_tok={gpu_tok0_a}");
    assert!(cos_a >= 0.9990, "GPU Gemma-4-26B-A4B must match f64 CPU ref (cos={cos_a})");
    assert_eq!(gpu_tok0_a, cpu_tok0_a, "GPU Gemma-4-26B-A4B prefill argmax must match CPU ref");

    // Decode with CUDA Graph capture (step 1) & replay (step 2)
    eng_a.batch_reset_slot(0).unwrap();
    let t0_a = eng_a.batch_prefill_chunk_sampled(0, &prompt_a, true, greedy, 0).unwrap().unwrap();
    assert_eq!(t0_a.token_id, cpu_tok0_a);
    let d1_a = eng_a.batch_step_sampled(&[0], &[t0_a.token_id], &[greedy], &[1]).unwrap();
    let d2_a = eng_a.batch_step_sampled(&[0], &[d1_a[0].token_id], &[greedy], &[2]).unwrap();
    assert_eq!(d1_a[0].token_id, cpu_tok1_a, "Gemma-4-26B-A4B decode step 1 argmax must match CPU ref");

    // 0-ULP B=1 == B=4 Batch Invariance
    for sid in 0..4 {
        eng_a.batch_reset_slot(sid).unwrap();
    }
    let _ = eng_a.batch_prefill_chunk_sampled(0, &[1, 2, 3], false, greedy, 0).unwrap();
    let _ = eng_a.batch_prefill_chunk_sampled(1, &[5, 6, 7, 8, 9], false, greedy, 0).unwrap();
    let t0_b4 = eng_a.batch_prefill_chunk_sampled(2, &prompt_a, true, greedy, 0).unwrap().unwrap();
    let _ = eng_a.batch_prefill_chunk_sampled(3, &[13, 14], false, greedy, 0).unwrap();
    let b4_s1 = eng_a
        .batch_step_sampled(&[0, 1, 2, 3], &[4, 10, t0_b4.token_id, 15], &[greedy; 4], &[1; 4])
        .unwrap();
    assert_eq!(b4_s1[2].token_id, d1_a[0].token_id);
    assert_eq!(
        b4_s1[2].logprob.unwrap().to_bits(),
        d1_a[0].logprob.unwrap().to_bits(),
        "B3 Gemma-4-26B-A4B B=4 must be 0-ULP identical to B=1"
    );

    // 0-ULP Preemption Save/Restore on Heterogeneous Paged KV Pool (hd=128 + hd=512 k_eq_v)
    eng_a.batch_reset_slot(0).unwrap();
    let pt0 = eng_a.batch_prefill_chunk_sampled(0, &prompt_a, true, greedy, 0).unwrap().unwrap();
    let pd1 = eng_a.batch_step_sampled(&[0], &[pt0.token_id], &[greedy], &[1]).unwrap();
    let snap_a = eng_a.batch_save_slot_to_ram(0).unwrap().unwrap();
    eng_a.batch_free_slot(0);
    let _ = eng_a.batch_prefill_chunk_sampled(0, &[60, 61, 62, 63, 59, 58, 57], true, greedy, 0).unwrap();
    eng_a.batch_free_slot(0);
    assert!(eng_a.batch_restore_slot_from_ram(0, &snap_a).unwrap());
    let pd2 = eng_a.batch_step_sampled(&[0], &[pd1[0].token_id], &[greedy], &[2]).unwrap();
    assert_eq!(
        pd2[0].logprob.unwrap().to_bits(),
        d2_a[0].logprob.unwrap().to_bits(),
        "B3 Gemma-4-26B-A4B preemption save/restore must be 0-ULP identical"
    );

    // 0-ULP PrefixCache Warm == Cold (70-token prompt -> 64-token block reused)
    assert!(eng_a.supports_prefix_cache());
    eng_a.reset_prefix_cache();
    let long_p: Vec<u32> = (0..70u32).map(|i| (i * 5 + 1) % 64).collect();
    eng_a.batch_reset_slot(0).unwrap();
    let cold_t = eng_a.batch_prefill_chunk_sampled(0, &long_p, true, greedy, 0).unwrap().unwrap();
    let cold_d = eng_a.batch_step_sampled(&[0], &[cold_t.token_id], &[greedy], &[1]).unwrap();
    eng_a.batch_reset_slot(1).unwrap();
    let restored = eng_a.batch_try_restore_prefix(1, &long_p).unwrap();
    assert_eq!(restored, 64, "B3 Gemma-4-26B-A4B PrefixCache must restore 64-token block zero-copy");
    let warm_t = eng_a
        .batch_prefill_chunk_sampled(1, &long_p[restored..], true, greedy, 0)
        .unwrap()
        .unwrap();
    let warm_d = eng_a.batch_step_sampled(&[1], &[warm_t.token_id], &[greedy], &[1]).unwrap();
    assert_eq!(warm_t.logprob.unwrap().to_bits(), cold_t.logprob.unwrap().to_bits(), "B3 MoE PrefixCache prefill 0-ULP");
    assert_eq!(warm_d[0].logprob.unwrap().to_bits(), cold_d[0].logprob.unwrap().to_bits(), "B3 MoE PrefixCache decode 0-ULP");
    drop(eng_a);
    let _ = fs::remove_dir_all(&dir_a);

    // ------------------------------------------------------------------------
    // Case B: Gemma-4-E4B layout (PLE + KV Sharing + Double-Wide MLP + hd=128/512 + k_eq_v + v_norm)
    // ------------------------------------------------------------------------
    let nv2 = CocoonNvBackend::init(0).unwrap();
    let g4_e4b_json = r#"{
        "model_type": "gemma4_text",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_global_key_value_heads": 1,
        "head_dim": 128,
        "global_head_dim": 512,
        "attention_k_eq_v": true,
        "sliding_window": 6,
        "num_kv_shared_layers": 2,
        "use_double_wide_mlp": true,
        "hidden_size_per_layer_input": 32,
        "vocab_size_per_layer_input": 64,
        "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25}
        },
        "hidden_activation": "gelu_pytorch_tanh",
        "final_logit_softcapping": 30.0,
        "vocab_size": 64,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true
    }"#;
    let cfg_b = BlockModelConfig::from_json_str(g4_e4b_json, QuantScheme::Bf16).unwrap();
    let cpu_b = CpuBlockModel::synthetic_deterministic(cfg_b, 0xB3_BB02);
    let dir_b = unique_tmp_dir("b3_live_gpu_gemma4_e4b_ple");
    cpu_b.write_safetensors_dir(&dir_b).unwrap();

    let prompt_b: Vec<u32> = vec![2, 9, 16, 23, 30, 37, 44, 51, 58];
    let mut cpu_sess_b = CpuBlockSession::new(&cpu_b, 2, 256, 16).unwrap();
    let cb0 = cpu_sess_b.batch_alloc_slot().unwrap();
    let cpu_logits_b = cpu_sess_b.prefill_slot(cb0, &prompt_b).unwrap();
    let cpu_tok0_b = CpuBlockSession::argmax(&cpu_logits_b);
    let cpu_dec1_b = cpu_sess_b.decode_batch(&[cb0], &[cpu_tok0_b]).unwrap()[0].clone();
    let cpu_tok1_b = CpuBlockSession::argmax(&cpu_dec1_b);

    let mut eng_b = BlockEngine::load(nv2, &dir_b, 256).expect("BlockEngine::load B3 Gemma-4 E4B failed");
    let prof_b = eng_b.numeric_profile();
    assert_eq!(prof_b.kernel_family_attn, "block_gqa_hd512_paged_bf16");
    assert_eq!(prof_b.kernel_family_moe, "none");

    let gpu_logits_b = eng_b.eval_next_token_logits(&prompt_b).unwrap();
    let cos_b = cosine_sim(&cpu_logits_b, &gpu_logits_b);
    let gpu_tok0_b = CpuBlockSession::argmax(&gpu_logits_b);
    eprintln!("[B3-GPU-G4-E4B] Gemma-4-E4B (PLE + KV-Share 2/4 + 2xMLP + hd=128/512): cos={cos_b:.6} cpu_tok={cpu_tok0_b} gpu_tok={gpu_tok0_b}");
    assert!(cos_b >= 0.9990, "GPU Gemma-4-E4B must match f64 CPU ref (cos={cos_b})");
    assert_eq!(gpu_tok0_b, cpu_tok0_b, "GPU Gemma-4-E4B prefill argmax must match CPU ref");

    eng_b.batch_reset_slot(0).unwrap();
    let bt0 = eng_b.batch_prefill_chunk_sampled(0, &prompt_b, true, greedy, 0).unwrap().unwrap();
    let bd1 = eng_b.batch_step_sampled(&[0], &[bt0.token_id], &[greedy], &[1]).unwrap();
    let bd2 = eng_b.batch_step_sampled(&[0], &[bd1[0].token_id], &[greedy], &[2]).unwrap();
    assert_eq!(bd1[0].token_id, cpu_tok1_b, "Gemma-4-E4B decode step 1 argmax must match CPU ref");

    // 0-ULP B=1 == B=4 BI on PLE + KV-sharing + CUDA Graphs
    for sid in 0..4 {
        eng_b.batch_reset_slot(sid).unwrap();
    }
    let _ = eng_b.batch_prefill_chunk_sampled(0, &[1, 2, 3, 4], false, greedy, 0).unwrap();
    let bt0_b4 = eng_b.batch_prefill_chunk_sampled(1, &prompt_b, true, greedy, 0).unwrap().unwrap();
    let _ = eng_b.batch_prefill_chunk_sampled(2, &[9, 10], false, greedy, 0).unwrap();
    let _ = eng_b.batch_prefill_chunk_sampled(3, &[20, 21, 22, 23, 24], false, greedy, 0).unwrap();
    let b4_ple = eng_b
        .batch_step_sampled(&[0, 1, 2, 3], &[5, bt0_b4.token_id, 11, 25], &[greedy; 4], &[1; 4])
        .unwrap();
    assert_eq!(
        b4_ple[1].logprob.unwrap().to_bits(),
        bd1[0].logprob.unwrap().to_bits(),
        "B3 Gemma-4-E4B PLE+KV-Share B=4 must be 0-ULP identical to B=1"
    );

    // 0-ULP Preemption Save/Restore on KV-shared pool
    eng_b.batch_reset_slot(0).unwrap();
    let pt0_b = eng_b.batch_prefill_chunk_sampled(0, &prompt_b, true, greedy, 0).unwrap().unwrap();
    let pd1_b = eng_b.batch_step_sampled(&[0], &[pt0_b.token_id], &[greedy], &[1]).unwrap();
    let snap_b = eng_b.batch_save_slot_to_ram(0).unwrap().unwrap();
    eng_b.batch_free_slot(0);
    let _ = eng_b.batch_prefill_chunk_sampled(0, &[60, 59, 58, 57, 56, 55, 54], true, greedy, 0).unwrap();
    eng_b.batch_free_slot(0);
    assert!(eng_b.batch_restore_slot_from_ram(0, &snap_b).unwrap());
    let pd2_b = eng_b.batch_step_sampled(&[0], &[pd1_b[0].token_id], &[greedy], &[2]).unwrap();
    assert_eq!(
        pd2_b[0].logprob.unwrap().to_bits(),
        bd2[0].logprob.unwrap().to_bits(),
        "B3 Gemma-4-E4B preemption save/restore must be 0-ULP identical"
    );

    // 0-ULP PrefixCache Warm == Cold with PLE + KV-sharing!
    assert!(eng_b.supports_prefix_cache());
    eng_b.reset_prefix_cache();
    eng_b.batch_reset_slot(0).unwrap();
    let cold_tb = eng_b.batch_prefill_chunk_sampled(0, &long_p, true, greedy, 0).unwrap().unwrap();
    let cold_db = eng_b.batch_step_sampled(&[0], &[cold_tb.token_id], &[greedy], &[1]).unwrap();
    eng_b.batch_reset_slot(1).unwrap();
    let restored_b = eng_b.batch_try_restore_prefix(1, &long_p).unwrap();
    assert_eq!(restored_b, 64, "B3 Gemma-4-E4B PrefixCache must restore 64-token KV-shared block zero-copy");
    let warm_tb = eng_b
        .batch_prefill_chunk_sampled(1, &long_p[restored_b..], true, greedy, 0)
        .unwrap()
        .unwrap();
    let warm_db = eng_b.batch_step_sampled(&[1], &[warm_tb.token_id], &[greedy], &[1]).unwrap();
    assert_eq!(warm_tb.logprob.unwrap().to_bits(), cold_tb.logprob.unwrap().to_bits(), "B3 E4B PrefixCache prefill 0-ULP");
    assert_eq!(warm_db[0].logprob.unwrap().to_bits(), cold_db[0].logprob.unwrap().to_bits(), "B3 E4B PrefixCache decode 0-ULP");
    drop(eng_b);
    let _ = fs::remove_dir_all(&dir_b);
}

#[test]
fn sprint2_b4_nemochonk_params_json_plan_and_fail_closed_bounds() {
    use cocoon_engine::blocks::block_engine::BlockLayerRoute;
    use cocoon_engine::blocks::BlockEngine;
    use cocoon_engine::model_spec::{LayerFfnKind, TemplateFamily};

    // 1. Exact Mistral 5 NemoChonk-Nano-95B-A7B native params.json (72 sublayers: 32 M + 8 * + 28 E + 4 -)
    let nano_pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    assert_eq!(nano_pattern.len(), 72);
    let nano_params = format!(
        r#"{{
            "dim": 3072,
            "n_layers": 72,
            "n_heads": 16,
            "n_kv_heads": 1,
            "head_dim": 256,
            "hidden_dim": 8192,
            "vocab_size": 262144,
            "max_seq_len": 1048576,
            "norm_eps": 1e-5,
            "rope_theta": 1000000.0,
            "hybrid_layer_pattern": "{nano_pattern}",
            "num_residuals": 3,
            "shortcut_moe_pos1": true,
            "delta_product": {{
                "n_heads": 24,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "num_householder": 3,
                "conv_kernel_size": 4,
                "allow_neg_eigval": true
            }},
            "sparse_attention": {{
                "index_n_heads": 16,
                "index_head_dim": 128,
                "index_topk": 2048
            }},
            "moe": {{
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "moe_intermediate_size": 1024,
                "n_shared_experts": 1,
                "shared_expert_intermediate_size": 2048,
                "scoring_func": "softmax"
            }},
            "quantization": {{"quant_method": "mxfp4"}}
        }}"#
    );
    let cfg_nano = BlockModelConfig::from_params_json_str(&nano_params, QuantScheme::MxFp4)
        .expect("parse NemoChonk-Nano-95B params.json");
    let spec_nano = cfg_nano.to_model_spec();
    let plan_nano = BlockExecutionPlan::from_spec(&spec_nano, &cfg_nano).expect("plan NemoChonk-Nano-95B");
    assert_eq!(spec_nano.template, TemplateFamily::Mistral);
    assert_eq!(plan_nano.num_layers, 72);
    assert_eq!(plan_nano.num_gdp_layers, 32);
    assert_eq!(plan_nano.num_linear_layers, 32);
    assert_eq!(plan_nano.num_attn_layers, 8);
    assert!(plan_nano.has_sparse_gqa);
    assert_eq!(
        spec_nano.layers.iter().filter(|n| matches!(n.ffn, LayerFfnKind::RoutedMoe { .. })).count(),
        28
    );
    assert_eq!(
        spec_nano.layers.iter().filter(|n| matches!(n.ffn, LayerFfnKind::DenseSwiGlu { .. })).count(),
        4
    );
    assert!(cfg_nano.has_wide_residual() && cfg_nano.num_residuals == 3 && cfg_nano.shortcut_moe_pos1);
    BlockEngine::validate_gpu_support(&cfg_nano, &spec_nano).expect("NemoChonk-Nano-95B must pass GPU support bounds");

    // 2. NemoChonk-Flash-422B-A24B (92 sublayers)
    let flash_pattern = format!("{}{}", "M*EM".repeat(22), "M-M-");
    assert_eq!(flash_pattern.len(), 92);
    let flash_params = format!(
        r#"{{
            "dim": 5120,
            "n_layers": 92,
            "n_heads": 32,
            "n_kv_heads": 2,
            "head_dim": 256,
            "hidden_dim": 14336,
            "vocab_size": 262144,
            "max_seq_len": 1048576,
            "hybrid_layer_pattern": "{flash_pattern}",
            "num_residuals": 3,
            "shortcut_moe_pos1": true,
            "delta_product": {{"n_heads": 32, "qk_head_dim": 128, "v_head_dim": 128, "num_householder": 3, "conv_kernel_size": 4}},
            "sparse_attention": {{"index_n_heads": 16, "index_head_dim": 128, "index_topk": 2048}},
            "moe": {{"num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 2048, "n_shared_experts": 1}},
            "quantization": {{"quant_method": "mxfp4"}}
        }}"#
    );
    let cfg_flash = BlockModelConfig::from_params_json_str(&flash_params, QuantScheme::MxFp4)
        .expect("parse NemoChonk-Flash-422B params.json");
    let spec_flash = cfg_flash.to_model_spec();
    let plan_flash = BlockExecutionPlan::from_spec(&spec_flash, &cfg_flash).expect("plan NemoChonk-Flash-422B");
    assert_eq!(plan_flash.num_layers, 92);
    assert_eq!(plan_flash.num_gdp_layers, 46);
    assert_eq!(plan_flash.num_attn_layers, 22);
    BlockEngine::validate_gpu_support(&cfg_flash, &spec_flash).expect("NemoChonk-Flash-422B must pass GPU support bounds");

    // 3. Exact f64 CPU preemption on NemoChonk MXFP4 (GDP H=3 + Sparse GQA + Wide Residual W=3 + MoE)
    let synth_params = r#"{
        "dim": 64,
        "n_layers": 4,
        "n_heads": 4,
        "n_kv_heads": 1,
        "head_dim": 64,
        "hidden_dim": 64,
        "vocab_size": 48,
        "hybrid_layer_pattern": "M*E-",
        "num_residuals": 3,
        "delta_product": {"n_heads": 4, "qk_head_dim": 32, "v_head_dim": 32, "num_householder": 3, "conv_kernel_size": 4},
        "sparse_attention": {"index_n_heads": 2, "index_head_dim": 32, "index_topk": 4},
        "moe": {"num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64}
    }"#;
    let cfg_s = BlockModelConfig::from_params_json_str(synth_params, QuantScheme::MxFp4).unwrap();
    let model = CpuBlockModel::synthetic_deterministic(cfg_s, 0xB4_0001);
    assert!(matches!(model.plan.routes[0], BlockLayerRoute::GatedDeltaProduct { linear_idx: 0, num_householder: 3 }));
    assert!(matches!(model.plan.routes[1], BlockLayerRoute::Attention { attn_idx: 0, has_sparse_idx: true, .. }));
    assert!(matches!(model.plan.routes[2], BlockLayerRoute::None));
    assert!(matches!(model.plan.routes[3], BlockLayerRoute::None));
    let prompt: Vec<u32> = vec![1, 7, 13, 19, 25, 31, 37];
    let mut s_ref = CpuBlockSession::new(&model, 2, 128, 16).unwrap();
    let r0 = s_ref.batch_alloc_slot().unwrap();
    let l0 = s_ref.prefill_slot(r0, &prompt).unwrap();
    let t0 = CpuBlockSession::argmax(&l0);
    let l1 = s_ref.decode_batch(&[r0], &[t0]).unwrap()[0].clone();
    let t1 = CpuBlockSession::argmax(&l1);
    let l2 = s_ref.decode_batch(&[r0], &[t1]).unwrap()[0].clone();

    let mut s_pre = CpuBlockSession::new(&model, 2, 128, 16).unwrap();
    let p0 = s_pre.batch_alloc_slot().unwrap();
    assert_eq!(s_pre.prefill_slot(p0, &prompt).unwrap(), l0);
    assert_eq!(s_pre.decode_batch(&[p0], &[t0]).unwrap()[0], l1);
    let snap = s_pre.batch_save_slot_to_ram(p0).unwrap().unwrap();
    s_pre.batch_free_slot(p0);
    let junk = s_pre.batch_alloc_slot().unwrap();
    let _ = s_pre.prefill_slot(junk, &[2, 4, 6, 8, 10, 12]).unwrap();
    s_pre.batch_free_slot(junk);
    let r1 = s_pre.batch_alloc_slot().unwrap();
    assert!(s_pre.batch_restore_slot_from_ram(r1, &snap).unwrap());
    assert_eq!(
        s_pre.decode_batch(&[r1], &[t1]).unwrap()[0],
        l2,
        "B4 NemoChonk CPU preemption (GDP + Sparse GQA Indexer K + WideRes) must be bit-exact"
    );

    // 4. Fail-closed negative checks (Lean 4 B4 bounds)
    let bad_h = BlockModelConfig::from_params_json_str(
        r#"{"dim":64,"n_layers":2,"n_heads":4,"head_dim":64,"vocab_size":48,"hybrid_layer_pattern":"M-","delta_product":{"n_heads":4,"qk_head_dim":32,"v_head_dim":32,"num_householder":5}}"#,
        QuantScheme::MxFp4,
    ).unwrap();
    assert!(BlockExecutionPlan::from_spec(&bad_h.to_model_spec(), &bad_h).is_err());
    assert!(BlockEngine::validate_gpu_support(&bad_h, &bad_h.to_model_spec()).is_err());

    let bad_w = BlockModelConfig::from_params_json_str(
        r#"{"dim":64,"n_layers":2,"n_heads":4,"head_dim":64,"vocab_size":48,"hybrid_layer_pattern":"M-","num_residuals":9,"delta_product":{"n_heads":4,"qk_head_dim":32,"v_head_dim":32,"num_householder":3}}"#,
        QuantScheme::MxFp4,
    ).unwrap();
    assert!(BlockEngine::validate_gpu_support(&bad_w, &bad_w.to_model_spec()).is_err());

    let bad_k32 = BlockModelConfig::from_params_json_str(
        r#"{"dim":48,"n_layers":2,"n_heads":4,"head_dim":16,"vocab_size":48,"hybrid_layer_pattern":"M-","delta_product":{"n_heads":4,"qk_head_dim":16,"v_head_dim":16,"num_householder":2}}"#,
        QuantScheme::MxFp4,
    ).unwrap();
    assert!(BlockEngine::validate_gpu_support(&bad_k32, &bad_k32.to_model_spec()).is_err());

    let bad_dk = BlockModelConfig::from_params_json_str(
        r#"{"dim":64,"n_layers":2,"n_heads":4,"head_dim":64,"vocab_size":48,"hybrid_layer_pattern":"M-","delta_product":{"n_heads":4,"qk_head_dim":256,"v_head_dim":64,"num_householder":3}}"#,
        QuantScheme::MxFp4,
    ).unwrap();
    assert!(BlockEngine::validate_gpu_support(&bad_dk, &bad_dk.to_model_spec()).is_err());

    let bad_topk = BlockModelConfig::from_params_json_str(
        r#"{"dim":64,"n_layers":2,"n_heads":4,"head_dim":64,"vocab_size":48,"hybrid_layer_pattern":"*-","sparse_attention":{"index_n_heads":4,"index_head_dim":32,"index_topk":4096}}"#,
        QuantScheme::MxFp4,
    ).unwrap();
    assert!(BlockEngine::validate_gpu_support(&bad_topk, &bad_topk.to_model_spec()).is_err());

    assert!(
        BlockModelConfig::from_params_json_str(
            r#"{"dim":64,"n_layers":2,"n_heads":4,"head_dim":64,"vocab_size":48,"hybrid_layer_pattern":"MX"}"#,
            QuantScheme::MxFp4,
        ).is_err(),
        "Unknown hybrid_layer_pattern symbol 'X' must fail closed"
    );
}

#[test]
fn sprint2_b4_live_gpu_nemochonk_gdp_sparse_wide_res_mxfp4_and_mxfp8() {
    use cocoon_engine::blocks::BlockEngine;
    use cocoon_engine::sampling::SampleSpec;
    use cocoon_nv::CocoonNvBackend;

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-30)
    }

    let Ok(nv) = CocoonNvBackend::init(0) else {
        if std::env::var("COCOON_REQUIRE_GPU").ok().as_deref() == Some("1") {
            panic!("COCOON_REQUIRE_GPU=1 set but CUDA unavailable");
        }
        eprintln!("[gpu-test-skip] sprint2_b4_live_gpu_nemochonk_gdp_sparse_wide_res_mxfp4_and_mxfp8");
        return;
    };
    assert!(
        nv.fn_blocks_gemm_mxfp4.is_some()
            && nv.fn_blocks_gemm_mxfp8.is_some()
            && nv.fn_blocks_moe_mxfp4_gu.is_some()
            && nv.fn_blocks_moe_mxfp4_down.is_some()
            && nv.fn_blocks_gdp_step.is_some()
            && nv.fn_blocks_gdp_rmsnorm_gated.is_some()
            && nv.fn_blocks_gqa_paged_attn_hd512_sparse_split.is_some()
            && nv.fn_blocks_wide_residual_read.is_some()
            && nv.fn_blocks_wide_residual_write.is_some(),
        "ptx_blocks_nemochonk_b4 must load cleanly on SM80+ GPU"
    );

    let mut greedy = SampleSpec::default();
    greedy.want_logprobs = true;

    // ------------------------------------------------------------------------
    // Case A: Synthetic Mistral 5 NemoChonk (OCP MXFP4 + hybrid_layer_pattern="M*E-" +
    //   Wide Residual W=3 + GDP H=3 dk=64 dv=64 + Sparse Indexed GQA hd=128 topk=4 +
    //   OCP MXFP4 MoE E=8 K=2 + shared expert + Dense MXFP4)
    // ------------------------------------------------------------------------
    let nemo_a_params = r#"{
        "dim": 64,
        "n_layers": 4,
        "n_heads": 4,
        "n_kv_heads": 1,
        "head_dim": 128,
        "hidden_dim": 128,
        "vocab_size": 64,
        "norm_eps": 1e-5,
        "rope_theta": 1000000.0,
        "hybrid_layer_pattern": "M*E-",
        "num_residuals": 3,
        "delta_product": {
            "n_heads": 4,
            "qk_head_dim": 64,
            "v_head_dim": 64,
            "num_householder": 3,
            "conv_kernel_size": 4,
            "allow_neg_eigval": true
        },
        "sparse_attention": {
            "index_n_heads": 4,
            "index_head_dim": 64,
            "index_topk": 4
        },
        "moe": {
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "scoring_func": "softmax"
        }
    }"#;
    let cfg_a = BlockModelConfig::from_params_json_str(nemo_a_params, QuantScheme::MxFp4).unwrap();
    let cpu_a = CpuBlockModel::synthetic_deterministic(cfg_a, 0xB4_AA01);
    let dir_a = unique_tmp_dir("b4_live_gpu_nemochonk_mxfp4");
    cpu_a.write_safetensors_dir(&dir_a).unwrap();

    // Active sparse regime: prompt len=10 > index_topk=4!
    let prompt_a: Vec<u32> = vec![1, 6, 11, 16, 21, 26, 31, 36, 41, 46];
    let mut cpu_sess_a = CpuBlockSession::new(&cpu_a, 2, 256, 16).unwrap();
    let cs0 = cpu_sess_a.batch_alloc_slot().unwrap();
    let cpu_logits_a = cpu_sess_a.prefill_slot(cs0, &prompt_a).unwrap();
    let cpu_tok0_a = CpuBlockSession::argmax(&cpu_logits_a);
    let cpu_dec1_a = cpu_sess_a.decode_batch(&[cs0], &[cpu_tok0_a]).unwrap()[0].clone();
    let cpu_tok1_a = CpuBlockSession::argmax(&cpu_dec1_a);

    let mut eng_a = BlockEngine::load(nv, &dir_a, 256).expect("BlockEngine::load B4 NemoChonk MXFP4 failed");
    let prof_a = eng_a.numeric_profile();
    assert_eq!(prof_a.dense_dtype, "mxfp4");
    assert_eq!(prof_a.kernel_family_moe, "blocks_moe_mxfp4");
    assert_eq!(prof_a.kernel_family_attn, "block_gqa_sparse_hd512_paged_bf16");
    assert_eq!(prof_a.kernel_family_gdn, "gdp_householder_f32");
    assert_eq!(prof_a.gdn_algorithm, "gdp_h3_fixed");
    assert_eq!(prof_a.indexer_dtype, "dsa_bf16_topk");

    let gpu_logits_a = eng_a.eval_next_token_logits(&prompt_a).unwrap();
    let cos_a = cosine_sim(&cpu_logits_a, &gpu_logits_a);
    let gpu_tok0_a = CpuBlockSession::argmax(&gpu_logits_a);
    eprintln!("[B4-GPU-NemoChonk-MXFP4] M*E- (W=3, GDP H=3, Sparse Top-4/10, MXFP4 MoE): cos={cos_a:.6} cpu_tok={cpu_tok0_a} gpu_tok={gpu_tok0_a}");
    assert!(cos_a >= 0.9990, "GPU NemoChonk MXFP4 must match f64 CPU ref (cos={cos_a})");
    assert_eq!(gpu_tok0_a, cpu_tok0_a, "GPU NemoChonk MXFP4 prefill argmax must match CPU ref");

    // 1. Decode with CUDA Graph capture (step 1) & replay (step 2)
    eng_a.batch_reset_slot(0).unwrap();
    let t0_a = eng_a.batch_prefill_chunk_sampled(0, &prompt_a, true, greedy, 0).unwrap().unwrap();
    assert_eq!(t0_a.token_id, cpu_tok0_a);
    let d1_a = eng_a.batch_step_sampled(&[0], &[t0_a.token_id], &[greedy], &[1]).unwrap();
    let d2_a = eng_a.batch_step_sampled(&[0], &[d1_a[0].token_id], &[greedy], &[2]).unwrap();
    assert_eq!(d1_a[0].token_id, cpu_tok1_a, "NemoChonk MXFP4 decode step 1 argmax must match CPU ref");

    // 2. STRICT 0-ULP Prefill(prompt) == Step-by-Step Decode(prompt[0], ..., prompt[n-1])!
    //    Proves GDP H=3 recurrence + MXFP4 + Sparse GQA + Wide Residual are bit-identical across phases.
    eng_a.batch_reset_slot(0).unwrap();
    let mut step_tok = eng_a.batch_prefill_chunk_sampled(0, &prompt_a[..1], true, greedy, 0).unwrap().unwrap();
    for (idx, &tok) in prompt_a[1..].iter().enumerate() {
        step_tok = eng_a.batch_step_sampled(&[0], &[tok], &[greedy], &[(idx + 1) as u64]).unwrap()[0].clone();
    }
    assert_eq!(
        step_tok.logprob.unwrap().to_bits(),
        t0_a.logprob.unwrap().to_bits(),
        "B4 NemoChonk MXFP4 step-by-step decode must be 0-ULP identical to batched prefill"
    );

    // 3. STRICT 0-ULP B=1 == B=4 Batch Invariance (with CUDA Graphs!)
    for sid in 0..4 {
        eng_a.batch_reset_slot(sid).unwrap();
    }
    let _ = eng_a.batch_prefill_chunk_sampled(0, &[1, 2, 3, 4, 5], false, greedy, 0).unwrap();
    let t0_b4 = eng_a.batch_prefill_chunk_sampled(1, &prompt_a, true, greedy, 0).unwrap().unwrap();
    let _ = eng_a.batch_prefill_chunk_sampled(2, &[9, 10], false, greedy, 0).unwrap();
    let _ = eng_a.batch_prefill_chunk_sampled(3, &[20, 21, 22, 23, 24, 25], false, greedy, 0).unwrap();
    let b4_s1 = eng_a
        .batch_step_sampled(&[0, 1, 2, 3], &[6, t0_b4.token_id, 11, 26], &[greedy; 4], &[1; 4])
        .unwrap();
    assert_eq!(b4_s1[1].token_id, d1_a[0].token_id);
    assert_eq!(
        b4_s1[1].logprob.unwrap().to_bits(),
        d1_a[0].logprob.unwrap().to_bits(),
        "B4 NemoChonk MXFP4 B=4 must be 0-ULP identical to B=1"
    );

    // 4. STRICT 0-ULP Preemption Save/Restore (Paged KV + Sparse Indexer K + Conv1D + GDP state!)
    eng_a.batch_reset_slot(0).unwrap();
    let pt0 = eng_a.batch_prefill_chunk_sampled(0, &prompt_a, true, greedy, 0).unwrap().unwrap();
    let pd1 = eng_a.batch_step_sampled(&[0], &[pt0.token_id], &[greedy], &[1]).unwrap();
    let snap_a = eng_a.batch_save_slot_to_ram(0).unwrap().unwrap();
    eng_a.batch_free_slot(0);
    let _ = eng_a.batch_prefill_chunk_sampled(0, &[60, 59, 58, 57, 56, 55, 54, 53], true, greedy, 0).unwrap();
    eng_a.batch_free_slot(0);
    assert!(eng_a.batch_restore_slot_from_ram(0, &snap_a).unwrap());
    let pd2 = eng_a.batch_step_sampled(&[0], &[pd1[0].token_id], &[greedy], &[2]).unwrap();
    assert_eq!(
        pd2[0].logprob.unwrap().to_bits(),
        d2_a[0].logprob.unwrap().to_bits(),
        "B4 NemoChonk MXFP4 preemption save/restore must be 0-ULP identical"
    );
    drop(eng_a);
    let _ = fs::remove_dir_all(&dir_a);

    // ------------------------------------------------------------------------
    // Case B: Native Mistral params.json ONLY (ZERO config.json!) + OCP MXFP8 +
    //   shortcut_moe_pos1: true (Parallel Shortcut MoE) + Wide Residual W=3 +
    //   GDP H=3 + Sparse Indexed GQA!
    // ------------------------------------------------------------------------
    let nv2 = CocoonNvBackend::init(0).unwrap();
    let nemo_b_params = r#"{
        "dim": 64,
        "n_layers": 2,
        "n_heads": 4,
        "n_kv_heads": 1,
        "head_dim": 64,
        "hidden_dim": 128,
        "vocab_size": 64,
        "norm_eps": 1e-5,
        "rope_theta": 1000000.0,
        "layer_types": ["gated_delta_product", "sparse_attention"],
        "num_residuals": 3,
        "shortcut_moe_pos1": true,
        "delta_product": {
            "n_heads": 4,
            "qk_head_dim": 64,
            "v_head_dim": 64,
            "num_householder": 3,
            "conv_kernel_size": 4,
            "allow_neg_eigval": true
        },
        "sparse_attention": {
            "index_n_heads": 4,
            "index_head_dim": 64,
            "index_topk": 4
        },
        "moe": {
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 64,
            "scoring_func": "softmax"
        },
        "quantization": {
            "quant_method": "mxfp8"
        }
    }"#;
    let cfg_b = BlockModelConfig::from_params_json_str(nemo_b_params, QuantScheme::MxFp8).unwrap();
    let cpu_b = CpuBlockModel::synthetic_deterministic(cfg_b, 0xB4_BB02);
    let dir_b = unique_tmp_dir("b4_live_gpu_nemochonk_params_json_mxfp8");
    cpu_b.write_safetensors_dir(&dir_b).unwrap();
    // Prove zero-config.json native Mistral params.json auto-detection & loading!
    fs::remove_file(dir_b.join("config.json")).unwrap();
    fs::write(dir_b.join("params.json"), nemo_b_params).unwrap();
    assert!(BlockModelConfig::is_block_spec_dir(&dir_b), "Native Mistral params.json dir must be recognized as L1 BlockEngine");

    let prompt_b: Vec<u32> = vec![2, 8, 14, 20, 26, 32, 38, 44, 50];
    let mut cpu_sess_b = CpuBlockSession::new(&cpu_b, 2, 256, 16).unwrap();
    let cb0 = cpu_sess_b.batch_alloc_slot().unwrap();
    let cpu_logits_b = cpu_sess_b.prefill_slot(cb0, &prompt_b).unwrap();
    let cpu_tok0_b = CpuBlockSession::argmax(&cpu_logits_b);
    let cpu_dec1_b = cpu_sess_b.decode_batch(&[cb0], &[cpu_tok0_b]).unwrap()[0].clone();
    let cpu_tok1_b = CpuBlockSession::argmax(&cpu_dec1_b);

    let mut eng_b = BlockEngine::load(nv2, &dir_b, 256).expect("BlockEngine::load B4 native params.json MXFP8 failed");
    let prof_b = eng_b.numeric_profile();
    assert_eq!(prof_b.dense_dtype, "mxfp8");
    assert_eq!(prof_b.kernel_family_gdn, "gdp_householder_f32");

    let gpu_logits_b = eng_b.eval_next_token_logits(&prompt_b).unwrap();
    let cos_b = cosine_sim(&cpu_logits_b, &gpu_logits_b);
    let gpu_tok0_b = CpuBlockSession::argmax(&gpu_logits_b);
    eprintln!("[B4-GPU-NemoChonk-MXFP8-params.json] shortcut_moe_pos1 + W=3 + GDP + Sparse GQA: cos={cos_b:.6} cpu_tok={cpu_tok0_b} gpu_tok={gpu_tok0_b}");
    assert!(cos_b >= 0.9990, "GPU NemoChonk MXFP8 params.json must match f64 CPU ref (cos={cos_b})");
    assert_eq!(gpu_tok0_b, cpu_tok0_b, "GPU NemoChonk MXFP8 prefill argmax must match CPU ref");

    eng_b.batch_reset_slot(0).unwrap();
    let bt0 = eng_b.batch_prefill_chunk_sampled(0, &prompt_b, true, greedy, 0).unwrap().unwrap();
    let bd1 = eng_b.batch_step_sampled(&[0], &[bt0.token_id], &[greedy], &[1]).unwrap();
    let bd2 = eng_b.batch_step_sampled(&[0], &[bd1[0].token_id], &[greedy], &[2]).unwrap();
    assert_eq!(bd1[0].token_id, cpu_tok1_b, "NemoChonk MXFP8 decode step 1 argmax must match CPU ref");

    // 0-ULP B=1 == B=4 on MXFP8 + Parallel Shortcut MoE + Wide Residual + GDP + Sparse GQA
    for sid in 0..4 {
        eng_b.batch_reset_slot(sid).unwrap();
    }
    let _ = eng_b.batch_prefill_chunk_sampled(0, &[1, 2, 3], false, greedy, 0).unwrap();
    let _ = eng_b.batch_prefill_chunk_sampled(1, &[5, 6, 7, 8, 9], false, greedy, 0).unwrap();
    let bt0_b4 = eng_b.batch_prefill_chunk_sampled(2, &prompt_b, true, greedy, 0).unwrap().unwrap();
    let _ = eng_b.batch_prefill_chunk_sampled(3, &[13, 14, 15, 16, 17, 18], false, greedy, 0).unwrap();
    let b4_mx8 = eng_b
        .batch_step_sampled(&[0, 1, 2, 3], &[4, 10, bt0_b4.token_id, 19], &[greedy; 4], &[1; 4])
        .unwrap();
    assert_eq!(
        b4_mx8[2].logprob.unwrap().to_bits(),
        bd1[0].logprob.unwrap().to_bits(),
        "B4 NemoChonk MXFP8 shortcut_moe_pos1 B=4 must be 0-ULP identical to B=1"
    );

    // 0-ULP Preemption Save/Restore on MXFP8 params.json model
    eng_b.batch_reset_slot(0).unwrap();
    let pt0_b = eng_b.batch_prefill_chunk_sampled(0, &prompt_b, true, greedy, 0).unwrap().unwrap();
    let pd1_b = eng_b.batch_step_sampled(&[0], &[pt0_b.token_id], &[greedy], &[1]).unwrap();
    let snap_b = eng_b.batch_save_slot_to_ram(0).unwrap().unwrap();
    eng_b.batch_free_slot(0);
    let _ = eng_b.batch_prefill_chunk_sampled(0, &[60, 59, 58, 57, 56, 55, 54], true, greedy, 0).unwrap();
    eng_b.batch_free_slot(0);
    assert!(eng_b.batch_restore_slot_from_ram(0, &snap_b).unwrap());
    let pd2_b = eng_b.batch_step_sampled(&[0], &[pd1_b[0].token_id], &[greedy], &[2]).unwrap();
    assert_eq!(
        pd2_b[0].logprob.unwrap().to_bits(),
        bd2[0].logprob.unwrap().to_bits(),
        "B4 NemoChonk MXFP8 preemption save/restore must be 0-ULP identical"
    );
    drop(eng_b);
    let _ = fs::remove_dir_all(&dir_b);
}

#[test]
fn sprint2_b41_real_mistral5_hf_params_and_live_gpu_exact_vllm_math() {
    use cocoon_engine::blocks::block_engine::BlockLayerRoute;
    use cocoon_engine::blocks::BlockEngine;
    use cocoon_engine::model_spec::{LayerFfnKind, TemplateFamily};
    use cocoon_engine::sampling::SampleSpec;
    use cocoon_nv::CocoonNvBackend;

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-30)
    }

    // 1. Exact real HF `mistralai/NemoChonk-Nano-95B-A7B-Preview` params.json (72 sublayers -> 40 Megatron blocks)
    let real_nano_params = r#"{
        "dim": 3072,
        "n_layers": 72,
        "head_dim": 256,
        "hidden_dim": 12288,
        "n_heads": 16,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-05,
        "vocab_size": 262144,
        "tied_embeddings": false,
        "max_position_embeddings": 1048576,
        "nope": "nope",
        "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0, "norm_eps": 1e-06},
        "moe": {
            "num_experts": 512, "num_experts_per_tok": 10, "num_expert_groups": 1, "num_expert_groups_per_tok": 1,
            "routed_scale": 3.16, "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768,
            "shortcut_moe_pos1": true, "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": true, "router_bias_space": "score"
        },
        "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": null}, "num_householder": 3},
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        "quantization": {"qformat_weight": "fp8_e4m3", "use_ue8m0_for_qscales": true},
        "converted": {"PackMxfp4RoutedExperts": true}
    }"#;
    let cfg_nano = BlockModelConfig::from_params_json_str(real_nano_params, QuantScheme::MxFp4)
        .expect("parse real HF NemoChonk-Nano-95B params.json");
    let spec_nano = cfg_nano.to_model_spec();
    let plan_nano = BlockExecutionPlan::from_spec(&spec_nano, &cfg_nano).expect("plan real HF Nano");
    assert_eq!(spec_nano.template, TemplateFamily::Mistral);
    assert!(cfg_nano.megatron_naming && cfg_nano.use_nope && cfg_nano.wide_residual_repeat_embed && cfg_nano.gdp_mamba2_norm);
    assert!(!cfg_nano.moe_router_bias_on_logits, "Nano uses router_bias_space='score'");
    assert_eq!(cfg_nano.moe_latent_size, 768);
    assert_eq!(cfg_nano.shared_expert_intermediate_size, 4096);
    assert_eq!(plan_nano.num_layers, 40, "72 Megatron sublayers fold into 40 decoder blocks");
    assert_eq!(plan_nano.num_gdp_layers, 32);
    assert_eq!(plan_nano.num_attn_layers, 8);
    assert_eq!(spec_nano.layers.iter().filter(|n| matches!(n.ffn, LayerFfnKind::RoutedMoe { .. })).count(), 28);
    assert_eq!(spec_nano.layers.iter().filter(|n| matches!(n.ffn, LayerFfnKind::DenseClampedRelu2 { .. })).count(), 4);
    BlockEngine::validate_gpu_support(&cfg_nano, &spec_nano).expect("real HF Nano passes Lean-4 GPU bounds");

    // 2. Exact real HF `mistralai/NemoChonk-Flash-422B-A24B-Preview` params.json (92 sublayers -> 52 Megatron blocks)
    let real_flash_params = r#"{
        "dim": 5632,
        "n_layers": 92,
        "head_dim": 256,
        "hidden_dim": 22528,
        "n_heads": 32,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-05,
        "vocab_size": 262144,
        "tied_embeddings": false,
        "max_position_embeddings": 1048576,
        "nope": "nope",
        "dsa": {"topk": 2048, "n_heads": 8, "head_dim": 128, "rope_head_dim": 0, "norm_eps": 1e-06},
        "moe": {
            "num_experts": 512, "num_experts_per_tok": 10, "num_expert_groups": 1, "num_expert_groups_per_tok": 1,
            "routed_scale": 3.16, "expert_hidden_dim": 7168, "num_shared_experts": 1, "expert_latent_dim": 1536,
            "shortcut_moe_pos1": true, "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": true, "router_bias_space": "logit"
        },
        "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "gdp": {"n_qk_heads": 40, "n_v_heads": 40, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": -20.0}, "num_householder": 3},
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        "converted": {"PackMxfp4RoutedExperts": true}
    }"#;
    let cfg_flash = BlockModelConfig::from_params_json_str(real_flash_params, QuantScheme::MxFp4)
        .expect("parse real HF NemoChonk-Flash-422B params.json");
    let spec_flash = cfg_flash.to_model_spec();
    let plan_flash = BlockExecutionPlan::from_spec(&spec_flash, &cfg_flash).expect("plan real HF Flash");
    assert!(cfg_flash.moe_router_bias_on_logits, "Flash uses router_bias_space='logit'");
    assert!((cfg_flash.gdp_decay_lower_bound - (-20.0)).abs() < 1e-6);
    assert_eq!(cfg_flash.moe_latent_size, 1536);
    assert_eq!(plan_flash.num_layers, 52, "92 Megatron sublayers fold into 52 decoder blocks");
    assert_eq!(plan_flash.num_gdp_layers, 40);
    assert_eq!(plan_flash.num_attn_layers, 12);
    assert_eq!(spec_flash.layers.iter().filter(|n| matches!(n.ffn, LayerFfnKind::RoutedMoe { .. })).count(), 36);
    assert_eq!(spec_flash.layers.iter().filter(|n| matches!(n.ffn, LayerFfnKind::DenseClampedRelu2 { .. })).count(), 4);
    BlockEngine::validate_gpu_support(&cfg_flash, &spec_flash).expect("real HF Flash passes Lean-4 GPU bounds");

    // 3. Live GPU parity + 0-ULP invariance for Case C: BOTH Nano ("score") and Flash ("logit") bias spaces!
    let Ok(nv_probe) = CocoonNvBackend::init(0) else {
        if std::env::var("COCOON_REQUIRE_GPU").ok().as_deref() == Some("1") {
            panic!("COCOON_REQUIRE_GPU=1 set but CUDA unavailable");
        }
        eprintln!("[gpu-test-skip] sprint2_b41_real_mistral5_hf_params_and_live_gpu_exact_vllm_math");
        return;
    };
    assert!(
        nv_probe.fn_blocks_clamped_relu2.is_some()
            && nv_probe.fn_blocks_layernorm.is_some()
            && nv_probe.fn_blocks_moe_mxfp4_relu2_w1.is_some()
            && nv_probe.fn_blocks_moe_router_sigmoid_bias_topk.is_some()
            && nv_probe.fn_blocks_gdp_step_v2.is_some()
            && nv_probe.fn_blocks_gdp_rmsnorm_gated_mamba2.is_some()
            && nv_probe.fn_blocks_nope_mqa_prep_paged.is_some()
            && nv_probe.fn_blocks_nope_indexer_k_prep_paged.is_some(),
        "All 8 new B4.1 PTX kernels must load cleanly on SM80+ GPU"
    );
    drop(nv_probe);

    let mut greedy = SampleSpec::default();
    greedy.want_logprobs = true;

    for (tag, bias_space, decay_lb, seed) in [
        ("nano_score", "score", "null", 0xB41_0001u64),
        ("flash_logit_lb20", "logit", "-20.0", 0xB41_0002u64),
    ] {
        // Pattern "M-M*EM" (6 Megatron sublayers -> 4 blocks):
        //   Block 0 (M at 0, - at 1): Split-QKV GDP + Mamba2 o_norm + Dense ClampedReLU2 (BF16+F32 qscale_weight)
        //   Block 1 (M at 2, none):   Split-QKV GDP standalone (no FFN, tests real pattern gaps!)
        //   Block 2 (* at 3, E at 4): NoPE Sparse MQA + Indexer q_input_norm + Shortcut Latent MoE (2-mat MXFP4 + shared)
        //   Block 3 (M at 5, none):   Trailing Split-QKV GDP
        let params = format!(
            r#"{{
                "dim": 64,
                "n_layers": 6,
                "head_dim": 64,
                "hidden_dim": 128,
                "n_heads": 4,
                "n_kv_heads": 1,
                "rope_theta": 10000.0,
                "norm_eps": 1e-5,
                "vocab_size": 64,
                "tied_embeddings": false,
                "max_position_embeddings": 1048576,
                "nope": "nope",
                "dsa": {{"topk": 4, "n_heads": 4, "head_dim": 64, "rope_head_dim": 0, "norm_eps": 1e-6}},
                "moe": {{
                    "num_experts": 8,
                    "num_experts_per_tok": 2,
                    "num_expert_groups": 1,
                    "num_expert_groups_per_tok": 1,
                    "routed_scale": 3.16,
                    "expert_hidden_dim": 64,
                    "num_shared_experts": 1,
                    "expert_latent_dim": 32,
                    "shortcut_moe_pos1": true,
                    "experts_fake_quant": "mxfp4",
                    "renorm_strategy": "NORMALIZED_SIGMOID",
                    "use_load_balancing_bias": true,
                    "router_bias_space": "{bias_space}"
                }},
                "hybrid_layer_pattern": "M-M*EM",
                "layer_naming_convention": "megatron",
                "ffn_type": "squared_relu",
                "squared_relu_tanh_clamp_scale": 16.0,
                "gdp": {{
                    "n_qk_heads": 4,
                    "n_v_heads": 4,
                    "qk_head_dim": 64,
                    "v_head_dim": 32,
                    "conv_kernel_size": 4,
                    "output_gate": "mamba2",
                    "decay": {{"activation": "softplus", "lower_bound": {decay_lb}}},
                    "num_householder": 3
                }},
                "residual": {{"wide_residual": {{"num_residuals": 3, "retention": {{"max_forget": 0.1}}}}}},
                "quantization": {{"qformat_weight": "fp8_e4m3", "use_ue8m0_for_qscales": true}},
                "converted": {{"PackMxfp4RoutedExperts": true}}
            }}"#
        );
        let cfg = BlockModelConfig::from_params_json_str(&params, QuantScheme::MxFp4).unwrap();
        let cpu = CpuBlockModel::synthetic_deterministic(cfg, seed);
        let dir = unique_tmp_dir(&format!("b41_real_mistral5_{tag}"));
        cpu.write_mistral5_params_dir(&dir).unwrap();
        assert!(
            BlockModelConfig::is_block_spec_dir(&dir),
            "Real Mistral 5 params.json dir ({tag}) must be recognized as L1 BlockEngine"
        );
        assert!(matches!(cpu.plan.routes[0], BlockLayerRoute::GatedDeltaProduct { linear_idx: 0, num_householder: 3 }));
        assert!(matches!(cpu.plan.routes[1], BlockLayerRoute::GatedDeltaProduct { linear_idx: 1, num_householder: 3 }));
        assert!(matches!(cpu.plan.routes[2], BlockLayerRoute::Attention { attn_idx: 0, has_sparse_idx: true, .. }));
        assert!(matches!(cpu.plan.routes[3], BlockLayerRoute::GatedDeltaProduct { linear_idx: 2, num_householder: 3 }));

        // Active sparse regime: prompt len=10 > topk=4!
        let prompt: Vec<u32> = vec![3, 9, 15, 21, 27, 33, 39, 45, 51, 57];
        let mut cs = CpuBlockSession::new(&cpu, 2, 256, 16).unwrap();
        let s0 = cs.batch_alloc_slot().unwrap();
        let cpu_logits = cs.prefill_slot(s0, &prompt).unwrap();
        let cpu_tok0 = CpuBlockSession::argmax(&cpu_logits);
        let cpu_dec1 = cs.decode_batch(&[s0], &[cpu_tok0]).unwrap()[0].clone();
        let cpu_tok1 = CpuBlockSession::argmax(&cpu_dec1);

        let nv = CocoonNvBackend::init(0).unwrap();
        let mut eng = BlockEngine::load(nv, &dir, 256)
            .unwrap_or_else(|e| panic!("BlockEngine::load B4.1 ({tag}) failed: {e}"));
        let gpu_logits = eng.eval_next_token_logits(&prompt).unwrap();
        let cos = cosine_sim(&cpu_logits, &gpu_logits);
        let gpu_tok0 = CpuBlockSession::argmax(&gpu_logits);
        eprintln!("[B4.1-GPU-RealMistral5-{tag}] M-M*EM (Megatron, NoPE, ClampedReLU2, LatentMoE, Mamba2 GDP): cos={cos:.6} cpu_tok={cpu_tok0} gpu_tok={gpu_tok0}");
        assert!(cos >= 0.9990, "B4.1 ({tag}) GPU vs exact f64 vLLM math parity failed: cos={cos}");
        assert_eq!(gpu_tok0, cpu_tok0, "B4.1 ({tag}) prefill argmax must match exact f64 reference");

        // 1. Decode with CUDA Graph capture (step 1) & replay (step 2)
        eng.batch_reset_slot(0).unwrap();
        let t0 = eng.batch_prefill_chunk_sampled(0, &prompt, true, greedy, 0).unwrap().unwrap();
        assert_eq!(t0.token_id, cpu_tok0);
        let d1 = eng.batch_step_sampled(&[0], &[t0.token_id], &[greedy], &[1]).unwrap();
        let d2 = eng.batch_step_sampled(&[0], &[d1[0].token_id], &[greedy], &[2]).unwrap();
        assert_eq!(d1[0].token_id, cpu_tok1, "B4.1 ({tag}) decode step 1 argmax must match CPU ref");

        // 2a. STRICT 0-ULP Chunked Prefill Invariance: Prefill(prompt[..8]) == 8 x Prefill(1 token)
        //     (m=8 > topk=4 exercises active NoPE Sparse MQA + 3-slice split Conv1D + GDP v2 +
        //      WideResidual + Latent MoE in the same ExecPhase::Prefill BF16 GEMM path!)
        let p8 = &prompt[..8];
        eng.batch_reset_slot(0).unwrap();
        let t0_p8 = eng.batch_prefill_chunk_sampled(0, p8, true, greedy, 0).unwrap().unwrap();
        eng.batch_reset_slot(0).unwrap();
        let mut ch = eng.batch_prefill_chunk_sampled(0, &p8[..1], true, greedy, 0).unwrap().unwrap();
        for &tok in &p8[1..] {
            ch = eng.batch_prefill_chunk_sampled(0, &[tok], true, greedy, 0).unwrap().unwrap();
        }
        assert_eq!(
            ch.logprob.unwrap().to_bits(),
            t0_p8.logprob.unwrap().to_bits(),
            "B4.1 ({tag}) 1-token chunked prefill must be 0-ULP identical to batched prefill (m=8 > topk=4)"
        );

        // 2b. Step-by-step Decode(prompt[0..8]) vs Batched Prefill(prompt[..8])
        //     (Plain BF16 GDP/router projections intentionally dispatch phase-keyed kernels:
        //      smalln_tc_prefill in ExecPhase::Prefill vs q4_bf16_gemm_m8 in ExecPhase::Decode;
        //      verify identical argmax and tight logprob agreement across split Conv1D batched vs unbatched!)
        eng.batch_reset_slot(0).unwrap();
        let mut st = eng.batch_prefill_chunk_sampled(0, &p8[..1], true, greedy, 0).unwrap().unwrap();
        for (idx, &tok) in p8[1..].iter().enumerate() {
            st = eng.batch_step_sampled(&[0], &[tok], &[greedy], &[(idx + 1) as u64]).unwrap()[0].clone();
        }
        assert_eq!(
            st.token_id, t0_p8.token_id,
            "B4.1 ({tag}) step-by-step decode argmax must match batched prefill (m=8 > topk=4)"
        );
        let lp_diff = (st.logprob.unwrap() - t0_p8.logprob.unwrap()).abs();
        assert!(
            lp_diff < 2e-3,
            "B4.1 ({tag}) step-by-step decode vs batched prefill logprob diff too large: {lp_diff}"
        );

        // 3. STRICT 0-ULP B=1 == B=4 Batch Invariance (with CUDA Graphs!)
        for sid in 0..4 {
            eng.batch_reset_slot(sid).unwrap();
        }
        let _ = eng.batch_prefill_chunk_sampled(0, &[1, 2, 3, 4], false, greedy, 0).unwrap();
        let t0_b4 = eng.batch_prefill_chunk_sampled(1, &prompt, true, greedy, 0).unwrap().unwrap();
        let _ = eng.batch_prefill_chunk_sampled(2, &[8, 9], false, greedy, 0).unwrap();
        let _ = eng.batch_prefill_chunk_sampled(3, &[20, 21, 22, 23, 24], false, greedy, 0).unwrap();
        let b4 = eng
            .batch_step_sampled(&[0, 1, 2, 3], &[5, t0_b4.token_id, 10, 25], &[greedy; 4], &[1; 4])
            .unwrap();
        assert_eq!(
            b4[1].logprob.unwrap().to_bits(),
            d1[0].logprob.unwrap().to_bits(),
            "B4.1 ({tag}) B=4 must be 0-ULP identical to B=1"
        );

        // 4. STRICT 0-ULP Preemption Save/Restore (3 split Conv1D states + GDP states + NoPE MQA KV + Indexer K!)
        eng.batch_reset_slot(0).unwrap();
        let pt0 = eng.batch_prefill_chunk_sampled(0, &prompt, true, greedy, 0).unwrap().unwrap();
        let pd1 = eng.batch_step_sampled(&[0], &[pt0.token_id], &[greedy], &[1]).unwrap();
        let snap = eng.batch_save_slot_to_ram(0).unwrap().unwrap();
        eng.batch_free_slot(0);
        let _ = eng.batch_prefill_chunk_sampled(0, &[60, 59, 58, 57, 56, 55], true, greedy, 0).unwrap();
        eng.batch_free_slot(0);
        assert!(eng.batch_restore_slot_from_ram(0, &snap).unwrap());
        let pd2 = eng.batch_step_sampled(&[0], &[pd1[0].token_id], &[greedy], &[2]).unwrap();
        assert_eq!(
            pd2[0].logprob.unwrap().to_bits(),
            d2[0].logprob.unwrap().to_bits(),
            "B4.1 ({tag}) preemption save/restore must be 0-ULP identical"
        );

        drop(eng);
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn sprint2_b5_kda_lightning_minimax_m25_live_gpu_parity_bi_preempt_and_fail_closed() {
    use cocoon_engine::blocks::block_engine::{BlockLayerRoute, BlockMoeScoring};
    use cocoon_engine::blocks::BlockEngine;
    use cocoon_engine::model_spec::{LayerFfnKind, LayerMixerKind};
    use cocoon_engine::sampling::SampleSpec;
    use cocoon_nv::CocoonNvBackend;

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-30)
    }

    // ------------------------------------------------------------------------
    // 1. Exact real HF config parsing & Lean-4 GPU support checks:
    //    - moonshotai/Kimi-Linear-48B-A3B-Instruct (27 layers = 20 KDA + 7 NoPE MLA)
    //    - MiniMaxAI/MiniMax-M1-40k (80 layers = 70 Lightning + 10 Partial-RoPE GQA)
    //    - MiniMaxAI/MiniMax-M2.5 (62 Full GQA, per-layer QK-Norm, FP8-b128 MoE)
    // ------------------------------------------------------------------------
    let kimi_real_cfg = r#"{
        "model_type": "kimi_linear",
        "hidden_size": 2304,
        "intermediate_size": 9216,
        "moe_intermediate_size": 1024,
        "num_hidden_layers": 27,
        "first_k_dense_replace": 1,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "head_dim": 72,
        "kv_lora_rank": 512,
        "q_lora_rank": null,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "mla_use_nope": true,
        "linear_attn_config": {
            "num_heads": 32,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "kda_layers": [1,2,3,5,6,7,9,10,11,13,14,15,17,18,19,21,22,23,25,26],
            "full_attn_layers": [4,8,12,16,20,24,27]
        },
        "num_experts": 256,
        "num_experts_per_token": 8,
        "num_shared_experts": 1,
        "num_expert_group": 1,
        "topk_group": 1,
        "moe_router_activation_func": "sigmoid",
        "moe_renormalize": true,
        "routed_scaling_factor": 2.446,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "vocab_size": 163840
    }"#;
    let cfg_kl = BlockModelConfig::from_json_str(kimi_real_cfg, QuantScheme::Bf16).expect("parse real Kimi-Linear");
    assert!(cfg_kl.mla_use_nope && cfg_kl.has_kda() && cfg_kl.has_mla());
    assert_eq!(cfg_kl.shared_expert_intermediate_size, 1024);
    assert_eq!(cfg_kl.moe_scoring, BlockMoeScoring::Sigmoid);
    let spec_kl = cfg_kl.to_model_spec();
    let plan_kl = BlockExecutionPlan::from_spec(&spec_kl, &cfg_kl).expect("plan real Kimi-Linear");
    assert_eq!(plan_kl.num_kda_layers, 20);
    assert_eq!(plan_kl.num_mla_layers, 7);
    assert_eq!(plan_kl.conv_state_bytes_per_layer, 147_456);
    assert_eq!(plan_kl.gdn_state_bytes_per_layer, 2_097_152);
    BlockEngine::validate_gpu_support(&cfg_kl, &spec_kl).expect("real Kimi-Linear passes Lean-4 bounds");

    let mm1_real_cfg = r#"{
        "model_type": "minimax_m1",
        "hidden_size": 6144,
        "intermediate_size": 9216,
        "num_hidden_layers": 80,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "rotary_dim": 64,
        "rope_theta": 10000000,
        "rms_norm_eps": 1e-5,
        "postnorm": true,
        "layernorm_linear_attention_alpha": 3.5565588200778455,
        "layernorm_linear_attention_beta": 1.0,
        "layernorm_full_attention_alpha": 3.5565588200778455,
        "layernorm_full_attention_beta": 1.0,
        "layernorm_mlp_alpha": 3.5565588200778455,
        "layernorm_mlp_beta": 1.0,
        "num_local_experts": 32,
        "num_experts_per_tok": 2,
        "attn_type_list": [0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1],
        "tie_word_embeddings": false,
        "vocab_size": 200064
    }"#;
    let cfg_mm1 = BlockModelConfig::from_json_str(mm1_real_cfg, QuantScheme::Bf16).expect("parse real MiniMax-M1");
    assert!(cfg_mm1.postnorm && cfg_mm1.has_lightning());
    assert!((cfg_mm1.partial_rotary_factor - 0.5).abs() < 1e-6);
    let spec_mm1 = cfg_mm1.to_model_spec();
    let plan_mm1 = BlockExecutionPlan::from_spec(&spec_mm1, &cfg_mm1).expect("plan real MiniMax-M1");
    assert_eq!(plan_mm1.num_lightning_layers, 70);
    assert_eq!(plan_mm1.num_attn_layers, 10);
    assert_eq!(plan_mm1.conv_state_bytes_per_layer, 0, "Pure Lightning allocates 0 conv state bytes");
    assert_eq!(plan_mm1.gdn_state_bytes_per_layer, 4_194_304);
    BlockEngine::validate_gpu_support(&cfg_mm1, &spec_mm1).expect("real MiniMax-M1 passes Lean-4 bounds");

    let mm25_real_cfg = r#"{
        "model_type": "minimax_m2",
        "hidden_size": 3072,
        "intermediate_size": 1536,
        "num_hidden_layers": 62,
        "num_attention_heads": 48,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "rotary_dim": 64,
        "rope_theta": 5000000,
        "rms_norm_eps": 1e-6,
        "use_qk_norm": true,
        "qk_norm_type": "per_layer",
        "scoring_func": "sigmoid",
        "use_routing_bias": true,
        "num_local_experts": 256,
        "num_experts_per_tok": 8,
        "attn_type_list": [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],
        "tie_word_embeddings": false,
        "vocab_size": 200064
    }"#;
    let cfg_mm25 = BlockModelConfig::from_json_str(mm25_real_cfg, QuantScheme::Fp8Block128).expect("parse real MiniMax-M2.5");
    assert!(cfg_mm25.qk_norm_per_layer && !cfg_mm25.has_lightning());
    assert_eq!(cfg_mm25.moe_scoring, BlockMoeScoring::Sigmoid);
    let spec_mm25 = cfg_mm25.to_model_spec();
    let plan_mm25 = BlockExecutionPlan::from_spec(&spec_mm25, &cfg_mm25).expect("plan real MiniMax-M2.5");
    assert_eq!(plan_mm25.num_attn_layers, 62);
    assert_eq!(plan_mm25.num_linear_layers, 0);
    BlockEngine::validate_gpu_support(&cfg_mm25, &spec_mm25).expect("real MiniMax-M2.5 passes Lean-4 bounds");

    // 2. Fail-closed checks: Kimi-K3 / MiniMax-M3 unimplemented blocks + OOB B5 dims
    for bad in [
        r#"{"model_type":"kimi_k3","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"vocab_size":64,"attn_res_block_size":8}"#,
        r#"{"model_type":"kimi_k3","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"vocab_size":64,"mla_use_output_gate":true}"#,
        r#"{"model_type":"kimi_k3","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"vocab_size":64,"linear_attn_config":{"num_heads":4,"head_dim":64,"kda_layers":[1],"full_attn_layers":[2],"use_full_rank_gate":true}}"#,
        r#"{"model_type":"minimax_m3","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"vocab_size":64,"sparse_attention_config":{"use_sparse_attention":true}}"#,
        r#"{"model_type":"minimax_m3","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"vocab_size":64,"hidden_act":"swigluoai"}"#,
    ] {
        assert!(BlockModelConfig::from_json_str(bad, QuantScheme::Bf16).is_err(), "must fail closed: {bad}");
    }
    let oob_kda = BlockModelConfig::from_json_str(
        r#"{"model_type":"kimi_linear","hidden_size":64,"num_hidden_layers":1,"num_attention_heads":4,"vocab_size":64,"linear_attn_config":{"num_heads":4,"head_dim":256,"short_conv_kernel_size":4,"kda_layers":[1],"full_attn_layers":[]}}"#,
        QuantScheme::Bf16,
    ).unwrap();
    assert!(BlockEngine::validate_gpu_support(&oob_kda, &oob_kda.to_model_spec()).is_err());
    let oob_ltn = BlockModelConfig::from_json_str(
        r#"{"model_type":"minimax_m1","hidden_size":64,"num_hidden_layers":1,"num_attention_heads":4,"head_dim":256,"vocab_size":64,"attn_type_list":[0]}"#,
        QuantScheme::Bf16,
    ).unwrap();
    assert!(BlockEngine::validate_gpu_support(&oob_ltn, &oob_ltn.to_model_spec()).is_err());

    // 3. Live GPU parity + 0-ULP invariance for Case D1/D2 (Kimi-Linear), Case E (MiniMax-M1), Case F (MiniMax-M2.5)
    let Ok(nv_probe) = CocoonNvBackend::init(0) else {
        if std::env::var("COCOON_REQUIRE_GPU").ok().as_deref() == Some("1") {
            panic!("COCOON_REQUIRE_GPU=1 set but CUDA unavailable");
        }
        eprintln!("[gpu-test-skip] sprint2_b5_kda_lightning_minimax_m25_live_gpu_parity_bi_preempt_and_fail_closed");
        return;
    };
    assert!(
        nv_probe.fn_blocks_kda_step.is_some()
            && nv_probe.fn_blocks_lightning_step.is_some()
            && nv_probe.fn_blocks_sigmoid_mul.is_some()
            && nv_probe.fn_blocks_scaled_residual_add.is_some()
            && nv_probe.fn_blocks_partial_rope.is_some(),
        "All 5 B5 PTX kernels must load cleanly on SM80+ GPU"
    );
    drop(nv_probe);

    let mut greedy = SampleSpec::default();
    greedy.want_logprobs = true;

    // ------------------------------------------------------------------------
    // Case D1 & D2: Kimi-Linear (2 KDA + 1 NoPE MLA, dense layer 0 + block_sparse_moe w1/w2/w3 + shared_experts)
    //   D1: standard softplus gate (Kimi-Linear-48B)
    //   D2: lower-bound gate_lower_bound=-5.0 (Kimi-K3 gate formula)
    // ------------------------------------------------------------------------
    for (tag, glb_json, seed) in [
        ("kimi_linear_std", "", 0xB5_D101u64),
        ("kimi_linear_lb5", r#", "gate_lower_bound": -5.0"#, 0xB5_D202u64),
    ] {
        let j = format!(
            r#"{{
                "model_type": "kimi_linear",
                "hidden_size": 64,
                "intermediate_size": 128,
                "moe_intermediate_size": 64,
                "num_hidden_layers": 3,
                "first_k_dense_replace": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "head_dim": 16,
                "kv_lora_rank": 32,
                "q_lora_rank": null,
                "qk_nope_head_dim": 16,
                "qk_rope_head_dim": 16,
                "v_head_dim": 16,
                "mla_use_nope": true,
                "linear_attn_config": {{
                    "num_heads": 4,
                    "head_dim": 32,
                    "short_conv_kernel_size": 4,
                    "kda_layers": [1, 2],
                    "full_attn_layers": [3]{glb_json}
                }},
                "num_experts": 8,
                "num_experts_per_token": 2,
                "num_shared_experts": 1,
                "num_expert_group": 1,
                "topk_group": 1,
                "moe_router_activation_func": "sigmoid",
                "moe_renormalize": true,
                "routed_scaling_factor": 2.446,
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "tie_word_embeddings": false,
                "vocab_size": 64
            }}"#
        );
        let cfg = BlockModelConfig::from_json_str(&j, QuantScheme::Bf16).unwrap();
        let cpu = CpuBlockModel::synthetic_deterministic(cfg, seed);
        let dir = unique_tmp_dir(&format!("b5_{tag}"));
        cpu.write_safetensors_dir(&dir).unwrap();
        assert!(matches!(cpu.spec.layers[0].mixer, LayerMixerKind::KimiDeltaAttention));
        assert!(matches!(cpu.spec.layers[0].ffn, LayerFfnKind::DenseSwiGlu { .. }));
        assert!(matches!(cpu.spec.layers[2].mixer, LayerMixerKind::LatentMla { .. }));
        assert!(matches!(cpu.spec.layers[2].ffn, LayerFfnKind::RoutedMoe { .. }));

        let prompt: Vec<u32> = vec![2, 7, 13, 19, 25, 31, 37, 43];
        let mut cs = CpuBlockSession::new(&cpu, 2, 256, 16).unwrap();
        let s0 = cs.batch_alloc_slot().unwrap();
        let cpu_logits = cs.prefill_slot(s0, &prompt).unwrap();
        let cpu_tok0 = CpuBlockSession::argmax(&cpu_logits);
        let cpu_dec1 = cs.decode_batch(&[s0], &[cpu_tok0]).unwrap()[0].clone();
        let cpu_tok1 = CpuBlockSession::argmax(&cpu_dec1);

        let nv = CocoonNvBackend::init(0).unwrap();
        let mut eng = BlockEngine::load(nv, &dir, 256).expect("BlockEngine::load B5 KDA failed");
        assert_eq!(eng.numeric_profile().kernel_family_gdn, "kda_channel_decay_f32");

        let gpu_logits = eng.eval_next_token_logits(&prompt).unwrap();
        let cos = cosine_sim(&cpu_logits, &gpu_logits);
        let gpu_tok0 = CpuBlockSession::argmax(&gpu_logits);
        eprintln!("[B5-GPU-{tag}] KDA+NoPE-MLA+block_sparse_moe: cos={cos:.6} cpu_tok={cpu_tok0} gpu_tok={gpu_tok0}");
        assert!(cos >= 0.9990, "B5 {tag} GPU vs f64 CPU parity failed: cos={cos}");
        assert_eq!(gpu_tok0, cpu_tok0, "B5 {tag} prefill argmax mismatch");

        eng.batch_reset_slot(0).unwrap();
        let t0 = eng.batch_prefill_chunk_sampled(0, &prompt, true, greedy, 0).unwrap().unwrap();
        let d1 = eng.batch_step_sampled(&[0], &[t0.token_id], &[greedy], &[1]).unwrap();
        let d2 = eng.batch_step_sampled(&[0], &[d1[0].token_id], &[greedy], &[2]).unwrap();
        assert_eq!(d1[0].token_id, cpu_tok1, "B5 {tag} decode step 1 argmax mismatch");

        // 0-ULP chunked prefill == batched prefill
        eng.batch_reset_slot(0).unwrap();
        let mut ch = eng.batch_prefill_chunk_sampled(0, &prompt[..1], true, greedy, 0).unwrap().unwrap();
        for &tok in &prompt[1..] {
            ch = eng.batch_prefill_chunk_sampled(0, &[tok], true, greedy, 0).unwrap().unwrap();
        }
        assert_eq!(ch.logprob.unwrap().to_bits(), t0.logprob.unwrap().to_bits(), "B5 {tag} chunked prefill 0-ULP mismatch");

        // 0-ULP B=1 == B=4 with CUDA Graphs
        for sid in 0..4 {
            eng.batch_reset_slot(sid).unwrap();
        }
        let _ = eng.batch_prefill_chunk_sampled(0, &[1, 2, 3], false, greedy, 0).unwrap();
        let tb4 = eng.batch_prefill_chunk_sampled(1, &prompt, true, greedy, 0).unwrap().unwrap();
        let _ = eng.batch_prefill_chunk_sampled(2, &[9, 10, 11, 12], false, greedy, 0).unwrap();
        let _ = eng.batch_prefill_chunk_sampled(3, &[20, 21], false, greedy, 0).unwrap();
        let b4 = eng.batch_step_sampled(&[0, 1, 2, 3], &[4, tb4.token_id, 13, 22], &[greedy; 4], &[1; 4]).unwrap();
        assert_eq!(b4[1].logprob.unwrap().to_bits(), d1[0].logprob.unwrap().to_bits(), "B5 {tag} B=4 0-ULP mismatch");

        // 0-ULP Preemption Save/Restore
        eng.batch_reset_slot(0).unwrap();
        let pt0 = eng.batch_prefill_chunk_sampled(0, &prompt, true, greedy, 0).unwrap().unwrap();
        let pd1 = eng.batch_step_sampled(&[0], &[pt0.token_id], &[greedy], &[1]).unwrap();
        let snap = eng.batch_save_slot_to_ram(0).unwrap().unwrap();
        eng.batch_free_slot(0);
        let _ = eng.batch_prefill_chunk_sampled(0, &[60, 59, 58, 57], true, greedy, 0).unwrap();
        eng.batch_free_slot(0);
        assert!(eng.batch_restore_slot_from_ram(0, &snap).unwrap());
        let pd2 = eng.batch_step_sampled(&[0], &[pd1[0].token_id], &[greedy], &[2]).unwrap();
        assert_eq!(pd2[0].logprob.unwrap().to_bits(), d2[0].logprob.unwrap().to_bits(), "B5 {tag} preemption 0-ULP mismatch");

        drop(eng);
        let _ = fs::remove_dir_all(&dir);
    }

    // ------------------------------------------------------------------------
    // Case E: MiniMax-M1 (2 Lightning ALiBi + 1 Partial-RoPE GQA rotary_dim=32/head_dim=64
    //         + postnorm=true + alpha=3.5565588/beta=1.0 + Softmax block_sparse_moe w1/w2/w3)
    // ------------------------------------------------------------------------
    let mm1_json = r#"{
        "model_type": "minimax_m1",
        "hidden_size": 64,
        "intermediate_size": 64,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "rotary_dim": 32,
        "rope_theta": 10000000.0,
        "rms_norm_eps": 1e-5,
        "postnorm": true,
        "layernorm_linear_attention_alpha": 3.5565588200778455,
        "layernorm_linear_attention_beta": 1.0,
        "layernorm_full_attention_alpha": 3.5565588200778455,
        "layernorm_full_attention_beta": 1.0,
        "layernorm_mlp_alpha": 3.5565588200778455,
        "layernorm_mlp_beta": 1.0,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
        "attn_type_list": [0, 0, 1],
        "tie_word_embeddings": false,
        "vocab_size": 64
    }"#;
    let cfg_e = BlockModelConfig::from_json_str(mm1_json, QuantScheme::Bf16).unwrap();
    let cpu_e = CpuBlockModel::synthetic_deterministic(cfg_e, 0xB5_E103);
    let dir_e = unique_tmp_dir("b5_minimax_m1");
    cpu_e.write_safetensors_dir(&dir_e).unwrap();
    assert!(matches!(cpu_e.plan.routes[0], BlockLayerRoute::LightningAttention { linear_idx: 0 }));
    assert!(matches!(cpu_e.plan.routes[2], BlockLayerRoute::Attention { attn_idx: 0, .. }));

    let prompt_e: Vec<u32> = vec![4, 10, 16, 22, 28, 34, 40, 46];
    let mut cs_e = CpuBlockSession::new(&cpu_e, 2, 256, 16).unwrap();
    let se0 = cs_e.batch_alloc_slot().unwrap();
    let cpu_logits_e = cs_e.prefill_slot(se0, &prompt_e).unwrap();
    let cpu_tok0_e = CpuBlockSession::argmax(&cpu_logits_e);
    let cpu_dec1_e = cs_e.decode_batch(&[se0], &[cpu_tok0_e]).unwrap()[0].clone();
    let cpu_tok1_e = CpuBlockSession::argmax(&cpu_dec1_e);

    let nv_e = CocoonNvBackend::init(0).unwrap();
    let mut eng_e = BlockEngine::load(nv_e, &dir_e, 256).expect("BlockEngine::load B5 MiniMax-M1 failed");
    assert_eq!(eng_e.numeric_profile().kernel_family_gdn, "lightning_alibi_f32");

    let gpu_logits_e = eng_e.eval_next_token_logits(&prompt_e).unwrap();
    let cos_e = cosine_sim(&cpu_logits_e, &gpu_logits_e);
    let gpu_tok0_e = CpuBlockSession::argmax(&gpu_logits_e);
    eprintln!("[B5-GPU-MiniMax-M1] Lightning+PartialRoPE-GQA+PostNorm+block_sparse_moe: cos={cos_e:.6} cpu_tok={cpu_tok0_e} gpu_tok={gpu_tok0_e}");
    assert!(cos_e >= 0.9990, "B5 MiniMax-M1 GPU vs f64 CPU parity failed: cos={cos_e}");
    assert_eq!(gpu_tok0_e, cpu_tok0_e, "B5 MiniMax-M1 prefill argmax mismatch");

    eng_e.batch_reset_slot(0).unwrap();
    let t0_e = eng_e.batch_prefill_chunk_sampled(0, &prompt_e, true, greedy, 0).unwrap().unwrap();
    let d1_e = eng_e.batch_step_sampled(&[0], &[t0_e.token_id], &[greedy], &[1]).unwrap();
    let d2_e = eng_e.batch_step_sampled(&[0], &[d1_e[0].token_id], &[greedy], &[2]).unwrap();
    assert_eq!(d1_e[0].token_id, cpu_tok1_e, "B5 MiniMax-M1 decode step 1 argmax mismatch");

    // 0-ULP chunked prefill == batched prefill
    eng_e.batch_reset_slot(0).unwrap();
    let mut ch_e = eng_e.batch_prefill_chunk_sampled(0, &prompt_e[..1], true, greedy, 0).unwrap().unwrap();
    for &tok in &prompt_e[1..] {
        ch_e = eng_e.batch_prefill_chunk_sampled(0, &[tok], true, greedy, 0).unwrap().unwrap();
    }
    assert_eq!(ch_e.logprob.unwrap().to_bits(), t0_e.logprob.unwrap().to_bits(), "B5 MiniMax-M1 chunked prefill 0-ULP mismatch");

    // 0-ULP B=1 == B=4 with CUDA Graphs
    for sid in 0..4 {
        eng_e.batch_reset_slot(sid).unwrap();
    }
    let _ = eng_e.batch_prefill_chunk_sampled(0, &[1, 2], false, greedy, 0).unwrap();
    let tb4_e = eng_e.batch_prefill_chunk_sampled(1, &prompt_e, true, greedy, 0).unwrap().unwrap();
    let _ = eng_e.batch_prefill_chunk_sampled(2, &[7, 8, 9], false, greedy, 0).unwrap();
    let _ = eng_e.batch_prefill_chunk_sampled(3, &[15, 16, 17, 18], false, greedy, 0).unwrap();
    let b4_e = eng_e.batch_step_sampled(&[0, 1, 2, 3], &[3, tb4_e.token_id, 10, 19], &[greedy; 4], &[1; 4]).unwrap();
    assert_eq!(b4_e[1].logprob.unwrap().to_bits(), d1_e[0].logprob.unwrap().to_bits(), "B5 MiniMax-M1 B=4 0-ULP mismatch");

    // 0-ULP Preemption Save/Restore (conv_state=0 B + Lightning recurrent states + Paged KV!)
    eng_e.batch_reset_slot(0).unwrap();
    let pt0_e = eng_e.batch_prefill_chunk_sampled(0, &prompt_e, true, greedy, 0).unwrap().unwrap();
    let pd1_e = eng_e.batch_step_sampled(&[0], &[pt0_e.token_id], &[greedy], &[1]).unwrap();
    let snap_e = eng_e.batch_save_slot_to_ram(0).unwrap().unwrap();
    eng_e.batch_free_slot(0);
    let _ = eng_e.batch_prefill_chunk_sampled(0, &[60, 59, 58, 57, 56], true, greedy, 0).unwrap();
    eng_e.batch_free_slot(0);
    assert!(eng_e.batch_restore_slot_from_ram(0, &snap_e).unwrap());
    let pd2_e = eng_e.batch_step_sampled(&[0], &[pd1_e[0].token_id], &[greedy], &[2]).unwrap();
    assert_eq!(pd2_e[0].logprob.unwrap().to_bits(), d2_e[0].logprob.unwrap().to_bits(), "B5 MiniMax-M1 preemption 0-ULP mismatch");
    drop(eng_e);
    let _ = fs::remove_dir_all(&dir_e);

    // ------------------------------------------------------------------------
    // Case F: MiniMax-M2.5 (Full GQA + qk_norm_type="per_layer" + rotary_dim=32/head_dim=64
    //         + FP8-b128 block_sparse_moe Sigmoid+Bias w1/w2/w3 + weight_scale_inv)
    // ------------------------------------------------------------------------
    let mm25_json = r#"{
        "model_type": "minimax_m2",
        "hidden_size": 128,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "rotary_dim": 32,
        "rope_theta": 5000000.0,
        "rms_norm_eps": 1e-6,
        "use_qk_norm": true,
        "qk_norm_type": "per_layer",
        "scoring_func": "sigmoid",
        "use_routing_bias": true,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
        "attn_type_list": [1, 1],
        "tie_word_embeddings": false,
        "vocab_size": 64
    }"#;
    let cfg_f = BlockModelConfig::from_json_str(mm25_json, QuantScheme::Fp8Block128).unwrap();
    let cpu_f = CpuBlockModel::synthetic_deterministic(cfg_f, 0xB5_F104);
    let dir_f = unique_tmp_dir("b5_minimax_m25_fp8");
    cpu_f.write_safetensors_dir(&dir_f).unwrap();

    let prompt_f: Vec<u32> = vec![3, 9, 15, 21, 27, 33, 39];
    let mut cs_f = CpuBlockSession::new(&cpu_f, 2, 256, 16).unwrap();
    let sf0 = cs_f.batch_alloc_slot().unwrap();
    let cpu_logits_f = cs_f.prefill_slot(sf0, &prompt_f).unwrap();
    let cpu_tok0_f = CpuBlockSession::argmax(&cpu_logits_f);
    let cpu_dec1_f = cs_f.decode_batch(&[sf0], &[cpu_tok0_f]).unwrap()[0].clone();
    let cpu_tok1_f = CpuBlockSession::argmax(&cpu_dec1_f);

    let nv_f = CocoonNvBackend::init(0).unwrap();
    let mut eng_f = BlockEngine::load(nv_f, &dir_f, 256).expect("BlockEngine::load B5 MiniMax-M2.5 FP8 failed");
    assert_eq!(eng_f.numeric_profile().dense_dtype, "fp8_b128");
    assert_eq!(eng_f.numeric_profile().kernel_family_moe, "blocks_moe_grouped_sigmoid_fp8_b128");

    let gpu_logits_f = eng_f.eval_next_token_logits(&prompt_f).unwrap();
    let cos_f = cosine_sim(&cpu_logits_f, &gpu_logits_f);
    let gpu_tok0_f = CpuBlockSession::argmax(&gpu_logits_f);
    eprintln!("[B5-GPU-MiniMax-M2.5-FP8] per-layer QK-Norm+PartialRoPE+FP8-b128 block_sparse_moe: cos={cos_f:.6} cpu_tok={cpu_tok0_f} gpu_tok={gpu_tok0_f}");
    assert!(cos_f >= 0.9990, "B5 MiniMax-M2.5 FP8 GPU vs f64 CPU parity failed: cos={cos_f}");
    assert_eq!(gpu_tok0_f, cpu_tok0_f, "B5 MiniMax-M2.5 FP8 prefill argmax mismatch");

    eng_f.batch_reset_slot(0).unwrap();
    let t0_f = eng_f.batch_prefill_chunk_sampled(0, &prompt_f, true, greedy, 0).unwrap().unwrap();
    let d1_f = eng_f.batch_step_sampled(&[0], &[t0_f.token_id], &[greedy], &[1]).unwrap();
    let d2_f = eng_f.batch_step_sampled(&[0], &[d1_f[0].token_id], &[greedy], &[2]).unwrap();
    assert_eq!(d1_f[0].token_id, cpu_tok1_f, "B5 MiniMax-M2.5 FP8 decode step 1 argmax mismatch");

    // 0-ULP B=1 == B=4 with CUDA Graphs
    for sid in 0..4 {
        eng_f.batch_reset_slot(sid).unwrap();
    }
    let _ = eng_f.batch_prefill_chunk_sampled(0, &[1, 2, 3], false, greedy, 0).unwrap();
    let tb4_f = eng_f.batch_prefill_chunk_sampled(1, &prompt_f, true, greedy, 0).unwrap().unwrap();
    let _ = eng_f.batch_prefill_chunk_sampled(2, &[7, 8], false, greedy, 0).unwrap();
    let _ = eng_f.batch_prefill_chunk_sampled(3, &[15, 16, 17, 18], false, greedy, 0).unwrap();
    let b4_f = eng_f.batch_step_sampled(&[0, 1, 2, 3], &[4, tb4_f.token_id, 9, 19], &[greedy; 4], &[1; 4]).unwrap();
    assert_eq!(b4_f[1].logprob.unwrap().to_bits(), d1_f[0].logprob.unwrap().to_bits(), "B5 MiniMax-M2.5 FP8 B=4 0-ULP mismatch");

    // 0-ULP Preemption Save/Restore
    eng_f.batch_reset_slot(0).unwrap();
    let pt0_f = eng_f.batch_prefill_chunk_sampled(0, &prompt_f, true, greedy, 0).unwrap().unwrap();
    let pd1_f = eng_f.batch_step_sampled(&[0], &[pt0_f.token_id], &[greedy], &[1]).unwrap();
    let snap_f = eng_f.batch_save_slot_to_ram(0).unwrap().unwrap();
    eng_f.batch_free_slot(0);
    let _ = eng_f.batch_prefill_chunk_sampled(0, &[60, 59, 58, 57], true, greedy, 0).unwrap();
    eng_f.batch_free_slot(0);
    assert!(eng_f.batch_restore_slot_from_ram(0, &snap_f).unwrap());
    let pd2_f = eng_f.batch_step_sampled(&[0], &[pd1_f[0].token_id], &[greedy], &[2]).unwrap();
    assert_eq!(pd2_f[0].logprob.unwrap().to_bits(), d2_f[0].logprob.unwrap().to_bits(), "B5 MiniMax-M2.5 FP8 preemption 0-ULP mismatch");
    drop(eng_f);
    let _ = fs::remove_dir_all(&dir_f);
}
