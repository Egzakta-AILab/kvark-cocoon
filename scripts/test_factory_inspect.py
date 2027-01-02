#!/usr/bin/env python3
"""Tests for PR F1: Unified Model Registry + `scripts/factory.py inspect`.

Verifies:
1. Single canonical registry `crates/cocoon-engine/model_registry.json` covers all 7 families,
   engine targets, chat template families, and support matrix model entries.
2. `scripts/factory.py inspect --model-dir <dir>` recognizes all 7 existing families identically
   to `cocoon-serve-core::detect_model_family` and classifies clean checkpoints as L0.
3. Tensor map accounts for 100% of checkpoint tensors (used or explicitly skipped with reason;
   unmapped tensors never silently pass as L0).
4. Unknown compute-affecting config fields fail closed (Factory never guesses).
5. Invented / unsupported architectures receive a clear rejection.
6. L1 (known blocks, new combo), L2 (1 missing block), and L3 (missing kernel/quant format)
   classifications behave deterministically.
7. `scripts/generate_support_matrix.py --check` reads from the unified registry and stays in sync.
"""
from __future__ import annotations

import json
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parent.parent
REGISTRY_PATH = REPO / "crates" / "cocoon-engine" / "model_registry.json"
FACTORY_SCRIPT = REPO / "scripts" / "factory.py"
MATRIX_SCRIPT = REPO / "scripts" / "generate_support_matrix.py"


def write_minimal_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    """Create a valid minimal .safetensors file with real header metadata and zero payload bytes."""
    dtype_bytes = {
        "F32": 4,
        "BF16": 2,
        "F16": 2,
        "F8_E4M3": 1,
        "U8": 1,
        "I64": 8,
        "I32": 4,
        "U32": 4,
    }
    header: dict[str, object] = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        elems = 1
        for d in shape:
            elems *= d
        nbytes = elems * dtype_bytes[dtype]
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(b"\x00" * offset)


def run_inspect(model_path: pathlib.Path, extra: list[str] | None = None) -> tuple[int, dict]:
    cmd = [sys.executable, str(FACTORY_SCRIPT), "inspect", "--model-dir", str(model_path), "--json"]
    if extra:
        cmd.extend(extra)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.stdout.strip(), f"empty stdout (rc={proc.returncode}, stderr={proc.stderr})"
    return proc.returncode, json.loads(proc.stdout)


def test_registry_exists_and_covers_all_7_families() -> None:
    assert REGISTRY_PATH.is_file(), f"Missing canonical registry: {REGISTRY_PATH}"
    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    fams = {f["id"]: f for f in reg["families"]}
    expected = {"qwen4", "qwen38", "qwen4_exp", "gemma4", "inkling2", "deepseek_v41", "olmoe_ccn", "muse_glimmer"}
    assert set(fams.keys()) == expected, f"Expected 8 families, got {set(fams.keys())}"
    for fid, entry in fams.items():
        for req in ("display_name", "engine_variant", "template_family", "detect", "supported_quants"):
            assert req in entry, f"Family {fid} missing {req}"
    assert "tree_models" in reg and len(reg["tree_models"]) >= 7


def test_all_7_existing_families_recognized_as_l0() -> None:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="test_f1_7fam_"))
    try:
        # 1. Qwen4 (H=2048, E=256)
        d_q4 = tmp / "qwen4"
        d_q4.mkdir()
        (d_q4 / "config.json").write_text(json.dumps({
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 2048,
                "num_hidden_layers": 2,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "vocab_size": 248320,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 262144,
                "layer_types": ["linear_attention", "full_attention"],
            },
        }), encoding="utf-8")
        (d_q4 / "tokenizer_config.json").write_text(json.dumps({
            "tokenizer_class": "Qwen2Tokenizer",
            "chat_template": "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}",
        }), encoding="utf-8")
        (d_q4 / "README.md").write_text("---\nlicense: apache-2.0\n---\n# Qwen4\n", encoding="utf-8")
        write_minimal_safetensors(d_q4 / "model.safetensors", {
            "model.language_model.embed_tokens.weight": ("BF16", [16, 16]),
            "model.language_model.norm.weight": ("BF16", [16]),
            "lm_head.weight": ("BF16", [16, 16]),
            "model.language_model.layers.0.input_layernorm.weight": ("BF16", [16]),
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": ("BF16", [16, 16]),
            "model.language_model.layers.0.mlp.gate.weight": ("BF16", [8, 16]),
            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": ("F8_E4M3", [16, 16]),
            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv": ("F32", [1, 1]),
            "model.visual.patch_embed.weight": ("BF16", [4, 4]),
        })
        rc, out = run_inspect(d_q4)
        assert rc == 0, out
        assert out["family"] == "qwen4", out
        assert out["engine_variant"] == "Qwen4", out
        assert out["template_family"] == "Qwen4", out
        assert out["level"] == "L0", out
        assert out["status"] == "ok", out
        assert out["license"] == "apache-2.0", out
        assert out["tensor_map"]["unmapped_count"] == 0, out["tensor_map"]
        # visual tensor must be explicitly skipped with a reason
        skipped = {t["name"]: t for t in out["tensor_map"]["tensors"] if t["status"] == "skipped"}
        assert "model.visual.patch_embed.weight" in skipped and skipped["model.visual.patch_embed.weight"]["reason"], skipped
        assert set(out["memory_estimate_per_gpu_gb"].keys()) >= {"1", "2", "4", "8"}, out

        # 2. Qwen4Exp (Qwen3.8-Flash-Next: qwen4_exp with H=2560, E=512)
        d_q4e = tmp / "qwen4_exp"
        d_q4e.mkdir()
        (d_q4e / "config.json").write_text(json.dumps({
            "model_type": "qwen4_exp",
            "text_config": {
                "model_type": "qwen4_exp_text",
                "hidden_size": 2560,
                "num_hidden_layers": 2,
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "moe_intermediate_size": 640,
                "vocab_size": 248320,
                "layer_types": ["linear_attention", "full_attention"],
            },
        }), encoding="utf-8")
        write_minimal_safetensors(d_q4e / "model.safetensors", {
            "model.language_model.embed_tokens.weight": ("BF16", [16, 16]),
            "model.language_model.hyper_connection_mixer.hc_norm.weight": ("BF16", [16]),
            "lm_head.weight": ("BF16", [16, 16]),
            "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight": ("BF16", [16]),
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": ("BF16", [16, 16]),
            "model.language_model.layers.0.mlp.gate.weight": ("BF16", [8, 16]),
        })
        rc, out = run_inspect(d_q4e)
        assert rc == 0 and out["family"] == "qwen4_exp" and out["level"] == "L0", out

        # 3. Qwen3.8 (qwen3_5 dense, no num_experts)
        d_q38 = tmp / "qwen38"
        d_q38.mkdir()
        (d_q38 / "config.json").write_text(json.dumps({
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 5120,
                "intermediate_size": 17408,
                "num_hidden_layers": 2,
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "vocab_size": 248320,
                "layer_types": ["linear_attention", "full_attention"],
            },
        }), encoding="utf-8")
        write_minimal_safetensors(d_q38 / "model.safetensors", {
            "model.language_model.embed_tokens.weight": ("BF16", [16, 16]),
            "model.language_model.norm.weight": ("BF16", [16]),
            "lm_head.weight": ("BF16", [16, 16]),
            "model.language_model.layers.0.input_layernorm.weight": ("BF16", [16]),
            "model.language_model.layers.0.mlp.gate_proj.weight": ("BF16", [16, 16]),
            "mtp.fc.weight": ("BF16", [16, 16]),
        })
        rc, out = run_inspect(d_q38)
        assert rc == 0 and out["family"] == "qwen38" and out["level"] == "L0", out

        # 4. Gemma-4
        d_g4 = tmp / "gemma4"
        d_g4.mkdir()
        (d_g4 / "config.json").write_text(json.dumps({
            "model_type": "gemma4",
            "architectures": ["Gemma4ForConditionalGeneration"],
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 5376,
                "intermediate_size": 21504,
                "num_hidden_layers": 2,
                "num_attention_heads": 32,
                "num_key_value_heads": 16,
                "head_dim": 256,
                "sliding_window": 1024,
                "vocab_size": 262144,
                "final_logit_softcapping": 30.0,
            },
        }), encoding="utf-8")
        write_minimal_safetensors(d_g4 / "model.safetensors", {
            "model.language_model.embed_tokens.weight": ("BF16", [16, 16]),
            "model.language_model.norm.weight": ("BF16", [16]),
            "model.language_model.layers.0.input_layernorm.weight": ("BF16", [16]),
            "model.language_model.layers.0.self_attn.q_proj.weight": ("BF16", [16, 16]),
            "model.language_model.layers.0.mlp.gate_proj.weight": ("BF16", [16, 16]),
            "model.vision_tower.patch_embedding.weight": ("BF16", [4, 4]),
        })
        rc, out = run_inspect(d_g4)
        assert rc == 0 and out["family"] == "gemma4" and out["level"] == "L0", out

        # 5. Inkling-2
        d_i2 = tmp / "inkling2"
        d_i2.mkdir()
        (d_i2 / "config.json").write_text(json.dumps({
            "model_type": "inkling2_loop",
            "architectures": ["Inkling2LoopForCausalLM"],
            "hidden_size": 2048,
            "intermediate_size": 768,
            "num_hidden_layers": 4,
            "n_routed_experts": 128,
            "num_experts_per_tok": 8,
            "vocab_size": 131072,
            "sliding_window_size": 512,
        }), encoding="utf-8")
        write_minimal_safetensors(d_i2 / "model.safetensors", {
            "model.llm.tok_embeddings.weight": ("BF16", [16, 16]),
            "model.llm.norm.weight": ("BF16", [16]),
            "model.llm.output.weight": ("BF16", [16, 16]),
            "model.llm.layers.0.attn_norm.weight": ("BF16", [16]),
            "model.llm.layers.0.mlp.gate.weight": ("BF16", [8, 16]),
        })
        rc, out = run_inspect(d_i2)
        assert rc == 0 and out["family"] == "inkling2" and out["level"] == "L0", out

        # 6. DeepSeek-V4.1 (backbone/config.json layout)
        d_ds = tmp / "dsv41"
        (d_ds / "backbone").mkdir(parents=True)
        (d_ds / "backbone" / "config.json").write_text(json.dumps({
            "model_type": "deepseek_v4",
            "architectures": ["DeepseekV4ForCausalLM"],
            "hidden_size": 5120,
            "num_hidden_layers": 2,
            "vocab_size": 129280,
            "engram_layer_ids": [1],
            "q_lora_rank": 1536,
        }), encoding="utf-8")
        write_minimal_safetensors(d_ds / "backbone" / "model.safetensors", {
            "model.embed_tokens.weight": ("BF16", [16, 16]),
            "model.norm.weight": ("BF16", [16]),
            "lm_head.weight": ("BF16", [16, 16]),
            "model.layers.0.input_layernorm.weight": ("BF16", [16]),
            "model.layers.0.self_attn.q_a_proj.weight": ("BF16", [16, 16]),
        })
        rc, out = run_inspect(d_ds)
        assert rc == 0 and out["family"] == "deepseek_v41" and out["level"] == "L0", out

        # 7. OLMoE .ccn archive file
        f_ccn = tmp / "olmoe.ccn"
        f_ccn.write_bytes(b"CCN1" + b"\x00" * 60)
        rc, out = run_inspect(f_ccn)
        assert rc == 0 and out["family"] == "olmoe_ccn" and out["level"] == "L0", out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_unknown_architecture_and_unknown_compute_field_rejected() -> None:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="test_f1_rej_"))
    try:
        # Fabricated architecture -> clear rejection
        d_fake = tmp / "fake_arch"
        d_fake.mkdir()
        (d_fake / "config.json").write_text(json.dumps({
            "model_type": "hyper_quantum_wormhole_v9",
            "architectures": ["HyperQuantumWormholeForCausalLM"],
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "vocab_size": 32000,
            "quantization_config": {"quant_method": "exotic_ternary_3bit"},
            "wormhole_curvature_alpha": 1.618,
        }), encoding="utf-8")
        rc, out = run_inspect(d_fake)
        assert rc != 0, f"Invented architecture must exit non-zero: {out}"
        assert out["status"] == "rejected", out
        assert out["family"] is None, out
        assert out["level"] == "L3", out
        assert any("wormhole_curvature_alpha" in m or "exotic_ternary_3bit" in m for m in out["missing"]), out

        # Known architecture with unknown compute-affecting field -> fail-closed!
        d_unk_field = tmp / "qwen4_unknown_field"
        d_unk_field.mkdir()
        (d_unk_field / "config.json").write_text(json.dumps({
            "model_type": "qwen4_moe",
            "hidden_size": 2048,
            "num_hidden_layers": 2,
            "num_experts": 256,
            "vocab_size": 248320,
            "experimental_hyper_attention_scale": 0.37,
        }), encoding="utf-8")
        rc2, out2 = run_inspect(d_unk_field)
        assert rc2 != 0, f"Unknown compute field must fail closed: {out2}"
        assert out2["status"] == "rejected", out2
        assert "experimental_hyper_attention_scale" in out2["unknown_compute_fields"], out2

        # L1: unknown family name, but composed strictly from existing supported blocks + BF16 + clean tensor map
        d_l1 = tmp / "new_combo_l1"
        d_l1.mkdir()
        (d_l1 / "config.json").write_text(json.dumps({
            "model_type": "nova_dense_gqa",
            "architectures": ["NovaForCausalLM"],
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_hidden_layers": 2,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "rope_theta": 500000.0,
            "vocab_size": 65536,
            "max_position_embeddings": 32768,
            "torch_dtype": "bfloat16",
        }), encoding="utf-8")
        write_minimal_safetensors(d_l1 / "model.safetensors", {
            "model.embed_tokens.weight": ("BF16", [16, 16]),
            "model.norm.weight": ("BF16", [16]),
            "lm_head.weight": ("BF16", [16, 16]),
            "model.layers.0.input_layernorm.weight": ("BF16", [16]),
            "model.layers.0.post_attention_layernorm.weight": ("BF16", [16]),
            "model.layers.0.self_attn.q_proj.weight": ("BF16", [16, 16]),
            "model.layers.0.self_attn.k_proj.weight": ("BF16", [16, 16]),
            "model.layers.0.self_attn.v_proj.weight": ("BF16", [16, 16]),
            "model.layers.0.self_attn.o_proj.weight": ("BF16", [16, 16]),
            "model.layers.0.mlp.gate_proj.weight": ("BF16", [16, 16]),
            "model.layers.0.mlp.up_proj.weight": ("BF16", [16, 16]),
            "model.layers.0.mlp.down_proj.weight": ("BF16", [16, 16]),
        })
        rc3, out3 = run_inspect(d_l1)
        assert rc3 == 0, out3
        assert out3["level"] == "L1", out3
        assert out3["family"] is None, out3
        assert out3["tensor_map"]["unmapped_count"] == 0, out3["tensor_map"]

        # L2: missing exactly one block (unsupported activation `relu_squared`)
        d_l2 = tmp / "new_block_l2"
        d_l2.mkdir()
        (d_l2 / "config.json").write_text(json.dumps({
            "model_type": "nova_relusq",
            "architectures": ["NovaForCausalLM"],
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_hidden_layers": 2,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "hidden_act": "relu_squared",
            "rms_norm_eps": 1e-6,
            "vocab_size": 65536,
            "torch_dtype": "bfloat16",
        }), encoding="utf-8")
        write_minimal_safetensors(d_l2 / "model.safetensors", {
            "model.embed_tokens.weight": ("BF16", [16, 16]),
            "model.norm.weight": ("BF16", [16]),
            "lm_head.weight": ("BF16", [16, 16]),
            "model.layers.0.input_layernorm.weight": ("BF16", [16]),
            "model.layers.0.self_attn.q_proj.weight": ("BF16", [16, 16]),
        })
        rc4, out4 = run_inspect(d_l2)
        assert rc4 == 0, out4
        assert out4["level"] == "L2", out4
        assert len(out4["missing"]) == 1 and "relu_squared" in out4["missing"][0], out4
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_phase_a_fail_closed_moe_rope_and_deepseek_v3_isolation() -> None:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="test_phase_a_fc_"))
    try:
        # 1. Unregistered MoE within proved BlockEngine B1 bounds (E<=1024, K<=16) classifies as L1;
        #    out-of-bounds MoE (E=2048) MUST fail closed (never L1).
        d_moe = tmp / "unreg_moe"
        d_moe.mkdir()
        (d_moe / "config.json").write_text(json.dumps({
            "model_type": "nova_moe_test",
            "architectures": ["NovaMoeForCausalLM"],
            "hidden_size": 2048,
            "intermediate_size": 4096,
            "num_hidden_layers": 2,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "hidden_act": "silu",
            "num_experts": 16,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 1024,
            "vocab_size": 32000,
            "torch_dtype": "bfloat16",
        }), encoding="utf-8")
        write_minimal_safetensors(d_moe / "model.safetensors", {
            "model.embed_tokens.weight": ("BF16", [16, 16]),
            "model.norm.weight": ("BF16", [16]),
            "lm_head.weight": ("BF16", [16, 16]),
            "model.layers.0.input_layernorm.weight": ("BF16", [16]),
            "model.layers.0.self_attn.q_proj.weight": ("BF16", [16, 16]),
            "model.layers.0.mlp.gate.weight": ("BF16", [16, 16]),
            "model.layers.0.mlp.experts.0.gate_proj.weight": ("BF16", [16, 16]),
        })
        rc, out = run_inspect(d_moe)
        assert rc == 0 and out["level"] == "L1", f"Supported B1 GPU MoE should classify as L1: {out}"

        d_moe_oob = tmp / "unreg_moe_oob"
        d_moe_oob.mkdir()
        (d_moe_oob / "config.json").write_text(json.dumps({
            "model_type": "nova_moe_oob",
            "architectures": ["NovaMoeForCausalLM"],
            "hidden_size": 2048,
            "intermediate_size": 4096,
            "num_hidden_layers": 2,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "hidden_act": "silu",
            "num_experts": 2048,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 1024,
            "vocab_size": 32000,
            "torch_dtype": "bfloat16",
        }), encoding="utf-8")
        write_minimal_safetensors(d_moe_oob / "model.safetensors", {
            "model.embed_tokens.weight": ("BF16", [16, 16]),
            "model.norm.weight": ("BF16", [16]),
            "lm_head.weight": ("BF16", [16, 16]),
            "model.layers.0.input_layernorm.weight": ("BF16", [16]),
            "model.layers.0.self_attn.q_proj.weight": ("BF16", [16, 16]),
        })
        _rc_oob, out_oob = run_inspect(d_moe_oob)
        assert out_oob["level"] != "L1", f"Out-of-bounds MoE E=2048 must not be L1: {out_oob}"
        assert any("unsupported_moe_shape" in m for m in out_oob["missing"]), out_oob

        # 2. Implemented B1 RoPE scaling (`linear`, `yarn`, `proportional`, `llama3`) classifies as L1;
        #    multimodal `mrope` and unknown `rope_type` MUST fail closed (never L1).
        for rt in ("linear", "yarn", "proportional", "llama3"):
            d_rope = tmp / f"unreg_rope_{rt}"
            d_rope.mkdir()
            (d_rope / "config.json").write_text(json.dumps({
                "model_type": f"nova_dense_{rt}",
                "architectures": ["NovaForCausalLM"],
                "hidden_size": 2048,
                "intermediate_size": 4096,
                "num_hidden_layers": 2,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "hidden_act": "silu",
                "vocab_size": 32000,
                "rope_scaling": {"rope_type": rt, "factor": 2.0},
                "torch_dtype": "bfloat16",
            }), encoding="utf-8")
            write_minimal_safetensors(d_rope / "model.safetensors", {
                "model.embed_tokens.weight": ("BF16", [16, 16]),
                "model.norm.weight": ("BF16", [16]),
                "lm_head.weight": ("BF16", [16, 16]),
                "model.layers.0.input_layernorm.weight": ("BF16", [16]),
                "model.layers.0.self_attn.q_proj.weight": ("BF16", [16, 16]),
            })
            rc_r, r_out = run_inspect(d_rope)
            assert rc_r == 0 and r_out["level"] == "L1", f"Supported B1 RoPE '{rt}' should be L1: {r_out}"

        for rt in ("mrope", "exotic_rope_v9"):
            d_rope = tmp / f"unreg_rope_{rt}"
            d_rope.mkdir()
            (d_rope / "config.json").write_text(json.dumps({
                "model_type": f"nova_dense_{rt}",
                "architectures": ["NovaForCausalLM"],
                "hidden_size": 2048,
                "intermediate_size": 4096,
                "num_hidden_layers": 2,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "hidden_act": "silu",
                "vocab_size": 32000,
                "rope_scaling": {"rope_type": rt, "factor": 2.0},
                "torch_dtype": "bfloat16",
            }), encoding="utf-8")
            write_minimal_safetensors(d_rope / "model.safetensors", {
                "model.embed_tokens.weight": ("BF16", [16, 16]),
                "model.norm.weight": ("BF16", [16]),
                "lm_head.weight": ("BF16", [16, 16]),
                "model.layers.0.input_layernorm.weight": ("BF16", [16]),
                "model.layers.0.self_attn.q_proj.weight": ("BF16", [16, 16]),
            })
            _rc, r_out = run_inspect(d_rope)
            assert r_out["level"] != "L1", f"Unsupported RoPE '{rt}' must not classify as L1: {r_out}"
            assert any(f"unsupported_rope_type:{rt}" in m for m in r_out["missing"]), r_out

        # 3. `model_type: deepseek_v3` (Kimi-K2 / Kimi-K3 / DeepSeek-V3) MUST NOT falsely match deepseek_v41
        d_kimi = tmp / "kimi_k2_dsv3"
        d_kimi.mkdir()
        (d_kimi / "config.json").write_text(json.dumps({
            "model_type": "deepseek_v3",
            "architectures": ["DeepseekV3ForCausalLM"],
            "hidden_size": 7168,
            "num_hidden_layers": 61,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "n_routed_experts": 384,
            "num_experts_per_tok": 8,
            "kv_lora_rank": 512,
            "q_lora_rank": 1536,
            "vocab_size": 163840,
            "torch_dtype": "bfloat16",
        }), encoding="utf-8")
        rc_k, out_k = run_inspect(d_kimi)
        assert out_k["family"] != "deepseek_v41", f"deepseek_v3 hijacked by deepseek_v41: {out_k}"
        assert out_k["family"] is None, out_k
        assert rc_k != 0 and out_k["level"] == "L3", out_k
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_b2_mla_dsa_and_grouped_sigmoid_moe_l1() -> None:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="cocoon_f1_b2_"))
    try:
        # 1. GLM-5.3-Flash style Standard Latent MLA + Decoupled DSA + Grouped Sigmoid MoE -> L1
        d_glm = tmp / "glm53_flash"
        d_glm.mkdir()
        (d_glm / "config.json").write_text(json.dumps({
            "model_type": "glm_moe_dsa",
            "architectures": ["GlmMoeDsaForCausalLM"],
            "hidden_size": 4096,
            "intermediate_size": 10240,
            "moe_intermediate_size": 1536,
            "num_hidden_layers": 48,
            "first_k_dense_replace": 3,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "rope_interleave": True,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "n_routed_experts": 128,
            "n_shared_experts": 1,
            "num_experts_per_tok": 8,
            "n_group": 1,
            "topk_group": 1,
            "scoring_func": "sigmoid",
            "norm_topk_prob": True,
            "routed_scaling_factor": 2.5,
            "hidden_act": "silu",
            "vocab_size": 154880,
            "rope_scaling": {"rope_type": "yarn", "factor": 40.0, "mscale": 1.0, "mscale_all_dim": 1.0},
            "torch_dtype": "bfloat16",
        }), encoding="utf-8")
        write_minimal_safetensors(d_glm / "model.safetensors", {
            "model.embed_tokens.weight": ("BF16", [16, 16]),
            "model.norm.weight": ("BF16", [16]),
            "lm_head.weight": ("BF16", [16, 16]),
            "model.layers.0.input_layernorm.weight": ("BF16", [16]),
            "model.layers.0.self_attn.q_a_proj.weight": ("BF16", [16, 16]),
            "model.layers.0.self_attn.q_a_layernorm.weight": ("BF16", [16]),
            "model.layers.0.self_attn.q_b_proj.weight": ("BF16", [16, 16]),
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight": ("BF16", [16, 16]),
            "model.layers.0.self_attn.kv_a_layernorm.weight": ("BF16", [16]),
            "model.layers.0.self_attn.kv_b_proj.weight": ("BF16", [16, 16]),
            "model.layers.0.self_attn.o_proj.weight": ("BF16", [16, 16]),
            "model.layers.0.self_attn.indexer.wq_b.weight": ("BF16", [16, 16]),
            "model.layers.0.self_attn.indexer.wk.weight": ("BF16", [16, 16]),
            "model.layers.0.self_attn.indexer.k_norm.weight": ("BF16", [16]),
            "model.layers.0.self_attn.indexer.k_norm.bias": ("BF16", [16]),
            "model.layers.0.self_attn.indexer.weights_proj.weight": ("BF16", [16, 16]),
            "model.layers.3.mlp.gate.weight": ("BF16", [16, 16]),
            "model.layers.3.mlp.gate.e_score_correction_bias": ("F32", [16]),
            "model.layers.3.mlp.experts.0.gate_proj.weight": ("BF16", [16, 16]),
            "model.layers.3.mlp.shared_experts.gate_proj.weight": ("BF16", [16, 16]),
        })
        rc_g, out_g = run_inspect(d_glm)
        assert rc_g == 0 and out_g["level"] == "L1", f"GLM-5.3-Flash B2 should be L1: {out_g}"
        assert out_g["tensor_map"]["unmapped_count"] == 0, out_g

        # 2. Complete DeepSeek-V3 / Kimi-K2 MLA + Grouped Sigmoid MoE (n_group=8, topk_group=4) -> L1 (not hijacked by deepseek_v41)
        d_dsv3 = tmp / "deepseek_v3_complete"
        d_dsv3.mkdir()
        (d_dsv3 / "config.json").write_text(json.dumps({
            "model_type": "deepseek_v3",
            "architectures": ["DeepseekV3ForCausalLM"],
            "hidden_size": 7168,
            "intermediate_size": 18432,
            "moe_intermediate_size": 2048,
            "num_hidden_layers": 61,
            "first_k_dense_replace": 3,
            "num_attention_heads": 128,
            "num_key_value_heads": 128,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "n_routed_experts": 256,
            "n_shared_experts": 1,
            "num_experts_per_tok": 8,
            "n_group": 8,
            "topk_group": 4,
            "scoring_func": "sigmoid",
            "norm_topk_prob": True,
            "routed_scaling_factor": 2.5,
            "vocab_size": 129280,
            "torch_dtype": "bfloat16",
        }), encoding="utf-8")
        write_minimal_safetensors(d_dsv3 / "model.safetensors", {
            "model.embed_tokens.weight": ("BF16", [16, 16]),
            "model.norm.weight": ("BF16", [16]),
            "lm_head.weight": ("BF16", [16, 16]),
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight": ("BF16", [16, 16]),
            "model.layers.0.self_attn.kv_b_proj.weight": ("BF16", [16, 16]),
        })
        rc_d, out_d = run_inspect(d_dsv3)
        assert out_d["family"] is None and out_d["family"] != "deepseek_v41", out_d
        assert rc_d == 0 and out_d["level"] == "L1", f"Complete DeepSeek-V3 should be L1: {out_d}"

        # 3. Fail-closed on out-of-bounds B2 shapes (kv_lora_rank > 1024, index_topk > 2048, n_group > 32, unknown scoring_func)
        for tag, overrides, expected_err in [
            ("mla_rkv_oob", {"kv_lora_rank": 2048}, "unsupported_mla_shape"),
            ("dsa_topk_oob", {"index_n_heads": 32, "index_head_dim": 128, "index_topk": 4096}, "unsupported_dsa_shape"),
            ("moe_ngroup_oob", {"n_group": 64, "topk_group": 4}, "unsupported_grouped_moe_shape"),
            ("moe_scoring_bad", {"scoring_func": "entmax"}, "unsupported_moe_scoring_func"),
        ]:
            d_bad = tmp / tag
            d_bad.mkdir()
            cfg = {
                "model_type": "glm_moe_dsa",
                "hidden_size": 2048,
                "num_hidden_layers": 2,
                "num_attention_heads": 16,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "n_routed_experts": 128,
                "num_experts_per_tok": 8,
                "scoring_func": "sigmoid",
                "n_group": 8,
                "topk_group": 4,
                "vocab_size": 32000,
                "torch_dtype": "bfloat16",
            }
            cfg.update(overrides)
            (d_bad / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            _rc_b, out_b = run_inspect(d_bad)
            assert out_b["level"] != "L1", f"{tag} must not classify as L1: {out_b}"
            assert any(expected_err in m for m in out_b["missing"]), f"{tag}: expected {expected_err} in {out_b['missing']}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_b3_gemma4_moe_ple_kv_sharing_l1_and_dense_l0() -> None:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="cocoon_f1_b3_"))
    try:
        # 1. Dense Gemma-4-31B-IT stays on flagship L0 gemma4 family
        d_dense = tmp / "gemma4_31b_dense"
        d_dense.mkdir()
        (d_dense / "config.json").write_text(json.dumps({
            "model_type": "gemma4_text",
            "architectures": ["Gemma4ForConditionalGeneration"],
            "hidden_size": 5376,
            "intermediate_size": 21504,
            "num_hidden_layers": 60,
            "num_attention_heads": 32,
            "num_key_value_heads": 16,
            "num_global_key_value_heads": 4,
            "head_dim": 256,
            "global_head_dim": 512,
            "attention_k_eq_v": True,
            "sliding_window": 1024,
            "vocab_size": 262144,
            "torch_dtype": "bfloat16",
        }), encoding="utf-8")
        write_minimal_safetensors(d_dense / "model.safetensors", {
            "model.embed_tokens.weight": ("BF16", [16, 16]),
            "model.norm.weight": ("BF16", [16]),
            "model.layers.0.input_layernorm.weight": ("BF16", [16]),
            "model.layers.0.self_attn.q_proj.weight": ("BF16", [16, 16]),
        })
        rc_d, out_d = run_inspect(d_dense)
        assert rc_d == 0 and out_d["family"] == "gemma4" and out_d["level"] == "L0", out_d

        # 2. Gemma-4-26B-A4B (Parallel Dense + Routed GeGLU MoE, hd=256/512, k_eq_v, proportional RoPE) -> L1
        d_moe = tmp / "gemma4_26b_a4b"
        d_moe.mkdir()
        (d_moe / "config.json").write_text(json.dumps({
            "model_type": "gemma4",
            "architectures": ["Gemma4ForConditionalGeneration"],
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 2816,
                "intermediate_size": 2112,
                "moe_intermediate_size": 704,
                "num_hidden_layers": 30,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "num_global_key_value_heads": 2,
                "head_dim": 256,
                "global_head_dim": 512,
                "attention_k_eq_v": True,
                "enable_moe_block": True,
                "num_experts": 128,
                "top_k_experts": 8,
                "sliding_window": 1024,
                "layer_types": ["sliding_attention", "full_attention"] * 15,
                "rope_parameters": {
                    "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                    "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
                },
                "hidden_activation": "gelu_pytorch_tanh",
                "final_logit_softcapping": 30.0,
                "vocab_size": 262144,
                "torch_dtype": "bfloat16",
            },
        }), encoding="utf-8")
        write_minimal_safetensors(d_moe / "model.safetensors", {
            "model.language_model.embed_tokens.weight": ("BF16", [16, 16]),
            "model.language_model.norm.weight": ("BF16", [16]),
            "model.language_model.layers.0.input_layernorm.weight": ("BF16", [16]),
            "model.language_model.layers.0.self_attn.q_proj.weight": ("BF16", [16, 16]),
            "model.language_model.layers.0.self_attn.q_norm.weight": ("BF16", [16]),
            "model.language_model.layers.0.post_attention_layernorm.weight": ("BF16", [16]),
            "model.language_model.layers.0.pre_feedforward_layernorm.weight": ("BF16", [16]),
            "model.language_model.layers.0.post_feedforward_layernorm_1.weight": ("BF16", [16]),
            "model.language_model.layers.0.pre_feedforward_layernorm_2.weight": ("BF16", [16]),
            "model.language_model.layers.0.post_feedforward_layernorm_2.weight": ("BF16", [16]),
            "model.language_model.layers.0.post_feedforward_layernorm.weight": ("BF16", [16]),
            "model.language_model.layers.0.router.scale": ("BF16", [16]),
            "model.language_model.layers.0.router.proj.weight": ("BF16", [16, 16]),
            "model.language_model.layers.0.router.per_expert_scale": ("BF16", [16]),
            "model.language_model.layers.0.experts.gate_up_proj": ("BF16", [16, 16]),
            "model.language_model.layers.0.experts.down_proj": ("BF16", [16, 16]),
            "model.language_model.layers.0.layer_scalar": ("BF16", [1]),
        })
        rc_m, out_m = run_inspect(d_moe)
        assert rc_m == 0 and out_m["family"] is None and out_m["level"] == "L1", f"Gemma-4-26B-A4B must be L1: {out_m}"
        assert out_m["tensor_map"]["unmapped_count"] == 0, out_m

        # 3. Gemma-4-E4B (PLE + KV sharing + double-wide MLP + hd=256/512) -> L1
        d_ple = tmp / "gemma4_e4b_ple"
        d_ple.mkdir()
        (d_ple / "config.json").write_text(json.dumps({
            "model_type": "gemma4_text",
            "architectures": ["Gemma4ForConditionalGeneration"],
            "hidden_size": 2560,
            "intermediate_size": 10240,
            "num_hidden_layers": 42,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 2,
            "head_dim": 256,
            "global_head_dim": 512,
            "attention_k_eq_v": True,
            "num_kv_shared_layers": 18,
            "use_double_wide_mlp": True,
            "hidden_size_per_layer_input": 256,
            "vocab_size_per_layer_input": 262144,
            "sliding_window": 512,
            "layer_types": ["sliding_attention"] * 35 + ["full_attention"] * 7,
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
            },
            "hidden_activation": "gelu_pytorch_tanh",
            "vocab_size": 262144,
            "torch_dtype": "bfloat16",
        }), encoding="utf-8")
        write_minimal_safetensors(d_ple / "model.safetensors", {
            "model.embed_tokens.weight": ("BF16", [16, 16]),
            "model.embed_tokens_per_layer.weight": ("BF16", [16, 16]),
            "model.per_layer_model_projection.weight": ("BF16", [16, 16]),
            "model.per_layer_projection_norm.weight": ("BF16", [16]),
            "model.norm.weight": ("BF16", [16]),
            "model.layers.0.input_layernorm.weight": ("BF16", [16]),
            "model.layers.0.self_attn.q_proj.weight": ("BF16", [16, 16]),
            "model.layers.0.per_layer_input_gate.weight": ("BF16", [16, 16]),
            "model.layers.0.per_layer_projection.weight": ("BF16", [16, 16]),
            "model.layers.0.post_per_layer_input_norm.weight": ("BF16", [16]),
            "model.layers.0.layer_scalar": ("BF16", [1]),
        })
        rc_p, out_p = run_inspect(d_ple)
        assert rc_p == 0 and out_p["family"] is None and out_p["level"] == "L1", f"Gemma-4-E4B must be L1: {out_p}"
        assert out_p["tensor_map"]["unmapped_count"] == 0, out_p

        # 4. Fail-closed on out-of-bounds B3 dims
        for tag, overrides, expected_err in [
            ("hd_oob", {"global_head_dim": 768}, "unsupported_head_dim"),
            ("kv_share_oob", {"num_kv_shared_layers": 4, "num_hidden_layers": 4, "layer_types": ["sliding_attention"] * 4}, "invalid_kv_sharing"),
            ("ple_oob", {"hidden_size_per_layer_input": 2048}, "unsupported_ple_dim"),
        ]:
            d_bad = tmp / tag
            d_bad.mkdir()
            cfg = {
                "model_type": "gemma4_text",
                "hidden_size": 1024,
                "intermediate_size": 2048,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "global_head_dim": 512,
                "enable_moe_block": True,
                "num_experts": 16,
                "top_k_experts": 4,
                "moe_intermediate_size": 512,
                "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
                "vocab_size": 32000,
                "torch_dtype": "bfloat16",
            }
            cfg.update(overrides)
            (d_bad / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            _rc_b, out_b = run_inspect(d_bad)
            assert out_b["level"] != "L1", f"{tag} must not classify as L1: {out_b}"
            assert any(expected_err in m for m in out_b["missing"]), f"{tag}: expected {expected_err} in {out_b['missing']}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_b4_nemochonk_params_json_gdp_sparse_mxfp4_l1() -> None:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="cocoon_f1_b4_"))
    try:
        # 1. Mistral 5 NemoChonk-Nano-95B-A7B native params.json + tekken.json + consolidated index + OCP MXFP4 -> L1
        d_nano = tmp / "nemochonk_nano_95b"
        d_nano.mkdir()
        nano_pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        (d_nano / "params.json").write_text(json.dumps({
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
            "hybrid_layer_pattern": nano_pattern,
            "num_residuals": 3,
            "shortcut_moe_pos1": True,
            "delta_product": {
                "n_heads": 24,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "num_householder": 3,
                "conv_kernel_size": 4,
                "allow_neg_eigval": True,
            },
            "sparse_attention": {
                "index_n_heads": 16,
                "index_head_dim": 128,
                "index_topk": 2048,
            },
            "moe": {
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "moe_intermediate_size": 1024,
                "n_shared_experts": 1,
                "shared_expert_intermediate_size": 2048,
                "scoring_func": "softmax",
            },
            "quantization": {"quant_method": "mxfp4"},
        }), encoding="utf-8")
        (d_nano / "tekken.json").write_text("{}", encoding="utf-8")
        (d_nano / "consolidated.safetensors.index.json").write_text(json.dumps({
            "weight_map": {
                "model.embed_tokens.weight": "consolidated-00001.safetensors",
                "model.final_wide_read": "consolidated-00001.safetensors",
                "model.norm.weight": "consolidated-00001.safetensors",
                "lm_head.weight": "consolidated-00001.safetensors",
                "model.layers.0.input_layernorm.weight": "consolidated-00001.safetensors",
                "model.layers.0.wide_res.mixer_read": "consolidated-00001.safetensors",
                "model.layers.0.linear_attn.in_proj_qkv.weight": "consolidated-00001.safetensors",
                "model.layers.0.linear_attn.in_proj_qkv.qscale_weight": "consolidated-00001.safetensors",
                "model.layers.5.self_attn.q_proj.weight": "consolidated-00001.safetensors",
                "model.layers.5.self_attn.indexer.wq_b.weight": "consolidated-00001.safetensors",
                "model.layers.6.mlp.gate.weight": "consolidated-00001.safetensors",
                "model.layers.6.mlp.experts.0.gate_proj.weight": "consolidated-00001.safetensors",
                "model.layers.6.mlp.experts.0.gate_proj.qscale_weight": "consolidated-00001.safetensors",
            }
        }), encoding="utf-8")
        rc_n, out_n = run_inspect(d_nano)
        assert rc_n == 0 and out_n["level"] == "L1", f"NemoChonk-Nano-95B must be L1: {out_n}"
        assert out_n["quantization"]["method"] == "mxfp4", out_n
        assert out_n["tokenizer"]["has_tekken_json"] is True and out_n["tokenizer"]["tokenizer_class"] == "MistralTekken", out_n
        assert out_n["tensor_map"]["unmapped_count"] == 0, out_n

        # 2. Mistral 5 NemoChonk-Flash-422B-A24B (92 sublayers, OCP MXFP4) -> L1
        d_flash = tmp / "nemochonk_flash_422b"
        d_flash.mkdir()
        (d_flash / "params.json").write_text(json.dumps({
            "dim": 5120,
            "n_layers": 92,
            "n_heads": 32,
            "n_kv_heads": 2,
            "head_dim": 256,
            "hidden_dim": 14336,
            "vocab_size": 262144,
            "max_seq_len": 1048576,
            "hybrid_layer_pattern": "M*EM" * 22 + "M-M-",
            "num_residuals": 3,
            "shortcut_moe_pos1": True,
            "delta_product": {"n_heads": 32, "qk_head_dim": 128, "v_head_dim": 128, "num_householder": 3, "conv_kernel_size": 4},
            "sparse_attention": {"index_n_heads": 16, "index_head_dim": 128, "index_topk": 2048},
            "moe": {"num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 2048},
            "quantization": {"quant_method": "mxfp4"},
        }), encoding="utf-8")
        rc_f, out_f = run_inspect(d_flash)
        assert rc_f == 0 and out_f["level"] == "L1", f"NemoChonk-Flash-422B must be L1: {out_f}"

        # 3. Fail-closed on out-of-bounds B4 configs (H=5, W=9, unknown symbol 'X', topk=4096, dim%32!=0)
        for tag, overrides, expected_err in [
            ("gdp_h_oob", {"delta_product": {"n_heads": 8, "qk_head_dim": 64, "v_head_dim": 64, "num_householder": 5}}, "unsupported_gdp_householder"),
            ("wide_w_oob", {"num_residuals": 9}, "unsupported_wide_residual"),
            ("pat_bad_sym", {"hybrid_layer_pattern": "MXE-", "n_layers": 4}, "unsupported_hybrid_layer_pattern_symbols"),
            ("sparse_topk_oob", {"sparse_attention": {"index_n_heads": 8, "index_head_dim": 64, "index_topk": 4096}}, "unsupported_sparse_gqa_shape"),
            ("mxfp4_align_oob", {"dim": 48}, "unsupported_mxfp_alignment"),
        ]:
            d_bad = tmp / tag
            d_bad.mkdir()
            cfg = {
                "dim": 64,
                "n_layers": 4,
                "n_heads": 4,
                "n_kv_heads": 1,
                "head_dim": 64,
                "hidden_dim": 128,
                "vocab_size": 32000,
                "hybrid_layer_pattern": "M*E-",
                "num_residuals": 3,
                "delta_product": {"n_heads": 4, "qk_head_dim": 64, "v_head_dim": 64, "num_householder": 3},
                "sparse_attention": {"index_n_heads": 4, "index_head_dim": 64, "index_topk": 1024},
                "moe": {"num_experts": 16, "num_experts_per_tok": 2, "moe_intermediate_size": 64},
                "quantization": {"quant_method": "mxfp4"},
            }
            cfg.update(overrides)
            (d_bad / "params.json").write_text(json.dumps(cfg), encoding="utf-8")
            _rc_b, out_b = run_inspect(d_bad)
            assert out_b["level"] != "L1", f"{tag} must not classify as L1: {out_b}"
            assert any(expected_err in m for m in out_b["missing"]), f"{tag}: expected {expected_err} in {out_b['missing']}"

        # 4. Exact real HF Mistral 5 Megatron params.json + consolidated tensor names -> L1
        d_real = tmp / "nemochonk_real_hf_schema"
        d_real.mkdir()
        (d_real / "params.json").write_text(json.dumps({
            "dim": 5632,
            "n_layers": 92,
            "head_dim": 256,
            "hidden_dim": 22528,
            "n_heads": 32,
            "n_kv_heads": 1,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": 262144,
            "tied_embeddings": False,
            "max_position_embeddings": 1048576,
            "ragged_attention": None,
            "nope": "nope",
            "softmax_tanh_gating": None,
            "llama_4_scaling": None,
            "q_lora_rank": None,
            "qk_rope_head_dim": None,
            "qk_nope_head_dim": None,
            "kv_lora_rank": None,
            "v_head_dim": None,
            "ssmax_scaling": False,
            "lerope": False,
            "dsa": {"topk": 2048, "n_heads": 8, "head_dim": 128, "rope_head_dim": 0, "norm_eps": 1e-6},
            "yarn": None,
            "kv_sharing": None,
            "moe": {
                "num_experts": 512, "num_experts_per_tok": 10, "num_expert_groups": 1, "num_expert_groups_per_tok": 1,
                "routed_scale": 3.16, "expert_hidden_dim": 7168, "num_shared_experts": 1, "expert_latent_dim": 1536,
                "shortcut_moe_pos1": True, "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True, "router_bias_space": "logit",
            },
            "vision_encoder": {"num_hidden_layers": 30},
            "mtp": {"n_layers": 1, "depth": 3},
            "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
            "layer_naming_convention": "megatron",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": True,
            "gdp": {"n_qk_heads": 40, "n_v_heads": 40, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": -20.0}, "num_householder": 3},
            "residual": {"residual_discount": None, "wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
            "quantization": {"qformat_weight": "fp8_e4m3", "use_ue8m0_for_qscales": True},
            "converted": {"PackMxfp4RoutedExperts": True},
        }), encoding="utf-8")
        (d_real / "consolidated.safetensors.index.json").write_text(json.dumps({
            "weight_map": {
                "tok_embeddings.weight": "s0.safetensors",
                "norm.weight": "s0.safetensors",
                "output.weight": "s0.safetensors",
                "wide_residual_readout.read_logit": "s0.safetensors",
                "layers.0.attention_norm.weight": "s0.safetensors",
                "layers.0.attention_connection.reader.read_logit": "s0.safetensors",
                "layers.0.attention_connection.writer.write_logit": "s0.safetensors",
                "layers.0.attention_connection.writer.discount.retention_logit": "s0.safetensors",
                "layers.0.attention.wq.weight": "s0.safetensors",
                "layers.0.attention.wk.weight": "s0.safetensors",
                "layers.0.attention.wv.weight": "s0.safetensors",
                "layers.0.attention.wo_gate.weight": "s0.safetensors",
                "layers.0.attention.w_decay.weight": "s0.safetensors",
                "layers.0.attention.w_beta.weight": "s0.safetensors",
                "layers.0.attention.q_conv1d.weight": "s0.safetensors",
                "layers.0.attention.k_conv1d.weight": "s0.safetensors",
                "layers.0.attention.v_conv1d.weight": "s0.safetensors",
                "layers.0.attention.decay.A_log": "s0.safetensors",
                "layers.0.attention.decay.dt_bias": "s0.safetensors",
                "layers.0.attention.o_norm.weight": "s0.safetensors",
                "layers.0.attention.wo.weight": "s0.safetensors",
                "layers.1.ffn_norm.weight": "s0.safetensors",
                "layers.1.ffn_connection.reader.read_logit": "s0.safetensors",
                "layers.1.ffn.ffn.w1.weight": "s0.safetensors",
                "layers.1.ffn.ffn.w1.qscale_weight": "s0.safetensors",
                "layers.1.ffn.ffn.w2.weight": "s0.safetensors",
                "layers.1.ffn.ffn.w2.qscale_weight": "s0.safetensors",
                "layers.5.attention.indexer.q_input_norm.weight": "s0.safetensors",
                "layers.5.attention.indexer.q_input_norm.bias": "s0.safetensors",
                "layers.5.attention.indexer.wq_b.weight": "s0.safetensors",
                "layers.5.attention.indexer.wq_b.qscale_weight": "s0.safetensors",
                "layers.5.attention.indexer.wk.weight": "s0.safetensors",
                "layers.5.attention.indexer.k_norm.weight": "s0.safetensors",
                "layers.5.attention.indexer.k_norm.bias": "s0.safetensors",
                "layers.5.attention.indexer.weights_proj.weight": "s0.safetensors",
                "layers.5.shortcut_moe_pre_norm.weight": "s0.safetensors",
                "layers.5.shortcut_moe_reader.read_logit": "s0.safetensors",
                "layers.5.gate.weight": "s0.safetensors",
                "layers.5.router_biases": "s0.safetensors",
                "layers.5.routed_expert_down_proj.weight": "s0.safetensors",
                "layers.5.routed_expert_norm.weight": "s0.safetensors",
                "layers.5.routed_expert_up_proj.weight": "s0.safetensors",
                "layers.5.shared_experts.w1.weight": "s0.safetensors",
                "layers.5.shared_experts.w1.qscale_weight": "s0.safetensors",
                "layers.5.shared_experts.w2.weight": "s0.safetensors",
                "layers.5.shared_experts.w2.qscale_weight": "s0.safetensors",
                "layers.5.experts.0.w1.weight": "s0.safetensors",
                "layers.5.experts.0.w1.weight_scale": "s0.safetensors",
                "layers.5.experts.0.w2.weight": "s0.safetensors",
                "layers.5.experts.0.w2.weight_scale": "s0.safetensors",
                "vision_encoder.ln_pre.weight": "s0.safetensors",
                "vision_language_adapter.w_in.weight": "s0.safetensors",
                "patch_merger.merging_layer.weight": "s0.safetensors",
                "pre_mm_projector_norm.weight": "s0.safetensors",
                "mtp_layers.0.gate.weight": "s0.safetensors",
                "mtp_norm.weight": "s0.safetensors",
            }
        }), encoding="utf-8")
        rc_r, out_r = run_inspect(d_real)
        assert rc_r == 0 and out_r["level"] == "L1", f"Real HF Mistral 5 schema must be L1: {out_r}"
        assert out_r["quantization"]["method"] == "mxfp4", out_r
        assert out_r["tensor_map"]["unmapped_count"] == 0, out_r
        assert out_r["tensor_map"]["skipped_count"] == 6, out_r

        # Fail-closed when unsupported toggle is enabled (ssmax_scaling=True)
        d_bad_tog = tmp / "nemochonk_bad_toggle"
        d_bad_tog.mkdir()
        bad_p = json.loads((d_real / "params.json").read_text(encoding="utf-8"))
        bad_p["ssmax_scaling"] = True
        (d_bad_tog / "params.json").write_text(json.dumps(bad_p), encoding="utf-8")
        _rc_t, out_t = run_inspect(d_bad_tog)
        assert out_t["level"] != "L1" and any("unsupported_params_feature:ssmax_scaling" in m for m in out_t["missing"]), out_t
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_b5_kda_lightning_minimax_m25_l1() -> None:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="cocoon_f1_b5_"))
    try:
        # 1. Real HF moonshotai/Kimi-Linear-48B-A3B-Instruct schema -> L1 (0 unmapped)
        d_kl = tmp / "kimi_linear"
        d_kl.mkdir()
        (d_kl / "config.json").write_text(json.dumps({
            "architectures": ["KimiLinearForCausalLM"],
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
            "q_lora_rank": None,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "mla_use_nope": True,
            "linear_attn_config": {
                "num_heads": 32,
                "head_dim": 128,
                "short_conv_kernel_size": 4,
                "kda_layers": [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23, 25, 26],
                "full_attn_layers": [4, 8, 12, 16, 20, 24, 27],
            },
            "num_experts": 256,
            "num_experts_per_token": 8,
            "num_shared_experts": 1,
            "num_expert_group": 1,
            "topk_group": 1,
            "moe_router_activation_func": "sigmoid",
            "moe_renormalize": True,
            "use_grouped_topk": True,
            "routed_scaling_factor": 2.446,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "model_max_length": 1048576,
            "tie_word_embeddings": False,
            "dtype": "bfloat16",
            "vocab_size": 163840,
        }), encoding="utf-8")
        (d_kl / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {
                "model.embed_tokens.weight": "s0.safetensors",
                "model.norm.weight": "s0.safetensors",
                "lm_head.weight": "s0.safetensors",
                "model.layers.0.input_layernorm.weight": "s0.safetensors",
                "model.layers.0.post_attention_layernorm.weight": "s0.safetensors",
                "model.layers.0.self_attn.q_proj.weight": "s0.safetensors",
                "model.layers.0.self_attn.k_proj.weight": "s0.safetensors",
                "model.layers.0.self_attn.v_proj.weight": "s0.safetensors",
                "model.layers.0.self_attn.q_conv1d.weight": "s0.safetensors",
                "model.layers.0.self_attn.k_conv1d.weight": "s0.safetensors",
                "model.layers.0.self_attn.v_conv1d.weight": "s0.safetensors",
                "model.layers.0.self_attn.f_a_proj.weight": "s0.safetensors",
                "model.layers.0.self_attn.f_b_proj.weight": "s0.safetensors",
                "model.layers.0.self_attn.g_a_proj.weight": "s0.safetensors",
                "model.layers.0.self_attn.g_b_proj.weight": "s0.safetensors",
                "model.layers.0.self_attn.b_proj.weight": "s0.safetensors",
                "model.layers.0.self_attn.A_log": "s0.safetensors",
                "model.layers.0.self_attn.dt_bias": "s0.safetensors",
                "model.layers.0.self_attn.o_norm.weight": "s0.safetensors",
                "model.layers.0.self_attn.o_proj.weight": "s0.safetensors",
                "model.layers.0.mlp.gate_proj.weight": "s0.safetensors",
                "model.layers.0.mlp.up_proj.weight": "s0.safetensors",
                "model.layers.0.mlp.down_proj.weight": "s0.safetensors",
                "model.layers.3.self_attn.q_proj.weight": "s0.safetensors",
                "model.layers.3.self_attn.kv_a_proj_with_mqa.weight": "s0.safetensors",
                "model.layers.3.self_attn.kv_a_layernorm.weight": "s0.safetensors",
                "model.layers.3.self_attn.kv_b_proj.weight": "s0.safetensors",
                "model.layers.3.self_attn.o_proj.weight": "s0.safetensors",
                "model.layers.3.block_sparse_moe.gate.weight": "s0.safetensors",
                "model.layers.3.block_sparse_moe.gate.e_score_correction_bias": "s0.safetensors",
                "model.layers.3.block_sparse_moe.experts.0.w1.weight": "s0.safetensors",
                "model.layers.3.block_sparse_moe.experts.0.w2.weight": "s0.safetensors",
                "model.layers.3.block_sparse_moe.experts.0.w3.weight": "s0.safetensors",
                "model.layers.3.block_sparse_moe.shared_experts.gate_proj.weight": "s0.safetensors",
                "model.layers.3.block_sparse_moe.shared_experts.up_proj.weight": "s0.safetensors",
                "model.layers.3.block_sparse_moe.shared_experts.down_proj.weight": "s0.safetensors",
            }
        }), encoding="utf-8")
        rc_kl, out_kl = run_inspect(d_kl)
        assert rc_kl == 0 and out_kl["level"] == "L1", f"Kimi-Linear must be L1: {out_kl}"
        assert out_kl["tensor_map"]["unmapped_count"] == 0, out_kl

        # 2. Real HF MiniMaxAI/MiniMax-M1-40k schema -> L1 (0 unmapped)
        d_m1 = tmp / "minimax_m1"
        d_m1.mkdir()
        (d_m1 / "config.json").write_text(json.dumps({
            "architectures": ["MiniMaxM1ForCausalLM"],
            "model_type": "minimax_m1",
            "hidden_size": 6144,
            "intermediate_size": 9216,
            "num_hidden_layers": 8,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rotary_dim": 64,
            "rope_theta": 10000000,
            "rms_norm_eps": 1e-5,
            "postnorm": True,
            "layernorm_linear_attention_alpha": 3.5565588200778455,
            "layernorm_linear_attention_beta": 1.0,
            "layernorm_full_attention_alpha": 3.5565588200778455,
            "layernorm_full_attention_beta": 1.0,
            "layernorm_mlp_alpha": 3.5565588200778455,
            "layernorm_mlp_beta": 1.0,
            "num_local_experts": 32,
            "num_experts_per_tok": 2,
            "shared_intermediate_size": 0,
            "shared_moe_mode": "sigmoid",
            "router_jitter_noise": 0.0,
            "attn_type_list": [0, 0, 0, 0, 0, 0, 0, 1],
            "tie_word_embeddings": False,
            "vocab_size": 200064,
        }), encoding="utf-8")
        (d_m1 / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {
                "model.embed_tokens.weight": "s0.safetensors",
                "model.norm.weight": "s0.safetensors",
                "lm_head.weight": "s0.safetensors",
                "model.layers.0.input_layernorm.weight": "s0.safetensors",
                "model.layers.0.post_attention_layernorm.weight": "s0.safetensors",
                "model.layers.0.self_attn.qkv_proj.weight": "s0.safetensors",
                "model.layers.0.self_attn.output_gate.weight": "s0.safetensors",
                "model.layers.0.self_attn.norm.weight": "s0.safetensors",
                "model.layers.0.self_attn.out_proj.weight": "s0.safetensors",
                "model.layers.0.block_sparse_moe.gate.weight": "s0.safetensors",
                "model.layers.0.block_sparse_moe.experts.0.w1.weight": "s0.safetensors",
                "model.layers.0.block_sparse_moe.experts.0.w2.weight": "s0.safetensors",
                "model.layers.0.block_sparse_moe.experts.0.w3.weight": "s0.safetensors",
                "model.layers.7.self_attn.q_proj.weight": "s0.safetensors",
                "model.layers.7.self_attn.k_proj.weight": "s0.safetensors",
                "model.layers.7.self_attn.v_proj.weight": "s0.safetensors",
                "model.layers.7.self_attn.o_proj.weight": "s0.safetensors",
            }
        }), encoding="utf-8")
        rc_m1, out_m1 = run_inspect(d_m1)
        assert rc_m1 == 0 and out_m1["level"] == "L1", f"MiniMax-M1 must be L1: {out_m1}"
        assert out_m1["tensor_map"]["unmapped_count"] == 0, out_m1

        # 3. Real HF MiniMaxAI/MiniMax-M2.5 (per-layer QK-Norm + FP8-b128 block_sparse_moe) -> L1
        d_m25 = tmp / "minimax_m25"
        d_m25.mkdir()
        (d_m25 / "config.json").write_text(json.dumps({
            "architectures": ["MiniMaxM2ForCausalLM"],
            "model_type": "minimax_m2",
            "hidden_size": 3072,
            "intermediate_size": 1536,
            "num_hidden_layers": 2,
            "num_attention_heads": 48,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rotary_dim": 64,
            "rope_theta": 5000000,
            "rms_norm_eps": 1e-6,
            "use_qk_norm": True,
            "qk_norm_type": "per_layer",
            "scoring_func": "sigmoid",
            "use_routing_bias": True,
            "num_local_experts": 256,
            "num_experts_per_tok": 8,
            "shared_intermediate_size": 0,
            "use_mtp": True,
            "num_mtp_modules": 3,
            "mtp_transformer_layers": 1,
            "attn_type_list": [1, 1],
            "quantization_config": {"quant_method": "fp8", "fmt": "float8_e4m3fn", "weight_block_size": [128, 128]},
            "tie_word_embeddings": False,
            "vocab_size": 200064,
        }), encoding="utf-8")
        (d_m25 / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {
                "model.embed_tokens.weight": "s0.safetensors",
                "model.norm.weight": "s0.safetensors",
                "lm_head.weight": "s0.safetensors",
                "model.layers.0.input_layernorm.weight": "s0.safetensors",
                "model.layers.0.post_attention_layernorm.weight": "s0.safetensors",
                "model.layers.0.self_attn.q_proj.weight": "s0.safetensors",
                "model.layers.0.self_attn.q_proj.weight_scale_inv": "s0.safetensors",
                "model.layers.0.self_attn.q_norm.weight": "s0.safetensors",
                "model.layers.0.self_attn.k_proj.weight": "s0.safetensors",
                "model.layers.0.self_attn.k_proj.weight_scale_inv": "s0.safetensors",
                "model.layers.0.self_attn.k_norm.weight": "s0.safetensors",
                "model.layers.0.self_attn.v_proj.weight": "s0.safetensors",
                "model.layers.0.self_attn.v_proj.weight_scale_inv": "s0.safetensors",
                "model.layers.0.self_attn.o_proj.weight": "s0.safetensors",
                "model.layers.0.self_attn.o_proj.weight_scale_inv": "s0.safetensors",
                "model.layers.0.block_sparse_moe.gate.weight": "s0.safetensors",
                "model.layers.0.block_sparse_moe.e_score_correction_bias": "s0.safetensors",
                "model.layers.0.block_sparse_moe.experts.0.w1.weight": "s0.safetensors",
                "model.layers.0.block_sparse_moe.experts.0.w1.weight_scale_inv": "s0.safetensors",
                "model.layers.0.block_sparse_moe.experts.0.w2.weight": "s0.safetensors",
                "model.layers.0.block_sparse_moe.experts.0.w2.weight_scale_inv": "s0.safetensors",
                "model.layers.0.block_sparse_moe.experts.0.w3.weight": "s0.safetensors",
                "model.layers.0.block_sparse_moe.experts.0.w3.weight_scale_inv": "s0.safetensors",
            }
        }), encoding="utf-8")
        rc_m25, out_m25 = run_inspect(d_m25)
        assert rc_m25 == 0 and out_m25["level"] == "L1", f"MiniMax-M2.5 must be L1: {out_m25}"
        assert out_m25["quantization"]["method"] == "fp8", out_m25
        assert out_m25["tensor_map"]["unmapped_count"] == 0, out_m25

        # 4. Fail-closed on MiniMax-M3 unimplemented blocks + OOB B5/B6d dims
        for tag, cfg_d, expected in [
            ("k3_ar_oob", {"model_type": "kimi_k3", "hidden_size": 128, "num_hidden_layers": 64, "num_attention_heads": 4, "kv_lora_rank": 32, "qk_nope_head_dim": 16, "qk_rope_head_dim": 16, "v_head_dim": 32, "vocab_size": 1000, "attn_res_block_size": 1}, "unsupported_attn_res_shape"),
            ("kda_hd_oob", {"model_type": "kimi_linear", "hidden_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4, "vocab_size": 1000, "linear_attn_config": {"num_heads": 4, "head_dim": 256, "short_conv_kernel_size": 4, "kda_layers": [1], "full_attn_layers": [2]}}, "unsupported_kda_shape"),
            ("ltn_hd_oob", {"model_type": "minimax_m1", "hidden_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4, "head_dim": 256, "vocab_size": 1000, "attn_type_list": [0, 1]}, "unsupported_lightning_shape"),
            ("m3_sparse", {"model_type": "minimax_m3", "hidden_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4, "vocab_size": 1000, "sparse_attention_config": {"use_sparse_attention": True}}, "sparse_attention_config"),
        ]:
            d_bad = tmp / tag
            d_bad.mkdir()
            (d_bad / "config.json").write_text(json.dumps(cfg_d), encoding="utf-8")
            _rc_b, out_b = run_inspect(d_bad)
            assert out_b["level"] != "L1", f"{tag} must not be L1: {out_b}"
            assert any(expected in m for m in out_b["missing"]), f"{tag}: expected {expected} in {out_b['missing']}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_b6a_nemotron_35_mamba2_relu2_latent_moe_l1() -> None:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="cocoon_f1_b6a_"))
    try:
        # 1. Real HF Nemotron-3.5-Lightning-30B-A3B-NVFP4 (mixed FP8/NVFP4 + MTP skip) -> L1
        d_lit = tmp / "nemotron_35_lightning"
        d_lit.mkdir()
        (d_lit / "config.json").write_text(json.dumps({
            "architectures": ["NemotronHForCausalLM"],
            "model_type": "nemotron_h",
            "hidden_size": 2688,
            "num_hidden_layers": 4,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "intermediate_size": 1856,
            "mlp_hidden_act": "relu2",
            "mamba_num_heads": 64,
            "mamba_head_dim": 64,
            "ssm_state_size": 128,
            "n_groups": 8,
            "conv_kernel": 4,
            "use_conv_bias": True,
            "n_routed_experts": 128,
            "num_experts_per_tok": 6,
            "moe_intermediate_size": 1856,
            "moe_shared_expert_intermediate_size": 3712,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": True,
            "routed_scaling_factor": 2.5,
            "layers_block_type": ["mamba", "moe", "attention", "mamba"],
            "vocab_size": 131072,
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"},
        }), encoding="utf-8")
        (d_lit / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {
                "backbone.embeddings.weight": "s0.safetensors",
                "backbone.norm_f.weight": "s0.safetensors",
                "lm_head.weight": "s0.safetensors",
                "lm_head.weight_scale": "s0.safetensors",
                "lm_head.weight_scale_2": "s0.safetensors",
                "backbone.layers.0.norm.weight": "s0.safetensors",
                "backbone.layers.0.mixer.in_proj.weight": "s0.safetensors",
                "backbone.layers.0.mixer.in_proj.weight_scale": "s0.safetensors",
                "backbone.layers.0.mixer.in_proj.input_scale": "s0.safetensors",
                "backbone.layers.0.mixer.conv1d.weight": "s0.safetensors",
                "backbone.layers.0.mixer.conv1d.bias": "s0.safetensors",
                "backbone.layers.0.mixer.A_log": "s0.safetensors",
                "backbone.layers.0.mixer.dt_bias": "s0.safetensors",
                "backbone.layers.0.mixer.D": "s0.safetensors",
                "backbone.layers.0.mixer.norm.weight": "s0.safetensors",
                "backbone.layers.0.mixer.out_proj.weight": "s0.safetensors",
                "backbone.layers.0.mixer.out_proj.weight_scale": "s0.safetensors",
                "backbone.layers.1.norm.weight": "s0.safetensors",
                "backbone.layers.1.mixer.gate.weight": "s0.safetensors",
                "backbone.layers.1.mixer.gate.e_score_correction_bias": "s0.safetensors",
                "backbone.layers.1.mixer.experts.0.up_proj.weight": "s0.safetensors",
                "backbone.layers.1.mixer.experts.0.up_proj.weight_scale": "s0.safetensors",
                "backbone.layers.1.mixer.experts.0.up_proj.weight_scale_2": "s0.safetensors",
                "backbone.layers.1.mixer.experts.0.down_proj.weight": "s0.safetensors",
                "backbone.layers.1.mixer.experts.0.down_proj.weight_scale": "s0.safetensors",
                "backbone.layers.1.mixer.experts.0.down_proj.weight_scale_2": "s0.safetensors",
                "backbone.layers.1.mixer.shared_experts.up_proj.weight": "s0.safetensors",
                "backbone.layers.1.mixer.shared_experts.down_proj.weight": "s0.safetensors",
                "backbone.layers.2.norm.weight": "s0.safetensors",
                "backbone.layers.2.mixer.q_proj.weight": "s0.safetensors",
                "backbone.layers.2.mixer.k_proj.weight": "s0.safetensors",
                "backbone.layers.2.mixer.k_proj.k_scale": "s0.safetensors",
                "backbone.layers.2.mixer.v_proj.weight": "s0.safetensors",
                "backbone.layers.2.mixer.v_proj.v_scale": "s0.safetensors",
                "backbone.layers.2.mixer.o_proj.weight": "s0.safetensors",
                "mtp.layers.0.eh_proj.weight": "s0.safetensors",
            }
        }), encoding="utf-8")
        rc_l, out_l = run_inspect(d_lit)
        assert rc_l == 0 and out_l["level"] == "L1", f"Nemotron Lightning must be L1: {out_l}"
        assert out_l["quantization"]["method"] == "nvfp4", out_l
        assert out_l["tensor_map"]["unmapped_count"] == 0, out_l

        # 2. Real HF Nemotron-3.5-Super-VL-120B (llm_config wrapper + top_k=22 + LatentMoE + vision skip) -> L1
        d_sup = tmp / "nemotron_35_super_vl"
        d_sup.mkdir()
        (d_sup / "config.json").write_text(json.dumps({
            "architectures": ["NemotronH_Nano_VL_V2"],
            "model_type": "nemotron_h_omni",
            "llm_config": {
                "model_type": "nemotron_h",
                "hidden_size": 4096,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "mlp_hidden_act": "relu2",
                "mamba_num_heads": 128,
                "mamba_head_dim": 64,
                "ssm_state_size": 128,
                "n_groups": 8,
                "conv_kernel": 4,
                "n_routed_experts": 512,
                "moe_latent_size": 1024,
                "num_experts_per_tok": 22,
                "moe_intermediate_size": 2688,
                "moe_shared_expert_intermediate_size": 5376,
                "n_group": 1,
                "topk_group": 1,
                "norm_topk_prob": True,
                "routed_scaling_factor": 5.0,
                "layers_block_type": ["mamba", "moe", "attention", "moe"],
                "vocab_size": 131072,
            },
            "vision_config": {"hidden_size": 1152},
        }), encoding="utf-8")
        (d_sup / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {
                "language_model.backbone.embeddings.weight": "s0.safetensors",
                "language_model.backbone.norm_f.weight": "s0.safetensors",
                "language_model.lm_head.weight": "s0.safetensors",
                "language_model.backbone.layers.1.norm.weight": "s0.safetensors",
                "language_model.backbone.layers.1.mixer.fc1_latent_proj.weight": "s0.safetensors",
                "language_model.backbone.layers.1.mixer.fc2_latent_proj.weight": "s0.safetensors",
                "language_model.backbone.layers.1.mixer.gate.weight": "s0.safetensors",
                "language_model.backbone.layers.1.mixer.experts.0.up_proj.weight": "s0.safetensors",
                "language_model.backbone.layers.1.mixer.experts.0.down_proj.weight": "s0.safetensors",
                "language_model.mtp.layers.0.norm.weight": "s0.safetensors",
                "vision_model.radio_model.model.blocks.0.norm1.weight": "s0.safetensors",
                "mlp1.0.weight": "s0.safetensors",
            }
        }), encoding="utf-8")
        rc_s, out_s = run_inspect(d_sup)
        assert rc_s == 0 and out_s["level"] == "L1", f"Nemotron Super-VL must be L1: {out_s}"
        assert out_s["tensor_map"]["unmapped_count"] == 0, out_s
        assert out_s["tensor_map"]["skipped_count"] == 3, out_s

        # 3. Fail-closed on OOB Mamba-2 ssm_state_size > 128 and top_k > 32
        for tag, overrides, expected in [
            ("ssm_oob", {"ssm_state_size": 256}, "unsupported_mamba2_shape"),
            ("topk_oob", {"num_experts_per_tok": 40}, "unsupported_moe_shape"),
        ]:
            d_bad = tmp / tag
            d_bad.mkdir()
            cfg = {
                "model_type": "nemotron_h",
                "hidden_size": 2688,
                "num_hidden_layers": 2,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "mlp_hidden_act": "relu2",
                "mamba_num_heads": 64,
                "mamba_head_dim": 64,
                "ssm_state_size": 128,
                "n_groups": 8,
                "conv_kernel": 4,
                "n_routed_experts": 128,
                "num_experts_per_tok": 6,
                "moe_intermediate_size": 1856,
                "n_group": 1,
                "topk_group": 1,
                "layers_block_type": ["mamba", "moe"],
                "vocab_size": 131072,
            }
            cfg.update(overrides)
            (d_bad / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            _rc_b, out_b = run_inspect(d_bad)
            assert out_b["level"] != "L1", f"{tag} must not be L1: {out_b}"
            assert any(expected in m for m in out_b["missing"]), f"{tag}: expected {expected} in {out_b['missing']}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_b6b_ergo_1_1t_mxfp4_sharded_l1() -> None:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="cocoon_f1_b6b_"))
    try:
        # 1. Real Amazon-FMR/Ergo 1.1T MXFP4 schema -> L1, 0 unmapped
        d_ergo = tmp / "ergo_1_1t_mxfp4"
        d_ergo.mkdir()
        (d_ergo / "config.json").write_text(json.dumps({
            "architectures": ["ErgoForCausalLM"],
            "model_type": "ergo",
            "model_flavor": "55b",
            "hidden_size": 8192,
            "intermediate_size": 4096,
            "first_dense_intermediate_size": 32768,
            "num_dense_blocks": 1,
            "moe_intermediate_size": 4096,
            "moe_latent_size": 0,
            "shared_intermediate_size": 8192,
            "num_hidden_layers": 64,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "local_attention_window": 512,
            "global_attention_every_n_layers": 4,
            "global_attention_scale": None,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_expert_output_rms_norm": True,
            "moe_load_balance_strategy": "deepseek",
            "moe_routed_scaling_factor": 2.8284271247461903,
            "moe_routing_method": "sigmoid_topk",
            "rms_norm_eps": 1e-12,
            "rope_theta": 1000000.0,
            "max_position_embeddings": 1048576,
            "source_tp_size": 1,
            "tie_word_embeddings": False,
            "torch_dtype": "bfloat16",
            "vocab_size": 262144,
            "quantization_config": {"quant_method": "mxfp4"},
        }), encoding="utf-8")
        (d_ergo / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {
                "tok_embeddings.weight": "s0.safetensors",
                "norm.weight": "s0.safetensors",
                "output.weight": "s0.safetensors",
                "layers.0.attention_norm.weight": "s0.safetensors",
                "layers.0.post_attention_norm.weight": "s0.safetensors",
                "layers.0.post_attention_residual.scale": "s0.safetensors",
                "layers.0.ffn_norm.weight": "s0.safetensors",
                "layers.0.post_ffn_norm.weight": "s0.safetensors",
                "layers.0.post_ffn_residual.scale": "s0.safetensors",
                "layers.0.attention.wqkv.weight": "s0.safetensors",
                "layers.0.attention.wo.weight": "s0.safetensors",
                "layers.0.attention.q_norm.weight": "s0.safetensors",
                "layers.0.attention.k_norm.weight": "s0.safetensors",
                "layers.0.feed_forward.up.weight": "s0.safetensors",
                "layers.0.feed_forward.down.weight": "s0.safetensors",
                "layers.1.feed_forward.gate_kernel": "s0.safetensors",
                "layers.1.feed_forward.router_bias": "s0.safetensors",
                "layers.1.feed_forward.up_proj": "s0.safetensors",
                "layers.1.feed_forward.up_proj_scale": "s0.safetensors",
                "layers.1.feed_forward.down_proj": "s0.safetensors",
                "layers.1.feed_forward.down_proj_scale": "s0.safetensors",
                "layers.1.feed_forward.expert_output_norm.scale": "s0.safetensors",
                "layers.1.feed_forward.shared_up_proj": "s0.safetensors",
                "layers.1.feed_forward.shared_down_proj": "s0.safetensors",
                "layers.1.feed_forward.shared_expert_output_norm.scale": "s0.safetensors",
            }
        }), encoding="utf-8")
        rc_e, out_e = run_inspect(d_ergo)
        assert rc_e == 0 and out_e["level"] == "L1", f"Ergo 1.1T MXFP4 must be L1: {out_e}"
        assert out_e["tensor_map"]["unmapped_count"] == 0, out_e
        assert not out_e["unknown_compute_fields"], out_e
        assert out_e["quantization"]["method"] == "mxfp4", out_e
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_b6c_glm54_loop_mxfp8_and_fp8_l1() -> None:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="cocoon_f1_b6c_"))
    try:
        # 1. Real zai-org/GLM-5.4-MXFP8 & GLM-5.4-FP8 schema -> L1, 0 unmapped
        indexer_types = ["full", "full", "full"] + ["shared", "shared", "shared", "full"] * 18 + ["shared", "shared", "shared"]
        assert len(indexer_types) == 78
        for tag, qcfg, exp_q in [
            ("glm54_mxfp8", {"quant_method": "mxfp8", "fmt": "e4m3", "scale_fmt": "ue8m0", "weight_block_size": [1, 32]}, "mxfp8"),
            ("glm54_fp8", {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]}, "fp8"),
        ]:
            d = tmp / tag
            d.mkdir()
            (d / "config.json").write_text(json.dumps({
                "architectures": ["GlmLoopForConditionalGeneration"],
                "model_type": "glm_loop",
                "image_start_token_id": 154830,
                "image_end_token_id": 154831,
                "video_start_token_id": 154832,
                "video_end_token_id": 154833,
                "text_config": {
                    "model_type": "glm_loop_text",
                    "hidden_size": 6144,
                    "num_hidden_layers": 78,
                    "num_attention_heads": 64,
                    "num_key_value_heads": 64,
                    "q_lora_rank": 2048,
                    "kv_lora_rank": 512,
                    "qk_head_dim": 256,
                    "qk_nope_head_dim": 192,
                    "qk_rope_head_dim": 64,
                    "v_head_dim": 256,
                    "index_n_heads": 32,
                    "index_head_dim": 128,
                    "index_topk": 2048,
                    "indexer_rope_interleave": True,
                    "index_share_for_mtp_iteration": True,
                    "indexer_types": indexer_types,
                    "layer_types": ["indexed_attention"] * 78,
                    "mlp_layer_types": ["dense"] * 3 + ["sparse"] * 75,
                    "loop_prelude_layers": 26,
                    "loop_layers": 28,
                    "loop_cycles": 2,
                    "loop_coda_layers": 24,
                    "loop_swa_window": 128,
                    "first_k_dense_replace": 3,
                    "intermediate_size": 12288,
                    "moe_intermediate_size": 2048,
                    "moe_router_dtype": "float32",
                    "n_routed_experts": 256,
                    "num_experts_per_tok": 8,
                    "n_shared_experts": 1,
                    "scoring_func": "sigmoid",
                    "n_group": 1,
                    "topk_group": 1,
                    "norm_topk_prob": True,
                    "routed_scaling_factor": 2.5,
                    "hidden_act": "silu",
                    "rms_norm_eps": 1e-5,
                    "rope_interleave": True,
                    "rope_parameters": {
                        "mrope_section": [8, 12, 12],
                        "partial_rotary_factor": 1.0,
                        "rope_theta": 8000000,
                        "rope_type": "default",
                    },
                    "num_nextn_predict_layers": 1,
                    "vocab_size": 154880,
                    "tie_word_embeddings": False,
                },
                "quantization_config": qcfg,
            }), encoding="utf-8")
            (d / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {
                    "model.language_model.embed_tokens.weight": "s0.safetensors",
                    "model.language_model.norm.weight": "s0.safetensors",
                    "lm_head.weight": "s0.safetensors",
                    "loop_region_gate_1_0.weight": "s0.safetensors",
                    "loop_region_gate_1_0.bias": "s0.safetensors",
                    "loop_region_gate_1_1.weight": "s0.safetensors",
                    "loop_region_gate_1_1.bias": "s0.safetensors",
                    "model.language_model.layers.0.input_layernorm.weight": "s0.safetensors",
                    "model.language_model.layers.0.self_attn.q_a_proj.weight": "s0.safetensors",
                    "model.language_model.layers.0.self_attn.q_a_proj.weight_scale_inv": "s0.safetensors",
                    "model.language_model.layers.0.self_attn.indexer.wq_b.weight": "s0.safetensors",
                    "model.language_model.layers.3.mlp.experts.0.gate_proj.weight": "s0.safetensors",
                    "model.language_model.layers.3.mlp.experts.0.gate_proj.weight_scale_inv": "s0.safetensors",
                    "model.language_model.layers.78.eh_proj.weight": "s0.safetensors",
                    "model.language_model.layers.78.enorm.weight": "s0.safetensors",
                    "model.language_model.layers.78.hnorm.weight": "s0.safetensors",
                    "model.language_model.layers.78.shared_head.norm.weight": "s0.safetensors",
                    "model.visual.blocks.0.attn.qkv.weight": "s0.safetensors",
                }
            }), encoding="utf-8")
            rc_g, out_g = run_inspect(d)
            assert rc_g == 0 and out_g["level"] == "L1", f"{tag} must be L1: {out_g}"
            assert out_g["tensor_map"]["unmapped_count"] == 0, out_g
            assert not out_g["unknown_compute_fields"], out_g
            assert out_g["quantization"]["method"] == exp_q, out_g

        # 2. Fail-closed on invalid GLM-Loop layout (P+L+C != phys)
        d_bad = tmp / "glm54_bad_layout"
        d_bad.mkdir()
        (d_bad / "config.json").write_text(json.dumps({
            "model_type": "glm_loop_text",
            "hidden_size": 6144,
            "num_hidden_layers": 78,
            "num_attention_heads": 64,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "loop_prelude_layers": 20,
            "loop_layers": 28,
            "loop_cycles": 2,
            "loop_coda_layers": 24,
            "loop_swa_window": 128,
            "vocab_size": 154880,
        }), encoding="utf-8")
        _rc_b, out_b = run_inspect(d_bad)
        assert out_b["level"] != "L1" and any("invalid_glm_loop_layout" in m for m in out_b["missing"]), out_b
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_b6d_kimi_k31_pro_2p8t_mxfp4_l1() -> None:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="cocoon_f1_b6d_"))
    try:
        d_k31 = tmp / "kimi_k31_pro"
        d_k31.mkdir()
        kda_l = [i for i in range(1, 94) if not ((i % 4 == 0 and i <= 92) or i == 93)]
        dsa_l = [i for i in range(1, 94) if (i % 4 == 0 and i <= 92) or i == 93]
        (d_k31 / "config.json").write_text(json.dumps({
            "architectures": ["KimiK31ForConditionalGeneration"],
            "model_type": "kimi_k31",
            "dtype": "bfloat16",
            "tie_word_embeddings": False,
            "image_placeholder": "<|kimi_image_placeholder|>",
            "media_placeholder_token_id": 163605,
            "text_config": {
                "architectures": ["KimiLinearForCausalLM"],
                "model_type": "kimi_linear",
                "hidden_size": 7168,
                "num_hidden_layers": 93,
                "vocab_size": 163840,
                "rms_norm_eps": 1e-5,
                "first_k_dense_replace": 1,
                "intermediate_size": 33792,
                "hidden_act": "situ",
                "activation_situ_beta": 4.0,
                "activation_situ_linear_beta": 25.0,
                "attn_res_block_size": 12,
                "num_attention_heads": 96,
                "num_key_value_heads": 96,
                "q_lora_rank": 1536,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "mla_use_nope": True,
                "mla_use_output_gate": True,
                "linear_attn_config": {
                    "kda_layers": kda_l,
                    "full_attn_layers": dsa_l,
                    "num_heads": 96,
                    "head_dim": 128,
                    "short_conv_kernel_size": 4,
                    "gate_lower_bound": -5.0,
                    "use_full_rank_gate": True,
                },
                "dsa_config": {
                    "dsa_layers": dsa_l,
                    "index_topk": 2048,
                    "index_head_dim": 128,
                    "index_num_heads": 32,
                    "index_rope_dim": 0,
                    "index_k_norm_type": "layernorm",
                },
                "num_experts": 896,
                "num_experts_per_token": 16,
                "moe_intermediate_size": 3072,
                "routed_expert_hidden_size": 3584,
                "latent_moe_use_norm": True,
                "num_shared_experts": 2,
                "moe_renormalize": True,
                "moe_router_activation_func": "sigmoid",
                "num_expert_group": 1,
                "topk_group": 1,
                "routed_scaling_factor": 1.0,
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "format": "mxfp4-pack-quantized",
                },
            },
        }), encoding="utf-8")
        (d_k31 / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {
                "language_model.lm_head.weight": "s0.safetensors",
                "language_model.model.embed_tokens.weight": "s0.safetensors",
                "language_model.model.norm.weight": "s0.safetensors",
                "language_model.model.output_attn_res_norm.weight": "s0.safetensors",
                "language_model.model.output_attn_res_proj.weight": "s0.safetensors",
                "language_model.model.layers.0.input_layernorm.weight": "s0.safetensors",
                "language_model.model.layers.0.post_attention_layernorm.weight": "s0.safetensors",
                "language_model.model.layers.0.self_attention_res_norm.weight": "s0.safetensors",
                "language_model.model.layers.0.self_attention_res_proj.weight": "s0.safetensors",
                "language_model.model.layers.0.mlp_res_norm.weight": "s0.safetensors",
                "language_model.model.layers.0.mlp_res_proj.weight": "s0.safetensors",
                "language_model.model.layers.0.self_attn.q_proj.weight": "s0.safetensors",
                "language_model.model.layers.0.self_attn.k_proj.weight": "s0.safetensors",
                "language_model.model.layers.0.self_attn.v_proj.weight": "s0.safetensors",
                "language_model.model.layers.0.self_attn.g_proj.weight": "s0.safetensors",
                "language_model.model.layers.0.self_attn.o_proj.weight": "s0.safetensors",
                "language_model.model.layers.0.self_attn.A_log": "s0.safetensors",
                "language_model.model.layers.0.self_attn.dt_bias": "s0.safetensors",
                "language_model.model.layers.0.mlp.gate_proj.weight": "s0.safetensors",
                "language_model.model.layers.0.mlp.up_proj.weight": "s0.safetensors",
                "language_model.model.layers.0.mlp.down_proj.weight": "s0.safetensors",
                "language_model.model.layers.3.self_attn.q_a_proj.weight": "s0.safetensors",
                "language_model.model.layers.3.self_attn.kv_b_proj.weight": "s0.safetensors",
                "language_model.model.layers.3.self_attn.g_proj.weight": "s0.safetensors",
                "language_model.model.layers.3.self_attn.indexer.wq_b.weight": "s0.safetensors",
                "language_model.model.layers.3.self_attn.indexer.wk.weight": "s0.safetensors",
                "language_model.model.layers.3.self_attn.indexer.k_norm.weight": "s0.safetensors",
                "language_model.model.layers.3.self_attn.indexer.k_norm.bias": "s0.safetensors",
                "language_model.model.layers.3.self_attn.indexer.weights_proj.weight": "s0.safetensors",
                "language_model.model.layers.3.block_sparse_moe.gate.weight": "s0.safetensors",
                "language_model.model.layers.3.block_sparse_moe.gate.e_score_correction_bias": "s0.safetensors",
                "language_model.model.layers.3.block_sparse_moe.routed_expert_down_proj.weight": "s0.safetensors",
                "language_model.model.layers.3.block_sparse_moe.routed_expert_norm.weight": "s0.safetensors",
                "language_model.model.layers.3.block_sparse_moe.routed_expert_up_proj.weight": "s0.safetensors",
                "language_model.model.layers.3.block_sparse_moe.shared_experts.gate_proj.weight": "s0.safetensors",
                "language_model.model.layers.3.block_sparse_moe.shared_experts.up_proj.weight": "s0.safetensors",
                "language_model.model.layers.3.block_sparse_moe.shared_experts.down_proj.weight": "s0.safetensors",
                "language_model.model.layers.3.block_sparse_moe.experts.0.w1.weight_packed": "s0.safetensors",
                "language_model.model.layers.3.block_sparse_moe.experts.0.w1.weight_scale": "s0.safetensors",
                "language_model.model.layers.3.block_sparse_moe.experts.0.w2.weight_packed": "s0.safetensors",
                "language_model.model.layers.3.block_sparse_moe.experts.0.w2.weight_scale": "s0.safetensors",
                "language_model.model.layers.3.block_sparse_moe.experts.0.w3.weight_packed": "s0.safetensors",
                "language_model.model.layers.3.block_sparse_moe.experts.0.w3.weight_scale": "s0.safetensors",
                "mm_projector.post_norm.weight": "s0.safetensors",
                "vision_tower.encoder.blocks.0.wqkv.weight": "s0.safetensors",
            }
        }), encoding="utf-8")
        rc, out = run_inspect(d_k31)
        assert rc == 0 and out["level"] == "L1", f"Kimi-K3.1-Pro must classify as L1: {out}"
        assert out["quantization"]["method"] == "mxfp4", out
        assert out["tensor_map"]["unmapped_count"] == 0, out
        assert out["tensor_map"]["skipped_count"] == 2, out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _write_minimal_gguf(path: pathlib.Path, arch: str, tensors: list[tuple[str, list[int], int]]) -> None:
    """Write a minimal valid GGUF v3 header for Factory inspection tests."""
    def pstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = [
        ("general.architecture", 8, pstr(arch)),
        (f"{arch}.block_count", 4, struct.pack("<I", 40)),
        (f"{arch}.embedding_length", 4, struct.pack("<I", 2048)),
        (f"{arch}.expert_count", 4, struct.pack("<I", 256)),
        (f"{arch}.expert_used_count", 4, struct.pack("<I", 8)),
    ]
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, vt, vb in kvs:
        buf += pstr(k) + struct.pack("<I", vt) + vb
    for name, dims, ty in tensors:
        buf += pstr(name) + struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", ty, 0)
    pad = ((len(buf) + 31) // 32) * 32 - len(buf)
    buf += b"\x00" * (pad + 64)
    path.write_bytes(bytes(buf))


def test_sparkle22_gguf_l0_and_unknown_gguf_l3() -> None:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="test_f1_gguf_"))
    try:
        # 1. Valid qwen4exp Sparkle-2.2 GGUF -> L0 / qwen4 / Qwen4
        gp = tmp / "Kvark-Sparkle-2.2-35B-A3B-UD-Q4_K_XL.gguf"
        _write_minimal_gguf(gp, "qwen4exp", [
            ("token_embd.weight", [2048, 248320], 8),
            ("output.weight", [2048, 248320], 8),
            ("blk.0.ffn_gate_exps.weight", [2048, 512, 256], 12),
            ("blk.0.ffn_up_exps.weight", [2048, 512, 256], 12),
            ("blk.0.ffn_down_exps.weight", [512, 2048, 256], 13),
        ])
        rc, out = run_inspect(gp)
        assert rc == 0, out
        assert out["level"] == "L0", out
        assert out["family"] == "qwen4", out
        assert out["engine_variant"] == "Qwen4", out

        # 2. Unsupported GGUF architecture -> fail-closed L3 / rejected
        bad_dir = tmp / "bad_gguf"
        bad_dir.mkdir()
        bad_gp = bad_dir / "alien.gguf"
        _write_minimal_gguf(bad_gp, "alien_arch_v9", [
            ("token_embd.weight", [2048, 32000], 8),
        ])
        rc2, out2 = run_inspect(bad_gp)
        assert rc2 != 0 or out2["level"] == "L3" or out2["status"] == "rejected", out2
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_support_matrix_sync() -> None:
    proc = subprocess.run([sys.executable, str(MATRIX_SCRIPT), "--check"], capture_output=True, text=True)
    assert proc.returncode == 0, f"generate_support_matrix --check failed:\n{proc.stdout}\n{proc.stderr}"


def main() -> int:
    tests = [
        test_registry_exists_and_covers_all_7_families,
        test_all_7_existing_families_recognized_as_l0,
        test_unknown_architecture_and_unknown_compute_field_rejected,
        test_phase_a_fail_closed_moe_rope_and_deepseek_v3_isolation,
        test_b2_mla_dsa_and_grouped_sigmoid_moe_l1,
        test_b3_gemma4_moe_ple_kv_sharing_l1_and_dense_l0,
        test_b4_nemochonk_params_json_gdp_sparse_mxfp4_l1,
        test_b5_kda_lightning_minimax_m25_l1,
        test_b6a_nemotron_35_mamba2_relu2_latent_moe_l1,
        test_b6b_ergo_1_1t_mxfp4_sharded_l1,
        test_b6c_glm54_loop_mxfp8_and_fp8_l1,
        test_b6d_kimi_k31_pro_2p8t_mxfp4_l1,
        test_sparkle22_gguf_l0_and_unknown_gguf_l3,
        test_support_matrix_sync,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} F1 TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
