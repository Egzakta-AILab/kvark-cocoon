#!/usr/bin/env python3
"""Kvark Cocoon Model Factory CLI (`scripts/factory.py`, PR F1: registry & inspect).

Usage:
  python scripts/factory.py inspect --model-dir <dir> [--json] [--max-seq 8192]

Reads ONLY `config.json` (or `backbone/config.json`), weight index / SafeTensors headers
(never tensor payloads), tokenizer metadata, and license/revision metadata, then emits a
fail-closed classification:
  - L0: Known registered architecture + supported quant + 100% mapped/skipped tensors
  - L1: New combination of existing supported blocks (ModelSpec only, 0 family Rust code)
  - L2: Exactly 1 missing block (known kernels & weight format)
  - L3: Missing kernel, unsupported weight format, multiple missing blocks, or unknown
        compute-affecting config field (rejected; never guesses)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import importlib.util
import json
import os
import pathlib
import platform
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any

REPO = pathlib.Path(__file__).resolve().parent.parent
REGISTRY_PATH = REPO / "crates" / "cocoon-engine" / "model_registry.json"
DEFAULT_STATE_DIR = pathlib.Path.home() / ".cache" / "cocoon" / "factory_runs"
PIPELINE_STAGES = [
    "inspect",
    "plan",
    "reference",
    "build",
    "first_token",
    "conformance",
    "bench",
    "bundle",
]
VALID_TARGETS = ("sm_86", "sm_89", "sm_90", "sm_120")

DTYPE_BYTES = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "BF16": 2,
    "F16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}


def load_registry() -> dict[str, Any]:
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def read_safetensors_header(path: pathlib.Path) -> dict[str, Any]:
    """Read ONLY the JSON header of a .safetensors shard without touching weight bytes."""
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) < 8:
            raise ValueError(f"truncated safetensors header: {path.name}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if hdr_len > 256 * 1024 * 1024:
            raise ValueError(f"unreasonable safetensors header size {hdr_len}: {path.name}")
        hdr_bytes = f.read(hdr_len)
        return json.loads(hdr_bytes.decode("utf-8"))


def collect_tensors(model_path: pathlib.Path, cfg_dir: pathlib.Path) -> tuple[str, list[dict[str, Any]]]:
    """Collect tensor names, dtypes, shapes, and byte sizes from index or shard headers only."""
    if model_path.is_file():
        sz = model_path.stat().st_size
        return (
            "ccn_archive",
            [{
                "name": model_path.name,
                "dtype": "CCN",
                "shape": [sz],
                "nbytes": sz,
            }],
        )

    # Prefer reading .safetensors headers when present because they include dtype + shape + exact bytes.
    shard_files = sorted(cfg_dir.glob("*.safetensors"))
    if not shard_files and cfg_dir != model_path:
        shard_files = sorted(model_path.glob("*.safetensors"))

    tensors: list[dict[str, Any]] = []
    if shard_files:
        for sf in shard_files:
            hdr = read_safetensors_header(sf)
            for name, meta in hdr.items():
                if name == "__metadata__":
                    continue
                dtype = str(meta.get("dtype", "UNKNOWN"))
                shape = list(meta.get("shape", []))
                offs = meta.get("data_offsets")
                if isinstance(offs, list) and len(offs) == 2:
                    nbytes = max(0, int(offs[1]) - int(offs[0]))
                else:
                    elems = 1
                    for d in shape:
                        elems *= int(d)
                    nbytes = elems * DTYPE_BYTES.get(dtype, 2)
                tensors.append({
                    "name": name,
                    "dtype": dtype,
                    "shape": shape,
                    "nbytes": nbytes,
                    "shard": sf.name,
                })
        tensors.sort(key=lambda x: x["name"])
        return "safetensors_headers", tensors

    # Fall back to model.safetensors.index.json / consolidated.safetensors.index.json when shards are not materialized yet.
    for idx_name in (
        "model.safetensors.index.json",
        "consolidated.safetensors.index.json",
        "pytorch_model.bin.index.json",
    ):
        for base in (cfg_dir, model_path):
            idx_path = base / idx_name
            if idx_path.is_file():
                doc = json.loads(idx_path.read_text(encoding="utf-8"))
                wmap = doc.get("weight_map") or {}
                for name, shard in sorted(wmap.items()):
                    tensors.append({
                        "name": name,
                        "dtype": "INDEX_ONLY",
                        "shape": [],
                        "nbytes": 0,
                        "shard": shard,
                    })
                return idx_name, tensors

    return "none", []


def match_family_from_registry(
    reg: dict[str, Any],
    model_path: pathlib.Path,
) -> tuple[dict[str, Any] | None, pathlib.Path | None, str | None, dict[str, Any] | None]:
    """Match model_path against the canonical registry using identical rules to Rust."""
    if not model_path.is_dir():
        for fam in reg["families"]:
            if fam["detect"].get("kind") == "file":
                return fam, None, None, None
        return None, None, None, None

    # Locate config.json (prefer backbone/config.json if present for DeepSeek-V4.1 style dirs)
    for fam in reg["families"]:
        det = fam["detect"]
        if det.get("kind") != "dir":
            continue
        cfg_path = None
        for rel in det.get("config_relpaths", ["config.json"]):
            cand = model_path / rel
            if cand.is_file():
                cfg_path = cand
                break
        if cfg_path is None:
            continue
        txt = cfg_path.read_text(encoding="utf-8")
        raw_any = det.get("raw_contains_any", [])
        if raw_any:
            if not any(needle in txt for needle in raw_any):
                continue
            if any(banned in txt for banned in det.get("raw_must_not_contain", [])):
                continue
            try:
                root = json.loads(txt)
            except Exception:
                continue
            dim_mm = det.get("require_dim_mismatch")
            if dim_mm:
                tc = root.get("text_config") if isinstance(root.get("text_config"), dict) else root
                h = int(tc.get("hidden_size", dim_mm["hidden_size"]))
                ne = int(tc.get("num_experts", dim_mm["num_experts"]))
                if not (h != dim_mm["hidden_size"] or ne != dim_mm["num_experts"]):
                    continue
            if fam["id"] == "gemma4":
                tc = root.get("text_config") if isinstance(root.get("text_config"), dict) else root
                if (
                    bool(tc.get("enable_moe_block"))
                    or int(tc.get("hidden_size_per_layer_input") or 0) > 0
                    or int(tc.get("num_kv_shared_layers") or 0) > 0
                ):
                    continue
            return fam, cfg_path, txt, root

        try:
            root = json.loads(txt)
        except Exception:
            continue
        tc = root.get("text_config") if isinstance(root.get("text_config"), dict) else root
        mt = str(tc.get("model_type") or root.get("model_type") or "").lower()
        archs = [str(a).lower() for a in (root.get("architectures") or [])]
        if any(k in mt for k in det.get("model_type_contains_any", [])):
            return fam, cfg_path, txt, root
        if any(any(k in a for k in det.get("arch_contains_any", [])) for a in archs):
            return fam, cfg_path, txt, root
        if any(k in tc for k in det.get("structural_keys_any", [])):
            return fam, cfg_path, txt, root
        all_keys = det.get("structural_keys_all", [])
        if all_keys and all(k in tc for k in all_keys):
            return fam, cfg_path, txt, root

    # No family matched; still load config.json or native Mistral params.json for L1/L2/L3 analysis
    for rel in ("config.json", "backbone/config.json", "params.json"):
        cand = model_path / rel
        if cand.is_file():
            txt = cand.read_text(encoding="utf-8")
            try:
                return None, cand, txt, json.loads(txt)
            except Exception:
                return None, cand, txt, None
    return None, None, None, None


def normalize_mistral_params_json(root: dict[str, Any]) -> dict[str, Any]:
    """Build a canonical HF-equivalent text_config dict from Mistral native params.json
    while preserving all original top-level keys for strict unknown-field checking."""
    out = dict(root)
    if "hidden_size" not in out and isinstance(root.get("dim"), int):
        out["hidden_size"] = root["dim"]
    pat = str(root.get("hybrid_layer_pattern") or "").strip()
    if "num_hidden_layers" not in out:
        if isinstance(root.get("n_layers"), int):
            out["num_hidden_layers"] = root["n_layers"]
        elif pat:
            out["num_hidden_layers"] = len(pat)
    if "num_attention_heads" not in out and isinstance(root.get("n_heads"), int):
        out["num_attention_heads"] = root["n_heads"]
    if "num_key_value_heads" not in out and isinstance(root.get("n_kv_heads"), int):
        out["num_key_value_heads"] = root["n_kv_heads"]
    if "intermediate_size" not in out and isinstance(root.get("hidden_dim"), int):
        out["intermediate_size"] = root["hidden_dim"]
    if "rms_norm_eps" not in out and isinstance(root.get("norm_eps"), (int, float)):
        out["rms_norm_eps"] = root["norm_eps"]
    if "max_position_embeddings" not in out and isinstance(root.get("max_seq_len"), int):
        out["max_position_embeddings"] = root["max_seq_len"]
    if "tie_word_embeddings" not in out and isinstance(root.get("tied_embeddings"), bool):
        out["tie_word_embeddings"] = root["tied_embeddings"]
    if "model_type" not in out:
        lnc = str(root.get("layer_naming_convention") or "").strip().lower()
        wr = (root.get("residual") or {}).get("wide_residual") if isinstance(root.get("residual"), dict) else None
        n_res_wr = int(wr.get("num_residuals") or 1) if isinstance(wr, dict) else int(root.get("num_residuals") or 1)
        out["model_type"] = "nemochonk" if (lnc == "megatron" or pat or n_res_wr > 1) else "mistral"
    res = root.get("residual")
    if isinstance(res, dict) and isinstance(res.get("wide_residual"), dict):
        wr = res["wide_residual"]
        if "num_residuals" not in out and isinstance(wr.get("num_residuals"), int):
            out["num_residuals"] = wr["num_residuals"]
    ffn_type = str(root.get("ffn_type") or "").strip().lower()
    if ffn_type == "squared_relu" and "hidden_act" not in out:
        out["hidden_act"] = "clamped_relu2"
    moe = root.get("moe")
    if isinstance(moe, dict):
        if "num_experts" not in out and isinstance(moe.get("num_experts") or moe.get("n_routed_experts"), int):
            out["num_experts"] = int(moe.get("num_experts") or moe.get("n_routed_experts"))
        if "num_experts_per_tok" not in out and isinstance(moe.get("num_experts_per_tok") or moe.get("top_k"), int):
            out["num_experts_per_tok"] = int(moe.get("num_experts_per_tok") or moe.get("top_k"))
        if "moe_intermediate_size" not in out and isinstance(
            moe.get("moe_intermediate_size") or moe.get("expert_hidden_dim") or moe.get("hidden_dim"), int
        ):
            out["moe_intermediate_size"] = int(
                moe.get("moe_intermediate_size") or moe.get("expert_hidden_dim") or moe.get("hidden_dim")
            )
        if "moe_latent_size" not in out and isinstance(moe.get("expert_latent_dim"), int):
            out["moe_latent_size"] = int(moe["expert_latent_dim"])
        if "n_shared_experts" not in out and isinstance(moe.get("num_shared_experts") or moe.get("n_shared_experts"), int):
            out["n_shared_experts"] = int(moe.get("num_shared_experts") or moe.get("n_shared_experts"))
        if "shared_expert_intermediate_size" not in out and isinstance(
            moe.get("shared_expert_intermediate_size") or moe.get("shared_hidden_dim"), int
        ):
            out["shared_expert_intermediate_size"] = int(
                moe.get("shared_expert_intermediate_size") or moe.get("shared_hidden_dim")
            )
        if "scoring_func" not in out:
            renorm = str(moe.get("renorm_strategy") or "").strip().upper()
            if renorm == "NORMALIZED_SIGMOID":
                out["scoring_func"] = "sigmoid"
            elif isinstance(moe.get("scoring_func"), str):
                out["scoring_func"] = moe["scoring_func"]
        if "n_group" not in out and isinstance(moe.get("num_expert_groups"), int):
            out["n_group"] = int(moe["num_expert_groups"])
        if "topk_group" not in out and isinstance(moe.get("num_expert_groups_per_tok"), int):
            out["topk_group"] = int(moe["num_expert_groups_per_tok"])
        if "routed_scaling_factor" not in out and isinstance(moe.get("routed_scale"), (int, float)):
            out["routed_scaling_factor"] = float(moe["routed_scale"])
        if "shortcut_moe_pos1" not in out and isinstance(moe.get("shortcut_moe_pos1"), bool):
            out["shortcut_moe_pos1"] = moe["shortcut_moe_pos1"]
    gdp = root.get("delta_product") or root.get("gdp")
    if isinstance(gdp, dict):
        if "num_householder" not in out and isinstance(gdp.get("num_householder"), int):
            out["num_householder"] = gdp["num_householder"]
        if "linear_num_value_heads" not in out and isinstance(
            gdp.get("n_v_heads") or gdp.get("n_qk_heads") or gdp.get("n_heads") or gdp.get("num_heads") or gdp.get("linear_num_value_heads"), int
        ):
            out["linear_num_value_heads"] = int(
                gdp.get("n_v_heads") or gdp.get("n_qk_heads") or gdp.get("n_heads") or gdp.get("num_heads") or gdp.get("linear_num_value_heads")
            )
        if "linear_key_head_dim" not in out and isinstance(
            gdp.get("qk_head_dim") or gdp.get("key_head_dim") or gdp.get("linear_key_head_dim"), int
        ):
            out["linear_key_head_dim"] = int(
                gdp.get("qk_head_dim") or gdp.get("key_head_dim") or gdp.get("linear_key_head_dim")
            )
        if "linear_value_head_dim" not in out and isinstance(
            gdp.get("v_head_dim") or gdp.get("value_head_dim") or gdp.get("linear_value_head_dim"), int
        ):
            out["linear_value_head_dim"] = int(
                gdp.get("v_head_dim") or gdp.get("value_head_dim") or gdp.get("linear_value_head_dim")
            )
        if "linear_conv_kernel_dim" not in out and isinstance(
            gdp.get("conv_kernel_size") or gdp.get("d_conv"), int
        ):
            out["linear_conv_kernel_dim"] = int(gdp.get("conv_kernel_size") or gdp.get("d_conv"))
    sa = root.get("dsa") or root.get("sparse_attention") or root.get("indexer")
    if isinstance(sa, dict):
        if "index_n_heads" not in out and isinstance(
            sa.get("index_n_heads") or sa.get("indexer_n_heads") or sa.get("n_heads"), int
        ):
            out["index_n_heads"] = int(
                sa.get("index_n_heads") or sa.get("indexer_n_heads") or sa.get("n_heads")
            )
        if "index_head_dim" not in out and isinstance(
            sa.get("index_head_dim") or sa.get("indexer_head_dim") or sa.get("head_dim"), int
        ):
            out["index_head_dim"] = int(
                sa.get("index_head_dim") or sa.get("indexer_head_dim") or sa.get("head_dim")
            )
        if "index_topk" not in out and isinstance(
            sa.get("index_topk") or sa.get("top_k") or sa.get("topk"), int
        ):
            out["index_topk"] = int(sa.get("index_topk") or sa.get("top_k") or sa.get("topk"))
    return out


def extract_license(model_path: pathlib.Path, root: dict[str, Any] | None) -> str:
    if isinstance(root, dict) and isinstance(root.get("license"), str) and root["license"].strip():
        return root["license"].strip()
    base = model_path if model_path.is_dir() else model_path.parent
    readme = base / "README.md"
    if readme.is_file():
        head = readme.read_text(encoding="utf-8", errors="replace")[:4096]
        m = re.search(r"(?m)^license\s*:\s*([^\r\n#]+)", head)
        if m:
            return m.group(1).strip().strip("'\"")
    for lic_name in ("LICENSE", "LICENSE.txt", "LICENSE.md"):
        lp = base / lic_name
        if lp.is_file():
            first = lp.read_text(encoding="utf-8", errors="replace").splitlines()[:5]
            joined = " ".join(first).lower()
            if "apache license" in joined:
                return "apache-2.0"
            if "mit license" in joined:
                return "mit"
            if "gemma" in joined:
                return "gemma"
            return lic_name
    return "unknown"


def extract_revision(model_path: pathlib.Path, root: dict[str, Any] | None) -> str:
    if isinstance(root, dict):
        for k in ("revision", "commit_hash"):
            if isinstance(root.get(k), str) and root[k].strip():
                return root[k].strip()
    base = model_path if model_path.is_dir() else model_path.parent
    for cand in ("manifest.json", ".hf_revision", "REVISION", "config.json"):
        p = base / cand
        if not p.is_file():
            continue
        if cand.endswith(".json"):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                for k in ("revision", "commit_hash", "git_commit", "hf_revision"):
                    if isinstance(d.get(k), str) and d[k].strip():
                        return d[k].strip()
            except Exception:
                pass
        else:
            txt = p.read_text(encoding="utf-8", errors="replace").strip()
            if txt:
                return txt
    # Check HF snapshot path convention: .../snapshots/<40-hex>
    for part in reversed(base.resolve().parts):
        if re.fullmatch(r"[0-9a-fA-F]{40}", part):
            return part
    return "local-unpinned"


def inspect_tokenizer(model_path: pathlib.Path, matched_family: dict[str, Any] | None) -> dict[str, Any]:
    if not model_path.is_dir():
        return {
            "has_tokenizer_json": False,
            "has_tokenizer_config": False,
            "has_chat_template": False,
            "tokenizer_class": "embedded_ccn",
            "template_family": matched_family["template_family"] if matched_family else None,
        }
    tok_json = model_path / "tokenizer.json"
    tekken_json = model_path / "tekken.json"
    tok_cfg = model_path / "tokenizer_config.json"
    jinja = model_path / "chat_template.jinja"
    tokenizer_class = "MistralTekken" if tekken_json.is_file() else None
    has_template = jinja.is_file()
    if tok_cfg.is_file():
        try:
            d = json.loads(tok_cfg.read_text(encoding="utf-8"))
            if d.get("tokenizer_class"):
                tokenizer_class = d.get("tokenizer_class")
            if d.get("chat_template"):
                has_template = True
        except Exception:
            pass
    return {
        "has_tokenizer_json": tok_json.is_file(),
        "has_tekken_json": tekken_json.is_file(),
        "has_tokenizer_config": tok_cfg.is_file(),
        "has_chat_template": has_template,
        "tokenizer_class": tokenizer_class,
        "template_family": matched_family["template_family"] if matched_family else ("Mistral" if tekken_json.is_file() else None),
    }


def detect_quantization(root: dict[str, Any], tensors: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """Detect checkpoint quantization method from config + tensor dtypes/scale keys."""
    dtypes = sorted({t["dtype"] for t in tensors if t.get("dtype") not in ("INDEX_ONLY", "UNKNOWN")})
    names = [t["name"] for t in tensors]
    tc = (
        root.get("text_config")
        if isinstance(root.get("text_config"), dict)
        else (root.get("llm_config") if isinstance(root.get("llm_config"), dict) else root)
    )
    conv = root.get("converted")
    moe_obj = root.get("moe")
    if (isinstance(conv, dict) and conv.get("PackMxfp4RoutedExperts") is True) or (
        isinstance(moe_obj, dict) and str(moe_obj.get("experts_fake_quant") or "").lower() == "mxfp4"
    ):
        return "mxfp4", dtypes
    qcfg = tc.get("quantization_config") or root.get("quantization_config") or root.get("quantization")
    if isinstance(qcfg, dict):
        if qcfg.get("use_ue8m0_for_qscales") is True:
            return "mxfp8", dtypes
        qfmt = str(qcfg.get("format") or "").lower().strip()
        if "nvfp4" in qfmt:
            return "nvfp4", dtypes
        if "mxfp4" in qfmt:
            return "mxfp4", dtypes
        if "mxfp8" in qfmt:
            return "mxfp8", dtypes
        cgroups = qcfg.get("config_groups")
        if isinstance(cgroups, dict):
            for cg in cgroups.values():
                if isinstance(cg, dict):
                    cgf = str(cg.get("format") or "").lower().strip()
                    if "nvfp4" in cgf:
                        return "nvfp4", dtypes
                    if "mxfp4" in cgf:
                        return "mxfp4", dtypes
                    if "mxfp8" in cgf:
                        return "mxfp8", dtypes
        qm = str(
            qcfg.get("quant_method")
            or qcfg.get("quant_algo")
            or qcfg.get("format")
            or qcfg.get("qformat_weight")
            or ""
        ).lower().strip()
        qa = str(qcfg.get("quant_algo") or "").lower().strip()
        if "mxfp4" in qm or "fp4_e2m1" in qm or "mxfp4" in qa:
            return "mxfp4", dtypes
        if "mxfp8" in qm or "mxfp8" in qa:
            return "mxfp8", dtypes
        if "nvfp4" in qm or "nvfp4" in qa or (qm == "modelopt" and (any(n.endswith(".weight_scale_2") for n in names) or "mixed" in qa)):
            return "nvfp4", dtypes
        if qm:
            return qm, dtypes
    if any(n.endswith((".weight_scale_2", ".weight_global_scale")) for n in names):
        return "nvfp4", dtypes
    if any(n.endswith(".weight_scale_inv") for n in names):
        return "fp8_block128", dtypes
    non_ple_mx = [
        t for t in tensors
        if t["name"].endswith((".qscale_weight", ".weight_scale"))
        and ".ple." not in t["name"]
        and t.get("dtype") in ("U8", "INDEX_ONLY")
    ]
    if non_ple_mx:
        if "F8_E4M3" in dtypes:
            return "mxfp8", dtypes
        return "mxfp4", dtypes
    if "F8_E4M3" in dtypes:
        return "fp8_block128", dtypes
    if any(".q_weight" in n or ".trellis" in n for n in names):
        return "exl3", dtypes
    dt = str(tc.get("torch_dtype") or tc.get("dtype") or root.get("torch_dtype") or "bf16").lower()
    if dt in ("bfloat16", "bf16"):
        return "bf16", dtypes
    if dt in ("float16", "fp16"):
        return "fp16", dtypes
    return dt, dtypes


def map_tensors(
    tensors: list[dict[str, Any]],
    rules: dict[str, Any],
) -> dict[str, Any]:
    used_rx = [(re.compile(r["regex"]), r["role"]) for r in rules.get("used_patterns", [])]
    skip_rx = [(re.compile(r["regex"]), r["reason"]) for r in rules.get("skipped_patterns", [])]
    mapped: list[dict[str, Any]] = []
    used_count = 0
    skipped_count = 0
    unmapped_count = 0
    for t in tensors:
        name = t["name"]
        entry = {
            "name": name,
            "dtype": t["dtype"],
            "shape": t["shape"],
            "nbytes": t["nbytes"],
            "status": "unmapped",
            "role": None,
            "reason": None,
        }
        matched = False
        for rx, reason in skip_rx:
            if rx.search(name):
                entry["status"] = "skipped"
                entry["reason"] = reason
                skipped_count += 1
                matched = True
                break
        if not matched:
            for rx, role in used_rx:
                if rx.search(name):
                    entry["status"] = "used"
                    entry["role"] = role
                    used_count += 1
                    matched = True
                    break
        if not matched:
            entry["reason"] = "unrecognized_tensor_name"
            unmapped_count += 1
        mapped.append(entry)
    return {
        "total_count": len(mapped),
        "used_count": used_count,
        "skipped_count": skipped_count,
        "unmapped_count": unmapped_count,
        "tensors": mapped,
    }


def estimate_memory_per_gpu(
    root: dict[str, Any] | None,
    tensors: list[dict[str, Any]],
    quant_method: str,
    max_seq: int,
) -> dict[str, dict[str, float]]:
    """Estimate per-GPU VRAM footprint (weights + KV cache + runtime overhead) for 1/2/4/8 GPUs."""
    actual_bytes = sum(int(t.get("nbytes", 0)) for t in tensors)
    bpe = 2.0
    if "mxfp4" in quant_method:
        bpe = 0.53125
    elif "fp4" in quant_method or "nvfp4" in quant_method:
        bpe = 0.5625
    elif "mxfp8" in quant_method:
        bpe = 1.03125
    elif "fp8" in quant_method:
        bpe = 1.02
    elif "exl3" in quant_method:
        bpe = 0.55

    kv_bytes = 0
    est_weight_bytes = actual_bytes
    if isinstance(root, dict):
        tc = (
            root.get("text_config")
            if isinstance(root.get("text_config"), dict)
            else (root.get("llm_config") if isinstance(root.get("llm_config"), dict) else root)
        )
        if "dim" in tc and "hidden_size" not in tc:
            tc = normalize_mistral_params_json(tc)
        h = int(tc.get("hidden_size", 2048))
        n_layers = int(tc.get("num_hidden_layers", 32))
        n_kv = int(tc.get("num_key_value_heads", tc.get("num_attention_heads", 8)))
        hd = int(tc.get("head_dim", max(64, h // max(1, int(tc.get("num_attention_heads", 16))))))
        vocab = int(tc.get("vocab_size", 65536))
        inter = int(tc.get("moe_intermediate_size") or tc.get("intermediate_size") or (4 * h))
        n_exp = int(tc.get("num_experts") or tc.get("n_routed_experts") or tc.get("num_local_experts") or 1)
        # Only full/sliding/sparse attention layers allocate KV cache (BF16 K+V or compressed Latent MLA + DSA)
        hpat = str(tc.get("hybrid_layer_pattern") or tc.get("hybrid_override_pattern") or "").strip()
        lbt = tc.get("layers_block_type")
        lt = tc.get("layer_types")
        lin_cfg = tc.get("linear_attn_config")
        atl = tc.get("attn_type_list")
        if isinstance(lbt, list) and lbt:
            kv_layers = sum(1 for x in lbt if str(x).lower() == "attention")
        elif hpat:
            kv_layers = hpat.count("*")
        elif isinstance(lin_cfg, dict) and isinstance(lin_cfg.get("full_attn_layers"), list):
            kv_layers = len(lin_cfg["full_attn_layers"])
        elif isinstance(atl, list) and atl:
            kv_layers = sum(1 for x in atl if x == 1)
        elif isinstance(lt, list) and lt:
            kv_layers = sum(1 for x in lt if str(x) not in ("linear_attention", "gated_delta_product", "delta_product", "gdp", "kimi_delta_attention", "kda", "lightning_attention", "lightning"))
        else:
            kv_layers = n_layers
        loop_cyc = int(tc.get("loop_cycles") or 1)
        loop_l = int(tc.get("loop_layers") or 0)
        if loop_cyc >= 2 and loop_l > 0:
            kv_layers = int(tc.get("loop_prelude_layers") or 0) + loop_cyc * loop_l + int(tc.get("loop_coda_layers") or 0)
        r_kv = int(tc.get("kv_lora_rank") or 0)
        if r_kv > 0:
            d_rope = int(tc.get("qk_rope_head_dim") or 0)
            d_idx = int(tc.get("index_head_dim") or 0) if int(tc.get("index_topk") or 0) > 0 else 0
            kv_bytes = kv_layers * max_seq * (r_kv + d_rope + d_idx) * 2
        else:
            kv_bytes = kv_layers * 2 * max_seq * n_kv * hd * 2
        if est_weight_bytes == 0:
            embed_params = 2 * vocab * h
            lat_dim = int(tc.get("moe_latent_size") or 0)
            if hpat and lat_dim > 0:
                n_moe_layers = hpat.count("E")
                n_dense_layers = hpat.count("-")
                n_mixers = hpat.count("M") + hpat.count("*")
                attn_params = n_mixers * (4 * h * h)
                dense_params = n_dense_layers * (2 * h * int(tc.get("intermediate_size") or (4 * h)))
                moe_params = n_moe_layers * (n_exp * 2 * lat_dim * inter + 2 * h * lat_dim + 2 * h * inter)
                est_weight_bytes = int(embed_params * 2 + (attn_params + dense_params) * 1.03125 + moe_params * bpe)
            else:
                attn_params = n_layers * (4 * h * h)
                ffn_params = n_layers * n_exp * (3 * h * inter)
                est_weight_bytes = int(embed_params * 2 + (attn_params + ffn_params) * bpe)

    gib = float(1024 ** 3)
    out: dict[str, dict[str, float]] = {}
    for gpus in (1, 2, 4, 8):
        w_gb = (est_weight_bytes / gpus) / gib
        kv_gb = (kv_bytes / gpus) / gib
        overhead_gb = 0.75 + 0.04 * w_gb
        out[str(gpus)] = {
            "weights_gb": round(w_gb, 3),
            "kv_cache_gb": round(kv_gb, 3),
            "runtime_overhead_gb": round(overhead_gb, 3),
            "total_gb": round(w_gb + kv_gb + overhead_gb, 3),
        }
    return out


def _is_strict_int(val: Any) -> bool:
    return type(val) is int


def _is_strict_number(val: Any) -> bool:
    return type(val) in (int, float)


def _validate_constrained_value(path: str, val: Any, spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    expected_type = spec.get("type")
    if expected_type == "bool":
        if type(val) is not bool:
            return [f"invalid_config_type:{path}:expected=bool,got={type(val).__name__}"]
    elif expected_type == "int":
        if not _is_strict_int(val):
            return [f"invalid_config_type:{path}:expected=int,got={type(val).__name__}"]
    elif expected_type == "str":
        if type(val) is not str:
            return [f"invalid_config_type:{path}:expected=str,got={type(val).__name__}"]
    elif expected_type == "null":
        if val is not None:
            return [f"unsupported_config_value:{path}:expected=null,got={val!r}"]
        return []
    elif expected_type == "list_str":
        if not isinstance(val, list) or not all(type(x) is str for x in val):
            return [f"invalid_config_type:{path}:expected=list[str],got={type(val).__name__}"]
    elif expected_type == "number_positive":
        if not _is_strict_number(val) or float(val) <= 0.0:
            return [f"invalid_config_type:{path}:expected=positive_number,got={val!r}"]
    elif expected_type == "object":
        if not isinstance(val, dict):
            return [f"invalid_config_type:{path}:expected=object,got={type(val).__name__}"]
        allowed_keys = set(spec.get("allowed_keys") or [])
        for k in sorted(val.keys()):
            if k not in allowed_keys:
                errors.append(f"unknown_compute_field:{path}.{k}")
        for k, subspec in (spec.get("fields") or {}).items():
            if k in val:
                errors.extend(_validate_constrained_value(f"{path}.{k}", val[k], subspec))
        return errors

    if "allowed_values" in spec:
        allowed = spec["allowed_values"]
        if not any(type(val) is type(a) and val == a for a in allowed):
            errors.append(f"unsupported_config_value:{path}:got={val!r},supported={allowed!r}")
    return errors


def find_unknown_compute_fields(
    root: dict[str, Any],
    reg: dict[str, Any],
    matched_family: dict[str, Any] | None,
) -> list[str]:
    base_allowed = set(reg.get("known_common_compute_fields", [])) | set(reg.get("known_metadata_fields", []))
    if matched_family:
        base_allowed |= set(matched_family.get("config_compute_fields", []))
    constraints = (matched_family or {}).get("config_field_constraints") or {}
    root_constrained = set((constraints.get("root_fields") or {}).keys())
    tc_constrained = set((constraints.get("text_config_fields") or {}).keys())

    has_nested_tc = isinstance(root.get("text_config"), dict) or isinstance(root.get("llm_config"), dict)
    tc = (
        root["text_config"]
        if isinstance(root.get("text_config"), dict)
        else (root["llm_config"] if isinstance(root.get("llm_config"), dict) else root)
    )

    unknown: set[str] = set()
    root_allowed = base_allowed | root_constrained | (tc_constrained if not has_nested_tc else set())
    tc_allowed = base_allowed | tc_constrained

    if isinstance(root, dict):
        for k in root.keys():
            if k not in root_allowed:
                if has_nested_tc and k in tc_constrained:
                    # Misplaced text_config-only field at root: validated explicitly with placement error
                    continue
                unknown.add(k)
    if has_nested_tc and isinstance(tc, dict):
        for k in tc.keys():
            if k not in tc_allowed:
                if k in root_constrained:
                    # Misplaced root-only field inside text_config: validated explicitly with placement error
                    continue
                unknown.add(k)
    # Also surface any unknown sub-keys inside nested constrained objects (e.g. text_config.mtp.*)
    for field_name, spec in (constraints.get("text_config_fields") or {}).items():
        if spec.get("type") == "object" and isinstance(tc, dict) and isinstance(tc.get(field_name), dict):
            allowed_sub = set(spec.get("allowed_keys") or [])
            prefix = f"text_config.{field_name}" if has_nested_tc else field_name
            for sub_k in tc[field_name].keys():
                if sub_k not in allowed_sub:
                    unknown.add(f"{prefix}.{sub_k}")
    return sorted(unknown)


def validate_family_config_constraints(
    root: dict[str, Any],
    tc: dict[str, Any],
    matched_family: dict[str, Any] | None,
) -> list[str]:
    """Validate family-scoped config placement, types, supported values, and cross-field invariants."""
    if not matched_family:
        return []
    constraints = matched_family.get("config_field_constraints") or {}
    if not constraints:
        return []

    errors: list[str] = []
    has_nested_tc = isinstance(root.get("text_config"), dict)
    tc_prefix = "text_config." if has_nested_tc else ""
    root_fields = constraints.get("root_fields") or {}
    tc_fields = constraints.get("text_config_fields") or {}

    # 1. Placement & value checks for root-only fields
    for k, spec in root_fields.items():
        if has_nested_tc and k in tc:
            errors.append(f"invalid_config_placement:text_config.{k}:must_be_at_root")
        if k in root:
            errors.extend(_validate_constrained_value(k, root[k], spec))

    # 2. Placement & value checks for text_config-scoped fields
    for k, spec in tc_fields.items():
        if has_nested_tc and k in root:
            errors.append(f"invalid_config_placement:{k}:must_be_in_text_config")
        if k in tc:
            # Skip emitting duplicate unknown_compute_field for nested objects (already surfaced by find_unknown_compute_fields)
            val_errs = _validate_constrained_value(f"{tc_prefix}{k}", tc[k], spec)
            for e in val_errs:
                if not e.startswith("unknown_compute_field:"):
                    errors.append(e)

    # 3. Qwen4-specific cross-field interdependencies verified against crates/cocoon-engine/src/qwen4.rs
    if matched_family.get("id") == "qwen4":
        mtp = tc.get("mtp")
        if isinstance(mtp, dict):
            mtp_nl = mtp.get("num_hidden_layers")
            tc_mtp_nl = tc.get("mtp_num_hidden_layers")
            if _is_strict_int(mtp_nl) and _is_strict_int(tc_mtp_nl) and mtp_nl != tc_mtp_nl:
                errors.append(
                    f"invalid_config_interdependency:{tc_prefix}mtp.num_hidden_layers({mtp_nl})"
                    f"!={tc_prefix}mtp_num_hidden_layers({tc_mtp_nl})"
                )
            mtp_lt = mtp.get("layer_types")
            if isinstance(mtp_lt, list) and _is_strict_int(mtp_nl) and len(mtp_lt) != mtp_nl:
                errors.append(
                    f"invalid_config_interdependency:len({tc_prefix}mtp.layer_types)({len(mtp_lt)})"
                    f"!={tc_prefix}mtp.num_hidden_layers({mtp_nl})"
                )
            mtp_rope = mtp.get("rope_theta")
            rp = tc.get("rope_parameters") if isinstance(tc.get("rope_parameters"), dict) else {}
            main_rope = rp.get("rope_theta", tc.get("rope_theta"))
            if _is_strict_number(mtp_rope) and _is_strict_number(main_rope):
                if float(mtp_rope) != float(main_rope):
                    errors.append(
                        f"invalid_config_interdependency:{tc_prefix}mtp.rope_theta({mtp_rope})"
                        f"!=main_rope_theta({main_rope})"
                    )

        ple_keys_present = any(
            k in tc
            for k in ("ple_conv_kernel_size", "split_ngram_parts", "ngram_vocab_size_base", "make_ngram_vocab_size_divisible_by")
        )
        if ple_keys_present:
            if "ngram_size" in tc and (not _is_strict_int(tc["ngram_size"]) or tc["ngram_size"] != 3):
                errors.append(f"unsupported_config_value:{tc_prefix}ngram_size:got={tc['ngram_size']!r},supported=[3]")
            if "heads_per_ngram" in tc and (not _is_strict_int(tc["heads_per_ngram"]) or tc["heads_per_ngram"] != 8):
                errors.append(f"unsupported_config_value:{tc_prefix}heads_per_ngram:got={tc['heads_per_ngram']!r},supported=[8]")
            h = tc.get("hidden_size")
            if "ple_embed_dim" in tc and _is_strict_int(h):
                if not _is_strict_int(tc["ple_embed_dim"]) or tc["ple_embed_dim"] != h or tc["ple_embed_dim"] != 2048:
                    errors.append(
                        f"invalid_config_interdependency:{tc_prefix}ple_embed_dim({tc['ple_embed_dim']!r})!=hidden_size({h})/2048"
                    )
            if "ple_layer_ids" in tc:
                pids = tc["ple_layer_ids"]
                nl = tc.get("num_hidden_layers")
                if not isinstance(pids, list) or len(pids) > 1 or not all(_is_strict_int(x) for x in pids):
                    errors.append(f"unsupported_config_value:{tc_prefix}ple_layer_ids:expected_list_len_le_1_int,got={pids!r}")
                elif len(pids) == 1 and _is_strict_int(nl) and not (1 <= pids[0] <= nl):
                    errors.append(f"invalid_config_interdependency:{tc_prefix}ple_layer_ids({pids[0]})_out_of_range_1..{nl}")
    return errors


_QWEN4_FUSED_EXPERT_RX = re.compile(
    r"^(?:model\.language_model|model)\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$"
)
_QWEN4_PER_EXPERT_RX = re.compile(
    r"^(?:model\.language_model|model)\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj|gate_up_proj)\."
)
_QWEN4_MTP_FUSED_RX = re.compile(r"^mtp\.layers\.0\.mlp\.experts\.(gate_up_proj|down_proj)$")
_QWEN4_PLE_SHARD_RX = re.compile(
    r"^(model\.language_model|model)\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$"
)


def validate_qwen4_tensors_and_execution(
    tc: dict[str, Any],
    src: str,
    tensors: list[dict[str, Any]],
    quant_method: str,
    matched_family: dict[str, Any] | None,
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Separate name/pairing, shape/dtype, and qwen4.rs execution-support validation."""
    if not matched_family or matched_family.get("id") != "qwen4":
        return [], [], {}

    tensor_errors: list[str] = []
    exec_errors: list[str] = []
    headers_present = src == "safetensors_headers"

    # Family-level quantization support check (`qwen4.rs` supports BF16, FP8-b128, NVFP4-g16 only)
    fam_quants = matched_family.get("supported_quant_methods")
    if isinstance(fam_quants, list) and quant_method not in fam_quants:
        exec_errors.append(f"unsupported_quantization:{quant_method}:qwen4_supports={','.join(fam_quants)}")

    by_name = {t["name"]: t for t in tensors}
    fused_by_layer: dict[int, dict[str, dict[str, Any]]] = {}
    per_expert_layers: set[int] = set()
    mtp_fused: dict[str, dict[str, Any]] = {}
    ple_shards_by_pfx: dict[tuple[str, int], dict[int, dict[str, Any]]] = {}

    for t in tensors:
        name = t["name"]
        m_f = _QWEN4_FUSED_EXPERT_RX.fullmatch(name)
        if m_f:
            layer_idx = int(m_f.group(1))
            op = m_f.group(2)
            fused_by_layer.setdefault(layer_idx, {})[op] = t
            continue
        m_pe = _QWEN4_PER_EXPERT_RX.match(name)
        if m_pe:
            per_expert_layers.add(int(m_pe.group(1)))
            continue
        m_mf = _QWEN4_MTP_FUSED_RX.fullmatch(name)
        if m_mf:
            mtp_fused[m_mf.group(1)] = t
            continue
        m_ple = _QWEN4_PLE_SHARD_RX.fullmatch(name)
        if m_ple:
            ple_shards_by_pfx.setdefault((m_ple.group(1), int(m_ple.group(2))), {})[int(m_ple.group(3))] = t

    num_layers = tc.get("num_hidden_layers")
    num_experts = tc.get("num_experts")
    moe_inter = tc.get("moe_intermediate_size")
    hidden_size = tc.get("hidden_size")

    expected_shapes: dict[str, list[int]] | None = None
    if all(_is_strict_int(x) and x > 0 for x in (num_experts, moe_inter, hidden_size)):
        expected_shapes = {
            "gate_up_proj": [num_experts, 2 * moe_inter, hidden_size],
            "down_proj": [num_experts, hidden_size, moe_inter],
        }

    # Layout conflict: mixing fused 3D BF16 experts with per-expert quantized/split layout
    if fused_by_layer and per_expert_layers:
        tensor_errors.append(
            f"expert_layout_conflict:mixed_fused_and_per_expert:"
            f"fused_layers={len(fused_by_layer)},per_expert_layers={len(per_expert_layers)}"
        )

    fused_info: dict[str, Any] = {
        "present": bool(fused_by_layer),
        "layer_count": len(fused_by_layer),
        "tensor_count": sum(len(v) for v in fused_by_layer.values()),
        "expected_shapes": expected_shapes,
        "names_and_pairing": "not_applicable",
        "shapes_verified": False,
        "dtypes_verified": False,
        "verification_note": None,
        "errors": [],
    }

    if fused_by_layer:
        f_errs: list[str] = []
        if not _is_strict_int(num_layers) or num_layers <= 0 or expected_shapes is None:
            f_errs.append("fused_moe_missing_config_dims:require_num_hidden_layers_num_experts_moe_intermediate_size_hidden_size")
        else:
            for lidx in sorted(fused_by_layer.keys()):
                ops = fused_by_layer[lidx]
                if lidx < 0 or lidx >= num_layers:
                    f_errs.append(f"fused_moe_layer_out_of_range:layer.{lidx}:num_hidden_layers={num_layers}")
                for req_op in ("gate_up_proj", "down_proj"):
                    if req_op not in ops:
                        f_errs.append(f"fused_moe_missing_pair:layer.{lidx}:missing_{req_op}")
            missing_layers = [l for l in range(num_layers) if l not in fused_by_layer]
            if missing_layers:
                sample = ",".join(str(x) for x in missing_layers[:8])
                f_errs.append(f"fused_moe_incomplete_layers:missing_count={len(missing_layers)}:layers={sample}")

            if headers_present:
                fused_info["shapes_verified"] = True
                fused_info["dtypes_verified"] = True
                for lidx in sorted(fused_by_layer.keys()):
                    for op, t in fused_by_layer[lidx].items():
                        if t["dtype"] != "BF16":
                            f_errs.append(f"fused_moe_dtype_mismatch:{t['name']}:expected=BF16,got={t['dtype']}")
                        if t["shape"] != expected_shapes[op]:
                            f_errs.append(
                                f"fused_moe_shape_mismatch:{t['name']}:expected={expected_shapes[op]},got={t['shape']}"
                            )
            else:
                fused_info["verification_note"] = (
                    "index_only: fused MoE shapes and dtypes were not verified without safetensors headers"
                )

        # Also validate mtp.layers.0 fused experts if present
        if mtp_fused:
            for req_op in ("gate_up_proj", "down_proj"):
                if req_op not in mtp_fused:
                    f_errs.append(f"fused_moe_missing_pair:mtp.layers.0:missing_{req_op}")
            if headers_present and expected_shapes is not None:
                for op, t in mtp_fused.items():
                    if t["dtype"] != "BF16":
                        f_errs.append(f"fused_moe_dtype_mismatch:{t['name']}:expected=BF16,got={t['dtype']}")
                    if t["shape"] != expected_shapes[op]:
                        f_errs.append(
                            f"fused_moe_shape_mismatch:{t['name']}:expected={expected_shapes[op]},got={t['shape']}"
                        )

        fused_info["errors"] = f_errs
        fused_info["names_and_pairing"] = "failed" if any(
            e.startswith(("fused_moe_missing_pair", "fused_moe_layer_out_of_range", "fused_moe_incomplete_layers", "fused_moe_missing_config_dims"))
            for e in f_errs
        ) else "passed"
        tensor_errors.extend(f_errs)

    # Execution-support validation for Qwen4 PLE N-gram table (`crates/cocoon-engine/src/qwen4.rs:40, 346-970, 3911`):
    # `qwen4.rs` hardcodes 128 FP8 (F8_E4M3, 128 B/row, PLE_SHARD_ROWS=1_250_028) shards AND unconditionally
    # reads `ngram_embedding.weight_scale` at `qwen4.rs:3911`. Official BF16 checkpoints store 256 B/row BF16
    # PLE shards without `weight_scale`, which `qwen4.rs` does not execute yet.
    ple_checked = False
    ple_shapes_dtypes_verified = False
    for (root_pfx, ple_l), shard_map in sorted(ple_shards_by_pfx.items()):
        ple_checked = True
        if len(shard_map) != 128 or set(shard_map.keys()) != set(range(128)):
            exec_errors.append(
                f"unsupported_execution:qwen4_ple_shard_count:{root_pfx}.layers.{ple_l}:"
                f"expected=128_shards_0..127,got={len(shard_map)}"
            )
        scale_key = f"{root_pfx}.layers.{ple_l}.ple.ple_embedding.ngram_embedding.weight_scale"
        if scale_key not in by_name:
            exec_errors.append(
                f"unsupported_execution:qwen4_ple_bf16_without_fp8_weight_scale:"
                f"missing={scale_key} (qwen4.rs:3911 requires FP8 F8_E4M3 PLE shards and weight_scale; "
                f"BF16 PLE shards are not supported by PleHostTable)"
            )
        if headers_present:
            ple_shapes_dtypes_verified = True
            bad_dtypes = sorted({t["dtype"] for t in shard_map.values() if t["dtype"] != "F8_E4M3"})
            if bad_dtypes:
                exec_errors.append(
                    f"unsupported_execution:qwen4_ple_shard_dtype:expected=F8_E4M3,got={','.join(bad_dtypes)} "
                    f"(qwen4.rs PleHostTable assumes 128 B/row FP8)"
                )
            bad_shapes = [
                f"{t['name']}={t['shape']}"
                for t in shard_map.values()
                if t["shape"] != [1250028, 128]
            ]
            if bad_shapes:
                exec_errors.append(
                    f"unsupported_execution:qwen4_ple_shard_shape:expected=[1250028,128],"
                    f"got={','.join(bad_shapes[:3])}"
                )

    validation = {
        "fused_moe_experts": fused_info,
        "execution_support": {
            "status": "failed" if exec_errors else "passed",
            "ple_checked": ple_checked,
            "ple_shapes_dtypes_verified": ple_shapes_dtypes_verified,
            "errors": list(exec_errors),
        },
    }
    return tensor_errors, exec_errors, validation


def _load_peft_helper() -> Any:
    helper_path = pathlib.Path(__file__).resolve().parent / "peft_pair_check.py"
    spec = importlib.util.spec_from_file_location("peft_pair_check", helper_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load PEFT helper module: {helper_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _resolve_main_gguf(path: pathlib.Path) -> pathlib.Path | None:
    if path.is_file() and path.suffix.lower() == ".gguf":
        return path
    if path.is_dir():
        cands = sorted(
            p for p in path.iterdir()
            if p.is_file()
            and p.suffix.lower() == ".gguf"
            and not any(tag in p.name.lower() for tag in ("dflash", "drafter", "mmproj"))
        )
        if len(cands) == 1:
            return cands[0]
    return None


def _parse_gguf_header_quick(path: pathlib.Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read GGUF v2/v3 metadata + tensor headers without loading multi-GB weights."""
    GGML_NAMES = {
        0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
        8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
        14: "Q6_K", 20: "IQ4_NL", 30: "BF16",
    }
    file_size = path.stat().st_size
    cap = min(file_size, 32 * 1024 * 1024)
    with path.open("rb") as f:
        buf = f.read(cap)
    if len(buf) < 24 or buf[:4] != b"GGUF":
        raise ValueError("invalid GGUF magic")
    off = 4
    ver = struct.unpack_from("<I", buf, off)[0]
    off += 4
    if ver not in (2, 3):
        raise ValueError(f"unsupported GGUF version {ver}")
    n_tensors, n_kv = struct.unpack_from("<QQ", buf, off)
    off += 16

    def rstr() -> str:
        nonlocal off
        ln = struct.unpack_from("<Q", buf, off)[0]
        off += 8
        s = buf[off:off + ln].decode("utf-8", "replace")
        off += ln
        return s

    def rval(vt: int, keep_arr: bool = True) -> Any:
        nonlocal off
        if vt in (0, 1, 7):
            v = buf[off]
            off += 1
            return bool(v) if vt == 7 else v
        if vt in (2, 3):
            v = struct.unpack_from("<H", buf, off)[0]
            off += 2
            return v
        if vt == 4:
            v = struct.unpack_from("<I", buf, off)[0]
            off += 4
            return v
        if vt == 5:
            v = struct.unpack_from("<i", buf, off)[0]
            off += 4
            return v
        if vt == 6:
            v = struct.unpack_from("<f", buf, off)[0]
            off += 4
            return v
        if vt == 8:
            return rstr()
        if vt == 10:
            v = struct.unpack_from("<Q", buf, off)[0]
            off += 8
            return v
        if vt == 11:
            v = struct.unpack_from("<q", buf, off)[0]
            off += 8
            return v
        if vt == 12:
            v = struct.unpack_from("<d", buf, off)[0]
            off += 8
            return v
        if vt == 9:
            et, cnt = struct.unpack_from("<IQ", buf, off)
            off += 12
            if not keep_arr or cnt > 64:
                for _ in range(cnt):
                    rval(et, False)
                return f"<array len={cnt}>"
            return [rval(et, False) for _ in range(cnt)]
        raise ValueError(f"unknown GGUF value type {vt}")

    meta: dict[str, Any] = {}
    for _ in range(n_kv):
        k = rstr()
        vt = struct.unpack_from("<I", buf, off)[0]
        off += 4
        meta[k] = rval(vt, True)

    tensors: list[dict[str, Any]] = []
    for _ in range(n_tensors):
        name = rstr()
        nd = struct.unpack_from("<I", buf, off)[0]
        off += 4
        dims = [struct.unpack_from("<Q", buf, off + j * 8)[0] for j in range(nd)]
        off += nd * 8
        ty_id, toff = struct.unpack_from("<IQ", buf, off)
        off += 12
        tensors.append({
            "name": name,
            "shape": dims,
            "dtype": GGML_NAMES.get(ty_id, f"GGML_{ty_id}"),
            "ggml_type_id": ty_id,
            "offset": toff,
        })
    return meta, tensors


def _inspect_gguf_model(
    gguf_path: pathlib.Path, reg: dict[str, Any], max_seq: int
) -> tuple[int, dict[str, Any]]:
    try:
        meta, tensors = _parse_gguf_header_quick(gguf_path)
    except Exception as exc:
        return 2, {
            "schema": "cocoon-factory-inspect/1",
            "model_dir": str(gguf_path),
            "status": "rejected",
            "level": "L3",
            "family": None,
            "engine_variant": None,
            "template_family": None,
            "missing": [f"unreadable GGUF header: {exc}"],
            "unknown_compute_fields": [],
            "tensor_map": {"total_count": 0, "used_count": 0, "skipped_count": 0, "unmapped_count": 0, "source": "gguf", "tensors": []},
            "license": "unknown",
            "revision": "local-unpinned",
            "memory_estimate_per_gpu_gb": {},
        }
    arch = str(meta.get("general.architecture", "unknown"))
    if not arch.startswith("qwen4"):
        return 2, {
            "schema": "cocoon-factory-inspect/1",
            "model_dir": str(gguf_path),
            "status": "rejected",
            "level": "L3",
            "family": None,
            "engine_variant": None,
            "template_family": None,
            "model_type": f"gguf:{arch}",
            "missing": [f"unsupported GGUF general.architecture='{arch}' (native L0 GGUF supports qwen4exp / qwen4*)"],
            "unknown_compute_fields": [],
            "tensor_map": {"total_count": len(tensors), "used_count": 0, "skipped_count": 0, "unmapped_count": len(tensors), "source": "gguf", "tensors": []},
            "license": str(meta.get("general.license", "unknown")),
            "revision": "local-unpinned",
            "memory_estimate_per_gpu_gb": {},
        }

    supported_gpu = {0, 1, 8, 12, 13, 14, 30}
    supported_ple = {8, 20}
    bad_quants = []
    dtypes_seen: set[str] = set()
    for t in tensors:
        dtypes_seen.add(t["dtype"])
        tid = t["ggml_type_id"]
        if t["name"] == "per_layer_token_embd.weight":
            if tid not in supported_ple:
                bad_quants.append(f"{t['name']}:{t['dtype']}")
        elif tid not in supported_gpu:
            bad_quants.append(f"{t['name']}:{t['dtype']}")

    fam = next(f for f in reg["families"] if f["id"] == "qwen4")
    if bad_quants:
        return 2, {
            "schema": "cocoon-factory-inspect/1",
            "model_dir": str(gguf_path),
            "status": "rejected",
            "level": "L3",
            "family": "qwen4",
            "display_name": fam["display_name"],
            "engine_variant": fam["engine_variant"],
            "template_family": fam["template_family"],
            "model_type": f"gguf:{arch}",
            "missing": [f"unsupported GGUF tensor quant(s): {', '.join(bad_quants[:8])}"],
            "unknown_compute_fields": [],
            "tensor_map": {"total_count": len(tensors), "used_count": len(tensors) - len(bad_quants), "skipped_count": 0, "unmapped_count": len(bad_quants), "source": "gguf", "tensors": []},
            "license": str(meta.get("general.license", "unknown")),
            "revision": "local-unpinned",
            "memory_estimate_per_gpu_gb": {},
        }

    tmap = {
        "total_count": len(tensors),
        "used_count": len(tensors),
        "skipped_count": 0,
        "unmapped_count": 0,
        "source": "gguf",
        "tensors": [{**t, "status": "used", "role": "qwen4_gguf", "reason": None} for t in tensors],
    }
    file_gb = round(gguf_path.stat().st_size / (1024 ** 3), 2)
    return 0, {
        "schema": "cocoon-factory-inspect/1",
        "model_dir": str(gguf_path),
        "status": "ok",
        "level": "L0",
        "family": "qwen4",
        "display_name": fam["display_name"],
        "engine_variant": fam["engine_variant"],
        "template_family": fam["template_family"],
        "model_type": f"gguf:{arch}",
        "architectures": [f"GGUF:{arch}"],
        "quantization": {"method": "gguf", "dtypes": sorted(dtypes_seen)},
        "missing": [],
        "unknown_compute_fields": [],
        "tensor_map": tmap,
        "tokenizer": {
            "source": "gguf_embedded",
            "model": str(meta.get("tokenizer.ggml.model", "gpt2")),
            "pre": str(meta.get("tokenizer.ggml.pre", "qwen35")),
            "template_family": "Qwen4",
        },
        "license": str(meta.get("general.license", "apache-2.0")),
        "revision": "local-unpinned",
        "memory_estimate_per_gpu_gb": {"file_gb": file_gb, "max_seq": max_seq},
    }


def inspect_model(model_dir: str, max_seq: int = 8192) -> tuple[int, dict[str, Any]]:
    reg = load_registry()
    model_path = pathlib.Path(model_dir)
    if not model_path.exists():
        return 2, {
            "schema": "cocoon-factory-inspect/1",
            "model_dir": str(model_path),
            "status": "rejected",
            "level": "L3",
            "family": None,
            "engine_variant": None,
            "template_family": None,
            "missing": [f"model path does not exist: {model_path}"],
            "unknown_compute_fields": [],
            "tensor_map": {"total_count": 0, "used_count": 0, "skipped_count": 0, "unmapped_count": 0, "source": "none", "tensors": []},
            "license": "unknown",
            "revision": "local-unpinned",
            "memory_estimate_per_gpu_gb": {},
        }

    matched_family, cfg_path, _cfg_txt, root = match_family_from_registry(reg, model_path)

    # Native GGUF file (or dir with single main .gguf and no config.json)
    gguf_file = _resolve_main_gguf(model_path) if root is None else None
    if gguf_file is not None:
        return _inspect_gguf_model(gguf_file, reg, max_seq)

    # Non-directory .ccn archive -> L0 OLMoE
    if matched_family and matched_family["id"] == "olmoe_ccn":
        src, tensors = collect_tensors(model_path, model_path.parent)
        tmap = {
            "total_count": len(tensors),
            "used_count": len(tensors),
            "skipped_count": 0,
            "unmapped_count": 0,
            "source": src,
            "tensors": [
                {**t, "status": "used", "role": "ccn_archive", "reason": None}
                for t in tensors
            ],
        }
        return 0, {
            "schema": "cocoon-factory-inspect/1",
            "model_dir": str(model_path),
            "status": "ok",
            "level": "L0",
            "family": "olmoe_ccn",
            "display_name": matched_family["display_name"],
            "engine_variant": matched_family["engine_variant"],
            "template_family": matched_family["template_family"],
            "model_type": "olmoe_ccn",
            "architectures": ["OlmoeForCausalLM"],
            "quantization": {"method": "stratum_ab", "dtypes": ["CCN"]},
            "missing": [],
            "unknown_compute_fields": [],
            "tensor_map": tmap,
            "tokenizer": inspect_tokenizer(model_path, matched_family),
            "license": extract_license(model_path, None),
            "revision": extract_revision(model_path, None),
            "memory_estimate_per_gpu_gb": estimate_memory_per_gpu(None, tensors, "bf16", max_seq),
        }

    if root is None:
        peft_info = _load_peft_helper().inspect_standalone_peft_adapter(model_path)
        if peft_info is not None:
            return 2, {
                "schema": "cocoon-factory-inspect/1",
                "model_dir": str(model_path),
                "artifact_kind": peft_info["artifact_kind"],
                "status": "rejected",
                "level": "L3",
                "family": None,
                "engine_variant": None,
                "template_family": None,
                "missing": peft_info["missing"],
                "unknown_compute_fields": [],
                "peft_adapter": peft_info["peft_adapter"],
                "tensor_map": {"total_count": 0, "used_count": 0, "skipped_count": 0, "unmapped_count": 0, "source": "none", "tensors": []},
                "tokenizer": inspect_tokenizer(model_path, None),
                "license": extract_license(model_path, None),
                "revision": extract_revision(model_path, None),
                "memory_estimate_per_gpu_gb": {},
            }
        return 2, {
            "schema": "cocoon-factory-inspect/1",
            "model_dir": str(model_path),
            "status": "rejected",
            "level": "L3",
            "family": None,
            "engine_variant": None,
            "template_family": None,
            "missing": ["missing or unreadable config.json"],
            "unknown_compute_fields": [],
            "tensor_map": {"total_count": 0, "used_count": 0, "skipped_count": 0, "unmapped_count": 0, "source": "none", "tensors": []},
            "tokenizer": inspect_tokenizer(model_path, None),
            "license": extract_license(model_path, None),
            "revision": extract_revision(model_path, None),
            "memory_estimate_per_gpu_gb": {},
        }

    cfg_dir = cfg_path.parent if cfg_path else model_path
    src, tensors = collect_tensors(model_path, cfg_dir)
    is_params_json = cfg_path is not None and cfg_path.name == "params.json"
    tc = (
        normalize_mistral_params_json(root)
        if is_params_json
        else (
            root.get("text_config")
            if isinstance(root.get("text_config"), dict)
            else (root.get("llm_config") if isinstance(root.get("llm_config"), dict) else root)
        )
    )
    model_type = str(tc.get("model_type") or root.get("model_type") or "unknown")
    architectures = [str(a) for a in (root.get("architectures") or [])]

    quant_method, dtypes = detect_quantization(root, tensors)
    supported_blocks = reg["supported_blocks"]
    unknown_fields = find_unknown_compute_fields(root, reg, matched_family)
    config_constraint_errors = validate_family_config_constraints(root, tc, matched_family)

    tensor_rules = matched_family["tensor_rules"] if matched_family else reg["generic_tensor_rules"]
    tmap = map_tensors(tensors, tensor_rules)
    tmap["source"] = src

    tensor_validation_errors, exec_support_errors, family_validation = validate_qwen4_tensors_and_execution(
        tc, src, tensors, quant_method, matched_family
    )

    missing: list[str] = []
    missing_blocks: list[str] = []
    missing_kernels: list[str] = []

    # Check quantization support (global + family-specific)
    if quant_method not in supported_blocks["quant_methods"]:
        if not any(e.startswith("unsupported_quantization:") for e in exec_support_errors):
            missing_kernels.append(f"unsupported_quantization:{quant_method}")

    # Check activation support (when specified)
    act = tc.get("hidden_act") or tc.get("mlp_hidden_act")
    if isinstance(act, str) and act.lower() not in supported_blocks["activations"]:
        missing_blocks.append(f"unsupported_activation:{act}")

    # Check layer_types mixers (when specified)
    l1_caps = supported_blocks.get("block_engine_l1") or {}
    allowed_mixers = (
        supported_blocks["mixers"]
        if matched_family is not None
        else l1_caps.get("mixers", supported_blocks["mixers"])
    )
    lt = tc.get("layer_types")
    if isinstance(lt, list):
        for m in sorted({str(x).lower() for x in lt}):
            if m not in allowed_mixers:
                missing_blocks.append(f"unsupported_mixer:{m}")

    # Fail-closed L1 GPU Routed MoE + B2 Latent MLA + Decoupled DSA gate:
    # verify BlockEngine B1 & B2 Lean-4-proved kernel bounds.
    if matched_family is None:
        num_experts = int(
            tc.get("num_experts")
            or tc.get("num_local_experts")
            or tc.get("n_routed_experts")
            or 0
        )
        top_k = int(
            tc.get("num_experts_per_tok")
            or tc.get("num_experts_per_token")
            or tc.get("top_k_experts")
            or (2 if num_experts > 0 else 0)
        )
        has_moe_tensors = any(
            ".mlp.experts." in t["name"]
            or ".block_sparse_moe.experts." in t["name"]
            or ".mixer.experts." in t["name"]
            or ".experts.gate_up_proj" in t["name"]
            or ".experts.0." in t["name"]
            or t["name"].endswith(".mlp.gate.weight")
            or t["name"].endswith(".block_sparse_moe.gate.weight")
            or t["name"].endswith(".mixer.gate.weight")
            or t["name"].endswith(".router.proj.weight")
            or t["name"].endswith(".gate.weight")
            or t["name"].endswith(".feed_forward.gate_kernel")
            for t in tensors
        )
        is_nemotron_h = (
            model_type.lower() in ("nemotron_h", "nemotron_h_omni")
            or isinstance(tc.get("layers_block_type"), list)
            or bool(tc.get("hybrid_override_pattern"))
        )
        is_ergo = model_type.lower() == "ergo"
        if not l1_caps.get("routed_moe_gpu", False):
            if num_experts > 0 or has_moe_tensors:
                missing_blocks.append("unimplemented_block_engine_gpu:routed_moe")
        elif num_experts > 0:
            sf_default = "sigmoid" if (is_nemotron_h or is_ergo) else "softmax"
            sf = str(
                tc.get("scoring_func")
                or tc.get("moe_router_activation_func")
                or tc.get("moe_routing_method")
                or sf_default
            ).lower()
            if sf == "sigmoid_topk":
                sf = "sigmoid"
            n_group_chk = int(tc.get("n_group") or tc.get("num_expert_group") or 1)
            max_tk = int(l1_caps.get("max_nemotron_top_k") or 32) if (is_nemotron_h and sf == "sigmoid" and n_group_chk <= 1) else 16
            if num_experts > 1024 or top_k <= 0 or top_k > max_tk or top_k > num_experts:
                missing_blocks.append(f"unsupported_moe_shape:E={num_experts},K={top_k}")
            if sf not in ("softmax", "sigmoid"):
                missing_blocks.append(f"unsupported_moe_scoring_func:{sf}")
            elif sf == "sigmoid":
                if not l1_caps.get("grouped_sigmoid_moe_gpu", False):
                    missing_blocks.append("unimplemented_block_engine_gpu:grouped_sigmoid_moe")
                else:
                    n_group = int(tc.get("n_group") or tc.get("num_expert_group") or 1)
                    topk_group = int(tc.get("topk_group") or n_group)
                    if (
                        n_group <= 0
                        or n_group > 32
                        or num_experts % n_group != 0
                        or topk_group <= 0
                        or topk_group > n_group
                        or top_k > topk_group * (num_experts // n_group)
                    ):
                        missing_blocks.append(
                            f"unsupported_grouped_moe_shape:E={num_experts},K={top_k},G={n_group},KG={topk_group}"
                        )

        # B2 Standard Latent MLA + Decoupled DSA bounds
        r_kv = int(tc.get("kv_lora_rank") or 0)
        q_rank = int(tc.get("q_lora_rank") or 0)
        d_nope = int(tc.get("qk_nope_head_dim") or 0)
        d_rope = int(tc.get("qk_rope_head_dim") or 0)
        d_v = int(tc.get("v_head_dim") or 0)
        mt_lc = model_type.lower()
        loop_p = int(tc.get("loop_prelude_layers") or 0)
        loop_l = int(tc.get("loop_layers") or 0)
        loop_k = int(tc.get("loop_cycles") or 1)
        loop_c = int(tc.get("loop_coda_layers") or 0)
        loop_swa = int(tc.get("loop_swa_window") or 0)
        is_glm_loop = mt_lc in ("glm_loop", "glm_loop_text") or loop_k >= 2
        expects_mla = (
            r_kv > 0
            or q_rank > 0
            or d_nope > 0
            or d_rope > 0
            or mt_lc in ("deepseek_v2", "deepseek_v3", "kimi_k2", "kimi_k3", "glm_moe_dsa", "glm4_moe_dsa", "glm_loop", "glm_loop_text")
        )
        if is_glm_loop:
            if not l1_caps.get("glm_loop_transformer_gpu", False):
                missing_blocks.append("unimplemented_block_engine_gpu:glm_loop_transformer")
            else:
                n_phys = int(tc.get("num_hidden_layers") or 0)
                if loop_l <= 0 or loop_k < 2 or (n_phys > 0 and loop_p + loop_l + loop_c != n_phys) or loop_swa <= 0:
                    missing_blocks.append(
                        f"invalid_glm_loop_layout:P={loop_p},L={loop_l},K={loop_k},C={loop_c},phys={n_phys},swa={loop_swa}"
                    )
                idx_types = tc.get("indexer_types")
                if isinstance(idx_types, list):
                    if n_phys > 0 and len(idx_types) != n_phys:
                        missing_blocks.append(f"invalid_indexer_types_len:len={len(idx_types)},phys={n_phys}")
                    bad_it = sorted({str(x).lower() for x in idx_types if str(x).lower() not in ("full", "shared")})
                    if bad_it:
                        missing_blocks.append(f"unsupported_indexer_types:{','.join(bad_it)}")
                    elif idx_types and str(idx_types[0]).lower() != "full":
                        missing_blocks.append("invalid_indexer_types:layer0_must_be_full")
                mlt = tc.get("mlp_layer_types")
                if isinstance(mlt, list):
                    bad_mlt = sorted({str(x).lower() for x in mlt if str(x).lower() not in ("dense", "sparse", "moe")})
                    if bad_mlt:
                        missing_blocks.append(f"unsupported_mlp_layer_types:{','.join(bad_mlt)}")
        if expects_mla:
            if not l1_caps.get("latent_mla_gpu", False):
                missing_blocks.append("unimplemented_block_engine_gpu:latent_mla")
            elif r_kv <= 0 or d_nope <= 0 or d_rope <= 0 or d_v <= 0:
                missing_kernels.append(
                    f"missing_mla_dimensions:r_kv={r_kv},d_nope={d_nope},d_rope={d_rope},d_v={d_v}"
                )
            elif r_kv > 1024 or d_rope > 256 or (d_rope % 2) != 0:
                missing_blocks.append(
                    f"unsupported_mla_shape:r_kv={r_kv},d_rope={d_rope}"
                )

        dsa_cfg = tc.get("dsa_config") if isinstance(tc.get("dsa_config"), dict) else {}
        idx_h = int(tc.get("index_n_heads") or tc.get("indexer_n_heads") or dsa_cfg.get("index_num_heads") or dsa_cfg.get("index_n_heads") or 0)
        idx_d = int(tc.get("index_head_dim") or tc.get("indexer_head_dim") or dsa_cfg.get("index_head_dim") or 0)
        idx_k = int(tc.get("index_topk") or dsa_cfg.get("index_topk") or 0)
        idx_rope_dim = int(dsa_cfg.get("index_rope_dim")) if "index_rope_dim" in dsa_cfg and dsa_cfg.get("index_rope_dim") is not None else (0 if bool(tc.get("mla_use_nope")) else d_rope)
        if idx_h > 0 or idx_d > 0 or idx_k > 0:
            if r_kv > 0:
                if not l1_caps.get("decoupled_dsa_gpu", False):
                    missing_blocks.append("unimplemented_block_engine_gpu:decoupled_dsa")
                elif idx_h <= 0 or idx_d <= 0 or idx_k <= 0:
                    missing_kernels.append(
                        f"missing_dsa_dimensions:r_kv={r_kv},H_I={idx_h},d_idx={idx_d},K={idx_k}"
                    )
                elif idx_d > 256 or idx_rope_dim > idx_d or idx_k > 2048:
                    missing_blocks.append(
                        f"unsupported_dsa_shape:H_I={idx_h},d_idx={idx_d},d_rope={idx_rope_dim},K={idx_k}"
                    )
            else:
                if not l1_caps.get("sparse_indexed_gqa_gpu", False):
                    missing_blocks.append("unimplemented_block_engine_gpu:sparse_indexed_gqa")
                elif idx_h <= 0 or idx_d <= 0 or idx_k <= 0:
                    missing_kernels.append(
                        f"missing_sparse_gqa_dimensions:H_I={idx_h},d_idx={idx_d},K={idx_k}"
                    )
                elif idx_d > 256 or (idx_d % 2) != 0 or idx_k > 2048:
                    missing_blocks.append(
                        f"unsupported_sparse_gqa_shape:H_I={idx_h},d_idx={idx_d},K={idx_k}"
                    )

        # B4 Mistral 5 NemoChonk & B6a NVIDIA Nemotron 3 / 3.5 bounds
        hpat = str(tc.get("hybrid_layer_pattern") or tc.get("hybrid_override_pattern") or "").strip()
        lbt = tc.get("layers_block_type")
        n_layers_i = int(tc.get("num_hidden_layers") or 0)
        if isinstance(lbt, list):
            if n_layers_i > 0 and len(lbt) != n_layers_i:
                missing_blocks.append(f"invalid_layers_block_type_len:len={len(lbt)},layers={n_layers_i}")
            bad_lbt = sorted({str(x).lower() for x in lbt if str(x).lower() not in ("mamba", "attention", "moe", "mlp")})
            if bad_lbt:
                missing_blocks.append(f"unsupported_layers_block_type:{','.join(bad_lbt)}")
        if hpat:
            if n_layers_i > 0 and len(hpat) != n_layers_i:
                missing_blocks.append(f"invalid_hybrid_layer_pattern_len:len={len(hpat)},layers={n_layers_i}")
            bad_syms = sorted({ch for ch in hpat if ch not in ("M", "*", "E", "-")})
            if bad_syms:
                missing_blocks.append(f"unsupported_hybrid_layer_pattern_symbols:{''.join(bad_syms)}")
        has_mamba2 = (
            (isinstance(lbt, list) and any(str(x).lower() == "mamba" for x in lbt))
            or (is_nemotron_h and ("M" in hpat))
            or (int(tc.get("mamba_num_heads") or 0) > 0 and int(tc.get("num_householder") or 0) == 0)
        )
        if has_mamba2:
            if not l1_caps.get("mamba2_gpu", False):
                missing_blocks.append("unimplemented_block_engine_gpu:mamba2")
            else:
                m_h = int(tc.get("mamba_num_heads") or 0)
                m_d = int(tc.get("mamba_head_dim") or 64)
                m_n = int(tc.get("ssm_state_size") or 128)
                m_g = int(tc.get("n_groups") or 8)
                m_k = int(tc.get("conv_kernel") or 4)
                if m_h <= 0 or m_d <= 0 or m_n <= 0 or m_n > 128 or m_g <= 0 or (m_h % m_g) != 0 or m_k != 4:
                    missing_blocks.append(
                        f"unsupported_mamba2_shape:H={m_h},D={m_d},N={m_n},G={m_g},K={m_k}"
                    )
        has_gdp = (
            (not has_mamba2 and ("M" in hpat))
            or int(tc.get("num_householder") or 0) > 0
            or (isinstance(lt, list) and any(str(x).lower() in ("gated_delta_product", "delta_product", "gdp") for x in lt))
        )
        if has_gdp:
            if not l1_caps.get("gated_delta_product_gpu", False):
                missing_blocks.append("unimplemented_block_engine_gpu:gated_delta_product")
            else:
                h_steps = int(tc.get("num_householder") or 3)
                max_h = int(l1_caps.get("max_householder") or 4)
                gdp_dk = int(tc.get("linear_key_head_dim") or 128)
                gdp_dv = int(tc.get("linear_value_head_dim") or gdp_dk)
                gdp_conv = int(tc.get("linear_conv_kernel_dim") or 4)
                if h_steps <= 0 or h_steps > max_h:
                    missing_blocks.append(f"unsupported_gdp_householder:H={h_steps},max={max_h}")
                if gdp_dk <= 0 or gdp_dk > 128 or gdp_dv <= 0 or gdp_dv > 128 or gdp_conv != 4:
                    missing_blocks.append(f"unsupported_gdp_shape:dk={gdp_dk},dv={gdp_dv},conv={gdp_conv}")
        n_res = int(tc.get("num_residuals") or tc.get("wide_residual_streams") or 1)
        max_res = int(l1_caps.get("max_residuals") or 8)
        if n_res > 1:
            if not l1_caps.get("wide_residual_gpu", False):
                missing_blocks.append("unimplemented_block_engine_gpu:wide_residual")
            elif n_res > max_res:
                missing_blocks.append(f"unsupported_wide_residual:W={n_res},max={max_res}")
        if quant_method in ("mxfp4", "mxfp8"):
            h_sz = int(tc.get("hidden_size") or 0)
            m_inter = int(tc.get("moe_intermediate_size") or 0)
            m_lat = int(tc.get("moe_latent_size") or 0)
            if (
                (h_sz > 0 and (h_sz % 32) != 0)
                or (num_experts > 0 and m_inter > 0 and (m_inter % 32) != 0)
                or (m_lat > 0 and (m_lat % 32) != 0)
            ):
                missing_blocks.append(f"unsupported_mxfp_alignment:H={h_sz},moe_I={m_inter},moe_L={m_lat}")
        # Fail-closed on unsupported non-null / enabled Mistral 5 experimental toggles
        for null_only_k in ("ragged_attention", "softmax_tanh_gating", "llama_4_scaling", "yarn", "kv_sharing"):
            if root.get(null_only_k) is not None:
                missing_blocks.append(f"unsupported_params_feature:{null_only_k}")
        for false_only_k in ("ssmax_scaling", "lerope"):
            if root.get(false_only_k) is True:
                missing_blocks.append(f"unsupported_params_feature:{false_only_k}")

        # B3 Gemma-4 head_dim <= 512, KV-sharing, parallel MoE, and PLE bounds
        max_hd_cap = int(l1_caps.get("max_head_dim") or 256)
        local_hd = int(tc.get("head_dim") or 0)
        global_hd = int(tc.get("global_head_dim") or local_hd)
        max_hd = max(local_hd, global_hd)
        if max_hd > max_hd_cap or (max_hd > 0 and (max_hd % 2) != 0):
            missing_blocks.append(f"unsupported_head_dim:max_hd={max_hd},cap={max_hd_cap}")
        n_kv_shared = int(tc.get("num_kv_shared_layers") or 0)
        if n_kv_shared > 0:
            if not l1_caps.get("kv_sharing_gpu", False):
                missing_blocks.append("unimplemented_block_engine_gpu:kv_sharing")
            elif n_layers_i > 0 and n_kv_shared >= n_layers_i:
                missing_blocks.append(f"invalid_kv_sharing:shared={n_kv_shared},layers={n_layers_i}")
        ple_dim = int(tc.get("hidden_size_per_layer_input") or 0)
        if ple_dim > 0:
            if not l1_caps.get("gemma4_ple_gpu", False):
                missing_blocks.append("unimplemented_block_engine_gpu:gemma4_ple")
            elif ple_dim > 1024:
                missing_blocks.append(f"unsupported_ple_dim:d_ple={ple_dim}")
        if bool(tc.get("enable_moe_block")) and not l1_caps.get("gemma4_parallel_moe_gpu", False):
            missing_blocks.append("unimplemented_block_engine_gpu:gemma4_parallel_moe")

        # B5 Kimi Delta Attention (KDA) & MiniMax Lightning Attention + fail-closed K3/M3 gates
        lin_cfg = tc.get("linear_attn_config")
        has_kda = (
            (isinstance(lin_cfg, dict) and bool(lin_cfg.get("kda_layers")))
            or (isinstance(lt, list) and any(str(x).lower() in ("kimi_delta_attention", "kda") for x in lt))
        )
        if has_kda:
            if not l1_caps.get("kimi_delta_attention_gpu", False):
                missing_blocks.append("unimplemented_block_engine_gpu:kimi_delta_attention")
            else:
                kda_h = int((lin_cfg or {}).get("num_heads") or tc.get("linear_num_value_heads") or 0)
                kda_d = int((lin_cfg or {}).get("head_dim") or tc.get("linear_key_head_dim") or 0)
                kda_c = int((lin_cfg or {}).get("short_conv_kernel_size") or tc.get("linear_conv_kernel_dim") or 4)
                if kda_h <= 0 or kda_d <= 0 or kda_d > 128 or kda_c != 4:
                    missing_blocks.append(f"unsupported_kda_shape:H={kda_h},D={kda_d},conv={kda_c}")
                if isinstance(lin_cfg, dict) and bool(lin_cfg.get("use_full_rank_gate")):
                    if not l1_caps.get("kda_full_rank_gate_gpu", False):
                        missing_blocks.append("unimplemented_block_engine_gpu:kda_full_rank_gate")
        ar_bs = tc.get("attn_res_block_size")
        if ar_bs is not None:
            if not l1_caps.get("attn_res_gpu", False):
                missing_blocks.append("unimplemented_block_engine_gpu:attn_res")
            else:
                ar_bs_i = int(ar_bs)
                if ar_bs_i <= 0 or (n_layers_i > 0 and ((n_layers_i + ar_bs_i - 1) // ar_bs_i) > 31):
                    missing_blocks.append(f"unsupported_attn_res_shape:B={ar_bs_i},L={n_layers_i}")
        if bool(tc.get("mla_use_output_gate")) and not l1_caps.get("mla_output_gate_gpu", False):
            missing_blocks.append("unimplemented_block_engine_gpu:mla_output_gate")

        atl = tc.get("attn_type_list")
        if isinstance(atl, list):
            if n_layers_i > 0 and len(atl) != n_layers_i:
                missing_blocks.append(f"invalid_attn_type_list_len:len={len(atl)},layers={n_layers_i}")
            bad_atl = sorted({str(x) for x in atl if x not in (0, 1)})
            if bad_atl:
                missing_blocks.append(f"unsupported_attn_type_list_values:{','.join(bad_atl)}")
            if 0 in atl:
                if not l1_caps.get("lightning_attention_gpu", False):
                    missing_blocks.append("unimplemented_block_engine_gpu:lightning_attention")
                else:
                    ltn_h = int(tc.get("num_attention_heads") or 0)
                    ltn_d = int(tc.get("head_dim") or 0)
                    if ltn_h <= 0 or ltn_d <= 0 or ltn_d > 128:
                        missing_blocks.append(f"unsupported_lightning_shape:H={ltn_h},D={ltn_d}")
        if int(tc.get("shared_intermediate_size") or 0) > 0 and tc.get("shared_moe_mode") is not None:
            missing_blocks.append("unimplemented_block_engine_gpu:minimax_shared_moe_coefficient_blend")
        sac = tc.get("sparse_attention_config")
        if isinstance(sac, dict) and bool(sac.get("use_sparse_attention")):
            missing_blocks.append("unimplemented_block_engine_gpu:minimax_m3_sparse_attention")

    # Check rope_scaling / rope_parameters type (when specified)
    # Registered L0 families use bespoke RoPE implementations; unregistered L1 BlockEngine
    # currently supports ONLY default RoPE and fails closed on linear/yarn/mrope/proportional/llama3.
    allowed_rope_types = (
        supported_blocks["rope_types"]
        if matched_family is not None
        else l1_caps.get("rope_types", ["default"])
    )
    is_glm_loop_rope_ok = (
        matched_family is None
        and (
            model_type.lower() in ("glm_loop", "glm_loop_text")
            or int(tc.get("loop_cycles") or 1) >= 2
        )
        and int(tc.get("kv_lora_rank") or 0) > 0
    )
    for rk in ("rope_scaling", "rope_parameters"):
        rv = tc.get(rk)
        if isinstance(rv, dict):
            sub_dicts = [rv]
            for sk in ("sliding_attention", "full_attention"):
                if isinstance(rv.get(sk), dict):
                    sub_dicts.append(rv[sk])
            for sd in sub_dicts:
                rt = sd.get("rope_type") or sd.get("type")
                msec = sd.get("mrope_section")
                glm_1d_mrope = (
                    is_glm_loop_rope_ok
                    and isinstance(msec, list)
                    and all(isinstance(x, int) and x > 0 for x in msec)
                    and 2 * sum(msec) == int(tc.get("qk_rope_head_dim") or 0)
                    and (not isinstance(rt, str) or rt.lower() != "mrope")
                )
                if isinstance(rt, str):
                    if rt.lower() not in allowed_rope_types:
                        missing_blocks.append(f"unsupported_rope_type:{rt}")
                elif matched_family is None:
                    if (msec is not None or sd.get("mrope_interleaved")) and not glm_1d_mrope:
                        missing_blocks.append("unsupported_rope_type:mrope")
                    elif isinstance(sd.get("factor"), (int, float)) and abs(float(sd["factor"]) - 1.0) > 1e-6:
                        missing_blocks.append(f"unsupported_rope_type:scaled_factor_{sd['factor']}")

    # Fail-closed on unknown compute-affecting config fields & family config/tensor/execution constraints
    for uf in unknown_fields:
        missing.append(f"unknown_compute_field:{uf}")
    missing.extend(config_constraint_errors)

    if tmap["unmapped_count"] > 0:
        sample = [t["name"] for t in tmap["tensors"] if t["status"] == "unmapped"][:5]
        missing.append(f"unmapped_tensors({tmap['unmapped_count']}):{','.join(sample)}")
    missing.extend(tensor_validation_errors)
    missing.extend(exec_support_errors)

    missing.extend(missing_blocks)
    missing.extend(missing_kernels)

    hard_reject = bool(
        unknown_fields
        or config_constraint_errors
        or tensor_validation_errors
        or exec_support_errors
        or missing_kernels
    )

    # Classification (fail-closed: Factory never guesses)
    if hard_reject:
        level = "L3"
        status = "rejected"
        rc = 2
    elif matched_family is not None:
        if tmap["unmapped_count"] == 0 and not missing_blocks:
            level = "L0"
            status = "ok"
            rc = 0
        elif len(missing_blocks) == 1 and tmap["unmapped_count"] == 0:
            level = "L2"
            status = "ok"
            rc = 0
        else:
            level = "L3"
            status = "rejected"
            rc = 2
    else:
        # Unregistered architecture: check if composable strictly from existing blocks (L1) or 1 missing block (L2)
        eff_n_layers = tc.get("num_hidden_layers")
        if not (isinstance(eff_n_layers, int) and eff_n_layers > 0):
            lbt_core = tc.get("layers_block_type")
            if isinstance(lbt_core, list) and len(lbt_core) > 0:
                eff_n_layers = len(lbt_core)
        has_core_dims = (
            isinstance(tc.get("hidden_size"), int) and tc.get("hidden_size") > 0
            and isinstance(eff_n_layers, int) and eff_n_layers > 0
            and isinstance(tc.get("vocab_size"), int) and tc.get("vocab_size") > 0
        )
        has_attn_dims = isinstance(tc.get("num_attention_heads"), int) and tc.get("num_attention_heads") > 0
        if not (has_core_dims and has_attn_dims):
            missing.append("missing_core_transformer_dimensions")
            level = "L3"
            status = "rejected"
            rc = 2
        elif tmap["unmapped_count"] > 0:
            level = "L3"
            status = "rejected"
            rc = 2
        elif len(missing_blocks) == 0:
            level = "L1"
            status = "ok"
            rc = 0
        elif len(missing_blocks) == 1:
            level = "L2"
            status = "ok"
            rc = 0
        else:
            level = "L3"
            status = "rejected"
            rc = 2

    validation_report: dict[str, Any] = {
        "config_semantics": {
            "status": "failed" if (unknown_fields or config_constraint_errors) else "passed",
            "unknown_compute_fields": unknown_fields,
            "errors": config_constraint_errors,
        },
        "tensor_names": {
            "status": "failed" if tmap["unmapped_count"] > 0 else "passed",
            "source": src,
            "used_count": tmap["used_count"],
            "skipped_count": tmap["skipped_count"],
            "unmapped_count": tmap["unmapped_count"],
        },
    }
    if family_validation:
        validation_report.update(family_validation)

    report = {
        "schema": "cocoon-factory-inspect/1",
        "model_dir": str(model_path),
        "status": status,
        "level": level,
        "family": matched_family["id"] if matched_family else None,
        "display_name": matched_family["display_name"] if matched_family else None,
        "engine_variant": matched_family["engine_variant"] if matched_family else None,
        "template_family": matched_family["template_family"] if matched_family else None,
        "model_type": model_type,
        "architectures": architectures,
        "quantization": {"method": quant_method, "dtypes": dtypes},
        "missing": missing,
        "unknown_compute_fields": unknown_fields,
        "validation": validation_report,
        "tensor_map": tmap,
        "tokenizer": inspect_tokenizer(model_path, matched_family),
        "license": extract_license(model_path, root),
        "revision": extract_revision(model_path, root),
        "memory_estimate_per_gpu_gb": estimate_memory_per_gpu(root, tensors, quant_method, max_seq),
    }
    return rc, report


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save_state_atomic(state_path: pathlib.Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, state_path)


def build_execution_plan(inspect_report: dict[str, Any], target: str, max_seq: int) -> dict[str, Any]:
    level = inspect_report.get("level", "L3")
    if level == "L3" or inspect_report.get("status") != "ok":
        raise ValueError(f"Cannot plan rejected/L3 model: {inspect_report.get('missing')}")
    engine = inspect_report.get("engine_variant") or ("BlockEngine" if level == "L1" else "BlockEngine+NewBlock")
    quant_method = (inspect_report.get("quantization") or {}).get("method", "bf16")
    return {
        "schema": "cocoon-factory-plan/1",
        "target": target,
        "level": level,
        "family": inspect_report.get("family") or "block_spec",
        "engine_variant": engine,
        "quant_method": quant_method,
        "max_seq": max_seq,
        "requires_new_block": level == "L2",
        "missing_items": list(inspect_report.get("missing") or []),
        "auto_download_weights": False,
        "auto_rent_gpu": False,
        "auto_merge_or_publish": False,
        "build_cmd": ["cargo", "check", "--workspace", "--bins"],
        "conformance_cmd": [
            "python3",
            "scripts/model_conformance.py",
            "--target",
            target,
            "--model-dir",
            str(inspect_report.get("model_dir", "")),
        ],
        "memory_estimate_per_gpu_gb": inspect_report.get("memory_estimate_per_gpu_gb") or {},
    }


def write_bundle_from_state(
    state: dict[str, Any],
    out_dir: pathlib.Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ins = state.get("inspect_report") or {}
    plan = state.get("plan_report") or {}
    ref = state.get("reference_report")
    stages = state.get("stages") or {}

    model_spec = {
        "schema": "cocoon-factory-model-spec/1",
        "run_id": state["run_id"],
        "model_dir": state["model_dir"],
        "model_type": ins.get("model_type"),
        "architectures": ins.get("architectures") or [],
        "level": ins.get("level"),
        "family": ins.get("family") or "block_spec",
        "engine_variant": plan.get("engine_variant") or ins.get("engine_variant") or "BlockEngine",
        "template_family": ins.get("template_family") or "Qwen4",
        "quantization": ins.get("quantization") or {},
        "license": ins.get("license", "unknown"),
        "revision": ins.get("revision", "local-unpinned"),
        "target": state["target"],
    }
    (out_dir / "model_spec.json").write_text(
        json.dumps(model_spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    evidence_entries: dict[str, Any] = {}
    for st_name in ("inspect", "plan", "reference", "build", "first_token", "conformance", "bench"):
        st = stages.get(st_name) or {}
        evidence_entries[st_name] = {
            "status": st.get("status", "pending"),
            "attempts": st.get("attempts", 0),
            "artifact": st.get("artifact"),
            "detail": st.get("detail"),
        }
    evidence_manifest = {
        "schema": "cocoon-factory-evidence/1",
        "run_id": state["run_id"],
        "target": state["target"],
        "generated_at_utc": utc_now_iso(),
        "stages": evidence_entries,
        "reference_diff_summary": ref if isinstance(ref, dict) else None,
        "auto_merge_or_publish": False,
    }
    (out_dir / "evidence_manifest.json").write_text(
        json.dumps(evidence_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    gpu_conformance_ok = (stages.get("conformance") or {}).get("status") == "passed"
    gpu_bench_ok = (stages.get("bench") or {}).get("status") == "passed"
    matrix_state = "Verified" if (gpu_conformance_ok and gpu_bench_ok) else ("Runs" if gpu_conformance_ok else "Draft (live GPU not_run)")
    matrix_entry = {
        "schema": "cocoon-factory-matrix-entry/1",
        "model": ins.get("display_name") or ins.get("model_type") or pathlib.Path(state["model_dir"]).name,
        "family": model_spec["family"],
        "engine_variant": model_spec["engine_variant"],
        "target": state["target"],
        "quantization": (ins.get("quantization") or {}).get("method", "unknown"),
        "support_state": matrix_state,
        "revision": model_spec["revision"],
        "license": model_spec["license"],
    }
    (out_dir / "matrix_entry.json").write_text(
        json.dumps(matrix_entry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    gaps: list[str] = [
        f"# Known Gaps & Unrun Gates — `{state['run_id']}`",
        "",
        f"- **Model:** `{matrix_entry['model']}` (`level={model_spec['level']}`, `target={state['target']}`)",
        f"- **Engine:** `{model_spec['engine_variant']}`",
        "",
        "## Missing Items / Block Gaps",
    ]
    missing_items = list(ins.get("missing") or [])
    if missing_items:
        for item in missing_items:
            gaps.append(f"- {item}")
    else:
        gaps.append("- None (0 missing blocks or unmapped tensors).")
    gaps.extend(["", "## Live GPU / Unrun Stages"])
    unrun = [k for k in ("reference", "build", "first_token", "conformance", "bench") if (stages.get(k) or {}).get("status") != "passed"]
    if unrun:
        for k in unrun:
            st = stages.get(k) or {}
            gaps.append(f"- `{k}`: status=`{st.get('status', 'pending')}` ({st.get('detail') or 'nije pokrenut'})")
    else:
        gaps.append("- All pipeline stages passed.")
    (out_dir / "known_gaps.md").write_text("\n".join(gaps) + "\n", encoding="utf-8")

    pr_lines = [
        f"# Draft PR: Add `{matrix_entry['model']}` (`{model_spec['level']}`, `{state['target']}`)",
        "",
        "> **Safety Notice:** Generated by `scripts/factory.py bundle` for **manual review only**. "
        "Factory never auto-merges, never auto-publishes, never auto-downloads weights, and never auto-rents GPUs.",
        "",
        "## ModelSpec Summary",
        f"- **Model Type:** `{model_spec['model_type']}`",
        f"- **Level:** `{model_spec['level']}`",
        f"- **Engine Variant:** `{model_spec['engine_variant']}`",
        f"- **Quantization:** `{matrix_entry['quantization']}`",
        f"- **License / Revision:** `{model_spec['license']}` / `{model_spec['revision']}`",
        "",
        "## Stage Results",
        "| Stage | Status | Attempts | Detail |",
        "|---|---|---|---|",
    ]
    for st_name in PIPELINE_STAGES:
        st = stages.get(st_name) or {}
        pr_lines.append(
            f"| `{st_name}` | `{st.get('status', 'pending')}` | {st.get('attempts', 0)} | {st.get('detail') or '—'} |"
        )
    pr_lines.extend([
        "",
        "## Bundle Artifacts",
        "- `model_spec.json`",
        "- `evidence_manifest.json`",
        "- `matrix_entry.json`",
        "- `known_gaps.md`",
    ])
    (out_dir / "PR_DRAFT.md").write_text("\n".join(pr_lines) + "\n", encoding="utf-8")

    return {
        "bundle_dir": str(out_dir),
        "files": ["model_spec.json", "evidence_manifest.json", "matrix_entry.json", "known_gaps.md", "PR_DRAFT.md"],
        "matrix_state": matrix_state,
    }


def run_pipeline(args: argparse.Namespace) -> int:
    state_root = pathlib.Path(args.state_dir)
    run_id = args.run_id or f"run_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = state_root / run_id
    state_path = run_dir / "state.json"

    if args.resume and state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state["max_retries"] = int(args.max_retries)
    else:
        state = {
            "schema": "cocoon-factory-run/1",
            "run_id": run_id,
            "model_dir": str(pathlib.Path(args.model_dir)),
            "target": args.target,
            "max_seq": int(args.max_seq),
            "max_retries": int(args.max_retries),
            "dry_run": bool(args.dry_run),
            "status": "running",
            "retries_exhausted": False,
            "created_at": utc_now_iso(),
            "updated_at": utc_now_iso(),
            "bundle_dir": None,
            "inspect_report": None,
            "plan_report": None,
            "reference_report": None,
            "stages": {
                s: {"status": "pending", "attempts": 0, "updated_at": None, "artifact": None, "detail": None}
                for s in PIPELINE_STAGES
            },
        }
        save_state_atomic(state_path, state)

    max_retries = int(args.max_retries)

    for stage in PIPELINE_STAGES:
        st = state["stages"][stage]
        if args.resume and st["status"] in ("passed", "not_run"):
            # Skip already-completed steps cleanly on --resume
            if st["status"] == "passed":
                continue
            if st["status"] == "not_run" and args.dry_run:
                continue

        if st["attempts"] >= max_retries:
            state["status"] = "failed"
            state["retries_exhausted"] = True
            state["updated_at"] = utc_now_iso()
            save_state_atomic(state_path, state)
            sys.stderr.write(
                f"ERROR: stage '{stage}' exhausted retry budget ({st['attempts']}/{max_retries}). "
                "Fix the root cause or raise --max-retries before resuming.\n"
            )
            return 2

        st["attempts"] += 1
        st["updated_at"] = utc_now_iso()
        state["retries_exhausted"] = False

        try:
            if stage == "inspect":
                rc, report = inspect_model(args.model_dir, max_seq=args.max_seq)
                art = run_dir / "inspect.json"
                art.parent.mkdir(parents=True, exist_ok=True)
                art.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                state["inspect_report"] = report
                st["artifact"] = str(art)
                if rc != 0 or report.get("level") == "L3":
                    raise RuntimeError(f"inspect rejected model (level={report.get('level')}): {report.get('missing')}")
                st["status"] = "passed"
                st["detail"] = f"level={report['level']} family={report.get('family') or 'block_spec'}"

            elif stage == "plan":
                plan = build_execution_plan(state["inspect_report"], args.target, args.max_seq)
                art = run_dir / "plan.json"
                art.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                state["plan_report"] = plan
                st["artifact"] = str(art)
                st["status"] = "passed"
                st["detail"] = f"engine={plan['engine_variant']} quant={plan['quant_method']}"

            elif stage == "reference":
                if args.reference_dir and args.cocoon_dir:
                    ref_out = run_dir / "layer_diff.json"
                    cmd = [
                        sys.executable,
                        str(REPO / "scripts" / "layer_diff.py"),
                        "compare",
                        "--ref-dir",
                        args.reference_dir,
                        "--cocoon-dir",
                        args.cocoon_dir,
                        "--tolerance-preset",
                        args.tolerance_preset,
                        "--out",
                        str(ref_out),
                    ]
                    proc = subprocess.run(cmd, capture_output=True, text=True)
                    if ref_out.is_file():
                        state["reference_report"] = json.loads(ref_out.read_text(encoding="utf-8"))
                        st["artifact"] = str(ref_out)
                    if proc.returncode != 0:
                        raise RuntimeError(f"layer_diff failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}")
                    st["status"] = "passed"
                    st["detail"] = f"layer_diff PASS ({args.tolerance_preset})"
                elif args.dry_run:
                    st["status"] = "not_run"
                    st["detail"] = "dry-run without --reference-dir/--cocoon-dir (nije pokrenut)"
                else:
                    raise RuntimeError("reference stage requires --reference-dir and --cocoon-dir (or --dry-run)")

            elif stage == "build":
                if args.dry_run and not args.run_cargo_check:
                    st["status"] = "not_run"
                    st["detail"] = "dry-run skipped cargo check (pass --run-cargo-check to execute)"
                else:
                    proc = subprocess.run(
                        ["cargo", "check", "--workspace", "--bins"],
                        cwd=str(REPO),
                        capture_output=True,
                        text=True,
                    )
                    if proc.returncode != 0:
                        raise RuntimeError(f"cargo check failed (rc={proc.returncode}): {proc.stderr[-600:]}")
                    st["status"] = "passed"
                    st["detail"] = "cargo check --workspace --bins PASS"

            elif stage in ("first_token", "conformance", "bench"):
                if args.dry_run:
                    st["status"] = "not_run"
                    st["detail"] = f"live GPU stage '{stage}' not_run in --dry-run mode (no GPU rental / no model download)"
                elif getattr(args, "local_gpu", "") != "" and getattr(args, "bin", ""):
                    res_live = run_local_gpu_stage(
                        stage=stage,
                        model_dir=args.model_dir,
                        bin_path=args.bin,
                        gpu_id=str(args.local_gpu),
                        max_seq=int(args.max_seq),
                        run_dir=run_dir,
                    )
                    art = run_dir / f"{stage}.json"
                    art.write_text(json.dumps(res_live, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                    st["artifact"] = str(art)
                    if not res_live.get("passed"):
                        raise RuntimeError(f"local GPU stage '{stage}' failed: {res_live.get('detail')}")
                    st["status"] = "passed"
                    st["detail"] = str(res_live.get("detail") or f"{stage} PASS on local GPU {args.local_gpu}")
                else:
                    raise RuntimeError(
                        f"live GPU stage '{stage}' requires explicit --local-gpu <id> --bin <path> (or --dry-run); "
                        "factory.py never auto-rents GPUs or auto-downloads model weights."
                    )

            elif stage == "bundle":
                bundle_dir = run_dir / "bundle"
                b_info = write_bundle_from_state(state, bundle_dir)
                state["bundle_dir"] = b_info["bundle_dir"]
                st["artifact"] = b_info["bundle_dir"]
                st["status"] = "passed"
                st["detail"] = f"bundle ready ({len(b_info['files'])} files, manual review required)"

        except Exception as exc:
            st["status"] = "failed"
            st["detail"] = str(exc)
            state["status"] = "failed"
            state["retries_exhausted"] = st["attempts"] >= max_retries
            state["updated_at"] = utc_now_iso()
            save_state_atomic(state_path, state)
            sys.stderr.write(f"FAIL [{stage}] (attempt {st['attempts']}/{max_retries}): {exc}\n")
            return 1

        state["updated_at"] = utc_now_iso()
        save_state_atomic(state_path, state)

    state["status"] = "completed"
    state["updated_at"] = utc_now_iso()
    save_state_atomic(state_path, state)
    sys.stdout.write(json.dumps({
        "run_id": run_id,
        "status": state["status"],
        "state_path": str(state_path),
        "bundle_dir": state["bundle_dir"],
        "stages": {k: v["status"] for k, v in state["stages"].items()},
    }, indent=2) + "\n")
    return 0


def fetch_hf_metadata_only(hf_repo: str) -> pathlib.Path:
    """Download ONLY tiny metadata files (~20 KB total, zero weights) for remote HF inspect."""
    repo = hf_repo.strip()
    if repo.startswith("hf://"):
        repo = repo[len("hf://"):]
    rev = "main"
    if "@" in repo:
        repo, rev = repo.split("@", 1)
    if not re.match(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$", repo):
        raise ValueError(f"Invalid --hf-repo '{hf_repo}' (expected <org>/<repo>[@<rev>])")
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="cocoon_hf_meta_"))
    headers = {"User-Agent": "cocoon-model-factory/1.1"}
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok.strip()}"
    fetched = 0
    for fname in (
        "config.json",
        "backbone/config.json",
        "params.json",
        "model.safetensors.index.json",
        "consolidated.safetensors.index.json",
        "tokenizer_config.json",
        "generation_config.json",
        "hf_quant_config.json",
    ):
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{fname}"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read(32 * 1024 * 1024)
            out_p = tmp / fname
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(data)
            fetched += 1
        except urllib.error.HTTPError as e:
            if e.code in (404, 403):
                continue
            raise
    if fetched == 0:
        raise RuntimeError(f"No metadata files found at https://huggingface.co/{repo} (rev={rev})")
    return tmp


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_chat_once(port: int, prompt: str, max_tokens: int = 32) -> dict[str, Any]:
    payload = json.dumps({
        "model": "factory-local",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "logprobs": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as r:
        body = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    choice = body["choices"][0]
    msg = choice.get("message") or {}
    text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    lp_items = (choice.get("logprobs") or {}).get("content") or []
    lps = [float(x.get("logprob", 0.0)) for x in lp_items]
    toks = int((body.get("usage") or {}).get("completion_tokens") or len(lps) or 1)
    return {
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "tokens": toks,
        "logprobs": lps,
        "wall_s": round(dt, 4),
        "tok_s": round(toks / dt, 2) if dt > 0 else 0.0,
    }


def run_local_gpu_stage(
    stage: str,
    model_dir: str,
    bin_path: str,
    gpu_id: str,
    max_seq: int,
    run_dir: pathlib.Path,
) -> dict[str, Any]:
    """Execute first_token / conformance / bench on the contributor's own local GPU."""
    bp = pathlib.Path(bin_path)
    if not bp.is_file():
        return {"stage": stage, "passed": False, "detail": f"binary not found: {bp}"}
    port = _find_free_port()
    log_path = run_dir / f"local_{stage}.log"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_id))
    cmd = [
        str(bp),
        "--model", str(model_dir),
        "--profile", "attested",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--max-seq", str(max_seq),
        "--max-batch", "4",
        "--mode", "exact",
    ]
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    try:
        t0 = time.perf_counter()
        ready = False
        while time.perf_counter() - t0 < 240.0:
            if proc.poll() is not None:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                return {"stage": stage, "passed": False, "detail": f"server exited rc={proc.returncode}: {tail}"}
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)
        if not ready:
            return {"stage": stage, "passed": False, "detail": "server startup timed out after 240s"}

        if stage == "first_token":
            r1 = _http_chat_once(port, "Compute 17 * 23 and give the integer.", max_tokens=24)
            r2 = _http_chat_once(port, "Compute 17 * 23 and give the integer.", max_tokens=24)
            same = r1["text_sha256"] == r2["text_sha256"] and r1["logprobs"] == r2["logprobs"]
            return {
                "stage": stage,
                "passed": same and r1["tokens"] > 0,
                "gpu_id": gpu_id,
                "b1_tok_s": r1["tok_s"],
                "repeat_0ulp": same,
                "text_sha256": r1["text_sha256"],
                "detail": f"first_token {'PASS' if same else 'FAIL'} ({r1['tok_s']} tok/s, repeat_0ulp={same})",
            }

        prompts = [
            "List the first 8 prime numbers.",
            "Write a 2-line Python function add(a, b).",
            "Explain paged KV caching in 2 sentences.",
            "Convert 2026 to hexadecimal.",
        ]
        if stage == "conformance":
            b1 = [_http_chat_once(port, p, max_tokens=32) for p in prompts]
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                b4 = list(ex.map(lambda p: _http_chat_once(port, p, max_tokens=32), prompts))
            sha_ok = sum(1 for a, b in zip(b1, b4) if a["text_sha256"] == b["text_sha256"])
            lp_ok = sum(1 for a, b in zip(b1, b4) if a["logprobs"] == b["logprobs"])
            passed = sha_ok == len(prompts) and lp_ok == len(prompts)
            return {
                "stage": stage,
                "passed": passed,
                "gpu_id": gpu_id,
                "b1_vs_b4_sha_match": f"{sha_ok}/{len(prompts)}",
                "b1_vs_b4_0ulp_match": f"{lp_ok}/{len(prompts)}",
                "detail": f"conformance B=1==B=4 0-ULP {lp_ok}/{len(prompts)}",
            }

        # stage == "bench"
        b1_res = _http_chat_once(port, prompts[0], max_tokens=64)
        t_b4 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            b4_res = list(ex.map(lambda p: _http_chat_once(port, p, max_tokens=64), prompts))
        dt_b4 = time.perf_counter() - t_b4
        b4_toks = sum(x["tokens"] for x in b4_res)
        b4_agg = round(b4_toks / dt_b4, 2) if dt_b4 > 0 else 0.0
        return {
            "stage": stage,
            "passed": b1_res["tokens"] > 0 and b4_toks > 0,
            "gpu_id": gpu_id,
            "b1_tok_s": b1_res["tok_s"],
            "b4_agg_tok_s": b4_agg,
            "detail": f"bench B=1 {b1_res['tok_s']} tok/s | B=4 agg {b4_agg} tok/s",
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


def run_doctor_cmd(args: argparse.Namespace) -> int:
    """Check contributor environment readiness (Python, Rust/cargo, Lean 4, GPU, binary, disk)."""
    checks: dict[str, Any] = {
        "schema": "cocoon-factory-doctor/1",
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "state_dir_default": str(DEFAULT_STATE_DIR),
        "cargo": shutil.which("cargo"),
        "lean": shutil.which("lean"),
        "serve_bin": shutil.which("cocoon-serve") or shutil.which("hive-serve"),
        "gpus": [],
        "free_disk_gib": round(shutil.disk_usage(str(REPO)).free / (1024 ** 3), 2),
    }
    smi = shutil.which("nvidia-smi")
    if smi:
        p = subprocess.run(
            [smi, "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True,
        )
        if p.returncode == 0:
            checks["gpus"] = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
    checks["track_a_ready"] = bool(checks["python"])
    checks["track_b_ready"] = bool(checks["cargo"] and checks["lean"])
    if args.json:
        sys.stdout.write(json.dumps(checks, indent=2) + "\n")
    else:
        print(f"Model Factory Doctor ({checks['os']})")
        print(f"  Python:        {checks['python']}")
        print(f"  Cargo:         {checks['cargo'] or 'not found (only needed to compile from source)'}")
        print(f"  Lean 4:        {checks['lean'] or 'not found (only needed for Track B kernels/blocks)'}")
        print(f"  Serve binary:  {checks['serve_bin'] or 'not in PATH (install via scripts/install.sh or cargo build)'}")
        print(f"  GPUs:          {', '.join(checks['gpus']) if checks['gpus'] else 'none detected'}")
        print(f"  Free disk:     {checks['free_disk_gib']} GiB")
        print(f"  State dir:     {checks['state_dir_default']} (outside git repo)")
        print(f"  Track A (L1):  {'READY' if checks['track_a_ready'] else 'MISSING PREREQS'}")
        print(f"  Track B (L2):  {'READY' if checks['track_b_ready'] else 'install cargo + lean for kernel PRs'}")
    return 0


def run_init_cmd(args: argparse.Namespace) -> int:
    """Scaffold a starter Track A ModelSpec + checklist for a local dir or HF repo."""
    tmp_dir: pathlib.Path | None = None
    try:
        if args.hf_repo:
            tmp_dir = fetch_hf_metadata_only(args.hf_repo)
            model_path = str(tmp_dir)
            slug = re.sub(r"[^A-Za-z0-9._-]+", "_", args.hf_repo.strip().replace("/", "_"))
        else:
            model_path = args.model_dir
            slug = re.sub(r"[^A-Za-z0-9._-]+", "_", pathlib.Path(model_path).name or "model")
        rc, report = inspect_model(model_path, max_seq=int(args.max_seq))
        out_dir = pathlib.Path(args.out_dir) if args.out_dir else (pathlib.Path.home() / ".cache" / "cocoon" / "factory_init" / slug)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "inspect.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        spec = {
            "schema": "cocoon-model-spec-starter/1",
            "source": args.hf_repo or str(pathlib.Path(model_path).resolve()),
            "level": report.get("level"),
            "family": report.get("family") or "block_spec",
            "architecture": report.get("architecture"),
            "missing": report.get("missing") or [],
            "next_step": (
                "Already L0 supported! Boot directly with cocoon-serve --model ..."
                if report.get("level") == "L0"
                else "Track A (L1): wire ModelSpec JSON and run scripts/factory.py validate --offline"
                if report.get("level") == "L1"
                else "Track B (L2/L3): see CONTRIBUTING.md and proofs/TEMPLATE_block_safety.lean"
            ),
        }
        (out_dir / "model_spec_starter.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        checklist = [
            f"# Model Onboarding Checklist: {slug}",
            f"- Level: `{report.get('level')}` | Family: `{report.get('family') or 'block_spec'}`",
            f"- Missing blocks/fields: `{report.get('missing') or []}`",
            "",
            "## Steps",
            "1. Review `model_spec_starter.json` and `inspect.json`.",
            "2. Run `python3 scripts/factory.py validate --offline`.",
            "3. (Optional local GPU) Run `python3 scripts/factory.py run --model-dir <dir> --target sm_120 --local-gpu 0 --bin <serve-bin>`.",
            "4. Run `python3 scripts/factory.py contribute --run-id <run_id>` to draft your PR.",
        ]
        (out_dir / "TRACK_A_CHECKLIST.md").write_text("\n".join(checklist) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps({"out_dir": str(out_dir), "level": report.get("level"), "rc": rc}, indent=2) + "\n")
        return 0 if report.get("level") in ("L0", "L1", "L2") else 1
    finally:
        if tmp_dir and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def run_validate_cmd(args: argparse.Namespace) -> int:
    """Offline contributor validation: registry JSON, optional spec JSON, support matrix, export audit."""
    results: list[dict[str, Any]] = []
    ok = True
    try:
        reg = load_registry()
        results.append({"check": "model_registry.json", "passed": True, "families": len(reg.get("families") or [])})
    except Exception as e:
        ok = False
        results.append({"check": "model_registry.json", "passed": False, "error": str(e)})
    if args.spec:
        try:
            sp = json.loads(pathlib.Path(args.spec).read_text(encoding="utf-8"))
            results.append({"check": f"spec:{args.spec}", "passed": isinstance(sp, dict)})
            if not isinstance(sp, dict):
                ok = False
        except Exception as e:
            ok = False
            results.append({"check": f"spec:{args.spec}", "passed": False, "error": str(e)})
    for script_args in (
        ["scripts/generate_support_matrix.py", "--check"],
        ["scripts/test_factory_inspect.py"],
        ["scripts/test_export_audit.py"],
    ):
        if not (REPO / script_args[0]).is_file():
            continue
        p = subprocess.run([sys.executable, str(REPO / script_args[0]), *script_args[1:]], cwd=str(REPO), capture_output=True, text=True)
        passed = p.returncode == 0
        if not passed:
            ok = False
        results.append({
            "check": " ".join(script_args),
            "passed": passed,
            "tail": (p.stdout + "\n" + p.stderr).strip().splitlines()[-3:],
        })
    sys.stdout.write(json.dumps({"ok": ok, "offline": bool(args.offline), "checks": results}, indent=2) + "\n")
    return 0 if ok else 1


def run_contribute_cmd(args: argparse.Namespace) -> int:
    """Package a contributor PR summary and copy-paste gh pr create command."""
    state_path = pathlib.Path(args.state_dir) / args.run_id / "state.json"
    if not state_path.is_file():
        sys.stderr.write(f"ERROR: run state not found: {state_path}\n")
        return 2
    state = json.loads(state_path.read_text(encoding="utf-8"))
    bundle_dir = pathlib.Path(state.get("bundle_dir") or (state_path.parent / "bundle"))
    if not (bundle_dir / "PR_DRAFT.md").is_file():
        write_bundle_from_state(state, bundle_dir)
    gs = subprocess.run(["git", "status", "--short"], cwd=str(REPO), capture_output=True, text=True)
    title = f"feat(factory): onboard {pathlib.Path(state.get('model_dir', 'model')).name} ({args.run_id})"
    out = {
        "run_id": args.run_id,
        "bundle_dir": str(bundle_dir),
        "pr_draft": str(bundle_dir / "PR_DRAFT.md"),
        "repo_dirty_files": [ln for ln in gs.stdout.splitlines() if ln.strip()],
        "gh_pr_command": f'gh pr create --title "{title}" --body-file "{bundle_dir / "PR_DRAFT.md"}"',
    }
    sys.stdout.write(json.dumps(out, indent=2) + "\n")
    return 0


def run_bundle_cmd(args: argparse.Namespace) -> int:
    state_path = pathlib.Path(args.state_dir) / args.run_id / "state.json"
    if not state_path.is_file():
        sys.stderr.write(f"ERROR: run state not found: {state_path}\n")
        return 2
    state = json.loads(state_path.read_text(encoding="utf-8"))
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else (state_path.parent / "bundle")
    info = write_bundle_from_state(state, out_dir)
    sys.stdout.write(json.dumps(info, indent=2) + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Kvark Cocoon Model Factory CLI (F1-F4)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect config, weight index/headers, and tokenizer without loading weights")
    p_ins.add_argument("--model-dir", default="", help="Path to local model directory or .ccn archive")
    p_ins.add_argument("--hf-repo", default="", help="Remote Hugging Face repo (<org>/<repo>[@<rev>]) — fetches metadata only (~20 KB, 0 weights)")
    p_ins.add_argument("--max-seq", type=int, default=8192, help="Context length for KV memory estimate")
    p_ins.add_argument("--json", action="store_true", help="Emit JSON output (always JSON for inspect)")
    p_ins.add_argument("--out", default="", help="Optional path to write JSON report")

    p_doc = sub.add_parser("doctor", help="Check local contributor environment (Python, Cargo, Lean 4, GPU, disk)")
    p_doc.add_argument("--json", action="store_true", help="Emit JSON output")

    p_init = sub.add_parser("init", help="Scaffold a starter Track A ModelSpec & checklist for a local dir or HF repo")
    p_init.add_argument("--model-dir", default="", help="Local model directory")
    p_init.add_argument("--hf-repo", default="", help="Remote Hugging Face repo (<org>/<repo>[@<rev>])")
    p_init.add_argument("--max-seq", type=int, default=8192)
    p_init.add_argument("--out-dir", default="", help="Output directory (defaults to ~/.cache/cocoon/factory_init/<slug>)")

    p_val = sub.add_parser("validate", help="Run offline pre-PR validation checks (registry, support matrix, export audit)")
    p_val.add_argument("--offline", action="store_true", default=True, help="Run offline checks without network or GPU")
    p_val.add_argument("--spec", default="", help="Optional starter ModelSpec JSON path to validate")

    p_con = sub.add_parser("contribute", help="Generate a ready-to-open PR command & checklist from a Factory run")
    p_con.add_argument("--run-id", required=True, help="Factory run ID")
    p_con.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))

    p_run = sub.add_parser(
        "run",
        help="Run staged Model Factory pipeline (inspect -> plan -> reference -> build -> first_token -> conformance -> bench -> bundle)",
    )
    p_run.add_argument("--model-dir", required=True, help="Local path to model directory or .ccn archive")
    p_run.add_argument("--target", required=True, choices=VALID_TARGETS, help="Target GPU architecture")
    p_run.add_argument("--run-id", default="", help="Run identifier (reused with --resume)")
    p_run.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR), help="Directory for persisted JSON state")
    p_run.add_argument("--max-seq", type=int, default=8192, help="Context length for plan/KV sizing")
    p_run.add_argument("--max-retries", type=int, default=2, help="Bounded retry limit per stage")
    p_run.add_argument("--resume", action="store_true", help="Resume from last completed stage in state.json")
    p_run.add_argument("--dry-run", action="store_true", help="Run offline stages and mark live GPU stages as not_run")
    p_run.add_argument("--local-gpu", default="", help="Local CUDA GPU index (e.g. 0) to run first_token/conformance/bench live")
    p_run.add_argument("--bin", default="", help="Path to local cocoon-serve / hive-serve binary for --local-gpu stages")
    p_run.add_argument("--run-cargo-check", action="store_true", help="Execute `cargo check --workspace --bins` during dry-run build stage")
    p_run.add_argument("--reference-dir", default="", help="Optional pre-captured reference tensor dump dir for layer_diff")
    p_run.add_argument("--cocoon-dir", default="", help="Optional Cocoon tensor dump dir for layer_diff")
    p_run.add_argument("--tolerance-preset", default="bf16", choices=("bf16", "fp8", "nvfp4"))

    p_bun = sub.add_parser("bundle", help="Package spec, evidence, matrix entry, known gaps, and PR draft from a run")
    p_bun.add_argument("--run-id", required=True, help="Factory run ID")
    p_bun.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR), help="Directory containing <run-id>/state.json")
    p_bun.add_argument("--out-dir", default="", help="Optional output directory for bundle files")

    p_peft = sub.add_parser(
        "verify-peft-pair",
        help="Offline CPU verification of a Qwen4 BF16 base + PEFT LoRA adapter pair (never merges into FP8/NVFP4)",
    )
    p_peft.add_argument("--base-dir", required=True, help="Path to pinned Qwen4 BF16 base metadata/checkpoint dir")
    p_peft.add_argument("--adapter-dir", required=True, help="Path to standalone PEFT adapter dir")
    p_peft.add_argument("--base-layout-json", default="", help="Optional pre-verified base tensor layout JSON (e.g. layout42.json)")
    p_peft.add_argument("--adapter-header-json", default="", help="Optional pre-fetched adapter_model.safetensors header JSON")
    p_peft.add_argument("--expected-base-repo", default="Qwen/Qwen4-35B-A3B")
    p_peft.add_argument("--expected-base-revision", default="849378c8db0d4537b7c6731738147378729d8920")
    p_peft.add_argument("--allow-synthetic-counts", action="store_true", help="Allow smaller synthetic pair counts in unit tests")
    p_peft.add_argument("--json", action="store_true", help="Emit JSON output (always JSON)")
    p_peft.add_argument("--out", default="", help="Optional path to write JSON report")

    args = ap.parse_args()
    if args.cmd == "inspect":
        tmp_dir: pathlib.Path | None = None
        try:
            if args.hf_repo:
                tmp_dir = fetch_hf_metadata_only(args.hf_repo)
                rc, report = inspect_model(str(tmp_dir), max_seq=args.max_seq)
                report["hf_repo"] = args.hf_repo
            elif args.model_dir:
                rc, report = inspect_model(args.model_dir, max_seq=args.max_seq)
            else:
                sys.stderr.write("ERROR: inspect requires --model-dir <path> or --hf-repo <org>/<repo>\n")
                return 2
        finally:
            if tmp_dir and tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
        rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        if args.out:
            out_p = pathlib.Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(rendered, encoding="utf-8")
        sys.stdout.write(rendered)
        return rc
    if args.cmd == "doctor":
        return run_doctor_cmd(args)
    if args.cmd == "init":
        if not args.model_dir and not args.hf_repo:
            sys.stderr.write("ERROR: init requires --model-dir <path> or --hf-repo <org>/<repo>\n")
            return 2
        return run_init_cmd(args)
    if args.cmd == "validate":
        return run_validate_cmd(args)
    if args.cmd == "contribute":
        return run_contribute_cmd(args)
    if args.cmd == "run":
        return run_pipeline(args)
    if args.cmd == "bundle":
        return run_bundle_cmd(args)
    if args.cmd == "verify-peft-pair":
        rc, report = _load_peft_helper().verify_peft_pair(
            base_dir=pathlib.Path(args.base_dir),
            adapter_dir=pathlib.Path(args.adapter_dir),
            base_layout_json=pathlib.Path(args.base_layout_json) if args.base_layout_json else None,
            adapter_header_json=pathlib.Path(args.adapter_header_json) if args.adapter_header_json else None,
            expected_base_repo=args.expected_base_repo,
            expected_base_revision=args.expected_base_revision,
            require_full_qwen4_counts=not args.allow_synthetic_counts,
        )
        rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        if args.out:
            out_p = pathlib.Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(rendered, encoding="utf-8")
        sys.stdout.write(rendered)
        return rc
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
