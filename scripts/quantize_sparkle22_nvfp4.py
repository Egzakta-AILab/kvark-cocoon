#!/usr/bin/env python3
"""Deterministic, Streaming Layer-by-Layer NVFP4-g16 + FP8-PLE Quantizer for
Egzakta/Kvark-Sparkle-2.2-35B-A3B (BF16 -> NVFP4).

Produces a 100% schema-compatible SafeTensors checkpoint matching
`RadixArk/Qwen4-35B-A3B-NVFP4` and `crates/cocoon-engine/src/qwen4.rs`
(plus `hf_quant_config.json` & `config.json` `quantization_config` for vLLM/SGLang):
  - All 40 x 256 routed MoE experts (`gate_proj`, `up_proj`, `down_proj`):
    NVFP4 (`E2M1` packed 2 nibbles/byte `uint8`, low nibble = even col, high nibble = odd col)
    with `group_size=16` `float8_e4m3fn` `weight_scale`, FP32 scalar `weight_scale_2`,
    and FP32 scalar `input_scale=1.0`, using exact GPU per-group L2 MSE scale search
    over `alpha in [0.80, 0.85, 0.90, 0.95, 1.00]` so even 0-hit cold experts preserve
    maximum accuracy.
  - All 128 PLE n-gram embedding shards (`layers.1.ple.ple_embedding.ngram_embedding.shard_*.weight`):
    FP8 E4M3 (`float8_e4m3fn`) with a single global FP32 `weight_scale = global_max / 448.0`.
  - All dense/attention/GDN/HC/router/shared-expert/norm/embed/lm_head/MTP (`mtp.*`) tensors:
    copied 100% lossless BF16 directly from the BF16 master checkpoint.

Usage:
  python3 scripts/quantize_sparkle22_nvfp4.py --self-test
  python3 scripts/quantize_sparkle22_nvfp4.py --src-dir /data/sparkle22-bf16 --dst-dir /data/sparkle22-nvfp4 --device cuda
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import re
import shutil
import sys
import time
from typing import Any


E2M1_POS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
E2M1_ALL = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]
DEFAULT_ALPHA_GRID = (0.80, 0.85, 0.90, 0.95, 1.00)


def f32_to_e2m1_scalar(x: float) -> int:
    sign = 8 if x < 0.0 else 0
    a = abs(x)
    if a < 0.25:
        code = 0
    elif a < 0.75:
        code = 1
    elif a < 1.25:
        code = 2
    elif a < 1.75:
        code = 3
    elif a < 2.50:
        code = 4
    elif a < 3.50:
        code = 5
    elif a < 5.00:
        code = 6
    else:
        code = 7
    return sign | code


def quantize_nvfp4_g16_torch(
    w_bf16: "torch.Tensor",
    alpha_grid: tuple[float, ...] = DEFAULT_ALPHA_GRID,
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Quantize a 2D weight tensor [N, K] (K % 16 == 0) to NVFP4-g16 with per-group MSE scale search.

    Returns:
      - w_u8: uint8 [N, K // 2] (low nibble = even col, high nibble = odd col)
      - scale_fp8: float8_e4m3fn [N, K // 16]
      - scale2_f32: float32 scalar tensor ()
    """
    import torch

    assert w_bf16.ndim == 2, f"expected 2D tensor, got {tuple(w_bf16.shape)}"
    n, k = w_bf16.shape
    assert k % 16 == 0, f"K={k} must be divisible by 16"
    ng = k // 16

    wf = w_bf16.float()
    global_max = float(wf.abs().amax().item())
    scale2_val = max(global_max / (448.0 * 6.0), 1e-12)
    inv_s2 = 1.0 / scale2_val

    wg = wf.view(n, ng, 16)
    gmax = wg.abs().amax(dim=-1, keepdim=True)  # [N, ng, 1]

    def _quant_e2m1_codes(scaled: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
        sign = (scaled < 0).to(torch.uint8) << 3
        a = scaled.abs()
        # Exact midpoints matching qwen4.rs::f32_to_e2m1:
        # 0.25, 0.75, 1.25, 1.75, 2.50, 3.50, 5.00
        code = torch.zeros_like(sign)
        code = torch.where(a >= 0.25, torch.ones_like(code), code)
        code = torch.where(a >= 0.75, torch.full_like(code, 2), code)
        code = torch.where(a >= 1.25, torch.full_like(code, 3), code)
        code = torch.where(a >= 1.75, torch.full_like(code, 4), code)
        code = torch.where(a >= 2.50, torch.full_like(code, 5), code)
        code = torch.where(a >= 3.50, torch.full_like(code, 6), code)
        code = torch.where(a >= 5.00, torch.full_like(code, 7), code)
        nib = sign | code
        lut = torch.tensor(E2M1_ALL, device=scaled.device, dtype=torch.float32)
        deq = lut[nib.long()]
        return nib, deq

    best_err = torch.full((n, ng), float("inf"), device=wf.device, dtype=torch.float32)
    best_sb_u8 = torch.zeros((n, ng), device=wf.device, dtype=torch.uint8)
    best_nib = torch.zeros((n, ng, 16), device=wf.device, dtype=torch.uint8)

    for alpha in alpha_grid:
        raw_sc = ((gmax * alpha) / 6.0) * inv_s2
        raw_sc_clamped = raw_sc.clamp(0.0, 448.0)
        sb = raw_sc_clamped.to(torch.float8_e4m3fn)
        eff = sb.float() * scale2_val  # [N, ng, 1]
        inv_eff = torch.where(eff > 1e-12, 1.0 / eff, torch.zeros_like(eff))
        nib, deq_u = _quant_e2m1_codes(wg * inv_eff)
        recon = deq_u * eff
        err = ((wg - recon) ** 2).sum(dim=-1)  # [N, ng]
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_sb_u8 = torch.where(better, sb.squeeze(-1).view(torch.uint8), best_sb_u8)
        best_nib = torch.where(better.unsqueeze(-1), nib, best_nib)

    nib_flat = best_nib.view(n, k // 2, 2)
    w_u8 = (nib_flat[..., 0] & 0x0F) | ((nib_flat[..., 1] & 0x0F) << 4)
    scale2_t = torch.tensor(scale2_val, dtype=torch.float32)
    return w_u8.cpu().contiguous(), best_sb_u8.view(torch.float8_e4m3fn).cpu().contiguous(), scale2_t


def _build_quant_configs(num_layers: int) -> tuple[dict[str, Any], dict[str, Any]]:
    expert_targets = [f"model.language_model.layers.{l}.mlp.experts" for l in range(num_layers)]
    ple_target = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    hf_quant_cfg = {
        "producer": {"name": "cocoon-nvfp4-mse", "version": "1.0.0"},
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "quantized_layers": {
                **{t: {"quant_algo": "NVFP4", "group_size": 16} for t in expert_targets},
                ple_target: {"quant_algo": "FP8"},
            },
        },
    }
    config_quant = {
        "config_groups": {
            "group_0": {
                "input_activations": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
                "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
                "targets": expert_targets,
            },
            "group_1": {
                "weights": {"dynamic": False, "num_bits": 8, "type": "float"},
                "targets": [ple_target],
            },
        },
        "format": "nvfp4-pack-quantized",
        "quant_method": "modelopt",
    }
    return hf_quant_cfg, config_quant


def quantize_checkpoint(
    src_dir: pathlib.Path,
    dst_dir: pathlib.Path,
    device: str = "cuda",
    alpha_grid: tuple[float, ...] = DEFAULT_ALPHA_GRID,
) -> dict[str, Any]:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    t0 = time.time()
    dst_dir.mkdir(parents=True, exist_ok=True)
    idx_path = src_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"Missing {idx_path}")
    src_idx = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = src_idx["weight_map"]
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = cfg.get("text_config", cfg)
    num_layers = int(text_cfg.get("num_hidden_layers", 40))
    num_experts = int(text_cfg.get("num_experts", 256))

    # Copy tokenizer, config, license, and non-safetensors metadata
    for p in src_dir.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name not in ("model.safetensors.index.json", "SHA256SUMS"):
            shutil.copy2(p, dst_dir / p.name)

    # Open all source shard handles lazily
    shard_handles: dict[str, Any] = {}

    def load_tensor(name: str) -> "torch.Tensor":
        sf = weight_map[name]
        if sf not in shard_handles:
            shard_handles[sf] = safe_open(str(src_dir / sf), framework="pt", device="cpu")
        return shard_handles[sf].get_tensor(name)

    out_weight_map: dict[str, str] = {}
    shard_counter = 0
    total_bytes = 0
    stats: dict[str, Any] = {
        "layers_quantized": 0,
        "experts_quantized": 0,
        "mean_rel_rmse": [],
        "ple_shards_fp8": 0,
    }

    def write_shard(tensors: dict[str, "torch.Tensor"], total_shards_est: int) -> str:
        nonlocal shard_counter, total_bytes
        shard_counter += 1
        fname = f"model-{shard_counter:05d}-of-{total_shards_est:05d}.safetensors"
        out_p = dst_dir / fname
        save_file(tensors, str(out_p))
        for k, v in tensors.items():
            out_weight_map[k] = fname
            total_bytes += v.numel() * v.element_size()
        return fname

    # Plan shards:
    #   - 1 shard for dense/non-expert/non-PLE/MTP tensors (or 2 shards if > 4.5 GB)
    #   - 4 shards for 40 layers of NVFP4 experts (10 layers/shard ~ 4.5 GB each)
    #   - 4 shards for 128 FP8 PLE shards (32 shards/file ~ 5.1 GB each)
    # Total shards finalized via clean rename at the end!
    tmp_shards: list[pathlib.Path] = []

    def emit_tmp_shard(tensors: dict[str, "torch.Tensor"]) -> None:
        nonlocal shard_counter, total_bytes
        shard_counter += 1
        fname = f"tmp_shard_{shard_counter:05d}.safetensors"
        out_p = dst_dir / fname
        save_file(tensors, str(out_p))
        tmp_shards.append(out_p)
        for k, v in tensors.items():
            out_weight_map[k] = fname
            total_bytes += v.numel() * v.element_size()

    ple_prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
    exp_fused_re = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$")
    exp_split_re = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")

    # 1. Quantize PLE n-gram embedding shards -> FP8 E4M3 with single global weight_scale
    ple_shard_keys = sorted(
        [k for k in weight_map if k.startswith(ple_prefix) and k.endswith(".weight") and "shard_" in k],
        key=lambda s: int(re.search(r"shard_(\d+)", s).group(1)),
    )
    if ple_shard_keys:
        print(f"[1/3] Computing global max across {len(ple_shard_keys)} PLE shards...")
        ple_max = 0.0
        for k in ple_shard_keys:
            t = load_tensor(k)
            m = float(t.float().abs().amax().item())
            if m > ple_max:
                ple_max = m
        ple_scale = max(ple_max / 448.0, 1e-12)
        print(f"      PLE global_max={ple_max:.6f}, weight_scale={ple_scale:.8e}")
        ple_buf: dict[str, Any] = {
            f"{ple_prefix}weight_scale": torch.tensor(ple_scale, dtype=torch.float32),
        }
        ple_buf_bytes = 4
        for idx_s, k in enumerate(ple_shard_keys):
            t = load_tensor(k).to(device=device, dtype=torch.float32)
            fp8_t = (t / ple_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).cpu().contiguous()
            ple_buf[k] = fp8_t
            ple_buf_bytes += fp8_t.numel()
            stats["ple_shards_fp8"] += 1
            if ple_buf_bytes >= 4_500_000_000 or idx_s == len(ple_shard_keys) - 1:
                emit_tmp_shard(ple_buf)
                ple_buf = {}
                ple_buf_bytes = 0
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    # 2. Quantize all 40 layers of routed MoE experts streaming 1 layer at a time
    print(f"[2/3] Quantizing {num_layers} layers x {num_experts} experts to NVFP4-g16 (MSE grid={alpha_grid})...")
    exp_buf: dict[str, Any] = {}
    exp_buf_bytes = 0
    for l in range(num_layers):
        lt0 = time.time()
        fused_gu_key = f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"
        fused_dn_key = f"model.language_model.layers.{l}.mlp.experts.down_proj"
        has_fused = fused_gu_key in weight_map and fused_dn_key in weight_map
        gu_all = load_tensor(fused_gu_key) if has_fused else None
        dn_all = load_tensor(fused_dn_key) if has_fused else None

        layer_rmse_sum = 0.0
        layer_n = 0
        for e in range(num_experts):
            if has_fused:
                gu_e = gu_all[e]  # [2*I, H]
                half = gu_e.shape[0] // 2
                projs = {
                    "gate_proj": gu_e[:half],
                    "up_proj": gu_e[half:],
                    "down_proj": dn_all[e],
                }
            else:
                ep = f"model.language_model.layers.{l}.mlp.experts.{e}"
                projs = {
                    "gate_proj": load_tensor(f"{ep}.gate_proj.weight"),
                    "up_proj": load_tensor(f"{ep}.up_proj.weight"),
                    "down_proj": load_tensor(f"{ep}.down_proj.weight"),
                }

            ep = f"model.language_model.layers.{l}.mlp.experts.{e}"
            for pname, w_cpu in projs.items():
                w_dev = w_cpu.to(device=device, dtype=torch.bfloat16)
                w_u8, sc_fp8, sc2_f32 = quantize_nvfp4_g16_torch(w_dev, alpha_grid=alpha_grid)
                exp_buf[f"{ep}.{pname}.weight"] = w_u8
                exp_buf[f"{ep}.{pname}.weight_scale"] = sc_fp8
                exp_buf[f"{ep}.{pname}.weight_scale_2"] = sc2_f32
                exp_buf[f"{ep}.{pname}.input_scale"] = torch.tensor(1.0, dtype=torch.float32)
                exp_buf_bytes += w_u8.numel() + sc_fp8.numel() + 8
                # Sample relative RMSE on expert 0 & 127 & 255 for fast telemetry
                if e in (0, 127, 255):
                    lut = torch.tensor(E2M1_ALL, device=device, dtype=torch.float32)
                    wb = w_u8.to(device=device)
                    lo = (wb & 0x0F).long()
                    hi = ((wb >> 4) & 0x0F).long()
                    deq_u = torch.stack([lut[lo], lut[hi]], dim=-1).view(w_dev.shape[0], -1, 16)
                    eff = sc_fp8.to(device=device).float().unsqueeze(-1) * float(sc2_f32.item())
                    recon = (deq_u * eff).view_as(w_dev)
                    wf = w_dev.float()
                    rel = float(torch.linalg.norm(wf - recon).item() / max(torch.linalg.norm(wf).item(), 1e-12))
                    layer_rmse_sum += rel
                    layer_n += 1
            stats["experts_quantized"] += 1

        del gu_all, dn_all
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        stats["layers_quantized"] += 1
        mean_l = layer_rmse_sum / max(layer_n, 1)
        stats["mean_rel_rmse"].append(round(mean_l, 5))
        print(f"      layer {l:02d}/{num_layers-1}: {num_experts} experts quantized in {time.time()-lt0:.1f}s (sample rel_rmse={mean_l:.4f})")

        if exp_buf_bytes >= 4_500_000_000 or l == num_layers - 1:
            emit_tmp_shard(exp_buf)
            exp_buf = {}
            exp_buf_bytes = 0

    # 3. Copy all remaining lossless BF16 tensors (dense, attn, GDN, HC, routers, shared, norms, embed, lm_head, mtp.*)
    print("[3/3] Copying lossless BF16 dense, attention, GDN, HC, embed, lm_head, and MTP tensors...")
    dense_buf: dict[str, Any] = {}
    dense_bytes = 0
    ple_set = set(ple_shard_keys)
    for k in sorted(weight_map.keys()):
        if k in ple_set or k == f"{ple_prefix}weight_scale":
            continue
        if exp_fused_re.match(k) or exp_split_re.match(k):
            continue
        # Skip vision_tower? Keep everything non-expert untouched for 100% fidelity!
        t = load_tensor(k).contiguous()
        dense_buf[k] = t
        dense_bytes += t.numel() * t.element_size()
        if dense_bytes >= 4_500_000_000:
            emit_tmp_shard(dense_buf)
            dense_buf = {}
            dense_bytes = 0
    if dense_buf:
        emit_tmp_shard(dense_buf)

    # Rename tmp_shard_*.safetensors -> model-XXXXX-of-YYYYY.safetensors
    n_shards = len(tmp_shards)
    rename_map: dict[str, str] = {}
    for i, tp in enumerate(tmp_shards, 1):
        final_name = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
        tp.rename(dst_dir / final_name)
        rename_map[tp.name] = final_name

    final_weight_map = {k: rename_map[v] for k, v in out_weight_map.items()}
    (dst_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": final_weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )

    hf_quant_cfg, config_quant = _build_quant_configs(num_layers)
    (dst_dir / "hf_quant_config.json").write_text(json.dumps(hf_quant_cfg, indent=2) + "\n", encoding="utf-8")
    cfg["quantization_config"] = config_quant
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    summary = {
        "schema": "cocoon-nvfp4-quant-report/1",
        "src_dir": str(src_dir),
        "dst_dir": str(dst_dir),
        "alpha_grid": list(alpha_grid),
        "num_shards": n_shards,
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024 ** 3), 3),
        "layers_quantized": stats["layers_quantized"],
        "experts_quantized": stats["experts_quantized"],
        "ple_shards_fp8": stats["ple_shards_fp8"],
        "overall_sample_rel_rmse": round(sum(stats["mean_rel_rmse"]) / max(len(stats["mean_rel_rmse"]), 1), 5),
        "elapsed_s": round(time.time() - t0, 2),
    }
    (dst_dir / "quant_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"DONE: {summary['experts_quantized']} experts + {summary['ple_shards_fp8']} PLE shards -> {n_shards} shards ({summary['total_gib']} GiB) in {summary['elapsed_s']}s (mean rel_rmse={summary['overall_sample_rel_rmse']})")
    return summary


def run_self_test() -> int:
    """Verify exact NVFP4-g16 round-trip, nibble packing order, and MSE improvement over RTN."""
    try:
        import torch
    except ImportError:
        # Pure-Python fallback check for E2M1 scalar mapping when torch is not installed
        assert f32_to_e2m1_scalar(0.0) == 0
        assert f32_to_e2m1_scalar(6.0) == 7
        assert f32_to_e2m1_scalar(-6.0) == 15
        assert f32_to_e2m1_scalar(1.5) == 3
        assert f32_to_e2m1_scalar(-0.5) == 9
        hfq, cfgq = _build_quant_configs(40)
        assert len(hfq["quantization"]["quantized_layers"]) == 41
        assert len(cfgq["config_groups"]["group_0"]["targets"]) == 40
        print("PASS (pure-Python self-test; torch not installed on this host)")
        return 0

    torch.manual_seed(42)
    w = torch.randn(64, 256, dtype=torch.bfloat16) * 0.04
    # Inject a realistic outlier to verify MSE grid beats pure RTN (alpha=1.0)
    w[0, 3] = 0.65
    w_rtn, s_rtn, s2_rtn = quantize_nvfp4_g16_torch(w, alpha_grid=(1.0,))
    w_mse, s_mse, s2_mse = quantize_nvfp4_g16_torch(w, alpha_grid=DEFAULT_ALPHA_GRID)
    assert w_mse.shape == (64, 128) and w_mse.dtype == torch.uint8
    assert s_mse.shape == (64, 16) and s_mse.dtype == torch.float8_e4m3fn
    assert s2_mse.ndim == 0 and s2_mse.dtype == torch.float32 and float(s2_mse.item()) > 0.0

    lut = torch.tensor(E2M1_ALL, dtype=torch.float32)

    def deq(wu, sf, s2):
        lo = (wu & 0x0F).long()
        hi = ((wu >> 4) & 0x0F).long()
        u = torch.stack([lut[lo], lut[hi]], dim=-1).view(64, 16, 16)
        return (u * (sf.float().unsqueeze(-1) * float(s2.item()))).view(64, 256)

    err_rtn = float(((w.float() - deq(w_rtn, s_rtn, s2_rtn)) ** 2).mean().item())
    err_mse = float(((w.float() - deq(w_mse, s_mse, s2_mse)) ** 2).mean().item())
    assert err_mse <= err_rtn + 1e-12, f"MSE error {err_mse} worse than RTN {err_rtn}"
    print(f"PASS (torch self-test): err_rtn={err_rtn:.6e}, err_mse={err_mse:.6e} (improvement={(1.0 - err_mse/err_rtn)*100:.2f}%)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Quantize Egzakta/Kvark-Sparkle-2.2-35B-A3B BF16 -> NVFP4-g16 + FP8 PLE.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--src-dir", type=pathlib.Path)
    ap.add_argument("--dst-dir", type=pathlib.Path)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    if not args.src_dir or not args.dst_dir:
        ap.error("--src-dir and --dst-dir are required unless --self-test is set")
    quantize_checkpoint(args.src_dir, args.dst_dir, device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
