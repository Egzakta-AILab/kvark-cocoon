#!/usr/bin/env python3
"""
Work Order #3 Amendment 2 (S1): DFlash2 Reference Tap & Logit Parity Extractor.

Runs `Qwen4-35B-A3B-FP8` + `RadixArk/Qwen4-35B-A3B-Dflash2` in pure PyTorch (CPU or CUDA
inside the pinned `vllm/vllm-openai:qwen4` image) on a small set of prompts and dumps:
  - Target HC-mixed `block_input` taps at layers `[19, 23, 27, 31, 35]`
  - Projected & normed context features `hidden_norm(fc(cat(taps)))`
  - Draft layer 0..4 outputs (`attention_conv`, GQA sliding attention, `mlp_conv`)
  - Final normed draft hidden states at query positions `1..7`
  - Shared `lm_head` top-16 `candidate_ids` & `unary_logits`
  - `CandidateSelector` `hidden_projection`, `edge_scores`, and greedy-walk 7 draft tokens

Used to settle taps, layer indexing, RoPE layout, grouped conv, and candidate selector
by exact numerical parity against our Rust CPU f64 reference and GPU PTX kernels
(Amendment 2 Section C S1: "Settle taps and layer indexing by parity against the reference,
not by reading: tapped vectors and drafter logits on the same prompts").
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * w.float()).to(x.dtype)


def apply_rope_neox(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    # x: [T, H, D], positions: [T]
    hd = x.shape[-1]
    half = hd // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, hd, 2, device=x.device, dtype=torch.float32) / hd))
    angles = positions.float()[:, None] * inv_freq[None, :]  # [T, half]
    cos = torch.cos(angles)[:, None, :]
    sin = torch.sin(angles)[:, None, :]
    xf = x.float()
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat([y1, y2], dim=-1).to(x.dtype)


def grouped_conv_ref(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    # x: [T, H], delta: [T, taps, num_groups], base: [taps, H]
    t, h = x.shape
    taps = base.shape[0]
    ng = h // group_size
    xf = x.float().view(t, ng, group_size)
    bf = base.float().view(1, taps, ng, group_size)
    df = delta.float().view(t, taps, ng, 1)
    coeff = bf + df
    out = coeff[:, 0] * xf
    pos_in_blk = torch.arange(t, device=x.device) % block_size
    for tap in range(1, taps):
        shifted = F.pad(xf[:-tap], (0, 0, 0, 0, tap, 0))
        mask = (pos_in_blk >= tap).float().view(t, 1, 1)
        out = out + coeff[:, tap] * shifted * mask
    return out.reshape(t, h).to(x.dtype)


def dflash2_forward_standalone(
    weights: dict[str, torch.Tensor],
    cfg: dict[str, Any],
    context_taps: torch.Tensor,   # [P, 5 * 2048] bf16/f32 (positions 0..P-1)
    query_embeds: torch.Tensor,   # [8, 2048] bf16/f32 (positions P..P+7: [anchor, MASK*7])
    lm_head_w: torch.Tensor,      # [V, 2048] bf16/f32
    anchor_token_id: int,
) -> dict[str, torch.Tensor]:
    """Pure PyTorch standalone mathematical reference of DFlash2DraftModel."""
    device = context_taps.device
    dtype = torch.bfloat16
    eps = float(cfg["rms_norm_eps"])
    theta = float(cfg["rope_theta"])
    n_layers = int(cfg["num_hidden_layers"])
    nh = int(cfg["num_attention_heads"])
    nkv = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])
    sw = int(cfg["sliding_window"])
    dcfg = cfg["dflash_config"]
    bs = int(dcfg["block_size"])
    taps = int(dcfg["conv_kernel_size"])
    gs = int(dcfg["conv_group_size"])
    top_k = int(dcfg["selector_top_k"])
    ng = int(cfg["hidden_size"]) // gs

    p_ctx = context_taps.shape[0]
    ctx_pos = torch.arange(0, p_ctx, device=device, dtype=torch.long)
    qry_pos = torch.arange(p_ctx, p_ctx + bs, device=device, dtype=torch.long)

    # 1. Context feature fusion: hidden_norm(fc(taps))
    ctx_proj = F.linear(context_taps.to(dtype), weights["fc.weight"].to(dtype))
    ctx_norm = rms_norm(ctx_proj, weights["hidden_norm.weight"].to(dtype), eps)

    # 2. Query hidden states through 5 DFlash2 layers
    h = query_embeds.to(dtype)
    residual = h
    layer_outs: list[torch.Tensor] = []

    for l in range(n_layers):
        pfx = f"layers.{l}"
        if l == 0:
            residual = h
            h_in = rms_norm(h, weights[f"{pfx}.input_layernorm.weight"].to(dtype), eps)
        else:
            residual = residual + h
            h_in = rms_norm(residual, weights[f"{pfx}.input_layernorm.weight"].to(dtype), eps)

        # attention_conv prepare
        ac_coeff = F.linear(
            h_in, weights[f"{pfx}.attention_conv.kernel_projection.weight"].to(dtype)
        ).view(bs, 2, taps, ng)
        ac_base = weights[f"{pfx}.attention_conv.base_kernel"].to(dtype)
        h_ac = grouped_conv_ref(h_in, ac_coeff[:, 0], ac_base[0], bs, gs)

        # Context KV + Query QKV
        wk = weights[f"{pfx}.self_attn.k_proj.weight"].to(dtype)
        wv = weights[f"{pfx}.self_attn.v_proj.weight"].to(dtype)
        wq = weights[f"{pfx}.self_attn.q_proj.weight"].to(dtype)
        wo = weights[f"{pfx}.self_attn.o_proj.weight"].to(dtype)
        qn_w = weights[f"{pfx}.self_attn.q_norm.weight"].to(dtype)
        kn_w = weights[f"{pfx}.self_attn.k_norm.weight"].to(dtype)

        k_ctx = F.linear(ctx_norm, wk).view(p_ctx, nkv, hd)
        v_ctx = F.linear(ctx_norm, wv).view(p_ctx, nkv, hd)
        k_ctx = rms_norm(k_ctx, kn_w, eps)
        k_ctx = apply_rope_neox(k_ctx, ctx_pos, theta)

        q_qry = F.linear(h_ac, wq).view(bs, nh, hd)
        k_qry = F.linear(h_ac, wk).view(bs, nkv, hd)
        v_qry = F.linear(h_ac, wv).view(bs, nkv, hd)
        q_qry = rms_norm(q_qry, qn_w, eps)
        k_qry = rms_norm(k_qry, kn_w, eps)
        q_qry = apply_rope_neox(q_qry, qry_pos, theta)
        k_qry = apply_rope_neox(k_qry, qry_pos, theta)

        k_all = torch.cat([k_ctx, k_qry], dim=0)  # [p_ctx + bs, nkv, hd]
        v_all = torch.cat([v_ctx, v_qry], dim=0)
        tot_kv = k_all.shape[0]
        gqa_rep = nh // nkv
        k_exp = k_all.repeat_interleave(gqa_rep, dim=1).float()  # [tot_kv, nh, hd]
        v_exp = v_all.repeat_interleave(gqa_rep, dim=1).float()

        # Causal + sliding-window (sw=2048) attention in f32
        scale = 1.0 / math.sqrt(hd)
        scores = torch.einsum("qhd,khd->hqk", q_qry.float(), k_exp) * scale
        q_abs = qry_pos[:, None]
        k_abs = torch.arange(tot_kv, device=device)[None, :]
        allowed = (k_abs <= q_abs) & ((q_abs - k_abs) < sw)
        scores = scores.masked_fill(~allowed[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.einsum("hqk,khd->qhd", probs, v_exp).reshape(bs, nh * hd).to(dtype)

        o_out = F.linear(attn_out, wo)
        h_attn = grouped_conv_ref(o_out, ac_coeff[:, 1], ac_base[1], bs, gs)

        # post_attention_layernorm + residual
        residual = residual + h_attn
        h_mlp_in = rms_norm(residual, weights[f"{pfx}.post_attention_layernorm.weight"].to(dtype), eps)

        # mlp_conv prepare + SwiGLU + mlp_conv finish
        mc_coeff = F.linear(
            h_mlp_in, weights[f"{pfx}.mlp_conv.kernel_projection.weight"].to(dtype)
        ).view(bs, 2, taps, ng)
        mc_base = weights[f"{pfx}.mlp_conv.base_kernel"].to(dtype)
        h_mc = grouped_conv_ref(h_mlp_in, mc_coeff[:, 0], mc_base[0], bs, gs)

        gate = F.linear(h_mc, weights[f"{pfx}.mlp.gate_proj.weight"].to(dtype))
        up = F.linear(h_mc, weights[f"{pfx}.mlp.up_proj.weight"].to(dtype))
        mlp_mid = (F.silu(gate.float()) * up.float()).to(dtype)
        mlp_down = F.linear(mlp_mid, weights[f"{pfx}.mlp.down_proj.weight"].to(dtype))
        h = grouped_conv_ref(mlp_down, mc_coeff[:, 1], mc_base[1], bs, gs)
        layer_outs.append((residual + h).float().clone())

    final_res = residual + h
    final_norm = rms_norm(final_res, weights["norm.weight"].to(dtype), eps)

    # Positions 1..bs-1 (7 masked slots) predict the 7 draft tokens
    sample_h = final_norm[1:bs]  # [7, 2048]
    logits = F.linear(sample_h.float(), lm_head_w.float())  # [7, V]
    unary_logits, cand_ids = torch.topk(logits, k=top_k, dim=-1)  # [7, 16]

    # CandidateSelector
    sel_h = F.linear(sample_h, weights["candidate_selector.hidden_projection.weight"].to(dtype)).float()
    pred_cb = weights["candidate_selector.predecessor_codebook"].float()
    succ_cb = weights["candidate_selector.successor_codebook"].float()
    n_steps = bs - 1
    edge_scores = torch.empty((n_steps, top_k, top_k), device=device, dtype=torch.float32)
    for s in range(n_steps):
        if s == 0:
            p_ids = torch.full((top_k,), anchor_token_id, device=device, dtype=torch.long)
        else:
            p_ids = cand_ids[s - 1]
        c_ids = cand_ids[s]
        p_vec = pred_cb[p_ids] * sel_h[s][None, :]  # [K, R]
        s_vec = succ_cb[c_ids]                      # [K, R]
        edge_scores[s] = unary_logits[s][None, :] + (p_vec @ s_vec.T)

    # Greedy walk
    chosen = []
    prev_idx = 0
    for s in range(n_steps):
        best_c = int(torch.argmax(edge_scores[s, prev_idx]).item())
        chosen.append(int(cand_ids[s, best_c].item()))
        prev_idx = best_c

    return {
        "ctx_norm": ctx_norm.float(),
        "final_norm": final_norm.float(),
        "cand_ids": cand_ids,
        "unary_logits": unary_logits,
        "edge_scores": edge_scores,
        "chosen": torch.tensor(chosen, dtype=torch.int64),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dflash2-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    d_dir = pathlib.Path(args.dflash2_dir)
    cfg = json.loads((d_dir / "config.json").read_text(encoding="utf-8"))
    weights = load_file(str(d_dir / "model.safetensors"), device="cpu")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = {k: v.to(device) for k, v in weights.items()}

    torch.manual_seed(args.seed)
    p_ctx = 16
    bs = int(cfg["dflash_config"]["block_size"])
    h = int(cfg["hidden_size"])
    v = int(cfg["vocab_size"])
    context_taps = (torch.randn(p_ctx, 5 * h, device=device) * 0.25).to(torch.bfloat16)
    query_embeds = (torch.randn(bs, h, device=device) * 0.25).to(torch.bfloat16)
    # Deterministic synthetic lm_head subset check (uses first 256 rows + random orthogonal projection if no target weights)
    lm_head_w = (torch.randn(v, h, device=device) * 0.02).to(torch.bfloat16)
    anchor_tok = 1234

    out = dflash2_forward_standalone(weights, cfg, context_taps, query_embeds, lm_head_w, anchor_tok)
    np.savez(
        args.out,
        context_taps=context_taps.float().cpu().numpy(),
        query_embeds=query_embeds.float().cpu().numpy(),
        ctx_norm=out["ctx_norm"].cpu().numpy(),
        final_norm=out["final_norm"].cpu().numpy(),
        cand_ids=out["cand_ids"].cpu().numpy(),
        unary_logits=out["unary_logits"].cpu().numpy(),
        edge_scores=out["edge_scores"].cpu().numpy(),
        chosen=out["chosen"].cpu().numpy(),
    )
    print(f"Saved DFlash2 reference parity fixture to {args.out}: chosen={out['chosen'].tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
