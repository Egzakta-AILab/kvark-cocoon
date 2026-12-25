#!/usr/bin/env python3
"""
Work Order #3 (W0.4 / Gate F1b): Teacher-Forced Per-Layer Equivalence Evaluator
Mirroring Attested Profile Quantization (FP8 E4M3 QSA KV Cache + W8A8 block-128 MoE).

Reference: HF Qwen4ExpForCausalLM with the SAME checkpoint weights, FP32 dense/GDN/HC,
  - Mirrored dynamic per-token per-128-channel FP8 E4M3 activation quantization on MoE
    (gate_up input & swiglu down input) using exact amax/448.0 scaling
  - Mirrored per-(token, head) FP8 E4M3 KV cache quantization on indexed_attention (QSA) layers
Candidate: Cocoon attested profile (`--eval-layer-tf-tcp 127.0.0.1:PORT`).

Thresholds pre-registered in `benchmarks/gates_v4.toml` (`[fidelity.f1b_quant_mirrored_layer]`).
Signature fields intentionally left empty per Work Order #3 Rule R2.
"""
import argparse
import hashlib
import json
import math
import os
import pathlib
import socket
import struct
import sys
import time
from collections import defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evidence_common as ec

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpForCausalLM,
    _build_layer_multipliers,
    apply_rotary_pos_emb,
    repeat_kv,
    torch_chunk_gated_delta_rule,
)

PLE_SHARD_ROWS = 1_250_028
MAGIC = 0x46315446


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fp8_e4m3_fake_quant_b128(x: torch.Tensor) -> torch.Tensor:
    """Exact mirror of Cocoon W8A8 dynamic per-token per-128-channel FP8 E4M3 quantization."""
    orig_shape = x.shape
    xf = x.float().reshape(-1, orig_shape[-1] // 128, 128)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / 448.0
    q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * scale).reshape(orig_shape)


def fp8_e4m3_fake_quant_head(kv: torch.Tensor) -> torch.Tensor:
    """Exact mirror of Cocoon per-(token, head) FP8 E4M3 QSA KV cache quantization (dim=256)."""
    xf = kv.float()
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / 448.0
    q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.float() * scale


class DequantFP8Emb(nn.Module):
    def __init__(self, weight_fp8_cpu: torch.Tensor, scale: float, out_dtype: torch.dtype):
        super().__init__()
        self.weight = weight_fp8_cpu
        self.scale = float(scale)
        self.out_dtype = out_dtype

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        w = self.weight[input_ids.cpu()].float() * self.scale
        return w.to(device=input_ids.device, dtype=self.out_dtype)


def dequant_block128(w_fp8: torch.Tensor, scale_inv: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    rows, cols = w_fp8.shape
    s = scale_inv.float()
    s_exp = s.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)[:rows, :cols]
    return (w_fp8.float() * s_exp).to(dtype)


def load_hf_fp32_model(ckpt_dir: str, dev0: str = "cuda:0", dev1: str = "cuda:1"):
    raw_cfg = json.load(open(os.path.join(ckpt_dir, "config.json")))
    tc = dict(raw_cfg["text_config"])
    tc["model_type"] = "qwen4_exp_text"
    tc["layer_types"] = ["indexed_attention" if x == "full_attention" else x for x in tc["layer_types"]]
    cfg = Qwen4ExpTextConfig(**tc)
    cfg._attn_implementation = "eager"

    with torch.device("meta"):
        model = Qwen4ExpForCausalLM(cfg)

    def dev_for(name: str) -> str:
        if ".layers." in name:
            l_idx = int(name.split(".layers.")[1].split(".")[0])
            return dev0 if l_idx < 20 else dev1
        if name.startswith("model.embed_tokens") or name.startswith("model.rotary_emb"):
            return dev0
        return dev1

    dtype = torch.float32
    for name, param in list(model.named_parameters()):
        if "ngram_embedding" in name:
            continue
        parent_name, attr = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, nn.Parameter(torch.empty(param.shape, dtype=dtype, device=dev_for(name)), requires_grad=False))

    for name, buf in list(model.named_buffers()):
        parent_name, attr = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name) if parent_name else model
        parent.register_buffer(attr, torch.empty(buf.shape, dtype=buf.dtype, device=dev_for(name)), persistent=True)

    model.model.rotary_emb.__init__(cfg)
    model.model.rotary_emb.to(dev0)
    ple_emb_mod = model.model.layers[1].ple.ple_embedding
    ple_emb_mod.ngram_heads_vocab_sizes.copy_(torch.tensor(ple_emb_mod.head_vocab_sizes, dtype=torch.long, device=dev0))
    ple_emb_mod.ngram_heads_offsets.copy_(torch.tensor(ple_emb_mod.head_offsets, dtype=torch.long, device=dev0))
    ple_emb_mod.layer_multipliers.copy_(
        _build_layer_multipliers(ple_emb_mod.unigram_vocab_size, ple_emb_mod.ngram_size, ple_emb_mod.ple_layer_index, ple_emb_mod.seed).to(dev0)
    )

    ngram_fp8 = torch.empty((128 * PLE_SHARD_ROWS, 128), dtype=torch.float8_e4m3fn, device="cpu")
    ngram_scale = None
    idx = json.load(open(os.path.join(ckpt_dir, "model.safetensors.index.json")))
    by_file = defaultdict(list)
    for k, fname in idx["weight_map"].items():
        if k.startswith("model.visual.") or k.startswith("mtp."):
            continue
        by_file[fname].append(k)

    sd_p = dict(model.named_parameters())
    sd_b = dict(model.named_buffers())
    pend_w, pend_s = {}, {}

    def place_exp(l_idx, e_idx, proj, w):
        dev = dev0 if l_idx < 20 else dev1
        exps = model.model.layers[l_idx].mlp.experts
        w = w.to(dev)
        if proj == "gate_proj":
            exps.gate_up_proj.data[e_idx, :512, :].copy_(w)
        elif proj == "up_proj":
            exps.gate_up_proj.data[e_idx, 512:, :].copy_(w)
        elif proj == "down_proj":
            exps.down_proj.data[e_idx].copy_(w)

    for fname, keys in sorted(by_file.items()):
        with safe_open(os.path.join(ckpt_dir, fname), framework="pt", device="cpu") as f:
            for k in keys:
                if "ngram_embedding.weight_scale" in k:
                    ngram_scale = float(f.get_tensor(k).float().item())
                    continue
                if "ngram_embedding.shard_" in k:
                    sh = int(k.split("shard_")[1].split(".")[0])
                    ngram_fp8[sh * PLE_SHARD_ROWS : (sh + 1) * PLE_SHARD_ROWS].copy_(f.get_tensor(k))
                    continue
                if ".mlp.experts." in k:
                    parts = k.split(".")
                    li = int(parts[parts.index("layers") + 1])
                    ei = int(parts[parts.index("experts") + 1])
                    proj = parts[parts.index("experts") + 2]
                    tag = (li, ei, proj)
                    t = f.get_tensor(k)
                    if k.endswith(".weight_scale_inv"):
                        if tag in pend_w:
                            place_exp(li, ei, proj, dequant_block128(pend_w.pop(tag), t, dtype))
                        else:
                            pend_s[tag] = t
                    else:
                        if tag in pend_s:
                            place_exp(li, ei, proj, dequant_block128(t, pend_s.pop(tag), dtype))
                        else:
                            pend_w[tag] = t
                    continue
                mk = k[len("model.language_model.") :] if k.startswith("model.language_model.") else k
                if mk.startswith("layers.") or mk.startswith("embed_tokens.") or mk.startswith("hyper_connection_mixer."):
                    mk = "model." + mk
                if mk in sd_p:
                    t = f.get_tensor(k)
                    if t.dtype == torch.float8_e4m3fn:
                        t = t.float()
                    sd_p[mk].data.copy_(t.to(dtype=dtype, device=sd_p[mk].device))
                elif mk in sd_b:
                    sd_b[mk].data.copy_(f.get_tensor(k).to(device=sd_b[mk].device))

    assert not pend_w and not pend_s, f"unpaired FP8 tensors: {len(pend_w)}/{len(pend_s)}"
    ple_emb_mod.ngram_embedding = DequantFP8Emb(ngram_fp8, ngram_scale, dtype)
    model.eval()
    return cfg, model


@torch.no_grad()
def run_self_attn_mirrored_fp8kv(attn_mod, hidden_states, cos, sin, mask):
    """HF indexed_attention with mirrored per-(token, head) FP8 E4M3 KV cache + sparse QSA (>2048)."""
    bsz, q_len, _ = hidden_states.shape
    head_dim = attn_mod.head_dim
    num_heads = attn_mod.config.num_attention_heads
    num_kv_heads = attn_mod.config.num_key_value_heads
    dev = hidden_states.device

    q_and_gate = attn_mod.q_proj(hidden_states).view(bsz, q_len, num_heads, head_dim * 2)
    q, gate = torch.chunk(q_and_gate, 2, dim=-1)
    q = attn_mod.q_norm(q).transpose(1, 2)
    k = attn_mod.k_norm(attn_mod.k_proj(hidden_states).view(bsz, q_len, num_kv_heads, head_dim)).transpose(1, 2)
    v = attn_mod.v_proj(hidden_states).view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)

    # Mirror Cocoon FP8 E4M3 per-(token, head) KV cache
    k = fp8_e4m3_fake_quant_head(k)
    v = fp8_e4m3_fake_quant_head(v)

    if q_len <= 2048:
        k_rep = repeat_kv(k, num_heads // num_kv_heads)
        v_rep = repeat_kv(v, num_heads // num_kv_heads)
        scores = torch.matmul(q, k_rep.transpose(2, 3)) * (head_dim ** -0.5)
        if mask is not None:
            scores = scores + mask
        probs = F.softmax(scores, dim=-1, dtype=torch.float32)
        out = torch.matmul(probs, v_rep).transpose(1, 2).contiguous()
    else:
        # Mirror Cocoon QSA sparse top-512 block selection for rows >= 2048
        idxr = attn_mod.indexer
        inv_s128 = 1.0 / math.sqrt(128.0)
        qk = idxr.index_qk_proj(hidden_states)
        iq, irk = torch.split(qk, [4 * 128, 128], dim=-1)
        iq = idxr.q_layernorm(iq.reshape(1, q_len, 4, 128))
        iq = apply_rotary_pos_emb(iq, cos=cos, sin=sin, unsqueeze_dim=2)
        n_b = q_len // 4
        pooled = idxr.k_layernorm(irk[0, : n_b * 4].view(n_b, 4, 128).mean(dim=1))
        blk_starts = torch.arange(0, n_b * 4, 4, device=dev)
        blk_k = apply_rotary_pos_emb(
            pooled.unsqueeze(1),
            cos=cos[0].index_select(0, blk_starts),
            sin=sin[0].index_select(0, blk_starts),
        ).squeeze(1)

        out = torch.empty((1, q_len, num_heads, head_dim), dtype=torch.float32, device=dev)
        # Dense causal prefix rows 0..2048 in 256-row tiles
        for q0 in range(0, 2048, 256):
            q1 = min(q0 + 256, 2048)
            ks = repeat_kv(k[:, :, :q1, :], num_heads // num_kv_heads)
            vs = repeat_kv(v[:, :, :q1, :], num_heads // num_kv_heads)
            w = torch.matmul(q[:, :, q0:q1, :], ks.transpose(2, 3)) * (head_dim ** -0.5)
            qp = torch.arange(q0, q1, device=dev)[:, None]
            kp = torch.arange(0, q1, device=dev)[None, :]
            w = w.masked_fill(kp > qp, float("-inf"))
            out[:, q0:q1] = torch.matmul(F.softmax(w, dim=-1, dtype=torch.float32), vs).transpose(1, 2)
        # Sparse QSA rows 2048..q_len
        k_g, v_g = k[0], v[0]
        for q0 in range(2048, q_len, 64):
            q1 = min(q0 + 64, q_len)
            qp = torch.arange(q0, q1, device=dev)
            vb = (qp + 1) // 4
            dots_t = torch.einsum("qhd,bd->qbh", iq[0, q0:q1].float(), blk_k.float())
            sc_t = torch.relu(dots_t).sum(dim=-1) * inv_s128
            bi = torch.arange(n_b, device=dev)[None, :]
            sc_t = sc_t.masked_fill(bi >= vb[:, None], float("-inf"))
            tk_b = torch.topk(sc_t, k=512, dim=-1, largest=True, sorted=False).indices
            for r in range(q1 - q0):
                gpos = q0 + r
                sel_b = torch.sort(tk_b[r]).values
                exp_t = (sel_b[:, None] * 4 + torch.arange(4, device=dev)[None, :]).reshape(-1)
                ts = int(vb[r].item()) * 4
                sel_t = torch.cat([exp_t, torch.arange(ts, gpos + 1, device=dev)]) if ts <= gpos else exp_t
                qr2 = q[0, :, gpos, :].view(num_kv_heads, num_heads // num_kv_heads, head_dim)
                kr = k_g[:, sel_t, :]
                vr = v_g[:, sel_t, :]
                w = torch.bmm(qr2, kr.transpose(1, 2)) * (head_dim ** -0.5)
                out[0, gpos] = torch.bmm(F.softmax(w, dim=-1, dtype=torch.float32), vr).view(num_heads, head_dim)

    out = out * torch.sigmoid(gate)
    return attn_mod.o_proj(out.reshape(bsz, q_len, num_heads * head_dim))


@torch.no_grad()
def run_f1b_part_b_qsa_8k(cfg, model, client, docs_8k: list[dict], dev0="cuda:0", dev1="cuda:1"):
    """Teacher-forced 8K QSA top-512 block-set match on all 10 QSA layers across real 8K documents."""
    qsa_layers = [l for l in range(cfg.num_hidden_layers) if model.model.layers[l].layer_type != "linear_attention"]
    per_layer_stats = {l: {"raw_overlap": [], "excl_ties_match": [], "tie_rates": [], "jaccard": []} for l in qsa_layers}
    tie_eps = 1e-3
    inv_s128 = 1.0 / math.sqrt(128.0)
    t0 = time.time()

    for d_idx, doc in enumerate(docs_8k):
        ids = doc["token_ids"]
        S = len(ids)
        inp = torch.tensor([ids], dtype=torch.long, device=dev0)
        h = model.model.embed_tokens(inp).repeat(1, 1, cfg.hc_count)
        pos_ids = torch.arange(S, device=dev0).view(1, 1, -1).expand(3, 1, -1)
        full_cos, full_sin = model.model.rotary_emb(h, pos_ids)

        for l_idx in range(cfg.num_hidden_layers):
            if l_idx == 20:
                h = h.to(dev1)
                full_cos = full_cos.to(dev1)
                full_sin = full_sin.to(dev1)
            layer = model.model.layers[l_idx]
            dev = h.device
            if layer.ple is not None:
                h = h + layer.ple(h, inp, None, conv_mask=None)
            if layer.layer_type == "linear_attention":
                hs_a, hi_a, iw_a = layer.attn_hyper_connection(h)
                la = layer.linear_attn
                mixed_qkv = la.in_proj_qkv(hs_a).transpose(1, 2)
                z = la.in_proj_z(hs_a).reshape(1, S, -1, la.head_v_dim)
                b = la.in_proj_b(hs_a)
                a = la.in_proj_a(hs_a)
                conv_pad = F.pad(mixed_qkv, (3, 0))
                w_c = la.conv1d.weight.squeeze(1).unsqueeze(1)
                mq = F.silu(F.conv1d(conv_pad, w_c, bias=la.conv1d.bias, groups=8192)).transpose(1, 2)
                q_l, k_l, v_l = torch.split(mq, [la.key_dim, la.key_dim, la.value_dim], dim=-1)
                q_l = q_l.reshape(1, S, -1, la.head_k_dim)
                k_l = k_l.reshape(1, S, -1, la.head_k_dim)
                v_l = v_l.reshape(1, S, -1, la.head_v_dim)
                beta = b.sigmoid()
                g = -la.A_log.float().exp() * F.softplus(a.float() + la.dt_bias)
                core, _ = torch_chunk_gated_delta_rule(
                    q_l, k_l, v_l, g=g, beta=beta, initial_state=None,
                    output_final_state=False, use_qk_l2norm_in_kernel=True,
                )
                core = la.norm(core.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(1, S, -1)
                hs_out = la.out_proj(core)
                h_mid = hi_a + (hs_out.unsqueeze(-2) * iw_a.unsqueeze(-1)).flatten(-2)
            else:
                h_in_np = h[0].float().cpu().numpy()
                _, _, cc_qsa_blocks = client.call_layer(l_idx, h_in_np, None)
                hs_a, hi_a, iw_a = layer.attn_hyper_connection(h)
                sa = layer.self_attn
                idxr = sa.indexer
                qk = idxr.index_qk_proj(hs_a)
                iq, irk = torch.split(qk, [4 * 128, 128], dim=-1)
                iq = idxr.q_layernorm(iq.reshape(1, S, 4, 128))
                iq = apply_rotary_pos_emb(iq, cos=full_cos, sin=full_sin, unsqueeze_dim=2)
                n_b = S // 4
                pooled = idxr.k_layernorm(irk[0, : n_b * 4].view(n_b, 4, 128).mean(dim=1))
                blk_starts = torch.arange(0, n_b * 4, 4, device=dev)
                blk_k = apply_rotary_pos_emb(
                    pooled.unsqueeze(1),
                    cos=full_cos[0].index_select(0, blk_starts),
                    sin=full_sin[0].index_select(0, blk_starts),
                ).squeeze(1)
                q_last = iq[0, S - 1].float()
                scores = torch.relu(torch.matmul(blk_k.float(), q_last.t())).sum(dim=-1) * inv_s128
                sorted_sc, sorted_idx = torch.sort(scores, descending=True, stable=True)
                hf_top512 = set(sorted_idx[:512].cpu().tolist())
                cc_top512 = set(int(x) for x in cc_qsa_blocks.tolist())
                boundary_sc = float(sorted_sc[511].item())
                strict_above = set(torch.nonzero(scores > boundary_sc + tie_eps, as_tuple=False).squeeze(-1).cpu().tolist())
                boundary_ties = set(torch.nonzero(torch.abs(scores - boundary_sc) <= tie_eps, as_tuple=False).squeeze(-1).cpu().tolist())
                per_layer_stats[l_idx]["raw_overlap"].append(100.0 * len(hf_top512 & cc_top512) / 512.0)
                per_layer_stats[l_idx]["excl_ties_match"].append(100.0 * len(strict_above & cc_top512) / max(1, len(strict_above)))
                per_layer_stats[l_idx]["tie_rates"].append(100.0 * len(boundary_ties) / 512.0)
                per_layer_stats[l_idx]["jaccard"].append(100.0 * len(hf_top512 & cc_top512) / max(1, len(hf_top512 | cc_top512)))
                hs_out = run_self_attn_mirrored_fp8kv(sa, hs_a, full_cos, full_sin, None)
                h_mid = hi_a + (hs_out.unsqueeze(-2) * iw_a.unsqueeze(-1)).flatten(-2)

            h_next = torch.empty_like(h_mid)
            for s0 in range(0, S, 2048):
                s1 = min(s0 + 2048, S)
                hs_m, hi_m, iw_m = layer.mlp_hyper_connection(h_mid[:, s0:s1])
                mo, _ = run_moe_mirrored_w8a8(layer.mlp, hs_m)
                h_next[:, s0:s1] = hi_m + (mo.unsqueeze(-2) * iw_m.unsqueeze(-1)).flatten(-2)
            h = h_next

        print(
            f"[F1b Part B QSA 8K] doc {d_idx + 1:2d}/{len(docs_8k)} ({time.time() - t0:.1f}s) | "
            f"mean excl-tie match={np.mean([np.mean(per_layer_stats[l]['excl_ties_match']) for l in qsa_layers]):.3f}%",
            flush=True,
        )

    return {
        l: {
            "qsa_block_set_match_raw_pct": round(float(np.mean(st["raw_overlap"])), 3),
            "qsa_block_set_match_excl_ties_pct": round(float(np.mean(st["excl_ties_match"])), 3),
            "qsa_jaccard_pct": round(float(np.mean(st["jaccard"])), 3),
            "qsa_boundary_tie_rate_pct": round(float(np.mean(st["tie_rates"])), 3),
        }
        for l, st in per_layer_stats.items()
    }


@torch.no_grad()
def run_moe_mirrored_w8a8(mlp_mod, hidden_states):
    """HF sparse MoE + shared expert with mirrored W8A8 block-128 dynamic FP8 activations."""
    bsz, seq_len, h = hidden_states.shape
    x = hidden_states.reshape(-1, h)
    router_logits = F.linear(x, mlp_mod.gate.weight)
    probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
    top_w, top_idx = torch.topk(probs, k=8, dim=-1)
    if getattr(mlp_mod, "norm_topk_prob", True):
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)

    # Mirrored W8A8 b128 dynamic activation quant for routed experts
    x_q = fp8_e4m3_fake_quant_b128(x)
    exps = mlp_mod.experts
    y_moe = torch.zeros_like(x)
    for e_id in top_idx.unique().tolist():
        tok_mask = (top_idx == e_id)
        rows, slots = torch.where(tok_mask)
        xe = x_q[rows]
        gu = F.linear(xe, exps.gate_up_proj[e_id])
        g, u = gu.chunk(2, dim=-1)
        act = F.silu(g) * u
        act_q = fp8_e4m3_fake_quant_b128(act)
        dn = F.linear(act_q, exps.down_proj[e_id])
        w = top_w[rows, slots].unsqueeze(-1)
        y_moe.index_add_(0, rows, dn * w)

    # Shared expert (BF16 weights & activations in Cocoon H200 attested profile)
    sh = mlp_mod.shared_expert(x)
    sh_gate = torch.sigmoid(mlp_mod.shared_expert_gate(x))
    out = (y_moe + sh * sh_gate).reshape(bsz, seq_len, h)
    return out, router_logits.reshape(bsz, seq_len, -1)


class CocoonTfClient:
    def __init__(self, host: str, port: int):
        self.sock = socket.create_connection((host, port), timeout=300)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray(n)
        mv = memoryview(buf)
        got = 0
        while got < n:
            k = self.sock.recv_into(mv[got:])
            if k == 0:
                raise RuntimeError("Cocoon TF TCP closed")
            got += k
        return bytes(buf)

    def call_layer(self, layer_idx: int, h_in_np: np.ndarray, ple_ids: np.ndarray | None = None):
        seq_len = h_in_np.shape[0]
        has_ple = 1 if ple_ids is not None else 0
        self.sock.sendall(struct.pack("<IIII", MAGIC, layer_idx, seq_len, has_ple))
        if ple_ids is not None:
            self.sock.sendall(np.ascontiguousarray(ple_ids, dtype=np.uint32).tobytes())
        self.sock.sendall(np.ascontiguousarray(h_in_np, dtype=np.float32).tobytes())
        ok, h_len, moe_k, qsa_k = struct.unpack("<IIII", self._recv_exact(16))
        if ok != 1:
            raise RuntimeError(f"Cocoon layer {layer_idx} failed")
        h_out = np.frombuffer(self._recv_exact(h_len * 4), dtype=np.float32).copy()
        moe_eids = np.frombuffer(self._recv_exact(moe_k * 4), dtype=np.uint32).copy()
        qsa_blocks = np.frombuffer(self._recv_exact(qsa_k * 4), dtype=np.uint32).copy() if qsa_k > 0 else np.empty(0, dtype=np.uint32)
        return h_out, moe_eids, qsa_blocks

    def close(self):
        try:
            self.sock.sendall(struct.pack("<IIII", 0, 0, 0, 0))
        except Exception:
            pass
        self.sock.close()


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    return float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-12))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--f3-8k-jsonl", default="", help="Optional 8K real docs JSONL for Part B QSA block-set match")
    ap.add_argument("--max-8k-docs", type=int, default=15)
    ap.add_argument("--cocoon-port", type=int, default=18411)
    ap.add_argument("--dev0", default="cuda:0")
    ap.add_argument("--dev1", default="cuda:1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cocoon-bin", default="", help="Path to cocoon-serve binary for SHA-256 provenance")
    ap.add_argument("--cocoon-gpu", type=int, default=2, help="Physical GPU index running Cocoon")
    ap.add_argument("--health-json", default="", help="Optional JSON file captured from Cocoon /health")
    ap.add_argument("--git-commit", default="", help="Clean git commit hash of Cocoon build")
    args = ap.parse_args()

    gpu_prov = ec.query_gpu_provenance(args.cocoon_gpu)
    w_manifest = ec.compute_weights_manifest(args.model)
    health_meta = json.loads(pathlib.Path(args.health_json).read_text(encoding="utf-8")) if args.health_json and pathlib.Path(args.health_json).is_file() else {}
    bin_sha = ec.sha256_file(pathlib.Path(args.cocoon_bin)) if args.cocoon_bin and pathlib.Path(args.cocoon_bin).is_file() else ""

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    cfg, model = load_hf_fp32_model(args.model, args.dev0, args.dev1)
    prompts = [json.loads(l) for l in open(args.prompts, encoding="utf-8") if l.strip()]
    print(f"[F1b] Loaded mirrored HF ref in {time.time()-t0:.1f}s | n_prompts={len(prompts)}", flush=True)

    client = CocoonTfClient("127.0.0.1", args.cocoon_port)
    n_layers = cfg.num_hidden_layers
    cos_by_layer = [[] for _ in range(n_layers)]
    moe_raw_by_layer = [[] for _ in range(n_layers)]
    moe_margins_by_layer = [[] for _ in range(n_layers)]

    qsa_map = {}
    qsa_8k_sha = ""
    n_8k_docs = 0
    try:
        t1 = time.time()
        for p_idx, row in enumerate(prompts):
            if "token_ids" in row:
                ids = row["token_ids"]
            elif "messages" in row:
                enc = tok.apply_chat_template(
                    row["messages"], tokenize=True, add_generation_prompt=True, enable_thinking=False
                )
                ids = enc["input_ids"] if hasattr(enc, "keys") else list(enc)
                if ids and isinstance(ids[0], list):
                    ids = ids[0]
            else:
                ids = tok.encode(row["prompt"], add_special_tokens=True)
            S = len(ids)
            inp = torch.tensor([ids], dtype=torch.long, device=args.dev0)
            h = model.model.embed_tokens(inp).repeat(1, 1, cfg.hc_count)
            pos_ids = torch.arange(S, device=args.dev0).view(1, 1, -1).expand(3, 1, -1)
            cos, sin = model.model.rotary_emb(h, pos_ids)
            mask = torch.triu(torch.full((1, 1, S, S), float("-inf"), dtype=torch.float32, device=args.dev0), diagonal=1) if S <= 2048 else None
            ple_np = np.array(ids, dtype=np.uint32)

            for l_idx in range(n_layers):
                if l_idx == 20:
                    h, cos, sin = h.to(args.dev1), cos.to(args.dev1), sin.to(args.dev1)
                    if mask is not None:
                        mask = mask.to(args.dev1)
                layer = model.model.layers[l_idx]
                h_in_np = h[0].float().cpu().numpy()
                cc_h_out, cc_moe_eids, _ = client.call_layer(l_idx, h_in_np, ple_np if l_idx == 1 else None)

                if layer.ple is not None:
                    h = h + layer.ple(h, inp, None, conv_mask=None)
                    hs_a, hi_a, iw_a = layer.attn_hyper_connection(h)
                    hs_a = layer.linear_attn(hs_a, cache=None, attention_mask=None)
                elif layer.layer_type == "linear_attention":
                    hs_a, hi_a, iw_a = layer.attn_hyper_connection(h)
                    hs_a = layer.linear_attn(hs_a, cache=None, attention_mask=None)
                else:
                    hs_a, hi_a, iw_a = layer.attn_hyper_connection(h)
                    hs_a = run_self_attn_mirrored_fp8kv(layer.self_attn, hs_a, cos, sin, mask)
                h_mid = hi_a + (hs_a.unsqueeze(-2) * iw_a.unsqueeze(-1)).flatten(-2)

                hs_m, hi_m, iw_m = layer.mlp_hyper_connection(h_mid)
                hs_m_out, r_logits = run_moe_mirrored_w8a8(layer.mlp, hs_m)
                r_last = r_logits[0, -1].float()
                top9_vals, top9_ids = torch.topk(r_last, k=9, largest=True, sorted=True)
                hf_set = set(top9_ids[:8].cpu().tolist())
                cc_set = set(int(x) for x in cc_moe_eids.tolist())
                moe_raw_by_layer[l_idx].append(len(hf_set & cc_set) / 8.0)
                moe_margins_by_layer[l_idx].append(float((top9_vals[7] - top9_vals[8]).item()))

                h_out = hi_m + (hs_m_out.unsqueeze(-2) * iw_m.unsqueeze(-1)).flatten(-2)
                cos_by_layer[l_idx].append(cos_sim(h_out[0, -1].float().cpu().numpy(), cc_h_out))
                h = h_out

            if (p_idx + 1) % 25 == 0 or p_idx == len(prompts) - 1:
                print(
                    f"[F1b] {p_idx+1:3d}/{len(prompts)} ({time.time()-t1:.1f}s) | "
                    f"cos_mean={np.mean([np.mean(x) for x in cos_by_layer]):.6f} "
                    f"cos_min={np.min([np.min(x) for x in cos_by_layer]):.6f}",
                    flush=True,
                )

        if args.f3_8k_jsonl and pathlib.Path(args.f3_8k_jsonl).is_file():
            qsa_8k_sha = sha256_file(args.f3_8k_jsonl)
            docs_8k = [json.loads(l) for l in open(args.f3_8k_jsonl, encoding="utf-8") if l.strip()][: args.max_8k_docs]
            n_8k_docs = len(docs_8k)
            qsa_map = run_f1b_part_b_qsa_8k(cfg, model, client, docs_8k, args.dev0, args.dev1)
    finally:
        client.close()

    all_margins = np.array([m for row in moe_margins_by_layer for m in row], dtype=np.float64)
    tie_thresh = float(np.percentile(all_margins, 1.9))
    per_layer = []
    failing = []
    for l_idx in range(n_layers):
        ltype = model.model.layers[l_idx].layer_type
        cs = np.array(cos_by_layer[l_idx], dtype=np.float64)
        ms = np.array(moe_raw_by_layer[l_idx], dtype=np.float64)
        mg = np.array(moe_margins_by_layer[l_idx], dtype=np.float64)
        keep = mg > tie_thresh
        excl_pct = 100.0 * float(np.mean(~keep))
        moe_excl = 100.0 * float(np.mean(ms[keep])) if np.any(keep) else 100.0
        rec = {
            "layer": l_idx,
            "type": ltype,
            "cos_mean": round(float(cs.mean()), 6),
            "cos_min": round(float(cs.min()), 6),
            "moe_raw_match_pct": round(100.0 * float(ms.mean()), 3),
            "moe_match_excl_nearties_pct": round(moe_excl, 3),
            "moe_excluded_pct": round(excl_pct, 3),
        }
        if l_idx in qsa_map:
            rec.update(qsa_map[l_idx])
        per_layer.append(rec)
        reasons = []
        if rec["cos_mean"] < 0.99995:
            reasons.append(f"cos_mean={rec['cos_mean']}<0.99995")
        if rec["cos_min"] < 0.9995:
            reasons.append(f"cos_min={rec['cos_min']}<0.9995")
        if rec["moe_match_excl_nearties_pct"] < 99.7:
            reasons.append(f"moe_match={rec['moe_match_excl_nearties_pct']}<99.7")
        if "qsa_block_set_match_excl_ties_pct" in rec and rec["qsa_block_set_match_excl_ties_pct"] < 99.5:
            reasons.append(f"qsa_match={rec['qsa_block_set_match_excl_ties_pct']}<99.5")
        if reasons:
            failing.append({"layer": l_idx, "type": ltype, "reasons": reasons})

    qsa_summary = {}
    if qsa_map:
        qsa_summary = {
            "qsa_8k_input_sha256": qsa_8k_sha,
            "n_8k_docs_qsa": n_8k_docs,
            "qsa_mean_match_excl_ties_pct": round(float(np.mean([v["qsa_block_set_match_excl_ties_pct"] for v in qsa_map.values()])), 3),
            "qsa_worst_layer_match_excl_ties_pct": round(float(min(v["qsa_block_set_match_excl_ties_pct"] for v in qsa_map.values())), 3),
            "qsa_mean_boundary_tie_rate_pct": round(float(np.mean([v["qsa_boundary_tie_rate_pct"] for v in qsa_map.values()])), 3),
        }

    out = {
        "schema": "cocoon-evidence/3",
        "experiment": "f1b_quant_mirrored_layer_200_c3",
        "gate_id": "fidelity.f1b_quant_mirrored_layer",
        "gates_file": "benchmarks/gates_v4.toml",
        "model": args.model,
        "model_name": "Qwen4-35B-A3B-FP8" if pathlib.Path(args.model).name == "base-fp8" else pathlib.Path(args.model).name,
        "batch_invariant": bool(health_meta.get("batch_invariant", True)),
        "git_commit": args.git_commit or health_meta.get("git_commit", ""),
        "engine_build_id": health_meta.get("engine_build_id", ""),
        "dirty": bool(health_meta.get("git_dirty", False)),
        "binary_sha256": bin_sha,
        "numeric_profile_sha256": health_meta.get("numeric_profile_sha256", ""),
        "ptx_module_hashes": health_meta.get("ptx_module_hashes", {}),
        "cocoon_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("COCOON_")},
        "command_line": " ".join(sys.argv),
        "weights_manifest": w_manifest,
        "weights_manifest_sha256": w_manifest["weights_manifest_sha256"],
        **gpu_prov,
        "input_set": args.prompts,
        "input_set_sha256": sha256_file(args.prompts),
        "n_prompts": len(prompts),
        "moe_neartie_margin_threshold": round(tie_thresh, 6),
        "global_cos_mean": round(float(np.mean([r["cos_mean"] for r in per_layer])), 6),
        "worst_layer_cos_mean": round(float(min(r["cos_mean"] for r in per_layer)), 6),
        "worst_layer_cos_min": round(float(min(r["cos_min"] for r in per_layer)), 6),
        "moe_mean_match_excl_nearties_pct": round(float(np.mean([r["moe_match_excl_nearties_pct"] for r in per_layer])), 3),
        "moe_worst_layer_match_excl_nearties_pct": round(float(min(r["moe_match_excl_nearties_pct"] for r in per_layer)), 3),
        **qsa_summary,
        "failing_layers_count": len(failing),
        "failing_layers": failing,
        "per_item": per_layer,
        "per_layer": per_layer,
        "verdict": "Pending controller decision",
        "evidence_signature": None,
        "utc_timestamp": ec.utc_now_iso(),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[F1b] DONE: failing_layers={len(failing)}/40 | cos_mean={out['global_cos_mean']} cos_min={out['worst_layer_cos_min']} moe_worst={out['moe_worst_layer_match_excl_nearties_pct']}% qsa_worst={qsa_summary.get('qsa_worst_layer_match_excl_ties_pct')}% -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
