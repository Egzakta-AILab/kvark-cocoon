# Kvark Cocoon — Model Factory (F1–F4)

Engineering guide for bringing up new model architectures cleanly, deterministically, and without duplicating per-family engine boilerplate.

---

## 1. Architecture Overview

| Layer | Component | Purpose |
|---|---|---|
| **F1 — Registry & Inspect** | `crates/cocoon-engine/model_registry.json`, `model_registry.rs`, `scripts/factory.py inspect` | Single source of truth for model family detection, tensor coverage audit, memory estimation, and fail-closed `L0`–`L3` classification without loading weight payloads. |
| **F2 — Reference Diff** | `scripts/layer_diff.py` (`capture-ref`, `compare`, `run`) | Layer-by-layer and op-by-op comparison against a reference engine on identical `token_ids` with pre-recorded tolerances (`bf16`, `fp8`, `nvfp4`) and exact first-divergence localization. |
| **F3 — Generic BlockEngine (`B1`–`B6d`) + `ShardedBlockEngine`** | `crates/cocoon-engine/src/blocks/{block_engine,sharded_engine}/` + `proofs/block_engine_{f3,b1,b2_mla_dsa,b3_gemma4,b4_nemochonk,b5_kda_lightning,b6a_mamba2,b6b_ergo_sharded,b6c_loop_glm54,b6d_kimi_k31}_safety.lean` | Executes declarative `ModelSpec` graphs assembled from reusable `blocks::*` (`moonshotai/Kimi-K3.1-Pro 2.8T` `SiTU-GLU` + `AttnRes` + full-rank KDA `g_proj` + `Gated DSA` NoPE LayerNorm indexer + `Stable LatentMoE` `routed_expert_norm` + `mxfp4-pack-quantized` + `T1` NUMA `Cartridge v2` & `T2` KKT `EXL3 H_128`, `zai-org/GLM-5.4` Loop Transformer `78 -> 106` effective slots with `loop_region_gate_1_{0,1}`, `21` full / `57` shared DSA indexers, Dual-Bank later-cycle MLA SWA `128` + Cycle-0 Top-K `2048`, and native OCP MXFP8 `1×32 UE8M0` `weight_scale_inv`, `ShardedBlockEngine` `T_8` Canonical Split-K TP + Snake EP + 8-way Vocab-Parallel, `Amazon-FMR/Ergo 1.1T` MXFP4 `32x UE8M0` + `[I, H]` `0-ULP` `ReLU²` Zero-Skip + `ErgoResidualGate` + per-expert post-RMSNorm, Mamba-2 SSM + Gated Group-RMSNorm + `0-ULP` `[I, H]` `ReLU²` Zero-Skip BF16/NVFP4 MoE + `4x` LatentMoE + `top_k <= 32` + per-tensor FP8 + quantized `lm_head`, heterogeneous `head_dim <= 512` Dense/Sliding/Sparse Indexed GQA with `v_norm`/`k_eq_v`/softcap/KV-sharing/`index_topk <= 2048`/per-layer QK-Norm/contiguous-prefix partial RoPE, Standard & NoPE Latent MLA + Decoupled DSA, Chunkwise WY-64 GDN, Gated DeltaProduct `GDP` `H <= 4`, Kimi Delta Attention `KDA`, MiniMax `Lightning Attention` + PostNorm `alpha/beta` scaled residuals, Wide Residual `W <= 8` + Parallel Shortcut MoE, Dense/Double-Wide SwiGLU/GeGLU/ReLU2/ClampedReLU2/SiTU-GLU, Gemma-4 Parallel Dense + 3D Fused GeGLU MoE, Per-Layer Embeddings `PLE`, Softmax & Grouped Sigmoid+Bias Routed MoE across BF16/FP8-b128/per-tensor FP8/NVFP4-g16/OCP MXFP4/OCP MXFP8/`EXL3 H_128`, plus native Mistral `params.json` + `tekken.json`) with streaming, continuous batching, 64-token `PagedKvPool`, zero-copy PrefixCache, lazy per-`B` CUDA Graphs, and bit-exact preemption (`PreemptedSlotRamState`). Hand-tuned flagship engines remain untouched. |
| **F4 — Pipeline & Bundle** | `scripts/factory.py run` / `bundle`, `scripts/daily_radar.py --enqueue` | Single-command resumable state machine (`inspect -> plan -> reference -> build -> first_token -> conformance -> bench -> bundle`) with atomic JSON state persistence, bounded retries, and review-only PR bundling. |

---

## 2. Fail-Closed Classification Levels (`L0`–`L3`)

- **`L0` (Known Family):** Matches a registered family in `model_registry.json` (including self-contained `qwen4exp` `.gguf` checkpoints such as `Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF`), supported quantization format, `0` unknown compute fields, `0` unmapped tensors.
- **`L1` (Composable via `BlockEngine` `B1`–`B6d` + `ShardedBlockEngine`):** Unregistered architecture composed strictly from Lean-4-proved GPU blocks (`{None, Mamba2 (H>0, D>0, N<=128, G|H, conv_k=4, Gated Group-RMSNorm), DenseGqa, SlidingGqa, SparseIndexedGqa (heterogeneous head_dim <= 512, v_norm, attention_k_eq_v, attn_logit_softcapping, num_kv_shared_layers KV-sharing, per-layer QK-Norm, contiguous-prefix partial RoPE, interleaved RoPE / NoPE, index_topk <= 2048, dual local/global proportional RoPE), Standard/NoPE/Gated LatentMla, LatentMla + Decoupled/Gated DSA (including index_rope_dim=0 LayerNorm k_norm), GLM-5.4 Loop Transformer (P+K*L+C effective slots, loop_region_gate damp/commit blend, full/shared DSA indexers, Dual-Bank later-cycle MLA SWA+Top-K, text-only 1D mrope_section), Chunkwise WY-64 GatedDeltaNet, GatedDeltaProduct (GDP, 1 <= H <= 4, dk,dv <= 128), KimiDeltaAttention (KDA, channel-wise decay + lower-bound gate + full-rank g_proj, dk,dv <= 128, conv_k=4), LightningAttention (MiniMax ALiBi head-interleaved SiLU recurrence, dk=dv <= 128)} x {None, DenseSwiGlu, DenseGeGlu (with use_double_wide_mlp), DenseRelu2, DenseClampedRelu2, DenseSiTuGlu (beta, linear_beta), Gemma-4 Parallel Dense + 3D Fused Routed GeGLU MoE, RoutedMoe (Softmax or Grouped Sigmoid+Bias, block_sparse_moe w1/w2/w3, Stable LatentMoE with routed_expert_norm + mxfp4-pack-quantized, mixer.experts 2-matrix ReLU2 Zero-Skip + 4x LatentMoE, Ergo feed_forward 32x-UE8M0 MXFP4 ReLU2 Zero-Skip + per-expert post-RMSNorm, or mlp.experts, E <= 1024, top_k <= 32 for Nemotron/Megatron Sigmoid or <= 16 general, n_group <= 32, first_k_dense_replace/num_dense_blocks, optional shared experts, parallel shortcut_moe_pos1)}` plus optional `AttnRes` (`attn_res_block_size`, up to 31 blocks + `output_attn_res`), Wide Residual (`1 <= W <= 8`), variance-preserving `ErgoResidualGate`, PostNorm `alpha/beta` scaled residuals, `layers_block_type` / `hybrid_override_pattern` / Megatron `hybrid_layer_pattern`, native Mistral `params.json` + `tekken.json`, Gemma-4 Per-Layer Embeddings `PLE` `d_ple <= 1024`, `layer_scalar`, `default`/`linear`/`yarn`/`llama3`/`proportional` RoPE scaling, and `Standard`/`UnitOffset`/FP32 RMSNorm across `BF16`, `FP8-b128`, per-tensor `FP8`, `NVFP4-g16`, OCP `MXFP4` (`.weight` or `.weight_packed`), OCP `MXFP8` (`weight_scale` / `1×32 UE8M0 weight_scale_inv`), and `EXL3 (H_128)`, plus quantized `lm_head`). Unlocks **`moonshotai/Kimi-K3.1-Pro`**, **`zai-org/GLM-5.4`**, **`Amazon-FMR/Ergo-1.1T`**, **`NVIDIA-Nemotron-3 / 3.5`** (`Lightning-30B-NVFP4`, `Nano-30B`, `Super-120B`, `Ultra-550B`), **`Kimi-Linear-48B-A3B-Instruct`**, **`MiniMax-M1-40k`**, **`MiniMax-Text-01`**, **`MiniMax-M2.5`**, **Mistral 5 `"NemoChonk"`** (`Mistral 5 Nano` `95B-A7B` & `Mistral 5 Flash` `422B-A24B`), `Gemma-4-26B-A4B`, `Gemma-4-E2B`/`E4B`, `GLM-5.1`/`GLM-5.3-Flash`, `DeepSeek-V3`/`V3.2`/`R1`, `DeepSeek-V2-Lite`, and `Kimi-K2`/`K2.5` with zero per-model Rust code. Multimodal 3D `mrope`, unknown `rope_type`, `deepseek_v4`/`engram_layer_ids`, MiniMax-M3 sparse attention/`swigluoai`, and shapes exceeding proved kernel bounds fail closed explicitly. Runs through `ActiveEngine::Block(BlockEngine)` with zero per-family Rust code.
- **`L2` (Single Missing Block):** Supported formats and kernels exist, but exactly one new block is needed (see Section 4).
- **`L3` (Rejected):** Unsupported quantization/kernel, multiple missing blocks, unmapped tensors, or any unknown compute-affecting `config.json` field. Factory stops fail-closed and never guesses.

---

## 3. Running the Pipeline

```bash
# 0. Check local toolchain/GPU readiness
python3 scripts/factory.py doctor

# 1. Inspect ANY Hugging Face repo in ~2 seconds (~20 KB config metadata, 0 weights downloaded!)
python3 scripts/factory.py inspect --hf-repo Qwen/Qwen3-0.6B
# Or inspect a local checkpoint without touching weight payloads (Python or zero-Python native CLI):
python3 scripts/factory.py inspect --model-dir /path/to/model --json
cocoon-serve inspect /path/to/model

# 1b. Scaffold starter ModelSpec + PR checklist and validate offline (schema, registry, hygiene)
python3 scripts/factory.py init --model-dir /path/to/model
python3 scripts/factory.py validate --offline

# 2. Run the staged pipeline (persists state.json outside git under ~/.cache/cocoon/factory_runs)
python3 scripts/factory.py run \
  --model-dir /path/to/model \
  --target sm_120 \
  --run-id my_model_01 \
  --max-retries 2

# 3. Resume from the last completed stage after fixing a failure
python3 scripts/factory.py run \
  --model-dir /path/to/model \
  --target sm_120 \
  --run-id my_model_01 \
  --reference-dir /path/to/ref_dump \
  --cocoon-dir /path/to/hive_dump \
  --tolerance-preset bf16 \
  --resume

# 4. Regenerate the review-only PR bundle & contributor checklist from saved state
python3 scripts/factory.py bundle --run-id my_model_01
python3 scripts/factory.py contribute --run-id my_model_01
```

Each bundle writes five artifacts: `model_spec.json`, `evidence_manifest.json`, `matrix_entry.json`, `known_gaps.md`, and `PR_DRAFT.md`. Unrun live GPU stages are always marked explicitly as `not_run` — never fabricated. For porting `BlockEngine` to non-NVIDIA accelerators (AMD ROCm, Apple Metal, Intel SYCL), see [PORTING_BACKENDS.md](PORTING_BACKENDS.md).

### Community Bring-Up & PR Verification Flow

1. **Run immediately (`L0` / `L1`):** Start `cocoon-serve --model /path/to/model --profile attested` (standard/heterogeneous `hd<=512` Dense/Sliding/Sparse GQA, Gemma-4 Parallel MoE/PLE/KV-sharing, Standard/NoPE Latent MLA + Decoupled DSA, GDN, Gated DeltaProduct GDP, Kimi Delta Attention KDA, MiniMax Lightning Attention, Wide Residual + PostNorm scaled residuals + `block_sparse_moe`/Routed MoE Transformer architectures across BF16/FP8-b128/NVFP4-g16/OCP MXFP4/MXFP8 execute directly via generic `BlockEngine` + `ptx_block_gqa.rs` / `ptx_blocks_moe_b1.rs` / `ptx_blocks_mla_b2.rs` / `ptx_blocks_gemma4_b3.rs` / `ptx_blocks_nemochonk_b4.rs` / `ptx_blocks_b5_kda_lightning.rs` with `0` per-family Rust code).
2. **Capture evidence & bundle:** Run `scripts/factory.py inspect`, `scripts/layer_diff.py` (against PyTorch), and `scripts/factory.py run --resume` / `bundle`.
3. **Open a Pull Request:** Submit the generated bundle (`PR_DRAFT.md`, `model_spec.json`, `evidence_manifest.json`, `matrix_entry.json`, `known_gaps.md`) as a PR to [Egzakta-AILab/kvark-cocoon](https://github.com/Egzakta-AILab/kvark-cocoon).
4. **Maintainer verification:** CI checks Lean 4 proofs, CUDA `ptxas` (`0` register spills), Clippy, unit tests, and layer-diff conformance before promoting the model to [SUPPORT_MATRIX.md](SUPPORT_MATRIX.md).

### Verified L1 Reference Examples (RTX 5070 Laptop 8 GB, `sm_120`)

- **Dense GQA (`Qwen/Qwen3-0.6B`, BF16, 28 layers, 311 tensors, unregistered `L1` — `0` lines of Qwen3-specific Rust code):**
  - `factory.py inspect`: `level = L1`, `311/311` tensors mapped, `0` unknown compute fields
  - F2 28-layer diff vs PyTorch FP32: `embed cos = 1.000000`, `layer_0..27 cos = 0.999985..0.999998`, `logits cos = 0.999987`, `top1_match = true`, **`64/64` exact greedy tokens**
  - Determinism & serving: `B=1 == B=4` batch invariance `16/16`, bit-exact preemption save/restore `16/16`, clean `--profile attested` decode speed **`161–164 tok/s`** (`4.0 GiB` VRAM with paged KV)
- **Standard Latent MLA + Decoupled DSA + Grouped Sigmoid+Bias MoE (`BlockEngine B2`, `f3_block_engine.rs` live `sm_120` synthetic SafeTensors suite):**
  - `DeepSeek-V3`/`Kimi-K2` (`first_k_dense_replace=1`, YaRN RoPE, `n_group=4, topk_group=2`, `shared_experts`): **`cos = 0.999990`** vs uncompressed `f64` CPU ref, `0-ULP` `B=1 == B=4`, `0-ULP` preemption save/restore, `0-ULP` 64-token Latent PrefixCache `Warm == Cold`, CUDA Graph capture/replay.
  - `GLM-5.3-Flash`/`DeepSeek-V3.2` (active Decoupled DSA Lightning Indexer `index_topk=4`): **`cos = 0.999982`** short-circuit (`seq=3 <= 4`) and **`cos = 0.999977`** active sparse DSA (`seq=10 > 4`), `0-ULP` `B=1 == B=4`, `0-ULP` preemption across both latent KV and DSA key pools. *(Real multi-GPU `GLM-5.3-Flash` / `DeepSeek-V3` checkpoint benchmarks: `not_run`.)*
- **Gemma-4 Parallel MoE + PLE + KV-Sharing + `head_dim <= 512` (`BlockEngine B3`, `f3_block_engine.rs` live `sm_120` synthetic SafeTensors suite):**
  - `Gemma-4-26B-A4B` layout (`sliding_attention` `W=4, hd=128, nkv=2` + `full_attention` `hd=512, nkv=1, k_eq_v=true`, dual local/global proportional RoPE `0.25`, `v_norm`, `attn_logit_softcapping=50.0`, `final_logit_softcapping=30.0`, Parallel Dense GeGLU + 3D fused GeGLU MoE `E=8, K=2` with `router.{scale,proj,per_expert_scale}`, `layer_scalar`): **`cos = 0.999912`** vs exact `f64` CPU ref, exact prefill + decode argmax match, `0-ULP` `B=1 == B=4`, `0-ULP` heterogeneous preemption save/restore, `0-ULP` 64-token PrefixCache `Warm == Cold`, CUDA Graph capture/replay.
  - `Gemma-4-E4B` layout (4 layers with `num_kv_shared_layers=2` -> **`50%` physical KV pool reduction**, `use_double_wide_mlp=true`, `PLE` `d_ple=32`, `hd=128/512`, `k_eq_v`, `v_norm`, `layer_scalar`): **`cos = 0.999874`** vs exact `f64` CPU ref, exact prefill + decode argmax match, `0-ULP` `B=1 == B=4`, `0-ULP` KV-shared preemption save/restore, `0-ULP` 64-token PrefixCache `Warm == Cold`, CUDA Graph capture/replay. *(Real full-size `Gemma-4-26B-A4B` / `Gemma-4-E4B` checkpoint benchmarks: `not_run`.)*
- **Mistral 5 `"NemoChonk"` — Real HF `params.json` + Exact vLLM PR #75326 Math (`BlockEngine B4` + `B4.1`, `f3_block_engine.rs` live `sm_120` suite):**
  - **Real Hugging Face metadata inspection (`scripts/factory.py inspect --json`):** `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`60,861` tensors: `58,504` used, `2,357` vision/MTP skipped, **`0` unmapped**, `52.58 GB` VRAM est) and `mistralai/NemoChonk-Flash-422B-A24B-Preview` (`77,432` tensors: `75,084` used, `2,348` skipped, **`0` unmapped**, `56.77 GB/GPU` x4) both classify cleanly as **`L1`**.
  - **Exact real-schema Megatron `M-M*EM` (`B4.1`, NoPE Sparse MQA + `q_input_norm` LayerNorm Indexer + ClampedReLU2 Dense/Shared FFNs + MXFP4 Latent MoE + `NORMALIZED_SIGMOID` `score`/`logit` bias spaces + split-QKV Mamba2 GDP + BF16 Wide Residual logits + `BF16 + qscale_weight` -> MXFP8):** **`cos = 0.999986`** (`nano_score`) and **`cos = 0.999980`** (`flash_logit_lb20`, `decay.lower_bound = -20.0`) vs exact `f64` vLLM PR #75326 reference, exact prefill + decode argmax, **`0-ULP` chunked prefill** (`m=8 > topk=4`), **`0-ULP` `B=1 == B=4`**, **`0-ULP` preemption save/restore** (3 split Conv1D states + GDP + NoPE MQA KV + Indexer K), and CUDA Graph capture/replay.
  - Generic `B4` synthetic OCP MXFP4 (`cos = 0.999989`, `0-ULP` prefill == decode) & OCP MXFP8 (`cos = 0.999994`) also pass live on `sm_120`. *(Real full-size `Mistral 5 Nano` `95B-A7B` / `Mistral 5 Flash` `422B-A24B` GPU weight benchmarks: `not_run`.)*
- **Kimi Delta Attention (`KDA`), MiniMax `Lightning Attention` & `MiniMax-M2.5` Per-Layer QK-Norm (`BlockEngine B5`, `f3_block_engine.rs` live `sm_120` suite):**
  - **Real Hugging Face metadata inspection (`scripts/factory.py inspect --json`):** `moonshotai/Kimi-Linear-48B-A3B-Instruct` (**20,493 tensors**), `MiniMaxAI/MiniMax-M1-40k` (**8,243 tensors**), `MiniMaxAI/MiniMax-Text-01` (**8,243 tensors**), and `MiniMaxAI/MiniMax-M2.5` (**96,103 tensors**) all classify cleanly as **`L1`, `0` unmapped**, while `MiniMax-M3` fails closed (`L3`) on unimplemented blocks (and `Kimi-K3.1-Pro` is promoted to `L1` under `B6d` below).
  - **Live `sm_120` GPU parity vs exact `f64` CPU reference:** `Kimi-Linear` standard KDA gate + NoPE MLA + `block_sparse_moe` (**`cos = 0.999985`**), `Kimi-Linear` Kimi-K3 `gate_lower_bound=-5.0` (**`cos = 0.999980`**), `MiniMax-M1` Lightning ALiBi + Partial-RoPE GQA + PostNorm `alpha/beta` + Softmax `block_sparse_moe` (**`cos = 0.999996`**), and `MiniMax-M2.5` per-layer QK-Norm + Partial-RoPE + FP8-b128 Sigmoid+Bias `block_sparse_moe` (**`cos = 0.999243`**) — all with exact prefill + decode argmax, **`0-ULP` chunked prefill**, **`0-ULP` `B=1 == B=4`**, **`0-ULP` preemption save/restore**, and CUDA Graph capture/replay. *(Real full-size `Kimi-Linear-48B` / `MiniMax-M1-40k` / `MiniMax-M2.5` GPU weight benchmarks: `not_run`.)*

- **NVIDIA Nemotron 3 / 3.5 Hybrid Mamba-2 + `0-ULP` `[I, H]` `ReLU²` Zero-Skip LatentMoE (`BlockEngine B6a`, `b6_mamba2.rs` live `sm_120` suite):**
  - **Real Hugging Face metadata inspection (`scripts/factory.py inspect --json`):** `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` (**18,487 tensors**), `NVIDIA-Nemotron-3-Nano-30B-BF16` (**6,243 tensors**), `NVIDIA-Nemotron-3.5-Super-VL-120B` (**43,079 tensors**, `llm_config`, `top_k=22`), `NVIDIA-Nemotron-3-Ultra-550B-BF16` (**51,023 tensors**, `top_k=22`), and `NVIDIA-Nemotron-3-Ultra-550B-NVFP4` all classify cleanly as **`L1`, `0` unmapped, `0` unknown compute fields**.
  - **Live `sm_120` GPU parity vs exact `f64` CPU reference:** BF16 Mamba-2 + NoPE Attention + 2-matrix `ReLU²` Zero-Skip MoE (**`cos = 0.999975`**), NVFP4 Zero-Skip LatentMoE (`0-ULP` bitwise exact vs dense at `84.8%` zeros, zero requantization, **`cos = 0.999986`**), and full mixed-precision `Super`/`Ultra` `top_k=22` + per-tensor FP8 Mamba-2 + NVFP4 `lm_head` (**`cos = 0.996258`**) — all with `0-ULP` `B=1 == B=4` and `0-ULP` preemption save/restore. *(Real full-size `Nemotron-3.5` GPU weight benchmarks: `not_run`.)*
- **`Amazon-FMR/Ergo 1.1T` MXFP4 + `ShardedBlockEngine` (`BlockEngine B6b`, `b6_ergo.rs` & `sharded_engine/` live `sm_120` suite):**
  - **Real Hugging Face metadata inspection (`scripts/factory.py inspect --json`):** `Amazon-FMR/Ergo` (**1,275 tensors**: 64 layers, 48 sliding interleaved-RoPE / 16 global NoPE, 256 MXFP4 experts Top-8 + shared expert, `V = 262,144`) classifies cleanly as **`L1`, `0` unmapped, `0` unknown compute fields**.
  - **Live `sm_120` GPU parity & sharded invariance:** end-to-end SafeTensors Ergo parity (**`cos = 0.99999383`**, exact argmax, `0-ULP` prefill == decode, `0-ULP` `B=1 == B=4`, `0-ULP` preemption), `32x UE8M0` MXFP4 `[I, H]` `ReLU²` Zero-Skip (**`0-ULP` bitwise exact vs dense** at `51.3%` zeros), and **`ShardedBlockEngine` `0-ULP` `G=1 == G=2 == G=4 == G=8`** across `T_8` Canonical Split-K TP + Snake EP + 8-way Vocab-Parallel (`PRO 6000` `80,490 MiB <= 92.5 GiB` ECC, `H200` `77,115 MiB <= 138 GiB` ECC). *(Real full-size 1.1T `Ergo` multi-GPU benchmarks: `not_run`.)*
- **`zai-org/GLM-5.4` Loop Transformer `78 -> 106` & Dual-Bank MLA (`BlockEngine B6c`, `b6_loop_glm.rs` live `sm_120` suite):**
  - **Real Hugging Face metadata inspection (`scripts/factory.py inspect --json`):** `zai-org/GLM-5.4-MXFP8` and `zai-org/GLM-5.4-FP8` (**118,980 tensors each**: `118,629` used + `351` visual/MTP skipped) both classify cleanly as **`L1`, `0` unmapped, `0` unknown compute fields**.
  - **Live `sm_120` GPU parity:** full synthetic Loop Transformer E2E (`4 phys -> 6 eff` slots, `loop_region_gate` damp/commit, full+shared DSA indexers, Dual-Bank SWA+Top-K MLA, Dense + Sigmoid MoE + shared expert) achieves **`cos = 0.999997` (BF16)** and **`cos = 0.999999` (OCP MXFP8 `1×32 UE8M0`)**, exact argmax, `0-ULP` prefill == decode, `0-ULP` `B=1 == B=4`, `0-ULP` 6-pool preemption, and CUDA Graph replay (`8x H200 <= 103.5 GiB/GPU`, `8x PRO 6000` `T1` `2×` loop-pin `<= 92.5 GiB` ECC). *(Real full-size 744B `GLM-5.4` multi-GPU benchmarks: `not_run`.)*
- **`moonshotai/Kimi-K3.1-Pro 2.8T` (`BlockEngine B6d`, `b6_kimi.rs` & `sharded_engine/kimi_profiles.rs` live `sm_120` suite):**
  - **Real Hugging Face metadata inspection (`scripts/factory.py inspect --json`):** `moonshotai/Kimi-K3.1-Pro` (**497,340 tensors**: `497,172` used + `168` vision skipped, `93` layers = `69` KDA + `24` Gated DSA, `896` MXFP4 experts Top-16) classifies cleanly as **`L1`, `0` unmapped, `0` unknown compute fields**.
  - **Live `sm_120` GPU parity & BOTH deployment profiles (`T1` & `T2`):** full synthetic Kimi-K3.1-Pro E2E (`3` full-rank KDA + `1` Gated NoPE LayerNorm DSA + `AttnRes` + `SiTU-GLU` Dense & `Stable LatentMoE` MXFP4 `.weight_packed`/`.weight_scale` + `routed_expert_norm` + `SiTU-GLU` shared experts) achieves **`cos = 0.999999`**, exact argmax, `0-ULP` prefill == decode, `0-ULP` `B=1 == B=4`, `0-ULP` preemption, and CUDA Graph replay; live GPU `FWHT H_128` (`inv_err = 1.19e-7`, **SQNR `+8.80 dB`**) + `EXL3 (H_128)` `2.0/2.5/3.0 bpw` `0-ULP` BI verify **Profile `T1`** (`8x H200` `65%` hot / `8x PRO 6000` `39%` hot, `23` `3`-KDA `CE0` windows) and **Profile `T2`** (`T2-2.50`: `115.71 GiB/GPU`, `T2-2.67`: `122.38 GiB/GPU <= 138 GiB` ECC on `8x H200`). *(Real full-size 2.8T `Kimi-K3.1-Pro` multi-GPU benchmarks: `not_run`.)*

---

## 4. How to Add a New Block (`L2` -> `L1`)

1. **Prove safety first (Lean 4):** Add or extend a proof in `proofs/*.lean` covering memory bounds, alignment, SMEM/occupancy, and determinism (`lean proofs/<file>.lean` -> `0` errors, `0` warnings, `0` `sorry`).
2. **Add the block module:** Implement the block under `crates/cocoon-engine/src/blocks/<block>.rs` with exact CPU `f64` reference (`forward_cpu_f64`), phase-keyed GPU dispatch (`ExecPhase::Prefill` vs `ExecPhase::Decode`), and a row-independence unit test (`B=1` vs `B=4` bit-exact parity).
3. **Verify PTX offline (`ptxas`):** Place any new PTX kernel in a new versioned `crates/cocoon-nv/src/ptx_*.rs` file (never mutate frozen PTX referenced by committed evidence), and pass `python3 scripts/check_ptxas_all.py .` with `0` errors and `0` register spills.
4. **Register in `ModelSpec`, `BlockEngine`, and `model_registry.json`:** Wire the variant in `model_spec.rs`, `blocks/block_engine/`, and `model_registry.json`.
5. **Verify end-to-end:** Add a test in `crates/cocoon-engine/tests/f3_block_engine.rs` covering streaming, batch invariance, and preemption save/restore parity, then run `scripts/layer_diff.py compare` against a PyTorch reference dump.

---

## 5. Hard Safety Boundaries

- **No auto-download of weights:** `scripts/daily_radar.py --enqueue` only writes candidate metadata (`auto_download: false`).
- **No auto-rental of cloud GPUs:** `factory.py run` never provisions cloud instances (`auto_rent_gpu: false`).
- **No auto-merge or unreviewed publishing:** `factory.py bundle` emits draft PR artifacts for human review only.
