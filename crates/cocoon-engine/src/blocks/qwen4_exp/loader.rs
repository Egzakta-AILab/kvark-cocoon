//! Model loader and VRAM slab allocation for locks::qwen4_exp.

use super::config::*;
use super::{Qwen4ExpBlockEngine, DEFAULT_MAX_BATCH, MAX_BATCH_CAP};
use crate::blocks::{GdnRecurrentBlock, MoeBlock, RouterActivation};
use crate::model_spec::{LayerMixerKind, ModelSpec};
use crate::sampling::GpuLogitsSampler;
use cocoon_core::BackendError;
use cocoon_format::safetensors::SafeDtype;
use cocoon_nv::driver::{CuDevicePtr, CuStream};
use cocoon_nv::CocoonNvBackend;
use std::path::Path;
use std::time::Instant;

impl Qwen4ExpBlockEngine {
    pub fn load(
        nv: CocoonNvBackend,
        model_dir: &Path,
        req_max_seq: usize,
    ) -> Result<Self, BackendError> {
        let t0 = Instant::now();
        let cfg = Qwen4ExpConfig::from_dir(model_dir)?;
        let spec = ModelSpec::from_qwen4_exp(&cfg);
        let repo = BlockShardRepo::open(model_dir)?;
        let stream = nv.drv.create_stream()?;

        let max_seq = req_max_seq.clamp(256, 32768);
        let prefill_chunk: usize = std::env::var("COCOON_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&v| v > 0)
            .unwrap_or(256);
        let max_batch: usize = std::env::var("COCOON_MAX_BATCH")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&v| v >= 1 && v <= MAX_BATCH_CAP)
            .unwrap_or(DEFAULT_MAX_BATCH);

        struct Alloc<'a> {
            nv: &'a CocoonNvBackend,
            repo: &'a BlockShardRepo,
            stream: CuStream,
            ptrs: Vec<CuDevicePtr>,
            bytes: usize,
        }
        impl<'a> Alloc<'a> {
            fn alloc(&mut self, n: usize) -> Result<CuDevicePtr, BackendError> {
                let sz = n.max(16);
                let p = self.nv.drv.alloc(sz)?;
                self.nv.drv.memset_zero_async(p, sz, self.stream)?;
                self.ptrs.push(p);
                self.bytes += sz;
                Ok(p)
            }
            fn upload_bytes(&mut self, data: &[u8]) -> Result<CuDevicePtr, BackendError> {
                let p = self.nv.drv.alloc(data.len().max(16))?;
                if !data.is_empty() {
                    self.nv.drv.upload_into(p, data)?;
                }
                self.ptrs.push(p);
                self.bytes += data.len().max(16);
                Ok(p)
            }
            fn upload_f32(&mut self, data: &[f32]) -> Result<CuDevicePtr, BackendError> {
                let bytes = unsafe {
                    std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
                };
                self.upload_bytes(bytes)
            }
            fn load_bf16(&mut self, name: &str) -> Result<CuDevicePtr, BackendError> {
                let (raw, e) = self.repo.read_bytes(name)?;
                match e.dtype {
                    SafeDtype::BF16 => self.upload_bytes(&raw),
                    SafeDtype::F32 => {
                        let mut bf = Vec::with_capacity(raw.len() / 2);
                        for c in raw.chunks_exact(4) {
                            let bits = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                            let r = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1));
                            bf.extend_from_slice(&((r >> 16) as u16).to_le_bytes());
                        }
                        self.upload_bytes(&bf)
                    }
                    _ => Err(BackendError::Shape(format!(
                        "Tensor '{name}' expected BF16/F32, got {:?}",
                        e.dtype
                    ))),
                }
            }
        }

        let mut mem = Alloc { nv: &nv, repo: &repo, stream, ptrs: Vec::new(), bytes: 0 };

        let d_embed_bf16 = mem.load_bf16(&spec.tensors.embed_tokens)?;
        let d_lm_head_bf16 = mem.load_bf16(&spec.tensors.lm_head)?;
        let final_hc = HcWeights {
            hc_norm: mem.load_bf16("model.language_model.hyper_connection_mixer.hc_norm.weight")?,
            down: mem.load_bf16(
                "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
            )?,
            up: mem.load_bf16(
                "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
            )?,
            inject: None,
        };

        let mut ple_gpu = None;
        let mut ple_table = None;
        if let Some(pl) = cfg.ple_layer_idx {
            let ppfx = format!("model.language_model.layers.{pl}.ple");
            ple_gpu = Some(PleGpuWeights {
                key_proj: mem.load_bf16(&format!("{ppfx}.key_proj.weight"))?,
                value_proj: mem.load_bf16(&format!("{ppfx}.value_proj.weight"))?,
                conv1d_w: mem.load_bf16(&format!("{ppfx}.conv1d.weight"))?,
                norm_key: mem.load_bf16(&format!("{ppfx}.norm_key.weight"))?,
                norm_query: mem.load_bf16(&format!("{ppfx}.norm_query.weight"))?,
                norm_conv: mem.load_bf16(&format!("{ppfx}.norm_conv.weight"))?,
            });
            ple_table = Some(DynamicPleTable::open(&repo, pl, cfg.ple_embed_dim)?);
        }

        let slab_layout = Nvfp4SlabLayout::new(cfg.hidden_size, cfg.moe_intermediate_size);
        let layer_slab_bytes = (cfg.num_experts as u64 * slab_layout.exp_stride) as usize;
        let mut host_slab = vec![0u8; layer_slab_bytes];
        let mut host_scale2 = vec![[0.0f32; 3]; cfg.num_experts];
        let threads = cocoon_format::num_cpus().min(16).max(1);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut layer_to_subidx = Vec::with_capacity(cfg.num_hidden_layers);
        let mut n_linear = 0usize;
        let mut n_full = 0usize;

        for (l, node) in spec.layers.iter().enumerate() {
            let pfx = spec.tensors.layer_prefix_fmt.replace("{layer}", &l.to_string());
            let attn_hc = HcWeights {
                hc_norm: mem.load_bf16(&format!("{pfx}.attn_hyper_connection.hc_norm.weight"))?,
                down: mem.load_bf16(&format!(
                    "{pfx}.attn_hyper_connection.input_mix_weight_down.weight"
                ))?,
                up: mem.load_bf16(&format!(
                    "{pfx}.attn_hyper_connection.input_mix_weight_up.weight"
                ))?,
                inject: Some(mem.load_bf16(&format!(
                    "{pfx}.attn_hyper_connection.block_inject_weight.weight"
                ))?),
            };
            let mlp_hc = HcWeights {
                hc_norm: mem.load_bf16(&format!("{pfx}.mlp_hyper_connection.hc_norm.weight"))?,
                down: mem.load_bf16(&format!(
                    "{pfx}.mlp_hyper_connection.input_mix_weight_down.weight"
                ))?,
                up: mem.load_bf16(&format!(
                    "{pfx}.mlp_hyper_connection.input_mix_weight_up.weight"
                ))?,
                inject: Some(mem.load_bf16(&format!(
                    "{pfx}.mlp_hyper_connection.block_inject_weight.weight"
                ))?),
            };

            let mixer = match node.mixer {
                LayerMixerKind::GatedDeltaNet => {
                    layer_to_subidx.push(n_linear);
                    n_linear += 1;
                    MixerWeights::Linear(LinearAttnWeights {
                        in_proj_qkv: mem.load_bf16(&format!("{pfx}.linear_attn.in_proj_qkv.weight"))?,
                        in_proj_z: mem.load_bf16(&format!("{pfx}.linear_attn.in_proj_z.weight"))?,
                        in_proj_a: mem.load_bf16(&format!("{pfx}.linear_attn.in_proj_a.weight"))?,
                        in_proj_b: mem.load_bf16(&format!("{pfx}.linear_attn.in_proj_b.weight"))?,
                        conv1d_w: mem.load_bf16(&format!("{pfx}.linear_attn.conv1d.weight"))?,
                        a_log: mem.load_bf16(&format!("{pfx}.linear_attn.A_log"))?,
                        dt_bias: mem.load_bf16(&format!("{pfx}.linear_attn.dt_bias"))?,
                        norm_w: mem.load_bf16(&format!("{pfx}.linear_attn.norm.weight"))?,
                        out_proj: mem.load_bf16(&format!("{pfx}.linear_attn.out_proj.weight"))?,
                    })
                }
                _ => {
                    layer_to_subidx.push(n_full);
                    n_full += 1;
                    MixerWeights::Full(FullAttnWeights {
                        q_proj: mem.load_bf16(&format!("{pfx}.self_attn.q_proj.weight"))?,
                        k_proj: mem.load_bf16(&format!("{pfx}.self_attn.k_proj.weight"))?,
                        v_proj: mem.load_bf16(&format!("{pfx}.self_attn.v_proj.weight"))?,
                        o_proj: mem.load_bf16(&format!("{pfx}.self_attn.o_proj.weight"))?,
                        q_norm: mem.load_bf16(&format!("{pfx}.self_attn.q_norm.weight"))?,
                        k_norm: mem.load_bf16(&format!("{pfx}.self_attn.k_norm.weight"))?,
                    })
                }
            };

            let router_gate = mem.load_bf16(&format!("{pfx}.mlp.gate.weight"))?;
            let shared_gate = mem.load_bf16(&format!("{pfx}.mlp.shared_expert.gate_proj.weight"))?;
            let shared_up = mem.load_bf16(&format!("{pfx}.mlp.shared_expert.up_proj.weight"))?;
            let shared_down = mem.load_bf16(&format!("{pfx}.mlp.shared_expert.down_proj.weight"))?;
            let shared_scalar = mem.load_bf16(&format!("{pfx}.mlp.shared_expert_gate.weight"))?;

            // Parallel pack E=512 NVFP4 experts into contiguous per-layer host slab
            let err_slot = std::sync::Mutex::new(None::<String>);
            let stride = slab_layout.exp_stride as usize;
            let chunk = cfg.num_experts.div_ceil(threads);
            let repo_ref = &repo;
            let pfx_ref = pfx.as_str();
            let sl = slab_layout;
            std::thread::scope(|s| {
                let mut rest_slab = host_slab.as_mut_slice();
                let mut rest_s2 = host_scale2.as_mut_slice();
                let mut base_e = 0usize;
                while base_e < cfg.num_experts {
                    let take = chunk.min(cfg.num_experts - base_e);
                    let (part_slab, next_slab) = rest_slab.split_at_mut(take * stride);
                    let (part_s2, next_s2) = rest_s2.split_at_mut(take);
                    rest_slab = next_slab;
                    rest_s2 = next_s2;
                    let start_e = base_e;
                    base_e += take;
                    let err_ref = &err_slot;
                    s.spawn(move || {
                        for local in 0..take {
                            let e = start_e + local;
                            let ep = format!("{pfx_ref}.mlp.experts.{e}");
                            let dst = &mut part_slab[local * stride..(local + 1) * stride];
                            let res: Result<(), BackendError> = (|| {
                                let (gw, _) = repo_ref.read_bytes(&format!("{ep}.gate_proj.weight"))?;
                                let (gs, _) = repo_ref.read_bytes(&format!("{ep}.gate_proj.weight_scale"))?;
                                let (uw, _) = repo_ref.read_bytes(&format!("{ep}.up_proj.weight"))?;
                                let (us, _) = repo_ref.read_bytes(&format!("{ep}.up_proj.weight_scale"))?;
                                let (dw, _) = repo_ref.read_bytes(&format!("{ep}.down_proj.weight"))?;
                                let (ds, _) = repo_ref.read_bytes(&format!("{ep}.down_proj.weight_scale"))?;
                                dst[sl.off_gw as usize..sl.off_gw as usize + gw.len()].copy_from_slice(&gw);
                                dst[sl.off_gs as usize..sl.off_gs as usize + gs.len()].copy_from_slice(&gs);
                                dst[sl.off_uw as usize..sl.off_uw as usize + uw.len()].copy_from_slice(&uw);
                                dst[sl.off_us as usize..sl.off_us as usize + us.len()].copy_from_slice(&us);
                                dst[sl.off_dw as usize..sl.off_dw as usize + dw.len()].copy_from_slice(&dw);
                                dst[sl.off_ds as usize..sl.off_ds as usize + ds.len()].copy_from_slice(&ds);
                                part_s2[local] = [
                                    repo_ref.read_f32_scalar(&format!("{ep}.gate_proj.weight_scale_2"))?,
                                    repo_ref.read_f32_scalar(&format!("{ep}.up_proj.weight_scale_2"))?,
                                    repo_ref.read_f32_scalar(&format!("{ep}.down_proj.weight_scale_2"))?,
                                ];
                                Ok(())
                            })();
                            if let Err(err) = res {
                                let mut g = err_ref.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(format!("{err}"));
                                }
                                break;
                            }
                        }
                    });
                }
            });
            if let Some(msg) = err_slot.into_inner().unwrap() {
                return Err(BackendError::Device(msg));
            }
            let d_slab = mem.upload_bytes(&host_slab)?;
            let flat_s2: Vec<f32> = host_scale2.iter().flat_map(|a| a.iter().copied()).collect();
            let d_scale2 = mem.upload_f32(&flat_s2)?;

            layers.push(LayerWeights {
                attn_hc,
                mlp_hc,
                mixer,
                moe: MoeLayerWeights {
                    router_gate,
                    d_slab,
                    d_scale2,
                    shared_gate,
                    shared_up,
                    shared_down,
                    shared_scalar,
                },
            });
        }
        drop(host_slab);

        // Partial RoPE cos/sin tables [max_seq, 32]
        let rope_dim = ((cfg.head_dim as f64) * cfg.partial_rotary_factor).round() as usize;
        let rope_half = rope_dim / 2;
        let mut cos_h = vec![0.0f32; max_seq * rope_half];
        let mut sin_h = vec![0.0f32; max_seq * rope_half];
        for p in 0..max_seq {
            for j in 0..rope_half {
                let inv_freq = 1.0 / cfg.rope_theta.powf((2 * j) as f64 / (rope_dim as f64));
                let ang = (p as f64) * inv_freq;
                cos_h[p * rope_half + j] = ang.cos() as f32;
                sin_h[p * rope_half + j] = ang.sin() as f32;
            }
        }
        let d_rope_cos = mem.upload_f32(&cos_h)?;
        let d_rope_sin = mem.upload_f32(&sin_h)?;

        // Workspace scratch allocations
        let pc = prefill_chunk;
        let h = cfg.hidden_size;
        let hc_dim = cfg.hc_dim();
        let lr = cfg.hc_lowrank;
        let qkv_dim = cfg.qkv_dim();
        let v_dim = cfg.gdn_v_dim();
        let full_q_dim = cfg.full_q_dim();
        let full_kv_dim = cfg.full_kv_dim();
        let qkv_max = qkv_dim.max(full_q_dim * 2);
        let attn_max = v_dim.max(full_q_dim);
        let nv_h = cfg.linear_num_value_heads;
        let ne = cfg.num_experts;
        let top_k = cfg.num_experts_per_tok;
        let i_dim = cfg.moe_intermediate_size;
        let sh_id = cfg.shared_expert_intermediate_size;

        let d_tok_ids = mem.alloc(pc.max(max_batch) * 4)?;
        let d_h = mem.alloc(pc * hc_dim * 4)?;
        let d_xn = mem.alloc(pc * hc_dim * 4)?;
        let d_blk_out = mem.alloc(pc * h * 4)?;
        let d_block_in = mem.alloc(pc * h * 4)?;
        let d_hc_down = mem.alloc(pc * lr * 4)?;
        let d_hc_up = mem.alloc(pc * hc_dim * 4)?;
        let d_hc_inj = mem.alloc(pc * cfg.hc_count * 4)?;
        let d_ple_emb = mem.alloc(pc * cfg.ple_embed_dim * 4)?;
        let d_ple_key = mem.alloc(pc * hc_dim * 4)?;
        let d_ple_val = mem.alloc(pc * h * 4)?;
        let d_ple_gv = mem.alloc(pc * hc_dim * 4)?;
        let d_ple_gvn = mem.alloc(pc * hc_dim * 4)?;
        let d_qkv = mem.alloc(pc * qkv_max * 4)?;
        let d_qkv_conv = mem.alloc(pc * qkv_dim * 4)?;
        let d_z = mem.alloc(pc * v_dim * 4)?;
        let d_a = mem.alloc(pc * nv_h * 4)?;
        let d_b = mem.alloc(pc * nv_h * 4)?;
        let d_k_in = mem.alloc(pc * full_kv_dim * 4)?;
        let d_v_in = mem.alloc(pc * full_kv_dim * 4)?;
        let d_q_split = mem.alloc(pc * full_q_dim * 4)?;
        let d_q_gate = mem.alloc(pc * full_q_dim * 4)?;
        let d_attn_tmp = mem.alloc(pc * attn_max * 4)?;
        let d_attn_out = mem.alloc(pc * attn_max * 4)?;
        let wy_chunks = pc.div_ceil(64) + max_batch;
        let d_wy_scratch = mem.alloc(wy_chunks * nv_h * 73728)?;
        let d_wy_decay = mem.alloc(wy_chunks * nv_h * 4)?;
        let d_router = mem.alloc(pc * ne * 4)?;
        let d_top_eids = mem.alloc(pc * top_k * 4)?;
        let d_top_wts = mem.alloc(pc * top_k * 4)?;
        let d_bkt_pairs = mem.alloc(ne * pc * 4)?;
        let d_bkt_wts = mem.alloc(ne * pc * 4)?;
        let d_bkt_cnt = mem.alloc(ne * 2 * 4)?;
        let d_moe_act = mem.alloc(pc * top_k * i_dim * 4)?;
        let d_moe_tmp = mem.alloc(pc * top_k * h * 4)?;
        let d_sh_gate = mem.alloc(pc * sh_id * 4)?;
        let d_sh_up = mem.alloc(pc * sh_id * 4)?;
        let d_sh_out = mem.alloc(pc * h * 4)?;
        let d_sh_scalar = mem.alloc(pc * 4)?;
        let logits_cap = max_batch.max(1);
        let d_logits = mem.alloc(logits_cap * cfg.vocab_size * 4)?;
        let d_am_vals = mem.alloc(logits_cap * 64 * 4)?;
        let d_am_idxs = mem.alloc(logits_cap * 64 * 4)?;
        let d_single_pos = mem.alloc(4)?;

        // Per-slot state pool (slot 0 is also used by single-stream API)
        let conv_stride = (3 * qkv_dim * 4) as u64;
        let gdn_stride = (nv_h * cfg.linear_key_head_dim * cfg.linear_value_head_dim * 4) as u64;
        let kv_stride = (max_seq * full_kv_dim * 2) as u64;
        let ple_conv_stride = (9 * hc_dim * 4) as u64;

        let mut conv_states = Vec::with_capacity(n_linear);
        let mut gdn_states = Vec::with_capacity(n_linear);
        for _ in 0..n_linear {
            conv_states.push(mem.alloc(max_batch * conv_stride as usize)?);
            gdn_states.push(mem.alloc(max_batch * gdn_stride as usize)?);
        }
        let mut k_caches = Vec::with_capacity(n_full);
        let mut v_caches = Vec::with_capacity(n_full);
        for _ in 0..n_full {
            k_caches.push(mem.alloc(max_batch * kv_stride as usize)?);
            v_caches.push(mem.alloc(max_batch * kv_stride as usize)?);
        }
        let ple_conv_states = mem.alloc(max_batch * ple_conv_stride as usize)?;
        let d_slot_ids = mem.alloc(max_batch * 4)?;
        let d_pos_arr = mem.alloc(max_batch * 4)?;

        let sampler = GpuLogitsSampler::alloc(&nv, logits_cap)?;

        let gdn_block = GdnRecurrentBlock::new(
            cfg.linear_num_value_heads as u32,
            cfg.linear_key_head_dim as u32,
            cfg.linear_value_head_dim as u32,
        );
        let moe_block = MoeBlock::new(
            cfg.hidden_size as u32,
            cfg.moe_intermediate_size as u32,
            cfg.num_experts as u32,
            cfg.num_experts_per_tok as u32,
            RouterActivation::Softmax { norm_topk_prob: cfg.norm_topk_prob },
            0.0,
            0.0,
        );

        let vram_allocated_bytes = mem.bytes;
        let owned_ptrs = mem.ptrs;
        let boot_s = t0.elapsed().as_secs_f64();
        eprintln!(
            "[cocoon-blocks-qwen4exp] Booted {} from ModelSpec+blocks in {boot_s:.2}s | VRAM: {:.2} GiB | L={} ({} GDN + {} Full) H={} hc={} lr={} E={} (top-{}) I={} | max_seq={} max_batch={} prefill_chunk={}",
            spec.display_name,
            vram_allocated_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            cfg.num_hidden_layers,
            n_linear,
            n_full,
            cfg.hidden_size,
            cfg.hc_count,
            cfg.hc_lowrank,
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cfg.moe_intermediate_size,
            max_seq,
            max_batch,
            prefill_chunk,
        );

        let use_graphs = std::env::var("COCOON_CUDA_GRAPHS")
            .ok()
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
            && nv.drv.graphs_supported();

        Ok(Self {
            nv,
            cfg: cfg.clone(),
            spec,
            prefill_chunk,
            vram_allocated_bytes,
            max_seq,
            stream,
            owned_ptrs,
            gdn_block,
            moe_block,
            slab_layout,
            d_embed_bf16,
            d_lm_head_bf16,
            final_hc,
            ple_gpu,
            ple_table,
            layers,
            layer_to_subidx,
            d_rope_cos,
            d_rope_sin,
            d_tok_ids,
            d_h,
            d_xn,
            d_blk_out,
            d_block_in,
            d_hc_down,
            d_hc_up,
            d_hc_inj,
            d_ple_emb,
            d_ple_key,
            d_ple_val,
            d_ple_gv,
            d_ple_gvn,
            d_qkv,
            d_qkv_conv,
            d_z,
            d_a,
            d_b,
            d_k_in,
            d_v_in,
            d_q_split,
            d_q_gate,
            d_attn_tmp,
            d_attn_out,
            d_wy_scratch,
            d_wy_decay,
            d_router,
            d_top_eids,
            d_top_wts,
            d_bkt_pairs,
            d_bkt_wts,
            d_bkt_cnt,
            d_moe_act,
            d_moe_tmp,
            d_sh_gate,
            d_sh_up,
            d_sh_out,
            d_sh_scalar,
            d_logits,
            d_am_vals,
            d_am_idxs,
            d_single_pos,
            sampler,
            use_graphs,
            decode_graphs: vec![None; max_batch + 1],
            batch_pool: BatchStatePool {
                max_batch,
                conv_states,
                conv_stride,
                gdn_states,
                gdn_stride,
                k_caches,
                v_caches,
                kv_stride,
                ple_conv_states,
                ple_conv_stride,
                slot_used: vec![false; max_batch],
                slot_pos: vec![0; max_batch],
                slot_ple_hist: vec![[cfg.eos_token_id, cfg.eos_token_id]; max_batch],
                d_slot_ids,
                d_pos_arr,
            },
        })
    }

}
