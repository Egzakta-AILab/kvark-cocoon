//! Runtime prefill, CUDA-graph-captured batched decode, and generation for locks::qwen4_exp.

use super::config::*;
use super::Qwen4ExpBlockEngine;
use crate::blocks::DenseLinearBlock;
use crate::olmoe::{GenParams, GenStats};
use crate::qwen4::{BatchGenResult, DenseWeight};
use crate::sampling::{SampleSpec, SampledToken};
use cocoon_core::BackendError;
use cocoon_nv::driver::CuDevicePtr;
use cocoon_nv::ExecPhase;
use std::time::Instant;

impl Qwen4ExpBlockEngine {
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub fn max_batch(&self) -> usize {
        self.batch_pool.max_batch
    }

    pub fn batch_prepare_with_cap(&mut self, req_max_batch: usize) -> Result<usize, BackendError> {
        Ok(self.batch_pool.max_batch.min(req_max_batch.max(1)))
    }

    pub fn batch_alloc_slot(&mut self) -> Option<usize> {
        for (i, u) in self.batch_pool.slot_used.iter_mut().enumerate() {
            if !*u {
                *u = true;
                return Some(i);
            }
        }
        None
    }

    pub fn batch_free_slot(&mut self, sid: usize) {
        if sid < self.batch_pool.slot_used.len() {
            self.batch_pool.slot_used[sid] = false;
        }
    }

    pub fn batch_slot_pos(&self, sid: usize) -> usize {
        self.batch_pool.slot_pos.get(sid).copied().unwrap_or(0)
    }

    pub fn kv_pool_stats(&self) -> (usize, usize, usize, usize) {
        let free_slots = self.batch_pool.slot_used.iter().filter(|&&u| !u).count();
        (self.batch_pool.max_batch, free_slots, 0, self.max_seq)
    }

    pub fn batch_save_slot_to_ram(
        &self,
        sid: usize,
    ) -> Result<Option<crate::blocks::paged_batch::PreemptedSlotRamState>, BackendError> {
        if sid >= self.batch_pool.max_batch {
            return Err(BackendError::Shape(format!("Invalid slot id {sid}")));
        }
        self.nv.drv.sync_stream(self.stream)?;
        let pos = self.batch_pool.slot_pos[sid];
        let s_u64 = sid as u64;
        let mut linear_layers = Vec::with_capacity(self.batch_pool.conv_states.len());
        for li in 0..self.batch_pool.conv_states.len() {
            let mut cb = vec![0u8; self.batch_pool.conv_stride as usize];
            let mut gb = vec![0u8; self.batch_pool.gdn_stride as usize];
            self.nv.drv.download(self.batch_pool.conv_states[li] + s_u64 * self.batch_pool.conv_stride, &mut cb)?;
            self.nv.drv.download(self.batch_pool.gdn_states[li] + s_u64 * self.batch_pool.gdn_stride, &mut gb)?;
            linear_layers.push((cb, gb));
        }
        let mut ple_conv_bytes = vec![0u8; self.batch_pool.ple_conv_stride as usize];
        self.nv.drv.download(
            self.batch_pool.ple_conv_states + s_u64 * self.batch_pool.ple_conv_stride,
            &mut ple_conv_bytes,
        )?;
        let active_kv_bytes = pos * self.cfg.full_kv_dim() * 2;
        let mut full_layers = Vec::with_capacity(self.batch_pool.k_caches.len());
        for fi in 0..self.batch_pool.k_caches.len() {
            let mut kb = vec![0u8; active_kv_bytes];
            let mut vb = vec![0u8; active_kv_bytes];
            if active_kv_bytes > 0 {
                self.nv.drv.download(self.batch_pool.k_caches[fi] + s_u64 * self.batch_pool.kv_stride, &mut kb)?;
                self.nv.drv.download(self.batch_pool.v_caches[fi] + s_u64 * self.batch_pool.kv_stride, &mut vb)?;
            }
            full_layers.push(crate::blocks::paged_batch::PreemptedFullLayerRam {
                k_blocks: vec![kb],
                v_blocks: vec![vb],
                k_scale_blocks: Vec::new(),
                v_scale_blocks: Vec::new(),
                qsa_k_blocks: Vec::new(),
                qsa_raw_k_tail: Vec::new(),
            });
        }
        Ok(Some(crate::blocks::paged_batch::PreemptedSlotRamState {
            pos,
            has_decoded: pos > 0,
            ple_tok_hist: self.batch_pool.slot_ple_hist[sid],
            ple_conv_bytes,
            linear_layers,
            full_layers,
            mtp_h_bytes: Vec::new(),
            mtp_kv_layer: None,
            gdn_parity: None,
        }))
    }

    pub fn batch_restore_slot_from_ram(
        &mut self,
        sid: usize,
        state: &crate::blocks::paged_batch::PreemptedSlotRamState,
    ) -> Result<bool, BackendError> {
        if sid >= self.batch_pool.max_batch {
            return Err(BackendError::Shape(format!("Invalid slot id {sid}")));
        }
        if state.linear_layers.len() != self.batch_pool.conv_states.len()
            || state.full_layers.len() != self.batch_pool.k_caches.len()
        {
            return Err(BackendError::Shape("Qwen4ExpBlockEngine restore layer mismatch".into()));
        }
        let s_u64 = sid as u64;
        for (li, (cb, gb)) in state.linear_layers.iter().enumerate() {
            self.nv.drv.upload_into_stream(
                self.batch_pool.conv_states[li] + s_u64 * self.batch_pool.conv_stride,
                cb,
                self.stream,
            )?;
            self.nv.drv.upload_into_stream(
                self.batch_pool.gdn_states[li] + s_u64 * self.batch_pool.gdn_stride,
                gb,
                self.stream,
            )?;
        }
        if !state.ple_conv_bytes.is_empty() {
            self.nv.drv.upload_into_stream(
                self.batch_pool.ple_conv_states + s_u64 * self.batch_pool.ple_conv_stride,
                &state.ple_conv_bytes,
                self.stream,
            )?;
        }
        for (fi, fl) in state.full_layers.iter().enumerate() {
            if let (Some(kb), Some(vb)) = (fl.k_blocks.first(), fl.v_blocks.first()) {
                if !kb.is_empty() {
                    self.nv.drv.upload_into_stream(
                        self.batch_pool.k_caches[fi] + s_u64 * self.batch_pool.kv_stride,
                        kb,
                        self.stream,
                    )?;
                    self.nv.drv.upload_into_stream(
                        self.batch_pool.v_caches[fi] + s_u64 * self.batch_pool.kv_stride,
                        vb,
                        self.stream,
                    )?;
                }
            }
        }
        self.batch_pool.slot_pos[sid] = state.pos;
        self.batch_pool.slot_ple_hist[sid] = state.ple_tok_hist;
        Ok(true)
    }

    pub fn batch_reset_slot(&mut self, sid: usize) -> Result<(), BackendError> {
        if sid >= self.batch_pool.max_batch {
            return Err(BackendError::Shape(format!("Invalid slot id {sid}")));
        }
        self.batch_pool.slot_pos[sid] = 0;
        self.batch_pool.slot_ple_hist[sid] = [self.cfg.eos_token_id, self.cfg.eos_token_id];
        let s_u64 = sid as u64;
        for &p in &self.batch_pool.conv_states {
            self.nv.drv.memset_zero_async(
                p + s_u64 * self.batch_pool.conv_stride,
                self.batch_pool.conv_stride as usize,
                self.stream,
            )?;
        }
        for &p in &self.batch_pool.gdn_states {
            self.nv.drv.memset_zero_async(
                p + s_u64 * self.batch_pool.gdn_stride,
                self.batch_pool.gdn_stride as usize,
                self.stream,
            )?;
        }
        self.nv.drv.memset_zero_async(
            self.batch_pool.ple_conv_states + s_u64 * self.batch_pool.ple_conv_stride,
            self.batch_pool.ple_conv_stride as usize,
            self.stream,
        )?;
        Ok(())
    }

    pub fn reset_state(&mut self) -> Result<(), BackendError> {
        self.batch_reset_slot(0)?;
        self.nv.drv.sync_stream(self.stream)
    }

    fn run_hc_mix(
        &self,
        hc: &HcWeights,
        d_out: CuDevicePtr,
        m: u32,
        do_combine: bool,
        has_inj: bool,
    ) -> Result<(), BackendError> {
        let h = self.cfg.hidden_size as u32;
        let hc_c = self.cfg.hc_count as u32;
        let hc_dim = self.cfg.hc_dim() as u32;
        let lr = self.cfg.hc_lowrank as u32;
        let inv_hc = 1.0f32 / (hc_c as f32);

        self.nv.launch_q4_hc_combine_norm(
            self.d_h,
            self.d_blk_out,
            self.d_hc_inj,
            hc.hc_norm,
            self.d_xn,
            m,
            h,
            hc_c,
            self.cfg.rms_norm_eps,
            do_combine,
            has_inj,
            self.stream,
        )?;
        DenseLinearBlock::new(hc_dim, lr).forward_gpu(
            &self.nv,
            self.d_xn,
            DenseWeight::Bf16(hc.down),
            self.d_hc_down,
            m,
            false,
            self.stream,
        )?;
        let (o_inj, n_inj) = if let Some(iw) = hc.inject {
            DenseLinearBlock::new(hc_dim, hc_c).forward_gpu(
                &self.nv,
                self.d_xn,
                DenseWeight::Bf16(iw),
                self.d_hc_inj,
                m,
                false,
                self.stream,
            )?;
            (self.d_hc_inj, m * hc_c)
        } else {
            (0, 0)
        };
        self.nv
            .launch_q4_hc_post_down(self.d_hc_down, o_inj, m * lr, n_inj, inv_hc, self.stream)?;
        DenseLinearBlock::new(lr, hc_dim).forward_gpu(
            &self.nv,
            self.d_hc_down,
            DenseWeight::Bf16(hc.up),
            self.d_hc_up,
            m,
            false,
            self.stream,
        )?;
        self.nv
            .launch_q4_hc_gate_mix(self.d_xn, self.d_hc_up, d_out, m, h, hc_c, self.stream)
    }

    fn run_moe_and_shared(&self, lw: &MoeLayerWeights, m: u32) -> Result<(), BackendError> {
        let h = self.cfg.hidden_size as u32;
        let sh_id = self.cfg.shared_expert_intermediate_size as u32;
        let sl = self.slab_layout;
        self.moe_block.forward_general_nvfp4_gpu(
            &self.nv,
            self.d_block_in,
            lw.router_gate,
            self.d_router,
            self.d_top_eids,
            self.d_top_wts,
            lw.d_slab,
            lw.d_scale2,
            self.d_bkt_pairs,
            self.d_bkt_wts,
            self.d_bkt_cnt,
            self.d_moe_act,
            self.d_moe_tmp,
            self.d_blk_out,
            sl.exp_stride,
            sl.off_gw,
            sl.off_gs,
            sl.off_uw,
            sl.off_us,
            sl.off_dw,
            sl.off_ds,
            m,
            self.prefill_chunk as u32,
            self.stream,
        )?;
        // Shared expert SwiGLU + sigmoid scalar gate accumulation
        DenseLinearBlock::new(h, sh_id).forward_gpu(
            &self.nv,
            self.d_block_in,
            DenseWeight::Bf16(lw.shared_gate),
            self.d_sh_gate,
            m,
            false,
            self.stream,
        )?;
        DenseLinearBlock::new(h, sh_id).forward_gpu(
            &self.nv,
            self.d_block_in,
            DenseWeight::Bf16(lw.shared_up),
            self.d_sh_up,
            m,
            false,
            self.stream,
        )?;
        self.nv
            .launch_swiglu(self.d_sh_gate, self.d_sh_up, self.d_sh_gate, m * sh_id, self.stream)?;
        DenseLinearBlock::new(sh_id, h).forward_gpu(
            &self.nv,
            self.d_sh_gate,
            DenseWeight::Bf16(lw.shared_down),
            self.d_sh_out,
            m,
            false,
            self.stream,
        )?;
        DenseLinearBlock::new(h, 1).forward_gpu(
            &self.nv,
            self.d_block_in,
            DenseWeight::Bf16(lw.shared_scalar),
            self.d_sh_scalar,
            m,
            false,
            self.stream,
        )?;
        self.nv.launch_q4_shared_gate_accum(
            self.d_blk_out,
            self.d_sh_out,
            self.d_sh_scalar,
            m,
            h,
            self.stream,
        )
    }

    /// Forward `m` consecutive tokens on one slot `sid` (prefill or single-slot decode).
    /// When `compute_last_logit` is true, writes row 0 of `d_logits` for the last token `m - 1`.
    fn forward_single_slot(
        &mut self,
        sid: usize,
        tokens: &[u32],
        compute_last_logit: bool,
    ) -> Result<(), BackendError> {
        let m = tokens.len();
        if m == 0 || m > self.prefill_chunk {
            return Err(BackendError::Shape(format!(
                "forward_single_slot m={m} out of range 1..={}",
                self.prefill_chunk
            )));
        }
        let pos = self.batch_pool.slot_pos[sid];
        if pos + m > self.max_seq {
            return Err(BackendError::Shape(format!(
                "Sequence length {} exceeds max_seq {}",
                pos + m,
                self.max_seq
            )));
        }
        let phase = if m > 1 { ExecPhase::Prefill } else { ExecPhase::Decode };
        self.nv.set_exec_phase(phase);

        // Upload token IDs and start pos
        self.nv.drv.upload_into_stream(self.d_tok_ids, tokens, self.stream)?;
        let pos_u32 = pos as u32;
        self.nv.drv.upload_into_stream(self.d_single_pos, &[pos_u32], self.stream)?;

        // Lookup PLE embeddings on CPU before GPU loop
        if let Some(ref pt) = self.ple_table {
            let ple_f32 = pt.lookup_tokens(
                &mut self.batch_pool.slot_ple_hist[sid],
                tokens,
                self.cfg.eos_token_id,
            )?;
            self.nv.drv.upload_into_stream(self.d_ple_emb, &ple_f32, self.stream)?;
        }

        let m_u32 = m as u32;
        let h = self.cfg.hidden_size as u32;
        let hc_c = self.cfg.hc_count as u32;
        let hc_dim = self.cfg.hc_dim() as u32;
        let qkv_dim = self.cfg.qkv_dim() as u32;
        let v_dim = self.cfg.gdn_v_dim() as u32;
        let nk = self.cfg.linear_num_key_heads as u32;
        let nv_h = self.cfg.linear_num_value_heads as u32;
        let nq = self.cfg.num_attention_heads as u32;
        let nkv = self.cfg.num_key_value_heads as u32;
        let full_q_dim = self.cfg.full_q_dim() as u32;
        let full_kv_dim = self.cfg.full_kv_dim() as u32;
        let s_u64 = sid as u64;

        self.nv.launch_q4_embed_gather_bf16_to_hc(
            self.d_embed_bf16,
            self.d_tok_ids,
            self.d_h,
            m_u32,
            h,
            hc_c,
            self.cfg.vocab_size as u32,
            self.stream,
        )?;

        let mut pending_combine = false;
        for l in 0..self.cfg.num_hidden_layers {
            if self.cfg.ple_layer_idx == Some(l) {
                if pending_combine {
                    self.nv.launch_q4_hc_combine_norm(
                        self.d_h,
                        self.d_blk_out,
                        self.d_hc_inj,
                        self.layers[l].attn_hc.hc_norm,
                        self.d_xn,
                        m_u32,
                        h,
                        hc_c,
                        self.cfg.rms_norm_eps,
                        true,
                        true,
                        self.stream,
                    )?;
                    pending_combine = false;
                }
                if let Some(ref pg) = self.ple_gpu {
                    DenseLinearBlock::new(self.cfg.ple_embed_dim as u32, hc_dim).forward_gpu(
                        &self.nv,
                        self.d_ple_emb,
                        DenseWeight::Bf16(pg.key_proj),
                        self.d_ple_key,
                        m_u32,
                        false,
                        self.stream,
                    )?;
                    DenseLinearBlock::new(self.cfg.ple_embed_dim as u32, h).forward_gpu(
                        &self.nv,
                        self.d_ple_emb,
                        DenseWeight::Bf16(pg.value_proj),
                        self.d_ple_val,
                        m_u32,
                        false,
                        self.stream,
                    )?;
                    self.nv.launch_q4_ple_gate(
                        self.d_ple_key,
                        self.d_ple_val,
                        self.d_h,
                        pg.norm_key,
                        pg.norm_query,
                        pg.norm_conv,
                        self.d_ple_gv,
                        self.d_ple_gvn,
                        m_u32,
                        h,
                        hc_c,
                        self.cfg.rms_norm_eps,
                        self.stream,
                    )?;
                    let ple_st = self.batch_pool.ple_conv_states
                        + s_u64 * self.batch_pool.ple_conv_stride;
                    self.nv.launch_q4_ple_dilated_conv_add(
                        self.d_ple_gv,
                        self.d_ple_gvn,
                        ple_st,
                        pg.conv1d_w,
                        self.d_h,
                        m_u32,
                        hc_dim,
                        self.stream,
                    )?;
                }
            }

            self.run_hc_mix(
                &self.layers[l].attn_hc,
                self.d_block_in,
                m_u32,
                pending_combine,
                pending_combine,
            )?;

            let sub = self.layer_to_subidx[l];
            match &self.layers[l].mixer {
                MixerWeights::Linear(lw) => {
                    DenseLinearBlock::new(h, qkv_dim).forward_gpu(
                        &self.nv,
                        self.d_block_in,
                        DenseWeight::Bf16(lw.in_proj_qkv),
                        self.d_qkv,
                        m_u32,
                        false,
                        self.stream,
                    )?;
                    DenseLinearBlock::new(h, v_dim).forward_gpu(
                        &self.nv,
                        self.d_block_in,
                        DenseWeight::Bf16(lw.in_proj_z),
                        self.d_z,
                        m_u32,
                        false,
                        self.stream,
                    )?;
                    DenseLinearBlock::new(h, nv_h).forward_gpu(
                        &self.nv,
                        self.d_block_in,
                        DenseWeight::Bf16(lw.in_proj_a),
                        self.d_a,
                        m_u32,
                        false,
                        self.stream,
                    )?;
                    DenseLinearBlock::new(h, nv_h).forward_gpu(
                        &self.nv,
                        self.d_block_in,
                        DenseWeight::Bf16(lw.in_proj_b),
                        self.d_b,
                        m_u32,
                        false,
                        self.stream,
                    )?;
                    let conv_st = self.batch_pool.conv_states[sub]
                        + s_u64 * self.batch_pool.conv_stride;
                    let gdn_st = self.batch_pool.gdn_states[sub]
                        + s_u64 * self.batch_pool.gdn_stride;
                    self.nv.launch_q4_conv1d_silu(
                        self.d_qkv,
                        conv_st,
                        lw.conv1d_w,
                        self.d_qkv_conv,
                        m_u32,
                        qkv_dim,
                        self.stream,
                    )?;
                    self.gdn_block.forward_gpu(
                        &self.nv,
                        self.d_qkv_conv,
                        self.d_a,
                        self.d_b,
                        lw.a_log,
                        lw.dt_bias,
                        gdn_st,
                        self.d_attn_tmp,
                        self.d_wy_scratch,
                        self.d_wy_decay,
                        m_u32,
                        nk,
                        self.stream,
                    )?;
                    self.nv.launch_q4_rmsnorm_gated_sigmoid(
                        self.d_attn_tmp,
                        self.d_z,
                        lw.norm_w,
                        self.d_attn_out,
                        m_u32 * nv_h,
                        self.cfg.rms_norm_eps,
                        self.stream,
                    )?;
                    DenseLinearBlock::new(v_dim, h).forward_gpu(
                        &self.nv,
                        self.d_attn_out,
                        DenseWeight::Bf16(lw.out_proj),
                        self.d_blk_out,
                        m_u32,
                        false,
                        self.stream,
                    )?;
                }
                MixerWeights::Full(fw) => {
                    DenseLinearBlock::new(h, full_q_dim * 2).forward_gpu(
                        &self.nv,
                        self.d_block_in,
                        DenseWeight::Bf16(fw.q_proj),
                        self.d_qkv,
                        m_u32,
                        false,
                        self.stream,
                    )?;
                    DenseLinearBlock::new(h, full_kv_dim).forward_gpu(
                        &self.nv,
                        self.d_block_in,
                        DenseWeight::Bf16(fw.k_proj),
                        self.d_k_in,
                        m_u32,
                        false,
                        self.stream,
                    )?;
                    DenseLinearBlock::new(h, full_kv_dim).forward_gpu(
                        &self.nv,
                        self.d_block_in,
                        DenseWeight::Bf16(fw.v_proj),
                        self.d_v_in,
                        m_u32,
                        false,
                        self.stream,
                    )?;
                    let kc = self.batch_pool.k_caches[sub] + s_u64 * self.batch_pool.kv_stride;
                    let vc = self.batch_pool.v_caches[sub] + s_u64 * self.batch_pool.kv_stride;
                    self.nv.launch_q38_full_attn_prep(
                        self.d_qkv,
                        self.d_k_in,
                        self.d_v_in,
                        fw.q_norm,
                        fw.k_norm,
                        self.d_rope_cos,
                        self.d_rope_sin,
                        self.d_q_split,
                        self.d_q_gate,
                        kc,
                        vc,
                        self.d_single_pos,
                        m_u32,
                        nq,
                        nkv,
                        self.cfg.rms_norm_eps,
                        self.stream,
                    )?;
                    self.nv.launch_q38_gqa_attn_gated(
                        self.d_q_split,
                        self.d_q_gate,
                        kc,
                        vc,
                        self.d_attn_out,
                        self.d_single_pos,
                        m_u32,
                        nq,
                        nkv,
                        self.stream,
                    )?;
                    DenseLinearBlock::new(full_q_dim, h).forward_gpu(
                        &self.nv,
                        self.d_attn_out,
                        DenseWeight::Bf16(fw.o_proj),
                        self.d_blk_out,
                        m_u32,
                        false,
                        self.stream,
                    )?;
                }
            }

            self.run_hc_mix(&self.layers[l].mlp_hc, self.d_block_in, m_u32, true, true)?;
            self.run_moe_and_shared(&self.layers[l].moe, m_u32)?;
            pending_combine = true;
        }

        self.batch_pool.slot_pos[sid] = pos + m;

        if compute_last_logit {
            self.run_hc_mix(&self.final_hc, self.d_block_in, m_u32, pending_combine, pending_combine)?;
            let last_ptr = self.d_block_in + ((m - 1) * self.cfg.hidden_size * 4) as u64;
            DenseLinearBlock::new(h, self.cfg.vocab_size as u32).forward_gpu(
                &self.nv,
                last_ptr,
                DenseWeight::Bf16(self.d_lm_head_bf16),
                self.d_logits,
                1,
                false,
                self.stream,
            )?;
            self.nv.launch_q4_argmax_part64(
                self.d_logits,
                self.d_am_vals,
                self.d_am_idxs,
                1,
                self.cfg.vocab_size as u32,
                self.stream,
            )?;
        }
        Ok(())
    }

    /// Forward `B` active decode slots in lockstep (`1` token per slot) — 0-ULP batch-invariant!
    fn forward_batch_decode(
        &mut self,
        sids: &[usize],
        tokens: &[u32],
    ) -> Result<(), BackendError> {
        let b = sids.len();
        if b == 0 || b > self.batch_pool.max_batch || b != tokens.len() {
            return Err(BackendError::Shape(format!("Invalid batch decode size b={b}")));
        }
        self.nv.set_exec_phase(ExecPhase::Decode);

        let mut sid_u32 = Vec::with_capacity(b);
        let mut pos_u32 = Vec::with_capacity(b);
        for &sid in sids {
            let p = self.batch_pool.slot_pos[sid];
            if p >= self.max_seq {
                return Err(BackendError::Shape(format!("Slot {sid} pos {p} >= max_seq {}", self.max_seq)));
            }
            sid_u32.push(sid as u32);
            pos_u32.push(p as u32);
        }
        self.nv.drv.upload_into_stream(self.d_tok_ids, tokens, self.stream)?;
        self.nv.drv.upload_into_stream(self.batch_pool.d_slot_ids, &sid_u32, self.stream)?;
        self.nv.drv.upload_into_stream(self.batch_pool.d_pos_arr, &pos_u32, self.stream)?;

        if let Some(ref pt) = self.ple_table {
            let mut ple_batch = Vec::with_capacity(b * self.cfg.ple_embed_dim);
            for (i, &sid) in sids.iter().enumerate() {
                let row = pt.lookup_tokens(
                    &mut self.batch_pool.slot_ple_hist[sid],
                    &tokens[i..i + 1],
                    self.cfg.eos_token_id,
                )?;
                ple_batch.extend_from_slice(&row);
            }
            self.nv.drv.upload_into_stream(self.d_ple_emb, &ple_batch, self.stream)?;
        }

        let b_u32 = b as u32;
        if self.use_graphs {
            if let Some(exec) = self.decode_graphs[b] {
                self.nv.drv.launch_graph(exec, self.stream)?;
            } else {
                self.nv.drv.sync_stream(self.stream)?;
                self.nv.drv.begin_capture(self.stream)?;
                let cap_res = self.forward_batch_decode_body(b_u32);
                match (cap_res, self.nv.drv.end_capture(self.stream)) {
                    (Ok(()), Ok(graph)) => {
                        match self.nv.drv.instantiate_graph(graph) {
                            Ok(exec) => {
                                self.nv.drv.destroy_graph(graph);
                                self.decode_graphs[b] = Some(exec);
                                self.nv.drv.launch_graph(exec, self.stream)?;
                            }
                            Err(_) => {
                                self.nv.drv.destroy_graph(graph);
                                self.use_graphs = false;
                                self.forward_batch_decode_body(b_u32)?;
                            }
                        }
                    }
                    (Err(e), Ok(graph)) => {
                        self.nv.drv.destroy_graph(graph);
                        return Err(e);
                    }
                    (Ok(()), Err(_)) => {
                        self.use_graphs = false;
                        self.forward_batch_decode_body(b_u32)?;
                    }
                    (Err(e), Err(_)) => return Err(e),
                }
            }
        } else {
            self.forward_batch_decode_body(b_u32)?;
        }
        for &sid in sids {
            self.batch_pool.slot_pos[sid] += 1;
        }
        Ok(())
    }

    fn forward_batch_decode_body(&self, b_u32: u32) -> Result<(), BackendError> {
        let h = self.cfg.hidden_size as u32;
        let hc_c = self.cfg.hc_count as u32;
        let hc_dim = self.cfg.hc_dim() as u32;
        let qkv_dim = self.cfg.qkv_dim() as u32;
        let v_dim = self.cfg.gdn_v_dim() as u32;
        let nk = self.cfg.linear_num_key_heads as u32;
        let nv_h = self.cfg.linear_num_value_heads as u32;
        let nq = self.cfg.num_attention_heads as u32;
        let nkv = self.cfg.num_key_value_heads as u32;
        let full_q_dim = self.cfg.full_q_dim() as u32;
        let full_kv_dim = self.cfg.full_kv_dim() as u32;

        self.nv.launch_q4_embed_gather_bf16_to_hc(
            self.d_embed_bf16,
            self.d_tok_ids,
            self.d_h,
            b_u32,
            h,
            hc_c,
            self.cfg.vocab_size as u32,
            self.stream,
        )?;

        let mut pending_combine = false;
        for l in 0..self.cfg.num_hidden_layers {
            if self.cfg.ple_layer_idx == Some(l) {
                if pending_combine {
                    self.nv.launch_q4_hc_combine_norm(
                        self.d_h,
                        self.d_blk_out,
                        self.d_hc_inj,
                        self.layers[l].attn_hc.hc_norm,
                        self.d_xn,
                        b_u32,
                        h,
                        hc_c,
                        self.cfg.rms_norm_eps,
                        true,
                        true,
                        self.stream,
                    )?;
                    pending_combine = false;
                }
                if let Some(ref pg) = self.ple_gpu {
                    DenseLinearBlock::new(self.cfg.ple_embed_dim as u32, hc_dim).forward_gpu(
                        &self.nv,
                        self.d_ple_emb,
                        DenseWeight::Bf16(pg.key_proj),
                        self.d_ple_key,
                        b_u32,
                        false,
                        self.stream,
                    )?;
                    DenseLinearBlock::new(self.cfg.ple_embed_dim as u32, h).forward_gpu(
                        &self.nv,
                        self.d_ple_emb,
                        DenseWeight::Bf16(pg.value_proj),
                        self.d_ple_val,
                        b_u32,
                        false,
                        self.stream,
                    )?;
                    self.nv.launch_q4_ple_gate(
                        self.d_ple_key,
                        self.d_ple_val,
                        self.d_h,
                        pg.norm_key,
                        pg.norm_query,
                        pg.norm_conv,
                        self.d_ple_gv,
                        self.d_ple_gvn,
                        b_u32,
                        h,
                        hc_c,
                        self.cfg.rms_norm_eps,
                        self.stream,
                    )?;
                    self.nv.launch_q4_ple_dilated_conv_add_batched(
                        self.d_ple_gv,
                        self.d_ple_gvn,
                        self.batch_pool.ple_conv_states,
                        pg.conv1d_w,
                        self.d_h,
                        self.batch_pool.d_slot_ids,
                        b_u32,
                        hc_dim,
                        self.batch_pool.ple_conv_stride,
                        self.stream,
                    )?;
                }
            }

            self.run_hc_mix(
                &self.layers[l].attn_hc,
                self.d_block_in,
                b_u32,
                pending_combine,
                pending_combine,
            )?;

            let sub = self.layer_to_subidx[l];
            match &self.layers[l].mixer {
                MixerWeights::Linear(lw) => {
                    DenseLinearBlock::new(h, qkv_dim).forward_gpu(
                        &self.nv,
                        self.d_block_in,
                        DenseWeight::Bf16(lw.in_proj_qkv),
                        self.d_qkv,
                        b_u32,
                        false,
                        self.stream,
                    )?;
                    DenseLinearBlock::new(h, v_dim).forward_gpu(
                        &self.nv,
                        self.d_block_in,
                        DenseWeight::Bf16(lw.in_proj_z),
                        self.d_z,
                        b_u32,
                        false,
                        self.stream,
                    )?;
                    DenseLinearBlock::new(h, nv_h).forward_gpu(
                        &self.nv,
                        self.d_block_in,
                        DenseWeight::Bf16(lw.in_proj_a),
                        self.d_a,
                        b_u32,
                        false,
                        self.stream,
                    )?;
                    DenseLinearBlock::new(h, nv_h).forward_gpu(
                        &self.nv,
                        self.d_block_in,
                        DenseWeight::Bf16(lw.in_proj_b),
                        self.d_b,
                        b_u32,
                        false,
                        self.stream,
                    )?;
                    self.nv.launch_q4_conv1d_silu_batched(
                        self.d_qkv,
                        self.batch_pool.conv_states[sub],
                        lw.conv1d_w,
                        self.d_qkv_conv,
                        self.batch_pool.d_slot_ids,
                        b_u32,
                        qkv_dim,
                        self.batch_pool.conv_stride,
                        self.stream,
                    )?;
                    self.nv.launch_q38_gdn_step_batched(
                        self.d_qkv_conv,
                        self.d_a,
                        self.d_b,
                        lw.a_log,
                        lw.dt_bias,
                        self.batch_pool.gdn_states[sub],
                        self.d_attn_tmp,
                        self.batch_pool.d_slot_ids,
                        b_u32,
                        nk,
                        nv_h,
                        self.batch_pool.gdn_stride,
                        self.stream,
                    )?;
                    self.nv.launch_q4_rmsnorm_gated_sigmoid(
                        self.d_attn_tmp,
                        self.d_z,
                        lw.norm_w,
                        self.d_attn_out,
                        b_u32 * nv_h,
                        self.cfg.rms_norm_eps,
                        self.stream,
                    )?;
                    DenseLinearBlock::new(v_dim, h).forward_gpu(
                        &self.nv,
                        self.d_attn_out,
                        DenseWeight::Bf16(lw.out_proj),
                        self.d_blk_out,
                        b_u32,
                        false,
                        self.stream,
                    )?;
                }
                MixerWeights::Full(fw) => {
                    DenseLinearBlock::new(h, full_q_dim * 2).forward_gpu(
                        &self.nv,
                        self.d_block_in,
                        DenseWeight::Bf16(fw.q_proj),
                        self.d_qkv,
                        b_u32,
                        false,
                        self.stream,
                    )?;
                    DenseLinearBlock::new(h, full_kv_dim).forward_gpu(
                        &self.nv,
                        self.d_block_in,
                        DenseWeight::Bf16(fw.k_proj),
                        self.d_k_in,
                        b_u32,
                        false,
                        self.stream,
                    )?;
                    DenseLinearBlock::new(h, full_kv_dim).forward_gpu(
                        &self.nv,
                        self.d_block_in,
                        DenseWeight::Bf16(fw.v_proj),
                        self.d_v_in,
                        b_u32,
                        false,
                        self.stream,
                    )?;
                    self.nv.launch_q38_full_attn_prep_batched(
                        self.d_qkv,
                        self.d_k_in,
                        self.d_v_in,
                        fw.q_norm,
                        fw.k_norm,
                        self.d_rope_cos,
                        self.d_rope_sin,
                        self.d_q_split,
                        self.d_q_gate,
                        self.batch_pool.k_caches[sub],
                        self.batch_pool.v_caches[sub],
                        self.batch_pool.d_slot_ids,
                        self.batch_pool.d_pos_arr,
                        self.batch_pool.kv_stride,
                        b_u32,
                        nq,
                        nkv,
                        self.cfg.rms_norm_eps,
                        self.stream,
                    )?;
                    self.nv.launch_q38_gqa_attn_gated_batched(
                        self.d_q_split,
                        self.d_q_gate,
                        self.batch_pool.k_caches[sub],
                        self.batch_pool.v_caches[sub],
                        self.d_attn_out,
                        self.batch_pool.d_slot_ids,
                        self.batch_pool.d_pos_arr,
                        self.batch_pool.kv_stride,
                        b_u32,
                        nq,
                        nkv,
                        self.stream,
                    )?;
                    DenseLinearBlock::new(full_q_dim, h).forward_gpu(
                        &self.nv,
                        self.d_attn_out,
                        DenseWeight::Bf16(fw.o_proj),
                        self.d_blk_out,
                        b_u32,
                        false,
                        self.stream,
                    )?;
                }
            }

            self.run_hc_mix(&self.layers[l].mlp_hc, self.d_block_in, b_u32, true, true)?;
            self.run_moe_and_shared(&self.layers[l].moe, b_u32)?;
            pending_combine = true;
        }

        self.run_hc_mix(&self.final_hc, self.d_block_in, b_u32, pending_combine, pending_combine)?;
        DenseLinearBlock::new(h, self.cfg.vocab_size as u32).forward_gpu(
            &self.nv,
            self.d_block_in,
            DenseWeight::Bf16(self.d_lm_head_bf16),
            self.d_logits,
            b_u32,
            false,
            self.stream,
        )?;
        self.nv.launch_q4_argmax_part64(
            self.d_logits,
            self.d_am_vals,
            self.d_am_idxs,
            b_u32,
            self.cfg.vocab_size as u32,
            self.stream,
        )
    }

    pub fn eval_next_token_logits(&mut self, prompt_tokens: &[u32]) -> Result<Vec<f32>, BackendError> {
        if prompt_tokens.is_empty() {
            return Err(BackendError::Shape("Empty prompt".into()));
        }
        self.batch_reset_slot(0)?;
        let mut off = 0usize;
        while off < prompt_tokens.len() {
            let take = self.prefill_chunk.min(prompt_tokens.len() - off);
            let is_last = off + take == prompt_tokens.len();
            self.forward_single_slot(0, &prompt_tokens[off..off + take], is_last)?;
            off += take;
        }
        self.nv.drv.sync_stream(self.stream)?;
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        self.nv.drv.download(self.d_logits, &mut logits)?;
        Ok(logits)
    }

    pub fn batch_prefill_chunk_sampled(
        &mut self,
        sid: usize,
        tokens: &[u32],
        compute_logits: bool,
        spec: SampleSpec,
        step_idx: u64,
    ) -> Result<Option<SampledToken>, BackendError> {
        self.forward_single_slot(sid, tokens, compute_logits)?;
        if !compute_logits {
            return Ok(None);
        }
        let toks = self.sampler.sample_batch(
            &self.nv,
            self.stream,
            self.d_logits,
            self.d_am_vals,
            self.d_am_idxs,
            self.cfg.vocab_size,
            &[spec],
            &[step_idx],
        )?;
        Ok(toks.into_iter().next())
    }

    pub fn batch_step_sampled(
        &mut self,
        sids: &[usize],
        tokens: &[u32],
        specs: &[SampleSpec],
        step_idxs: &[u64],
    ) -> Result<Vec<SampledToken>, BackendError> {
        self.forward_batch_decode(sids, tokens)?;
        self.sampler.sample_batch(
            &self.nv,
            self.stream,
            self.d_logits,
            self.d_am_vals,
            self.d_am_idxs,
            self.cfg.vocab_size,
            specs,
            step_idxs,
        )
    }

    pub fn generate<F>(
        &mut self,
        prompt_tokens: &[u32],
        params: &GenParams,
        mut on_token: F,
    ) -> Result<GenStats, BackendError>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_sampled(prompt_tokens, params, |st| on_token(st.token_id))
    }

    pub fn generate_sampled<F>(
        &mut self,
        prompt_tokens: &[u32],
        params: &GenParams,
        mut on_token: F,
    ) -> Result<GenStats, BackendError>
    where
        F: FnMut(SampledToken) -> bool,
    {
        if prompt_tokens.is_empty() {
            return Err(BackendError::Shape("Empty prompt".into()));
        }
        let t_prefill = Instant::now();
        self.batch_reset_slot(0)?;
        let spec = params.sample_spec();
        let mut first_tok: Option<SampledToken> = None;
        let mut off = 0usize;
        while off < prompt_tokens.len() {
            let take = self.prefill_chunk.min(prompt_tokens.len() - off);
            let is_last = off + take == prompt_tokens.len();
            first_tok = self.batch_prefill_chunk_sampled(0, &prompt_tokens[off..off + take], is_last, spec, 0)?;
            off += take;
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let mut stats = GenStats {
            prompt_tokens: prompt_tokens.len(),
            prefill_ms,
            ..GenStats::default()
        };
        let t_dec = Instant::now();
        let mut cur = match first_tok {
            Some(t) => t,
            None => return Ok(stats),
        };
        for step in 0..params.max_new_tokens {
            stats.generated_tokens += 1;
            let stop = cur.token_id == self.cfg.eos_token_id
                || cur.token_id == self.cfg.pad_eos_token_id
                || params.stop_token_ids.contains(&cur.token_id);
            if stop || !on_token(cur.clone()) || step + 1 >= params.max_new_tokens {
                break;
            }
            let next = self.batch_step_sampled(&[0], &[cur.token_id], &[spec], &[(step + 1) as u64])?;
            cur = next.into_iter().next().unwrap();
        }
        stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        Ok(stats)
    }

    pub fn generate_batch(
        &mut self,
        reqs: &[(&[u32], usize, &[u32])],
    ) -> Result<(Vec<BatchGenResult>, f64), BackendError> {
        let t0 = Instant::now();
        let mut results = Vec::with_capacity(reqs.len());
        for &(prompt, max_toks, stops) in reqs {
            let mut out_toks = Vec::with_capacity(max_toks);
            let mut params = GenParams::default();
            params.max_new_tokens = max_toks;
            params.stop_token_ids = stops.to_vec();
            let st = self.generate(prompt, &params, |tid| {
                out_toks.push(tid);
                true
            })?;
            results.push(BatchGenResult {
                token_ids: out_toks,
                prefill_ms: st.prefill_ms,
                decode_ms: st.decode_ms,
            });
        }
        Ok((results, t0.elapsed().as_secs_f64() * 1000.0))
    }
}

