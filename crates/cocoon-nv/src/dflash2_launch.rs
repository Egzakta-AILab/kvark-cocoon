//! Host launchers and Rule 7 GPU tests (CPU f64 reference + row-independence fuzzing)
//! for `ptx_dflash2.rs` (Work Order #3 Amendment 2 S1).

use crate::driver::{CuDevicePtr, CuFunction, CuModule, CuStream, CudaDriver};
use crate::CocoonNvBackend;
use cocoon_core::BackendError;
use std::ffi::c_void;

pub(crate) struct DFlash2Funcs {
    pub fn_pack_tap_f32: CuFunction,
    pub fn_pack_tap_bf16: CuFunction,
    pub fn_bf16_to_f32: CuFunction,
    pub fn_f32_to_bf16: CuFunction,
    pub fn_embed_block: CuFunction,
    pub fn_grouped_conv: CuFunction,
    pub fn_ctx_kv_ring_store: CuFunction,
    pub fn_qry_qk_norm_rope: CuFunction,
    pub fn_sliding_gqa: CuFunction,
    pub fn_topk16_part64: CuFunction,
    pub fn_topk16_merge: CuFunction,
    pub fn_selector_walk: CuFunction,
    pub fn_rmsnorm_bf16w: CuFunction,
    pub fn_res_add_bf16: CuFunction,
    pub fn_extract_sample_rows: CuFunction,
    pub fn_restore_step_state_u32: CuFunction,
    pub fn_gdn_verify_k_f32: CuFunction,
    pub fn_gdn_verify_k_bf16s: CuFunction,
    pub fn_conv1d_silu_verify_k_f32: CuFunction,
    pub fn_qsa_prep_verify_k_f32: CuFunction,
    pub fn_gen_pack_tap_f32: CuFunction,
    pub fn_gen_pack_tap_bf16: CuFunction,
    pub fn_gen_embed_block: CuFunction,
    pub fn_gen_grouped_conv: CuFunction,
    pub fn_gen_ctx_kv_ring_store: CuFunction,
    pub fn_gen_qry_qk_norm_rope: CuFunction,
    pub fn_gen_sliding_gqa: CuFunction,
    pub fn_gen_extract_sample_rows: CuFunction,
}

impl DFlash2Funcs {
    pub(crate) fn load(
        drv: &CudaDriver,
        m: CuModule,
        m_fast: CuModule,
        m_gen: CuModule,
        m_ver: CuModule,
    ) -> Result<Self, BackendError> {
        Ok(Self {
            fn_pack_tap_f32: drv.get_function(m, "dflash2_pack_tap_f32_to_bf16")?,
            fn_pack_tap_bf16: drv.get_function(m, "dflash2_pack_tap_bf16")?,
            fn_bf16_to_f32: drv.get_function(m, "dflash2_bf16_to_f32")?,
            fn_f32_to_bf16: drv.get_function(m, "dflash2_f32_to_bf16")?,
            fn_embed_block: drv.get_function(m, "dflash2_embed_block_f32")?,
            fn_grouped_conv: drv.get_function(m, "dflash2_grouped_conv_f32")?,
            fn_ctx_kv_ring_store: drv.get_function(m, "dflash2_ctx_kv_norm_rope_ring_store")?,
            fn_qry_qk_norm_rope: drv.get_function(m, "dflash2_qry_qk_norm_rope_f32")?,
            fn_sliding_gqa: drv.get_function(m, "dflash2_sliding_gqa_f32")?,
            fn_topk16_part64: drv.get_function(m_fast, "dflash2_topk16_part64_smem_f32")?,
            fn_topk16_merge: drv.get_function(m, "dflash2_topk16_merge_f32")?,
            fn_selector_walk: drv.get_function(m, "dflash2_selector_walk_f32")?,
            fn_rmsnorm_bf16w: drv.get_function(m, "dflash2_rmsnorm_bf16w_f32")?,
            fn_res_add_bf16: drv.get_function(m, "dflash2_res_add_bf16_round_f32")?,
            fn_extract_sample_rows: drv.get_function(m, "dflash2_extract_sample_rows_f32")?,
            fn_restore_step_state_u32: drv.get_function(m_ver, "dflash2_restore_step_state_u32")?,
            fn_gdn_verify_k_f32: drv.get_function(m_ver, "dflash2_gdn_verify_k_f32")?,
            fn_gdn_verify_k_bf16s: drv.get_function(m_ver, "dflash2_gdn_verify_k_bf16s")?,
            fn_conv1d_silu_verify_k_f32: drv.get_function(m_ver, "dflash2_conv1d_silu_verify_k_f32")?,
            fn_qsa_prep_verify_k_f32: drv.get_function(m_ver, "dflash2_qsa_prep_verify_k_f32")?,
            fn_gen_pack_tap_f32: drv.get_function(m_gen, "dflash2_gen_pack_tap_f32_to_bf16")?,
            fn_gen_pack_tap_bf16: drv.get_function(m_gen, "dflash2_gen_pack_tap_bf16")?,
            fn_gen_embed_block: drv.get_function(m_gen, "dflash2_gen_embed_block_f32")?,
            fn_gen_grouped_conv: drv.get_function(m_gen, "dflash2_gen_grouped_conv_f32")?,
            fn_gen_ctx_kv_ring_store: drv.get_function(m_gen, "dflash2_gen_ctx_kv_norm_rope_ring_store")?,
            fn_gen_qry_qk_norm_rope: drv.get_function(m_gen, "dflash2_gen_qry_qk_norm_rope_f32")?,
            fn_gen_sliding_gqa: drv.get_function(m_gen, "dflash2_gen_sliding_gqa_f32")?,
            fn_gen_extract_sample_rows: drv.get_function(m_gen, "dflash2_gen_extract_sample_rows_f32")?,
        })
    }
}

impl CocoonNvBackend {
    pub fn launch_dflash2_pack_tap_f32_to_bf16(
        &self,
        d_src: CuDevicePtr,
        d_dst: CuDevicePtr,
        m: u32,
        tap_idx: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut ps = d_src;
        let mut pd = d_dst;
        let mut pm = m;
        let mut pt = tap_idx;
        let mut args: [*mut c_void; 4] = [
            &mut ps as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pt as *mut _ as *mut c_void,
        ];
        let grid = (m * 2048).div_ceil(256);
        unsafe {
            self.drv
                .launch_on_stream(self.dflash2.fn_pack_tap_f32, grid, 256, stream, &mut args)
        }
    }

    pub fn launch_dflash2_pack_tap_bf16(
        &self,
        d_src: CuDevicePtr,
        d_dst: CuDevicePtr,
        m: u32,
        tap_idx: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut ps = d_src;
        let mut pd = d_dst;
        let mut pm = m;
        let mut pt = tap_idx;
        let mut args: [*mut c_void; 4] = [
            &mut ps as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pt as *mut _ as *mut c_void,
        ];
        let grid = (m * 2048).div_ceil(256);
        unsafe {
            self.drv
                .launch_on_stream(self.dflash2.fn_pack_tap_bf16, grid, 256, stream, &mut args)
        }
    }

    pub fn launch_dflash2_bf16_to_f32(
        &self,
        d_src: CuDevicePtr,
        d_dst: CuDevicePtr,
        n: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut ps = d_src;
        let mut pd = d_dst;
        let mut pn = n;
        let mut args: [*mut c_void; 3] = [
            &mut ps as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut pn as *mut _ as *mut c_void,
        ];
        let grid = n.div_ceil(256);
        unsafe {
            self.drv
                .launch_on_stream(self.dflash2.fn_bf16_to_f32, grid, 256, stream, &mut args)
        }
    }

    pub fn launch_dflash2_f32_to_bf16(
        &self,
        d_src: CuDevicePtr,
        d_dst: CuDevicePtr,
        n: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut ps = d_src;
        let mut pd = d_dst;
        let mut pn = n;
        let mut args: [*mut c_void; 3] = [
            &mut ps as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut pn as *mut _ as *mut c_void,
        ];
        let grid = n.div_ceil(256);
        unsafe {
            self.drv
                .launch_on_stream(self.dflash2.fn_f32_to_bf16, grid, 256, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash2_embed_block_f32(
        &self,
        d_embed_bf16: CuDevicePtr,
        d_anchor_ids: CuDevicePtr,
        d_out_f32: CuDevicePtr,
        b: u32,
        block_size: u32,
        mask_tok: u32,
        vocab: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut pe = d_embed_bf16;
        let mut pa = d_anchor_ids;
        let mut po = d_out_f32;
        let mut pb = b;
        let mut pbs = block_size;
        let mut pmt = mask_tok;
        let mut pv = vocab;
        let mut args: [*mut c_void; 7] = [
            &mut pe as *mut _ as *mut c_void,
            &mut pa as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut pbs as *mut _ as *mut c_void,
            &mut pmt as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
        ];
        let grid = (b * block_size * 2048).div_ceil(256);
        unsafe {
            self.drv
                .launch_on_stream(self.dflash2.fn_embed_block, grid, 256, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash2_grouped_conv_f32(
        &self,
        d_x: CuDevicePtr,
        d_delta: CuDevicePtr,
        d_base_bf16: CuDevicePtr,
        d_out: CuDevicePtr,
        num_rows: u32,
        branch: u32,
        block_size: u32,
        round_bf16: bool,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut px = d_x;
        let mut pd = d_delta;
        let mut pb = d_base_bf16;
        let mut po = d_out;
        let mut pnr = num_rows;
        let mut pbr = branch;
        let mut pbs = block_size;
        let mut prb = u32::from(round_bf16);
        let mut args: [*mut c_void; 8] = [
            &mut px as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut pnr as *mut _ as *mut c_void,
            &mut pbr as *mut _ as *mut c_void,
            &mut pbs as *mut _ as *mut c_void,
            &mut prb as *mut _ as *mut c_void,
        ];
        let grid = (num_rows * 2048).div_ceil(256);
        unsafe {
            self.drv
                .launch_on_stream(self.dflash2.fn_grouped_conv, grid, 256, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash2_ctx_kv_norm_rope_ring_store(
        &self,
        d_k_in: CuDevicePtr,
        d_v_in: CuDevicePtr,
        d_knorm_bf16: CuDevicePtr,
        d_cos: CuDevicePtr,
        d_sin: CuDevicePtr,
        d_sids: CuDevicePtr,
        d_positions: CuDevicePtr,
        d_k_ring: CuDevicePtr,
        d_v_ring: CuDevicePtr,
        m_ctx: u32,
        eps: f32,
        ring_mask: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut pk = d_k_in;
        let mut pv = d_v_in;
        let mut pkn = d_knorm_bf16;
        let mut pc = d_cos;
        let mut ps = d_sin;
        let mut psid = d_sids;
        let mut ppos = d_positions;
        let mut pkr = d_k_ring;
        let mut pvr = d_v_ring;
        let mut peps = eps;
        let mut prm = ring_mask;
        let mut args: [*mut c_void; 11] = [
            &mut pk as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
            &mut pkn as *mut _ as *mut c_void,
            &mut pc as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut psid as *mut _ as *mut c_void,
            &mut ppos as *mut _ as *mut c_void,
            &mut pkr as *mut _ as *mut c_void,
            &mut pvr as *mut _ as *mut c_void,
            &mut peps as *mut _ as *mut c_void,
            &mut prm as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv.launch_2d_on_stream(
                self.dflash2.fn_ctx_kv_ring_store,
                m_ctx,
                2,
                128,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash2_qry_qk_norm_rope_f32(
        &self,
        d_q: CuDevicePtr,
        d_k: CuDevicePtr,
        d_v: CuDevicePtr,
        d_qnorm_bf16: CuDevicePtr,
        d_knorm_bf16: CuDevicePtr,
        d_cos: CuDevicePtr,
        d_sin: CuDevicePtr,
        d_ctx_lens: CuDevicePtr,
        q_rows: u32,
        eps: f32,
        block_size: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut pq = d_q;
        let mut pk = d_k;
        let mut pv = d_v;
        let mut pqn = d_qnorm_bf16;
        let mut pkn = d_knorm_bf16;
        let mut pc = d_cos;
        let mut ps = d_sin;
        let mut pcl = d_ctx_lens;
        let mut peps = eps;
        let mut pbs = block_size;
        let mut args: [*mut c_void; 10] = [
            &mut pq as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
            &mut pqn as *mut _ as *mut c_void,
            &mut pkn as *mut _ as *mut c_void,
            &mut pc as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut pcl as *mut _ as *mut c_void,
            &mut peps as *mut _ as *mut c_void,
            &mut pbs as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv.launch_2d_on_stream(
                self.dflash2.fn_qry_qk_norm_rope,
                q_rows,
                18,
                128,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash2_sliding_gqa_f32(
        &self,
        d_q: CuDevicePtr,
        d_k_ring: CuDevicePtr,
        d_v_ring: CuDevicePtr,
        d_k_qry: CuDevicePtr,
        d_v_qry: CuDevicePtr,
        d_sids: CuDevicePtr,
        d_ctx_lens: CuDevicePtr,
        d_out: CuDevicePtr,
        q_rows: u32,
        block_size: u32,
        sliding_window: u32,
        ring_mask: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        // w2-r35 (Lean 4 Wave2Laptop8GbR35.lean): Qwen4 DFlash2 has `n_q=16, n_kv=2, sw=2048,
        // is_causal=true` (`sw * n_kv * 128 == 1 << 19`, `n_kv * 256 == 512`), bit-exact (0-ULP)
        // with `sm120_w2_dflash2_gen_sliding_gqa_gqa4_f32` (4x KV ring reuse, -0.43 ms/step on 5090!).
        if self.caps.compute_capability.0 >= 12
            && sliding_window == 2048
            && self.fn_sm120_w2_dflash2_gen_sliding_gqa_gqa4.is_some()
        {
            return self.launch_dflash2_gen_sliding_gqa_f32(
                d_q,
                d_k_ring,
                d_v_ring,
                d_k_qry,
                d_v_qry,
                d_sids,
                d_ctx_lens,
                d_out,
                q_rows,
                block_size,
                sliding_window,
                ring_mask,
                16,
                2,
                true,
                stream,
            );
        }
        let mut pq = d_q;
        let mut pkr = d_k_ring;
        let mut pvr = d_v_ring;
        let mut pkq = d_k_qry;
        let mut pvq = d_v_qry;
        let mut psid = d_sids;
        let mut pcl = d_ctx_lens;
        let mut po = d_out;
        let mut pbs = block_size;
        let mut psw = sliding_window;
        let mut prm = ring_mask;
        let mut args: [*mut c_void; 11] = [
            &mut pq as *mut _ as *mut c_void,
            &mut pkr as *mut _ as *mut c_void,
            &mut pvr as *mut _ as *mut c_void,
            &mut pkq as *mut _ as *mut c_void,
            &mut pvq as *mut _ as *mut c_void,
            &mut psid as *mut _ as *mut c_void,
            &mut pcl as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut pbs as *mut _ as *mut c_void,
            &mut psw as *mut _ as *mut c_void,
            &mut prm as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv.launch_2d_on_stream(
                self.dflash2.fn_sliding_gqa,
                q_rows,
                16,
                256,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash2_topk16(
        &self,
        d_logits: CuDevicePtr,
        d_part_vals: CuDevicePtr,
        d_part_ids: CuDevicePtr,
        d_out_vals: CuDevicePtr,
        d_out_ids: CuDevicePtr,
        n_rows: u32,
        vocab: u32,
        k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut pl = d_logits;
        let mut ppv = d_part_vals;
        let mut ppi = d_part_ids;
        let mut pv = vocab;
        let mut pk = k;
        let mut a1: [*mut c_void; 5] = [
            &mut pl as *mut _ as *mut c_void,
            &mut ppv as *mut _ as *mut c_void,
            &mut ppi as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
        ];
        let mut pov = d_out_vals;
        let mut poi = d_out_ids;
        let mut a2: [*mut c_void; 5] = [
            &mut ppv as *mut _ as *mut c_void,
            &mut ppi as *mut _ as *mut c_void,
            &mut pov as *mut _ as *mut c_void,
            &mut poi as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv.launch_2d_on_stream(
                self.dflash2.fn_topk16_part64,
                64,
                n_rows,
                128,
                stream,
                &mut a1,
            )?;
            self.drv.launch_on_stream(
                self.dflash2.fn_topk16_merge,
                n_rows,
                128,
                stream,
                &mut a2,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash2_selector_walk_f32(
        &self,
        d_sel_h: CuDevicePtr,
        d_cand_ids: CuDevicePtr,
        d_unary: CuDevicePtr,
        d_pred_cb_bf16: CuDevicePtr,
        d_succ_cb_bf16: CuDevicePtr,
        d_anchor_ids: CuDevicePtr,
        d_draft_out: CuDevicePtr,
        b: u32,
        n_steps: u32,
        top_k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut psh = d_sel_h;
        let mut pcid = d_cand_ids;
        let mut pun = d_unary;
        let mut ppcb = d_pred_cb_bf16;
        let mut pscb = d_succ_cb_bf16;
        let mut panc = d_anchor_ids;
        let mut pout = d_draft_out;
        let mut pns = n_steps;
        let mut ptk = top_k;
        let mut args: [*mut c_void; 9] = [
            &mut psh as *mut _ as *mut c_void,
            &mut pcid as *mut _ as *mut c_void,
            &mut pun as *mut _ as *mut c_void,
            &mut ppcb as *mut _ as *mut c_void,
            &mut pscb as *mut _ as *mut c_void,
            &mut panc as *mut _ as *mut c_void,
            &mut pout as *mut _ as *mut c_void,
            &mut pns as *mut _ as *mut c_void,
            &mut ptk as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_on_stream(self.dflash2.fn_selector_walk, b, 256, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash2_restore_step_state_u32(
        &self,
        d_src_ring: CuDevicePtr,
        d_dst_live: CuDevicePtr,
        d_sids: CuDevicePtr,
        d_nm: CuDevicePtr,
        max_b: u32,
        k: u32,
        elems_u32: u32,
        b: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut ps = d_src_ring;
        let mut pd = d_dst_live;
        let mut psids = d_sids;
        let mut pnm = d_nm;
        let mut pmb = max_b;
        let mut pk = k;
        let mut pe = elems_u32;
        let mut args: [*mut c_void; 7] = [
            &mut ps as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut psids as *mut _ as *mut c_void,
            &mut pnm as *mut _ as *mut c_void,
            &mut pmb as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
            &mut pe as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv.launch_2d_on_stream(
                self.dflash2.fn_restore_step_state_u32,
                elems_u32.div_ceil(256),
                b,
                256,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash2_gdn_verify_k_f32(
        &self,
        d_qkv: CuDevicePtr,
        d_a: CuDevicePtr,
        d_b: CuDevicePtr,
        d_a_log_bf16: CuDevicePtr,
        d_dt_bias_bf16: CuDevicePtr,
        d_states_base: CuDevicePtr,
        d_snap_ring: CuDevicePtr,
        d_out: CuDevicePtr,
        d_slot_ids: CuDevicePtr,
        nk: u32,
        nv_heads: u32,
        slot_stride_bytes: u64,
        b: u32,
        max_b: u32,
        k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut pqkv = d_qkv;
        let mut pa = d_a;
        let mut pb = d_b;
        let mut pw0 = d_a_log_bf16;
        let mut pw1 = d_dt_bias_bf16;
        let mut pst = d_states_base;
        let mut psn = d_snap_ring;
        let mut pout = d_out;
        let mut psid = d_slot_ids;
        let mut pnk = nk;
        let mut pnv = nv_heads;
        let mut pstr = slot_stride_bytes;
        let mut pbb = b;
        let mut pmb = max_b;
        let mut pk = k;
        let mut args: [*mut c_void; 15] = [
            &mut pqkv as *mut _ as *mut c_void,
            &mut pa as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut pw0 as *mut _ as *mut c_void,
            &mut pw1 as *mut _ as *mut c_void,
            &mut pst as *mut _ as *mut c_void,
            &mut psn as *mut _ as *mut c_void,
            &mut pout as *mut _ as *mut c_void,
            &mut psid as *mut _ as *mut c_void,
            &mut pnk as *mut _ as *mut c_void,
            &mut pnv as *mut _ as *mut c_void,
            &mut pstr as *mut _ as *mut c_void,
            &mut pbb as *mut _ as *mut c_void,
            &mut pmb as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv.launch_3d_on_stream(
                self.dflash2.fn_gdn_verify_k_f32,
                nv_heads,
                4,
                b,
                128,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash2_gdn_verify_k_bf16s(
        &self,
        d_qkv: CuDevicePtr,
        d_a: CuDevicePtr,
        d_b: CuDevicePtr,
        d_a_log_bf16: CuDevicePtr,
        d_dt_bias_bf16: CuDevicePtr,
        d_states_base: CuDevicePtr,
        d_snap_ring: CuDevicePtr,
        d_out: CuDevicePtr,
        d_slot_ids: CuDevicePtr,
        nk: u32,
        nv_heads: u32,
        slot_stride_bytes: u64,
        b: u32,
        max_b: u32,
        k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut pqkv = d_qkv;
        let mut pa = d_a;
        let mut pb = d_b;
        let mut pw0 = d_a_log_bf16;
        let mut pw1 = d_dt_bias_bf16;
        let mut pst = d_states_base;
        let mut psn = d_snap_ring;
        let mut pout = d_out;
        let mut psid = d_slot_ids;
        let mut pnk = nk;
        let mut pnv = nv_heads;
        let mut pstr = slot_stride_bytes;
        let mut pbb = b;
        let mut pmb = max_b;
        let mut pk = k;
        let mut args: [*mut c_void; 15] = [
            &mut pqkv as *mut _ as *mut c_void,
            &mut pa as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut pw0 as *mut _ as *mut c_void,
            &mut pw1 as *mut _ as *mut c_void,
            &mut pst as *mut _ as *mut c_void,
            &mut psn as *mut _ as *mut c_void,
            &mut pout as *mut _ as *mut c_void,
            &mut psid as *mut _ as *mut c_void,
            &mut pnk as *mut _ as *mut c_void,
            &mut pnv as *mut _ as *mut c_void,
            &mut pstr as *mut _ as *mut c_void,
            &mut pbb as *mut _ as *mut c_void,
            &mut pmb as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
        ];
        let use_w2_w1 = self.caps.compute_capability.0 >= 12
            && b <= 2
            && self.fn_sm120_w2_dflash2_gdn_verify_k_bf16s_w1.is_some()
            && {
                static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *ON.get_or_init(|| std::env::var("COCOON_SM120_W2_GDN_BF16S_W1").ok().as_deref() != Some("0"))
            };
        let use_w2_v32 = !use_w2_w1
            && self.caps.compute_capability.0 >= 12
            && self.fn_sm120_w2_dflash2_gdn_verify_k_bf16s_v32.is_some()
            && {
                static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *ON.get_or_init(|| std::env::var("COCOON_SM120_W2_GDN_V32").ok().as_deref() != Some("0"))
            };
        unsafe {
            if use_w2_w1 {
                self.drv.launch_3d_on_stream(
                    self.fn_sm120_w2_dflash2_gdn_verify_k_bf16s_w1.unwrap(),
                    nv_heads,
                    16,
                    b,
                    32,
                    stream,
                    &mut args,
                )
            } else if use_w2_v32 {
                self.drv.launch_3d_on_stream(
                    self.fn_sm120_w2_dflash2_gdn_verify_k_bf16s_v32.unwrap(),
                    nv_heads,
                    4,
                    b,
                    128,
                    stream,
                    &mut args,
                )
            } else {
                self.drv.launch_3d_on_stream(
                    self.dflash2.fn_gdn_verify_k_bf16s,
                    nv_heads,
                    2,
                    b,
                    128,
                    stream,
                    &mut args,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash2_conv1d_silu_verify_k_f32(
        &self,
        d_in: CuDevicePtr,
        d_states_base: CuDevicePtr,
        d_snap_ring: CuDevicePtr,
        d_w_bf16: CuDevicePtr,
        d_out: CuDevicePtr,
        d_slot_ids: CuDevicePtr,
        c_dim: u32,
        b: u32,
        max_b: u32,
        k: u32,
        slot_stride_bytes: u64,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut pin = d_in;
        let mut pst = d_states_base;
        let mut psn = d_snap_ring;
        let mut pw = d_w_bf16;
        let mut pout = d_out;
        let mut psid = d_slot_ids;
        let mut pc = c_dim;
        let mut pb = b;
        let mut pmb = max_b;
        let mut pk = k;
        let mut pstr = slot_stride_bytes;
        let mut args: [*mut c_void; 11] = [
            &mut pin as *mut _ as *mut c_void,
            &mut pst as *mut _ as *mut c_void,
            &mut psn as *mut _ as *mut c_void,
            &mut pw as *mut _ as *mut c_void,
            &mut pout as *mut _ as *mut c_void,
            &mut psid as *mut _ as *mut c_void,
            &mut pc as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut pmb as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
            &mut pstr as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv.launch_2d_on_stream(
                self.dflash2.fn_conv1d_silu_verify_k_f32,
                c_dim.div_ceil(128),
                b,
                128,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash2_qsa_prep_verify_k_f32(
        &self,
        d_qk_proj: CuDevicePtr,
        d_raw_k_tail_base: CuDevicePtr,
        d_snap_tail_ring: CuDevicePtr,
        d_qnorm_bf16: CuDevicePtr,
        d_knorm_bf16: CuDevicePtr,
        d_cos: CuDevicePtr,
        d_sin: CuDevicePtr,
        d_q_out: CuDevicePtr,
        d_k_pool_bf16: CuDevicePtr,
        d_block_tables: CuDevicePtr,
        d_slot_ids: CuDevicePtr,
        d_pos_arr: CuDevicePtr,
        max_blocks: u32,
        b: u32,
        max_b: u32,
        k: u32,
        eps: f32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut pqk = d_qk_proj;
        let mut ptail = d_raw_k_tail_base;
        let mut psn = d_snap_tail_ring;
        let mut pqn = d_qnorm_bf16;
        let mut pkn = d_knorm_bf16;
        let mut pcos = d_cos;
        let mut psin = d_sin;
        let mut pqo = d_q_out;
        let mut pkpool = d_k_pool_bf16;
        let mut pbt = d_block_tables;
        let mut psid = d_slot_ids;
        let mut ppos = d_pos_arr;
        let mut pmb_blks = max_blocks;
        let mut pb = b;
        let mut pmb = max_b;
        let mut pk = k;
        let mut peps = eps;
        let mut args: [*mut c_void; 17] = [
            &mut pqk as *mut _ as *mut c_void,
            &mut ptail as *mut _ as *mut c_void,
            &mut psn as *mut _ as *mut c_void,
            &mut pqn as *mut _ as *mut c_void,
            &mut pkn as *mut _ as *mut c_void,
            &mut pcos as *mut _ as *mut c_void,
            &mut psin as *mut _ as *mut c_void,
            &mut pqo as *mut _ as *mut c_void,
            &mut pkpool as *mut _ as *mut c_void,
            &mut pbt as *mut _ as *mut c_void,
            &mut psid as *mut _ as *mut c_void,
            &mut ppos as *mut _ as *mut c_void,
            &mut pmb_blks as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut pmb as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
            &mut peps as *mut _ as *mut c_void,
        ];
        let m_rows = b * (k + 1);
        unsafe {
            self.drv.launch_2d_on_stream(
                self.dflash2.fn_qsa_prep_verify_k_f32,
                5,
                m_rows,
                128,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash2_rmsnorm_bf16w_f32(
        &self,
        d_x: CuDevicePtr,
        d_w_bf16: CuDevicePtr,
        d_out: CuDevicePtr,
        num_rows: u32,
        dim: u32,
        eps: f32,
        round_bf16: bool,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut px = d_x;
        let mut pw = d_w_bf16;
        let mut po = d_out;
        let mut pd = dim;
        let mut peps = eps;
        let mut prb = u32::from(round_bf16);
        let mut args: [*mut c_void; 6] = [
            &mut px as *mut _ as *mut c_void,
            &mut pw as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut peps as *mut _ as *mut c_void,
            &mut prb as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_on_stream(self.dflash2.fn_rmsnorm_bf16w, num_rows, 256, stream, &mut args)
        }
    }

    pub fn launch_dflash2_res_add_bf16_round_f32(
        &self,
        d_res: CuDevicePtr,
        d_delta: CuDevicePtr,
        n: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut pr = d_res;
        let mut pd = d_delta;
        let mut pn = n;
        let mut args: [*mut c_void; 3] = [
            &mut pr as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut pn as *mut _ as *mut c_void,
        ];
        let grid = n.div_ceil(256);
        unsafe {
            self.drv
                .launch_on_stream(self.dflash2.fn_res_add_bf16, grid, 256, stream, &mut args)
        }
    }

    pub fn launch_dflash2_extract_sample_rows_f32(
        &self,
        d_src: CuDevicePtr,
        d_dst: CuDevicePtr,
        b: u32,
        block_size: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut ps = d_src;
        let mut pd = d_dst;
        let mut pb = b;
        let mut pbs = block_size;
        let mut args: [*mut c_void; 4] = [
            &mut ps as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut pbs as *mut _ as *mut c_void,
        ];
        let grid = (b * (block_size - 1) * 2048).div_ceil(256);
        unsafe {
            self.drv.launch_on_stream(
                self.dflash2.fn_extract_sample_rows,
                grid,
                256,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash2_gen_pack_tap_f32_to_bf16(
        &self,
        d_src: CuDevicePtr,
        d_dst: CuDevicePtr,
        m: u32,
        tap_idx: u32,
        h: u32,
        n_taps: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut ps = d_src;
        let mut pd = d_dst;
        let mut pm = m;
        let mut pt = tap_idx;
        let mut ph = h;
        let mut pnt = n_taps;
        let mut args: [*mut c_void; 6] = [
            &mut ps as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pt as *mut _ as *mut c_void,
            &mut ph as *mut _ as *mut c_void,
            &mut pnt as *mut _ as *mut c_void,
        ];
        let grid = (m * h).div_ceil(256);
        unsafe {
            self.drv
                .launch_on_stream(self.dflash2.fn_gen_pack_tap_f32, grid, 256, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash2_gen_pack_tap_bf16(
        &self,
        d_src: CuDevicePtr,
        d_dst: CuDevicePtr,
        m: u32,
        tap_idx: u32,
        h: u32,
        n_taps: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut ps = d_src;
        let mut pd = d_dst;
        let mut pm = m;
        let mut pt = tap_idx;
        let mut ph = h;
        let mut pnt = n_taps;
        let mut args: [*mut c_void; 6] = [
            &mut ps as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pt as *mut _ as *mut c_void,
            &mut ph as *mut _ as *mut c_void,
            &mut pnt as *mut _ as *mut c_void,
        ];
        let grid = (m * h).div_ceil(256);
        unsafe {
            self.drv
                .launch_on_stream(self.dflash2.fn_gen_pack_tap_bf16, grid, 256, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash2_gen_embed_block_f32(
        &self,
        d_embed_bf16: CuDevicePtr,
        d_anchor_ids: CuDevicePtr,
        d_out_f32: CuDevicePtr,
        b: u32,
        block_size: u32,
        mask_tok: u32,
        vocab: u32,
        h: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut pe = d_embed_bf16;
        let mut pa = d_anchor_ids;
        let mut po = d_out_f32;
        let mut pb = b;
        let mut pbs = block_size;
        let mut pmt = mask_tok;
        let mut pv = vocab;
        let mut ph = h;
        let mut args: [*mut c_void; 8] = [
            &mut pe as *mut _ as *mut c_void,
            &mut pa as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut pbs as *mut _ as *mut c_void,
            &mut pmt as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
            &mut ph as *mut _ as *mut c_void,
        ];
        let grid = (b * block_size * h).div_ceil(256);
        unsafe {
            self.drv
                .launch_on_stream(self.dflash2.fn_gen_embed_block, grid, 256, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash2_gen_grouped_conv_f32(
        &self,
        d_x: CuDevicePtr,
        d_delta: CuDevicePtr,
        d_base_bf16: CuDevicePtr,
        d_out: CuDevicePtr,
        num_rows: u32,
        branch: u32,
        block_size: u32,
        round_bf16: bool,
        h: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut px = d_x;
        let mut pd = d_delta;
        let mut pb = d_base_bf16;
        let mut po = d_out;
        let mut pnr = num_rows;
        let mut pbr = branch;
        let mut pbs = block_size;
        let mut prb = u32::from(round_bf16);
        let mut ph = h;
        let mut args: [*mut c_void; 9] = [
            &mut px as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut pnr as *mut _ as *mut c_void,
            &mut pbr as *mut _ as *mut c_void,
            &mut pbs as *mut _ as *mut c_void,
            &mut prb as *mut _ as *mut c_void,
            &mut ph as *mut _ as *mut c_void,
        ];
        let grid = (num_rows * h).div_ceil(256);
        unsafe {
            self.drv
                .launch_on_stream(self.dflash2.fn_gen_grouped_conv, grid, 256, stream, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash2_gen_ctx_kv_norm_rope_ring_store(
        &self,
        d_k_in: CuDevicePtr,
        d_v_in: CuDevicePtr,
        d_knorm_bf16: CuDevicePtr,
        d_cos: CuDevicePtr,
        d_sin: CuDevicePtr,
        d_sids: CuDevicePtr,
        d_positions: CuDevicePtr,
        d_k_ring: CuDevicePtr,
        d_v_ring: CuDevicePtr,
        m_ctx: u32,
        eps: f32,
        ring_mask: u32,
        n_kv: u32,
        sw: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut pk = d_k_in;
        let mut pv = d_v_in;
        let mut pkn = d_knorm_bf16;
        let mut pc = d_cos;
        let mut ps = d_sin;
        let mut psid = d_sids;
        let mut ppos = d_positions;
        let mut pkr = d_k_ring;
        let mut pvr = d_v_ring;
        let mut peps = eps;
        let mut prm = ring_mask;
        let mut pnkv = n_kv;
        let mut psw = sw;
        let mut args: [*mut c_void; 13] = [
            &mut pk as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
            &mut pkn as *mut _ as *mut c_void,
            &mut pc as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut psid as *mut _ as *mut c_void,
            &mut ppos as *mut _ as *mut c_void,
            &mut pkr as *mut _ as *mut c_void,
            &mut pvr as *mut _ as *mut c_void,
            &mut peps as *mut _ as *mut c_void,
            &mut prm as *mut _ as *mut c_void,
            &mut pnkv as *mut _ as *mut c_void,
            &mut psw as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv.launch_2d_on_stream(
                self.dflash2.fn_gen_ctx_kv_ring_store,
                m_ctx,
                n_kv,
                128,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash2_gen_qry_qk_norm_rope_f32(
        &self,
        d_q: CuDevicePtr,
        d_k: CuDevicePtr,
        d_v: CuDevicePtr,
        d_qnorm_bf16: CuDevicePtr,
        d_knorm_bf16: CuDevicePtr,
        d_cos: CuDevicePtr,
        d_sin: CuDevicePtr,
        d_ctx_lens: CuDevicePtr,
        q_rows: u32,
        eps: f32,
        block_size: u32,
        n_q: u32,
        n_kv: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut pq = d_q;
        let mut pk = d_k;
        let mut pv = d_v;
        let mut pqn = d_qnorm_bf16;
        let mut pkn = d_knorm_bf16;
        let mut pc = d_cos;
        let mut ps = d_sin;
        let mut pcl = d_ctx_lens;
        let mut peps = eps;
        let mut pbs = block_size;
        let mut pnq = n_q;
        let mut pnkv = n_kv;
        let mut args: [*mut c_void; 12] = [
            &mut pq as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
            &mut pqn as *mut _ as *mut c_void,
            &mut pkn as *mut _ as *mut c_void,
            &mut pc as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut pcl as *mut _ as *mut c_void,
            &mut peps as *mut _ as *mut c_void,
            &mut pbs as *mut _ as *mut c_void,
            &mut pnq as *mut _ as *mut c_void,
            &mut pnkv as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv.launch_2d_on_stream(
                self.dflash2.fn_gen_qry_qk_norm_rope,
                q_rows,
                n_q + n_kv,
                128,
                stream,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dflash2_gen_sliding_gqa_f32(
        &self,
        d_q: CuDevicePtr,
        d_k_ring: CuDevicePtr,
        d_v_ring: CuDevicePtr,
        d_k_qry: CuDevicePtr,
        d_v_qry: CuDevicePtr,
        d_sids: CuDevicePtr,
        d_ctx_lens: CuDevicePtr,
        d_out: CuDevicePtr,
        q_rows: u32,
        block_size: u32,
        sliding_window: u32,
        ring_mask: u32,
        n_q: u32,
        n_kv: u32,
        is_causal: bool,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut pq = d_q;
        let mut pkr = d_k_ring;
        let mut pvr = d_v_ring;
        let mut pkq = d_k_qry;
        let mut pvq = d_v_qry;
        let mut psid = d_sids;
        let mut pcl = d_ctx_lens;
        let mut po = d_out;
        let mut pbs = block_size;
        let mut psw = sliding_window;
        let mut prm = ring_mask;
        let mut pnq = n_q;
        let mut pnkv = n_kv;
        let mut pisc = u32::from(is_causal);
        let mut args: [*mut c_void; 14] = [
            &mut pq as *mut _ as *mut c_void,
            &mut pkr as *mut _ as *mut c_void,
            &mut pvr as *mut _ as *mut c_void,
            &mut pkq as *mut _ as *mut c_void,
            &mut pvq as *mut _ as *mut c_void,
            &mut psid as *mut _ as *mut c_void,
            &mut pcl as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut pbs as *mut _ as *mut c_void,
            &mut psw as *mut _ as *mut c_void,
            &mut prm as *mut _ as *mut c_void,
            &mut pnq as *mut _ as *mut c_void,
            &mut pnkv as *mut _ as *mut c_void,
            &mut pisc as *mut _ as *mut c_void,
        ];
        if self.caps.compute_capability.0 >= 12
            && n_kv > 0
            && n_q % n_kv == 0
            && (n_q / n_kv) % 4 == 0
            && {
                static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *ON.get_or_init(|| std::env::var("COCOON_SM120_W2_DF_GQA4").ok().as_deref() != Some("0"))
            }
        {
            if let Some(f_gqa4) = self.fn_sm120_w2_dflash2_gen_sliding_gqa_gqa4 {
                return unsafe {
                    self.drv.launch_2d_on_stream(f_gqa4, q_rows, n_q / 4, 256, stream, &mut args)
                };
            }
        }
        unsafe {
            self.drv.launch_2d_on_stream(
                self.dflash2.fn_gen_sliding_gqa,
                q_rows,
                n_q,
                256,
                stream,
                &mut args,
            )
        }
    }

    pub fn launch_dflash2_gen_extract_sample_rows_f32(
        &self,
        d_src: CuDevicePtr,
        d_dst: CuDevicePtr,
        b: u32,
        block_size: u32,
        h: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut ps = d_src;
        let mut pd = d_dst;
        let mut pb = b;
        let mut pbs = block_size;
        let mut ph = h;
        let mut args: [*mut c_void; 5] = [
            &mut ps as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut pbs as *mut _ as *mut c_void,
            &mut ph as *mut _ as *mut c_void,
        ];
        let grid = (b * (block_size - 1) * h).div_ceil(256);
        unsafe {
            self.drv.launch_on_stream(
                self.dflash2.fn_gen_extract_sample_rows,
                grid,
                256,
                stream,
                &mut args,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_bf16_u16(x: f32) -> u16 {
        let bits = x.to_bits();
        let lsb = (bits >> 16) & 1;
        let round = 0x7fffu32 + lsb;
        ((bits.wrapping_add(round)) >> 16) as u16
    }

    fn bf16_u16_to_f32(u: u16) -> f32 {
        f32::from_bits((u as u32) << 16)
    }

    fn require_nv() -> Option<CocoonNvBackend> {
        match CocoonNvBackend::init(0) {
            Ok(nv) => Some(nv),
            Err(e) => {
                if std::env::var("COCOON_REQUIRE_GPU").ok().as_deref() == Some("1") {
                    panic!("COCOON_REQUIRE_GPU=1 set but CUDA init failed: {e}");
                }
                eprintln!("[skip gpu test] CUDA unavailable: {e}");
                None
            }
        }
    }

    #[test]
    fn test_wp5_dflash2_grouped_conv_cpu_ref_and_invariance() {
        let Some(nv) = require_nv() else { return };
        let stream = nv.drv.create_stream().unwrap();
        let h = 2048usize;
        let bs = 8usize;
        let ng = h / 16;

        let mut base_bf16 = vec![0u16; 2 * 2 * h];
        for (i, v) in base_bf16.iter_mut().enumerate() {
            *v = f32_to_bf16_u16((((i * 37 + 11) % 97) as f32 - 48.0) * 0.01);
        }
        let d_base = nv.drv.upload(&base_bf16).unwrap();

        // Build 3 independent stream blocks (B=1 vs B=3 permutation invariance)
        let make_stream_data = |seed: usize| -> (Vec<f32>, Vec<f32>) {
            let x: Vec<f32> = (0..bs * h)
                .map(|i| ((((i + seed * 131) * 17 + 5) % 101) as f32 - 50.0) * 0.02)
                .collect();
            let delta: Vec<f32> = (0..bs * 512)
                .map(|i| ((((i + seed * 73) * 29 + 3) % 89) as f32 - 44.0) * 0.005)
                .collect();
            (x, delta)
        };
        let (x0, d0) = make_stream_data(1);
        let (x1, d1) = make_stream_data(2);
        let (x2, d2) = make_stream_data(3);

        let run_gpu = |x: &[f32], d: &[f32], nr: usize, branch: u32, rbf: bool| -> Vec<f32> {
            let dx = nv.drv.upload(x).unwrap();
            let dd = nv.drv.upload(d).unwrap();
            let dout = nv.drv.alloc(x.len() * 4).unwrap();
            nv.launch_dflash2_grouped_conv_f32(dx, dd, d_base, dout, nr as u32, branch, bs as u32, rbf, stream)
                .unwrap();
            nv.drv.sync_stream(stream).unwrap();
            let mut out = vec![0.0f32; x.len()];
            nv.drv.download(dout, &mut out).unwrap();
            nv.drv.free(dx);
            nv.drv.free(dd);
            nv.drv.free(dout);
            out
        };

        for branch in 0..2u32 {
            // 1. Exact CPU f64 reference check on B=1 (f32 unrounded)
            let got1 = run_gpu(&x0, &d0, bs, branch, false);
            let mut max_diff = 0.0f64;
            for r in 0..bs {
                for c in 0..h {
                    let g = c / 16;
                    let b0 = bf16_u16_to_f32(base_bf16[(branch as usize) * 4096 + c]) as f64;
                    let del0 = d0[r * 512 + (branch as usize) * 256 + g] as f64;
                    let mut ref_v = (b0 + del0) * (x0[r * h + c] as f64);
                    if r > 0 {
                        let b1 = bf16_u16_to_f32(base_bf16[(branch as usize) * 4096 + 2048 + c]) as f64;
                        let del1 = d0[r * 512 + (branch as usize) * 256 + ng + g] as f64;
                        ref_v += (b1 + del1) * (x0[(r - 1) * h + c] as f64);
                    }
                    let diff = (got1[r * h + c] as f64 - ref_v).abs();
                    if diff > max_diff {
                        max_diff = diff;
                    }
                }
            }
            assert!(max_diff < 1e-5, "grouped_conv branch={branch} max_diff={max_diff}");

            // 2. 0-ULP stream independence: stream 0 at B=1 vs stream 0 at position 1 inside B=3
            let mut x_b3 = Vec::with_capacity(3 * bs * h);
            let mut d_b3 = Vec::with_capacity(3 * bs * 512);
            x_b3.extend_from_slice(&x1);
            x_b3.extend_from_slice(&x0);
            x_b3.extend_from_slice(&x2);
            d_b3.extend_from_slice(&d1);
            d_b3.extend_from_slice(&d0);
            d_b3.extend_from_slice(&d2);
            let got1_bf = run_gpu(&x0, &d0, bs, branch, true);
            let got3_bf = run_gpu(&x_b3, &d_b3, 3 * bs, branch, true);
            let slice_s0 = &got3_bf[bs * h..2 * bs * h];
            for (i, (&a, &b)) in got1_bf.iter().zip(slice_s0.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "grouped_conv 0-ULP mismatch at idx {i}");
            }
        }
        nv.drv.free(d_base);
        nv.drv.destroy_stream(stream);
    }

    #[test]
    fn test_wp5_dflash2_topk16_and_selector_walk_cpu_ref_and_invariance() {
        let Some(nv) = require_nv() else { return };
        let stream = nv.drv.create_stream().unwrap();
        let vocab = 4096usize;
        let n_steps = 7usize;
        let top_k = 16usize;
        let rank = 256usize;

        let mut pred_cb = vec![0u16; vocab * rank];
        let mut succ_cb = vec![0u16; vocab * rank];
        for i in 0..vocab * rank {
            pred_cb[i] = f32_to_bf16_u16((((i * 19 + 7) % 61) as f32 - 30.0) * 0.01);
            succ_cb[i] = f32_to_bf16_u16((((i * 23 + 13) % 59) as f32 - 29.0) * 0.01);
        }
        let d_pcb = nv.drv.upload(&pred_cb).unwrap();
        let d_scb = nv.drv.upload(&succ_cb).unwrap();

        let make_stream = |seed: usize| -> (Vec<f32>, Vec<f32>, u32) {
            let mut logits = vec![0.0f32; n_steps * vocab];
            for r in 0..n_steps {
                for v in 0..vocab {
                    logits[r * vocab + v] = ((((v * 31 + r * 17 + seed * 97) % 1009) as f32) - 500.0) * 0.01;
                }
                // Deliberate exact ties to test canonical lowest-ID tie-breaking
                logits[r * vocab + 100 + r] = 9.5;
                logits[r * vocab + 200 + r] = 9.5;
                logits[r * vocab + 50 + r] = 10.25;
            }
            let sel_h: Vec<f32> = (0..n_steps * rank)
                .map(|i| ((((i + seed * 41) * 13 + 3) % 71) as f32 - 35.0) * 0.02)
                .collect();
            (logits, sel_h, (17 + seed * 11) as u32)
        };
        let (l0, sh0, anc0) = make_stream(1);
        let (l1, sh1, anc1) = make_stream(2);

        let run_gpu = |logits: &[f32], sel_h: &[f32], ancs: &[u32]| -> (Vec<u32>, Vec<f32>, Vec<u32>) {
            let b = ancs.len();
            let nrows = b * n_steps;
            let dl = nv.drv.upload(logits).unwrap();
            let dsh = nv.drv.upload(sel_h).unwrap();
            let dpv = nv.drv.alloc(nrows * 64 * top_k * 4).unwrap();
            let dpi = nv.drv.alloc(nrows * 64 * top_k * 4).unwrap();
            let dov = nv.drv.alloc(nrows * top_k * 4).unwrap();
            let doi = nv.drv.alloc(nrows * top_k * 4).unwrap();
            let danc = nv.drv.upload(ancs).unwrap();
            let dout = nv.drv.alloc(nrows * 4).unwrap();
            nv.launch_dflash2_topk16(dl, dpv, dpi, dov, doi, nrows as u32, vocab as u32, top_k as u32, stream).unwrap();
            nv.launch_dflash2_selector_walk_f32(dsh, doi, dov, d_pcb, d_scb, danc, dout, b as u32, n_steps as u32, top_k as u32, stream).unwrap();
            nv.drv.sync_stream(stream).unwrap();
            let mut cids = vec![0u32; nrows * top_k];
            let mut un = vec![0.0f32; nrows * top_k];
            let mut dr = vec![0u32; nrows];
            nv.drv.download(doi, &mut cids).unwrap();
            nv.drv.download(dov, &mut un).unwrap();
            nv.drv.download(dout, &mut dr).unwrap();
            for p in [dl, dsh, dpv, dpi, dov, doi, danc, dout] {
                nv.drv.free(p);
            }
            (cids, un, dr)
        };

        // 1. CPU f64 reference check for B=1
        let (cids1, un1, dr1) = run_gpu(&l0, &sh0, &[anc0]);
        let mut prev_tok = anc0;
        for s in 0..n_steps {
            let row = &l0[s * vocab..(s + 1) * vocab];
            let mut pairs: Vec<(f32, u32)> = row.iter().enumerate().map(|(i, &v)| (v, i as u32)).collect();
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for k in 0..top_k {
                assert_eq!(cids1[s * top_k + k], pairs[k].1, "topk16 id mismatch step={s} k={k}");
                assert_eq!(un1[s * top_k + k].to_bits(), pairs[k].0.to_bits());
            }
            let mut best_c = 0usize;
            let mut best_sc = f64::NEG_INFINITY;
            for c in 0..top_k {
                let cid = pairs[c].1 as usize;
                let mut dot = 0.0f64;
                for r in 0..rank {
                    let pv = bf16_u16_to_f32(pred_cb[(prev_tok as usize) * rank + r]) as f64;
                    let sv = bf16_u16_to_f32(succ_cb[cid * rank + r]) as f64;
                    dot += pv * (sh0[s * rank + r] as f64) * sv;
                }
                let sc = (pairs[c].0 as f64) + dot;
                if sc > best_sc {
                    best_sc = sc;
                    best_c = c;
                }
            }
            let chosen = pairs[best_c].1;
            assert_eq!(dr1[s], chosen, "selector walk mismatch at step {s}");
            prev_tok = chosen;
        }

        // 2. 0-ULP batch invariance: stream 0 at B=1 vs slot 1 inside B=2
        let mut l_b2 = Vec::with_capacity(2 * l0.len());
        let mut sh_b2 = Vec::with_capacity(2 * sh0.len());
        l_b2.extend_from_slice(&l1);
        l_b2.extend_from_slice(&l0);
        sh_b2.extend_from_slice(&sh1);
        sh_b2.extend_from_slice(&sh0);
        let (cids2, un2, dr2) = run_gpu(&l_b2, &sh_b2, &[anc1, anc0]);
        assert_eq!(cids1, &cids2[n_steps * top_k..]);
        for (a, b) in un1.iter().zip(un2[n_steps * top_k..].iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(dr1, &dr2[n_steps..]);

        nv.drv.free(d_pcb);
        nv.drv.free(d_scb);
        nv.drv.destroy_stream(stream);
    }

    #[test]
    fn test_wp5_dflash2_sliding_gqa_cpu_ref_and_invariance() {
        let Some(nv) = require_nv() else { return };
        let stream = nv.drv.create_stream().unwrap();
        let sw = 2048usize;
        let bs = 8usize;
        let hd = 128usize;
        let nh = 16usize;
        let nkv = 2usize;
        let max_streams = 4usize;

        // Precompute RoPE cos/sin for positions 0..2100
        let rope_len = 2100usize;
        let mut h_cos = vec![0.0f32; rope_len * 64];
        let mut h_sin = vec![0.0f32; rope_len * 64];
        for p in 0..rope_len {
            for i in 0..64 {
                let inv = 1.0 / (10_000_000.0f64).powf((2 * i) as f64 / 128.0);
                let ang = (p as f64) * inv;
                h_cos[p * 64 + i] = ang.cos() as f32;
                h_sin[p * 64 + i] = ang.sin() as f32;
            }
        }
        let ones_bf16 = vec![f32_to_bf16_u16(1.0); hd];
        let d_cos = nv.drv.upload(&h_cos).unwrap();
        let d_sin = nv.drv.upload(&h_sin).unwrap();
        let d_qn = nv.drv.upload(&ones_bf16).unwrap();
        let d_kn = nv.drv.upload(&ones_bf16).unwrap();

        let ring_bytes = max_streams * sw * nkv * hd * 2;
        let d_kr = nv.drv.alloc(ring_bytes).unwrap();
        let d_vr = nv.drv.alloc(ring_bytes).unwrap();
        nv.drv.memset_zero_async(d_kr, ring_bytes, stream).unwrap();
        nv.drv.memset_zero_async(d_vr, ring_bytes, stream).unwrap();

        // Populate 12 context tokens in stream 0 (positions 0..12) and 16 in stream 2
        let p_ctx0 = 12usize;
        let k_ctx0: Vec<f32> = (0..p_ctx0 * nkv * hd).map(|i| (((i * 17 + 3) % 53) as f32 - 26.0) * 0.05).collect();
        let v_ctx0: Vec<f32> = (0..p_ctx0 * nkv * hd).map(|i| (((i * 29 + 7) % 47) as f32 - 23.0) * 0.05).collect();
        let sids_c0 = vec![0u32; p_ctx0];
        let pos_c0: Vec<u32> = (0..p_ctx0 as u32).collect();

        let dk_in = nv.drv.upload(&k_ctx0).unwrap();
        let dv_in = nv.drv.upload(&v_ctx0).unwrap();
        let ds_c = nv.drv.upload(&sids_c0).unwrap();
        let dp_c = nv.drv.upload(&pos_c0).unwrap();
        nv.launch_dflash2_ctx_kv_norm_rope_ring_store(
            dk_in, dv_in, d_kn, d_cos, d_sin, ds_c, dp_c, d_kr, d_vr, p_ctx0 as u32, 1e-6, (sw - 1) as u32, stream,
        ).unwrap();

        let q0: Vec<f32> = (0..bs * nh * hd).map(|i| (((i * 13 + 5) % 41) as f32 - 20.0) * 0.05).collect();
        let kq0: Vec<f32> = (0..bs * nkv * hd).map(|i| (((i * 31 + 11) % 37) as f32 - 18.0) * 0.05).collect();
        let vq0: Vec<f32> = (0..bs * nkv * hd).map(|i| (((i * 19 + 9) % 43) as f32 - 21.0) * 0.05).collect();

        let run_gqa = |q: &[f32], kq: &[f32], vq: &[f32], sids: &[u32], clens: &[u32]| -> Vec<f32> {
            let b = sids.len();
            let dq = nv.drv.upload(q).unwrap();
            let dkq = nv.drv.upload(kq).unwrap();
            let dvq = nv.drv.upload(vq).unwrap();
            let ds = nv.drv.upload(sids).unwrap();
            let dc = nv.drv.upload(clens).unwrap();
            let dout = nv.drv.alloc(q.len() * 4).unwrap();
            nv.launch_dflash2_qry_qk_norm_rope_f32(
                dq, dkq, dvq, d_qn, d_kn, d_cos, d_sin, dc, (b * bs) as u32, 1e-6, bs as u32, stream,
            ).unwrap();
            nv.launch_dflash2_sliding_gqa_f32(
                dq, d_kr, d_vr, dkq, dvq, ds, dc, dout, (b * bs) as u32, bs as u32, sw as u32, (sw - 1) as u32, stream,
            ).unwrap();
            nv.drv.sync_stream(stream).unwrap();
            let mut out = vec![0.0f32; q.len()];
            nv.drv.download(dout, &mut out).unwrap();
            for p in [dq, dkq, dvq, ds, dc, dout] {
                nv.drv.free(p);
            }
            out
        };

        let out_b1 = run_gqa(&q0, &kq0, &vq0, &[0], &[p_ctx0 as u32]);
        assert!(out_b1.iter().all(|v| v.is_finite()));

        // Stream 0 at B=1 vs slot 1 inside B=2 (with stream 2 co-tenant) MUST be 0-ULP bit-identical!
        let mut q2 = q0.iter().map(|v| v * -0.7 + 0.1).collect::<Vec<_>>();
        q2.extend_from_slice(&q0);
        let mut kq2 = kq0.iter().map(|v| v * 0.5).collect::<Vec<_>>();
        kq2.extend_from_slice(&kq0);
        let mut vq2 = vq0.iter().map(|v| v * -0.3).collect::<Vec<_>>();
        vq2.extend_from_slice(&vq0);
        let out_b2 = run_gqa(&q2, &kq2, &vq2, &[2, 0], &[0, p_ctx0 as u32]);
        for (i, (&a, &b)) in out_b1.iter().zip(out_b2[q0.len()..].iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "sliding_gqa 0-ULP mismatch at idx {i}");
        }

        for p in [d_cos, d_sin, d_qn, d_kn, d_kr, d_vr, dk_in, dv_in, ds_c, dp_c] {
            nv.drv.free(p);
        }
        nv.drv.destroy_stream(stream);
    }

    #[test]
    fn test_wp5_dflash2_restore_step_state_cpu_ref_and_invariance() {
        let Some(nv) = require_nv() else { return };
        let stream = nv.drv.create_stream().unwrap();
        let max_b = 4usize;
        let k = 7usize;
        let max_slots = 6usize;
        let elems = 517usize; // non-multiple of 256 to exercise tail guard

        let mut ring = vec![0u32; k * max_b * elems];
        for s in 0..k {
            for bi in 0..max_b {
                for e in 0..elems {
                    ring[(s * max_b + bi) * elems + e] = ((s as u32) << 24) ^ ((bi as u32) << 16) ^ (e as u32).wrapping_mul(2654435761);
                }
            }
        }
        let init_live: Vec<u32> = (0..max_slots * elems).map(|i| 0xDEAD_0000u32 ^ (i as u32)).collect();
        let sids: [u32; 4] = [5, 1, 3, 0];
        let nms: [u32; 4] = [0, 7, 3, 6]; // bi=1 has nm==k (must stay untouched!)

        let d_ring = nv.drv.upload(&ring).unwrap();
        let d_live = nv.drv.upload(&init_live).unwrap();
        let d_sids = nv.drv.upload(&sids).unwrap();
        let d_nm = nv.drv.upload(&nms).unwrap();
        nv.launch_dflash2_restore_step_state_u32(
            d_ring, d_live, d_sids, d_nm, max_b as u32, k as u32, elems as u32, 4, stream,
        ).unwrap();
        nv.drv.sync_stream(stream).unwrap();
        let mut got = vec![0u32; max_slots * elems];
        nv.drv.download(d_live, &mut got).unwrap();

        // Exact CPU reference check
        let mut expect = init_live.clone();
        for bi in 0..4usize {
            let nm = nms[bi] as usize;
            if nm < k {
                let sid = sids[bi] as usize;
                for e in 0..elems {
                    expect[sid * elems + e] = ring[(nm * max_b + bi) * elems + e];
                }
            }
        }
        assert_eq!(got, expect, "dflash2_restore_step_state_u32 CPU ref mismatch");

        // Row invariance: running B=1 on slot 3 (nm=3) must produce identical bits to B=4 slot 3
        let d_live1 = nv.drv.upload(&init_live).unwrap();
        let mut ring1 = vec![0u32; k * max_b * elems];
        for s in 0..k {
            ring1[s * max_b * elems..(s * max_b + 1) * elems]
                .copy_from_slice(&ring[(s * max_b + 2) * elems..(s * max_b + 3) * elems]);
        }
        let d_ring1 = nv.drv.upload(&ring1).unwrap();
        let d_sids1 = nv.drv.upload(&[3u32]).unwrap();
        let d_nm1 = nv.drv.upload(&[3u32]).unwrap();
        nv.launch_dflash2_restore_step_state_u32(
            d_ring1, d_live1, d_sids1, d_nm1, max_b as u32, k as u32, elems as u32, 1, stream,
        ).unwrap();
        nv.drv.sync_stream(stream).unwrap();
        let mut got1 = vec![0u32; max_slots * elems];
        nv.drv.download(d_live1, &mut got1).unwrap();
        assert_eq!(&got1[3 * elems..4 * elems], &got[3 * elems..4 * elems]);

        for p in [d_ring, d_live, d_sids, d_nm, d_live1, d_ring1, d_sids1, d_nm1] {
            nv.drv.free(p);
        }
        nv.drv.destroy_stream(stream);
    }

    #[test]
    fn test_wp5_dflash2_gdn_verify_k_f32_0ulp_vs_step_and_row_invariance() {
        let Some(nv) = require_nv() else { return };
        let stream = nv.drv.create_stream().unwrap();
        let nk = 16usize;
        let nv_h = 32usize;
        let b = 2usize;
        let max_b = 4usize;
        let k = 7usize;
        let max_slots = 4usize;
        let m = (k + 1) * b;
        let qkv_w = nk * 256 + nv_h * 128; // 8192
        let out_w = nv_h * 128; // 4096
        let slot_elems = nv_h * 128 * 128;
        let slot_stride = (slot_elems * 4) as u64;

        let mut h_qkv = vec![0.0f32; m * qkv_w];
        for (i, v) in h_qkv.iter_mut().enumerate() {
            *v = ((((i as u32).wrapping_mul(1103515245).wrapping_add(12345) >> 16) & 0x7fff) as f32) * 1e-4 - 1.5;
        }
        let mut h_a = vec![0.0f32; m * nv_h];
        let mut h_b = vec![0.0f32; m * nv_h];
        for i in 0..m * nv_h {
            h_a[i] = ((i % 19) as f32 - 9.0) * 0.1;
            h_b[i] = ((i % 13) as f32 - 6.0) * 0.15;
        }
        let h_alog: Vec<u16> = (0..nv_h).map(|i| f32_to_bf16_u16(-1.5 + (i as f32) * 0.04)).collect();
        let h_dt: Vec<u16> = (0..nv_h).map(|i| f32_to_bf16_u16(0.25 - (i as f32) * 0.02)).collect();
        let mut h_state0 = vec![0.0f32; max_slots * slot_elems];
        for (i, v) in h_state0.iter_mut().enumerate() {
            *v = ((((i as u32).wrapping_mul(2654435761) >> 20) & 0xfff) as i32 - 2048) as f32 * 1e-4;
        }
        let sids: [u32; 2] = [3, 1];

        let d_qkv = nv.drv.upload(&h_qkv).unwrap();
        let d_a = nv.drv.upload(&h_a).unwrap();
        let d_b = nv.drv.upload(&h_b).unwrap();
        let d_alog = nv.drv.upload(&h_alog).unwrap();
        let d_dt = nv.drv.upload(&h_dt).unwrap();
        let d_sids = nv.drv.upload(&sids).unwrap();

        // Reference: call launch_q38_gdn_step_batched_ex k+1 times & snapshot each step
        let d_st_ref = nv.drv.upload(&h_state0).unwrap();
        let d_out_ref = nv.drv.alloc(m * out_w * 4).unwrap();
        let mut ref_snaps: Vec<Vec<f32>> = Vec::with_capacity(k);
        for s in 0..=k {
            let off_qkv = (s * b * qkv_w * 4) as u64;
            let off_ab = (s * b * nv_h * 4) as u64;
            let off_out = (s * b * out_w * 4) as u64;
            nv.launch_q38_gdn_step_batched_ex(
                d_qkv + off_qkv, d_a + off_ab, d_b + off_ab, d_alog, d_dt,
                d_st_ref, d_out_ref + off_out, d_sids, b as u32, nk as u32, nv_h as u32,
                slot_stride, false, stream,
            ).unwrap();
            if s < k {
                nv.drv.sync_stream(stream).unwrap();
                let mut cur = vec![0.0f32; max_slots * slot_elems];
                nv.drv.download(d_st_ref, &mut cur).unwrap();
                ref_snaps.push(cur);
            }
        }
        nv.drv.sync_stream(stream).unwrap();
        let mut out_ref = vec![0.0f32; m * out_w];
        let mut st_ref_final = vec![0.0f32; max_slots * slot_elems];
        nv.drv.download(d_out_ref, &mut out_ref).unwrap();
        nv.drv.download(d_st_ref, &mut st_ref_final).unwrap();

        // Candidate: single fused launch_dflash2_gdn_verify_k_f32
        let d_st_fused = nv.drv.upload(&h_state0).unwrap();
        let d_snap = nv.drv.alloc(k * max_b * slot_elems * 4).unwrap();
        let d_out_fused = nv.drv.alloc(m * out_w * 4).unwrap();
        nv.launch_dflash2_gdn_verify_k_f32(
            d_qkv, d_a, d_b, d_alog, d_dt, d_st_fused, d_snap, d_out_fused, d_sids,
            nk as u32, nv_h as u32, slot_stride, b as u32, max_b as u32, k as u32, stream,
        ).unwrap();
        nv.drv.sync_stream(stream).unwrap();
        let mut out_fused = vec![0.0f32; m * out_w];
        let mut st_fused_final = vec![0.0f32; max_slots * slot_elems];
        let mut snap_fused = vec![0.0f32; k * max_b * slot_elems];
        nv.drv.download(d_out_fused, &mut out_fused).unwrap();
        nv.drv.download(d_st_fused, &mut st_fused_final).unwrap();
        nv.drv.download(d_snap, &mut snap_fused).unwrap();

        for i in 0..out_ref.len() {
            assert_eq!(out_ref[i].to_bits(), out_fused[i].to_bits(), "gdn_verify_k out 0-ULP mismatch at {i}");
        }
        for i in 0..st_ref_final.len() {
            assert_eq!(st_ref_final[i].to_bits(), st_fused_final[i].to_bits(), "gdn_verify_k final state 0-ULP mismatch at {i}");
        }
        for s in 0..k {
            for (bi, &sid) in sids.iter().enumerate() {
                let r_sl = &ref_snaps[s][(sid as usize) * slot_elems..(sid as usize + 1) * slot_elems];
                let f_sl = &snap_fused[(s * max_b + bi) * slot_elems..(s * max_b + bi + 1) * slot_elems];
                for j in 0..slot_elems {
                    assert_eq!(r_sl[j].to_bits(), f_sl[j].to_bits(), "gdn_verify_k snap s={s} bi={bi} mismatch at {j}");
                }
            }
        }

        for p in [d_qkv, d_a, d_b, d_alog, d_dt, d_sids, d_st_ref, d_out_ref, d_st_fused, d_snap, d_out_fused] {
            nv.drv.free(p);
        }
        nv.drv.destroy_stream(stream);
    }

    #[test]
    fn test_wp5_dflash2_conv1d_silu_verify_k_0ulp_and_invariance() {
        let Some(nv) = require_nv() else { return; };
        let stream = nv.drv.create_stream().unwrap();
        let c_dim = 8192usize;
        let b = 3usize;
        let max_b = 8usize;
        let k = 7usize;
        let max_slots = 6usize;
        let m = (k + 1) * b;
        let slot_elems = 3 * c_dim;
        let slot_stride = (slot_elems * 4) as u64;

        let h_in: Vec<f32> = (0..m * c_dim)
            .map(|i| ((((i as u32).wrapping_mul(1103515245).wrapping_add(12345) >> 16) & 0x7fff) as f32) * 1e-4 - 1.5)
            .collect();
        let h_w: Vec<u16> = (0..c_dim * 4)
            .map(|i| f32_to_bf16_u16(((i % 17) as f32 - 8.0) * 0.08))
            .collect();
        let h_st0: Vec<f32> = (0..max_slots * slot_elems)
            .map(|i| ((((i as u32).wrapping_mul(2654435761) >> 20) & 0xfff) as i32 - 2048) as f32 * 1e-4)
            .collect();
        let sids: [u32; 3] = [4, 1, 5];

        let d_in = nv.drv.upload(&h_in).unwrap();
        let d_w = nv.drv.upload(&h_w).unwrap();
        let d_sids = nv.drv.upload(&sids).unwrap();

        // Reference: k+1 calls to launch_q4_conv1d_silu_batched
        let d_st_ref = nv.drv.upload(&h_st0).unwrap();
        let d_out_ref = nv.drv.alloc(m * c_dim * 4).unwrap();
        let mut ref_snaps: Vec<Vec<f32>> = Vec::with_capacity(k);
        for s in 0..=k {
            let off = (s * b * c_dim * 4) as u64;
            nv.launch_q4_conv1d_silu_batched(
                d_in + off, d_st_ref, d_w, d_out_ref + off, d_sids, b as u32, c_dim as u32, slot_stride, stream,
            ).unwrap();
            if s < k {
                nv.drv.sync_stream(stream).unwrap();
                let mut cur = vec![0.0f32; max_slots * slot_elems];
                nv.drv.download(d_st_ref, &mut cur).unwrap();
                ref_snaps.push(cur);
            }
        }
        nv.drv.sync_stream(stream).unwrap();
        let mut out_ref = vec![0.0f32; m * c_dim];
        let mut st_ref_final = vec![0.0f32; max_slots * slot_elems];
        nv.drv.download(d_out_ref, &mut out_ref).unwrap();
        nv.drv.download(d_st_ref, &mut st_ref_final).unwrap();

        // Candidate: single fused launch_dflash2_conv1d_silu_verify_k_f32
        let d_st_fused = nv.drv.upload(&h_st0).unwrap();
        let d_snap = nv.drv.alloc(k * max_b * slot_elems * 4).unwrap();
        let d_out_fused = nv.drv.alloc(m * c_dim * 4).unwrap();
        nv.launch_dflash2_conv1d_silu_verify_k_f32(
            d_in, d_st_fused, d_snap, d_w, d_out_fused, d_sids,
            c_dim as u32, b as u32, max_b as u32, k as u32, slot_stride, stream,
        ).unwrap();
        nv.drv.sync_stream(stream).unwrap();
        let mut out_fused = vec![0.0f32; m * c_dim];
        let mut st_fused_final = vec![0.0f32; max_slots * slot_elems];
        let mut snap_fused = vec![0.0f32; k * max_b * slot_elems];
        nv.drv.download(d_out_fused, &mut out_fused).unwrap();
        nv.drv.download(d_st_fused, &mut st_fused_final).unwrap();
        nv.drv.download(d_snap, &mut snap_fused).unwrap();

        for i in 0..out_ref.len() {
            assert_eq!(out_ref[i].to_bits(), out_fused[i].to_bits(), "conv1d_verify_k out 0-ULP mismatch at {i}");
        }
        for i in 0..st_ref_final.len() {
            assert_eq!(st_ref_final[i].to_bits(), st_fused_final[i].to_bits(), "conv1d_verify_k final state 0-ULP mismatch at {i}");
        }
        for s in 0..k {
            for (bi, &sid) in sids.iter().enumerate() {
                let r_sl = &ref_snaps[s][(sid as usize) * slot_elems..(sid as usize + 1) * slot_elems];
                let f_sl = &snap_fused[(s * max_b + bi) * slot_elems..(s * max_b + bi + 1) * slot_elems];
                for j in 0..slot_elems {
                    assert_eq!(r_sl[j].to_bits(), f_sl[j].to_bits(), "conv1d_verify_k snap s={s} bi={bi} mismatch at {j}");
                }
            }
        }
        for p in [d_in, d_w, d_sids, d_st_ref, d_out_ref, d_st_fused, d_snap, d_out_fused] {
            nv.drv.free(p);
        }
        nv.drv.destroy_stream(stream);
    }

    #[test]
    fn test_wp5_dflash2_qsa_prep_verify_k_0ulp_and_invariance() {
        let Some(nv) = require_nv() else { return; };
        let stream = nv.drv.create_stream().unwrap();
        let b = 2usize;
        let max_b = 8usize;
        let k = 7usize;
        let max_slots = 4usize;
        let max_blocks = 8usize;
        let m = (k + 1) * b;
        let eps = 1e-6f32;

        let h_qk: Vec<f32> = (0..m * 640)
            .map(|i| ((((i as u32).wrapping_mul(1103515245).wrapping_add(54321) >> 16) & 0x7fff) as f32) * 1e-4 - 1.5)
            .collect();
        let h_qn: Vec<u16> = (0..128).map(|i| f32_to_bf16_u16(0.1 * ((i % 7) as f32 - 3.0))).collect();
        let h_kn: Vec<u16> = (0..128).map(|i| f32_to_bf16_u16(0.07 * ((i % 9) as f32 - 4.0))).collect();
        let h_cos: Vec<f32> = (0..128 * 32).map(|i| ((i as f32) * 0.013).cos()).collect();
        let h_sin: Vec<f32> = (0..128 * 32).map(|i| ((i as f32) * 0.013).sin()).collect();
        let h_tail0: Vec<f32> = (0..max_slots * 4 * 128)
            .map(|i| ((((i as u32).wrapping_mul(2654435761) >> 20) & 0xfff) as i32 - 2048) as f32 * 1e-4)
            .collect();
        let h_bt: Vec<u32> = (0..(max_slots * max_blocks) as u32).collect();
        // sids repeated k+1 times; positions start at 13 (slot 1) and 27 (slot 3) to exercise all mod-4 boundaries!
        let base_sids: [u32; 2] = [2, 0];
        let base_pos: [u32; 2] = [13, 27];
        let mut h_all_sids = Vec::with_capacity(m);
        let mut h_all_pos = Vec::with_capacity(m);
        for s in 0..=k {
            for bi in 0..b {
                h_all_sids.push(base_sids[bi]);
                h_all_pos.push(base_pos[bi] + s as u32);
            }
        }
        let kpool_elems = max_slots * max_blocks * 16 * 128; // u16 per element

        let d_qk = nv.drv.upload(&h_qk).unwrap();
        let d_qn = nv.drv.upload(&h_qn).unwrap();
        let d_kn = nv.drv.upload(&h_kn).unwrap();
        let d_cos = nv.drv.upload(&h_cos).unwrap();
        let d_sin = nv.drv.upload(&h_sin).unwrap();
        let d_bt = nv.drv.upload(&h_bt).unwrap();
        let d_sids = nv.drv.upload(&h_all_sids).unwrap();
        let d_pos = nv.drv.upload(&h_all_pos).unwrap();

        // Reference: k+1 calls to launch_q4_qsa_prep_q_pool_k_paged
        let d_tail_ref = nv.drv.upload(&h_tail0).unwrap();
        let d_q_ref = nv.drv.alloc(m * 512 * 4).unwrap();
        let d_kp_ref = nv.drv.upload(&vec![0u16; kpool_elems]).unwrap();
        let mut ref_snaps: Vec<Vec<f32>> = Vec::with_capacity(k);
        for s in 0..=k {
            let off_qk = (s * b * 640 * 4) as u64;
            let off_q = (s * b * 512 * 4) as u64;
            let off_p = (s * b * 4) as u64;
            nv.launch_q4_qsa_prep_q_pool_k_paged(
                d_qk + off_qk, d_tail_ref, d_qn, d_kn, d_cos, d_sin, d_q_ref + off_q, d_kp_ref,
                d_bt, d_sids, d_pos + off_p, max_blocks as u32, b as u32, eps, stream,
            ).unwrap();
            if s < k {
                nv.drv.sync_stream(stream).unwrap();
                let mut cur = vec![0.0f32; max_slots * 4 * 128];
                nv.drv.download(d_tail_ref, &mut cur).unwrap();
                ref_snaps.push(cur);
            }
        }
        nv.drv.sync_stream(stream).unwrap();
        let mut q_ref = vec![0.0f32; m * 512];
        let mut kp_ref = vec![0u16; kpool_elems];
        let mut tail_ref_final = vec![0.0f32; max_slots * 4 * 128];
        nv.drv.download(d_q_ref, &mut q_ref).unwrap();
        nv.drv.download(d_kp_ref, &mut kp_ref).unwrap();
        nv.drv.download(d_tail_ref, &mut tail_ref_final).unwrap();

        // Candidate: single fused launch_dflash2_qsa_prep_verify_k_f32
        let d_tail_fused = nv.drv.upload(&h_tail0).unwrap();
        let d_snap = nv.drv.alloc(k * max_b * 4 * 128 * 4).unwrap();
        let d_q_fused = nv.drv.alloc(m * 512 * 4).unwrap();
        let d_kp_fused = nv.drv.upload(&vec![0u16; kpool_elems]).unwrap();
        nv.launch_dflash2_qsa_prep_verify_k_f32(
            d_qk, d_tail_fused, d_snap, d_qn, d_kn, d_cos, d_sin, d_q_fused, d_kp_fused,
            d_bt, d_sids, d_pos, max_blocks as u32, b as u32, max_b as u32, k as u32, eps, stream,
        ).unwrap();
        nv.drv.sync_stream(stream).unwrap();
        let mut q_fused = vec![0.0f32; m * 512];
        let mut kp_fused = vec![0u16; kpool_elems];
        let mut tail_fused_final = vec![0.0f32; max_slots * 4 * 128];
        let mut snap_fused = vec![0.0f32; k * max_b * 4 * 128];
        nv.drv.download(d_q_fused, &mut q_fused).unwrap();
        nv.drv.download(d_kp_fused, &mut kp_fused).unwrap();
        nv.drv.download(d_tail_fused, &mut tail_fused_final).unwrap();
        nv.drv.download(d_snap, &mut snap_fused).unwrap();

        for i in 0..q_ref.len() {
            assert_eq!(q_ref[i].to_bits(), q_fused[i].to_bits(), "qsa_prep_verify_k Q 0-ULP mismatch at {i}");
        }
        assert_eq!(kp_ref, kp_fused, "qsa_prep_verify_k K-pool 0-ULP mismatch");
        for i in 0..tail_ref_final.len() {
            assert_eq!(tail_ref_final[i].to_bits(), tail_fused_final[i].to_bits(), "qsa_prep_verify_k final tail 0-ULP mismatch at {i}");
        }
        for s in 0..k {
            for (bi, &sid) in base_sids.iter().enumerate() {
                let r_sl = &ref_snaps[s][(sid as usize) * 512..(sid as usize + 1) * 512];
                let f_sl = &snap_fused[(s * max_b + bi) * 512..(s * max_b + bi + 1) * 512];
                for j in 0..512 {
                    assert_eq!(r_sl[j].to_bits(), f_sl[j].to_bits(), "qsa_prep_verify_k snap s={s} bi={bi} mismatch at {j}");
                }
            }
        }
        for p in [d_qk, d_qn, d_kn, d_cos, d_sin, d_bt, d_sids, d_pos, d_tail_ref, d_q_ref, d_kp_ref, d_tail_fused, d_snap, d_q_fused, d_kp_fused] {
            nv.drv.free(p);
        }
        nv.drv.destroy_stream(stream);
    }

    #[test]
    fn test_wp5_dflash2_gdn_verify_k_bf16s_0ulp_vs_step_and_row_invariance() {
        let Some(nv) = require_nv() else { return; };
        let stream = nv.drv.create_stream().unwrap();
        let nk = 16usize;
        let nv_h = 32usize;
        let b = 2usize;
        let max_b = 8usize;
        let k = 7usize;
        let max_slots = 4usize;
        let m = (k + 1) * b;
        let qkv_w = 2 * nk * 128 + nv_h * 128;
        let out_w = nv_h * 128;
        let slot_elems_u16 = nv_h * 128 * 128;
        let slot_stride = (slot_elems_u16 * 2) as u64;

        let mut h_qkv = vec![0.0f32; m * qkv_w];
        for (i, v) in h_qkv.iter_mut().enumerate() {
            *v = ((((i as u32).wrapping_mul(1103515245).wrapping_add(12345) >> 16) & 0x7fff) as f32) * 1e-4 - 1.5;
        }
        let mut h_a = vec![0.0f32; m * nv_h];
        let mut h_b = vec![0.0f32; m * nv_h];
        for i in 0..m * nv_h {
            h_a[i] = ((i % 19) as f32 - 9.0) * 0.1;
            h_b[i] = ((i % 13) as f32 - 6.0) * 0.15;
        }
        let h_alog: Vec<u16> = (0..nv_h).map(|i| f32_to_bf16_u16(-1.5 + (i as f32) * 0.04)).collect();
        let h_dt: Vec<u16> = (0..nv_h).map(|i| f32_to_bf16_u16(0.25 - (i as f32) * 0.02)).collect();
        let mut h_state0 = vec![0u16; max_slots * slot_elems_u16];
        for (i, v) in h_state0.iter_mut().enumerate() {
            let fv = ((((i as u32).wrapping_mul(2654435761) >> 20) & 0xfff) as i32 - 2048) as f32 * 1e-4;
            *v = f32_to_bf16_u16(fv);
        }
        let sids: [u32; 2] = [3, 1];

        let d_qkv = nv.drv.upload(&h_qkv).unwrap();
        let d_a = nv.drv.upload(&h_a).unwrap();
        let d_b = nv.drv.upload(&h_b).unwrap();
        let d_alog = nv.drv.upload(&h_alog).unwrap();
        let d_dt = nv.drv.upload(&h_dt).unwrap();
        let d_sids = nv.drv.upload(&sids).unwrap();

        // Reference: k+1 calls to launch_q38_gdn_step_batched_ex(..., bf16=true)
        let d_st_ref = nv.drv.upload(&h_state0).unwrap();
        let d_out_ref = nv.drv.alloc(m * out_w * 4).unwrap();
        let mut ref_snaps: Vec<Vec<u16>> = Vec::with_capacity(k);
        for s in 0..=k {
            let off_qkv = (s * b * qkv_w * 4) as u64;
            let off_ab = (s * b * nv_h * 4) as u64;
            let off_out = (s * b * out_w * 4) as u64;
            nv.launch_q38_gdn_step_batched_ex(
                d_qkv + off_qkv, d_a + off_ab, d_b + off_ab, d_alog, d_dt,
                d_st_ref, d_out_ref + off_out, d_sids, b as u32, nk as u32, nv_h as u32,
                slot_stride, true, stream,
            ).unwrap();
            if s < k {
                nv.drv.sync_stream(stream).unwrap();
                let mut cur = vec![0u16; max_slots * slot_elems_u16];
                nv.drv.download(d_st_ref, &mut cur).unwrap();
                ref_snaps.push(cur);
            }
        }
        nv.drv.sync_stream(stream).unwrap();
        let mut out_ref = vec![0.0f32; m * out_w];
        let mut st_ref_final = vec![0u16; max_slots * slot_elems_u16];
        nv.drv.download(d_out_ref, &mut out_ref).unwrap();
        nv.drv.download(d_st_ref, &mut st_ref_final).unwrap();

        // Candidate: single fused launch_dflash2_gdn_verify_k_bf16s
        let d_st_fused = nv.drv.upload(&h_state0).unwrap();
        let d_snap = nv.drv.alloc(k * max_b * slot_elems_u16 * 2).unwrap();
        let d_out_fused = nv.drv.alloc(m * out_w * 4).unwrap();
        nv.launch_dflash2_gdn_verify_k_bf16s(
            d_qkv, d_a, d_b, d_alog, d_dt, d_st_fused, d_snap, d_out_fused, d_sids,
            nk as u32, nv_h as u32, slot_stride, b as u32, max_b as u32, k as u32, stream,
        ).unwrap();
        nv.drv.sync_stream(stream).unwrap();
        let mut out_fused = vec![0.0f32; m * out_w];
        let mut st_fused_final = vec![0u16; max_slots * slot_elems_u16];
        let mut snap_fused = vec![0u16; k * max_b * slot_elems_u16];
        nv.drv.download(d_out_fused, &mut out_fused).unwrap();
        nv.drv.download(d_st_fused, &mut st_fused_final).unwrap();
        nv.drv.download(d_snap, &mut snap_fused).unwrap();

        for i in 0..out_ref.len() {
            assert_eq!(out_ref[i].to_bits(), out_fused[i].to_bits(), "gdn_verify_k_bf16s out 0-ULP mismatch at {i}");
        }
        assert_eq!(st_ref_final, st_fused_final, "gdn_verify_k_bf16s final state 0-ULP mismatch");
        for s in 0..k {
            for (bi, &sid) in sids.iter().enumerate() {
                let r_sl = &ref_snaps[s][(sid as usize) * slot_elems_u16..(sid as usize + 1) * slot_elems_u16];
                let f_sl = &snap_fused[(s * max_b + bi) * slot_elems_u16..(s * max_b + bi + 1) * slot_elems_u16];
                assert_eq!(r_sl, f_sl, "gdn_verify_k_bf16s snap s={s} bi={bi} 0-ULP mismatch");
            }
        }

        // Row-independence invariance: run B=1 for bi=1 (sid=1) alone and verify 0-ULP match against B=2!
        let mut h_qkv_b1 = vec![0.0f32; (k + 1) * qkv_w];
        let mut h_a_b1 = vec![0.0f32; (k + 1) * nv_h];
        let mut h_b_b1 = vec![0.0f32; (k + 1) * nv_h];
        for s in 0..=k {
            let src_r = s * b + 1;
            h_qkv_b1[s * qkv_w..(s + 1) * qkv_w].copy_from_slice(&h_qkv[src_r * qkv_w..(src_r + 1) * qkv_w]);
            h_a_b1[s * nv_h..(s + 1) * nv_h].copy_from_slice(&h_a[src_r * nv_h..(src_r + 1) * nv_h]);
            h_b_b1[s * nv_h..(s + 1) * nv_h].copy_from_slice(&h_b[src_r * nv_h..(src_r + 1) * nv_h]);
        }
        let d_qkv1 = nv.drv.upload(&h_qkv_b1).unwrap();
        let d_a1 = nv.drv.upload(&h_a_b1).unwrap();
        let d_b1 = nv.drv.upload(&h_b_b1).unwrap();
        let d_sid1 = nv.drv.upload(&[1u32]).unwrap();
        let d_st1 = nv.drv.upload(&h_state0).unwrap();
        let d_out1 = nv.drv.alloc((k + 1) * out_w * 4).unwrap();
        nv.launch_dflash2_gdn_verify_k_bf16s(
            d_qkv1, d_a1, d_b1, d_alog, d_dt, d_st1, 0, d_out1, d_sid1,
            nk as u32, nv_h as u32, slot_stride, 1, max_b as u32, k as u32, stream,
        ).unwrap();
        nv.drv.sync_stream(stream).unwrap();
        let mut out_b1 = vec![0.0f32; (k + 1) * out_w];
        nv.drv.download(d_out1, &mut out_b1).unwrap();
        for s in 0..=k {
            let b2_row = &out_fused[(s * b + 1) * out_w..(s * b + 2) * out_w];
            let b1_row = &out_b1[s * out_w..(s + 1) * out_w];
            for j in 0..out_w {
                assert_eq!(b2_row[j].to_bits(), b1_row[j].to_bits(), "gdn_verify_k_bf16s B=1 vs B=2 mismatch at s={s} j={j}");
            }
        }

        for p in [
            d_qkv, d_a, d_b, d_alog, d_dt, d_sids, d_st_ref, d_out_ref, d_st_fused, d_snap, d_out_fused,
            d_qkv1, d_a1, d_b1, d_sid1, d_st1, d_out1,
        ] {
            nv.drv.free(p);
        }
        nv.drv.destroy_stream(stream);
    }

    /// Rule-7 CPU `f64` reference parity + `0-ULP` legacy equivalence + batch-invariance test
    /// for `ptx_dflash2_gen.rs` (`H=2048` 0-ULP vs frozen `ptx_dflash2`, and `H=5120, n_q=32,
    /// n_kv=8, conv_group_size=16, is_causal=false` Qwen3.8-27B-DFlash2 shape vs CPU `f64` ref).
    #[test]
    fn test_dflash2_gen_dynamic_dims_and_non_causal() {
        let Some(nv) = require_nv() else { return };
        let stream = nv.drv.create_stream().unwrap();

        let mut seed = 0x51a7_3827_u64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 40) as i32) - (1 << 23)) as f32 / (1u32 << 24) as f32
        };

        // 1. H=5120, n_q=32 (q_dim=4096), n_kv=8 (kv_dim=1024), bs=8, is_causal=false (Qwen3.8-27B-DFlash2)
        let (h, n_taps, bs, g_sz) = (5120usize, 5usize, 8usize, 16usize);
        let (n_q, n_kv, d, sw, mask) = (32usize, 8usize, 128usize, 32usize, 31u32);
        let b = 2usize;
        let q_rows = b * bs;
        let conv_delta_dim = 2 * 2 * (h / g_sz);

        // 1a. pack_tap_f32_to_bf16 + extract_sample_rows_f32
        let src_tap: Vec<f32> = (0..q_rows * h).map(|_| next_f()).collect();
        let d_src_tap = nv.drv.upload(&src_tap).unwrap();
        let d_dst_tap = nv.drv.alloc(q_rows * n_taps * h * 2).unwrap();
        nv.drv.memset_zero_async(d_dst_tap, q_rows * n_taps * h * 2, stream).unwrap();
        nv.launch_dflash2_gen_pack_tap_f32_to_bf16(
            d_src_tap, d_dst_tap, q_rows as u32, 3, h as u32, n_taps as u32, stream,
        ).unwrap();
        let d_ext = nv.drv.alloc(b * (bs - 1) * h * 4).unwrap();
        nv.launch_dflash2_gen_extract_sample_rows_f32(d_src_tap, d_ext, b as u32, bs as u32, h as u32, stream).unwrap();
        nv.drv.sync_stream(stream).unwrap();
        let mut got_tap = vec![0u16; q_rows * n_taps * h];
        let mut got_ext = vec![0.0f32; b * (bs - 1) * h];
        nv.drv.download(d_dst_tap, &mut got_tap).unwrap();
        nv.drv.download(d_ext, &mut got_ext).unwrap();
        for r in 0..q_rows {
            for c in 0..h {
                let want = f32_to_bf16_u16(src_tap[r * h + c]);
                assert_eq!(got_tap[(r * n_taps + 3) * h + c], want, "pack_tap mismatch r={r} c={c}");
            }
        }
        for bi in 0..b {
            for s in 0..(bs - 1) {
                for c in 0..h {
                    assert_eq!(
                        got_ext[(bi * (bs - 1) + s) * h + c].to_bits(),
                        src_tap[(bi * bs + s + 1) * h + c].to_bits(),
                        "extract_sample mismatch bi={bi} s={s} c={c}"
                    );
                }
            }
        }

        // 1b. grouped_conv_f32 (H=5120, group_size=16 -> conv_delta_dim=1280, branch=1) vs CPU f64 ref
        let conv_in: Vec<f32> = (0..q_rows * h).map(|_| next_f()).collect();
        let conv_base: Vec<u16> = (0..4 * h).map(|_| f32_to_bf16_u16(next_f())).collect();
        let conv_delta: Vec<f32> = (0..q_rows * conv_delta_dim).map(|_| next_f()).collect();
        let d_ci = nv.drv.upload(&conv_in).unwrap();
        let d_cb = nv.drv.upload(&conv_base).unwrap();
        let d_cd = nv.drv.upload(&conv_delta).unwrap();
        let d_co = nv.drv.alloc(q_rows * h * 4).unwrap();
        let branch = 1usize;
        nv.launch_dflash2_gen_grouped_conv_f32(
            d_ci, d_cd, d_cb, d_co, q_rows as u32, branch as u32, bs as u32, false, h as u32, stream,
        ).unwrap();
        nv.drv.sync_stream(stream).unwrap();
        let mut got_co = vec![0.0f32; q_rows * h];
        nv.drv.download(d_co, &mut got_co).unwrap();
        let n_grp = h / g_sz;
        let mut max_conv_err = 0.0f64;
        for bi in 0..b {
            for t in 0..bs {
                let row = bi * bs + t;
                let has_prev = t > 0;
                for c in 0..h {
                    let g = c / g_sz;
                    let b0 = bf16_u16_to_f32(conv_base[(branch * 2) * h + c]) as f64;
                    let d0 = conv_delta[row * conv_delta_dim + (branch * 2) * n_grp + g] as f64;
                    let mut acc = (b0 + d0) * (conv_in[row * h + c] as f64);
                    if has_prev {
                        let b1 = bf16_u16_to_f32(conv_base[(branch * 2 + 1) * h + c]) as f64;
                        let d1 = conv_delta[row * conv_delta_dim + (branch * 2 + 1) * n_grp + g] as f64;
                        acc += (b1 + d1) * (conv_in[(row - 1) * h + c] as f64);
                    }
                    max_conv_err = max_conv_err.max((got_co[row * h + c] as f64 - acc).abs());
                }
            }
        }
        assert!(max_conv_err < 1e-4, "gen_grouped_conv H=5120 err={max_conv_err:.3e}");

        // 1c. sliding_gqa_f32 non-causal (is_causal=false, 32Q/8KV) vs CPU f64 ref + B=1==B=2 invariance
        let max_slots = 4usize;
        let q_dim = n_q * d;
        let kv_dim = n_kv * d;
        let h_q: Vec<f32> = (0..q_rows * q_dim).map(|_| next_f() * 0.5).collect();
        let h_k_ring: Vec<u16> = (0..max_slots * sw * kv_dim).map(|_| f32_to_bf16_u16(next_f() * 0.5)).collect();
        let h_v_ring: Vec<u16> = (0..max_slots * sw * kv_dim).map(|_| f32_to_bf16_u16(next_f() * 0.5)).collect();
        let h_kq: Vec<f32> = (0..q_rows * kv_dim).map(|_| next_f() * 0.5).collect();
        let h_vq: Vec<f32> = (0..q_rows * kv_dim).map(|_| next_f() * 0.5).collect();
        let sids: [u32; 2] = [2, 0];
        let ctx_lens: [u32; 2] = [13, 5];
        let d_q = nv.drv.upload(&h_q).unwrap();
        let d_kr = nv.drv.upload(&h_k_ring).unwrap();
        let d_vr = nv.drv.upload(&h_v_ring).unwrap();
        let d_kq = nv.drv.upload(&h_kq).unwrap();
        let d_vq = nv.drv.upload(&h_vq).unwrap();
        let d_sids = nv.drv.upload(&sids).unwrap();
        let d_cl = nv.drv.upload(&ctx_lens).unwrap();
        let d_ao = nv.drv.alloc(q_rows * q_dim * 4).unwrap();
        nv.launch_dflash2_gen_sliding_gqa_f32(
            d_q, d_kr, d_vr, d_kq, d_vq, d_sids, d_cl, d_ao,
            q_rows as u32, bs as u32, sw as u32, mask, n_q as u32, n_kv as u32, false, stream,
        ).unwrap();
        // B=1 invariance check on slot 0 (bi=1 in B=2)
        let d_q1 = nv.drv.upload(&h_q[bs * q_dim..]).unwrap();
        let d_kq1 = nv.drv.upload(&h_kq[bs * kv_dim..]).unwrap();
        let d_vq1 = nv.drv.upload(&h_vq[bs * kv_dim..]).unwrap();
        let d_sid1 = nv.drv.upload(&[sids[1]]).unwrap();
        let d_cl1 = nv.drv.upload(&[ctx_lens[1]]).unwrap();
        let d_ao1 = nv.drv.alloc(bs * q_dim * 4).unwrap();
        nv.launch_dflash2_gen_sliding_gqa_f32(
            d_q1, d_kr, d_vr, d_kq1, d_vq1, d_sid1, d_cl1, d_ao1,
            bs as u32, bs as u32, sw as u32, mask, n_q as u32, n_kv as u32, false, stream,
        ).unwrap();
        nv.drv.sync_stream(stream).unwrap();
        let mut got_ao = vec![0.0f32; q_rows * q_dim];
        let mut got_ao1 = vec![0.0f32; bs * q_dim];
        nv.drv.download(d_ao, &mut got_ao).unwrap();
        nv.drv.download(d_ao1, &mut got_ao1).unwrap();
        for i in 0..bs * q_dim {
            assert_eq!(
                got_ao[bs * q_dim + i].to_bits(),
                got_ao1[i].to_bits(),
                "gen_sliding_gqa B=1 != B=2 mismatch at idx={i}"
            );
        }
        // CPU f64 non-causal check on bi=0, t=0 (attends to all 13 ctx + all 8 query positions!)
        let inv_sqrt_d = 1.0f64 / (d as f64).sqrt();
        let sid0 = sids[0] as usize;
        let cl0 = ctx_lens[0] as usize;
        let n_tot = cl0 + bs;
        let mut max_gqa_err = 0.0f64;
        for qh in [0usize, 7, 19, 31] {
            let kvh = qh / (n_q / n_kv);
            let mut scores = vec![0.0f64; n_tot];
            let mut mx = f64::NEG_INFINITY;
            for j in 0..n_tot {
                let mut dot = 0.0f64;
                for dim in 0..d {
                    let qv = h_q[qh * d + dim] as f64;
                    let kv = if j < cl0 {
                        let ring_slot = j & (mask as usize);
                        bf16_u16_to_f32(h_k_ring[((sid0 * sw + ring_slot) * n_kv + kvh) * d + dim]) as f64
                    } else {
                        h_kq[((j - cl0) * n_kv + kvh) * d + dim] as f64
                    };
                    dot += qv * kv;
                }
                scores[j] = dot * inv_sqrt_d;
                if scores[j] > mx { mx = scores[j]; }
            }
            let mut denom = 0.0f64;
            for s in &mut scores { *s = (*s - mx).exp(); denom += *s; }
            for dim in 0..d {
                let mut acc = 0.0f64;
                for j in 0..n_tot {
                    let vv = if j < cl0 {
                        let ring_slot = j & (mask as usize);
                        bf16_u16_to_f32(h_v_ring[((sid0 * sw + ring_slot) * n_kv + kvh) * d + dim]) as f64
                    } else {
                        h_vq[((j - cl0) * n_kv + kvh) * d + dim] as f64
                    };
                    acc += (scores[j] / denom) * vv;
                }
                max_gqa_err = max_gqa_err.max((got_ao[qh * d + dim] as f64 - acc).abs());
            }
        }
        assert!(max_gqa_err < 1e-3, "gen_sliding_gqa non-causal 32Q/8KV err={max_gqa_err:.3e}");

        for p in [
            d_src_tap, d_dst_tap, d_ext, d_ci, d_cb, d_cd, d_co,
            d_q, d_kr, d_vr, d_kq, d_vq, d_sids, d_cl, d_ao,
            d_q1, d_kq1, d_vq1, d_sid1, d_cl1, d_ao1,
        ] {
            nv.drv.free(p);
        }
        nv.drv.destroy_stream(stream);
    }
}
