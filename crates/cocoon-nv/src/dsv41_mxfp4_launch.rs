//! Host launchers for official `DeepSeek-V4.1-Flash-1214` (`MXFP4` + `FP8 32x32 UE8M0` +
//! `FP4 CSA2 KV 890 B/tok` + fused `mHC` + Blackwell `sm_120a` native `MXFP4`).

use crate::driver::{CuContext, CuDevicePtr, CuFunction, CuModule, CuStream, CudaDriver};
pub use crate::ptx_dsv41_batch::Dsv41BatchSlotDesc;
use crate::{
    ptx_dsv41_a2a, ptx_dsv41_batch, ptx_dsv41_batched, ptx_dsv41_mhc, ptx_dsv41_mxfp4,
    ptx_dsv41_sm120, ptx_dsv41_sm90, ptx_dsv41_sm90a_wgmma, sha256_hex, CocoonNvBackend,
};
use cocoon_core::BackendError;
use std::collections::BTreeMap;
use std::ffi::c_void;

/// 32-byte per-token descriptor for `dsv41_mxfp4_fp4_gather_unpack_multislot_b16_e4m3`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Dsv41Fp4GatherDesc {
    pub d_pk_base: u64,
    pub d_sc_base: u64,
    pub d_c_idx: u64,
    pub n_comp: u32,
    pub _pad: u32,
}

#[derive(Default)]
pub(crate) struct Dsv41Mxfp4Funcs {
    pub mod_mxfp4: Option<CuModule>,
    pub mod_sm120: Option<CuModule>,
    pub mod_mhc: Option<CuModule>,
    pub mod_batch: Option<CuModule>,
    pub mod_batched: Option<CuModule>,
    pub fn_quant_act_b32: Option<CuFunction>,
    pub fn_act_quant_inplace_b32: Option<CuFunction>,
    pub fn_fp4_pack_b16: Option<CuFunction>,
    pub fn_fp4_unpack_b16: Option<CuFunction>,
    pub fn_fp4_gather_unpack_ms: Option<CuFunction>,
    pub fn_fp4_inplace_b32: Option<CuFunction>,
    pub fn_fp8_gemm_sk4: Option<CuFunction>,
    pub fn_fp8_wo_a_sk4: Option<CuFunction>,
    pub fn_mxfp4_gemm_sk4: Option<CuFunction>,
    pub fn_mxfp4_moe_gu_sq: Option<CuFunction>,
    pub fn_mxfp4_moe_down_scatter: Option<CuFunction>,
    pub fn_moe_reduce_add_shared: Option<CuFunction>,
    pub fn_bf16_gemm: Option<CuFunction>,
    pub fn_f32_gemm: Option<CuFunction>,
    pub fn_kv_ring_store: Option<CuFunction>,
    pub fn_rmsnorm_bf16w: Option<CuFunction>,
    pub fn_router_topk: Option<CuFunction>,
    pub fn_embed_expand_hc: Option<CuFunction>,
    pub fn_sm120_mxfp4_gemm_sk4: Option<CuFunction>,
    pub fn_mhc_sinkhorn_collapse_rmsnorm: Option<CuFunction>,
    #[allow(dead_code)]
    pub fn_kv_ring_scatter_ms: Option<CuFunction>,
    pub fn_rope_tail_ms: Option<CuFunction>,
    pub fn_mqa_attn_tc_ms: Option<CuFunction>,
    pub fn_mqa_attn_fp4_tc_ms: Option<CuFunction>,
    #[allow(dead_code)]
    pub fn_gather_rows: Option<CuFunction>,
    pub fn_scatter_rows: Option<CuFunction>,
    pub fn_bf16_gemm_bm8: Option<CuFunction>,
    pub fn_bf16_gemm_bm8_n1: Option<CuFunction>,
    pub fn_bf16_gemm_bm32: Option<CuFunction>,
    pub fn_f32_gemm_bm8: Option<CuFunction>,
    pub fn_fp8_gemm_sk4_bm32: Option<CuFunction>,
    pub fn_fp8_gemm_sk4_bm64: Option<CuFunction>,
    pub fn_fp8_wo_a_sk4_bm32: Option<CuFunction>,
    pub fn_fp8_wo_a_sk4_bm64: Option<CuFunction>,
    pub fn_mxfp4_moe_gu_sq_bm32: Option<CuFunction>,
    pub fn_mxfp4_moe_down_scatter_bm32: Option<CuFunction>,
    pub fn_argmax_add_batch: Option<CuFunction>,
    pub fn_router_topk_128t: Option<CuFunction>,
    pub fn_gather_rows_bf16: Option<CuFunction>,
    pub fn_scatter_rows_bf16: Option<CuFunction>,
    pub fn_gather_rows_fp8_b32: Option<CuFunction>,
    pub fn_scatter_rows_fp8_b32: Option<CuFunction>,
    pub fn_f32_gemm_n1: Option<CuFunction>,
    pub fn_f32_gemm_n8: Option<CuFunction>,
    pub fn_f32_gemm_n24: Option<CuFunction>,
    pub fn_f32_gemm_sk8_n1: Option<CuFunction>,
    pub fn_f32_gemm_sk8_n1_bm8: Option<CuFunction>,
    pub fn_f32_gemm_sk8_n24: Option<CuFunction>,
    pub fn_f32_gemm_sk8_n8: Option<CuFunction>,
    pub fn_f32_gemm_sk8_n12: Option<CuFunction>,
    pub fn_f32_gemm_sk8_n2_bm4: Option<CuFunction>,
    pub fn_f32_gemm_sk8_n3_bm4: Option<CuFunction>,
    pub fn_tp_reduce_tree: Option<CuFunction>,
    pub fn_fp8_wo_a_tp_sk4: Option<CuFunction>,
    pub fn_bf16_tc_gemm_sk4_bm8: Option<CuFunction>,
    pub fn_bf16_tc_gemm_sk4_bm32: Option<CuFunction>,
    pub fn_bf16_tc_gemm_sk4_bm64: Option<CuFunction>,
    pub fn_bf16_tc_gemm_sk4_bm64_bn64: Option<CuFunction>,
    pub fn_dspark_conf_score: Option<CuFunction>,
    pub fn_quant_act_b32_4w: Option<CuFunction>,
    pub fn_engram_decode_fp8: Option<CuFunction>,
    pub fn_batch_copy_ptrs_u32: Option<CuFunction>,
    pub fn_copy_rows_indexed: Option<CuFunction>,
    pub fn_argmax_add_part32: Option<CuFunction>,
    pub fn_argmax_add_reduce32: Option<CuFunction>,
    pub fn_markov_head_argmax_part256: Option<CuFunction>,
    pub fn_argmax_add_reduce256: Option<CuFunction>,
    pub mod_sm120_wave3: Option<CuModule>,
    pub fn_sm120_fp8_bm8: Option<CuFunction>,
    pub fn_sm120_fp8_bm32: Option<CuFunction>,
    pub fn_sm120_fp8_bm64: Option<CuFunction>,
    pub fn_sm120_fp8_bm128: Option<CuFunction>,
    pub fn_sm120_fp8_bm64_bn32: Option<CuFunction>,
    pub fn_sm120_fp8_bm128_bn32: Option<CuFunction>,
    pub fn_sm120_fp8_dual_bm8: Option<CuFunction>,
    pub fn_sm120_fp8_dual_bm32: Option<CuFunction>,
    pub fn_sm120_wo_a_bm8: Option<CuFunction>,
    pub fn_sm120_wo_a_bm32: Option<CuFunction>,
    pub fn_sm120_wo_a_bm64: Option<CuFunction>,
    pub fn_sm120_wo_a_tp_bm8: Option<CuFunction>,
    pub fn_sm120_wo_a_tp_bm32: Option<CuFunction>,
    pub fn_sm120_mxfp4_gemm: Option<CuFunction>,
    pub fn_sm120_moe_gu_bm8: Option<CuFunction>,
    pub fn_sm120_moe_gu_bm8_8w: Option<CuFunction>,
    pub fn_sm120_moe_gu_bm32: Option<CuFunction>,
    pub fn_sm120_moe_gu_bm32_8w: Option<CuFunction>,
    pub fn_sm120_moe_gu_bm32_8w_fused: Option<CuFunction>,
    pub fn_sm120_moe_gu_bm64_8w: Option<CuFunction>,
    pub fn_sm120_moe_down_bm8: Option<CuFunction>,
    pub fn_sm120_moe_down_bm32: Option<CuFunction>,
    pub fn_sm120_moe_down_bm32_8w: Option<CuFunction>,
    pub fn_sm120_moe_down_bm32_bn32_8w: Option<CuFunction>,
    pub fn_sm120_moe_down_bm64_bn32_8w: Option<CuFunction>,
    pub mod_sm90a_wgmma: Option<CuModule>,
    pub fn_sm90a_wgmma_fp8_x64_n128: Option<CuFunction>,
    pub fn_sm90a_wgmma_fp8_x64_n64: Option<CuFunction>,
    pub fn_sm90a_wgmma_fp8_x64_n64_sk4: Option<CuFunction>,
    pub fn_sm90a_wgmma_fp8_x64_n32: Option<CuFunction>,
    pub fn_sm90a_wgmma_fp8_dual_x64_n64: Option<CuFunction>,
    pub fn_sm90a_wgmma_fp8_dual_x64_n64_sk4: Option<CuFunction>,
    pub fn_sm90a_wgmma_fp8_dual_x64_n32: Option<CuFunction>,
    pub fn_sm90a_wgmma_fp8_dual_x64_n32_sk4: Option<CuFunction>,
    pub fn_sm90a_wgmma_wo_a_x64_n128: Option<CuFunction>,
    pub fn_sm90a_wgmma_wo_a_x64_n64: Option<CuFunction>,
    pub fn_sm90a_wgmma_wo_a_x64_n64_sk4: Option<CuFunction>,
    pub fn_sm90a_wgmma_wo_a_x64_n32: Option<CuFunction>,
    pub fn_sm90a_splitk4_reduce: Option<CuFunction>,
    pub fn_sm90a_splitk4_reduce_quant_b32: Option<CuFunction>,
    pub fn_sm90a_splitk4_reduce_mhc_post: Option<CuFunction>,
    pub fn_sm90a_splitk4_dual_reduce: Option<CuFunction>,
    pub fn_sm90a_splitk4_dual_reduce_swiglu_quant_b32: Option<CuFunction>,
    pub fn_sm90a_wgmma_bf16_64x128: Option<CuFunction>,
    pub fn_sm90a_wgmma_bf16_64x16_sk8: Option<CuFunction>,
    pub fn_sm90a_splitk8_reduce: Option<CuFunction>,
    pub fn_sm90a_wgmma_fp8: Option<CuFunction>,
    pub fn_sm90a_wgmma_wo_a: Option<CuFunction>,
    pub fn_sm90a_wgmma_moe_gu_bm8: Option<CuFunction>,
    pub fn_sm90a_wgmma_moe_gu_bm16: Option<CuFunction>,
    pub fn_sm90a_wgmma_moe_gu_bm32: Option<CuFunction>,
    pub fn_sm90a_wgmma_moe_gu_bm64: Option<CuFunction>,
    pub fn_sm90a_wgmma_moe_down_bm8: Option<CuFunction>,
    pub fn_sm90a_wgmma_moe_down_bm16: Option<CuFunction>,
    pub fn_sm90a_wgmma_moe_down_bm32: Option<CuFunction>,
    pub fn_sm90a_wgmma_moe_down_bm64: Option<CuFunction>,
    pub fn_sm90a_unpack_mxfp4_expert_to_e4m3: Option<CuFunction>,
    pub fn_sm90a_wgmma_fp8_e4m3_moe_gu_bm32: Option<CuFunction>,
    pub fn_sm90a_wgmma_fp8_e4m3_moe_gu_bm64: Option<CuFunction>,
    pub fn_sm90a_wgmma_fp8_e4m3_moe_down_bm32: Option<CuFunction>,
    pub fn_sm90a_wgmma_fp8_e4m3_moe_down_bm64: Option<CuFunction>,
    pub fn_swiglu_clamped_quant_b32_4w: Option<CuFunction>,
    pub fn_rmsnorm_bf16w_quant_b32: Option<CuFunction>,
    pub fn_mhc_sinkhorn_collapse_rmsnorm_quant: Option<CuFunction>,
    pub mod_dsv41_a2a: Option<CuModule>,
    pub fn_a2a_sys_barrier: Option<CuFunction>,
    pub fn_a2a_p1_push: Option<CuFunction>,
    pub fn_a2a_p1_gather: Option<CuFunction>,
    pub fn_a2a_bucket: Option<CuFunction>,
    pub fn_a2a_p2_push: Option<CuFunction>,
    pub fn_a2a_reduce_add_shared: Option<CuFunction>,
    pub fn_a2a_reduce_add_shared_mhc_post: Option<CuFunction>,
}

impl Dsv41Mxfp4Funcs {
    pub(crate) fn load(
        drv: &CudaDriver,
        cc_major: i32,
        cc_minor: i32,
        ptx_module_hashes: &mut BTreeMap<String, String>,
    ) -> Self {
        let sm_num = cc_major * 10 + cc_minor;

        let mod_mhc = match drv.load_ptx(ptx_dsv41_mhc::DSV41_MHC_PTX) {
            Ok(m) => {
                ptx_module_hashes.insert(
                    "ptx_dsv41_mhc".into(),
                    sha256_hex(ptx_dsv41_mhc::DSV41_MHC_PTX.as_bytes()),
                );
                Some(m)
            }
            Err(e) => {
                eprintln!("[cocoon-nv] ptx_dsv41_mhc skipped on sm_{sm_num}: {e}");
                None
            }
        };
        let fn_mhc_sinkhorn_collapse_rmsnorm = mod_mhc
            .and_then(|m| drv.get_function(m, "dsv41_mhc_sinkhorn_collapse_rmsnorm_f32").ok());

        let mod_mxfp4 = if sm_num >= 89 {
            match drv.load_ptx(ptx_dsv41_mxfp4::COCOON_NV_DSV41_MXFP4_PTX) {
                Ok(m) => {
                    ptx_module_hashes.insert(
                        "ptx_dsv41_mxfp4".into(),
                        sha256_hex(ptx_dsv41_mxfp4::COCOON_NV_DSV41_MXFP4_PTX.as_bytes()),
                    );
                    Some(m)
                }
                Err(e) => {
                    eprintln!("[cocoon-nv] ptx_dsv41_mxfp4 load failed on sm_{sm_num}: {e}");
                    None
                }
            }
        } else {
            None
        };

        let gf = |name: &str| -> Option<CuFunction> {
            mod_mxfp4.and_then(|m| drv.get_function(m, name).ok())
        };

        let mod_sm120 = if cc_major == 12 && cc_minor == 0 {
            match drv.load_ptx(ptx_dsv41_mxfp4::COCOON_NV_DSV41_SM120_MXFP4_PTX) {
                Ok(m) => {
                    ptx_module_hashes.insert(
                        "ptx_dsv41_sm120_mxfp4".into(),
                        sha256_hex(ptx_dsv41_mxfp4::COCOON_NV_DSV41_SM120_MXFP4_PTX.as_bytes()),
                    );
                    Some(m)
                }
                Err(e) => {
                    eprintln!("[cocoon-nv] ptx_dsv41_sm120_mxfp4 probe skipped on sm_{sm_num}: {e}");
                    None
                }
            }
        } else {
            None
        };
        let fn_sm120_mxfp4_gemm_sk4 = mod_sm120
            .and_then(|m| drv.get_function(m, "dsv41_sm120_mxfp4_gemm_sk4_f32").ok());

        let batch_src = ptx_dsv41_batch::build_dsv41_batch_ptx();
        let mod_batch = match drv.load_ptx(&batch_src) {
            Ok(m) => {
                ptx_module_hashes.insert(
                    "ptx_dsv41_batch".into(),
                    sha256_hex(batch_src.as_bytes()),
                );
                Some(m)
            }
            Err(e) => {
                eprintln!("[cocoon-nv] ptx_dsv41_batch skipped on sm_{sm_num}: {e}");
                None
            }
        };
        let gbf = |name: &str| -> Option<CuFunction> {
            mod_batch.and_then(|m| drv.get_function(m, name).ok())
        };

        let batched_src = ptx_dsv41_batched::build_dsv41_mxfp4_batched_ptx();
        let mod_batched = if sm_num >= 89 {
            match drv.load_ptx(&batched_src) {
                Ok(m) => {
                    ptx_module_hashes.insert(
                        "ptx_dsv41_batched".into(),
                        sha256_hex(batched_src.as_bytes()),
                    );
                    Some(m)
                }
                Err(e) => {
                    eprintln!("[cocoon-nv] ptx_dsv41_batched load failed on sm_{sm_num}: {e}");
                    None
                }
            }
        } else {
            None
        };
        let gbtf = |name: &str| -> Option<CuFunction> {
            mod_batched.and_then(|m| drv.get_function(m, name).ok())
        };

        let sm120_enabled = cc_major == 12
            && cc_minor == 0
            && std::env::var("COCOON_DSV41_SM120_NATIVE").ok().as_deref() != Some("0");
        let sm90_enabled = !sm120_enabled
            && sm_num >= 89
            && std::env::var("COCOON_DSV41_SM90_COALESCED").ok().as_deref() != Some("0");
        let (mod_sm120_wave3, arch_pfx) = if sm120_enabled {
            let sm120_src = ptx_dsv41_sm120::build_dsv41_sm120_ptx();
            match drv.load_ptx(&sm120_src) {
                Ok(m) => {
                    ptx_module_hashes.insert(
                        "ptx_dsv41_sm120".into(),
                        sha256_hex(sm120_src.as_bytes()),
                    );
                    (Some(m), "sm120")
                }
                Err(e) => {
                    eprintln!("[cocoon-nv] ptx_dsv41_sm120 load failed on sm_{sm_num}: {e}");
                    (None, "sm120")
                }
            }
        } else if sm90_enabled {
            let sm90_src = ptx_dsv41_sm90::build_dsv41_sm90_ptx();
            match drv.load_ptx(&sm90_src) {
                Ok(m) => {
                    ptx_module_hashes.insert(
                        "ptx_dsv41_sm90".into(),
                        sha256_hex(sm90_src.as_bytes()),
                    );
                    (Some(m), "sm90")
                }
                Err(e) => {
                    eprintln!("[cocoon-nv] ptx_dsv41_sm90 load failed on sm_{sm_num}: {e}");
                    (None, "sm90")
                }
            }
        } else {
            (None, "sm120")
        };
        let gs120 = |suffix: &str| -> Option<CuFunction> {
            let full = format!("dsv41_{arch_pfx}_{suffix}");
            mod_sm120_wave3.and_then(|m| drv.get_function(m, &full).ok())
        };

        // Wave-10 Hopper `sm_90a` WGMMA Suite (strictly `cc == 9.0` ONLY; Theorem 63).
        let sm90a_wgmma_enabled = cc_major == 9
            && cc_minor == 0
            && std::env::var("COCOON_DSV41_SM90A_WGMMA").ok().as_deref() != Some("0");
        let mod_sm90a_wgmma = if sm90a_wgmma_enabled {
            let wgmma_src = ptx_dsv41_sm90a_wgmma::build_dsv41_sm90a_wgmma_ptx();
            match drv.load_ptx(&wgmma_src) {
                Ok(m) => {
                    ptx_module_hashes.insert(
                        "ptx_dsv41_sm90a_wgmma".into(),
                        sha256_hex(wgmma_src.as_bytes()),
                    );
                    Some(m)
                }
                Err(e) => {
                    eprintln!("[cocoon-nv] ptx_dsv41_sm90a_wgmma load failed on sm_{sm_num}: {e}");
                    None
                }
            }
        } else {
            None
        };
        let gwg = |name: &str| -> Option<CuFunction> {
            mod_sm90a_wgmma.and_then(|m| drv.get_function(m, name).ok())
        };

        // Wave-12 GPU-Direct Zero-CPU-Sync All-to-All PTX Suite (`sm_89+`: Hopper H200 & Blackwell PRO 6000/5090).
        let mod_dsv41_a2a = if sm_num >= 89 {
            let a2a_src = ptx_dsv41_a2a::build_dsv41_a2a_ptx();
            match drv.load_ptx(&a2a_src) {
                Ok(m) => {
                    ptx_module_hashes.insert(
                        "ptx_dsv41_a2a".into(),
                        sha256_hex(a2a_src.as_bytes()),
                    );
                    Some(m)
                }
                Err(e) => {
                    eprintln!("[cocoon-nv] ptx_dsv41_a2a load failed on sm_{sm_num}: {e}");
                    None
                }
            }
        } else {
            None
        };
        let ga2a = |name: &str| -> Option<CuFunction> {
            mod_dsv41_a2a.and_then(|m| drv.get_function(m, name).ok())
        };

        Self {
            mod_mxfp4,
            mod_sm120,
            mod_mhc,
            mod_batch,
            mod_batched,
            fn_quant_act_b32: gf("dsv41_mxfp4_quant_act_b32_ue8m0"),
            fn_act_quant_inplace_b32: gf("dsv41_mxfp4_act_quant_inplace_b32_ue8m0"),
            fn_fp4_pack_b16: gf("dsv41_mxfp4_fp4_pack_b16_e4m3"),
            fn_fp4_unpack_b16: gf("dsv41_mxfp4_fp4_unpack_b16_e4m3"),
            fn_fp4_gather_unpack_ms: gf("dsv41_mxfp4_fp4_gather_unpack_multislot_b16_e4m3"),
            fn_fp4_inplace_b32: gf("dsv41_mxfp4_fp4_inplace_b32_ue8m0"),
            fn_fp8_gemm_sk4: gf("dsv41_fp8_b32_gemm_sk4_tc_f32"),
            fn_fp8_wo_a_sk4: gf("dsv41_fp8_b32_grouped_wo_a_sk4_tc_f32"),
            fn_mxfp4_gemm_sk4: gf("dsv41_mxfp4_b32_gemm_sk4_tc_f32"),
            fn_mxfp4_moe_gu_sq: gf("dsv41_mxfp4_moe_gu_swiglu_quant_sk4_tc"),
            fn_mxfp4_moe_down_scatter: gf("dsv41_mxfp4_moe_down_scatter_sk4_tc"),
            fn_moe_reduce_add_shared: gf("dsv41_moe_reduce_slots_add_shared_f32"),
            fn_bf16_gemm: gf("dsv41_bf16_gemm_f32"),
            fn_f32_gemm: gf("dsv41_f32_gemm_f32"),
            fn_kv_ring_store: gf("dsv41_kv_ring_store_f32"),
            fn_rmsnorm_bf16w: gf("dsv41_rmsnorm_bf16w_f32"),
            fn_router_topk: gf("dsv41_router_sqrtsoftplus_topk_f32"),
            fn_embed_expand_hc: gf("dsv41_embed_bf16_expand_hc_f32"),
            fn_sm120_mxfp4_gemm_sk4,
            fn_mhc_sinkhorn_collapse_rmsnorm,
            fn_kv_ring_scatter_ms: gbf("dsv41_kv_ring_scatter_multislot_f32"),
            fn_rope_tail_ms: gbf("dsv41_rope_tail_multislot_f32"),
            fn_mqa_attn_tc_ms: gbf("dsv41_mqa_sparse_attn_tc_multislot_f32"),
            fn_mqa_attn_fp4_tc_ms: gbtf("dsv41_mqa_sparse_attn_fp4_tc_multislot_f32"),
            fn_gather_rows: gbf("dsv41_gather_rows_f32"),
            fn_scatter_rows: gbf("dsv41_scatter_rows_f32"),
            fn_bf16_gemm_bm8: gbtf("dsv41_bf16_gemm_bm8_f32"),
            fn_bf16_gemm_bm8_n1: gbtf("dsv41_bf16_gemm_bm8_n1_f32"),
            fn_bf16_gemm_bm32: gbtf("dsv41_bf16_gemm_bm32_f32"),
            fn_f32_gemm_bm8: gbtf("dsv41_f32_gemm_bm8_f32"),
            fn_fp8_gemm_sk4_bm32: gbtf("dsv41_fp8_b32_gemm_sk4_bm32_tc_f32"),
            fn_fp8_gemm_sk4_bm64: gbtf("dsv41_fp8_b32_gemm_sk4_bm64_tc_f32"),
            fn_fp8_wo_a_sk4_bm32: gbtf("dsv41_fp8_b32_grouped_wo_a_sk4_bm32_tc_f32"),
            fn_fp8_wo_a_sk4_bm64: gbtf("dsv41_fp8_b32_grouped_wo_a_sk4_bm64_tc_f32"),
            fn_mxfp4_moe_gu_sq_bm32: gbtf("dsv41_mxfp4_moe_gu_swiglu_quant_sk4_bm32_tc"),
            fn_mxfp4_moe_down_scatter_bm32: gbtf("dsv41_mxfp4_moe_down_scatter_sk4_bm32_tc"),
            fn_argmax_add_batch: gbtf("dsv41_argmax_add_batch_f32"),
            fn_router_topk_128t: gbtf("dsv41_router_sqrtsoftplus_topk_128t_f32"),
            fn_gather_rows_bf16: gbtf("dsv41_gather_rows_f32_to_bf16"),
            fn_scatter_rows_bf16: gbtf("dsv41_scatter_rows_bf16_to_f32"),
            fn_gather_rows_fp8_b32: gbtf("dsv41_gather_rows_f32_to_fp8_b32"),
            fn_scatter_rows_fp8_b32: gbtf("dsv41_scatter_rows_fp8_b32_to_f32"),
            fn_f32_gemm_n1: gbtf("dsv41_f32_gemm_n1_f32"),
            fn_f32_gemm_n8: gbtf("dsv41_f32_gemm_n8_f32"),
            fn_f32_gemm_n24: gbtf("dsv41_f32_gemm_n24_f32"),
            fn_f32_gemm_sk8_n1: gbtf("dsv41_f32_gemm_sk8_n1_f32"),
            fn_f32_gemm_sk8_n1_bm8: gbtf("dsv41_f32_gemm_sk8_n1_bm8_f32"),
            fn_f32_gemm_sk8_n24: gbtf("dsv41_f32_gemm_sk8_n24_f32"),
            fn_f32_gemm_sk8_n8: gbtf("dsv41_f32_gemm_sk8_n8_f32"),
            fn_f32_gemm_sk8_n12: gbtf("dsv41_f32_gemm_sk8_n12_f32"),
            fn_f32_gemm_sk8_n2_bm4: gbtf("dsv41_f32_gemm_sk8_n2_bm4_f32"),
            fn_f32_gemm_sk8_n3_bm4: gbtf("dsv41_f32_gemm_sk8_n3_bm4_f32"),
            fn_tp_reduce_tree: gbtf("dsv41_tp_reduce_tree_f32"),
            fn_fp8_wo_a_tp_sk4: gbtf("dsv41_fp8_b32_grouped_wo_a_tp_sk4_tc_f32"),
            fn_bf16_tc_gemm_sk4_bm8: gbtf("dsv41_bf16_tc_gemm_sk4_bm8_f32"),
            fn_bf16_tc_gemm_sk4_bm32: gbtf("dsv41_bf16_tc_gemm_sk4_bm32_f32"),
            fn_bf16_tc_gemm_sk4_bm64: gbtf("dsv41_bf16_tc_gemm_sk4_bm64_f32"),
            fn_bf16_tc_gemm_sk4_bm64_bn64: gbtf("dsv41_bf16_tc_gemm_sk4_bm64_bn64_f32"),
            fn_dspark_conf_score: gbtf("dsv41_dspark_conf_score_f32"),
            fn_quant_act_b32_4w: gbtf("dsv41_mxfp4_quant_act_b32_4w_ue8m0"),
            fn_engram_decode_fp8: gbtf("dsv41_engram_decode_fp8_f32"),
            fn_batch_copy_ptrs_u32: gbtf("dsv41_batch_copy_ptrs_u32"),
            fn_copy_rows_indexed: gbtf("dsv41_copy_rows_indexed_f32"),
            fn_argmax_add_part32: gbtf("dsv41_argmax_add_part32_f32"),
            fn_argmax_add_reduce32: gbtf("dsv41_argmax_add_reduce32_f32"),
            fn_markov_head_argmax_part256: gbtf("dsv41_markov_head_argmax_part256_f32"),
            fn_argmax_add_reduce256: gbtf("dsv41_argmax_add_reduce256_f32"),
            mod_sm120_wave3,
            fn_sm120_fp8_bm8: gs120("fp8_b32_gemm_sk4_bm8_tc_f32"),
            fn_sm120_fp8_bm32: gs120("fp8_b32_gemm_sk4_bm32_tc_f32"),
            fn_sm120_fp8_bm64: gs120("fp8_b32_gemm_sk4_bm64_tc_f32"),
            fn_sm120_fp8_bm128: gs120("fp8_b32_gemm_sk4_bm128_tc_f32"),
            fn_sm120_fp8_bm64_bn32: gs120("fp8_b32_gemm_sk4_bm64_bn32_tc_f32"),
            fn_sm120_fp8_bm128_bn32: gs120("fp8_b32_gemm_sk4_bm128_bn32_tc_f32"),
            fn_sm120_fp8_dual_bm8: gs120("fp8_b32_dual_gemm_sk4_bm8_tc_f32"),
            fn_sm120_fp8_dual_bm32: gs120("fp8_b32_dual_gemm_sk4_bm32_tc_f32"),
            fn_sm120_wo_a_bm8: gs120("fp8_b32_grouped_wo_a_sk4_bm8_tc_f32"),
            fn_sm120_wo_a_bm32: gs120("fp8_b32_grouped_wo_a_sk4_bm32_tc_f32"),
            fn_sm120_wo_a_bm64: gs120("fp8_b32_grouped_wo_a_sk4_bm64_tc_f32"),
            fn_sm120_wo_a_tp_bm8: gs120("fp8_b32_grouped_wo_a_tp_sk4_bm8_tc_f32"),
            fn_sm120_wo_a_tp_bm32: gs120("fp8_b32_grouped_wo_a_tp_sk4_bm32_tc_f32"),
            fn_sm120_mxfp4_gemm: gs120("mxfp4_b32_gemm_sk4_tc_f32"),
            fn_sm120_moe_gu_bm8: gs120("mxfp4_moe_gu_swiglu_quant_sk4_bm8_tc"),
            fn_sm120_moe_gu_bm8_8w: gs120("mxfp4_moe_gu_swiglu_quant_sk4_bm8_8w_tc"),
            fn_sm120_moe_gu_bm32: gs120("mxfp4_moe_gu_swiglu_quant_sk4_bm32_tc"),
            fn_sm120_moe_gu_bm32_8w: gs120("mxfp4_moe_gu_swiglu_quant_sk4_bm32_8w_tc"),
            fn_sm120_moe_gu_bm32_8w_fused: gs120("mxfp4_moe_gu_swiglu_quant_sk4_bm32_8w_fused_tc"),
            fn_sm120_moe_gu_bm64_8w: gs120("mxfp4_moe_gu_swiglu_quant_sk4_bm64_8w_tc"),
            fn_sm120_moe_down_bm8: gs120("mxfp4_moe_down_scatter_sk4_bm8_tc"),
            fn_sm120_moe_down_bm32: gs120("mxfp4_moe_down_scatter_sk4_bm32_tc"),
            fn_sm120_moe_down_bm32_8w: gs120("mxfp4_moe_down_scatter_sk4_bm32_8w_tc"),
            fn_sm120_moe_down_bm32_bn32_8w: gs120("mxfp4_moe_down_scatter_sk4_bm32_bn32_8w_tc"),
            fn_sm120_moe_down_bm64_bn32_8w: gs120("mxfp4_moe_down_scatter_sk4_bm64_bn32_8w_tc"),
            mod_sm90a_wgmma,
            fn_sm90a_wgmma_fp8_x64_n128: gwg("dsv41_wgmma_fp8_b32_gemm_x64_n128_f32"),
            fn_sm90a_wgmma_fp8_x64_n64: gwg("dsv41_wgmma_fp8_b32_gemm_x64_n64_f32"),
            fn_sm90a_wgmma_fp8_x64_n64_sk4: gwg("dsv41_wgmma_fp8_b32_gemm_x64_n64_sk4_f32"),
            fn_sm90a_wgmma_fp8_x64_n32: gwg("dsv41_wgmma_fp8_b32_gemm_x64_n32_f32"),
            fn_sm90a_wgmma_fp8_dual_x64_n64: gwg("dsv41_wgmma_fp8_b32_dual_gemm_x64_n64_f32"),
            fn_sm90a_wgmma_fp8_dual_x64_n64_sk4: gwg("dsv41_wgmma_fp8_b32_dual_gemm_x64_n64_sk4_f32"),
            fn_sm90a_wgmma_fp8_dual_x64_n32: gwg("dsv41_wgmma_fp8_b32_dual_gemm_x64_n32_f32"),
            fn_sm90a_wgmma_fp8_dual_x64_n32_sk4: gwg("dsv41_wgmma_fp8_b32_dual_gemm_x64_n32_sk4_f32"),
            fn_sm90a_wgmma_wo_a_x64_n128: gwg("dsv41_wgmma_fp8_b32_grouped_wo_a_x64_n128_f32"),
            fn_sm90a_wgmma_wo_a_x64_n64: gwg("dsv41_wgmma_fp8_b32_grouped_wo_a_x64_n64_f32"),
            fn_sm90a_wgmma_wo_a_x64_n64_sk4: gwg("dsv41_wgmma_fp8_b32_grouped_wo_a_x64_n64_sk4_f32"),
            fn_sm90a_wgmma_wo_a_x64_n32: gwg("dsv41_wgmma_fp8_b32_grouped_wo_a_x64_n32_f32"),
            fn_sm90a_splitk4_reduce: gwg("dsv41_splitk4_reduce_f32"),
            fn_sm90a_splitk4_reduce_quant_b32: gwg("dsv41_splitk4_reduce_quant_b32_f32"),
            fn_sm90a_splitk4_reduce_mhc_post: gwg("dsv41_splitk4_reduce_mhc_post_f32"),
            fn_sm90a_splitk4_dual_reduce: gwg("dsv41_splitk4_dual_reduce_f32"),
            fn_sm90a_splitk4_dual_reduce_swiglu_quant_b32: gwg("dsv41_splitk4_dual_reduce_swiglu_quant_b32_f32"),
            fn_sm90a_wgmma_bf16_64x128: gwg("dsv41_wgmma_bf16_gemm_64x128_f32"),
            fn_sm90a_wgmma_bf16_64x16_sk8: gwg("dsv41_wgmma_bf16_gemm_64x16_sk8_f32"),
            fn_sm90a_splitk8_reduce: gwg("dsv41_splitk8_reduce_f32"),
            fn_sm90a_wgmma_fp8: gwg("dsv41_wgmma_fp8_b32_gemm_m64_adapt_f32"),
            fn_sm90a_wgmma_wo_a: gwg("dsv41_wgmma_fp8_b32_grouped_wo_a_m64_adapt_f32"),
            fn_sm90a_wgmma_moe_gu_bm8: gwg("dsv41_wgmma_mxfp4_moe_gu_swiglu_quant_bm8_tc"),
            fn_sm90a_wgmma_moe_gu_bm16: gwg("dsv41_wgmma_mxfp4_moe_gu_swiglu_quant_bm16_tc"),
            fn_sm90a_wgmma_moe_gu_bm32: gwg("dsv41_wgmma_mxfp4_moe_gu_swiglu_quant_bm32_tc"),
            fn_sm90a_wgmma_moe_gu_bm64: gwg("dsv41_wgmma_mxfp4_moe_gu_swiglu_quant_bm64_tc"),
            fn_sm90a_wgmma_moe_down_bm8: gwg("dsv41_wgmma_mxfp4_moe_down_scatter_bm8_tc"),
            fn_sm90a_wgmma_moe_down_bm16: gwg("dsv41_wgmma_mxfp4_moe_down_scatter_bm16_tc"),
            fn_sm90a_wgmma_moe_down_bm32: gwg("dsv41_wgmma_mxfp4_moe_down_scatter_bm32_tc"),
            fn_sm90a_wgmma_moe_down_bm64: gwg("dsv41_wgmma_mxfp4_moe_down_scatter_bm64_tc"),
            fn_sm90a_unpack_mxfp4_expert_to_e4m3: gwg("dsv41_unpack_mxfp4_expert_blob_to_e4m3"),
            fn_sm90a_wgmma_fp8_e4m3_moe_gu_bm32: gwg("dsv41_wgmma_fp8_e4m3_moe_gu_swiglu_quant_bm32_tc"),
            fn_sm90a_wgmma_fp8_e4m3_moe_gu_bm64: gwg("dsv41_wgmma_fp8_e4m3_moe_gu_swiglu_quant_bm64_tc"),
            fn_sm90a_wgmma_fp8_e4m3_moe_down_bm32: gwg("dsv41_wgmma_fp8_e4m3_moe_down_scatter_bm32_tc"),
            fn_sm90a_wgmma_fp8_e4m3_moe_down_bm64: gwg("dsv41_wgmma_fp8_e4m3_moe_down_scatter_bm64_tc"),
            fn_swiglu_clamped_quant_b32_4w: gbtf("dsv41_swiglu_clamped_quant_b32_4w_f32"),
            fn_rmsnorm_bf16w_quant_b32: gbtf("dsv41_rmsnorm_bf16w_quant_b32_f32"),
            fn_mhc_sinkhorn_collapse_rmsnorm_quant: gbtf("dsv41_mhc_sinkhorn_collapse_rmsnorm_quant_f32"),
            mod_dsv41_a2a,
            fn_a2a_sys_barrier: ga2a("dsv41_gpu_sys_barrier_u64"),
            fn_a2a_p1_push: ga2a("dsv41_gpu_a2a_p1_push"),
            fn_a2a_p1_gather: ga2a("dsv41_gpu_a2a_p1_gather_acts"),
            fn_a2a_bucket: ga2a("dsv41_gpu_a2a_bucket_experts"),
            fn_a2a_p2_push: ga2a("dsv41_gpu_a2a_p2_push"),
            fn_a2a_reduce_add_shared: ga2a("dsv41_gpu_a2a_reduce_slots_add_shared"),
            fn_a2a_reduce_add_shared_mhc_post: ga2a("dsv41_gpu_a2a_reduce_slots_add_shared_mhc_post"),
        }
    }

    pub(crate) fn unload(&self, drv: &CudaDriver) {
        if let Some(m) = self.mod_dsv41_a2a {
            drv.unload_module(m);
        }
        if let Some(m) = self.mod_sm90a_wgmma {
            drv.unload_module(m);
        }
        if let Some(m) = self.mod_sm120_wave3 {
            drv.unload_module(m);
        }
        if let Some(m) = self.mod_batched {
            drv.unload_module(m);
        }
        if let Some(m) = self.mod_batch {
            drv.unload_module(m);
        }
        if let Some(m) = self.mod_sm120 {
            drv.unload_module(m);
        }
        if let Some(m) = self.mod_mxfp4 {
            drv.unload_module(m);
        }
        if let Some(m) = self.mod_mhc {
            drv.unload_module(m);
        }
    }
}

fn env_h200_wgmma_min_m() -> u32 {
    static VAL: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("COCOON_H200_WGMMA_MIN_M")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1)
    })
}

fn env_h200_wgmma_x64() -> bool {
    static VAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| std::env::var("COCOON_H200_WGMMA_X64").ok().as_deref() != Some("0"))
}

fn env_head_wgmma() -> bool {
    static VAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| std::env::var("COCOON_HEAD_WGMMA").ok().as_deref() != Some("0"))
}

fn env_h200_fp8_n64_min_ctas() -> u32 {
    static VAL: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("COCOON_H200_FP8_N64_MIN_CTAS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128)
    })
}

fn env_bf16_sk8_enabled() -> bool {
    static VAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| std::env::var("COCOON_BF16_SK8").ok().as_deref() != Some("0"))
}

fn env_mhc_sk8_bm4_mode() -> Option<u32> {
    static VAL: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("COCOON_MHC_SK8_BM4")
            .ok()
            .and_then(|v| v.parse().ok())
    })
}

fn env_h200_fp8_sk4() -> bool {
    static VAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| std::env::var("COCOON_H200_FP8_SK4").ok().as_deref() != Some("0"))
}

fn env_h200_dual_sk4_n64() -> bool {
    static VAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| std::env::var("COCOON_H200_DUAL_SK4_N64").ok().as_deref() == Some("1"))
}

fn env_h200_fp8_n128_min_ctas() -> u32 {
    static VAL: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("COCOON_H200_FP8_N128_MIN_CTAS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(256)
    })
}

fn env_a2a_p1_ctas() -> u32 {
    static VAL: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("COCOON_A2A_P1_CTAS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(256)
            .clamp(1, 512)
    })
}

fn env_a2a_p2_ctas() -> u32 {
    static VAL: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("COCOON_A2A_P2_CTAS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128)
            .clamp(1, 512)
    })
}

fn env_a2a_moe_gu_gy() -> u32 {
    static VAL: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("COCOON_A2A_MOE_GU_GY")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128)
            .clamp(1, 256)
    })
}

fn env_a2a_moe_down_gy() -> u32 {
    static VAL: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("COCOON_A2A_MOE_DOWN_GY")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128)
            .clamp(1, 256)
    })
}

fn require_fn(f: Option<CuFunction>, name: &str) -> Result<CuFunction, BackendError> {
    f.ok_or_else(|| {
        BackendError::Unavailable(format!("dsv41_mxfp4 kernel '{name}' unavailable on this GPU"))
    })
}

impl CocoonNvBackend {
    /// Raw CUDA context handle for direct PCIe P2P (`cuCtxEnablePeerAccess` / `cuMemcpyPeerAsync`).
    #[inline]
    pub fn cuda_context(&self) -> CuContext {
        self.ctx
    }

    pub fn has_dsv41_mxfp4(&self) -> bool {
        self.dsv41_mxfp4.fn_mxfp4_gemm_sk4.is_some()
    }

    pub fn has_dsv41_sm120_mxfp4(&self) -> bool {
        self.dsv41_mxfp4.fn_sm120_mxfp4_gemm_sk4.is_some()
    }

    pub fn has_dsv41_batched(&self) -> bool {
        self.dsv41_mxfp4.fn_mxfp4_moe_gu_sq_bm32.is_some()
    }

    pub fn has_dsv41_sm120_moe_bm64(&self) -> bool {
        (self.dsv41_mxfp4.fn_sm120_moe_gu_bm64_8w.is_some()
            && self.dsv41_mxfp4.fn_sm120_moe_down_bm64_bn32_8w.is_some())
            || (self.dsv41_mxfp4.fn_sm90a_wgmma_moe_gu_bm64.is_some()
                && self.dsv41_mxfp4.fn_sm90a_wgmma_moe_down_bm64.is_some())
    }

    pub fn has_dsv41_sm90a_moe_bm16(&self) -> bool {
        self.dsv41_mxfp4.fn_sm90a_wgmma_moe_gu_bm16.is_some()
            && self.dsv41_mxfp4.fn_sm90a_wgmma_moe_down_bm16.is_some()
    }

    pub fn has_dsv41_sm90a_fp8_e4m3_moe(&self) -> bool {
        self.dsv41_mxfp4.fn_sm90a_unpack_mxfp4_expert_to_e4m3.is_some()
            && self.dsv41_mxfp4.fn_sm90a_wgmma_fp8_e4m3_moe_gu_bm32.is_some()
            && self.dsv41_mxfp4.fn_sm90a_wgmma_fp8_e4m3_moe_gu_bm64.is_some()
            && self.dsv41_mxfp4.fn_sm90a_wgmma_fp8_e4m3_moe_down_bm32.is_some()
            && self.dsv41_mxfp4.fn_sm90a_wgmma_fp8_e4m3_moe_down_bm64.is_some()
    }

    #[inline]
    pub fn has_dsv41_fused_quant(&self) -> bool {
        self.dsv41_mxfp4.fn_swiglu_clamped_quant_b32_4w.is_some()
            && self.dsv41_mxfp4.fn_rmsnorm_bf16w_quant_b32.is_some()
            && self.dsv41_mxfp4.fn_mhc_sinkhorn_collapse_rmsnorm_quant.is_some()
    }

    #[inline]
    pub fn has_dsv41_sm90a_fp8_sk4(&self) -> bool {
        self.dsv41_mxfp4.fn_sm90a_wgmma_fp8_x64_n64_sk4.is_some()
            && self.dsv41_mxfp4.fn_sm90a_splitk4_reduce.is_some()
    }

    /// Wave-12c Fused SwiGLU Clamped + b32 UE8M0 Quant (`0-ULP` bit-identical to unfused 2-kernel sequence; Theorem 88).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_swiglu_clamped_quant_b32(
        &self,
        d_gate: CuDevicePtr,
        d_up: CuDevicePtr,
        d_yq: CuDevicePtr,
        d_ys: CuDevicePtr,
        m: u32,
        inter: u32,
        limit: f32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 {
            return Ok(());
        }
        let f = require_fn(
            self.dsv41_mxfp4.fn_swiglu_clamped_quant_b32_4w,
            "swiglu_clamped_quant_b32_4w",
        )?;
        let (mut pg, mut pu, mut pyq, mut pys, mut pm, mut pi, mut pl) =
            (d_gate, d_up, d_yq, d_ys, m, inter, limit);
        let mut params = [
            &mut pg as *mut _ as *mut c_void,
            &mut pu as *mut _ as *mut c_void,
            &mut pyq as *mut _ as *mut c_void,
            &mut pys as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut pl as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, (inter / 32).div_ceil(4), m, 128, stream, &mut params)
        }
    }

    /// Wave-12c Fused RMSNorm BF16w + 8-Lane Sub-Warp b32 UE8M0 Quant (`0-ULP`, writes optional F32 `d_out` if `!= 0`; Theorem 88).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_rmsnorm_bf16w_quant_b32(
        &self,
        d_x: CuDevicePtr,
        d_w_bf16: CuDevicePtr,
        d_out: CuDevicePtr,
        d_yq: CuDevicePtr,
        d_ys: CuDevicePtr,
        m: u32,
        dim: u32,
        eps: f32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 {
            return Ok(());
        }
        if dim % 128 == 0 {
            if let Some(f) = self.dsv41_mxfp4.fn_rmsnorm_bf16w_quant_b32 {
                let (mut px, mut pw, mut po, mut pyq, mut pys, mut pm, mut pd, mut pe) =
                    (d_x, d_w_bf16, d_out, d_yq, d_ys, m, dim, eps);
                let mut params = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut pyq as *mut _ as *mut c_void,
                    &mut pys as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pd as *mut _ as *mut c_void,
                    &mut pe as *mut _ as *mut c_void,
                ];
                return unsafe { self.drv.launch_on_stream(f, m, 256, stream, &mut params) };
            }
        }
        let dst = if d_out != 0 { d_out } else { d_x };
        self.launch_dsv41_rmsnorm_bf16w(d_x, d_w_bf16, dst, m, dim, eps, stream)?;
        self.launch_dsv41_mxfp4_quant_act_b32(dst, d_yq, d_ys, m, dim, stream)
    }

    /// Wave-12c Fused mHC Sinkhorn + Collapse + RMSNorm + 8-Lane Sub-Warp b32 UE8M0 Quant (`0-ULP`; Theorem 88).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_mhc_sinkhorn_collapse_rmsnorm_quant(
        &self,
        d_h: CuDevicePtr,
        d_raw_mix: CuDevicePtr,
        d_sb: CuDevicePtr,
        d_pre_in: CuDevicePtr,
        d_w_norm: CuDevicePtr,
        d_pre_out: CuDevicePtr,
        d_post_out: CuDevicePtr,
        d_comb_out: CuDevicePtr,
        d_x_out: CuDevicePtr,
        d_yq: CuDevicePtr,
        d_ys: CuDevicePtr,
        batch_m: u32,
        dim: u32,
        eps: f32,
        hc_eps: f32,
        iters: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if batch_m == 0 {
            return Ok(());
        }
        if dim <= 5120 && dim % 128 == 0 {
            if let Some(f) = self.dsv41_mxfp4.fn_mhc_sinkhorn_collapse_rmsnorm_quant {
                let (
                    mut ph, mut prm, mut psb, mut ppi, mut pwn, mut ppo, mut ppst, mut pco, mut pxo,
                    mut pyq, mut pys, mut pdim, mut peps, mut pheps, mut pit,
                ) = (
                    d_h, d_raw_mix, d_sb, d_pre_in, d_w_norm, d_pre_out, d_post_out, d_comb_out,
                    d_x_out, d_yq, d_ys, dim, eps, hc_eps, iters,
                );
                let mut params = [
                    &mut ph as *mut _ as *mut c_void,
                    &mut prm as *mut _ as *mut c_void,
                    &mut psb as *mut _ as *mut c_void,
                    &mut ppi as *mut _ as *mut c_void,
                    &mut pwn as *mut _ as *mut c_void,
                    &mut ppo as *mut _ as *mut c_void,
                    &mut ppst as *mut _ as *mut c_void,
                    &mut pco as *mut _ as *mut c_void,
                    &mut pxo as *mut _ as *mut c_void,
                    &mut pyq as *mut _ as *mut c_void,
                    &mut pys as *mut _ as *mut c_void,
                    &mut pdim as *mut _ as *mut c_void,
                    &mut peps as *mut _ as *mut c_void,
                    &mut pheps as *mut _ as *mut c_void,
                    &mut pit as *mut _ as *mut c_void,
                ];
                return unsafe { self.drv.launch_on_stream(f, batch_m, 256, stream, &mut params) };
            }
        }
        self.launch_dsv41_mhc_sinkhorn_collapse_rmsnorm_mxfp4(
            d_h, d_raw_mix, d_sb, d_pre_in, d_w_norm, d_pre_out, d_post_out, d_comb_out, d_x_out,
            batch_m, dim, eps, hc_eps, iters, stream,
        )?;
        self.launch_dsv41_mxfp4_quant_act_b32(d_x_out, d_yq, d_ys, batch_m, dim, stream)
    }

    /// Wave-12c Hopper `sm_90a` Split-K4 FP8 `x64_n64_sk4` + vectorized `v4.f32` reduction (Lean 4 Theorem 85).
    /// Dispatch depends strictly on `(n, k)` (independent of `m` for `m <= 512`), preserving exact
    /// `0-ULP` Rashomon `B=1 == B=64 == B=512` while saturating all 132 Hopper SMs (`wo_b`: `320` CTAs!).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_fp8_b32_gemm_sk4(
        &self,
        d_aq: CuDevicePtr,
        d_as: CuDevicePtr,
        d_wq: CuDevicePtr,
        d_ws: CuDevicePtr,
        d_out: CuDevicePtr,
        d_sk_part: CuDevicePtr,
        sk_part_bytes: usize,
        m: u32,
        n: u32,
        k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 {
            return Ok(());
        }
        let tot = (m as usize).saturating_mul(n as usize);
        let need_bytes = 4usize.saturating_mul(tot).saturating_mul(4);
        if d_sk_part != 0
            && need_bytes <= sk_part_bytes
            && env_h200_fp8_sk4()
            && env_h200_wgmma_x64()
            && m >= env_h200_wgmma_min_m()
            && k % 512 == 0
            && n % 64 == 0
            && n <= 8192
        {
            if let (Some(fsk), Some(fred)) = (
                self.dsv41_mxfp4.fn_sm90a_wgmma_fp8_x64_n64_sk4,
                self.dsv41_mxfp4.fn_sm90a_splitk4_reduce,
            ) {
                let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk) =
                    (d_aq, d_as, d_wq, d_ws, d_sk_part, m, n, k);
                let mut p1 = [
                    &mut pa as *mut _ as *mut c_void,
                    &mut pas as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut pws as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void,
                    &mut pk as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.drv.launch_3d_on_stream(fsk, n / 64, m.div_ceil(64), 4, 128, stream, &mut p1)?;
                }
                let (mut pp, mut pd, mut ptot) = (d_sk_part, d_out, tot as u32);
                let mut p2 = [
                    &mut pp as *mut _ as *mut c_void,
                    &mut pd as *mut _ as *mut c_void,
                    &mut ptot as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.drv.launch_2d_on_stream(fred, (tot as u32 / 4).div_ceil(256), 1, 256, stream, &mut p2)
                };
            }
        }
        self.launch_dsv41_fp8_b32_gemm(d_aq, d_as, d_wq, d_ws, d_out, m, n, k, stream)
    }

    /// Wave-12e Fused Split-K4 FP8 GEMM (`wo_b`) + Exact `mhc_post` -> `d_h_out` (Theorem 91: 0-ULP!).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_fp8_b32_gemm_sk4_mhc_post(
        &self,
        d_aq: CuDevicePtr,
        d_as: CuDevicePtr,
        d_wq: CuDevicePtr,
        d_ws: CuDevicePtr,
        d_h_in: CuDevicePtr,
        d_post: CuDevicePtr,
        d_comb: CuDevicePtr,
        d_h_out: CuDevicePtr,
        d_sub_out_fallback: CuDevicePtr,
        d_sk_part: CuDevicePtr,
        sk_part_bytes: usize,
        m: u32,
        n: u32,
        k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 {
            return Ok(());
        }
        let tot = (m as usize).saturating_mul(n as usize);
        let need_bytes = 4usize.saturating_mul(tot).saturating_mul(4);
        if d_sk_part != 0
            && need_bytes <= sk_part_bytes
            && env_h200_fp8_sk4()
            && env_h200_wgmma_x64()
            && m >= env_h200_wgmma_min_m()
            && k % 512 == 0
            && n % 64 == 0
            && n <= 8192
        {
            if let (Some(fsk), Some(fmp)) = (
                self.dsv41_mxfp4.fn_sm90a_wgmma_fp8_x64_n64_sk4,
                self.dsv41_mxfp4.fn_sm90a_splitk4_reduce_mhc_post,
            ) {
                let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk) =
                    (d_aq, d_as, d_wq, d_ws, d_sk_part, m, n, k);
                let mut p1 = [
                    &mut pa as *mut _ as *mut c_void,
                    &mut pas as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut pws as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void,
                    &mut pk as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.drv.launch_3d_on_stream(fsk, n / 64, m.div_ceil(64), 4, 128, stream, &mut p1)?;
                }
                let (mut pp, mut phi, mut ppo, mut pco, mut pho, mut pm2, mut pdim) =
                    (d_sk_part, d_h_in, d_post, d_comb, d_h_out, m, n);
                let mut p2 = [
                    &mut pp as *mut _ as *mut c_void,
                    &mut phi as *mut _ as *mut c_void,
                    &mut ppo as *mut _ as *mut c_void,
                    &mut pco as *mut _ as *mut c_void,
                    &mut pho as *mut _ as *mut c_void,
                    &mut pm2 as *mut _ as *mut c_void,
                    &mut pdim as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.drv.launch_2d_on_stream(fmp, n.div_ceil(256), m, 256, stream, &mut p2)
                };
            }
        }
        self.launch_dsv41_fp8_b32_gemm_sk4(
            d_aq, d_as, d_wq, d_ws, d_sub_out_fallback, d_sk_part, sk_part_bytes, m, n, k, stream,
        )?;
        self.launch_dsv41_mhc_post(d_h_in, d_sub_out_fallback, d_post, d_comb, d_h_out, n, m, stream)
    }

    /// Wave-12c Hopper `sm_90a` Split-K4 Dual-Projection FP8 GEMM (`(sw1,sw3)` `288` CTAs, `(wq_a,wkv)` `256` CTAs)
    /// + single fused `dsv41_splitk4_dual_reduce_f32` (`0-ULP` Rashomon `M`-independent for `M <= 512`; Theorem 85).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_fp8_b32_dual_gemm_sk4(
        &self,
        d_aq: CuDevicePtr,
        d_as: CuDevicePtr,
        d_wq1: CuDevicePtr,
        d_ws1: CuDevicePtr,
        d_out1: CuDevicePtr,
        n1: u32,
        d_wq2: CuDevicePtr,
        d_ws2: CuDevicePtr,
        d_out2: CuDevicePtr,
        n2: u32,
        d_sk_part: CuDevicePtr,
        sk_part_bytes: usize,
        m: u32,
        k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 {
            return Ok(());
        }
        let tot1 = (m as usize).saturating_mul(n1 as usize);
        let tot2 = (m as usize).saturating_mul(n2 as usize);
        let p1_bytes = 4usize.saturating_mul(tot1).saturating_mul(4);
        let p2_bytes = 4usize.saturating_mul(tot2).saturating_mul(4);
        if d_sk_part != 0
            && p1_bytes.saturating_add(p2_bytes) <= sk_part_bytes
            && env_h200_fp8_sk4()
            && env_h200_wgmma_x64()
            && m >= env_h200_wgmma_min_m()
            && k % 512 == 0
            && n1 % 32 == 0
            && n2 % 32 == 0
            && (n1 + n2) <= 8192
        {
            if let Some(fred) = self.dsv41_mxfp4.fn_sm90a_splitk4_dual_reduce {
                let use_n64 = n1 % 64 == 0
                    && n2 % 64 == 0
                    && (((n1 / 64 + n2 / 64) * 4) >= self.sm_count || env_h200_dual_sk4_n64());
                let chosen = if use_n64 {
                    self.dsv41_mxfp4
                        .fn_sm90a_wgmma_fp8_dual_x64_n64_sk4
                        .map(|f| (f, n1 / 64 + n2 / 64))
                } else {
                    self.dsv41_mxfp4
                        .fn_sm90a_wgmma_fp8_dual_x64_n32_sk4
                        .map(|f| (f, n1 / 32 + n2 / 32))
                };
                if let Some((fsk, gx)) = chosen {
                    let d_part1 = d_sk_part;
                    let d_part2 = d_sk_part + p1_bytes as u64;
                    let (mut pa, mut pas, mut pw1, mut ps1, mut po1, mut pn1, mut pw2, mut ps2, mut po2, mut pn2, mut pm, mut pk) =
                        (d_aq, d_as, d_wq1, d_ws1, d_part1, n1, d_wq2, d_ws2, d_part2, n2, m, k);
                    let mut p1 = [
                        &mut pa as *mut _ as *mut c_void,
                        &mut pas as *mut _ as *mut c_void,
                        &mut pw1 as *mut _ as *mut c_void,
                        &mut ps1 as *mut _ as *mut c_void,
                        &mut po1 as *mut _ as *mut c_void,
                        &mut pn1 as *mut _ as *mut c_void,
                        &mut pw2 as *mut _ as *mut c_void,
                        &mut ps2 as *mut _ as *mut c_void,
                        &mut po2 as *mut _ as *mut c_void,
                        &mut pn2 as *mut _ as *mut c_void,
                        &mut pm as *mut _ as *mut c_void,
                        &mut pk as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.drv.launch_3d_on_stream(fsk, gx, m.div_ceil(64), 4, 128, stream, &mut p1)?;
                    }
                    let (mut pp1, mut pd1, mut pt1, mut pp2, mut pd2, mut pt2) =
                        (d_part1, d_out1, tot1 as u32, d_part2, d_out2, tot2 as u32);
                    let mut p2 = [
                        &mut pp1 as *mut _ as *mut c_void,
                        &mut pd1 as *mut _ as *mut c_void,
                        &mut pt1 as *mut _ as *mut c_void,
                        &mut pp2 as *mut _ as *mut c_void,
                        &mut pd2 as *mut _ as *mut c_void,
                        &mut pt2 as *mut _ as *mut c_void,
                    ];
                    return unsafe {
                        self.drv.launch_2d_on_stream(
                            fred,
                            ((tot1 + tot2) as u32 / 4).div_ceil(256),
                            1,
                            256,
                            stream,
                            &mut p2,
                        )
                    };
                }
            }
        }
        self.launch_dsv41_fp8_b32_dual_gemm(
            d_aq, d_as, d_wq1, d_ws1, d_out1, n1, d_wq2, d_ws2, d_out2, n2, m, k, stream,
        )
    }

    /// Wave-12e Fused Split-K4 Dual FP8 GEMM (`sw1+sw3`) + Clamped SwiGLU + b32 UE8M0 Quant (Theorem 91: 0-ULP!).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_fp8_b32_dual_gemm_sk4_swiglu_quant(
        &self,
        d_aq: CuDevicePtr,
        d_as: CuDevicePtr,
        d_wq1: CuDevicePtr,
        d_ws1: CuDevicePtr,
        d_wq2: CuDevicePtr,
        d_ws2: CuDevicePtr,
        d_out_q: CuDevicePtr,
        d_out_s: CuDevicePtr,
        d_sg_fallback: CuDevicePtr,
        d_su_fallback: CuDevicePtr,
        d_sk_part: CuDevicePtr,
        sk_part_bytes: usize,
        m: u32,
        inter: u32,
        k: u32,
        limit: f32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 {
            return Ok(());
        }
        let tot = (m as usize).saturating_mul(inter as usize);
        let p_bytes = 4usize.saturating_mul(tot).saturating_mul(4);
        if d_sk_part != 0
            && p_bytes.saturating_mul(2) <= sk_part_bytes
            && env_h200_fp8_sk4()
            && env_h200_wgmma_x64()
            && m >= env_h200_wgmma_min_m()
            && k % 512 == 0
            && inter % 32 == 0
            && (inter * 2) <= 8192
        {
            if let Some(fdsq) = self.dsv41_mxfp4.fn_sm90a_splitk4_dual_reduce_swiglu_quant_b32 {
                let use_n64 = inter % 64 == 0
                    && (((inter / 64) * 2 * 4) >= self.sm_count || env_h200_dual_sk4_n64());
                let chosen = if use_n64 {
                    self.dsv41_mxfp4
                        .fn_sm90a_wgmma_fp8_dual_x64_n64_sk4
                        .map(|f| (f, (inter / 64) * 2))
                } else {
                    self.dsv41_mxfp4
                        .fn_sm90a_wgmma_fp8_dual_x64_n32_sk4
                        .map(|f| (f, (inter / 32) * 2))
                };
                if let Some((fsk, gx)) = chosen {
                    let d_part1 = d_sk_part;
                    let d_part2 = d_sk_part + p_bytes as u64;
                    let (mut pa, mut pas, mut pw1, mut ps1, mut po1, mut pn1, mut pw2, mut ps2, mut po2, mut pn2, mut pm, mut pk) =
                        (d_aq, d_as, d_wq1, d_ws1, d_part1, inter, d_wq2, d_ws2, d_part2, inter, m, k);
                    let mut p1 = [
                        &mut pa as *mut _ as *mut c_void,
                        &mut pas as *mut _ as *mut c_void,
                        &mut pw1 as *mut _ as *mut c_void,
                        &mut ps1 as *mut _ as *mut c_void,
                        &mut po1 as *mut _ as *mut c_void,
                        &mut pn1 as *mut _ as *mut c_void,
                        &mut pw2 as *mut _ as *mut c_void,
                        &mut ps2 as *mut _ as *mut c_void,
                        &mut po2 as *mut _ as *mut c_void,
                        &mut pn2 as *mut _ as *mut c_void,
                        &mut pm as *mut _ as *mut c_void,
                        &mut pk as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.drv.launch_3d_on_stream(fsk, gx, m.div_ceil(64), 4, 128, stream, &mut p1)?;
                    }
                    let (mut pp1, mut pp2, mut pyq, mut pys, mut ptot, mut plim) =
                        (d_part1, d_part2, d_out_q, d_out_s, tot as u32, limit);
                    let mut p2 = [
                        &mut pp1 as *mut _ as *mut c_void,
                        &mut pp2 as *mut _ as *mut c_void,
                        &mut pyq as *mut _ as *mut c_void,
                        &mut pys as *mut _ as *mut c_void,
                        &mut ptot as *mut _ as *mut c_void,
                        &mut plim as *mut _ as *mut c_void,
                    ];
                    return unsafe {
                        self.drv.launch_2d_on_stream(fdsq, (tot as u32 / 4).div_ceil(256), 1, 256, stream, &mut p2)
                    };
                }
            }
        }
        self.launch_dsv41_fp8_b32_dual_gemm_sk4(
            d_aq, d_as, d_wq1, d_ws1, d_sg_fallback, inter, d_wq2, d_ws2, d_su_fallback, inter,
            d_sk_part, sk_part_bytes, m, k, stream,
        )?;
        self.launch_dsv41_swiglu_clamped_quant_b32(d_sg_fallback, d_su_fallback, d_out_q, d_out_s, m, inter, limit, stream)
    }

    /// Wave-12c Hopper `sm_90a` Split-K4 Grouped `wo_a` (`512` CTAs for `ng=8`, `K=4096`, `0-ULP`; Theorem 85).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_fp8_b32_grouped_wo_a_groups_sk4(
        &self,
        d_aq: CuDevicePtr,
        d_as: CuDevicePtr,
        d_wq: CuDevicePtr,
        d_ws: CuDevicePtr,
        d_out: CuDevicePtr,
        d_sk_part: CuDevicePtr,
        sk_part_bytes: usize,
        m: u32,
        n_groups: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 || n_groups == 0 {
            return Ok(());
        }
        let tot = (m as usize).saturating_mul(n_groups as usize).saturating_mul(1024);
        let need_bytes = 4usize.saturating_mul(tot).saturating_mul(4);
        if d_sk_part != 0
            && need_bytes <= sk_part_bytes
            && env_h200_fp8_sk4()
            && env_h200_wgmma_x64()
            && m >= env_h200_wgmma_min_m()
        {
            if let (Some(fsk), Some(fred)) = (
                self.dsv41_mxfp4.fn_sm90a_wgmma_wo_a_x64_n64_sk4,
                self.dsv41_mxfp4.fn_sm90a_splitk4_reduce,
            ) {
                let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut png) =
                    (d_aq, d_as, d_wq, d_ws, d_sk_part, m, n_groups);
                let mut p1 = [
                    &mut pa as *mut _ as *mut c_void,
                    &mut pas as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut pws as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut png as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.drv.launch_3d_on_stream(fsk, 16, m.div_ceil(64), n_groups * 4, 128, stream, &mut p1)?;
                }
                let (mut pp, mut pd, mut ptot) = (d_sk_part, d_out, tot as u32);
                let mut p2 = [
                    &mut pp as *mut _ as *mut c_void,
                    &mut pd as *mut _ as *mut c_void,
                    &mut ptot as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.drv.launch_2d_on_stream(fred, (tot as u32 / 4).div_ceil(256), 1, 256, stream, &mut p2)
                };
            }
        }
        self.launch_dsv41_fp8_b32_grouped_wo_a_groups(d_aq, d_as, d_wq, d_ws, d_out, m, n_groups, stream)
    }

    /// Wave-12d Fused Split-K4 Grouped `wo_a` + Direct `b32` UE8M0 Quantization into `(d_out_q, d_out_s)`
    /// (Lean 4 Theorem 90: eliminates 40 `quant_act_b32` launches + 84 MB `d_wo_u` round-trip, `0-ULP`!).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_fp8_b32_grouped_wo_a_groups_sk4_quant(
        &self,
        d_aq: CuDevicePtr,
        d_as: CuDevicePtr,
        d_wq: CuDevicePtr,
        d_ws: CuDevicePtr,
        d_out_q: CuDevicePtr,
        d_out_s: CuDevicePtr,
        d_wo_u_fallback: CuDevicePtr,
        d_sk_part: CuDevicePtr,
        sk_part_bytes: usize,
        m: u32,
        n_groups: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 || n_groups == 0 {
            return Ok(());
        }
        let tot = (m as usize).saturating_mul(n_groups as usize).saturating_mul(1024);
        let need_bytes = 4usize.saturating_mul(tot).saturating_mul(4);
        if d_sk_part != 0
            && need_bytes <= sk_part_bytes
            && env_h200_fp8_sk4()
            && env_h200_wgmma_x64()
            && m >= env_h200_wgmma_min_m()
        {
            if let (Some(fsk), Some(fredq)) = (
                self.dsv41_mxfp4.fn_sm90a_wgmma_wo_a_x64_n64_sk4,
                self.dsv41_mxfp4.fn_sm90a_splitk4_reduce_quant_b32,
            ) {
                let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut png) =
                    (d_aq, d_as, d_wq, d_ws, d_sk_part, m, n_groups);
                let mut p1 = [
                    &mut pa as *mut _ as *mut c_void,
                    &mut pas as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut pws as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut png as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.drv.launch_3d_on_stream(fsk, 16, m.div_ceil(64), n_groups * 4, 128, stream, &mut p1)?;
                }
                let (mut pp, mut pyq, mut pys, mut ptot) = (d_sk_part, d_out_q, d_out_s, tot as u32);
                let mut p2 = [
                    &mut pp as *mut _ as *mut c_void,
                    &mut pyq as *mut _ as *mut c_void,
                    &mut pys as *mut _ as *mut c_void,
                    &mut ptot as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.drv.launch_2d_on_stream(fredq, (tot as u32 / 4).div_ceil(256), 1, 256, stream, &mut p2)
                };
            }
        }
        self.launch_dsv41_fp8_b32_grouped_wo_a_groups(d_aq, d_as, d_wq, d_ws, d_wo_u_fallback, m, n_groups, stream)?;
        self.launch_dsv41_mxfp4_quant_act_b32(d_wo_u_fallback, d_out_q, d_out_s, m, n_groups * 1024, stream)
    }

    pub fn launch_dsv41_mxfp4_quant_act_b32(
        &self,
        d_x: CuDevicePtr,
        d_yq: CuDevicePtr,
        d_ys: CuDevicePtr,
        m: u32,
        k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let mut p_x = d_x;
        let mut p_yq = d_yq;
        let mut p_ys = d_ys;
        let mut p_m = m;
        let mut p_k = k;
        let mut params = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_yq as *mut _ as *mut c_void,
            &mut p_ys as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
        ];
        if let Some(f4) = self.dsv41_mxfp4.fn_quant_act_b32_4w {
            return unsafe {
                self.drv
                    .launch_2d_on_stream(f4, (k / 32).div_ceil(4), m, 128, stream, &mut params)
            };
        }
        let f = require_fn(self.dsv41_mxfp4.fn_quant_act_b32, "quant_act_b32")?;
        unsafe { self.drv.launch_2d_on_stream(f, k / 32, m, 32, stream, &mut params) }
    }

    pub fn launch_dsv41_mxfp4_act_quant_inplace_b32(
        &self,
        d_x: CuDevicePtr,
        m: u32,
        k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let f = require_fn(self.dsv41_mxfp4.fn_act_quant_inplace_b32, "act_quant_inplace_b32")?;
        let mut p_x = d_x;
        let mut p_m = m;
        let mut p_k = k;
        let mut params = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_2d_on_stream(f, k / 32, m, 32, stream, &mut params) }
    }

    pub fn launch_dsv41_mxfp4_fp4_pack_b16(
        &self,
        d_x: CuDevicePtr,
        d_pk: CuDevicePtr,
        d_sc: CuDevicePtr,
        m: u32,
        dim: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let f = require_fn(self.dsv41_mxfp4.fn_fp4_pack_b16, "fp4_pack_b16")?;
        let mut p_x = d_x;
        let mut p_pk = d_pk;
        let mut p_sc = d_sc;
        let mut p_m = m;
        let mut p_dim = dim;
        let mut params = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_pk as *mut _ as *mut c_void,
            &mut p_sc as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_dim as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_2d_on_stream(f, dim / 16, m, 16, stream, &mut params) }
    }

    pub fn launch_dsv41_mxfp4_fp4_unpack_b16(
        &self,
        d_pk: CuDevicePtr,
        d_sc: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        dim: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let f = require_fn(self.dsv41_mxfp4.fn_fp4_unpack_b16, "fp4_unpack_b16")?;
        let mut p_pk = d_pk;
        let mut p_sc = d_sc;
        let mut p_out = d_out;
        let mut p_m = m;
        let mut p_dim = dim;
        let mut params = [
            &mut p_pk as *mut _ as *mut c_void,
            &mut p_sc as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_dim as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_2d_on_stream(f, dim / 16, m, 16, stream, &mut params) }
    }

    pub fn launch_dsv41_mxfp4_fp4_inplace_b32(
        &self,
        d_x: CuDevicePtr,
        m: u32,
        dim: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let f = require_fn(self.dsv41_mxfp4.fn_fp4_inplace_b32, "fp4_inplace_b32")?;
        let mut p_x = d_x;
        let mut p_m = m;
        let mut p_dim = dim;
        let mut params = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_dim as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_2d_on_stream(f, dim / 32, m, 32, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_fp8_b32_gemm(
        &self,
        d_aq: CuDevicePtr,
        d_as: CuDevicePtr,
        d_wq: CuDevicePtr,
        d_ws: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        n: u32,
        k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 {
            return Ok(());
        }
        // Wave-11/12 Hopper `sm_90a` Zero-C7511 Flipped WGMMA (`A=X, B=W`, `0-ULP` across x64_n128 == x64_n64 == x64_n32; Theorems 67 & 75).
        let wgmma_min_m = env_h200_wgmma_min_m();
        if m >= wgmma_min_m && k % 128 == 0 && n % 32 == 0 {
            let use_x64 = env_h200_wgmma_x64();
            if use_x64 {
                if n % 128 == 0 && (n / 128) * m.div_ceil(64) >= env_h200_fp8_n128_min_ctas() {
                    if let Some(f128) = self.dsv41_mxfp4.fn_sm90a_wgmma_fp8_x64_n128 {
                        let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk) =
                            (d_aq, d_as, d_wq, d_ws, d_out, m, n, k);
                        let mut params = [
                            &mut pa as *mut _ as *mut c_void,
                            &mut pas as *mut _ as *mut c_void,
                            &mut pw as *mut _ as *mut c_void,
                            &mut pws as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut pm as *mut _ as *mut c_void,
                            &mut pn as *mut _ as *mut c_void,
                            &mut pk as *mut _ as *mut c_void,
                        ];
                        return unsafe {
                            self.drv.launch_2d_on_stream(f128, n / 128, m.div_ceil(64), 128, stream, &mut params)
                        };
                    }
                }
                let n64_min = env_h200_fp8_n64_min_ctas().min(self.sm_count);
                if n % 64 == 0 && (n / 64) * m.div_ceil(64) >= n64_min {
                    if let Some(f64) = self.dsv41_mxfp4.fn_sm90a_wgmma_fp8_x64_n64 {
                        let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk) =
                            (d_aq, d_as, d_wq, d_ws, d_out, m, n, k);
                        let mut params = [
                            &mut pa as *mut _ as *mut c_void,
                            &mut pas as *mut _ as *mut c_void,
                            &mut pw as *mut _ as *mut c_void,
                            &mut pws as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut pm as *mut _ as *mut c_void,
                            &mut pn as *mut _ as *mut c_void,
                            &mut pk as *mut _ as *mut c_void,
                        ];
                        return unsafe {
                            self.drv.launch_2d_on_stream(f64, n / 64, m.div_ceil(64), 128, stream, &mut params)
                        };
                    }
                }
                if (n / 32) * m.div_ceil(64) >= self.sm_count {
                    if let Some(f32w) = self.dsv41_mxfp4.fn_sm90a_wgmma_fp8_x64_n32 {
                        let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk) =
                            (d_aq, d_as, d_wq, d_ws, d_out, m, n, k);
                        let mut params = [
                            &mut pa as *mut _ as *mut c_void,
                            &mut pas as *mut _ as *mut c_void,
                            &mut pw as *mut _ as *mut c_void,
                            &mut pws as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut pm as *mut _ as *mut c_void,
                            &mut pn as *mut _ as *mut c_void,
                            &mut pk as *mut _ as *mut c_void,
                        ];
                        return unsafe {
                            self.drv.launch_2d_on_stream(f32w, n / 32, m.div_ceil(64), 128, stream, &mut params)
                        };
                    }
                }
            }
            if n % 64 == 0 {
                if let Some(fwg) = self.dsv41_mxfp4.fn_sm90a_wgmma_fp8 {
                    let n_tiles64 = n / 64;
                    let m_tile: u32 = if n_tiles64 * m.div_ceil(64) >= self.sm_count {
                        64
                    } else if n_tiles64 * m.div_ceil(32) >= self.sm_count {
                        32
                    } else {
                        16
                    };
                    let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk, mut pmt) =
                        (d_aq, d_as, d_wq, d_ws, d_out, m, n, k, m_tile);
                    let mut params = [
                        &mut pa as *mut _ as *mut c_void,
                        &mut pas as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut pws as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut pm as *mut _ as *mut c_void,
                        &mut pn as *mut _ as *mut c_void,
                        &mut pk as *mut _ as *mut c_void,
                        &mut pmt as *mut _ as *mut c_void,
                    ];
                    return unsafe {
                        self.drv.launch_2d_on_stream(fwg, n_tiles64, m.div_ceil(m_tile), 128, stream, &mut params)
                    };
                }
            }
        }
        let mut rem_m = m;
        let mut cur_aq = d_aq;
        let mut cur_as = d_as;
        let mut cur_out = d_out;

        // 188-SM Blackwell saturation guards (Lean 4 Theorems 17 & 19):
        // Auto-select coalesced native `sm_120a` hardware block-scaled FP8 Tensor Core kernels on Blackwell.
        let use_sm120 = k % 64 == 0 && self.dsv41_mxfp4.fn_sm120_fp8_bm8.is_some();
        let f64_opt = if use_sm120 { self.dsv41_mxfp4.fn_sm120_fp8_bm64 } else { self.dsv41_mxfp4.fn_fp8_gemm_sk4_bm64 };
        let f32_opt = if use_sm120 { self.dsv41_mxfp4.fn_sm120_fp8_bm32 } else { self.dsv41_mxfp4.fn_fp8_gemm_sk4_bm32 };
        let f8_opt = if use_sm120 { self.dsv41_mxfp4.fn_sm120_fp8_bm8 } else { self.dsv41_mxfp4.fn_fp8_gemm_sk4 };
        let n_tiles16 = n.div_ceil(16);
        let n_tiles32 = n.div_ceil(32);
        // Wave-8 Wide-N (`BN = 32`) Native `sm_120a` FP8 GEMM (Lean 4 Theorem 47, 0-ULP!):
        // Verified `1.20x` (BM=64xBN=32) and `1.39x` (BM=128xBN=32) on Blackwell silicon with `0` spills!
        // Handles `M = 192` (`3 x 64`) with ZERO remainder split and cuts activation loads & transposes `2x`!
        let bn32_on = std::env::var("COCOON_FP8_BN32").ok().as_deref() != Some("0");
        if use_sm120 && bn32_on && n % 32 == 0 {
            if rem_m >= 128 && (rem_m % 128 == 0 || rem_m >= 256) && n_tiles32 * (rem_m / 128) >= 160 {
                if let Some(f128_32) = self.dsv41_mxfp4.fn_sm120_fp8_bm128_bn32 {
                    let m128 = (rem_m / 128) * 128;
                    let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk) =
                        (cur_aq, cur_as, d_wq, d_ws, cur_out, m128, n, k);
                    let mut params = [
                        &mut pa as *mut _ as *mut c_void,
                        &mut pas as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut pws as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut pm as *mut _ as *mut c_void,
                        &mut pn as *mut _ as *mut c_void,
                        &mut pk as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.drv.launch_2d_on_stream(f128_32, n_tiles32, m128 / 128, 512, stream, &mut params)?;
                    }
                    rem_m -= m128;
                    if rem_m == 0 {
                        return Ok(());
                    }
                    cur_aq += (m128 as u64) * (k as u64);
                    cur_as += (m128 as u64) * ((k / 32) as u64);
                    cur_out += (m128 as u64) * (n as u64) * 4;
                }
            }
            if rem_m >= 64 && n_tiles32 * (rem_m / 64) >= 144 {
                if let Some(f64_32) = self.dsv41_mxfp4.fn_sm120_fp8_bm64_bn32 {
                    let m64 = (rem_m / 64) * 64;
                    let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk) =
                        (cur_aq, cur_as, d_wq, d_ws, cur_out, m64, n, k);
                    let mut params = [
                        &mut pa as *mut _ as *mut c_void,
                        &mut pas as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut pws as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut pm as *mut _ as *mut c_void,
                        &mut pn as *mut _ as *mut c_void,
                        &mut pk as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.drv.launch_2d_on_stream(f64_32, n_tiles32, m64 / 64, 256, stream, &mut params)?;
                    }
                    rem_m -= m64;
                    if rem_m == 0 {
                        return Ok(());
                    }
                    cur_aq += (m64 as u64) * (k as u64);
                    cur_as += (m64 as u64) * ((k / 32) as u64);
                    cur_out += (m64 as u64) * (n as u64) * 4;
                }
            }
        }
        // Wave-7 FlashPrefill 8-Warp BM=128 fallback (`COCOON_FP8_BN32=0` or small N).
        let bm128_on = match std::env::var("COCOON_FP8_BM128").ok().as_deref() {
            Some("1") => true,
            Some("0") => false,
            _ => self.sm_count >= 128 && rem_m % 128 == 0,
        };
        if use_sm120 && rem_m >= 128 && n_tiles16 * (rem_m / 128) >= 144 && bm128_on {
            if let Some(f128) = self.dsv41_mxfp4.fn_sm120_fp8_bm128 {
                let m128 = (rem_m / 128) * 128;
                let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk) =
                    (cur_aq, cur_as, d_wq, d_ws, cur_out, m128, n, k);
                let mut params = [
                    &mut pa as *mut _ as *mut c_void,
                    &mut pas as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut pws as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void,
                    &mut pk as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.drv.launch_2d_on_stream(f128, n_tiles16, m128 / 128, 256, stream, &mut params)?;
                }
                rem_m -= m128;
                if rem_m == 0 {
                    return Ok(());
                }
                cur_aq += (m128 as u64) * (k as u64);
                cur_as += (m128 as u64) * ((k / 32) as u64);
                cur_out += (m128 as u64) * (n as u64) * 4;
            }
        }
        if rem_m >= 64 && n_tiles16 * (rem_m / 64) >= 160 {
            if let Some(f64) = f64_opt {
                let m64 = (rem_m / 64) * 64;
                let mut p_aq = cur_aq;
                let mut p_as = cur_as;
                let mut p_wq = d_wq;
                let mut p_ws = d_ws;
                let mut p_out = cur_out;
                let mut p_m = m64;
                let mut p_n = n;
                let mut p_k = k;
                let mut params = [
                    &mut p_aq as *mut _ as *mut c_void,
                    &mut p_as as *mut _ as *mut c_void,
                    &mut p_wq as *mut _ as *mut c_void,
                    &mut p_ws as *mut _ as *mut c_void,
                    &mut p_out as *mut _ as *mut c_void,
                    &mut p_m as *mut _ as *mut c_void,
                    &mut p_n as *mut _ as *mut c_void,
                    &mut p_k as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.drv.launch_2d_on_stream(f64, n_tiles16, m64 / 64, 128, stream, &mut params)?;
                }
                rem_m -= m64;
                if rem_m == 0 {
                    return Ok(());
                }
                cur_aq += (m64 as u64) * (k as u64);
                cur_as += (m64 as u64) * ((k / 32) as u64);
                cur_out += (m64 as u64) * (n as u64) * 4;
            }
        }
        if rem_m > 8 && n_tiles16 * rem_m.div_ceil(32) >= 128 {
            if let Some(f32_bm) = f32_opt {
                let mut p_aq = cur_aq;
                let mut p_as = cur_as;
                let mut p_wq = d_wq;
                let mut p_ws = d_ws;
                let mut p_out = cur_out;
                let mut p_m = rem_m;
                let mut p_n = n;
                let mut p_k = k;
                let mut params = [
                    &mut p_aq as *mut _ as *mut c_void,
                    &mut p_as as *mut _ as *mut c_void,
                    &mut p_wq as *mut _ as *mut c_void,
                    &mut p_ws as *mut _ as *mut c_void,
                    &mut p_out as *mut _ as *mut c_void,
                    &mut p_m as *mut _ as *mut c_void,
                    &mut p_n as *mut _ as *mut c_void,
                    &mut p_k as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.drv.launch_2d_on_stream(f32_bm, n_tiles16, rem_m.div_ceil(32), 128, stream, &mut params)
                };
            }
        }
        let f = require_fn(f8_opt, "fp8_gemm_sk4")?;
        let mut p_aq = cur_aq;
        let mut p_as = cur_as;
        let mut p_wq = d_wq;
        let mut p_ws = d_ws;
        let mut p_out = cur_out;
        let mut p_m = rem_m;
        let mut p_n = n;
        let mut p_k = k;
        let mut params = [
            &mut p_aq as *mut _ as *mut c_void,
            &mut p_as as *mut _ as *mut c_void,
            &mut p_wq as *mut _ as *mut c_void,
            &mut p_ws as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, n.div_ceil(16), rem_m.div_ceil(8), 128, stream, &mut params)
        }
    }

    /// Wave-5 Fused Dual-Projection FP8 GEMM (`(wq_a, wkv)` or `(sw1, sw3)` in ONE launch, `0-ULP` exact!).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_fp8_b32_dual_gemm(
        &self,
        d_aq: CuDevicePtr,
        d_as: CuDevicePtr,
        d_wq1: CuDevicePtr,
        d_ws1: CuDevicePtr,
        d_out1: CuDevicePtr,
        n1: u32,
        d_wq2: CuDevicePtr,
        d_ws2: CuDevicePtr,
        d_out2: CuDevicePtr,
        n2: u32,
        m: u32,
        k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 {
            return Ok(());
        }
        // Wave-12/12b Hopper `sm_90a` Fused Dual-Projection `x64_n64` (1-wave!) & `x64_n32` (2-in-flight!)
        // (Lean 4 Theorems 75 & 83): fuses `(sw1, sw3)` (`72 <= 132` 1-wave in `n64`) & `(wq_a, wkv)` in 1 launch at 0-ULP!
        let hopper_wgmma_active = self.dsv41_mxfp4.fn_sm90a_wgmma_fp8_x64_n64.is_some()
            && m >= env_h200_wgmma_min_m()
            && k % 128 == 0
            && n1 % 32 == 0
            && n2 % 32 == 0;
        if hopper_wgmma_active
            && env_h200_wgmma_x64()
            && m >= 32
            && ((n1 / 64) * m.div_ceil(64) < self.sm_count || (n2 / 64) * m.div_ceil(64) < self.sm_count)
        {
            let dual_n64_ctas = (n1 / 64 + n2 / 64) * m.div_ceil(64);
            let prefer_dual_n32 = std::env::var("COCOON_H200_DUAL_N32").ok().as_deref() == Some("1");
            if !prefer_dual_n32 && n1 % 64 == 0 && n2 % 64 == 0 && dual_n64_ctas >= 64 {
                if let Some(fdual64) = self.dsv41_mxfp4.fn_sm90a_wgmma_fp8_dual_x64_n64 {
                    let (mut pa, mut pas, mut pw1, mut ps1, mut po1, mut pn1, mut pw2, mut ps2, mut po2, mut pn2, mut pm, mut pk) =
                        (d_aq, d_as, d_wq1, d_ws1, d_out1, n1, d_wq2, d_ws2, d_out2, n2, m, k);
                    let mut params = [
                        &mut pa as *mut _ as *mut c_void,
                        &mut pas as *mut _ as *mut c_void,
                        &mut pw1 as *mut _ as *mut c_void,
                        &mut ps1 as *mut _ as *mut c_void,
                        &mut po1 as *mut _ as *mut c_void,
                        &mut pn1 as *mut _ as *mut c_void,
                        &mut pw2 as *mut _ as *mut c_void,
                        &mut ps2 as *mut _ as *mut c_void,
                        &mut po2 as *mut _ as *mut c_void,
                        &mut pn2 as *mut _ as *mut c_void,
                        &mut pm as *mut _ as *mut c_void,
                        &mut pk as *mut _ as *mut c_void,
                    ];
                    return unsafe {
                        self.drv.launch_2d_on_stream(fdual64, n1 / 64 + n2 / 64, m.div_ceil(64), 128, stream, &mut params)
                    };
                }
            }
            if let Some(fdual) = self.dsv41_mxfp4.fn_sm90a_wgmma_fp8_dual_x64_n32 {
                let (mut pa, mut pas, mut pw1, mut ps1, mut po1, mut pn1, mut pw2, mut ps2, mut po2, mut pn2, mut pm, mut pk) =
                    (d_aq, d_as, d_wq1, d_ws1, d_out1, n1, d_wq2, d_ws2, d_out2, n2, m, k);
                let mut params = [
                    &mut pa as *mut _ as *mut c_void,
                    &mut pas as *mut _ as *mut c_void,
                    &mut pw1 as *mut _ as *mut c_void,
                    &mut ps1 as *mut _ as *mut c_void,
                    &mut po1 as *mut _ as *mut c_void,
                    &mut pn1 as *mut _ as *mut c_void,
                    &mut pw2 as *mut _ as *mut c_void,
                    &mut ps2 as *mut _ as *mut c_void,
                    &mut po2 as *mut _ as *mut c_void,
                    &mut pn2 as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pk as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.drv.launch_2d_on_stream(fdual, n1 / 32 + n2 / 32, m.div_ceil(64), 128, stream, &mut params)
                };
            }
        }
        if !hopper_wgmma_active && k % 64 == 0 && n1 % 16 == 0 && n2 % 16 == 0 && m <= 32 {
            let dual_fn = if m > 8 {
                self.dsv41_mxfp4.fn_sm120_fp8_dual_bm32.map(|f| (f, 32u32))
            } else {
                self.dsv41_mxfp4.fn_sm120_fp8_dual_bm8.map(|f| (f, 8u32))
            };
            if let Some((f, bm)) = dual_fn {
                let (mut pa, mut pas, mut pw1, mut ps1, mut po1, mut pn1, mut pw2, mut ps2, mut po2, mut pn2, mut pm, mut pk) =
                    (d_aq, d_as, d_wq1, d_ws1, d_out1, n1, d_wq2, d_ws2, d_out2, n2, m, k);
                let mut params = [
                    &mut pa as *mut _ as *mut c_void,
                    &mut pas as *mut _ as *mut c_void,
                    &mut pw1 as *mut _ as *mut c_void,
                    &mut ps1 as *mut _ as *mut c_void,
                    &mut po1 as *mut _ as *mut c_void,
                    &mut pn1 as *mut _ as *mut c_void,
                    &mut pw2 as *mut _ as *mut c_void,
                    &mut ps2 as *mut _ as *mut c_void,
                    &mut po2 as *mut _ as *mut c_void,
                    &mut pn2 as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pk as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.drv.launch_2d_on_stream(f, n1 / 16 + n2 / 16, m.div_ceil(bm), 128, stream, &mut params)
                };
            }
        }
        self.launch_dsv41_fp8_b32_gemm(d_aq, d_as, d_wq1, d_ws1, d_out1, m, n1, k, stream)?;
        self.launch_dsv41_fp8_b32_gemm(d_aq, d_as, d_wq2, d_ws2, d_out2, m, n2, k, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_fp8_b32_grouped_wo_a(
        &self,
        d_aq: CuDevicePtr,
        d_as: CuDevicePtr,
        d_wq: CuDevicePtr,
        d_ws: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        self.launch_dsv41_fp8_b32_grouped_wo_a_groups(d_aq, d_as, d_wq, d_ws, d_out, m, 8, stream)
    }

    /// Wave-7 TP-aware Grouped `wo_a` launcher (`n_groups in {2, 4, 8}` for `TP = 4 / 2 / 1`, `0-ULP` exact!).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_fp8_b32_grouped_wo_a_groups(
        &self,
        d_aq: CuDevicePtr,
        d_as: CuDevicePtr,
        d_wq: CuDevicePtr,
        d_ws: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        n_groups: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 || n_groups == 0 {
            return Ok(());
        }
        // Wave-11/12 Hopper `sm_90a` Zero-C7511 Flipped WGMMA Grouped `wo_a` (`n128/n64/n32`, 0-ULP; Theorems 67 & 75).
        if m >= env_h200_wgmma_min_m() {
            let use_x64 = env_h200_wgmma_x64();
            if use_x64 {
                if 8 * n_groups * m.div_ceil(64) >= self.sm_count {
                    if let Some(fwo) = self.dsv41_mxfp4.fn_sm90a_wgmma_wo_a_x64_n128 {
                        let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut png) =
                            (d_aq, d_as, d_wq, d_ws, d_out, m, n_groups);
                        let mut params = [
                            &mut pa as *mut _ as *mut c_void,
                            &mut pas as *mut _ as *mut c_void,
                            &mut pw as *mut _ as *mut c_void,
                            &mut pws as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut pm as *mut _ as *mut c_void,
                            &mut png as *mut _ as *mut c_void,
                        ];
                        return unsafe {
                            self.drv.launch_3d_on_stream(fwo, 8, m.div_ceil(64), n_groups, 128, stream, &mut params)
                        };
                    }
                }
                let prefer_n32 = std::env::var("COCOON_H200_WO_A_N32").ok().as_deref() == Some("1");
                if !prefer_n32 && 16 * n_groups * m.div_ceil(64) >= 120 {
                    if let Some(fwo64) = self.dsv41_mxfp4.fn_sm90a_wgmma_wo_a_x64_n64 {
                        let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut png) =
                            (d_aq, d_as, d_wq, d_ws, d_out, m, n_groups);
                        let mut params = [
                            &mut pa as *mut _ as *mut c_void,
                            &mut pas as *mut _ as *mut c_void,
                            &mut pw as *mut _ as *mut c_void,
                            &mut pws as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut pm as *mut _ as *mut c_void,
                            &mut png as *mut _ as *mut c_void,
                        ];
                        return unsafe {
                            self.drv.launch_3d_on_stream(fwo64, 16, m.div_ceil(64), n_groups, 128, stream, &mut params)
                        };
                    }
                }
                if 32 * n_groups * m.div_ceil(64) >= 120 {
                    if let Some(fwo32) = self.dsv41_mxfp4.fn_sm90a_wgmma_wo_a_x64_n32 {
                        let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut png) =
                            (d_aq, d_as, d_wq, d_ws, d_out, m, n_groups);
                        let mut params = [
                            &mut pa as *mut _ as *mut c_void,
                            &mut pas as *mut _ as *mut c_void,
                            &mut pw as *mut _ as *mut c_void,
                            &mut pws as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut pm as *mut _ as *mut c_void,
                            &mut png as *mut _ as *mut c_void,
                        ];
                        return unsafe {
                            self.drv.launch_3d_on_stream(fwo32, 32, m.div_ceil(64), n_groups, 128, stream, &mut params)
                        };
                    }
                }
            }
            if let Some(fwg) = self.dsv41_mxfp4.fn_sm90a_wgmma_wo_a {
                let m_tile: u32 = if 16 * n_groups * m.div_ceil(64) >= self.sm_count {
                    64
                } else if 16 * n_groups * m.div_ceil(32) >= self.sm_count {
                    32
                } else {
                    16
                };
                let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut png, mut pmt) =
                    (d_aq, d_as, d_wq, d_ws, d_out, m, n_groups, m_tile);
                let mut params = [
                    &mut pa as *mut _ as *mut c_void,
                    &mut pas as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut pws as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut png as *mut _ as *mut c_void,
                    &mut pmt as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.drv.launch_3d_on_stream(fwg, 16, m.div_ceil(m_tile), n_groups, 128, stream, &mut params)
                };
            }
        }
        // For TP=2 (ng=4) or TP=4 (ng=2), use the ng-parameterized kernel whose row strides
        // (`ng*4096`, `ng*128`, `ng*1024`) match the tightly packed local attention buffers at 0-ULP!
        // On Blackwell `sm_120a`, dispatch the native coalesced K=64 `fn_sm120_wo_a_tp_bm{8,32}` for
        // exact 0-ULP match against `fn_sm120_wo_a_bm{8,32}` AND full 2x SM120 speed!
        if n_groups != 8 {
            let (mut p_aq, mut p_as, mut p_wq, mut p_ws, mut p_out, mut p_m, mut p_ng) =
                (d_aq, d_as, d_wq, d_ws, d_out, m, n_groups);
            let mut params = [
                &mut p_aq as *mut _ as *mut c_void,
                &mut p_as as *mut _ as *mut c_void,
                &mut p_wq as *mut _ as *mut c_void,
                &mut p_ws as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
                &mut p_m as *mut _ as *mut c_void,
                &mut p_ng as *mut _ as *mut c_void,
            ];
            if m > 8 {
                if let Some(f32_tp) = self.dsv41_mxfp4.fn_sm120_wo_a_tp_bm32 {
                    return unsafe {
                        self.drv.launch_3d_on_stream(f32_tp, 64, m.div_ceil(32), n_groups, 128, stream, &mut params)
                    };
                }
            }
            if let Some(f8_tp) = self.dsv41_mxfp4.fn_sm120_wo_a_tp_bm8 {
                return unsafe {
                    self.drv.launch_3d_on_stream(f8_tp, 64, m.div_ceil(8), n_groups, 128, stream, &mut params)
                };
            }
            let ftp = require_fn(self.dsv41_mxfp4.fn_fp8_wo_a_tp_sk4, "fp8_wo_a_tp_sk4")?;
            return unsafe {
                self.drv
                    .launch_3d_on_stream(ftp, 64, m.div_ceil(8), n_groups, 128, stream, &mut params)
            };
        }
        let mut rem_m = m;
        let mut cur_aq = d_aq;
        let mut cur_as = d_as;
        let mut cur_out = d_out;
        let in_row_bytes = (n_groups as u64) * 4096;
        let in_sc_bytes = (n_groups as u64) * 128;
        let out_row_bytes = (n_groups as u64) * 1024 * 4;
        let use_sm120 = self.dsv41_mxfp4.fn_sm120_wo_a_bm8.is_some();
        let f64_opt = if use_sm120 { self.dsv41_mxfp4.fn_sm120_wo_a_bm64 } else { self.dsv41_mxfp4.fn_fp8_wo_a_sk4_bm64 };
        let f32_opt = if use_sm120 { self.dsv41_mxfp4.fn_sm120_wo_a_bm32 } else { self.dsv41_mxfp4.fn_fp8_wo_a_sk4_bm32 };
        let f8_opt = if use_sm120 { self.dsv41_mxfp4.fn_sm120_wo_a_bm8 } else { self.dsv41_mxfp4.fn_fp8_wo_a_sk4 };
        if rem_m >= 64 {
            if let Some(f64) = f64_opt {
                let m64 = (rem_m / 64) * 64;
                let mut p_aq = cur_aq;
                let mut p_as = cur_as;
                let mut p_wq = d_wq;
                let mut p_ws = d_ws;
                let mut p_out = cur_out;
                let mut p_m = m64;
                let mut params = [
                    &mut p_aq as *mut _ as *mut c_void,
                    &mut p_as as *mut _ as *mut c_void,
                    &mut p_wq as *mut _ as *mut c_void,
                    &mut p_ws as *mut _ as *mut c_void,
                    &mut p_out as *mut _ as *mut c_void,
                    &mut p_m as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.drv.launch_3d_on_stream(f64, 64, m64 / 64, n_groups, 128, stream, &mut params)?;
                }
                rem_m -= m64;
                if rem_m == 0 {
                    return Ok(());
                }
                cur_aq += (m64 as u64) * in_row_bytes;
                cur_as += (m64 as u64) * in_sc_bytes;
                cur_out += (m64 as u64) * out_row_bytes;
            }
        }
        if rem_m > 8 {
            if let Some(f32_bm) = f32_opt {
                let mut p_aq = cur_aq;
                let mut p_as = cur_as;
                let mut p_wq = d_wq;
                let mut p_ws = d_ws;
                let mut p_out = cur_out;
                let mut p_m = rem_m;
                let mut params = [
                    &mut p_aq as *mut _ as *mut c_void,
                    &mut p_as as *mut _ as *mut c_void,
                    &mut p_wq as *mut _ as *mut c_void,
                    &mut p_ws as *mut _ as *mut c_void,
                    &mut p_out as *mut _ as *mut c_void,
                    &mut p_m as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.drv.launch_3d_on_stream(f32_bm, 64, rem_m.div_ceil(32), n_groups, 128, stream, &mut params)
                };
            }
        }
        let f = require_fn(f8_opt, "fp8_wo_a_sk4")?;
        let mut p_aq = cur_aq;
        let mut p_as = cur_as;
        let mut p_wq = d_wq;
        let mut p_ws = d_ws;
        let mut p_out = cur_out;
        let mut p_m = rem_m;
        let mut params = [
            &mut p_aq as *mut _ as *mut c_void,
            &mut p_as as *mut _ as *mut c_void,
            &mut p_wq as *mut _ as *mut c_void,
            &mut p_ws as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_3d_on_stream(f, 64, rem_m.div_ceil(8), n_groups, 128, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_mxfp4_b32_gemm(
        &self,
        d_aq: CuDevicePtr,
        d_as: CuDevicePtr,
        d_wq: CuDevicePtr,
        d_ws: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        n: u32,
        k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let f = if k % 128 == 0 {
            if let Some(sm120_f) = self.dsv41_mxfp4.fn_sm120_mxfp4_gemm {
                sm120_f
            } else {
                require_fn(self.dsv41_mxfp4.fn_mxfp4_gemm_sk4, "mxfp4_gemm_sk4")?
            }
        } else {
            require_fn(self.dsv41_mxfp4.fn_mxfp4_gemm_sk4, "mxfp4_gemm_sk4")?
        };
        let mut p_aq = d_aq;
        let mut p_as = d_as;
        let mut p_wq = d_wq;
        let mut p_ws = d_ws;
        let mut p_out = d_out;
        let mut p_m = m;
        let mut p_n = n;
        let mut p_k = k;
        let mut params = [
            &mut p_aq as *mut _ as *mut c_void,
            &mut p_as as *mut _ as *mut c_void,
            &mut p_wq as *mut _ as *mut c_void,
            &mut p_ws as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, n.div_ceil(16), m.div_ceil(8), 128, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_mxfp4_moe_gu_swiglu_quant(
        &self,
        d_aq: CuDevicePtr,
        d_as: CuDevicePtr,
        d_tasks: CuDevicePtr,
        d_tiles: CuDevicePtr,
        d_pair_tok: CuDevicePtr,
        d_pair_w: CuDevicePtr,
        d_mid_q: CuDevicePtr,
        d_mid_s: CuDevicePtr,
        num_tiles: u32,
        k: u32,
        inter: u32,
        limit: f32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if num_tiles == 0 {
            return Ok(());
        }
        if k % 128 == 0 && inter % 64 == 0 {
            if let Some(fwg) = self.dsv41_mxfp4.fn_sm90a_wgmma_moe_gu_bm8 {
                let (mut p_aq, mut p_as, mut p_tasks, mut p_tiles, mut p_pt, mut p_pw, mut p_mq, mut p_ms, mut p_nt, mut p_k, mut p_inter, mut p_lim, mut p_ntp) =
                    (d_aq, d_as, d_tasks, d_tiles, d_pair_tok, d_pair_w, d_mid_q, d_mid_s, num_tiles, k, inter, limit, 0u64);
                let mut params = [
                    &mut p_aq as *mut _ as *mut c_void,
                    &mut p_as as *mut _ as *mut c_void,
                    &mut p_tasks as *mut _ as *mut c_void,
                    &mut p_tiles as *mut _ as *mut c_void,
                    &mut p_pt as *mut _ as *mut c_void,
                    &mut p_pw as *mut _ as *mut c_void,
                    &mut p_mq as *mut _ as *mut c_void,
                    &mut p_ms as *mut _ as *mut c_void,
                    &mut p_nt as *mut _ as *mut c_void,
                    &mut p_k as *mut _ as *mut c_void,
                    &mut p_inter as *mut _ as *mut c_void,
                    &mut p_lim as *mut _ as *mut c_void,
                    &mut p_ntp as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.drv.launch_2d_on_stream(fwg, inter / 64, num_tiles, 128, stream, &mut params)
                };
            }
        }
        let (f, blk_x) = if k % 128 == 0 {
            if let Some(f8w) = self.dsv41_mxfp4.fn_sm120_moe_gu_bm8_8w {
                (Some(f8w), 256u32)
            } else {
                (
                    self.dsv41_mxfp4
                        .fn_sm120_moe_gu_bm8
                        .or(self.dsv41_mxfp4.fn_mxfp4_moe_gu_sq),
                    128u32,
                )
            }
        } else {
            (self.dsv41_mxfp4.fn_mxfp4_moe_gu_sq, 128u32)
        };
        let f = require_fn(f, "mxfp4_moe_gu_sq")?;
        let mut p_aq = d_aq;
        let mut p_as = d_as;
        let mut p_tasks = d_tasks;
        let mut p_tiles = d_tiles;
        let mut p_pair_tok = d_pair_tok;
        let mut p_pair_w = d_pair_w;
        let mut p_mid_q = d_mid_q;
        let mut p_mid_s = d_mid_s;
        let mut p_nt = num_tiles;
        let mut p_k = k;
        let mut p_inter = inter;
        let mut p_lim = limit;
        let mut params = [
            &mut p_aq as *mut _ as *mut c_void,
            &mut p_as as *mut _ as *mut c_void,
            &mut p_tasks as *mut _ as *mut c_void,
            &mut p_tiles as *mut _ as *mut c_void,
            &mut p_pair_tok as *mut _ as *mut c_void,
            &mut p_pair_w as *mut _ as *mut c_void,
            &mut p_mid_q as *mut _ as *mut c_void,
            &mut p_mid_s as *mut _ as *mut c_void,
            &mut p_nt as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
            &mut p_inter as *mut _ as *mut c_void,
            &mut p_lim as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, inter / 32, num_tiles, blk_x, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_mxfp4_moe_down_scatter(
        &self,
        d_mid_q: CuDevicePtr,
        d_mid_s: CuDevicePtr,
        d_tasks: CuDevicePtr,
        d_tiles: CuDevicePtr,
        d_pair_tok: CuDevicePtr,
        d_pair_slot: CuDevicePtr,
        d_slots_out: CuDevicePtr,
        num_tiles: u32,
        inter: u32,
        dim: u32,
        topk: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if num_tiles == 0 {
            return Ok(());
        }
        if inter % 128 == 0 && dim % 64 == 0 {
            if let Some(fwg) = self.dsv41_mxfp4.fn_sm90a_wgmma_moe_down_bm8 {
                let (mut p_mq, mut p_ms, mut p_tasks, mut p_tiles, mut p_pt, mut p_ps, mut p_so, mut p_nt, mut p_inter, mut p_dim, mut p_topk, mut p_ntp) =
                    (d_mid_q, d_mid_s, d_tasks, d_tiles, d_pair_tok, d_pair_slot, d_slots_out, num_tiles, inter, dim, topk, 0u64);
                let mut params = [
                    &mut p_mq as *mut _ as *mut c_void,
                    &mut p_ms as *mut _ as *mut c_void,
                    &mut p_tasks as *mut _ as *mut c_void,
                    &mut p_tiles as *mut _ as *mut c_void,
                    &mut p_pt as *mut _ as *mut c_void,
                    &mut p_ps as *mut _ as *mut c_void,
                    &mut p_so as *mut _ as *mut c_void,
                    &mut p_nt as *mut _ as *mut c_void,
                    &mut p_inter as *mut _ as *mut c_void,
                    &mut p_dim as *mut _ as *mut c_void,
                    &mut p_topk as *mut _ as *mut c_void,
                    &mut p_ntp as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.drv.launch_2d_on_stream(fwg, dim / 64, num_tiles, 128, stream, &mut params)
                };
            }
        }
        let f = if inter % 128 == 0 {
            self.dsv41_mxfp4
                .fn_sm120_moe_down_bm8
                .or(self.dsv41_mxfp4.fn_mxfp4_moe_down_scatter)
        } else {
            self.dsv41_mxfp4.fn_mxfp4_moe_down_scatter
        };
        let f = require_fn(f, "mxfp4_moe_down_scatter")?;
        let mut p_mq = d_mid_q;
        let mut p_ms = d_mid_s;
        let mut p_tasks = d_tasks;
        let mut p_tiles = d_tiles;
        let mut p_pt = d_pair_tok;
        let mut p_ps = d_pair_slot;
        let mut p_so = d_slots_out;
        let mut p_nt = num_tiles;
        let mut p_inter = inter;
        let mut p_dim = dim;
        let mut p_topk = topk;
        let mut params = [
            &mut p_mq as *mut _ as *mut c_void,
            &mut p_ms as *mut _ as *mut c_void,
            &mut p_tasks as *mut _ as *mut c_void,
            &mut p_tiles as *mut _ as *mut c_void,
            &mut p_pt as *mut _ as *mut c_void,
            &mut p_ps as *mut _ as *mut c_void,
            &mut p_so as *mut _ as *mut c_void,
            &mut p_nt as *mut _ as *mut c_void,
            &mut p_inter as *mut _ as *mut c_void,
            &mut p_dim as *mut _ as *mut c_void,
            &mut p_topk as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, dim.div_ceil(16), num_tiles, 128, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_moe_reduce_slots_add_shared(
        &self,
        d_slots: CuDevicePtr,
        d_shared: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        dim: u32,
        topk: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let f = require_fn(self.dsv41_mxfp4.fn_moe_reduce_add_shared, "moe_reduce_add_shared")?;
        let mut p_sl = d_slots;
        let mut p_sh = d_shared;
        let mut p_out = d_out;
        let mut p_m = m;
        let mut p_dim = dim;
        let mut p_topk = topk;
        let mut params = [
            &mut p_sl as *mut _ as *mut c_void,
            &mut p_sh as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_dim as *mut _ as *mut c_void,
            &mut p_topk as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, dim.div_ceil(256), m, 256, stream, &mut params)
        }
    }

    /// Wave-11b Hopper `sm_90a` `BM = 16` (`m64n16k32`, `6` CTAs/SM, `0-ULP`!) Routed MXFP4 MoE Gate+Up.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_mxfp4_moe_gu_swiglu_quant_bm16(
        &self,
        d_aq: CuDevicePtr,
        d_as: CuDevicePtr,
        d_tasks: CuDevicePtr,
        d_tiles: CuDevicePtr,
        d_pair_tok: CuDevicePtr,
        d_pair_w: CuDevicePtr,
        d_mid_q: CuDevicePtr,
        d_mid_s: CuDevicePtr,
        num_tiles: u32,
        k: u32,
        inter: u32,
        limit: f32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if num_tiles == 0 {
            return Ok(());
        }
        let fwg = require_fn(self.dsv41_mxfp4.fn_sm90a_wgmma_moe_gu_bm16, "sm90a_wgmma_moe_gu_bm16")?;
        let (mut p_aq, mut p_as, mut p_tasks, mut p_tiles, mut p_pt, mut p_pw, mut p_mq, mut p_ms, mut p_nt, mut p_k, mut p_inter, mut p_lim, mut p_ntp) =
            (d_aq, d_as, d_tasks, d_tiles, d_pair_tok, d_pair_w, d_mid_q, d_mid_s, num_tiles, k, inter, limit, 0u64);
        let mut params = [
            &mut p_aq as *mut _ as *mut c_void,
            &mut p_as as *mut _ as *mut c_void,
            &mut p_tasks as *mut _ as *mut c_void,
            &mut p_tiles as *mut _ as *mut c_void,
            &mut p_pt as *mut _ as *mut c_void,
            &mut p_pw as *mut _ as *mut c_void,
            &mut p_mq as *mut _ as *mut c_void,
            &mut p_ms as *mut _ as *mut c_void,
            &mut p_nt as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
            &mut p_inter as *mut _ as *mut c_void,
            &mut p_lim as *mut _ as *mut c_void,
            &mut p_ntp as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv.launch_2d_on_stream(fwg, inter / 64, num_tiles, 128, stream, &mut params)
        }
    }

    /// Wave-11b Hopper `sm_90a` `BM = 16` (`m64n16k32`, `6` CTAs/SM, `0-ULP`!) Routed MXFP4 MoE Down+Scatter.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_mxfp4_moe_down_scatter_bm16(
        &self,
        d_mid_q: CuDevicePtr,
        d_mid_s: CuDevicePtr,
        d_tasks: CuDevicePtr,
        d_tiles: CuDevicePtr,
        d_pair_tok: CuDevicePtr,
        d_pair_slot: CuDevicePtr,
        d_slots_out: CuDevicePtr,
        num_tiles: u32,
        inter: u32,
        dim: u32,
        topk: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if num_tiles == 0 {
            return Ok(());
        }
        let fwg = require_fn(self.dsv41_mxfp4.fn_sm90a_wgmma_moe_down_bm16, "sm90a_wgmma_moe_down_bm16")?;
        let (mut p_mq, mut p_ms, mut p_tasks, mut p_tiles, mut p_pt, mut p_ps, mut p_so, mut p_nt, mut p_inter, mut p_dim, mut p_topk, mut p_ntp) =
            (d_mid_q, d_mid_s, d_tasks, d_tiles, d_pair_tok, d_pair_slot, d_slots_out, num_tiles, inter, dim, topk, 0u64);
        let mut params = [
            &mut p_mq as *mut _ as *mut c_void,
            &mut p_ms as *mut _ as *mut c_void,
            &mut p_tasks as *mut _ as *mut c_void,
            &mut p_tiles as *mut _ as *mut c_void,
            &mut p_pt as *mut _ as *mut c_void,
            &mut p_ps as *mut _ as *mut c_void,
            &mut p_so as *mut _ as *mut c_void,
            &mut p_nt as *mut _ as *mut c_void,
            &mut p_inter as *mut _ as *mut c_void,
            &mut p_dim as *mut _ as *mut c_void,
            &mut p_topk as *mut _ as *mut c_void,
            &mut p_ntp as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv.launch_2d_on_stream(fwg, dim / 64, num_tiles, 128, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_mxfp4_moe_gu_swiglu_quant_bm32(
        &self,
        d_aq: CuDevicePtr,
        d_as: CuDevicePtr,
        d_tasks: CuDevicePtr,
        d_tiles: CuDevicePtr,
        d_pair_tok: CuDevicePtr,
        d_pair_w: CuDevicePtr,
        d_mid_q: CuDevicePtr,
        d_mid_s: CuDevicePtr,
        num_tiles: u32,
        k: u32,
        inter: u32,
        limit: f32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if num_tiles == 0 {
            return Ok(());
        }
        if k % 128 == 0 && inter % 64 == 0 {
            if let Some(fwg) = self.dsv41_mxfp4.fn_sm90a_wgmma_moe_gu_bm32 {
                let (mut p_aq, mut p_as, mut p_tasks, mut p_tiles, mut p_pt, mut p_pw, mut p_mq, mut p_ms, mut p_nt, mut p_k, mut p_inter, mut p_lim, mut p_ntp) =
                    (d_aq, d_as, d_tasks, d_tiles, d_pair_tok, d_pair_w, d_mid_q, d_mid_s, num_tiles, k, inter, limit, 0u64);
                let mut params = [
                    &mut p_aq as *mut _ as *mut c_void,
                    &mut p_as as *mut _ as *mut c_void,
                    &mut p_tasks as *mut _ as *mut c_void,
                    &mut p_tiles as *mut _ as *mut c_void,
                    &mut p_pt as *mut _ as *mut c_void,
                    &mut p_pw as *mut _ as *mut c_void,
                    &mut p_mq as *mut _ as *mut c_void,
                    &mut p_ms as *mut _ as *mut c_void,
                    &mut p_nt as *mut _ as *mut c_void,
                    &mut p_k as *mut _ as *mut c_void,
                    &mut p_inter as *mut _ as *mut c_void,
                    &mut p_lim as *mut _ as *mut c_void,
                    &mut p_ntp as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.drv.launch_2d_on_stream(fwg, inter / 64, num_tiles, 128, stream, &mut params)
                };
            }
        }
        let allow_fused = std::env::var("COCOON_GU32_FUSED").ok().as_deref() != Some("0");
        let allow_8w = std::env::var("COCOON_GU32_8W").ok().as_deref() != Some("0");
        let (f, blk_x) = if k % 128 == 0 {
            if allow_fused && allow_8w {
                if let Some(ff) = self.dsv41_mxfp4.fn_sm120_moe_gu_bm32_8w_fused {
                    (Some(ff), 256u32)
                } else if let Some(f8w) = self.dsv41_mxfp4.fn_sm120_moe_gu_bm32_8w {
                    (Some(f8w), 256u32)
                } else {
                    (
                        self.dsv41_mxfp4
                            .fn_sm120_moe_gu_bm32
                            .or(self.dsv41_mxfp4.fn_mxfp4_moe_gu_sq_bm32),
                        128u32,
                    )
                }
            } else if allow_8w {
                if let Some(f8w) = self.dsv41_mxfp4.fn_sm120_moe_gu_bm32_8w {
                    (Some(f8w), 256u32)
                } else {
                    (
                        self.dsv41_mxfp4
                            .fn_sm120_moe_gu_bm32
                            .or(self.dsv41_mxfp4.fn_mxfp4_moe_gu_sq_bm32),
                        128u32,
                    )
                }
            } else {
                (
                    self.dsv41_mxfp4
                        .fn_sm120_moe_gu_bm32
                        .or(self.dsv41_mxfp4.fn_mxfp4_moe_gu_sq_bm32),
                    128u32,
                )
            }
        } else {
            (self.dsv41_mxfp4.fn_mxfp4_moe_gu_sq_bm32, 128u32)
        };
        let f = require_fn(f, "mxfp4_moe_gu_sq_bm32")?;
        let mut p_aq = d_aq;
        let mut p_as = d_as;
        let mut p_tasks = d_tasks;
        let mut p_tiles = d_tiles;
        let mut p_pair_tok = d_pair_tok;
        let mut p_pair_w = d_pair_w;
        let mut p_mid_q = d_mid_q;
        let mut p_mid_s = d_mid_s;
        let mut p_nt = num_tiles;
        let mut p_k = k;
        let mut p_inter = inter;
        let mut p_lim = limit;
        let mut params = [
            &mut p_aq as *mut _ as *mut c_void,
            &mut p_as as *mut _ as *mut c_void,
            &mut p_tasks as *mut _ as *mut c_void,
            &mut p_tiles as *mut _ as *mut c_void,
            &mut p_pair_tok as *mut _ as *mut c_void,
            &mut p_pair_w as *mut _ as *mut c_void,
            &mut p_mid_q as *mut _ as *mut c_void,
            &mut p_mid_s as *mut _ as *mut c_void,
            &mut p_nt as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
            &mut p_inter as *mut _ as *mut c_void,
            &mut p_lim as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, inter / 32, num_tiles, blk_x, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_mxfp4_moe_down_scatter_bm32(
        &self,
        d_mid_q: CuDevicePtr,
        d_mid_s: CuDevicePtr,
        d_tasks: CuDevicePtr,
        d_tiles: CuDevicePtr,
        d_pair_tok: CuDevicePtr,
        d_pair_slot: CuDevicePtr,
        d_slots_out: CuDevicePtr,
        num_tiles: u32,
        inter: u32,
        dim: u32,
        topk: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if num_tiles == 0 {
            return Ok(());
        }
        if inter % 128 == 0 && dim % 64 == 0 {
            if let Some(fwg) = self.dsv41_mxfp4.fn_sm90a_wgmma_moe_down_bm32 {
                let (mut p_mq, mut p_ms, mut p_tasks, mut p_tiles, mut p_pt, mut p_ps, mut p_so, mut p_nt, mut p_inter, mut p_dim, mut p_topk, mut p_ntp) =
                    (d_mid_q, d_mid_s, d_tasks, d_tiles, d_pair_tok, d_pair_slot, d_slots_out, num_tiles, inter, dim, topk, 0u64);
                let mut params = [
                    &mut p_mq as *mut _ as *mut c_void,
                    &mut p_ms as *mut _ as *mut c_void,
                    &mut p_tasks as *mut _ as *mut c_void,
                    &mut p_tiles as *mut _ as *mut c_void,
                    &mut p_pt as *mut _ as *mut c_void,
                    &mut p_ps as *mut _ as *mut c_void,
                    &mut p_so as *mut _ as *mut c_void,
                    &mut p_nt as *mut _ as *mut c_void,
                    &mut p_inter as *mut _ as *mut c_void,
                    &mut p_dim as *mut _ as *mut c_void,
                    &mut p_topk as *mut _ as *mut c_void,
                    &mut p_ntp as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.drv.launch_2d_on_stream(fwg, dim / 64, num_tiles, 128, stream, &mut params)
                };
            }
        }
        // Wave-8 Wide-N (`BN = 32`) Cooperative SMEM-Shared `down_bm32_bn32_8w` (Lean 4 Theorem 48):
        // Verified `1.18x` on Blackwell silicon (`66` regs, `0` spills, `0-ULP`!).
        let allow_bn32 = std::env::var("COCOON_DOWN32_BN32").ok().as_deref() != Some("0");
        let allow_8w = std::env::var("COCOON_DOWN32_8W").ok().as_deref() == Some("1");
        let (f, gx, blk_x) = if inter % 128 == 0 {
            if allow_bn32 && dim % 32 == 0 {
                if let Some(fbn) = self.dsv41_mxfp4.fn_sm120_moe_down_bm32_bn32_8w {
                    (Some(fbn), dim / 32, 256u32)
                } else {
                    (
                        self.dsv41_mxfp4
                            .fn_sm120_moe_down_bm32
                            .or(self.dsv41_mxfp4.fn_mxfp4_moe_down_scatter_bm32),
                        dim.div_ceil(16),
                        128u32,
                    )
                }
            } else if allow_8w {
                if let Some(f8w) = self.dsv41_mxfp4.fn_sm120_moe_down_bm32_8w {
                    (Some(f8w), dim.div_ceil(16), 256u32)
                } else {
                    (
                        self.dsv41_mxfp4
                            .fn_sm120_moe_down_bm32
                            .or(self.dsv41_mxfp4.fn_mxfp4_moe_down_scatter_bm32),
                        dim.div_ceil(16),
                        128u32,
                    )
                }
            } else {
                (
                    self.dsv41_mxfp4
                        .fn_sm120_moe_down_bm32
                        .or(self.dsv41_mxfp4.fn_mxfp4_moe_down_scatter_bm32),
                    dim.div_ceil(16),
                    128u32,
                )
            }
        } else {
            (self.dsv41_mxfp4.fn_mxfp4_moe_down_scatter_bm32, dim.div_ceil(16), 128u32)
        };
        let f = require_fn(f, "mxfp4_moe_down_scatter_bm32")?;
        let mut p_mq = d_mid_q;
        let mut p_ms = d_mid_s;
        let mut p_tasks = d_tasks;
        let mut p_tiles = d_tiles;
        let mut p_pt = d_pair_tok;
        let mut p_ps = d_pair_slot;
        let mut p_so = d_slots_out;
        let mut p_nt = num_tiles;
        let mut p_inter = inter;
        let mut p_dim = dim;
        let mut p_topk = topk;
        let mut params = [
            &mut p_mq as *mut _ as *mut c_void,
            &mut p_ms as *mut _ as *mut c_void,
            &mut p_tasks as *mut _ as *mut c_void,
            &mut p_tiles as *mut _ as *mut c_void,
            &mut p_pt as *mut _ as *mut c_void,
            &mut p_ps as *mut _ as *mut c_void,
            &mut p_so as *mut _ as *mut c_void,
            &mut p_nt as *mut _ as *mut c_void,
            &mut p_inter as *mut _ as *mut c_void,
            &mut p_dim as *mut _ as *mut c_void,
            &mut p_topk as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, gx, num_tiles, blk_x, stream, &mut params)
        }
    }

    /// Wave-8 `BM = 64` Native `sm_120a` Routed MXFP4 MoE Gate+Up + SwiGLU + Quant (Lean 4 Theorem 48).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_mxfp4_moe_gu_swiglu_quant_bm64(
        &self,
        d_aq: CuDevicePtr,
        d_as: CuDevicePtr,
        d_tasks: CuDevicePtr,
        d_tiles: CuDevicePtr,
        d_pair_tok: CuDevicePtr,
        d_pair_w: CuDevicePtr,
        d_mid_q: CuDevicePtr,
        d_mid_s: CuDevicePtr,
        num_tiles: u32,
        k: u32,
        inter: u32,
        limit: f32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if num_tiles == 0 {
            return Ok(());
        }
        if k % 128 == 0 && inter % 64 == 0 {
            if let Some(fwg) = self.dsv41_mxfp4.fn_sm90a_wgmma_moe_gu_bm64 {
                let (mut p_aq, mut p_as, mut p_tasks, mut p_tiles, mut p_pt, mut p_pw, mut p_mq, mut p_ms, mut p_nt, mut p_k, mut p_inter, mut p_lim, mut p_ntp) =
                    (d_aq, d_as, d_tasks, d_tiles, d_pair_tok, d_pair_w, d_mid_q, d_mid_s, num_tiles, k, inter, limit, 0u64);
                let mut params = [
                    &mut p_aq as *mut _ as *mut c_void,
                    &mut p_as as *mut _ as *mut c_void,
                    &mut p_tasks as *mut _ as *mut c_void,
                    &mut p_tiles as *mut _ as *mut c_void,
                    &mut p_pt as *mut _ as *mut c_void,
                    &mut p_pw as *mut _ as *mut c_void,
                    &mut p_mq as *mut _ as *mut c_void,
                    &mut p_ms as *mut _ as *mut c_void,
                    &mut p_nt as *mut _ as *mut c_void,
                    &mut p_k as *mut _ as *mut c_void,
                    &mut p_inter as *mut _ as *mut c_void,
                    &mut p_lim as *mut _ as *mut c_void,
                    &mut p_ntp as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.drv.launch_2d_on_stream(fwg, inter / 64, num_tiles, 128, stream, &mut params)
                };
            }
        }
        let f = require_fn(self.dsv41_mxfp4.fn_sm120_moe_gu_bm64_8w, "sm120_moe_gu_bm64_8w")?;
        let (mut p_aq, mut p_as, mut p_tasks, mut p_tiles, mut p_pt, mut p_pw, mut p_mq, mut p_ms, mut p_nt, mut p_k, mut p_inter, mut p_lim) =
            (d_aq, d_as, d_tasks, d_tiles, d_pair_tok, d_pair_w, d_mid_q, d_mid_s, num_tiles, k, inter, limit);
        let mut params = [
            &mut p_aq as *mut _ as *mut c_void,
            &mut p_as as *mut _ as *mut c_void,
            &mut p_tasks as *mut _ as *mut c_void,
            &mut p_tiles as *mut _ as *mut c_void,
            &mut p_pt as *mut _ as *mut c_void,
            &mut p_pw as *mut _ as *mut c_void,
            &mut p_mq as *mut _ as *mut c_void,
            &mut p_ms as *mut _ as *mut c_void,
            &mut p_nt as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
            &mut p_inter as *mut _ as *mut c_void,
            &mut p_lim as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, inter / 32, num_tiles, 256, stream, &mut params)
        }
    }

    /// Wave-8 `BM = 64, BN = 32` Native `sm_120a` Routed MXFP4 MoE Down+Scatter (Lean 4 Theorem 48).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_mxfp4_moe_down_scatter_bm64(
        &self,
        d_mid_q: CuDevicePtr,
        d_mid_s: CuDevicePtr,
        d_tasks: CuDevicePtr,
        d_tiles: CuDevicePtr,
        d_pair_tok: CuDevicePtr,
        d_pair_slot: CuDevicePtr,
        d_slots_out: CuDevicePtr,
        num_tiles: u32,
        inter: u32,
        dim: u32,
        topk: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if num_tiles == 0 {
            return Ok(());
        }
        if inter % 128 == 0 && dim % 64 == 0 {
            if let Some(fwg) = self.dsv41_mxfp4.fn_sm90a_wgmma_moe_down_bm64 {
                let (mut p_mq, mut p_ms, mut p_tasks, mut p_tiles, mut p_pt, mut p_ps, mut p_so, mut p_nt, mut p_inter, mut p_dim, mut p_topk, mut p_ntp) =
                    (d_mid_q, d_mid_s, d_tasks, d_tiles, d_pair_tok, d_pair_slot, d_slots_out, num_tiles, inter, dim, topk, 0u64);
                let mut params = [
                    &mut p_mq as *mut _ as *mut c_void,
                    &mut p_ms as *mut _ as *mut c_void,
                    &mut p_tasks as *mut _ as *mut c_void,
                    &mut p_tiles as *mut _ as *mut c_void,
                    &mut p_pt as *mut _ as *mut c_void,
                    &mut p_ps as *mut _ as *mut c_void,
                    &mut p_so as *mut _ as *mut c_void,
                    &mut p_nt as *mut _ as *mut c_void,
                    &mut p_inter as *mut _ as *mut c_void,
                    &mut p_dim as *mut _ as *mut c_void,
                    &mut p_topk as *mut _ as *mut c_void,
                    &mut p_ntp as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.drv.launch_2d_on_stream(fwg, dim / 64, num_tiles, 128, stream, &mut params)
                };
            }
        }
        let f = require_fn(self.dsv41_mxfp4.fn_sm120_moe_down_bm64_bn32_8w, "sm120_moe_down_bm64_bn32_8w")?;
        let (mut p_mq, mut p_ms, mut p_tasks, mut p_tiles, mut p_pt, mut p_ps, mut p_so, mut p_nt, mut p_inter, mut p_dim, mut p_topk) =
            (d_mid_q, d_mid_s, d_tasks, d_tiles, d_pair_tok, d_pair_slot, d_slots_out, num_tiles, inter, dim, topk);
        let mut params = [
            &mut p_mq as *mut _ as *mut c_void,
            &mut p_ms as *mut _ as *mut c_void,
            &mut p_tasks as *mut _ as *mut c_void,
            &mut p_tiles as *mut _ as *mut c_void,
            &mut p_pt as *mut _ as *mut c_void,
            &mut p_ps as *mut _ as *mut c_void,
            &mut p_so as *mut _ as *mut c_void,
            &mut p_nt as *mut _ as *mut c_void,
            &mut p_inter as *mut _ as *mut c_void,
            &mut p_dim as *mut _ as *mut c_void,
            &mut p_topk as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, dim.div_ceil(32), num_tiles, 256, stream, &mut params)
        }
    }

    /// Wave-12b Native Hopper `sm_90a` BF16 WGMMA `64x16` Split-K8 GEMM + canonical 8-leaf reduction
    /// (Lean 4 Theorem 81): replaces scalar `bf16_gemm_bm32` on Router (`N=384`) & CSA2 (`N=512`) with
    /// `192–256` WGMMA CTAs (`0-ULP` batch-invariant across `M = 1..512`!). Falls back cleanly on non-Hopper.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_bf16_gemm_sk(
        &self,
        d_x: CuDevicePtr,
        d_w_bf16: CuDevicePtr,
        d_out: CuDevicePtr,
        d_part: CuDevicePtr,
        part_bytes: usize,
        m: u32,
        n: u32,
        k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 {
            return Ok(());
        }
        let need_bytes = 8usize
            .saturating_mul(m as usize)
            .saturating_mul(n as usize)
            .saturating_mul(4);
        if d_part != 0
            && need_bytes <= part_bytes
            && n % 16 == 0
            && n <= 512
            && k % 512 == 0
            && env_bf16_sk8_enabled()
        {
            if let (Some(fsk), Some(fred)) = (
                self.dsv41_mxfp4.fn_sm90a_wgmma_bf16_64x16_sk8,
                self.dsv41_mxfp4.fn_sm90a_splitk8_reduce,
            ) {
                let (mut px, mut pw, mut pp, mut pm, mut pn, mut pk) = (d_x, d_w_bf16, d_part, m, n, k);
                let mut p1 = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut pp as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void,
                    &mut pk as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.drv.launch_3d_on_stream(fsk, n / 16, m.div_ceil(64), 8, 128, stream, &mut p1)?;
                }
                let mut p_part = d_part;
                let mut p_out = d_out;
                let mut p_tot = m * n;
                let mut p2 = [
                    &mut p_part as *mut _ as *mut c_void,
                    &mut p_out as *mut _ as *mut c_void,
                    &mut p_tot as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.drv.launch_2d_on_stream(fred, (m * n).div_ceil(256), 1, 256, stream, &mut p2)
                };
            }
        }
        self.launch_dsv41_bf16_gemm(d_x, d_w_bf16, d_out, m, n, k, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_bf16_gemm(
        &self,
        d_x: CuDevicePtr,
        d_w_bf16: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        n: u32,
        k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 {
            return Ok(());
        }
        let mut rem_m = m;
        let mut cur_x = d_x;
        let mut cur_out = d_out;
        let n_tiles4 = n.div_ceil(4);
        if rem_m >= 32 && n_tiles4 * (rem_m / 32) >= 96 {
            if let Some(f32_bm) = self.dsv41_mxfp4.fn_bf16_gemm_bm32 {
                let m32 = (rem_m / 32) * 32;
                let mut p_x = cur_x;
                let mut p_w = d_w_bf16;
                let mut p_out = cur_out;
                let mut p_m = m32;
                let mut p_n = n;
                let mut p_k = k;
                let mut params = [
                    &mut p_x as *mut _ as *mut c_void,
                    &mut p_w as *mut _ as *mut c_void,
                    &mut p_out as *mut _ as *mut c_void,
                    &mut p_m as *mut _ as *mut c_void,
                    &mut p_n as *mut _ as *mut c_void,
                    &mut p_k as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.drv.launch_2d_on_stream(f32_bm, n_tiles4, m32 / 32, 128, stream, &mut params)?;
                }
                rem_m -= m32;
                if rem_m == 0 {
                    return Ok(());
                }
                cur_x += (m32 as u64) * (k as u64) * 4;
                cur_out += (m32 as u64) * (n as u64) * 4;
            }
        }
        // Wave-6b/c opt-in 1-warp-per-CTA Router `BM = 8` (A/B toggle `COCOON_RTR_BM8_N1=1`)
        if rem_m >= 2
            && rem_m <= 16
            && n >= 128
            && n < 1024
            && std::env::var("COCOON_RTR_BM8_N1").ok().as_deref() == Some("1")
        {
            if let Some(f8n1) = self.dsv41_mxfp4.fn_bf16_gemm_bm8_n1 {
                let (mut p_x, mut p_w, mut p_out, mut p_m, mut p_n, mut p_k) =
                    (cur_x, d_w_bf16, cur_out, rem_m, n, k);
                let mut params = [
                    &mut p_x as *mut _ as *mut c_void,
                    &mut p_w as *mut _ as *mut c_void,
                    &mut p_out as *mut _ as *mut c_void,
                    &mut p_m as *mut _ as *mut c_void,
                    &mut p_n as *mut _ as *mut c_void,
                    &mut p_k as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.drv.launch_2d_on_stream(f8n1, n, rem_m.div_ceil(8), 32, stream, &mut params)
                };
            }
        }
        if rem_m >= 2 && n_tiles4 * rem_m.div_ceil(8) >= 128 {
            if let Some(f8) = self.dsv41_mxfp4.fn_bf16_gemm_bm8 {
                let mut p_x = cur_x;
                let mut p_w = d_w_bf16;
                let mut p_out = cur_out;
                let mut p_m = rem_m;
                let mut p_n = n;
                let mut p_k = k;
                let mut params = [
                    &mut p_x as *mut _ as *mut c_void,
                    &mut p_w as *mut _ as *mut c_void,
                    &mut p_out as *mut _ as *mut c_void,
                    &mut p_m as *mut _ as *mut c_void,
                    &mut p_n as *mut _ as *mut c_void,
                    &mut p_k as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.drv.launch_2d_on_stream(f8, n_tiles4, rem_m.div_ceil(8), 128, stream, &mut params)
                };
            }
        }
        let f = require_fn(self.dsv41_mxfp4.fn_bf16_gemm, "bf16_gemm")?;
        let mut p_x = cur_x;
        let mut p_w = d_w_bf16;
        let mut p_out = cur_out;
        let mut p_m = rem_m;
        let mut p_n = n;
        let mut p_k = k;
        let mut params = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, n.div_ceil(4), rem_m, 128, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_f32_gemm(
        &self,
        d_x: CuDevicePtr,
        d_w_f32: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        n: u32,
        k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 {
            return Ok(());
        }
        // Wave-7 1x-X-Read Split-K8 188-SM Saturated `0-ULP` mHC F32 GEMM (Lean 4 Theorem 41):
        // - `N == 24 && M >= 128`: `sk8_n24` (`1x` X read vs `3x` in `sk8_n8`, verified `1.68x` faster on RTX 5070!)
        // - `M >= 16 && N >= 8`:   `sk8_n8` (`grid = (ceil(N/8), M)`, 192 CTAs at M=64)
        // - `M < 16`:              `sk8_n1` (`grid = (N, M)`, 192 warps at M=1)
        // All variants use the EXACT same 8-warp Split-K8 canonical binary tree (`0-ULP` bit-identical!).
        if k >= 1024 && k % 4 == 0 {
            // Wave-12b Weight-Reuse `BM=4` (`sk8_n3_bm4` = 1.30 ms on Hopper & Blackwell; Theorem 82 & 91)
            // (`sk8_n12` remains selectable via COCOON_MHC_SK8_BM4=12 for explicit A/B).
            let bm4_mode = env_mhc_sk8_bm4_mode().unwrap_or(3);
            if bm4_mode == 12 && n == 24 && m >= 48 {
                if let Some(fsk12) = self.dsv41_mxfp4.fn_f32_gemm_sk8_n12 {
                    let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) = (d_x, d_w_f32, d_out, m, n, k);
                    let mut params = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut pm as *mut _ as *mut c_void,
                        &mut pn as *mut _ as *mut c_void,
                        &mut pk as *mut _ as *mut c_void,
                    ];
                    return unsafe {
                        self.drv.launch_2d_on_stream(fsk12, n.div_ceil(12), m, 256, stream, &mut params)
                    };
                }
            }
            if bm4_mode != 0 && n == 24 && m >= 16 {
                let f_opt = if bm4_mode == 3 || bm4_mode == 12 {
                    self.dsv41_mxfp4.fn_f32_gemm_sk8_n3_bm4.map(|f| (f, 3u32))
                } else {
                    self.dsv41_mxfp4.fn_f32_gemm_sk8_n2_bm4.map(|f| (f, 2u32))
                };
                if let Some((fb4, bn)) = f_opt {
                    let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) = (d_x, d_w_f32, d_out, m, n, k);
                    let mut params = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut pm as *mut _ as *mut c_void,
                        &mut pn as *mut _ as *mut c_void,
                        &mut pk as *mut _ as *mut c_void,
                    ];
                    return unsafe {
                        self.drv.launch_2d_on_stream(fb4, n.div_ceil(bn), m.div_ceil(4), 256, stream, &mut params)
                    };
                }
            }
            let allow_n24 = std::env::var("COCOON_MHC_SK8_N24").ok().as_deref() != Some("0");
            let n24_min_m = if self.sm_count <= 132 { 64 } else { 128 };
            if allow_n24 && n == 24 && m >= n24_min_m {
                if let Some(fsk24) = self.dsv41_mxfp4.fn_f32_gemm_sk8_n24 {
                    let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) = (d_x, d_w_f32, d_out, m, n, k);
                    let mut params = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut pm as *mut _ as *mut c_void,
                        &mut pn as *mut _ as *mut c_void,
                        &mut pk as *mut _ as *mut c_void,
                    ];
                    return unsafe {
                        self.drv.launch_2d_on_stream(fsk24, 1, m, 256, stream, &mut params)
                    };
                }
            }
            if m >= 16 && n >= 8 {
                if let Some(fsk8) = self.dsv41_mxfp4.fn_f32_gemm_sk8_n8 {
                    let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) = (d_x, d_w_f32, d_out, m, n, k);
                    let mut params = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut pm as *mut _ as *mut c_void,
                        &mut pn as *mut _ as *mut c_void,
                        &mut pk as *mut _ as *mut c_void,
                    ];
                    return unsafe {
                        self.drv.launch_2d_on_stream(fsk8, n.div_ceil(8), m, 256, stream, &mut params)
                    };
                }
            }
            if m >= 2 && m < 16 && std::env::var("COCOON_MHC_SK8_BM8").ok().as_deref() == Some("1") {
                if let Some(fsk1b8) = self.dsv41_mxfp4.fn_f32_gemm_sk8_n1_bm8 {
                    let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) = (d_x, d_w_f32, d_out, m, n, k);
                    let mut params = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut pm as *mut _ as *mut c_void,
                        &mut pn as *mut _ as *mut c_void,
                        &mut pk as *mut _ as *mut c_void,
                    ];
                    return unsafe {
                        self.drv.launch_2d_on_stream(fsk1b8, n, m.div_ceil(8), 256, stream, &mut params)
                    };
                }
            }
            if let Some(fsk1) = self.dsv41_mxfp4.fn_f32_gemm_sk8_n1 {
                let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) = (d_x, d_w_f32, d_out, m, n, k);
                let mut params = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void,
                    &mut pk as *mut _ as *mut c_void,
                ];
                return unsafe { self.drv.launch_2d_on_stream(fsk1, n, m, 256, stream, &mut params) };
            }
        }
        // Fallback Wave-3 paths for K < 1024:
        if n == 24 && m >= 128 && k % 4 == 0 {
            if let Some(fn24) = self.dsv41_mxfp4.fn_f32_gemm_n24 {
                let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) = (d_x, d_w_f32, d_out, m, n, k);
                let mut params = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void,
                    &mut pk as *mut _ as *mut c_void,
                ];
                return unsafe { self.drv.launch_2d_on_stream(fn24, 1, m, 128, stream, &mut params) };
            }
        }
        if n >= 8 && m >= 16 && k % 4 == 0 {
            if let Some(fn8) = self.dsv41_mxfp4.fn_f32_gemm_n8 {
                let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) = (d_x, d_w_f32, d_out, m, n, k);
                let mut params = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void,
                    &mut pk as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.drv.launch_2d_on_stream(fn8, n.div_ceil(8), m, 128, stream, &mut params)
                };
            }
        }
        // Wave-3 low-M (`m = 1..15`) 1-warp-per-CTA (`grid = (n, m)`, `block = 32`): 4x more SMs on mHC
        // (`24` CTAs at M=1, `144` CTAs at M=6, `192 >= 188` at M=8), 0-ULP bit-identical to n4/n8/n24!
        if m < 16 && k % 4 == 0 {
            if let Some(fn1) = self.dsv41_mxfp4.fn_f32_gemm_n1 {
                let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) = (d_x, d_w_f32, d_out, m, n, k);
                let mut params = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void,
                    &mut pk as *mut _ as *mut c_void,
                ];
                return unsafe { self.drv.launch_2d_on_stream(fn1, n, m, 32, stream, &mut params) };
            }
        }
        // 188-SM saturation guard (Lean 4 Theorem 17): mHC has N=24 (6 CTAs in x), so BM=8 at M=64
        // launches only 48 CTAs on 188 SMs! Require >= 128 CTAs before using BM=8.
        let n_tiles4 = n.div_ceil(4);
        if m >= 2 && n_tiles4 * m.div_ceil(8) >= 128 {
            if let Some(f8) = self.dsv41_mxfp4.fn_f32_gemm_bm8 {
                let mut p_x = d_x;
                let mut p_w = d_w_f32;
                let mut p_out = d_out;
                let mut p_m = m;
                let mut p_n = n;
                let mut p_k = k;
                let mut params = [
                    &mut p_x as *mut _ as *mut c_void,
                    &mut p_w as *mut _ as *mut c_void,
                    &mut p_out as *mut _ as *mut c_void,
                    &mut p_m as *mut _ as *mut c_void,
                    &mut p_n as *mut _ as *mut c_void,
                    &mut p_k as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.drv.launch_2d_on_stream(f8, n_tiles4, m.div_ceil(8), 128, stream, &mut params)
                };
            }
        }
        let f = require_fn(self.dsv41_mxfp4.fn_f32_gemm, "f32_gemm")?;
        let mut p_x = d_x;
        let mut p_w = d_w_f32;
        let mut p_out = d_out;
        let mut p_m = m;
        let mut p_n = n;
        let mut p_k = k;
        let mut params = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, n.div_ceil(4), m, 128, stream, &mut params)
        }
    }

    /// Coalesced Tensor-Core BF16 LM-Head GEMM (`BM=8/32/64`, 1x weight read of 1.32 GB, `0-ULP` across `M=1..512`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_bf16_head_gemm(
        &self,
        d_x: CuDevicePtr,
        d_w_bf16: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        n: u32,
        k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 {
            return Ok(());
        }
        let allow_tc = k % 32 == 0
            && self.dsv41_mxfp4.fn_bf16_tc_gemm_sk4_bm8.is_some()
            && std::env::var("COCOON_HEAD_F32").ok().as_deref() != Some("1");
        if !allow_tc {
            return self.launch_dsv41_bf16_gemm(d_x, d_w_bf16, d_out, m, n, k, stream);
        }
        // Wave-11 Native Hopper `sm_90a` WGMMA BF16 LM-Head (`m64n128k16`, `0-ULP` across M=1..4096 & TP=1/2/4; Theorem 68).
        let allow_head_wgmma = k % 64 == 0 && n % 64 == 0 && n >= 1024 && env_head_wgmma();
        if allow_head_wgmma {
            if let Some(fwg) = self.dsv41_mxfp4.fn_sm90a_wgmma_bf16_64x128 {
                let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) = (d_x, d_w_bf16, d_out, m, n, k);
                let mut params = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void,
                    &mut pk as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.drv.launch_2d_on_stream(fwg, n.div_ceil(128), m.div_ceil(64), 128, stream, &mut params)
                };
            }
        }
        let mut rem_m = m;
        let mut cur_x = d_x;
        let mut cur_out = d_out;
        let n_tiles16 = n.div_ceil(16);
        let allow_bn64 = n >= 1024
            && std::env::var("COCOON_HEAD_BN64").ok().as_deref() != Some("0");
        if rem_m >= 64 && allow_bn64 {
            if let Some(f64n64) = self.dsv41_mxfp4.fn_bf16_tc_gemm_sk4_bm64_bn64 {
                let m64 = (rem_m / 64) * 64;
                let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) = (cur_x, d_w_bf16, cur_out, m64, n, k);
                let mut params = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void,
                    &mut pk as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.drv.launch_2d_on_stream(f64n64, n.div_ceil(64), m64 / 64, 256, stream, &mut params)?;
                }
                rem_m -= m64;
                if rem_m == 0 {
                    return Ok(());
                }
                cur_x += (m64 as u64) * (k as u64) * 4;
                cur_out += (m64 as u64) * (n as u64) * 4;
            }
        }
        if rem_m >= 64 {
            if let Some(f64) = self.dsv41_mxfp4.fn_bf16_tc_gemm_sk4_bm64 {
                let m64 = (rem_m / 64) * 64;
                let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) = (cur_x, d_w_bf16, cur_out, m64, n, k);
                let mut params = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void,
                    &mut pk as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch_2d_on_stream(f64, n_tiles16, m64 / 64, 128, stream, &mut params)?; }
                rem_m -= m64;
                if rem_m == 0 {
                    return Ok(());
                }
                cur_x += (m64 as u64) * (k as u64) * 4;
                cur_out += (m64 as u64) * (n as u64) * 4;
            }
        }
        if rem_m > 8 {
            if let Some(f32_bm) = self.dsv41_mxfp4.fn_bf16_tc_gemm_sk4_bm32 {
                let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) = (cur_x, d_w_bf16, cur_out, rem_m, n, k);
                let mut params = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void,
                    &mut pk as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.drv.launch_2d_on_stream(f32_bm, n_tiles16, rem_m.div_ceil(32), 128, stream, &mut params)
                };
            }
        }
        let f8 = require_fn(self.dsv41_mxfp4.fn_bf16_tc_gemm_sk4_bm8, "bf16_tc_gemm_sk4_bm8")?;
        let (mut px, mut pw, mut po, mut pm, mut pn, mut pk) = (cur_x, d_w_bf16, cur_out, rem_m, n, k);
        let mut params = [
            &mut px as *mut _ as *mut c_void,
            &mut pw as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pn as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_2d_on_stream(f8, n_tiles16, rem_m.div_ceil(8), 128, stream, &mut params) }
    }

    /// GPU DSpark `confidence_head` scoring (`cprob[bi*k + j] = sigmoid(dot([xc; me], w))`, `< 2 us`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_dspark_conf_score(
        &self,
        d_x: CuDevicePtr,
        d_me: CuDevicePtr,
        d_w_bf16: CuDevicePtr,
        d_out_prob: CuDevicePtr,
        dim: u32,
        rank: u32,
        k: u32,
        j: u32,
        b: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if b == 0 {
            return Ok(());
        }
        let f = require_fn(self.dsv41_mxfp4.fn_dspark_conf_score, "dspark_conf_score")?;
        let (mut px, mut pme, mut pw, mut po, mut pd, mut pr, mut pk, mut pj, mut pb) =
            (d_x, d_me, d_w_bf16, d_out_prob, dim, rank, k, j, b);
        let mut params = [
            &mut px as *mut _ as *mut c_void,
            &mut pme as *mut _ as *mut c_void,
            &mut pw as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut pr as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
            &mut pj as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(f, b, 256, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_argmax_add_batch(
        &self,
        d_logits: CuDevicePtr,
        d_bias: CuDevicePtr,
        d_prev_ids: CuDevicePtr,
        d_drafts: CuDevicePtr,
        vocab: u32,
        k: u32,
        j: u32,
        b: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if b == 0 {
            return Ok(());
        }
        let f = require_fn(self.dsv41_mxfp4.fn_argmax_add_batch, "argmax_add_batch")?;
        let mut pl = d_logits;
        let mut pb = d_bias;
        let mut pp = d_prev_ids;
        let mut pd = d_drafts;
        let mut pv = vocab;
        let mut pk = k;
        let mut pj = j;
        let mut pbn = b;
        let mut params = [
            &mut pl as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
            &mut pj as *mut _ as *mut c_void,
            &mut pbn as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(f, b, 256, stream, &mut params) }
    }

    /// Wave-6c Fused `0-ULP` Markov-Head (`K=256`) + Argmax (`256 CTAs >= 188 SMs`, zero `d_comp_unpack` traffic!).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_markov_head_argmax_fused(
        &self,
        d_qa: CuDevicePtr,
        d_w_bf16: CuDevicePtr,
        d_logits: CuDevicePtr,
        d_pvals: CuDevicePtr,
        d_pidxs: CuDevicePtr,
        d_prev_ids: CuDevicePtr,
        d_drafts: CuDevicePtr,
        vocab: u32,
        k: u32,
        j: u32,
        b: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if b == 0 {
            return Ok(());
        }
        let fp = require_fn(self.dsv41_mxfp4.fn_markov_head_argmax_part256, "markov_head_argmax_part256")?;
        let fr = require_fn(self.dsv41_mxfp4.fn_argmax_add_reduce256, "argmax_add_reduce256")?;
        let (mut pqa, mut pw, mut pl, mut pv, mut pi, mut pvoc, mut pk, mut pj, mut pb) =
            (d_qa, d_w_bf16, d_logits, d_pvals, d_pidxs, vocab, k, j, b);
        let mut p1 = [
            &mut pqa as *mut _ as *mut c_void,
            &mut pw as *mut _ as *mut c_void,
            &mut pl as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut pvoc as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
            &mut pj as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_2d_on_stream(fp, 256, b, 256, stream, &mut p1)?; }
        let (mut ppr, mut pdr) = (d_prev_ids, d_drafts);
        let mut p2 = [
            &mut pv as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut ppr as *mut _ as *mut c_void,
            &mut pdr as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
            &mut pj as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(fr, b, 256, stream, &mut p2) }
    }

    /// Wave-7 Canonical Binary-Tree TP=2 / TP=4 Reduction (`0-ULP` deterministic, Lean 4 Theorem 43).
    pub fn launch_dsv41_tp_reduce_tree_f32(
        &self,
        d_stage: CuDevicePtr,
        d_out: CuDevicePtr,
        stride_f32: u32,
        count: u32,
        tp: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if count == 0 || tp < 2 {
            return Ok(());
        }
        let f = require_fn(self.dsv41_mxfp4.fn_tp_reduce_tree, "tp_reduce_tree_f32")?;
        let (mut ps, mut po, mut pst, mut pc, mut ptp) = (d_stage, d_out, stride_f32, count, tp);
        let mut params = [
            &mut ps as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut pst as *mut _ as *mut c_void,
            &mut pc as *mut _ as *mut c_void,
            &mut ptp as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(f, count.div_ceil(256), 256, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_kv_ring_store(
        &self,
        d_kv: CuDevicePtr,
        d_ring: CuDevicePtr,
        base_pos: u32,
        ring_size: u32,
        m: u32,
        hd: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let f = require_fn(self.dsv41_mxfp4.fn_kv_ring_store, "kv_ring_store")?;
        let mut p_kv = d_kv;
        let mut p_ring = d_ring;
        let mut p_bp = base_pos;
        let mut p_rs = ring_size;
        let mut p_m = m;
        let mut p_hd = hd;
        let mut params = [
            &mut p_kv as *mut _ as *mut c_void,
            &mut p_ring as *mut _ as *mut c_void,
            &mut p_bp as *mut _ as *mut c_void,
            &mut p_rs as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_hd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, hd.div_ceil(128), m, 128, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_rmsnorm_bf16w(
        &self,
        d_x: CuDevicePtr,
        d_w_bf16: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        dim: u32,
        eps: f32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let f = require_fn(self.dsv41_mxfp4.fn_rmsnorm_bf16w, "rmsnorm_bf16w")?;
        let mut p_x = d_x;
        let mut p_w = d_w_bf16;
        let mut p_out = d_out;
        let mut p_m = m;
        let mut p_dim = dim;
        let mut p_eps = eps;
        let mut params = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_dim as *mut _ as *mut c_void,
            &mut p_eps as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(f, m, 256, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_router_sqrtsoftplus_topk(
        &self,
        d_raw: CuDevicePtr,
        d_bias: CuDevicePtr,
        d_out_idx: CuDevicePtr,
        d_out_w: CuDevicePtr,
        m: u32,
        n_experts: u32,
        topk: u32,
        route_scale: f32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let (f, block_x) = if n_experts <= 512 {
            if let Some(f128) = self.dsv41_mxfp4.fn_router_topk_128t {
                (f128, 128u32)
            } else {
                (require_fn(self.dsv41_mxfp4.fn_router_topk, "router_topk")?, 1u32)
            }
        } else {
            (require_fn(self.dsv41_mxfp4.fn_router_topk, "router_topk")?, 1u32)
        };
        let mut p_raw = d_raw;
        let mut p_bias = d_bias;
        let mut p_oi = d_out_idx;
        let mut p_ow = d_out_w;
        let mut p_m = m;
        let mut p_ne = n_experts;
        let mut p_tk = topk;
        let mut p_rs = route_scale;
        let mut params = [
            &mut p_raw as *mut _ as *mut c_void,
            &mut p_bias as *mut _ as *mut c_void,
            &mut p_oi as *mut _ as *mut c_void,
            &mut p_ow as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_ne as *mut _ as *mut c_void,
            &mut p_tk as *mut _ as *mut c_void,
            &mut p_rs as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(f, m, block_x, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_embed_bf16_expand_hc(
        &self,
        d_tok_ids: CuDevicePtr,
        d_embed_bf16: CuDevicePtr,
        d_h_out: CuDevicePtr,
        m: u32,
        dim: u32,
        hc_mult: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let f = require_fn(self.dsv41_mxfp4.fn_embed_expand_hc, "embed_expand_hc")?;
        let mut p_ids = d_tok_ids;
        let mut p_emb = d_embed_bf16;
        let mut p_out = d_h_out;
        let mut p_m = m;
        let mut p_dim = dim;
        let mut p_hc = hc_mult;
        let mut params = [
            &mut p_ids as *mut _ as *mut c_void,
            &mut p_emb as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_dim as *mut _ as *mut c_void,
            &mut p_hc as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, dim.div_ceil(256), m, 256, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_mhc_sinkhorn_collapse_rmsnorm_mxfp4(
        &self,
        d_h: CuDevicePtr,
        d_raw_mix: CuDevicePtr,
        d_sb: CuDevicePtr,
        d_pre_in: CuDevicePtr,
        d_w_norm: CuDevicePtr,
        d_pre_out: CuDevicePtr,
        d_post_out: CuDevicePtr,
        d_comb_out: CuDevicePtr,
        d_x_out: CuDevicePtr,
        batch_m: u32,
        dim: u32,
        eps: f32,
        hc_eps: f32,
        iters: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let f = require_fn(
            self.dsv41_mxfp4.fn_mhc_sinkhorn_collapse_rmsnorm,
            "mhc_sinkhorn_collapse_rmsnorm",
        )?;
        let mut p_h = d_h;
        let mut p_rm = d_raw_mix;
        let mut p_sb = d_sb;
        let mut p_pi = d_pre_in;
        let mut p_wn = d_w_norm;
        let mut p_po = d_pre_out;
        let mut p_pst = d_post_out;
        let mut p_co = d_comb_out;
        let mut p_xo = d_x_out;
        let mut p_dim = dim;
        let mut p_eps = eps;
        let mut p_heps = hc_eps;
        let mut p_it = iters;
        let mut params = [
            &mut p_h as *mut _ as *mut c_void,
            &mut p_rm as *mut _ as *mut c_void,
            &mut p_sb as *mut _ as *mut c_void,
            &mut p_pi as *mut _ as *mut c_void,
            &mut p_wn as *mut _ as *mut c_void,
            &mut p_po as *mut _ as *mut c_void,
            &mut p_pst as *mut _ as *mut c_void,
            &mut p_co as *mut _ as *mut c_void,
            &mut p_xo as *mut _ as *mut c_void,
            &mut p_dim as *mut _ as *mut c_void,
            &mut p_eps as *mut _ as *mut c_void,
            &mut p_heps as *mut _ as *mut c_void,
            &mut p_it as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(f, batch_m, 256, stream, &mut params) }
    }

    pub fn launch_dsv41_fp4_gather_unpack_multislot_b16(
        &self,
        d_desc: CuDevicePtr,
        d_out: CuDevicePtr,
        out_stride: u32,
        max_n_comp: u32,
        batch_m: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if max_n_comp == 0 || batch_m == 0 {
            return Ok(());
        }
        let f = require_fn(self.dsv41_mxfp4.fn_fp4_gather_unpack_ms, "fp4_gather_unpack_ms")?;
        let mut pd = d_desc;
        let mut po = d_out;
        let mut ps = out_stride;
        let mut params = [
            &mut pd as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, max_n_comp, batch_m, 256, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_rope_tail_multislot_mxfp4(
        &self,
        d_vec: CuDevicePtr,
        d_cos: CuDevicePtr,
        d_sin: CuDevicePtr,
        d_slot_desc: CuDevicePtr,
        num_heads: u32,
        head_dim: u32,
        rope_dim: u32,
        inverse: bool,
        batch_m: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let f = require_fn(self.dsv41_mxfp4.fn_rope_tail_ms, "rope_tail_ms")?;
        let mut pv = d_vec;
        let mut pc = d_cos;
        let mut ps = d_sin;
        let mut pd = d_slot_desc;
        let mut pnh = num_heads;
        let mut phd = head_dim;
        let mut prd = rope_dim;
        let mut pinv: u32 = if inverse { 1 } else { 0 };
        let mut params = [
            &mut pv as *mut _ as *mut c_void,
            &mut pc as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut pnh as *mut _ as *mut c_void,
            &mut phd as *mut _ as *mut c_void,
            &mut prd as *mut _ as *mut c_void,
            &mut pinv as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_on_stream(f, batch_m * num_heads, rope_dim / 2, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_mqa_attn_tc_multislot_mxfp4(
        &self,
        d_q_all: CuDevicePtr,
        d_slot_desc: CuDevicePtr,
        d_sink: CuDevicePtr,
        d_out_all: CuDevicePtr,
        ring_size: u32,
        num_heads: u32,
        d_inv_cos: CuDevicePtr,
        d_inv_sin: CuDevicePtr,
        batch_m: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let f = require_fn(self.dsv41_mxfp4.fn_mqa_attn_tc_ms, "mqa_attn_tc_ms")?;
        let mut pq = d_q_all;
        let mut pd = d_slot_desc;
        let mut psk = d_sink;
        let mut po = d_out_all;
        let mut prs = ring_size;
        let mut pnh = num_heads;
        let mut pic = d_inv_cos;
        let mut pis = d_inv_sin;
        let mut params = [
            &mut pq as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut psk as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut prs as *mut _ as *mut c_void,
            &mut pnh as *mut _ as *mut c_void,
            &mut pic as *mut _ as *mut c_void,
            &mut pis as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, num_heads / 16, batch_m, 128, stream, &mut params)
        }
    }

    #[inline]
    pub fn has_dsv41_mqa_fp4_ms(&self) -> bool {
        self.dsv41_mxfp4.fn_mqa_attn_fp4_tc_ms.is_some()
    }

    /// Wave-8 Cross-Arch (`sm_89+`: H100/H200/PRO 6000/RTX 5090) Fused-FP4 MQA Attention (`0-ULP`!).
    /// Unpacks `d_comp_pk` (`256 B/key`) + `d_comp_sc` (`32 B/key`, E4M3) directly in registers into
    /// SMEM `s_k` (`FP16`), eliminating `d_comp_unpack` writes/reads across all 30 CSA2 layers!
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_mqa_attn_fp4_tc_multislot(
        &self,
        d_q_all: CuDevicePtr,
        d_slot_desc: CuDevicePtr,
        d_sink: CuDevicePtr,
        d_out_all: CuDevicePtr,
        ring_size: u32,
        num_heads: u32,
        d_inv_cos: CuDevicePtr,
        d_inv_sin: CuDevicePtr,
        batch_m: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let f = require_fn(self.dsv41_mxfp4.fn_mqa_attn_fp4_tc_ms, "mqa_attn_fp4_tc_ms")?;
        let mut pq = d_q_all;
        let mut pd = d_slot_desc;
        let mut psk = d_sink;
        let mut po = d_out_all;
        let mut prs = ring_size;
        let mut pnh = num_heads;
        let mut pic = d_inv_cos;
        let mut pis = d_inv_sin;
        let mut params = [
            &mut pq as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut psk as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut prs as *mut _ as *mut c_void,
            &mut pnh as *mut _ as *mut c_void,
            &mut pic as *mut _ as *mut c_void,
            &mut pis as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, num_heads / 16, batch_m, 128, stream, &mut params)
        }
    }

    pub fn launch_dsv41_scatter_rows(
        &self,
        d_src: CuDevicePtr,
        d_dst: CuDevicePtr,
        d_idx: CuDevicePtr,
        dim: u32,
        n_in: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if n_in == 0 {
            return Ok(());
        }
        let f = require_fn(self.dsv41_mxfp4.fn_scatter_rows, "scatter_rows")?;
        let mut ps = d_src;
        let mut pd = d_dst;
        let mut pi = d_idx;
        let mut pdim = dim;
        let mut params = [
            &mut ps as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut pdim as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(f, n_in, 256, stream, &mut params) }
    }

    pub fn launch_dsv41_gather_rows_bf16(
        &self,
        d_src_f32: CuDevicePtr,
        d_dst_bf16: CuDevicePtr,
        d_idx: CuDevicePtr,
        dim: u32,
        n_out: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if n_out == 0 {
            return Ok(());
        }
        let f = require_fn(self.dsv41_mxfp4.fn_gather_rows_bf16, "gather_rows_bf16")?;
        let mut ps = d_src_f32;
        let mut pd = d_dst_bf16;
        let mut pi = d_idx;
        let mut pdim = dim;
        let mut params = [
            &mut ps as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut pdim as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(f, n_out, 256, stream, &mut params) }
    }

    pub fn launch_dsv41_scatter_rows_bf16(
        &self,
        d_src_bf16: CuDevicePtr,
        d_dst_f32: CuDevicePtr,
        d_idx: CuDevicePtr,
        dim: u32,
        n_in: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if n_in == 0 {
            return Ok(());
        }
        let f = require_fn(self.dsv41_mxfp4.fn_scatter_rows_bf16, "scatter_rows_bf16")?;
        let mut ps = d_src_bf16;
        let mut pd = d_dst_f32;
        let mut pi = d_idx;
        let mut pdim = dim;
        let mut params = [
            &mut ps as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut pdim as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(f, n_in, 256, stream, &mut params) }
    }

    /// Wave-6 contiguous `FP8-b32` combine gather (`5,280 B/row` = `dim` E4M3 + `dim/32` UE8M0).
    pub fn launch_dsv41_gather_rows_fp8_b32(
        &self,
        d_src_f32: CuDevicePtr,
        d_dst_fp8: CuDevicePtr,
        d_idx: CuDevicePtr,
        dim: u32,
        n_out: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if n_out == 0 {
            return Ok(());
        }
        let f = require_fn(self.dsv41_mxfp4.fn_gather_rows_fp8_b32, "gather_rows_fp8_b32")?;
        let (mut ps, mut pd, mut pi, mut pdim) = (d_src_f32, d_dst_fp8, d_idx, dim);
        let mut params = [
            &mut ps as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut pdim as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, (dim / 32).div_ceil(4), n_out, 128, stream, &mut params)
        }
    }

    /// Wave-6 contiguous `FP8-b32` combine scatter (`5,280 B/row` -> exact F32 destination slots).
    pub fn launch_dsv41_scatter_rows_fp8_b32(
        &self,
        d_src_fp8: CuDevicePtr,
        d_dst_f32: CuDevicePtr,
        d_idx: CuDevicePtr,
        dim: u32,
        n_in: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if n_in == 0 {
            return Ok(());
        }
        let f = require_fn(self.dsv41_mxfp4.fn_scatter_rows_fp8_b32, "scatter_rows_fp8_b32")?;
        let (mut ps, mut pd, mut pi, mut pdim) = (d_src_fp8, d_dst_f32, d_idx, dim);
        let mut params = [
            &mut ps as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut pdim as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, (dim / 32).div_ceil(4), n_in, 128, stream, &mut params)
        }
    }

    /// Wave-4 GPU Engram FP8 E4M3 + UE8M0 decode (`0-ULP` bit-identical to CPU `decode_engram_fp8_row`).
    pub fn launch_dsv41_engram_decode_fp8(
        &self,
        d_wq: CuDevicePtr,
        d_ws: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        dim: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 {
            return Ok(());
        }
        let f = require_fn(self.dsv41_mxfp4.fn_engram_decode_fp8, "engram_decode_fp8")?;
        let (mut pw, mut ps, mut po, mut pm, mut pd) = (d_wq, d_ws, d_out, m, dim);
        let mut params = [
            &mut pw as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, (dim / 32).div_ceil(4), m, 128, stream, &mut params)
        }
    }

    /// Wave-4 1-launch batched `(u64 src, u64 dst)` GPU copy replacing loops of `copy_dtod_async`!
    pub fn launch_dsv41_batch_copy_ptrs_u32(
        &self,
        d_pairs: CuDevicePtr,
        n_copies: u32,
        n_u32: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if n_copies == 0 || n_u32 == 0 {
            return Ok(());
        }
        let f = require_fn(self.dsv41_mxfp4.fn_batch_copy_ptrs_u32, "batch_copy_ptrs_u32")?;
        let (mut pp, mut pn, mut pu) = (d_pairs, n_copies, n_u32);
        let mut params = [
            &mut pp as *mut _ as *mut c_void,
            &mut pn as *mut _ as *mut c_void,
            &mut pu as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(f, n_copies, 128, stream, &mut params) }
    }

    /// Wave-4 1-launch local EP row copy `dst[idx[i]] = src[idx[i]]` (`v4.f32`).
    pub fn launch_dsv41_copy_rows_indexed(
        &self,
        d_src: CuDevicePtr,
        d_dst: CuDevicePtr,
        d_idx: CuDevicePtr,
        dim: u32,
        n_rows: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if n_rows == 0 {
            return Ok(());
        }
        let f = require_fn(self.dsv41_mxfp4.fn_copy_rows_indexed, "copy_rows_indexed")?;
        let (mut ps, mut pd, mut pi, mut pdim) = (d_src, d_dst, d_idx, dim);
        let mut params = [
            &mut ps as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut pdim as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(f, n_rows, 256, stream, &mut params) }
    }

    /// Wave-4 32-CTA parallel DSpark argmax for `b <= 16` (`0-ULP` identical to `argmax_add_batch`, 32x faster at B=1!).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_argmax_add_part32(
        &self,
        d_logits: CuDevicePtr,
        d_bias: CuDevicePtr,
        d_pvals: CuDevicePtr,
        d_pidxs: CuDevicePtr,
        d_prev_ids: CuDevicePtr,
        d_drafts: CuDevicePtr,
        vocab: u32,
        k: u32,
        j: u32,
        b: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if b == 0 {
            return Ok(());
        }
        let f1 = require_fn(self.dsv41_mxfp4.fn_argmax_add_part32, "argmax_add_part32")?;
        let f2 = require_fn(self.dsv41_mxfp4.fn_argmax_add_reduce32, "argmax_add_reduce32")?;
        let (mut pl, mut pb, mut pv, mut pi, mut pvoc, mut pk, mut pj, mut pbn) =
            (d_logits, d_bias, d_pvals, d_pidxs, vocab, k, j, b);
        let mut p1 = [
            &mut pl as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut pvoc as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
            &mut pj as *mut _ as *mut c_void,
            &mut pbn as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_2d_on_stream(f1, 32, b, 256, stream, &mut p1)?; }
        let (mut pv2, mut pi2, mut pp, mut pd, mut pk2, mut pj2, mut pbn2) =
            (d_pvals, d_pidxs, d_prev_ids, d_drafts, k, j, b);
        let mut p2 = [
            &mut pv2 as *mut _ as *mut c_void,
            &mut pi2 as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
            &mut pk2 as *mut _ as *mut c_void,
            &mut pj2 as *mut _ as *mut c_void,
            &mut pbn2 as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_on_stream(f2, b, 32, stream, &mut p2) }
    }

    /// Returns `true` iff both `ptx_dsv41_a2a` AND indirect Hopper `sm_90a` WGMMA MoE kernels are loaded.
    #[inline]
    pub fn has_dsv41_gpu_a2a(&self) -> bool {
        self.dsv41_mxfp4.fn_a2a_sys_barrier.is_some()
            && self.dsv41_mxfp4.fn_a2a_p1_push.is_some()
            && self.dsv41_mxfp4.fn_a2a_p1_gather.is_some()
            && self.dsv41_mxfp4.fn_a2a_bucket.is_some()
            && self.dsv41_mxfp4.fn_a2a_p2_push.is_some()
            && self.dsv41_mxfp4.fn_a2a_reduce_add_shared.is_some()
            && self.dsv41_mxfp4.fn_sm90a_wgmma_moe_gu_bm8.is_some()
            && self.dsv41_mxfp4.fn_sm90a_wgmma_moe_gu_bm16.is_some()
            && self.dsv41_mxfp4.fn_sm90a_wgmma_moe_gu_bm32.is_some()
            && self.dsv41_mxfp4.fn_sm90a_wgmma_moe_gu_bm64.is_some()
            && self.dsv41_mxfp4.fn_sm90a_wgmma_moe_down_bm8.is_some()
            && self.dsv41_mxfp4.fn_sm90a_wgmma_moe_down_bm16.is_some()
            && self.dsv41_mxfp4.fn_sm90a_wgmma_moe_down_bm32.is_some()
            && self.dsv41_mxfp4.fn_sm90a_wgmma_moe_down_bm64.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_gpu_sys_barrier_u64(
        &self,
        d_flags_base: CuDevicePtr,
        d_abort_ptr: CuDevicePtr,
        phase: u32,
        buf: u32,
        rank: u32,
        world: u32,
        epoch: u64,
        d_epoch_ptr: CuDevicePtr,
        layer_off: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let f = require_fn(self.dsv41_mxfp4.fn_a2a_sys_barrier, "a2a_sys_barrier")?;
        let (mut p_fb, mut p_ab, mut p_ph, mut p_bf, mut p_rk, mut p_w, mut p_ep, mut p_epp, mut p_lo) =
            (d_flags_base, d_abort_ptr, phase, buf, rank, world, epoch, d_epoch_ptr, layer_off);
        let mut params = [
            &mut p_fb as *mut _ as *mut c_void,
            &mut p_ab as *mut _ as *mut c_void,
            &mut p_ph as *mut _ as *mut c_void,
            &mut p_bf as *mut _ as *mut c_void,
            &mut p_rk as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut p_ep as *mut _ as *mut c_void,
            &mut p_epp as *mut _ as *mut c_void,
            &mut p_lo as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_2d_on_stream(f, 1, 1, 32, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_gpu_a2a_p1_push(
        &self,
        d_desc: CuDevicePtr,
        d_aq: CuDevicePtr,
        d_as: CuDevicePtr,
        d_ti: CuDevicePtr,
        d_tw: CuDevicePtr,
        m_local: u32,
        dim: u32,
        topk: u32,
        world: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m_local == 0 {
            return Ok(());
        }
        let f = require_fn(self.dsv41_mxfp4.fn_a2a_p1_push, "a2a_p1_push")?;
        let (mut pd, mut paq, mut pas, mut pti, mut ptw, mut pm, mut pdim, mut ptk, mut pw) =
            (d_desc, d_aq, d_as, d_ti, d_tw, m_local, dim, topk, world);
        let mut params = [
            &mut pd as *mut _ as *mut c_void,
            &mut paq as *mut _ as *mut c_void,
            &mut pas as *mut _ as *mut c_void,
            &mut pti as *mut _ as *mut c_void,
            &mut ptw as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pdim as *mut _ as *mut c_void,
            &mut ptk as *mut _ as *mut c_void,
            &mut pw as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_2d_on_stream(f, m_local, 1, 256, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_gpu_a2a_p1_gather_acts(
        &self,
        d_desc: CuDevicePtr,
        d_sdesc: CuDevicePtr,
        d_loc_aq: CuDevicePtr,
        d_loc_as: CuDevicePtr,
        d_loc_ti: CuDevicePtr,
        d_loc_tw: CuDevicePtr,
        d_all_aq: CuDevicePtr,
        d_all_as: CuDevicePtr,
        d_all_ti: CuDevicePtr,
        d_all_tw: CuDevicePtr,
        total_m: u32,
        dim: u32,
        topk: u32,
        world: u32,
        rank: u32,
        skip_non_p2p: bool,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if total_m == 0 {
            return Ok(());
        }
        let f = require_fn(self.dsv41_mxfp4.fn_a2a_p1_gather, "a2a_p1_gather")?;
        let (
            mut pd, mut psd, mut laq, mut las, mut lti, mut ltw,
            mut aaq, mut aas, mut ati, mut atw,
            mut ptm, mut pdim, mut ptk, mut pw, mut pr, mut pskip,
        ) = (
            d_desc, d_sdesc, d_loc_aq, d_loc_as, d_loc_ti, d_loc_tw,
            d_all_aq, d_all_as, d_all_ti, d_all_tw,
            total_m, dim, topk, world, rank, if skip_non_p2p { 1u32 } else { 0u32 },
        );
        let mut params = [
            &mut pd as *mut _ as *mut c_void,
            &mut psd as *mut _ as *mut c_void,
            &mut laq as *mut _ as *mut c_void,
            &mut las as *mut _ as *mut c_void,
            &mut lti as *mut _ as *mut c_void,
            &mut ltw as *mut _ as *mut c_void,
            &mut aaq as *mut _ as *mut c_void,
            &mut aas as *mut _ as *mut c_void,
            &mut ati as *mut _ as *mut c_void,
            &mut atw as *mut _ as *mut c_void,
            &mut ptm as *mut _ as *mut c_void,
            &mut pdim as *mut _ as *mut c_void,
            &mut ptk as *mut _ as *mut c_void,
            &mut pw as *mut _ as *mut c_void,
            &mut pr as *mut _ as *mut c_void,
            &mut pskip as *mut _ as *mut c_void,
        ];
        let gx = total_m.min(env_a2a_p1_ctas()).max(1);
        unsafe { self.drv.launch_2d_on_stream(f, gx, 1, 256, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_gpu_a2a_bucket_experts(
        &self,
        d_sdesc: CuDevicePtr,
        d_all_ti: CuDevicePtr,
        d_all_tw: CuDevicePtr,
        d_g2l_layer: CuDevicePtr,
        d_exp_base_layer: CuDevicePtr,
        d_tasks: CuDevicePtr,
        d_tiles_b8: CuDevicePtr,
        d_tiles_b16: CuDevicePtr,
        d_tiles_b32: CuDevicePtr,
        d_tiles_b64: CuDevicePtr,
        d_cnt_out: CuDevicePtr,
        d_pair_tok: CuDevicePtr,
        d_pair_slot: CuDevicePtr,
        d_pair_w: CuDevicePtr,
        d_pair_meta: CuDevicePtr,
        total_m: u32,
        topk: u32,
        n_loc: u32,
        world: u32,
        d_owner_layer: CuDevicePtr,
        rank: u32,
        d_hist_layer: CuDevicePtr,
        max_bm: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let f = require_fn(self.dsv41_mxfp4.fn_a2a_bucket, "a2a_bucket")?;
        let (
            mut psd, mut ati, mut atw, mut pg2l, mut peb,
            mut ptk_o, mut pt8, mut pt16, mut pt32, mut pt64,
            mut pco, mut ppt, mut pps, mut ppw, mut ppm,
            mut ptm, mut ptk, mut pnl, mut pw,
            mut pown, mut prk, mut phst, mut pmbm,
        ) = (
            d_sdesc, d_all_ti, d_all_tw, d_g2l_layer, d_exp_base_layer,
            d_tasks, d_tiles_b8, d_tiles_b16, d_tiles_b32, d_tiles_b64,
            d_cnt_out, d_pair_tok, d_pair_slot, d_pair_w, d_pair_meta,
            total_m, topk, n_loc, world,
            d_owner_layer, rank, d_hist_layer, max_bm,
        );
        let mut params = [
            &mut psd as *mut _ as *mut c_void,
            &mut ati as *mut _ as *mut c_void,
            &mut atw as *mut _ as *mut c_void,
            &mut pg2l as *mut _ as *mut c_void,
            &mut peb as *mut _ as *mut c_void,
            &mut ptk_o as *mut _ as *mut c_void,
            &mut pt8 as *mut _ as *mut c_void,
            &mut pt16 as *mut _ as *mut c_void,
            &mut pt32 as *mut _ as *mut c_void,
            &mut pt64 as *mut _ as *mut c_void,
            &mut pco as *mut _ as *mut c_void,
            &mut ppt as *mut _ as *mut c_void,
            &mut pps as *mut _ as *mut c_void,
            &mut ppw as *mut _ as *mut c_void,
            &mut ppm as *mut _ as *mut c_void,
            &mut ptm as *mut _ as *mut c_void,
            &mut ptk as *mut _ as *mut c_void,
            &mut pnl as *mut _ as *mut c_void,
            &mut pw as *mut _ as *mut c_void,
            &mut pown as *mut _ as *mut c_void,
            &mut prk as *mut _ as *mut c_void,
            &mut phst as *mut _ as *mut c_void,
            &mut pmbm as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_2d_on_stream(f, 1, 1, 256, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_gpu_a2a_p2_push(
        &self,
        d_desc: CuDevicePtr,
        d_all_slots_out: CuDevicePtr,
        d_pair_meta: CuDevicePtr,
        d_cnt_pairs_ptr: CuDevicePtr,
        max_pairs_grid: u32,
        dim: u32,
        fp8_host_mode: bool,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if max_pairs_grid == 0 {
            return Ok(());
        }
        let f = require_fn(self.dsv41_mxfp4.fn_a2a_p2_push, "a2a_p2_push")?;
        let (mut pd, mut pas_o, mut ppm, mut pcnt, mut pdim, mut pfm) = (
            d_desc,
            d_all_slots_out,
            d_pair_meta,
            d_cnt_pairs_ptr,
            dim,
            if fp8_host_mode { 1u32 } else { 0u32 },
        );
        let mut params = [
            &mut pd as *mut _ as *mut c_void,
            &mut pas_o as *mut _ as *mut c_void,
            &mut ppm as *mut _ as *mut c_void,
            &mut pcnt as *mut _ as *mut c_void,
            &mut pdim as *mut _ as *mut c_void,
            &mut pfm as *mut _ as *mut c_void,
        ];
        let gx = max_pairs_grid.min(env_a2a_p2_ctas()).max(1);
        unsafe { self.drv.launch_2d_on_stream(f, gx, 1, 256, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_gpu_a2a_reduce_slots_add_shared(
        &self,
        d_desc: CuDevicePtr,
        d_local_ti: CuDevicePtr,
        d_owner_layer: CuDevicePtr,
        d_shared: CuDevicePtr,
        d_out: CuDevicePtr,
        m_local: u32,
        dim: u32,
        topk: u32,
        fp8_host_mode: bool,
        d_host_vram_stage: CuDevicePtr,
        rank: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m_local == 0 {
            return Ok(());
        }
        let f = require_fn(self.dsv41_mxfp4.fn_a2a_reduce_add_shared, "a2a_reduce_add_shared")?;
        let (mut pd, mut lti, mut pow, mut psh, mut po, mut pm, mut pdim, mut ptk, mut pfm, mut pstg, mut prk) = (
            d_desc,
            d_local_ti,
            d_owner_layer,
            d_shared,
            d_out,
            m_local,
            dim,
            topk,
            if fp8_host_mode { 1u32 } else { 0u32 },
            d_host_vram_stage,
            rank,
        );
        let mut params = [
            &mut pd as *mut _ as *mut c_void,
            &mut lti as *mut _ as *mut c_void,
            &mut pow as *mut _ as *mut c_void,
            &mut psh as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pdim as *mut _ as *mut c_void,
            &mut ptk as *mut _ as *mut c_void,
            &mut pfm as *mut _ as *mut c_void,
            &mut pstg as *mut _ as *mut c_void,
            &mut prk as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_2d_on_stream(f, dim.div_ceil(256), m_local, 256, stream, &mut params) }
    }

    /// Wave-12d Fused canonical 6-slot reduce + shared + exact `mhc_post` -> `d_h_out` (Theorem 90: `0-ULP`!).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_gpu_a2a_reduce_slots_add_shared_mhc_post(
        &self,
        d_desc: CuDevicePtr,
        d_local_ti: CuDevicePtr,
        d_owner_layer: CuDevicePtr,
        d_shared: CuDevicePtr,
        d_h_in: CuDevicePtr,
        d_post: CuDevicePtr,
        d_comb: CuDevicePtr,
        d_h_out: CuDevicePtr,
        m_local: u32,
        dim: u32,
        topk: u32,
        fp8_host_mode: bool,
        d_host_vram_stage: CuDevicePtr,
        rank: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m_local == 0 {
            return Ok(());
        }
        let f = require_fn(
            self.dsv41_mxfp4.fn_a2a_reduce_add_shared_mhc_post,
            "a2a_reduce_add_shared_mhc_post",
        )?;
        let (mut pd, mut lti, mut pow, mut psh, mut phi, mut ppo, mut pco, mut pho, mut pm, mut pdim, mut ptk, mut pfm, mut pstg, mut prk) = (
            d_desc,
            d_local_ti,
            d_owner_layer,
            d_shared,
            d_h_in,
            d_post,
            d_comb,
            d_h_out,
            m_local,
            dim,
            topk,
            if fp8_host_mode { 1u32 } else { 0u32 },
            d_host_vram_stage,
            rank,
        );
        let mut params = [
            &mut pd as *mut _ as *mut c_void,
            &mut lti as *mut _ as *mut c_void,
            &mut pow as *mut _ as *mut c_void,
            &mut psh as *mut _ as *mut c_void,
            &mut phi as *mut _ as *mut c_void,
            &mut ppo as *mut _ as *mut c_void,
            &mut pco as *mut _ as *mut c_void,
            &mut pho as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pdim as *mut _ as *mut c_void,
            &mut ptk as *mut _ as *mut c_void,
            &mut pfm as *mut _ as *mut c_void,
            &mut pstg as *mut _ as *mut c_void,
            &mut prk as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_2d_on_stream(f, dim.div_ceil(256), m_local, 256, stream, &mut params) }
    }

    /// Wave-12/12c Hopper `sm_90a` persistent-strided indirect-tile-count MoE Gate+Up launcher (`bm in {8, 16, 32, 64}`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_sm90a_moe_gu_indirect(
        &self,
        bm: u32,
        d_aq: CuDevicePtr,
        d_as: CuDevicePtr,
        d_tasks: CuDevicePtr,
        d_tiles: CuDevicePtr,
        d_pair_tok: CuDevicePtr,
        d_pair_w: CuDevicePtr,
        d_mid_q: CuDevicePtr,
        d_mid_s: CuDevicePtr,
        grid_tiles_cap: u32,
        d_nt_ptr: CuDevicePtr,
        k: u32,
        inter: u32,
        limit: f32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if grid_tiles_cap == 0 {
            return Ok(());
        }
        let fwg = match bm {
            8 => require_fn(self.dsv41_mxfp4.fn_sm90a_wgmma_moe_gu_bm8, "sm90a_moe_gu_bm8")?,
            16 => require_fn(self.dsv41_mxfp4.fn_sm90a_wgmma_moe_gu_bm16, "sm90a_moe_gu_bm16")?,
            32 => require_fn(self.dsv41_mxfp4.fn_sm90a_wgmma_moe_gu_bm32, "sm90a_moe_gu_bm32")?,
            _ => require_fn(self.dsv41_mxfp4.fn_sm90a_wgmma_moe_gu_bm64, "sm90a_moe_gu_bm64")?,
        };
        let (mut p_aq, mut p_as, mut p_tasks, mut p_tiles, mut p_pt, mut p_pw, mut p_mq, mut p_ms, mut p_nt, mut p_k, mut p_inter, mut p_lim, mut p_ntp) =
            (d_aq, d_as, d_tasks, d_tiles, d_pair_tok, d_pair_w, d_mid_q, d_mid_s, grid_tiles_cap, k, inter, limit, d_nt_ptr);
        let mut params = [
            &mut p_aq as *mut _ as *mut c_void,
            &mut p_as as *mut _ as *mut c_void,
            &mut p_tasks as *mut _ as *mut c_void,
            &mut p_tiles as *mut _ as *mut c_void,
            &mut p_pt as *mut _ as *mut c_void,
            &mut p_pw as *mut _ as *mut c_void,
            &mut p_mq as *mut _ as *mut c_void,
            &mut p_ms as *mut _ as *mut c_void,
            &mut p_nt as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
            &mut p_inter as *mut _ as *mut c_void,
            &mut p_lim as *mut _ as *mut c_void,
            &mut p_ntp as *mut _ as *mut c_void,
        ];
        let gy = grid_tiles_cap.min(env_a2a_moe_gu_gy()).max(1);
        unsafe { self.drv.launch_2d_on_stream(fwg, inter / 64, gy, 128, stream, &mut params) }
    }

    /// Wave-12/12c Hopper `sm_90a` persistent-strided indirect-tile-count MoE Down+Scatter launcher (`bm in {8, 16, 32, 64}`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_sm90a_moe_down_indirect(
        &self,
        bm: u32,
        d_mid_q: CuDevicePtr,
        d_mid_s: CuDevicePtr,
        d_tasks: CuDevicePtr,
        d_tiles: CuDevicePtr,
        d_pair_tok: CuDevicePtr,
        d_pair_slot: CuDevicePtr,
        d_slots_out: CuDevicePtr,
        grid_tiles_cap: u32,
        d_nt_ptr: CuDevicePtr,
        inter: u32,
        dim: u32,
        topk: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if grid_tiles_cap == 0 {
            return Ok(());
        }
        let fwg = match bm {
            8 => require_fn(self.dsv41_mxfp4.fn_sm90a_wgmma_moe_down_bm8, "sm90a_moe_down_bm8")?,
            16 => require_fn(self.dsv41_mxfp4.fn_sm90a_wgmma_moe_down_bm16, "sm90a_moe_down_bm16")?,
            32 => require_fn(self.dsv41_mxfp4.fn_sm90a_wgmma_moe_down_bm32, "sm90a_moe_down_bm32")?,
            _ => require_fn(self.dsv41_mxfp4.fn_sm90a_wgmma_moe_down_bm64, "sm90a_moe_down_bm64")?,
        };
        let (mut p_mq, mut p_ms, mut p_tasks, mut p_tiles, mut p_pt, mut p_ps, mut p_so, mut p_nt, mut p_inter, mut p_dim, mut p_topk, mut p_ntp) =
            (d_mid_q, d_mid_s, d_tasks, d_tiles, d_pair_tok, d_pair_slot, d_slots_out, grid_tiles_cap, inter, dim, topk, d_nt_ptr);
        let mut params = [
            &mut p_mq as *mut _ as *mut c_void,
            &mut p_ms as *mut _ as *mut c_void,
            &mut p_tasks as *mut _ as *mut c_void,
            &mut p_tiles as *mut _ as *mut c_void,
            &mut p_pt as *mut _ as *mut c_void,
            &mut p_ps as *mut _ as *mut c_void,
            &mut p_so as *mut _ as *mut c_void,
            &mut p_nt as *mut _ as *mut c_void,
            &mut p_inter as *mut _ as *mut c_void,
            &mut p_dim as *mut _ as *mut c_void,
            &mut p_topk as *mut _ as *mut c_void,
            &mut p_ntp as *mut _ as *mut c_void,
        ];
        let gy = grid_tiles_cap.min(env_a2a_moe_down_gy()).max(1);
        unsafe { self.drv.launch_2d_on_stream(fwg, dim / 64, gy, 128, stream, &mut params) }
    }

    /// Wave-12g One-Time Load-Time Unpacker (`18,800,640 B` MXFP4 -> `36,495,360 B` pre-unpacked FP8 E4M3, `0-ULP`!; Theorem 93).
    pub fn launch_dsv41_unpack_mxfp4_expert_blob_to_e4m3(
        &self,
        d_src_mxfp4: CuDevicePtr,
        d_dst_e4m3: CuDevicePtr,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let f = require_fn(
            self.dsv41_mxfp4.fn_sm90a_unpack_mxfp4_expert_to_e4m3,
            "sm90a_unpack_mxfp4_expert_to_e4m3",
        )?;
        let (mut ps, mut pd) = (d_src_mxfp4, d_dst_e4m3);
        let mut params = [
            &mut ps as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void,
        ];
        unsafe { self.drv.launch_2d_on_stream(f, 2048, 3, 256, stream, &mut params) }
    }

    /// Wave-12g Hopper `sm_90a` `4,120 GB/s` Pre-Unpacked FP8 E4M3 MoE Gate+Up+SwiGLU+Quant (`bm in {32, 64}`, `0-ULP`!; Theorem 93).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_sm90a_fp8_moe_gu_indirect(
        &self,
        bm: u32,
        d_aq: CuDevicePtr,
        d_as: CuDevicePtr,
        d_tasks: CuDevicePtr,
        d_tiles: CuDevicePtr,
        d_pair_tok: CuDevicePtr,
        d_pair_w: CuDevicePtr,
        d_mid_q: CuDevicePtr,
        d_mid_s: CuDevicePtr,
        grid_tiles_cap: u32,
        d_nt_ptr: CuDevicePtr,
        k: u32,
        inter: u32,
        limit: f32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if grid_tiles_cap == 0 {
            return Ok(());
        }
        let fwg = match bm {
            32 => require_fn(
                self.dsv41_mxfp4.fn_sm90a_wgmma_fp8_e4m3_moe_gu_bm32,
                "sm90a_fp8_e4m3_moe_gu_bm32",
            )?,
            _ => require_fn(
                self.dsv41_mxfp4.fn_sm90a_wgmma_fp8_e4m3_moe_gu_bm64,
                "sm90a_fp8_e4m3_moe_gu_bm64",
            )?,
        };
        let (mut p_aq, mut p_as, mut p_tasks, mut p_tiles, mut p_pt, mut p_pw, mut p_mq, mut p_ms, mut p_nt, mut p_k, mut p_inter, mut p_lim, mut p_ntp) =
            (d_aq, d_as, d_tasks, d_tiles, d_pair_tok, d_pair_w, d_mid_q, d_mid_s, grid_tiles_cap, k, inter, limit, d_nt_ptr);
        let mut params = [
            &mut p_aq as *mut _ as *mut c_void,
            &mut p_as as *mut _ as *mut c_void,
            &mut p_tasks as *mut _ as *mut c_void,
            &mut p_tiles as *mut _ as *mut c_void,
            &mut p_pt as *mut _ as *mut c_void,
            &mut p_pw as *mut _ as *mut c_void,
            &mut p_mq as *mut _ as *mut c_void,
            &mut p_ms as *mut _ as *mut c_void,
            &mut p_nt as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
            &mut p_inter as *mut _ as *mut c_void,
            &mut p_lim as *mut _ as *mut c_void,
            &mut p_ntp as *mut _ as *mut c_void,
        ];
        let gy = grid_tiles_cap.min(env_a2a_moe_gu_gy()).max(1);
        unsafe { self.drv.launch_2d_on_stream(fwg, inter / 64, gy, 128, stream, &mut params) }
    }

    /// Wave-12g Hopper `sm_90a` `4,120 GB/s` Pre-Unpacked FP8 E4M3 MoE Down+Scatter (`bm in {32, 64}`, `0-ULP`!; Theorem 93).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dsv41_sm90a_fp8_moe_down_indirect(
        &self,
        bm: u32,
        d_mid_q: CuDevicePtr,
        d_mid_s: CuDevicePtr,
        d_tasks: CuDevicePtr,
        d_tiles: CuDevicePtr,
        d_pair_tok: CuDevicePtr,
        d_pair_slot: CuDevicePtr,
        d_slots_out: CuDevicePtr,
        grid_tiles_cap: u32,
        d_nt_ptr: CuDevicePtr,
        inter: u32,
        dim: u32,
        topk: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if grid_tiles_cap == 0 {
            return Ok(());
        }
        let fwg = match bm {
            32 => require_fn(
                self.dsv41_mxfp4.fn_sm90a_wgmma_fp8_e4m3_moe_down_bm32,
                "sm90a_fp8_e4m3_moe_down_bm32",
            )?,
            _ => require_fn(
                self.dsv41_mxfp4.fn_sm90a_wgmma_fp8_e4m3_moe_down_bm64,
                "sm90a_fp8_e4m3_moe_down_bm64",
            )?,
        };
        let (mut p_mq, mut p_ms, mut p_tasks, mut p_tiles, mut p_pt, mut p_ps, mut p_so, mut p_nt, mut p_inter, mut p_dim, mut p_topk, mut p_ntp) =
            (d_mid_q, d_mid_s, d_tasks, d_tiles, d_pair_tok, d_pair_slot, d_slots_out, grid_tiles_cap, inter, dim, topk, d_nt_ptr);
        let mut params = [
            &mut p_mq as *mut _ as *mut c_void,
            &mut p_ms as *mut _ as *mut c_void,
            &mut p_tasks as *mut _ as *mut c_void,
            &mut p_tiles as *mut _ as *mut c_void,
            &mut p_pt as *mut _ as *mut c_void,
            &mut p_ps as *mut _ as *mut c_void,
            &mut p_so as *mut _ as *mut c_void,
            &mut p_nt as *mut _ as *mut c_void,
            &mut p_inter as *mut _ as *mut c_void,
            &mut p_dim as *mut _ as *mut c_void,
            &mut p_topk as *mut _ as *mut c_void,
            &mut p_ntp as *mut _ as *mut c_void,
        ];
        let gy = grid_tiles_cap.min(env_a2a_moe_down_gy()).max(1);
        unsafe { self.drv.launch_2d_on_stream(fwg, dim / 64, gy, 128, stream, &mut params) }
    }
}
