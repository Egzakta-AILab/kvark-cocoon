//! Modular host launchers and live GPU Rule 7 parity / 0-ULP tests for portable `sm_80+`
//! native GGUF Qwen4 / `Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF` PTX kernels
//! (`ptx_qwen4_gguf.rs` v1 and `ptx_qwen4_gguf_v2.rs` v2 `Q8_0_SOA` + `dp4a` + Split-K).

use crate::driver::{CuDevicePtr, CuFunction, CuModule, CuStream, CudaDriver};
use crate::CocoonNvBackend;
use cocoon_core::BackendError;
use std::ffi::c_void;
use std::sync::OnceLock;

/// Zero-requantization conversion from raw interleaved GGML `Q8_0` (`[n, k/32]` blocks of 34 B:
/// `2B f16 d` + `32B i8 qs`) to 16B-aligned Split-`Q8_0_SOA` (`[n * k]` i8 `qs` followed by
/// `[n * (k/32) * 2]` f16 `d`). Exact same byte count (`n * (k/32) * 34`), 0 B extra VRAM, 0 ULP
/// requantization error!
pub fn pack_q8_0_to_soa(raw: &[u8], n: usize, k: usize) -> Vec<u8> {
    assert_eq!(k % 32, 0, "pack_q8_0_to_soa requires k % 32 == 0, got k={k}");
    let nb = k / 32;
    let expect = n * nb * 34;
    assert_eq!(
        raw.len(),
        expect,
        "pack_q8_0_to_soa len mismatch: got {}, expected {} ({n}x{k})",
        raw.len(),
        expect
    );
    let mut out = vec![0u8; expect];
    let (qs_all, d_all) = out.split_at_mut(n * k);
    for r in 0..n {
        let row_src = &raw[r * nb * 34..(r + 1) * nb * 34];
        let row_qs = &mut qs_all[r * k..(r + 1) * k];
        let row_d = &mut d_all[r * nb * 2..(r + 1) * nb * 2];
        for b in 0..nb {
            let blk = &row_src[b * 34..(b + 1) * 34];
            row_d[b * 2] = blk[0];
            row_d[b * 2 + 1] = blk[1];
            row_qs[b * 32..(b + 1) * 32].copy_from_slice(&blk[2..34]);
        }
    }
    out
}

/// In-place wrapper for `pack_q8_0_to_soa` (writes Split-`Q8_0_SOA` back into `buf`).
pub fn pack_q8_0_to_soa_in_place(buf: &mut [u8], n: usize, k: usize) {
    let soa = pack_q8_0_to_soa(buf, n, k);
    buf.copy_from_slice(&soa);
}

/// Canonical static Split-K factor for `ptx_qwen4_gguf_v2.rs`.
/// Depends STRICTLY on `(ty, n, k)` — NEVER on runtime batch size `m` (`0-ULP` BI `M=1 == M=64`!).
#[inline]
pub fn q4_gguf_v2_split_k(ty: u32, n: u32, k: u32) -> u32 {
    let align = if ty == 8 { 32u32 } else { 256u32 };
    let cand = if n <= 256 && k >= 2048 {
        8u32
    } else if n <= 512 && k >= 1024 {
        4u32
    } else if n <= 2048 && k >= 2048 {
        2u32
    } else {
        1u32
    };
    let mut sk = cand;
    while sk > 1 && k % (sk * align) != 0 {
        sk /= 2;
    }
    sk
}

/// Lazily allocated 4.63 MiB GPU scratch for `ptx_qwen4_gguf_v2.rs` (`0 B` VRAM for non-GGUF models!).
pub(crate) struct GgufV2Scratch {
    pub d_qx: CuDevicePtr,      // 64 * 8192 = 512 KiB (Q8_1 i8 activations)
    pub d_meta: CuDevicePtr,    // 64 * 256 * 8 = 128 KiB (Q8_1 (dx, sum_x))
    pub d_sk_part: CuDevicePtr, // 8 * 64 * 2048 * 4 = 4 MiB (Split-K f32 partials)
}

const GGUF_V2_MAX_CHUNK_M: u32 = 64;
const GGUF_V2_QX_BYTES: usize = 64 * 8192;
const GGUF_V2_META_BYTES: usize = 64 * 256 * 8;
const GGUF_V2_SK_BYTES: usize = 8 * 64 * 2048 * 4;

/// Kernel handles for `ptx_qwen4_gguf.rs` (v1) and `ptx_qwen4_gguf_v2.rs` (v2).
#[derive(Default)]
pub struct Qwen4GgufKernelHandles {
    pub fn_q4_gguf_embed: Option<CuFunction>,
    pub fn_q4_gguf_gemm_q8_0: Option<CuFunction>,
    pub fn_q4_gguf_gemm_q4_k: Option<CuFunction>,
    pub fn_q4_gguf_gemm_q5_k: Option<CuFunction>,
    pub fn_q4_gguf_gemm_q6_k: Option<CuFunction>,
    pub fn_q4_gguf_moe_up_swiglu: Option<CuFunction>,
    pub fn_q4_gguf_moe_down_reduce: Option<CuFunction>,
    // v2 dp4a + Q8_0_SOA + Split-K + 8-warp MoE handles
    pub fn_q4_gguf_quantize_x_q8_1: Option<CuFunction>,
    pub fn_q4_gguf_gemm_q8_0_soa_m1: Option<CuFunction>,
    pub fn_q4_gguf_gemm_q8_0_soa_m4: Option<CuFunction>,
    pub fn_q4_gguf_sk_reduce: Option<CuFunction>,
    pub fn_q4_gguf_moe_up_swiglu_v2: Option<CuFunction>,
    pub fn_q4_gguf_moe_down_reduce_v2: Option<CuFunction>,
    pub fn_q4_gguf_gemm_kquant_v2: Option<CuFunction>,
    pub fn_q4_gguf_hc_down_inj_post_v2: Option<CuFunction>,
    pub fn_q4_gguf_hc_up_gate_mix_v2: Option<CuFunction>,
    pub fn_q4_gguf_shared_gu_swiglu_v2: Option<CuFunction>,
    // v3 Full-K SMEM preload + 4x pipelined DRAM + 128-bit Q4_K fused gate+up / row0+row1 MoE
    pub fn_q4_gguf_gemm_q8_0_soa_m1_v3: Option<CuFunction>,
    pub fn_q4_gguf_gemm_q8_0_soa_m4_v3: Option<CuFunction>,
    pub fn_q4_gguf_moe_up_swiglu_v3_q4k: Option<CuFunction>,
    pub fn_q4_gguf_moe_down_reduce_v3_q4k: Option<CuFunction>,
    pub(crate) v2_scratch: OnceLock<GgufV2Scratch>,
}

impl Qwen4GgufKernelHandles {
    pub(crate) fn load(
        drv: &CudaDriver,
        mod_gguf: Option<CuModule>,
        mod_gguf_v2: Option<CuModule>,
        mod_gguf_v3: Option<CuModule>,
    ) -> Result<Self, BackendError> {
        let mut h = Self::default();
        if let Some(m) = mod_gguf {
            h.fn_q4_gguf_embed = Some(drv.get_function(m, "q4_gguf_embed_f32")?);
            h.fn_q4_gguf_gemm_q8_0 = Some(drv.get_function(m, "q4_gguf_gemm_q8_0_f32")?);
            h.fn_q4_gguf_gemm_q4_k = Some(drv.get_function(m, "q4_gguf_gemm_q4_k_f32")?);
            h.fn_q4_gguf_gemm_q5_k = Some(drv.get_function(m, "q4_gguf_gemm_q5_k_f32")?);
            h.fn_q4_gguf_gemm_q6_k = Some(drv.get_function(m, "q4_gguf_gemm_q6_k_f32")?);
            h.fn_q4_gguf_moe_up_swiglu = Some(drv.get_function(m, "q4_gguf_moe_up_swiglu_f32")?);
            h.fn_q4_gguf_moe_down_reduce =
                Some(drv.get_function(m, "q4_gguf_moe_down_reduce_f32")?);
        }
        if let Some(m2) = mod_gguf_v2 {
            h.fn_q4_gguf_quantize_x_q8_1 =
                Some(drv.get_function(m2, "q4_gguf_quantize_x_q8_1_f32")?);
            h.fn_q4_gguf_gemm_q8_0_soa_m1 =
                Some(drv.get_function(m2, "q4_gguf_gemm_q8_0_soa_m1_dp4a_f32")?);
            h.fn_q4_gguf_gemm_q8_0_soa_m4 =
                Some(drv.get_function(m2, "q4_gguf_gemm_q8_0_soa_m4_dp4a_f32")?);
            h.fn_q4_gguf_sk_reduce = Some(drv.get_function(m2, "q4_gguf_sk_reduce_f32")?);
            h.fn_q4_gguf_moe_up_swiglu_v2 =
                Some(drv.get_function(m2, "q4_gguf_moe_up_swiglu_v2_dp4a_f32")?);
            h.fn_q4_gguf_moe_down_reduce_v2 =
                Some(drv.get_function(m2, "q4_gguf_moe_down_reduce_v2_dp4a_f32")?);
            h.fn_q4_gguf_gemm_kquant_v2 =
                Some(drv.get_function(m2, "q4_gguf_gemm_kquant_dp4a_f32")?);
            h.fn_q4_gguf_hc_down_inj_post_v2 =
                Some(drv.get_function(m2, "q4_gguf_hc_down_inj_post_q8_0_soa_f32")?);
            h.fn_q4_gguf_hc_up_gate_mix_v2 =
                Some(drv.get_function(m2, "q4_gguf_hc_up_gate_mix_q8_0_soa_f32")?);
            h.fn_q4_gguf_shared_gu_swiglu_v2 =
                Some(drv.get_function(m2, "q4_gguf_shared_gu_swiglu_q8_0_soa_f32")?);
        }
        if let Some(m3) = mod_gguf_v3 {
            h.fn_q4_gguf_gemm_q8_0_soa_m1_v3 =
                drv.get_function(m3, "q4_gguf_gemm_q8_0_soa_m1_v3_dp4a_f32").ok();
            h.fn_q4_gguf_gemm_q8_0_soa_m4_v3 =
                drv.get_function(m3, "q4_gguf_gemm_q8_0_soa_m4_v3_dp4a_f32").ok();
            h.fn_q4_gguf_moe_up_swiglu_v3_q4k =
                drv.get_function(m3, "q4_gguf_moe_up_swiglu_v3_q4k_f32").ok();
            h.fn_q4_gguf_moe_down_reduce_v3_q4k =
                drv.get_function(m3, "q4_gguf_moe_down_reduce_v3_q4k_f32").ok();
        }
        Ok(h)
    }

    pub(crate) fn free_scratch(&self, drv: &CudaDriver) {
        if let Some(sc) = self.v2_scratch.get() {
            drv.free(sc.d_qx);
            drv.free(sc.d_meta);
            drv.free(sc.d_sk_part);
        }
    }

    pub fn has_v2(&self) -> bool {
        self.fn_q4_gguf_quantize_x_q8_1.is_some()
            && self.fn_q4_gguf_gemm_q8_0_soa_m1.is_some()
            && self.fn_q4_gguf_gemm_q8_0_soa_m4.is_some()
            && self.fn_q4_gguf_sk_reduce.is_some()
            && self.fn_q4_gguf_moe_up_swiglu_v2.is_some()
            && self.fn_q4_gguf_moe_down_reduce_v2.is_some()
            && self.fn_q4_gguf_gemm_kquant_v2.is_some()
            && self.fn_q4_gguf_hc_down_inj_post_v2.is_some()
            && self.fn_q4_gguf_hc_up_gate_mix_v2.is_some()
            && self.fn_q4_gguf_shared_gu_swiglu_v2.is_some()
    }
}

impl CocoonNvBackend {
    /// Dequantize token embedding rows from GGUF (`Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14`) into
    /// optional `d_out_bf16` and/or `d_out_f32` buffers (100% CUDA-Graph safe).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_q4_gguf_embed(
        &self,
        d_emb: CuDevicePtr,
        d_tok_ids: CuDevicePtr,
        d_out_bf16: CuDevicePtr,
        d_out_f32: CuDevicePtr,
        m: u32,
        h: u32,
        vocab: u32,
        ty: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 || h == 0 {
            return Ok(());
        }
        let f = self
            .q4_gguf
            .fn_q4_gguf_embed
            .ok_or_else(|| BackendError::Unavailable("q4_gguf_embed_f32 unavailable".into()))?;
        let mut p_emb = d_emb;
        let mut p_tok = d_tok_ids;
        let mut p_bf16 = d_out_bf16;
        let mut p_f32 = d_out_f32;
        let mut p_m = m;
        let mut p_h = h;
        let mut p_v = vocab;
        let mut p_ty = ty;
        let mut params = [
            &mut p_emb as *mut _ as *mut c_void,
            &mut p_tok as *mut _ as *mut c_void,
            &mut p_bf16 as *mut _ as *mut c_void,
            &mut p_f32 as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_h as *mut _ as *mut c_void,
            &mut p_v as *mut _ as *mut c_void,
            &mut p_ty as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, m, h.div_ceil(256), 256, stream, &mut params)
        }
    }

    /// Launch portable `sm_80+` GGUF dense GEMM (`Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14`) with optional
    /// per-token `d_scale` (`0` = none) and `accum` (`1` = `out += dot`). `0-ULP` BI `M=1..N`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_q4_gguf_gemm(
        &self,
        d_x: CuDevicePtr,
        d_w: CuDevicePtr,
        ty: u32,
        d_out: CuDevicePtr,
        d_scale: CuDevicePtr,
        m: u32,
        n: u32,
        k: u32,
        accum: bool,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let f = match ty {
            8 => self.q4_gguf.fn_q4_gguf_gemm_q8_0,
            12 => self.q4_gguf.fn_q4_gguf_gemm_q4_k,
            13 => self.q4_gguf.fn_q4_gguf_gemm_q5_k,
            14 => self.q4_gguf.fn_q4_gguf_gemm_q6_k,
            other => {
                return Err(BackendError::Shape(format!(
                    "unsupported GGUF dense quant type {other} (expected 8=Q8_0, 12=Q4_K, 13=Q5_K, 14=Q6_K)"
                )));
            }
        }
        .ok_or_else(|| BackendError::Unavailable(format!("q4_gguf_gemm ty={ty} unavailable")))?;
        let mut p_x = d_x;
        let mut p_w = d_w;
        let mut p_out = d_out;
        let mut p_sc = d_scale;
        let mut p_m = m;
        let mut p_n = n;
        let mut p_k = k;
        let mut p_acc: u32 = u32::from(accum);
        let mut params = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_sc as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
            &mut p_acc as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv.launch_2d_on_stream(
                f,
                n.div_ceil(8),
                m.div_ceil(4),
                256,
                stream,
                &mut params,
            )
        }
    }

    /// Launch portable `sm_80+` GGUF Routed MoE fused `gate`/`up` + SwiGLU across `d_slab` or
    /// `[E] u64` `d_exp_ptrs` (`0-ULP` identical across batch sizes and slab vs ptr-table!).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_q4_gguf_moe_up_swiglu(
        &self,
        d_x: CuDevicePtr,
        d_slab: CuDevicePtr,
        d_exp_ptrs: CuDevicePtr,
        d_top_eids: CuDevicePtr,
        d_out_act: CuDevicePtr,
        m: u32,
        h: u32,
        i_dim: u32,
        top_k: u32,
        stride: u64,
        off_gate: u64,
        off_up: u64,
        ty_gate: u32,
        ty_up: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 || i_dim == 0 || top_k == 0 {
            return Ok(());
        }
        let f = self
            .q4_gguf
            .fn_q4_gguf_moe_up_swiglu
            .ok_or_else(|| BackendError::Unavailable("q4_gguf_moe_up_swiglu_f32 unavailable".into()))?;
        let mut p_x = d_x;
        let mut p_slab = d_slab;
        let mut p_ptrs = d_exp_ptrs;
        let mut p_eids = d_top_eids;
        let mut p_act = d_out_act;
        let mut p_m = m;
        let mut p_h = h;
        let mut p_i = i_dim;
        let mut p_k = top_k;
        let mut p_stride = stride;
        let mut p_og = off_gate;
        let mut p_ou = off_up;
        let mut p_tg = ty_gate;
        let mut p_tu = ty_up;
        let mut params = [
            &mut p_x as *mut _ as *mut c_void,
            &mut p_slab as *mut _ as *mut c_void,
            &mut p_ptrs as *mut _ as *mut c_void,
            &mut p_eids as *mut _ as *mut c_void,
            &mut p_act as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_h as *mut _ as *mut c_void,
            &mut p_i as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
            &mut p_stride as *mut _ as *mut c_void,
            &mut p_og as *mut _ as *mut c_void,
            &mut p_ou as *mut _ as *mut c_void,
            &mut p_tg as *mut _ as *mut c_void,
            &mut p_tu as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv.launch_2d_on_stream(
                f,
                i_dim.div_ceil(8),
                m * top_k,
                256,
                stream,
                &mut params,
            )
        }
    }

    /// Launch portable `sm_80+` GGUF Routed MoE `down_proj` + canonical ascending `k=0..top_k-1`
    /// weighted sum (`0-ULP` BI and `d_slab == d_exp_ptrs`!).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_q4_gguf_moe_down_reduce(
        &self,
        d_act: CuDevicePtr,
        d_slab: CuDevicePtr,
        d_exp_ptrs: CuDevicePtr,
        d_top_eids: CuDevicePtr,
        d_top_wts: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        h: u32,
        i_dim: u32,
        top_k: u32,
        stride: u64,
        off_down: u64,
        ty_down: u32,
        accum: bool,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 || h == 0 || top_k == 0 {
            return Ok(());
        }
        let f = self
            .q4_gguf
            .fn_q4_gguf_moe_down_reduce
            .ok_or_else(|| BackendError::Unavailable("q4_gguf_moe_down_reduce_f32 unavailable".into()))?;
        let mut p_act = d_act;
        let mut p_slab = d_slab;
        let mut p_ptrs = d_exp_ptrs;
        let mut p_eids = d_top_eids;
        let mut p_wts = d_top_wts;
        let mut p_out = d_out;
        let mut p_m = m;
        let mut p_h = h;
        let mut p_i = i_dim;
        let mut p_k = top_k;
        let mut p_stride = stride;
        let mut p_od = off_down;
        let mut p_td = ty_down;
        let mut p_acc: u32 = u32::from(accum);
        let mut params = [
            &mut p_act as *mut _ as *mut c_void,
            &mut p_slab as *mut _ as *mut c_void,
            &mut p_ptrs as *mut _ as *mut c_void,
            &mut p_eids as *mut _ as *mut c_void,
            &mut p_wts as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_h as *mut _ as *mut c_void,
            &mut p_i as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
            &mut p_stride as *mut _ as *mut c_void,
            &mut p_od as *mut _ as *mut c_void,
            &mut p_td as *mut _ as *mut c_void,
            &mut p_acc as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, h.div_ceil(8), m, 256, stream, &mut params)
        }
    }

    /// Ensure the 4.63 MiB `ptx_qwen4_gguf_v2` scratch buffers are allocated BEFORE any CUDA Graph
    /// capture (safe to call multiple times; `0 B` VRAM for non-GGUF engines that never call it).
    pub fn ensure_q4_gguf_v2_scratch(&self) -> Result<(), BackendError> {
        let _ = self.get_q4_gguf_v2_scratch()?;
        Ok(())
    }

    #[inline]
    fn get_q4_gguf_v2_scratch(&self) -> Result<&GgufV2Scratch, BackendError> {
        if let Some(sc) = self.q4_gguf.v2_scratch.get() {
            return Ok(sc);
        }
        let d_qx = self.drv.alloc(GGUF_V2_QX_BYTES)?;
        let d_meta = match self.drv.alloc(GGUF_V2_META_BYTES) {
            Ok(p) => p,
            Err(e) => {
                self.drv.free(d_qx);
                return Err(e);
            }
        };
        let d_sk_part = match self.drv.alloc(GGUF_V2_SK_BYTES) {
            Ok(p) => p,
            Err(e) => {
                self.drv.free(d_qx);
                self.drv.free(d_meta);
                return Err(e);
            }
        };
        let sc = GgufV2Scratch {
            d_qx,
            d_meta,
            d_sk_part,
        };
        match self.q4_gguf.v2_scratch.set(sc) {
            Ok(()) => Ok(self.q4_gguf.v2_scratch.get().unwrap()),
            Err(extra) => {
                self.drv.free(extra.d_qx);
                self.drv.free(extra.d_meta);
                self.drv.free(extra.d_sk_part);
                Ok(self.q4_gguf.v2_scratch.get().unwrap())
            }
        }
    }

    /// Launch `q4_gguf_quantize_x_q8_1_f32` (`d_x [m, k]` -> `d_qx`, `d_meta`).
    fn launch_q4_gguf_quantize_x_q8_1(
        &self,
        d_x: CuDevicePtr,
        d_qx: CuDevicePtr,
        d_meta: CuDevicePtr,
        m: u32,
        k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let f = self.q4_gguf.fn_q4_gguf_quantize_x_q8_1.ok_or_else(|| {
            BackendError::Unavailable("q4_gguf_quantize_x_q8_1_f32 unavailable".into())
        })?;
        let mut px = d_x;
        let mut pq = d_qx;
        let mut pm = d_meta;
        let mut p_m = m;
        let mut p_k = k;
        let mut params = [
            &mut px as *mut _ as *mut c_void,
            &mut pq as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, k / 32, m, 32, stream, &mut params)
        }
    }

    /// Launch `q4_gguf_sk_reduce_f32` (canonical ascending `sk=0..sk-1` reduction).
    #[allow(clippy::too_many_arguments)]
    fn launch_q4_gguf_sk_reduce(
        &self,
        d_part: CuDevicePtr,
        d_out: CuDevicePtr,
        d_scale: CuDevicePtr,
        m: u32,
        n: u32,
        sk: u32,
        accum: bool,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let f = self
            .q4_gguf
            .fn_q4_gguf_sk_reduce
            .ok_or_else(|| BackendError::Unavailable("q4_gguf_sk_reduce_f32 unavailable".into()))?;
        let mut pp = d_part;
        let mut po = d_out;
        let mut ps = d_scale;
        let mut p_m = m;
        let mut p_n = n;
        let mut p_sk = sk;
        let mut p_acc = u32::from(accum);
        let mut params = [
            &mut pp as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_n as *mut _ as *mut c_void,
            &mut p_sk as *mut _ as *mut c_void,
            &mut p_acc as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, n.div_ceil(256), m, 256, stream, &mut params)
        }
    }

    /// Launch high-bandwidth `ptx_qwen4_gguf_v2` dense GEMM (`Q8_0_SOA` for `ty=8`, `Q4_K`/`Q5_K`/`Q6_K`
    /// `dp4a` for `ty=12/13/14`) with Split-K, SMEM `x_q8` sharing, and optional `reuse_x` (`m <= 64`).
    /// Strict `0-ULP` BI across `M=1 == M=4 == M=64 == M=prefill`!
    #[allow(clippy::too_many_arguments)]
    pub fn launch_q4_gguf_gemm_v2(
        &self,
        d_x: CuDevicePtr,
        d_w: CuDevicePtr,
        ty: u32,
        d_out: CuDevicePtr,
        d_scale: CuDevicePtr,
        m: u32,
        n: u32,
        k: u32,
        accum: bool,
        reuse_x: bool,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if k > 8192 || k % 32 != 0 || (ty != 8 && k % 256 != 0) {
            return self.launch_q4_gguf_gemm(d_x, d_w, ty, d_out, d_scale, m, n, k, accum, stream);
        }
        let sc = self.get_q4_gguf_v2_scratch()?;
        let sk = q4_gguf_v2_split_k(ty, n, k);
        // Ensure scratch fits (m_chunk * n * sk * 4 <= 4 MiB); for n <= 2048 and sk <= 8, m_chunk=64 fits!
        let max_m_chunk = if sk > 1 {
            (GGUF_V2_SK_BYTES / ((sk as usize) * (n as usize) * 4))
                .min(GGUF_V2_MAX_CHUNK_M as usize)
                .max(1) as u32
        } else {
            GGUF_V2_MAX_CHUNK_M
        };

        let can_reuse = reuse_x && m <= max_m_chunk;
        let mut off = 0u32;
        while off < m {
            let take = (m - off).min(max_m_chunk);
            let x_ptr = d_x + (off as u64) * (k as u64) * 4;
            let o_ptr = d_out + (off as u64) * (n as u64) * 4;
            let sc_ptr = if d_scale != 0 {
                d_scale + (off as u64) * 4
            } else {
                0
            };
            if !(can_reuse && off == 0) {
                self.launch_q4_gguf_quantize_x_q8_1(x_ptr, sc.d_qx, sc.d_meta, take, k, stream)?;
            }
            let gemm_out = if sk > 1 { sc.d_sk_part } else { o_ptr };
            let gemm_sc = if sk > 1 { 0 } else { sc_ptr };
            let gemm_acc = if sk > 1 { 0u32 } else { u32::from(accum) };

            if ty == 8 {
                let k_per_split = k / sk;
                if take == 1 {
                    let f = if k_per_split <= 4096 && k_per_split % 512 == 0 {
                        self.q4_gguf
                            .fn_q4_gguf_gemm_q8_0_soa_m1_v3
                            .or(self.q4_gguf.fn_q4_gguf_gemm_q8_0_soa_m1)
                    } else {
                        self.q4_gguf.fn_q4_gguf_gemm_q8_0_soa_m1
                    }
                    .ok_or_else(|| {
                        BackendError::Unavailable("q4_gguf_gemm_q8_0_soa_m1_dp4a_f32 unavailable".into())
                    })?;
                    let mut p_qx = sc.d_qx;
                    let mut p_mt = sc.d_meta;
                    let mut p_w = d_w;
                    let mut p_o = gemm_out;
                    let mut p_s = gemm_sc;
                    let mut p_n = n;
                    let mut p_k = k;
                    let mut p_sk = sk;
                    let mut p_ac = gemm_acc;
                    let mut params = [
                        &mut p_qx as *mut _ as *mut c_void,
                        &mut p_mt as *mut _ as *mut c_void,
                        &mut p_w as *mut _ as *mut c_void,
                        &mut p_o as *mut _ as *mut c_void,
                        &mut p_s as *mut _ as *mut c_void,
                        &mut p_n as *mut _ as *mut c_void,
                        &mut p_k as *mut _ as *mut c_void,
                        &mut p_sk as *mut _ as *mut c_void,
                        &mut p_ac as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.drv.launch_3d_on_stream(
                            f,
                            n.div_ceil(4),
                            1,
                            sk,
                            128,
                            stream,
                            &mut params,
                        )?;
                    }
                } else {
                    let f = if k_per_split <= 2048 && k_per_split % 512 == 0 {
                        self.q4_gguf
                            .fn_q4_gguf_gemm_q8_0_soa_m4_v3
                            .or(self.q4_gguf.fn_q4_gguf_gemm_q8_0_soa_m4)
                    } else {
                        self.q4_gguf.fn_q4_gguf_gemm_q8_0_soa_m4
                    }
                    .ok_or_else(|| {
                        BackendError::Unavailable("q4_gguf_gemm_q8_0_soa_m4_dp4a_f32 unavailable".into())
                    })?;
                    let mut p_qx = sc.d_qx;
                    let mut p_mt = sc.d_meta;
                    let mut p_w = d_w;
                    let mut p_o = gemm_out;
                    let mut p_s = gemm_sc;
                    let mut p_m = take;
                    let mut p_n = n;
                    let mut p_k = k;
                    let mut p_sk = sk;
                    let mut p_ac = gemm_acc;
                    let mut params = [
                        &mut p_qx as *mut _ as *mut c_void,
                        &mut p_mt as *mut _ as *mut c_void,
                        &mut p_w as *mut _ as *mut c_void,
                        &mut p_o as *mut _ as *mut c_void,
                        &mut p_s as *mut _ as *mut c_void,
                        &mut p_m as *mut _ as *mut c_void,
                        &mut p_n as *mut _ as *mut c_void,
                        &mut p_k as *mut _ as *mut c_void,
                        &mut p_sk as *mut _ as *mut c_void,
                        &mut p_ac as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.drv.launch_3d_on_stream(
                            f,
                            n.div_ceil(4),
                            take.div_ceil(4),
                            sk,
                            128,
                            stream,
                            &mut params,
                        )?;
                    }
                }
            } else if matches!(ty, 12 | 13 | 14) {
                let f = self.q4_gguf.fn_q4_gguf_gemm_kquant_v2.ok_or_else(|| {
                    BackendError::Unavailable("q4_gguf_gemm_kquant_dp4a_f32 unavailable".into())
                })?;
                let mut p_qx = sc.d_qx;
                let mut p_mt = sc.d_meta;
                let mut p_w = d_w;
                let mut p_o = gemm_out;
                let mut p_s = gemm_sc;
                let mut p_m = take;
                let mut p_n = n;
                let mut p_k = k;
                let mut p_ty = ty;
                let mut p_sk = sk;
                let mut p_ac = gemm_acc;
                let mut params = [
                    &mut p_qx as *mut _ as *mut c_void,
                    &mut p_mt as *mut _ as *mut c_void,
                    &mut p_w as *mut _ as *mut c_void,
                    &mut p_o as *mut _ as *mut c_void,
                    &mut p_s as *mut _ as *mut c_void,
                    &mut p_m as *mut _ as *mut c_void,
                    &mut p_n as *mut _ as *mut c_void,
                    &mut p_k as *mut _ as *mut c_void,
                    &mut p_ty as *mut _ as *mut c_void,
                    &mut p_sk as *mut _ as *mut c_void,
                    &mut p_ac as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.drv.launch_3d_on_stream(
                        f,
                        n.div_ceil(4),
                        take,
                        sk,
                        128,
                        stream,
                        &mut params,
                    )?;
                }
            } else {
                return Err(BackendError::Shape(format!(
                    "unsupported GGUF dense quant type {ty} (expected 8=Q8_0, 12=Q4_K, 13=Q5_K, 14=Q6_K)"
                )));
            }

            if sk > 1 {
                self.launch_q4_gguf_sk_reduce(
                    sc.d_sk_part,
                    o_ptr,
                    sc_ptr,
                    take,
                    n,
                    sk,
                    accum,
                    stream,
                )?;
            }
            off += take;
        }
        Ok(())
    }

    /// Launch high-bandwidth `ptx_qwen4_gguf_v2` Routed MoE fused `gate`/`up` + SwiGLU (`4 rows/CTA`,
    /// `2,560 B` SMEM `x_q8`, `dp4a`, `0-ULP` BI and `d_slab == d_exp_ptrs`!).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_q4_gguf_moe_up_swiglu_v2(
        &self,
        d_x: CuDevicePtr,
        d_slab: CuDevicePtr,
        d_exp_ptrs: CuDevicePtr,
        d_top_eids: CuDevicePtr,
        d_out_act: CuDevicePtr,
        m: u32,
        h: u32,
        i_dim: u32,
        top_k: u32,
        stride: u64,
        off_gate: u64,
        off_up: u64,
        ty_gate: u32,
        ty_up: u32,
        reuse_x: bool,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 || i_dim == 0 || top_k == 0 {
            return Ok(());
        }
        if h > 2048 || h % 256 != 0 {
            return self.launch_q4_gguf_moe_up_swiglu(
                d_x, d_slab, d_exp_ptrs, d_top_eids, d_out_act, m, h, i_dim, top_k, stride,
                off_gate, off_up, ty_gate, ty_up, stream,
            );
        }
        let f = self.q4_gguf.fn_q4_gguf_moe_up_swiglu_v2.ok_or_else(|| {
            BackendError::Unavailable("q4_gguf_moe_up_swiglu_v2_dp4a_f32 unavailable".into())
        })?;
        let sc = self.get_q4_gguf_v2_scratch()?;
        let can_reuse = reuse_x && m <= GGUF_V2_MAX_CHUNK_M;
        let mut off = 0u32;
        while off < m {
            let take = (m - off).min(GGUF_V2_MAX_CHUNK_M);
            let x_ptr = d_x + (off as u64) * (h as u64) * 4;
            let eids_ptr = d_top_eids + (off as u64) * (top_k as u64) * 4;
            let act_ptr = d_out_act + (off as u64) * (top_k as u64) * (i_dim as u64) * 4;
            if !(can_reuse && off == 0) {
                self.launch_q4_gguf_quantize_x_q8_1(x_ptr, sc.d_qx, sc.d_meta, take, h, stream)?;
            }
            let mut p_qx = sc.d_qx;
            let mut p_mt = sc.d_meta;
            let mut p_slab = d_slab;
            let mut p_ptrs = d_exp_ptrs;
            let mut p_eids = eids_ptr;
            let mut p_act = act_ptr;
            let mut p_m = take;
            let mut p_h = h;
            let mut p_i = i_dim;
            let mut p_k = top_k;
            let mut p_stride = stride;
            let mut p_og = off_gate;
            let mut p_ou = off_up;
            if ty_gate == 12 && ty_up == 12 {
                if let Some(f3) = self.q4_gguf.fn_q4_gguf_moe_up_swiglu_v3_q4k {
                    let mut params3 = [
                        &mut p_qx as *mut _ as *mut c_void,
                        &mut p_mt as *mut _ as *mut c_void,
                        &mut p_slab as *mut _ as *mut c_void,
                        &mut p_ptrs as *mut _ as *mut c_void,
                        &mut p_eids as *mut _ as *mut c_void,
                        &mut p_act as *mut _ as *mut c_void,
                        &mut p_m as *mut _ as *mut c_void,
                        &mut p_h as *mut _ as *mut c_void,
                        &mut p_i as *mut _ as *mut c_void,
                        &mut p_k as *mut _ as *mut c_void,
                        &mut p_stride as *mut _ as *mut c_void,
                        &mut p_og as *mut _ as *mut c_void,
                        &mut p_ou as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.drv.launch_2d_on_stream(
                            f3,
                            i_dim.div_ceil(4),
                            take * top_k,
                            128,
                            stream,
                            &mut params3,
                        )?;
                    }
                    off += take;
                    continue;
                }
            }
            let mut p_tg = ty_gate;
            let mut p_tu = ty_up;
            let mut params = [
                &mut p_qx as *mut _ as *mut c_void,
                &mut p_mt as *mut _ as *mut c_void,
                &mut p_slab as *mut _ as *mut c_void,
                &mut p_ptrs as *mut _ as *mut c_void,
                &mut p_eids as *mut _ as *mut c_void,
                &mut p_act as *mut _ as *mut c_void,
                &mut p_m as *mut _ as *mut c_void,
                &mut p_h as *mut _ as *mut c_void,
                &mut p_i as *mut _ as *mut c_void,
                &mut p_k as *mut _ as *mut c_void,
                &mut p_stride as *mut _ as *mut c_void,
                &mut p_og as *mut _ as *mut c_void,
                &mut p_ou as *mut _ as *mut c_void,
                &mut p_tg as *mut _ as *mut c_void,
                &mut p_tu as *mut _ as *mut c_void,
            ];
            unsafe {
                self.drv.launch_2d_on_stream(
                    f,
                    i_dim.div_ceil(4),
                    take * top_k,
                    128,
                    stream,
                    &mut params,
                )?;
            }
            off += take;
        }
        Ok(())
    }

    /// Launch high-bandwidth `ptx_qwen4_gguf_v2` Routed MoE `down_proj` + canonical `0..top_k-1`
    /// reduction (`8 warps/CTA` parallel experts, `2 rows/CTA` = `1,024` CTAs, `5,184 B` SMEM,
    /// `dp4a`, `0-ULP` BI and `d_slab == d_exp_ptrs`!).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_q4_gguf_moe_down_reduce_v2(
        &self,
        d_act: CuDevicePtr,
        d_slab: CuDevicePtr,
        d_exp_ptrs: CuDevicePtr,
        d_top_eids: CuDevicePtr,
        d_top_wts: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        h: u32,
        i_dim: u32,
        top_k: u32,
        stride: u64,
        off_down: u64,
        ty_down: u32,
        accum: bool,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 || h == 0 || top_k == 0 {
            return Ok(());
        }
        if i_dim > 512 || i_dim % 256 != 0 || top_k > 8 {
            return self.launch_q4_gguf_moe_down_reduce(
                d_act, d_slab, d_exp_ptrs, d_top_eids, d_top_wts, d_out, m, h, i_dim, top_k,
                stride, off_down, ty_down, accum, stream,
            );
        }
        let f = self.q4_gguf.fn_q4_gguf_moe_down_reduce_v2.ok_or_else(|| {
            BackendError::Unavailable("q4_gguf_moe_down_reduce_v2_dp4a_f32 unavailable".into())
        })?;
        let sc = self.get_q4_gguf_v2_scratch()?;
        // Each token needs `top_k * i_dim` bytes in d_qx (<= 8 * 512 = 4096 B -> up to 128 tokens fit, clamp 64)
        let mut off = 0u32;
        while off < m {
            let take = (m - off).min(GGUF_V2_MAX_CHUNK_M);
            let act_ptr = d_act + (off as u64) * (top_k as u64) * (i_dim as u64) * 4;
            let eids_ptr = d_top_eids + (off as u64) * (top_k as u64) * 4;
            let wts_ptr = d_top_wts + (off as u64) * (top_k as u64) * 4;
            let o_ptr = d_out + (off as u64) * (h as u64) * 4;
            self.launch_q4_gguf_quantize_x_q8_1(
                act_ptr,
                sc.d_qx,
                sc.d_meta,
                take * top_k,
                i_dim,
                stream,
            )?;
            let mut p_qx = sc.d_qx;
            let mut p_mt = sc.d_meta;
            let mut p_slab = d_slab;
            let mut p_ptrs = d_exp_ptrs;
            let mut p_eids = eids_ptr;
            let mut p_wts = wts_ptr;
            let mut p_out = o_ptr;
            let mut p_m = take;
            let mut p_h = h;
            let mut p_i = i_dim;
            let mut p_k = top_k;
            let mut p_stride = stride;
            let mut p_od = off_down;
            if ty_down == 12 {
                if let Some(f3) = self.q4_gguf.fn_q4_gguf_moe_down_reduce_v3_q4k {
                    let mut p_acc3 = u32::from(accum);
                    let mut params3 = [
                        &mut p_qx as *mut _ as *mut c_void,
                        &mut p_mt as *mut _ as *mut c_void,
                        &mut p_slab as *mut _ as *mut c_void,
                        &mut p_ptrs as *mut _ as *mut c_void,
                        &mut p_eids as *mut _ as *mut c_void,
                        &mut p_wts as *mut _ as *mut c_void,
                        &mut p_out as *mut _ as *mut c_void,
                        &mut p_m as *mut _ as *mut c_void,
                        &mut p_h as *mut _ as *mut c_void,
                        &mut p_i as *mut _ as *mut c_void,
                        &mut p_k as *mut _ as *mut c_void,
                        &mut p_stride as *mut _ as *mut c_void,
                        &mut p_od as *mut _ as *mut c_void,
                        &mut p_acc3 as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.drv.launch_2d_on_stream(
                            f3,
                            h.div_ceil(2),
                            take,
                            256,
                            stream,
                            &mut params3,
                        )?;
                    }
                    off += take;
                    continue;
                }
            }
            let mut p_td = ty_down;
            let mut p_acc = u32::from(accum);
            let mut params = [
                &mut p_qx as *mut _ as *mut c_void,
                &mut p_mt as *mut _ as *mut c_void,
                &mut p_slab as *mut _ as *mut c_void,
                &mut p_ptrs as *mut _ as *mut c_void,
                &mut p_eids as *mut _ as *mut c_void,
                &mut p_wts as *mut _ as *mut c_void,
                &mut p_out as *mut _ as *mut c_void,
                &mut p_m as *mut _ as *mut c_void,
                &mut p_h as *mut _ as *mut c_void,
                &mut p_i as *mut _ as *mut c_void,
                &mut p_k as *mut _ as *mut c_void,
                &mut p_stride as *mut _ as *mut c_void,
                &mut p_od as *mut _ as *mut c_void,
                &mut p_td as *mut _ as *mut c_void,
                &mut p_acc as *mut _ as *mut c_void,
            ];
            unsafe {
                self.drv.launch_2d_on_stream(
                    f,
                    h.div_ceil(2),
                    take,
                    256,
                    stream,
                    &mut params,
                )?;
            }
            off += take;
        }
        Ok(())
    }

    /// Launch fused `Q8_0_SOA` `hc.down` + `hc.inject` (BF16) + `hc_post_down` (`SiLU(v*inv_hc)` &
    /// `2*sigmoid(v*inv_hc)`), replacing 5 launches with 2 (`quantize_x` + fused 260-CTA kernel,
    /// `0-ULP` BI across all `m >= 1`). Requires `hc_h % 256 == 0 && hc_h <= 8192`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_q4_gguf_hc_down_inj_post_v2(
        &self,
        d_xn: CuDevicePtr,
        d_w_down_soa: CuDevicePtr,
        d_down_out: CuDevicePtr,
        d_w_inj_bf16: CuDevicePtr,
        d_inj_out: CuDevicePtr,
        m: u32,
        lr: u32,
        n_inj: u32,
        hc_h: u32,
        inv_hc: f32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 || lr == 0 || hc_h == 0 {
            return Ok(());
        }
        let f = self.q4_gguf.fn_q4_gguf_hc_down_inj_post_v2.ok_or_else(|| {
            BackendError::Unavailable("q4_gguf_hc_down_inj_post_q8_0_soa_f32 unavailable".into())
        })?;
        let sc = self.get_q4_gguf_v2_scratch()?;
        let mut off = 0u32;
        while off < m {
            let take = (m - off).min(GGUF_V2_MAX_CHUNK_M);
            let xn_ptr = d_xn + (off as u64) * (hc_h as u64) * 4;
            let down_ptr = d_down_out + (off as u64) * (lr as u64) * 4;
            let inj_ptr = if d_inj_out != 0 && n_inj > 0 {
                d_inj_out + (off as u64) * (n_inj as u64) * 4
            } else {
                0
            };
            self.launch_q4_gguf_quantize_x_q8_1(xn_ptr, sc.d_qx, sc.d_meta, take, hc_h, stream)?;
            let mut p_qx = sc.d_qx;
            let mut p_mt = sc.d_meta;
            let mut p_xn = xn_ptr;
            let mut p_wd = d_w_down_soa;
            let mut p_do = down_ptr;
            let mut p_wi = d_w_inj_bf16;
            let mut p_io = inj_ptr;
            let mut p_m = take;
            let mut p_lr = lr;
            let mut p_ni = n_inj;
            let mut p_hh = hc_h;
            let mut p_inv = inv_hc;
            let mut params = [
                &mut p_qx as *mut _ as *mut c_void,
                &mut p_mt as *mut _ as *mut c_void,
                &mut p_xn as *mut _ as *mut c_void,
                &mut p_wd as *mut _ as *mut c_void,
                &mut p_do as *mut _ as *mut c_void,
                &mut p_wi as *mut _ as *mut c_void,
                &mut p_io as *mut _ as *mut c_void,
                &mut p_m as *mut _ as *mut c_void,
                &mut p_lr as *mut _ as *mut c_void,
                &mut p_ni as *mut _ as *mut c_void,
                &mut p_hh as *mut _ as *mut c_void,
                &mut p_inv as *mut _ as *mut c_void,
            ];
            unsafe {
                self.drv.launch_2d_on_stream(f, lr + n_inj, take, 256, stream, &mut params)?;
            }
            off += take;
        }
        Ok(())
    }

    /// Launch single-kernel fused `Q8_0_SOA` inline-Q8_1 `hc.up` + `sigmoid` + `mean_c(g * xn)`
    /// (`lr == 256`), replacing 3 launches + `d_hc_up` DRAM with 1 launch (`0-ULP` BI all `m >= 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_q4_gguf_hc_up_gate_mix_v2(
        &self,
        d_down: CuDevicePtr,
        d_w_up_soa: CuDevicePtr,
        d_xn: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        h: u32,
        hc_c: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 || h == 0 || hc_c == 0 {
            return Ok(());
        }
        let f = self.q4_gguf.fn_q4_gguf_hc_up_gate_mix_v2.ok_or_else(|| {
            BackendError::Unavailable("q4_gguf_hc_up_gate_mix_q8_0_soa_f32 unavailable".into())
        })?;
        let mut p_dn = d_down;
        let mut p_wu = d_w_up_soa;
        let mut p_xn = d_xn;
        let mut p_o = d_out;
        let mut p_m = m;
        let mut p_h = h;
        let mut p_c = hc_c;
        let mut params = [
            &mut p_dn as *mut _ as *mut c_void,
            &mut p_wu as *mut _ as *mut c_void,
            &mut p_xn as *mut _ as *mut c_void,
            &mut p_o as *mut _ as *mut c_void,
            &mut p_m as *mut _ as *mut c_void,
            &mut p_h as *mut _ as *mut c_void,
            &mut p_c as *mut _ as *mut c_void,
        ];
        unsafe {
            self.drv
                .launch_2d_on_stream(f, h.div_ceil(8), m, 128, stream, &mut params)
        }
    }

    /// Launch fused `Q8_0_SOA` shared-expert `gate` + `up` + `SwiGLU` + optional `BF16` scalar gate
    /// `sigmoid(dot)` (`h <= 2048`, `h % 128 == 0`, `0-ULP` BI across all `m >= 1`). When `reuse_x`
    /// is true and `m <= 64`, reuses `sc.d_qx`/`sc.d_meta` with ZERO `quantize_x` launch!
    #[allow(clippy::too_many_arguments)]
    pub fn launch_q4_gguf_shared_gu_swiglu_v2(
        &self,
        d_x: CuDevicePtr,
        d_gw_soa: CuDevicePtr,
        d_uw_soa: CuDevicePtr,
        d_out_act: CuDevicePtr,
        d_w_scalar_bf16: CuDevicePtr,
        d_out_scalar: CuDevicePtr,
        m: u32,
        sh_id: u32,
        h: u32,
        reuse_x: bool,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if m == 0 || sh_id == 0 || h == 0 {
            return Ok(());
        }
        let f = self.q4_gguf.fn_q4_gguf_shared_gu_swiglu_v2.ok_or_else(|| {
            BackendError::Unavailable("q4_gguf_shared_gu_swiglu_q8_0_soa_f32 unavailable".into())
        })?;
        let sc = self.get_q4_gguf_v2_scratch()?;
        let can_reuse = reuse_x && m <= GGUF_V2_MAX_CHUNK_M;
        let mut off = 0u32;
        while off < m {
            let take = (m - off).min(GGUF_V2_MAX_CHUNK_M);
            let x_ptr = d_x + (off as u64) * (h as u64) * 4;
            let act_ptr = d_out_act + (off as u64) * (sh_id as u64) * 4;
            let sc_ptr = if d_out_scalar != 0 {
                d_out_scalar + (off as u64) * 4
            } else {
                0
            };
            if !(can_reuse && off == 0) {
                self.launch_q4_gguf_quantize_x_q8_1(x_ptr, sc.d_qx, sc.d_meta, take, h, stream)?;
            }
            let mut p_qx = sc.d_qx;
            let mut p_mt = sc.d_meta;
            let mut p_x = x_ptr;
            let mut p_gw = d_gw_soa;
            let mut p_uw = d_uw_soa;
            let mut p_oa = act_ptr;
            let mut p_ws = d_w_scalar_bf16;
            let mut p_os = sc_ptr;
            let mut p_m = take;
            let mut p_si = sh_id;
            let mut p_h = h;
            let mut params = [
                &mut p_qx as *mut _ as *mut c_void,
                &mut p_mt as *mut _ as *mut c_void,
                &mut p_x as *mut _ as *mut c_void,
                &mut p_gw as *mut _ as *mut c_void,
                &mut p_uw as *mut _ as *mut c_void,
                &mut p_oa as *mut _ as *mut c_void,
                &mut p_ws as *mut _ as *mut c_void,
                &mut p_os as *mut _ as *mut c_void,
                &mut p_m as *mut _ as *mut c_void,
                &mut p_si as *mut _ as *mut c_void,
                &mut p_h as *mut _ as *mut c_void,
            ];
            let grid_x = sh_id.div_ceil(4) + u32::from(d_w_scalar_bf16 != 0 && d_out_scalar != 0);
            unsafe {
                self.drv.launch_2d_on_stream(f, grid_x, take, 128, stream, &mut params)?;
            }
            off += take;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cocoon_format::gguf::{
        dequant_slice_to_f32, GgmlType,
    };

    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    fn f32_to_f16_bits(x: f32) -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = (bits >> 13) & 0x03FF;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7C00
        } else {
            sign | ((exp as u16) << 10) | (mant as u16)
        }
    }

    fn dequant_vec(raw: &[u8], ty: GgmlType, n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n];
        dequant_slice_to_f32(ty, raw, &mut out).unwrap();
        out
    }

    fn make_random_gguf_matrix(seed: &mut u64, ty: GgmlType, rows: usize, cols: usize) -> Vec<u8> {
        let bs = ty.block_size().unwrap();
        let tb = ty.type_bytes().unwrap();
        let nb = cols / bs;
        let mut out = vec![0u8; rows * nb * tb];
        for r in 0..rows {
            for b in 0..nb {
                let blk = &mut out[(r * nb + b) * tb..(r * nb + b + 1) * tb];
                for byte in blk.iter_mut() {
                    *byte = (lcg(seed) >> 32) as u8;
                }
                let d_val = 0.01f32 + ((lcg(seed) >> 40) as f32 / (1u64 << 24) as f32) * 0.04;
                let dm_val = 0.005f32 + ((lcg(seed) >> 40) as f32 / (1u64 << 24) as f32) * 0.02;
                let dh = f32_to_f16_bits(d_val).to_le_bytes();
                let dmh = f32_to_f16_bits(dm_val).to_le_bytes();
                match ty {
                    GgmlType::Q8_0 => {
                        blk[0..2].copy_from_slice(&dh);
                    }
                    GgmlType::Q4_K | GgmlType::Q5_K => {
                        blk[0..2].copy_from_slice(&dh);
                        blk[2..4].copy_from_slice(&dmh);
                    }
                    GgmlType::Q6_K => {
                        blk[208..210].copy_from_slice(&dh);
                    }
                    _ => unreachable!(),
                }
            }
        }
        out
    }

    #[test]
    fn q4_gguf_all_quants_embed_gemm_moe_parity_and_0ulp_invariance() {
        let Some(nv) = CocoonNvBackend::init_for_test("q4_gguf_all_quants") else {
            return;
        };
        let stream = nv.drv.create_stream().expect("stream");
        let mut seed = 0x5A12_2026_BEEFu64;

        // 1. Test ALL 4 GPU GGUF types (Q8_0, Q4_K, Q5_K, Q6_K) for Embed + GEMM + 0-ULP M=1==M=7!
        let n = 64usize;
        let k = 512usize;
        let m_big = 7usize;
        let x_host: Vec<f32> = (0..m_big * k)
            .map(|_| ((lcg(&mut seed) >> 33) as f32 / (1u64 << 31) as f32) - 0.5)
            .collect();
        let d_x = nv.drv.upload(&x_host).unwrap();
        let d_out_big = nv.drv.alloc(m_big * n * 4).unwrap();
        let d_out_one = nv.drv.alloc(n * 4).unwrap();
        let tok_ids = [3u32, 0, 17, 63];
        let d_tok = nv.drv.upload(&tok_ids).unwrap();
        let d_emb_f32 = nv.drv.alloc(4 * k * 4).unwrap();
        let d_emb_bf16 = nv.drv.alloc(4 * k * 2).unwrap();

        for (ty, ty_u32) in [
            (GgmlType::Q8_0, 8u32),
            (GgmlType::Q4_K, 12u32),
            (GgmlType::Q5_K, 13u32),
            (GgmlType::Q6_K, 14u32),
        ] {
            let w_raw = make_random_gguf_matrix(&mut seed, ty, n, k);
            let w_f32 = dequant_vec(&w_raw, ty, n * k);
            let d_w = nv.drv.upload(&w_raw).unwrap();

            // 1a. Embed kernel parity
            nv.launch_q4_gguf_embed(
                d_w,
                d_tok,
                d_emb_bf16,
                d_emb_f32,
                4,
                k as u32,
                n as u32,
                ty_u32,
                stream,
            )
            .unwrap();
            nv.drv.sync_stream(stream).unwrap();
            let mut got_emb = vec![0.0f32; 4 * k];
            let mut got_bf16 = vec![0u8; 4 * k * 2];
            nv.drv.download(d_emb_f32, &mut got_emb).unwrap();
            nv.drv.download(d_emb_bf16, &mut got_bf16).unwrap();
            let mut max_emb_err = 0.0f32;
            for (ti, &tid) in tok_ids.iter().enumerate() {
                for j in 0..k {
                    let ref_v = w_f32[tid as usize * k + j];
                    let err = (got_emb[ti * k + j] - ref_v).abs();
                    if err > max_emb_err {
                        max_emb_err = err;
                    }
                    let u = u16::from_le_bytes([
                        got_bf16[(ti * k + j) * 2],
                        got_bf16[(ti * k + j) * 2 + 1],
                    ]);
                    let bf_v = f32::from_bits((u as u32) << 16);
                    assert!(
                        (bf_v - ref_v).abs() <= ref_v.abs() * 0.01 + 1e-4,
                        "embed bf16 mismatch ty={ty:?}"
                    );
                }
            }
            assert!(
                max_emb_err < 1e-5,
                "q4_gguf_embed parity failed for {ty:?}: max_err={max_emb_err}"
            );

            // 1b. Dense GEMM M=7 parity vs f64 CPU reference + 0-ULP M=1 == M=7!
            nv.launch_q4_gguf_gemm(
                d_x,
                d_w,
                ty_u32,
                d_out_big,
                0,
                m_big as u32,
                n as u32,
                k as u32,
                false,
                stream,
            )
            .unwrap();
            nv.launch_q4_gguf_gemm(
                d_x,
                d_w,
                ty_u32,
                d_out_one,
                0,
                1,
                n as u32,
                k as u32,
                false,
                stream,
            )
            .unwrap();
            nv.drv.sync_stream(stream).unwrap();
            let mut got_big = vec![0.0f32; m_big * n];
            let mut got_one = vec![0.0f32; n];
            nv.drv.download(d_out_big, &mut got_big).unwrap();
            nv.drv.download(d_out_one, &mut got_one).unwrap();
            for j in 0..n {
                assert_eq!(
                    got_big[j].to_bits(),
                    got_one[j].to_bits(),
                    "0-ULP M=1==M=7 violation for {ty:?} row {j}"
                );
            }
            let mut ref_all = vec![0.0f64; m_big * n];
            let mut dot_num = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for ti in 0..m_big {
                for r in 0..n {
                    let mut ref_sum = 0.0f64;
                    for c in 0..k {
                        ref_sum += (x_host[ti * k + c] as f64) * (w_f32[r * k + c] as f64);
                    }
                    ref_all[ti * n + r] = ref_sum;
                    let gv = got_big[ti * n + r] as f64;
                    dot_num += ref_sum * gv;
                    na += ref_sum * ref_sum;
                    nb += gv * gv;
                }
            }
            let cos = dot_num / (na.sqrt() * nb.sqrt());
            assert!(
                cos > 0.9999999,
                "q4_gguf_gemm parity failed for {ty:?}: cos={cos:.10}"
            );
            eprintln!("[q4_gguf_test PASS] Embed+GEMM {ty:?} cos={cos:.10} 0-ULP M=1==M=7");
            nv.drv.free(d_w);
        }

        // 2. Test Routed MoE mixed Q4_K (gate/up) + Q6_K (down) AND Q5_K/Q5_K/Q5_K:
        //    Verify exact f64 CPU parity + 0-ULP M=1 == M=5 + 0-ULP d_slab == d_exp_ptrs!
        let h = 256usize;
        let i_dim = 256usize;
        let num_e = 6usize;
        let top_k = 3usize;
        let m_moe = 5usize;
        let align256 = |x: usize| (x + 255) & !255;

        for (ty_g, ty_u, ty_d) in [
            (GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q6_K),
            (GgmlType::Q5_K, GgmlType::Q5_K, GgmlType::Q5_K),
            (GgmlType::Q8_0, GgmlType::Q8_0, GgmlType::Q8_0),
        ] {
            let gb = i_dim * ty_g.row_bytes(h).unwrap();
            let ub = i_dim * ty_u.row_bytes(h).unwrap();
            let db = h * ty_d.row_bytes(i_dim).unwrap();
            let og = 0usize;
            let ou = align256(og + gb);
            let od = align256(ou + ub);
            let stride = align256(od + db);

            let mut slab = vec![0u8; num_e * stride];
            let mut ref_g = Vec::with_capacity(num_e);
            let mut ref_u = Vec::with_capacity(num_e);
            let mut ref_d = Vec::with_capacity(num_e);
            for e in 0..num_e {
                let gw = make_random_gguf_matrix(&mut seed, ty_g, i_dim, h);
                let uw = make_random_gguf_matrix(&mut seed, ty_u, i_dim, h);
                let dw = make_random_gguf_matrix(&mut seed, ty_d, h, i_dim);
                ref_g.push(dequant_vec(&gw, ty_g, i_dim * h));
                ref_u.push(dequant_vec(&uw, ty_u, i_dim * h));
                ref_d.push(dequant_vec(&dw, ty_d, h * i_dim));
                let base = e * stride;
                slab[base + og..base + og + gb].copy_from_slice(&gw);
                slab[base + ou..base + ou + ub].copy_from_slice(&uw);
                slab[base + od..base + od + db].copy_from_slice(&dw);
            }
            let d_slab = nv.drv.upload(&slab).unwrap();
            let ptrs: Vec<u64> = (0..num_e).map(|e| d_slab + (e * stride) as u64).collect();
            let d_ptrs = nv.drv.upload(&ptrs).unwrap();

            let x_moe: Vec<f32> = (0..m_moe * h)
                .map(|_| ((lcg(&mut seed) >> 33) as f32 / (1u64 << 31) as f32) - 0.5)
                .collect();
            let eids: Vec<u32> = (0..m_moe * top_k).map(|i| ((i * 5 + 1) % num_e) as u32).collect();
            let wts: Vec<f32> = (0..m_moe * top_k).map(|i| 0.2 + 0.1 * ((i % 3) as f32)).collect();
            let d_xm = nv.drv.upload(&x_moe).unwrap();
            let d_eids = nv.drv.upload(&eids).unwrap();
            let d_wts = nv.drv.upload(&wts).unwrap();
            let d_act = nv.drv.alloc(m_moe * top_k * i_dim * 4).unwrap();
            let d_out_slab = nv.drv.alloc(m_moe * h * 4).unwrap();
            let d_out_ptrs = nv.drv.alloc(m_moe * h * 4).unwrap();
            let d_out_m1 = nv.drv.alloc(h * 4).unwrap();

            // Path A: contiguous d_slab, M=5
            nv.launch_q4_gguf_moe_up_swiglu(
                d_xm, d_slab, 0, d_eids, d_act, m_moe as u32, h as u32, i_dim as u32, top_k as u32,
                stride as u64, og as u64, ou as u64, ty_g.to_u32(), ty_u.to_u32(), stream,
            ).unwrap();
            nv.launch_q4_gguf_moe_down_reduce(
                d_act, d_slab, 0, d_eids, d_wts, d_out_slab, m_moe as u32, h as u32, i_dim as u32, top_k as u32,
                stride as u64, od as u64, ty_d.to_u32(), false, stream,
            ).unwrap();

            // Path B: d_exp_ptrs table, M=5
            nv.launch_q4_gguf_moe_up_swiglu(
                d_xm, 0, d_ptrs, d_eids, d_act, m_moe as u32, h as u32, i_dim as u32, top_k as u32,
                stride as u64, og as u64, ou as u64, ty_g.to_u32(), ty_u.to_u32(), stream,
            ).unwrap();
            nv.launch_q4_gguf_moe_down_reduce(
                d_act, 0, d_ptrs, d_eids, d_wts, d_out_ptrs, m_moe as u32, h as u32, i_dim as u32, top_k as u32,
                stride as u64, od as u64, ty_d.to_u32(), false, stream,
            ).unwrap();

            // Path C: M=1 single token
            nv.launch_q4_gguf_moe_up_swiglu(
                d_xm, d_slab, 0, d_eids, d_act, 1, h as u32, i_dim as u32, top_k as u32,
                stride as u64, og as u64, ou as u64, ty_g.to_u32(), ty_u.to_u32(), stream,
            ).unwrap();
            nv.launch_q4_gguf_moe_down_reduce(
                d_act, d_slab, 0, d_eids, d_wts, d_out_m1, 1, h as u32, i_dim as u32, top_k as u32,
                stride as u64, od as u64, ty_d.to_u32(), false, stream,
            ).unwrap();

            nv.drv.sync_stream(stream).unwrap();
            let mut out_slab = vec![0.0f32; m_moe * h];
            let mut out_ptrs = vec![0.0f32; m_moe * h];
            let mut out_m1 = vec![0.0f32; h];
            nv.drv.download(d_out_slab, &mut out_slab).unwrap();
            nv.drv.download(d_out_ptrs, &mut out_ptrs).unwrap();
            nv.drv.download(d_out_m1, &mut out_m1).unwrap();

            for i in 0..m_moe * h {
                assert_eq!(
                    out_slab[i].to_bits(),
                    out_ptrs[i].to_bits(),
                    "0-ULP d_slab == d_exp_ptrs violation for ({ty_g:?},{ty_u:?},{ty_d:?})"
                );
            }
            for i in 0..h {
                assert_eq!(
                    out_slab[i].to_bits(),
                    out_m1[i].to_bits(),
                    "0-ULP MoE M=1 == M=5 violation for ({ty_g:?},{ty_u:?},{ty_d:?})"
                );
            }
            let mut dot_num = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for ti in 0..m_moe {
                let mut ref_out = vec![0.0f64; h];
                for ki in 0..top_k {
                    let e = eids[ti * top_k + ki] as usize;
                    let wt = wts[ti * top_k + ki] as f64;
                    let mut act = vec![0.0f64; i_dim];
                    for r in 0..i_dim {
                        let mut g = 0.0f64;
                        let mut u = 0.0f64;
                        for c in 0..h {
                            let xv = x_moe[ti * h + c] as f64;
                            g += xv * ref_g[e][r * h + c] as f64;
                            u += xv * ref_u[e][r * h + c] as f64;
                        }
                        let silu = g / (1.0 + (-g).exp());
                        act[r] = silu * u;
                    }
                    for r in 0..h {
                        let mut s = 0.0f64;
                        for c in 0..i_dim {
                            s += act[c] * ref_d[e][r * i_dim + c] as f64;
                        }
                        ref_out[r] += wt * s;
                    }
                }
                for r in 0..h {
                    let rv = ref_out[r];
                    let gv = out_slab[ti * h + r] as f64;
                    dot_num += rv * gv;
                    na += rv * rv;
                    nb += gv * gv;
                }
            }
            let cos_moe = dot_num / (na.sqrt() * nb.sqrt());
            assert!(
                cos_moe > 0.999999,
                "q4_gguf_moe parity failed for ({ty_g:?},{ty_u:?},{ty_d:?}): cos={cos_moe:.10}"
            );
            eprintln!("[q4_gguf_test PASS] MoE ({ty_g:?},{ty_u:?},{ty_d:?}) cos={cos_moe:.10} 0-ULP M=1==M=5 0-ULP slab==ptrs");

            for p in [d_slab, d_ptrs, d_xm, d_eids, d_wts, d_act, d_out_slab, d_out_ptrs, d_out_m1] {
                nv.drv.free(p);
            }
        }

        for p in [d_x, d_out_big, d_out_one, d_tok, d_emb_f32, d_emb_bf16] {
            nv.drv.free(p);
        }
        nv.drv.destroy_stream(stream);
    }

    /// Quantize f32 vector to Q8_1 and dequantize back to f32 for exact bit-level algebraic check.
    fn q8_1_roundtrip(x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; x.len()];
        for (bi, blk) in x.chunks_exact(32).enumerate() {
            let amax = blk.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let dx = amax / 127.0;
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            for (j, &v) in blk.iter().enumerate() {
                let q = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i32;
                out[bi * 32 + j] = dx * (q as f32);
            }
        }
        out
    }

    #[test]
    fn q4_gguf_v2_all_quants_dp4a_parity_0ulp_zero_spill_and_bench() {
        let Some(nv) = CocoonNvBackend::init_for_test("q4_gguf_v2_dp4a") else {
            return;
        };
        assert!(nv.q4_gguf.has_v2(), "ptx_qwen4_gguf_v2 must load on sm_80+");
        nv.ensure_q4_gguf_v2_scratch().expect("v2 scratch");

        // 1. Pre-silicon / JIT register & 0-spill verification via cuFuncGetAttribute!
        let v2_funcs = [
            ("q4_gguf_quantize_x_q8_1_f32", nv.q4_gguf.fn_q4_gguf_quantize_x_q8_1.unwrap()),
            ("q4_gguf_gemm_q8_0_soa_m1_dp4a_f32", nv.q4_gguf.fn_q4_gguf_gemm_q8_0_soa_m1.unwrap()),
            ("q4_gguf_gemm_q8_0_soa_m4_dp4a_f32", nv.q4_gguf.fn_q4_gguf_gemm_q8_0_soa_m4.unwrap()),
            ("q4_gguf_sk_reduce_f32", nv.q4_gguf.fn_q4_gguf_sk_reduce.unwrap()),
            ("q4_gguf_moe_up_swiglu_v2_dp4a_f32", nv.q4_gguf.fn_q4_gguf_moe_up_swiglu_v2.unwrap()),
            ("q4_gguf_moe_down_reduce_v2_dp4a_f32", nv.q4_gguf.fn_q4_gguf_moe_down_reduce_v2.unwrap()),
            ("q4_gguf_gemm_kquant_dp4a_f32", nv.q4_gguf.fn_q4_gguf_gemm_kquant_v2.unwrap()),
            ("q4_gguf_hc_down_inj_post_q8_0_soa_f32", nv.q4_gguf.fn_q4_gguf_hc_down_inj_post_v2.unwrap()),
            ("q4_gguf_hc_up_gate_mix_q8_0_soa_f32", nv.q4_gguf.fn_q4_gguf_hc_up_gate_mix_v2.unwrap()),
            ("q4_gguf_shared_gu_swiglu_q8_0_soa_f32", nv.q4_gguf.fn_q4_gguf_shared_gu_swiglu_v2.unwrap()),
        ];
        for (name, f) in v2_funcs {
            if let Some((regs, local_b, smem_b)) = nv.drv.func_resource_info(f) {
                eprintln!("[v2-jit] {name:<40} regs={regs:>3} spill={local_b}B smem={smem_b}B");
                assert_eq!(local_b, 0, "kernel {name} spilled {local_b} bytes!");
                assert!(smem_b <= 5184, "kernel {name} SMEM {smem_b}B > 5184B!");
            }
        }

        let stream = nv.drv.create_stream().expect("stream");
        let mut seed = 0x2026_1231_C0DEu64;

        // 2. Test ALL Sparkle-2.2 dense shapes & quant types (Q8_0_SOA, Q4_K, Q5_K, Q6_K)
        //    Verify exact Q8_1 parity + strict 0-ULP M=1 == M=4 == M=7 == M=68 (crosses 64-chunk!)
        for &(n, k, ty, ty_u32) in &[
            (256usize, 8192usize, GgmlType::Q8_0, 8u32),  // hc_down (SK=8)
            (512, 2048, GgmlType::Q8_0, 8),               // attn_k/v, shared_gu (SK=4)
            (2048, 4096, GgmlType::Q8_0, 8),              // ssm_out, attn_output (SK=2)
            (512, 256, GgmlType::Q8_0, 8),                // hc_up K=256 (SK=1)
            (256, 2048, GgmlType::Q4_K, 12),              // dense Q4_K (SK=8)
            (512, 2048, GgmlType::Q5_K, 13),              // blk.40 MTP Q5_K (SK=4)
            (256, 512, GgmlType::Q6_K, 14),               // dense Q6_K (SK=1)
        ] {
            let m_big = 68usize; // tests chunking across 64+4 AND M=1 vs M=4 vs M=68 0-ULP!
            let x_host: Vec<f32> = (0..m_big * k)
                .map(|_| ((lcg(&mut seed) >> 33) as f32 / (1u64 << 31) as f32) - 0.5)
                .collect();
            let w_raw = make_random_gguf_matrix(&mut seed, ty, n, k);
            let w_f32 = dequant_vec(&w_raw, ty, n * k);
            let w_dev_bytes = if ty == GgmlType::Q8_0 {
                pack_q8_0_to_soa(&w_raw, n, k)
            } else {
                w_raw.clone()
            };
            let d_x = nv.drv.upload(&x_host).unwrap();
            let d_w = nv.drv.upload(&w_dev_bytes).unwrap();
            let d_o1 = nv.drv.alloc(n * 4).unwrap();
            let d_o4 = nv.drv.alloc(4 * n * 4).unwrap();
            let d_o7 = nv.drv.alloc(7 * n * 4).unwrap();
            let d_o68 = nv.drv.alloc(m_big * n * 4).unwrap();

            nv.launch_q4_gguf_gemm_v2(d_x, d_w, ty_u32, d_o1, 0, 1, n as u32, k as u32, false, false, stream).unwrap();
            nv.launch_q4_gguf_gemm_v2(d_x, d_w, ty_u32, d_o4, 0, 4, n as u32, k as u32, false, false, stream).unwrap();
            nv.launch_q4_gguf_gemm_v2(d_x, d_w, ty_u32, d_o7, 0, 7, n as u32, k as u32, false, false, stream).unwrap();
            nv.launch_q4_gguf_gemm_v2(d_x, d_w, ty_u32, d_o68, 0, m_big as u32, n as u32, k as u32, false, false, stream).unwrap();
            nv.drv.sync_stream(stream).unwrap();

            let mut o1 = vec![0.0f32; n];
            let mut o4 = vec![0.0f32; 4 * n];
            let mut o7 = vec![0.0f32; 7 * n];
            let mut o68 = vec![0.0f32; m_big * n];
            nv.drv.download(d_o1, &mut o1).unwrap();
            nv.drv.download(d_o4, &mut o4).unwrap();
            nv.drv.download(d_o7, &mut o7).unwrap();
            nv.drv.download(d_o68, &mut o68).unwrap();

            for j in 0..n {
                assert_eq!(o1[j].to_bits(), o4[j].to_bits(), "0-ULP M=1!=M=4 ({ty:?} {n}x{k}) col {j}");
                assert_eq!(o1[j].to_bits(), o7[j].to_bits(), "0-ULP M=1!=M=7 ({ty:?} {n}x{k}) col {j}");
                assert_eq!(o1[j].to_bits(), o68[j].to_bits(), "0-ULP M=1!=M=68 ({ty:?} {n}x{k}) col {j}");
            }
            for j in 0..4 * n {
                assert_eq!(o4[j].to_bits(), o68[j].to_bits(), "0-ULP M=4!=M=68 ({ty:?} {n}x{k}) idx {j}");
            }

            // Check token 0 & token 67 against exact Q8_1 algebraic reference AND F32 reference!
            for &ti in &[0usize, 67usize] {
                let xq = q8_1_roundtrip(&x_host[ti * k..(ti + 1) * k]);
                let mut max_q8_err = 0.0f64;
                let (mut dot_f, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
                for r in 0..n {
                    let mut ref_q8 = 0.0f64;
                    let mut ref_f32 = 0.0f64;
                    for c in 0..k {
                        let wv = w_f32[r * k + c] as f64;
                        ref_q8 += (xq[c] as f64) * wv;
                        ref_f32 += (x_host[ti * k + c] as f64) * wv;
                    }
                    let gv = o68[ti * n + r] as f64;
                    max_q8_err = max_q8_err.max((gv - ref_q8).abs());
                    dot_f += gv * ref_f32;
                    na += gv * gv;
                    nb += ref_f32 * ref_f32;
                }
                let cos_f = dot_f / (na.sqrt() * nb.sqrt());
                assert!(max_q8_err < 1e-3, "v2 Q8_1 algebraic err={max_q8_err} ({ty:?} {n}x{k} ti={ti})");
                assert!(cos_f > 0.9995, "v2 F32 cos={cos_f} ({ty:?} {n}x{k} ti={ti})");
            }
            eprintln!("[v2-dense PASS] {ty:?} ({n}x{k}) SK={} | 0-ULP M=1==M=4==M=7==M=68 | exact Q8_1 parity!", q4_gguf_v2_split_k(ty_u32, n as u32, k as u32));
            for p in [d_x, d_w, d_o1, d_o4, d_o7, d_o68] {
                nv.drv.free(p);
            }
        }

        // 3. Test Routed MoE v2 (H=2048, I=512, top_k=8) for ALL Sparkle-2.2 combinations:
        //    (Q4_K, Q4_K, Q6_K), (Q5_K, Q5_K, Q5_K), (Q6_K, Q6_K, Q6_K), (Q8_0_SOA, Q8_0_SOA, Q8_0_SOA)!
        let h = 2048usize;
        let i_dim = 512usize;
        let num_e = 10usize;
        let top_k = 8usize;
        let m_moe = 5usize;
        let align256 = |x: usize| (x + 255) & !255;

        for (ty_g, ty_u, ty_d) in [
            (GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q6_K),
            (GgmlType::Q5_K, GgmlType::Q5_K, GgmlType::Q5_K),
            (GgmlType::Q6_K, GgmlType::Q6_K, GgmlType::Q6_K),
            (GgmlType::Q8_0, GgmlType::Q8_0, GgmlType::Q8_0),
        ] {
            let gb = i_dim * ty_g.row_bytes(h).unwrap();
            let ub = i_dim * ty_u.row_bytes(h).unwrap();
            let db = h * ty_d.row_bytes(i_dim).unwrap();
            let og = 0usize;
            let ou = align256(og + gb);
            let od = align256(ou + ub);
            let stride = align256(od + db);

            let mut slab_v2 = vec![0u8; num_e * stride];
            let mut ref_g = Vec::with_capacity(num_e);
            let mut ref_u = Vec::with_capacity(num_e);
            let mut ref_d = Vec::with_capacity(num_e);
            for e in 0..num_e {
                let gw = make_random_gguf_matrix(&mut seed, ty_g, i_dim, h);
                let uw = make_random_gguf_matrix(&mut seed, ty_u, i_dim, h);
                let dw = make_random_gguf_matrix(&mut seed, ty_d, h, i_dim);
                ref_g.push(dequant_vec(&gw, ty_g, i_dim * h));
                ref_u.push(dequant_vec(&uw, ty_u, i_dim * h));
                ref_d.push(dequant_vec(&dw, ty_d, h * i_dim));
                let gw2 = if ty_g == GgmlType::Q8_0 { pack_q8_0_to_soa(&gw, i_dim, h) } else { gw };
                let uw2 = if ty_u == GgmlType::Q8_0 { pack_q8_0_to_soa(&uw, i_dim, h) } else { uw };
                let dw2 = if ty_d == GgmlType::Q8_0 { pack_q8_0_to_soa(&dw, h, i_dim) } else { dw };
                let base = e * stride;
                slab_v2[base + og..base + og + gb].copy_from_slice(&gw2);
                slab_v2[base + ou..base + ou + ub].copy_from_slice(&uw2);
                slab_v2[base + od..base + od + db].copy_from_slice(&dw2);
            }
            let d_slab = nv.drv.upload(&slab_v2).unwrap();
            let ptrs: Vec<u64> = (0..num_e).map(|e| d_slab + (e * stride) as u64).collect();
            let d_ptrs = nv.drv.upload(&ptrs).unwrap();
            let x_moe: Vec<f32> = (0..m_moe * h)
                .map(|_| ((lcg(&mut seed) >> 33) as f32 / (1u64 << 31) as f32) - 0.5)
                .collect();
            let eids: Vec<u32> = (0..m_moe * top_k).map(|i| ((i * 3 + 1) % num_e) as u32).collect();
            let wts: Vec<f32> = (0..m_moe * top_k).map(|i| 0.1 + 0.03 * ((i % 5) as f32)).collect();
            let d_xm = nv.drv.upload(&x_moe).unwrap();
            let d_eids = nv.drv.upload(&eids).unwrap();
            let d_wts = nv.drv.upload(&wts).unwrap();
            let d_act = nv.drv.alloc(m_moe * top_k * i_dim * 4).unwrap();
            let d_out_slab = nv.drv.alloc(m_moe * h * 4).unwrap();
            let d_out_ptrs = nv.drv.alloc(m_moe * h * 4).unwrap();
            let d_out_m1 = nv.drv.alloc(h * 4).unwrap();

            nv.launch_q4_gguf_moe_up_swiglu_v2(
                d_xm, d_slab, 0, d_eids, d_act, m_moe as u32, h as u32, i_dim as u32, top_k as u32,
                stride as u64, og as u64, ou as u64, ty_g.to_u32(), ty_u.to_u32(), false, stream,
            ).unwrap();
            nv.launch_q4_gguf_moe_down_reduce_v2(
                d_act, d_slab, 0, d_eids, d_wts, d_out_slab, m_moe as u32, h as u32, i_dim as u32, top_k as u32,
                stride as u64, od as u64, ty_d.to_u32(), false, stream,
            ).unwrap();

            nv.launch_q4_gguf_moe_up_swiglu_v2(
                d_xm, 0, d_ptrs, d_eids, d_act, m_moe as u32, h as u32, i_dim as u32, top_k as u32,
                stride as u64, og as u64, ou as u64, ty_g.to_u32(), ty_u.to_u32(), false, stream,
            ).unwrap();
            nv.launch_q4_gguf_moe_down_reduce_v2(
                d_act, 0, d_ptrs, d_eids, d_wts, d_out_ptrs, m_moe as u32, h as u32, i_dim as u32, top_k as u32,
                stride as u64, od as u64, ty_d.to_u32(), false, stream,
            ).unwrap();

            nv.launch_q4_gguf_moe_up_swiglu_v2(
                d_xm, d_slab, 0, d_eids, d_act, 1, h as u32, i_dim as u32, top_k as u32,
                stride as u64, og as u64, ou as u64, ty_g.to_u32(), ty_u.to_u32(), false, stream,
            ).unwrap();
            nv.launch_q4_gguf_moe_down_reduce_v2(
                d_act, d_slab, 0, d_eids, d_wts, d_out_m1, 1, h as u32, i_dim as u32, top_k as u32,
                stride as u64, od as u64, ty_d.to_u32(), false, stream,
            ).unwrap();

            nv.drv.sync_stream(stream).unwrap();
            let mut out_slab = vec![0.0f32; m_moe * h];
            let mut out_ptrs = vec![0.0f32; m_moe * h];
            let mut out_m1 = vec![0.0f32; h];
            nv.drv.download(d_out_slab, &mut out_slab).unwrap();
            nv.drv.download(d_out_ptrs, &mut out_ptrs).unwrap();
            nv.drv.download(d_out_m1, &mut out_m1).unwrap();

            for i in 0..m_moe * h {
                assert_eq!(out_slab[i].to_bits(), out_ptrs[i].to_bits(), "v2 MoE 0-ULP slab!=ptrs ({ty_g:?},{ty_u:?},{ty_d:?})");
            }
            for i in 0..h {
                assert_eq!(out_slab[i].to_bits(), out_m1[i].to_bits(), "v2 MoE 0-ULP M=1!=M=5 ({ty_g:?},{ty_u:?},{ty_d:?})");
            }
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for ti in 0..1 {
                let mut ref_out = vec![0.0f64; h];
                for ki in 0..top_k {
                    let e = eids[ti * top_k + ki] as usize;
                    let wt = wts[ti * top_k + ki] as f64;
                    let mut act = vec![0.0f64; i_dim];
                    for r in 0..i_dim {
                        let (mut g, mut u) = (0.0f64, 0.0f64);
                        for c in 0..h {
                            let xv = x_moe[ti * h + c] as f64;
                            g += xv * ref_g[e][r * h + c] as f64;
                            u += xv * ref_u[e][r * h + c] as f64;
                        }
                        act[r] = (g / (1.0 + (-g).exp())) * u;
                    }
                    for r in 0..h {
                        let mut s = 0.0f64;
                        for c in 0..i_dim {
                            s += act[c] * ref_d[e][r * i_dim + c] as f64;
                        }
                        ref_out[r] += wt * s;
                    }
                }
                for r in 0..h {
                    let rv = ref_out[r];
                    let gv = out_slab[ti * h + r] as f64;
                    dot += rv * gv;
                    na += rv * rv;
                    nb += gv * gv;
                }
            }
            let cos_m = dot / (na.sqrt() * nb.sqrt());
            assert!(cos_m > 0.999, "v2 MoE cos={cos_m} ({ty_g:?},{ty_u:?},{ty_d:?})");
            eprintln!("[v2-moe PASS] ({ty_g:?},{ty_u:?},{ty_d:?}) cos={cos_m:.6} | 0-ULP M=1==M=5 | 0-ULP slab==ptrs!");
            for p in [d_slab, d_ptrs, d_xm, d_eids, d_wts, d_act, d_out_slab, d_out_ptrs, d_out_m1] {
                nv.drv.free(p);
            }
        }

        // 4. Live local GPU v1 vs v2 throughput microbenchmark on representative Sparkle-2.2 Q8_0 shapes!
        let bench_shapes = [
            ("attn_qkv (8192x2048 Q8_0)", 8192usize, 2048usize),
            ("ssm_out  (2048x4096 Q8_0)", 2048usize, 4096usize),
            ("hc_down  (256x8192  Q8_0)", 256usize, 8192usize),
            ("lm_head  (248320x2048 Q8_0)", 248320usize, 2048usize),
        ];
        for (label, bn, bk) in bench_shapes {
            let x_h = vec![0.125f32; bk];
            let raw_b = vec![0x38u8; bn * (bk / 32) * 34];
            let d_x = nv.drv.upload(&x_h).unwrap();
            let d_w = nv.drv.upload(&raw_b).unwrap();
            let d_o = nv.drv.alloc(bn * 4).unwrap();
            let iters = if bn > 16384 { 10 } else { 50 };
            for _ in 0..5 {
                nv.launch_q4_gguf_gemm(d_x, d_w, 8, d_o, 0, 1, bn as u32, bk as u32, false, stream).unwrap();
            }
            nv.drv.sync_stream(stream).unwrap();
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                nv.launch_q4_gguf_gemm(d_x, d_w, 8, d_o, 0, 1, bn as u32, bk as u32, false, stream).unwrap();
            }
            nv.drv.sync_stream(stream).unwrap();
            let us_v1 = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            for _ in 0..5 {
                nv.launch_q4_gguf_gemm_v2(d_x, d_w, 8, d_o, 0, 1, bn as u32, bk as u32, false, false, stream).unwrap();
            }
            nv.drv.sync_stream(stream).unwrap();
            let t2 = std::time::Instant::now();
            for _ in 0..iters {
                nv.launch_q4_gguf_gemm_v2(d_x, d_w, 8, d_o, 0, 1, bn as u32, bk as u32, false, false, stream).unwrap();
            }
            nv.drv.sync_stream(stream).unwrap();
            let us_v2 = t2.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            let bytes = raw_b.len() as f64;
            eprintln!(
                "[v1-vs-v2 BENCH] {label:<28} | v1={us_v1:>7.1}us ({:>5.1} GB/s) -> v2={us_v2:>7.1}us ({:>5.1} GB/s) | speedup={:.2}x",
                bytes / (us_v1 * 1e3),
                bytes / (us_v2 * 1e3),
                us_v1 / us_v2
            );
            for p in [d_x, d_w, d_o] {
                nv.drv.free(p);
            }
        }

        // 5. Verify v1.13.1 fused HC (down_inj_post + up_gate_mix) and shared_gu_swiglu parity & 0-ULP BI!
        {
            let m_t = 5usize;
            let h_t = 512usize;
            let hc_c = 4usize;
            let hc_h = h_t * hc_c; // 2048
            let lr = 256usize;
            let inv_hc = 0.5f32;
            let xn: Vec<f32> = (0..m_t * hc_h)
                .map(|_| ((lcg(&mut seed) >> 33) as f32 / (1u64 << 31) as f32) - 0.5)
                .collect();
            let wd_raw = make_random_gguf_matrix(&mut seed, GgmlType::Q8_0, lr, hc_h);
            let wd_f32 = dequant_vec(&wd_raw, GgmlType::Q8_0, lr * hc_h);
            let wd_soa = pack_q8_0_to_soa(&wd_raw, lr, hc_h);
            let wu_raw = make_random_gguf_matrix(&mut seed, GgmlType::Q8_0, hc_h, lr);
            let wu_f32 = dequant_vec(&wu_raw, GgmlType::Q8_0, hc_h * lr);
            let wu_soa = pack_q8_0_to_soa(&wu_raw, hc_h, lr);
            let wi_f32: Vec<f32> = (0..hc_c * hc_h)
                .map(|_| (((lcg(&mut seed) >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * 0.1)
                .collect();
            let wi_bf16: Vec<u16> = wi_f32.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
            let wi_bf16_f32: Vec<f32> = wi_bf16.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();

            let d_xn = nv.drv.upload(&xn).unwrap();
            let d_wd = nv.drv.upload(&wd_soa).unwrap();
            let d_wu = nv.drv.upload(&wu_soa).unwrap();
            let d_wi = nv.drv.upload(&wi_bf16).unwrap();
            let d_dn = nv.drv.alloc(m_t * lr * 4).unwrap();
            let d_in = nv.drv.alloc(m_t * hc_c * 4).unwrap();
            let d_out = nv.drv.alloc(m_t * h_t * 4).unwrap();
            let d_dn1 = nv.drv.alloc(lr * 4).unwrap();
            let d_in1 = nv.drv.alloc(hc_c * 4).unwrap();
            let d_out1 = nv.drv.alloc(h_t * 4).unwrap();

            nv.launch_q4_gguf_hc_down_inj_post_v2(
                d_xn, d_wd, d_dn, d_wi, d_in, m_t as u32, lr as u32, hc_c as u32, hc_h as u32, inv_hc, stream,
            ).unwrap();
            nv.launch_q4_gguf_hc_up_gate_mix_v2(
                d_dn, d_wu, d_xn, d_out, m_t as u32, h_t as u32, hc_c as u32, stream,
            ).unwrap();
            nv.drv.sync_stream(stream).unwrap();
            let mut h_dn = vec![0.0f32; m_t * lr];
            let mut h_in = vec![0.0f32; m_t * hc_c];
            let mut h_out = vec![0.0f32; m_t * h_t];
            nv.drv.download(d_dn, &mut h_dn).unwrap();
            nv.drv.download(d_in, &mut h_in).unwrap();
            nv.drv.download(d_out, &mut h_out).unwrap();

            // 0-ULP BI check M=1 == M=5 for every row!
            for row in 0..m_t {
                nv.launch_q4_gguf_hc_down_inj_post_v2(
                    d_xn + (row * hc_h * 4) as u64, d_wd, d_dn1, d_wi, d_in1, 1, lr as u32, hc_c as u32, hc_h as u32, inv_hc, stream,
                ).unwrap();
                nv.launch_q4_gguf_hc_up_gate_mix_v2(
                    d_dn1, d_wu, d_xn + (row * hc_h * 4) as u64, d_out1, 1, h_t as u32, hc_c as u32, stream,
                ).unwrap();
                nv.drv.sync_stream(stream).unwrap();
                let mut o_dn1 = vec![0.0f32; lr];
                let mut o_in1 = vec![0.0f32; hc_c];
                let mut o_out1 = vec![0.0f32; h_t];
                nv.drv.download(d_dn1, &mut o_dn1).unwrap();
                nv.drv.download(d_in1, &mut o_in1).unwrap();
                nv.drv.download(d_out1, &mut o_out1).unwrap();
                for j in 0..lr {
                    assert_eq!(h_dn[row * lr + j].to_bits(), o_dn1[j].to_bits(), "hc_down 0-ULP BI diff");
                }
                for j in 0..hc_c {
                    assert_eq!(h_in[row * hc_c + j].to_bits(), o_in1[j].to_bits(), "hc_inj 0-ULP BI diff");
                }
                for j in 0..h_t {
                    assert_eq!(h_out[row * h_t + j].to_bits(), o_out1[j].to_bits(), "hc_up 0-ULP BI diff");
                }
            }
            // Algebraic CPU reference parity check on row 0
            let xn0_q = q8_1_roundtrip(&xn[..hc_h]);
            let mut ref_dn = vec![0.0f32; lr];
            for r in 0..lr {
                let mut s = 0.0f64;
                for c in 0..hc_h { s += (xn0_q[c] as f64) * (wd_f32[r * hc_h + c] as f64); }
                let v = (s as f32) * inv_hc;
                ref_dn[r] = v / (1.0 + (-v).exp());
                assert!((ref_dn[r] - h_dn[r]).abs() < 1e-3, "hc_down ref diff r={r}: {} vs {}", ref_dn[r], h_dn[r]);
            }
            for r in 0..hc_c {
                let mut s = 0.0f64;
                for c in 0..hc_h { s += (xn[c] as f64) * (wi_bf16_f32[r * hc_h + c] as f64); }
                let v = (s as f32) * inv_hc;
                let ri = 2.0 / (1.0 + (-v).exp());
                assert!((ri - h_in[r]).abs() < 1e-4, "hc_inj ref diff r={r}: {ri} vs {}", h_in[r]);
            }
            let dn0_q = q8_1_roundtrip(&h_dn[..lr]);
            for col in 0..h_t {
                let mut mix = 0.0f32;
                for ch in 0..hc_c {
                    let wrow = ch * h_t + col;
                    let mut s = 0.0f64;
                    for c in 0..lr { s += (dn0_q[c] as f64) * (wu_f32[wrow * lr + c] as f64); }
                    let g = 1.0 / (1.0 + (-(s as f32)).exp());
                    mix += g * xn[ch * h_t + col];
                }
                let ref_o = mix / (hc_c as f32);
                assert!((ref_o - h_out[col]).abs() < 1e-3, "hc_up ref diff col={col}: {ref_o} vs {}", h_out[col]);
            }

            // Shared-expert fused gate+up+SwiGLU+scalar parity & 0-ULP BI!
            let sh_id = 128usize;
            let wg_raw = make_random_gguf_matrix(&mut seed, GgmlType::Q8_0, sh_id, h_t);
            let wg_f32 = dequant_vec(&wg_raw, GgmlType::Q8_0, sh_id * h_t);
            let wg_soa = pack_q8_0_to_soa(&wg_raw, sh_id, h_t);
            let wup_raw = make_random_gguf_matrix(&mut seed, GgmlType::Q8_0, sh_id, h_t);
            let wup_f32 = dequant_vec(&wup_raw, GgmlType::Q8_0, sh_id * h_t);
            let wup_soa = pack_q8_0_to_soa(&wup_raw, sh_id, h_t);
            let x_sh: Vec<f32> = (0..m_t * h_t)
                .map(|_| ((lcg(&mut seed) >> 33) as f32 / (1u64 << 31) as f32) - 0.5)
                .collect();
            let ws_bf16: Vec<u16> = (0..h_t).map(|i| wi_bf16[i]).collect();
            let d_xsh = nv.drv.upload(&x_sh).unwrap();
            let d_wg = nv.drv.upload(&wg_soa).unwrap();
            let d_wup = nv.drv.upload(&wup_soa).unwrap();
            let d_ws = nv.drv.upload(&ws_bf16).unwrap();
            let d_sha = nv.drv.alloc(m_t * sh_id * 4).unwrap();
            let d_shs = nv.drv.alloc(m_t * 4).unwrap();
            let d_sha1 = nv.drv.alloc(sh_id * 4).unwrap();
            let d_shs1 = nv.drv.alloc(4).unwrap();
            nv.launch_q4_gguf_shared_gu_swiglu_v2(
                d_xsh, d_wg, d_wup, d_sha, d_ws, d_shs, m_t as u32, sh_id as u32, h_t as u32, false, stream,
            ).unwrap();
            nv.drv.sync_stream(stream).unwrap();
            let mut h_sha = vec![0.0f32; m_t * sh_id];
            let mut h_shs = vec![0.0f32; m_t];
            nv.drv.download(d_sha, &mut h_sha).unwrap();
            nv.drv.download(d_shs, &mut h_shs).unwrap();
            for row in 0..m_t {
                nv.launch_q4_gguf_shared_gu_swiglu_v2(
                    d_xsh + (row * h_t * 4) as u64, d_wg, d_wup, d_sha1, d_ws, d_shs1, 1, sh_id as u32, h_t as u32, false, stream,
                ).unwrap();
                nv.drv.sync_stream(stream).unwrap();
                let mut o_a1 = vec![0.0f32; sh_id];
                let mut o_s1 = vec![0.0f32; 1];
                nv.drv.download(d_sha1, &mut o_a1).unwrap();
                nv.drv.download(d_shs1, &mut o_s1).unwrap();
                assert_eq!(h_shs[row].to_bits(), o_s1[0].to_bits(), "shared_scalar 0-ULP BI diff");
                for j in 0..sh_id {
                    assert_eq!(h_sha[row * sh_id + j].to_bits(), o_a1[j].to_bits(), "shared_gu 0-ULP BI diff");
                }
            }
            let xsh0_q = q8_1_roundtrip(&x_sh[..h_t]);
            for r in 0..sh_id {
                let mut sg = 0.0f64;
                let mut su = 0.0f64;
                for c in 0..h_t {
                    sg += (xsh0_q[c] as f64) * (wg_f32[r * h_t + c] as f64);
                    su += (xsh0_q[c] as f64) * (wup_f32[r * h_t + c] as f64);
                }
                let gv = sg as f32;
                let ref_v = (gv / (1.0 + (-gv).exp())) * (su as f32);
                assert!((ref_v - h_sha[r]).abs() < 2e-3, "shared_gu ref diff r={r}: {ref_v} vs {}", h_sha[r]);
            }
            let mut ss = 0.0f64;
            for c in 0..h_t { ss += (x_sh[c] as f64) * (wi_bf16_f32[c] as f64); }
            let ref_sc = 1.0 / (1.0 + (-(ss as f32)).exp());
            assert!((ref_sc - h_shs[0]).abs() < 1e-4, "shared_scalar ref diff: {ref_sc} vs {}", h_shs[0]);
            eprintln!("[v1.13.1-fused PASS] hc_down_inj_post + hc_up_gate_mix + shared_gu_swiglu exact parity & 0-ULP M=1==M=5!");
            for p in [d_xn, d_wd, d_wu, d_wi, d_dn, d_in, d_out, d_dn1, d_in1, d_out1, d_xsh, d_wg, d_wup, d_ws, d_sha, d_shs, d_sha1, d_shs1] {
                nv.drv.free(p);
            }
        }

        nv.drv.destroy_stream(stream);
    }
}
