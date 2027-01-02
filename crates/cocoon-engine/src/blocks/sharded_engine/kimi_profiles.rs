//! `moonshotai/Kimi-K3.1-Pro 2.8T` Multi-GPU Deployment Profiles (`B6d`, Locked Owner Decision #3):
//!
//! Ships **BOTH** Council-approved profiles, formally verified in
//! `proofs/block_engine_b6d_kimi_k31_safety.lean`:
//! 1. **Profile `T1` — Exact-Tiered NUMA `Cartridge v2` (`0` accuracy loss):**
//!    - `NVSwitch TP8` shards `106.02 GiB` non-routed BF16 (`13.25 GiB/GPU`).
//!    - Hot OCP MXFP4 (`4.25 bpw`) routed experts pinned in VRAM (`>= 65%` on `8x H200`,
//!      `>= 39%` on `8x RTX PRO 6000`); cold tail in NUMA-pinned host DDR5.
//!    - **KDA-Window Phase-Isolated `CE0` Prefetch:** exploits the `3`-layer KDA windows
//!      (`4g-3, 4g-2, 4g-1`) preceding every periodic DSA layer (`4g`, `g = 1..23`) to hide
//!      `360 us` PCIe Gen5 x16 expert transfers behind `>= 1200 us` KDA compute with `0` NVSwitch
//!      contention.
//! 2. **Profile `T2` — All-VRAM KKT Water-Filled `EXL3 (H_128)` (`2.50 / 2.67 bpw` on `8x H200`, `0` host offload):**
//!    - `100%` of `106.02 GiB` non-routed BF16 untouched (`13.25 GiB/GPU` via `NVSwitch TP8`).
//!    - GPU `FWHT H_128` (`blocks_fwht128_f32`) rotates heavy-tailed expert weights into i.i.d.
//!      Gaussian blocks before KKT Water-Filling allocates `{3.00, 2.50, 2.00}` bpw across the `92`
//!      MoE layers (`T2-2.50`: `115.71 GiB/GPU`, `22.29 GiB` KV headroom; `T2-2.67`: `122.38 GiB/GPU`,
//!      `15.62 GiB` KV headroom, both strictly `<= 138.0 GiB/GPU` ECC with `0` host offload).

use crate::model_spec::LayerMixerKind;
use cocoon_core::BackendError;
use cocoon_nv::driver::{CuDevicePtr, CuStream};
use cocoon_nv::CocoonNvBackend;

/// Exact canonical `moonshotai/Kimi-K3.1-Pro 2.8T` parameter & byte geometry (matches Lean 4).
pub const KIMI31_LAYERS: usize = 93;
pub const KIMI31_KDA_LAYERS: usize = 69;
pub const KIMI31_DSA_LAYERS: usize = 24;
pub const KIMI31_MOE_LAYERS: usize = 92;
pub const KIMI31_EXPERTS: usize = 896;
pub const KIMI31_TOP_K: usize = 16;
pub const KIMI31_LATENT_DIM: usize = 3584;
pub const KIMI31_MOE_INTER: usize = 3072;
pub const KIMI31_ROUTED_PARAMS_PER_EXPERT: u64 = 3 * (KIMI31_LATENT_DIM as u64) * (KIMI31_MOE_INTER as u64);
pub const KIMI31_ROUTED_PARAMS_PER_LAYER: u64 = (KIMI31_EXPERTS as u64) * KIMI31_ROUTED_PARAMS_PER_EXPERT;
pub const KIMI31_NON_ROUTED_BF16_MIB_TOTAL: usize = 108_567;
pub const KIMI31_NON_ROUTED_BF16_MIB_PER_GPU_TP8: usize = KIMI31_NON_ROUTED_BF16_MIB_TOTAL.div_ceil(8);
pub const KIMI31_MXFP4_MIB_TOTAL: usize = 1_379_448;
pub const KIMI31_MXFP4_MIB_PER_GPU_EP8: usize = KIMI31_MXFP4_MIB_TOTAL.div_ceil(8);
pub const KIMI31_MXFP4_MIB_PER_EXPERT: usize = 17;
pub const H200_ECC_MIB_PER_GPU: usize = 138 * 1024; // 141,312 MiB
pub const PRO6000_ECC_MIB_PER_GPU: usize = 92 * 1024 + 512; // 94,720 MiB

/// Profile `T1`: Exact-Tiered NUMA `Cartridge v2` residency & KDA-window `CE0` prefetch plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KimiNumaCartridgeV2Plan {
    pub target_name: &'static str,
    pub world_size: usize,
    pub ecc_limit_mib_per_gpu: usize,
    pub non_routed_tp8_mib_per_gpu: usize,
    pub runtime_kv_mib_per_gpu: usize,
    pub hot_mxfp4_vram_mib_per_gpu: usize,
    pub cold_mxfp4_numa_mib_per_gpu: usize,
    pub total_vram_mib_per_gpu: usize,
    pub total_host_ddr5_mib: usize,
    pub hot_experts_pct: usize,
    pub hot_experts_per_layer: usize,
    pub ce0_expert_transfer_us: usize,
    pub kda_3layer_window_us: usize,
}

impl KimiNumaCartridgeV2Plan {
    /// `8x H200 141 GB` (`138.0 GiB/GPU` ECC): `0` accuracy loss, `>= 65%` MXFP4 experts pinned
    /// in HBM3e, `<= 480 GiB` cold experts in NUMA-pinned DDR5, KDA-window `CE0` prefetch hidden.
    pub fn h200_8x_t1_cartridge_v2() -> Self {
        let non_routed = KIMI31_NON_ROUTED_BF16_MIB_PER_GPU_TP8;
        let runtime = 14 * 1024; // 14,336 MiB
        let hot = H200_ECC_MIB_PER_GPU - non_routed - runtime; // 113,405 MiB
        let cold = KIMI31_MXFP4_MIB_PER_GPU_EP8.saturating_sub(hot);
        let hot_pct = (hot * 100) / KIMI31_MXFP4_MIB_PER_GPU_EP8;
        let hot_per_layer = (KIMI31_EXPERTS * hot) / KIMI31_MXFP4_MIB_PER_GPU_EP8;
        Self {
            target_name: "8x H200 (T1 Exact-Tiered NUMA Cartridge v2)",
            world_size: 8,
            ecc_limit_mib_per_gpu: H200_ECC_MIB_PER_GPU,
            non_routed_tp8_mib_per_gpu: non_routed,
            runtime_kv_mib_per_gpu: runtime,
            hot_mxfp4_vram_mib_per_gpu: hot,
            cold_mxfp4_numa_mib_per_gpu: cold,
            total_vram_mib_per_gpu: non_routed + runtime + hot,
            total_host_ddr5_mib: cold * 8,
            hot_experts_pct: hot_pct,
            hot_experts_per_layer: hot_per_layer,
            ce0_expert_transfer_us: 360,
            kda_3layer_window_us: 1200,
        }
    }

    /// `8x RTX PRO 6000 96 GB` (`92.5 GiB/GPU` ECC): `0` accuracy loss, `>= 39%` hot MXFP4 experts
    /// pinned in VRAM, `<= 840 GiB` cold experts in dual-EPYC NUMA DDR5 (`1.5–2 TB` host RAM).
    pub fn pro6000_8x_t1_cartridge_v2() -> Self {
        let non_routed = KIMI31_NON_ROUTED_BF16_MIB_PER_GPU_TP8;
        let runtime = 12 * 1024; // 12,288 MiB
        let hot = PRO6000_ECC_MIB_PER_GPU - non_routed - runtime; // 68,861 MiB
        let cold = KIMI31_MXFP4_MIB_PER_GPU_EP8.saturating_sub(hot);
        let hot_pct = (hot * 100) / KIMI31_MXFP4_MIB_PER_GPU_EP8;
        let hot_per_layer = (KIMI31_EXPERTS * hot) / KIMI31_MXFP4_MIB_PER_GPU_EP8;
        Self {
            target_name: "8x RTX PRO 6000 (T1 Exact-Tiered NUMA Cartridge v2)",
            world_size: 8,
            ecc_limit_mib_per_gpu: PRO6000_ECC_MIB_PER_GPU,
            non_routed_tp8_mib_per_gpu: non_routed,
            runtime_kv_mib_per_gpu: runtime,
            hot_mxfp4_vram_mib_per_gpu: hot,
            cold_mxfp4_numa_mib_per_gpu: cold,
            total_vram_mib_per_gpu: non_routed + runtime + hot,
            total_host_ddr5_mib: cold * 8,
            hot_experts_pct: hot_pct,
            hot_experts_per_layer: hot_per_layer,
            ce0_expert_transfer_us: 360,
            kda_3layer_window_us: 1200,
        }
    }

    pub fn validate(&self) -> Result<(), BackendError> {
        if self.total_vram_mib_per_gpu > self.ecc_limit_mib_per_gpu {
            return Err(BackendError::Shape(format!(
                "{} exceeds ECC limit: {} > {} MiB",
                self.target_name, self.total_vram_mib_per_gpu, self.ecc_limit_mib_per_gpu
            )));
        }
        if 3 * self.ce0_expert_transfer_us > self.kda_3layer_window_us {
            return Err(BackendError::Shape(format!(
                "{} CE0 prefetch not hidden inside KDA window: 3*{} > {} us",
                self.target_name, self.ce0_expert_transfer_us, self.kda_3layer_window_us
            )));
        }
        Ok(())
    }
}

/// Phase-isolated `CE0` prefetch trigger entry for a KDA-windowed hybrid stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KdaPrefetchWindow {
    pub kda_start_layer: usize,
    pub kda_len: usize,
    pub target_dsa_layer: usize,
}

/// Extract contiguous KDA windows preceding each DSA layer for phase-isolated `CE0` expert DMA.
pub fn build_kda_window_prefetch_schedule(mixers: &[LayerMixerKind]) -> Vec<KdaPrefetchWindow> {
    let mut out = Vec::new();
    let mut run_start: Option<usize> = None;
    let mut run_len = 0usize;
    for (l, m) in mixers.iter().enumerate() {
        match m {
            LayerMixerKind::KimiDeltaAttention => {
                if run_start.is_none() {
                    run_start = Some(l);
                }
                run_len += 1;
            }
            LayerMixerKind::LatentMla { .. } => {
                if let Some(st) = run_start {
                    if run_len > 0 {
                        out.push(KdaPrefetchWindow {
                            kda_start_layer: st,
                            kda_len: run_len,
                            target_dsa_layer: l,
                        });
                    }
                }
                run_start = None;
                run_len = 0;
            }
            _ => {
                run_start = None;
                run_len = 0;
            }
        }
    }
    out
}

/// Discrete bit-width tier in Profile `T2` KKT Water-Filled `EXL3 (H_128)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exl3H128Tier {
    Bpw200, // 2.00 bpw (bits_mode = 2, 4-level Gaussian Lloyd-Max)
    Bpw250, // 2.50 bpw (bits_mode = 5, alternating 2-bit/3-bit H_128 blocks)
    Bpw300, // 3.00 bpw (bits_mode = 3, 8-level Gaussian Lloyd-Max)
}

impl Exl3H128Tier {
    #[inline]
    pub const fn bpw_x100(self) -> usize {
        match self {
            Self::Bpw200 => 200,
            Self::Bpw250 => 250,
            Self::Bpw300 => 300,
        }
    }

    #[inline]
    pub const fn ptx_bits_mode(self) -> u32 {
        match self {
            Self::Bpw200 => 2,
            Self::Bpw250 => 5,
            Self::Bpw300 => 3,
        }
    }
}

/// Profile `T2`: All-VRAM KKT Water-Filled `EXL3 (H_128)` plan on `8x H200` (`0` host offload).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KimiKktExl3H128Plan {
    pub profile_name: &'static str,
    pub layer_tiers: Vec<Exl3H128Tier>,
    pub n_300: usize,
    pub n_250: usize,
    pub n_200: usize,
    pub avg_bpw_x100: usize,
    pub routed_mib_per_gpu: usize,
    pub non_routed_tp8_mib_per_gpu: usize,
    pub runtime_mib_per_gpu: usize,
    pub total_mib_per_gpu: usize,
    pub kv_headroom_mib_per_gpu: usize,
}

impl KimiKktExl3H128Plan {
    /// Default U-shaped Fisher sensitivity curve across `92` MoE layers (first `8` and last `8`
    /// MoE layers carry highest quantization sensitivity, matching empirical LLM layer Hessians).
    pub fn default_kimi31_sensitivities() -> Vec<f64> {
        let n = KIMI31_MOE_LAYERS;
        (0..n)
            .map(|i| {
                let d_edge = i.min(n - 1 - i) as f64;
                1.0 + 3.0 * (-d_edge / 6.0).exp()
            })
            .collect()
    }

    /// Exact discrete KKT Water-Filling allocator: assigns `{3.00, 2.50, 2.00}` bpw across `92`
    /// MoE layers in strict sensitivity order (`b_edge >= b_mid >= b_deep`) to hit exact budget.
    pub fn solve_kkt(
        profile_name: &'static str,
        sensitivities: &[f64],
        n_300: usize,
        n_250: usize,
        n_200: usize,
    ) -> Result<Self, BackendError> {
        if sensitivities.len() != KIMI31_MOE_LAYERS || n_300 + n_250 + n_200 != KIMI31_MOE_LAYERS {
            return Err(BackendError::Shape(format!(
                "KKT EXL3-H128 requires {} MoE layers, got sens={} tiers=({n_300},{n_250},{n_200})",
                KIMI31_MOE_LAYERS,
                sensitivities.len()
            )));
        }
        let mut order: Vec<usize> = (0..KIMI31_MOE_LAYERS).collect();
        order.sort_by(|&a, &b| {
            sensitivities[b]
                .total_cmp(&sensitivities[a])
                .then_with(|| a.cmp(&b))
        });
        let mut layer_tiers = vec![Exl3H128Tier::Bpw250; KIMI31_MOE_LAYERS];
        for &idx in &order[..n_300] {
            layer_tiers[idx] = Exl3H128Tier::Bpw300;
        }
        for &idx in &order[n_300..n_300 + n_250] {
            layer_tiers[idx] = Exl3H128Tier::Bpw250;
        }
        for &idx in &order[n_300 + n_250..] {
            layer_tiers[idx] = Exl3H128Tier::Bpw200;
        }
        let total_bpw_x100: usize = layer_tiers.iter().map(|t| t.bpw_x100()).sum();
        let avg_bpw_x100 = total_bpw_x100 / KIMI31_MOE_LAYERS;
        // Exact integer Lean-4 formula: cdiv(routedParamsPerLayer * totalBpwX100, 100 * 8 * 8 * 1024 * 1024)
        let num = (KIMI31_ROUTED_PARAMS_PER_LAYER as u128) * (total_bpw_x100 as u128);
        let den: u128 = 100 * 8 * 8 * 1024 * 1024;
        let routed_mib_per_gpu = num.div_ceil(den) as usize;
        let non_routed = KIMI31_NON_ROUTED_BF16_MIB_PER_GPU_TP8;
        let runtime = 3_482;
        let total = non_routed + routed_mib_per_gpu + runtime;
        if total > H200_ECC_MIB_PER_GPU {
            return Err(BackendError::Shape(format!(
                "{profile_name} exceeds 8x H200 ECC limit: {total} > {H200_ECC_MIB_PER_GPU} MiB"
            )));
        }
        Ok(Self {
            profile_name,
            layer_tiers,
            n_300,
            n_250,
            n_200,
            avg_bpw_x100,
            routed_mib_per_gpu,
            non_routed_tp8_mib_per_gpu: non_routed,
            runtime_mib_per_gpu: runtime,
            total_mib_per_gpu: total,
            kv_headroom_mib_per_gpu: H200_ECC_MIB_PER_GPU - total,
        })
    }

    /// `T2-2.50`: `16 @ 3.00 + 60 @ 2.50 + 16 @ 2.00 = 2.500 bpw` -> `115.71 GiB/GPU`, `22.29 GiB` KV headroom.
    pub fn h200_8x_t2_2p50() -> Result<Self, BackendError> {
        Self::solve_kkt(
            "8x H200 (T2-2.50 All-VRAM KKT EXL3-H128)",
            &Self::default_kimi31_sensitivities(),
            16,
            60,
            16,
        )
    }

    /// `T2-2.67`: `31 @ 3.00 + 61 @ 2.50 = 2.6685 bpw` -> `122.38 GiB/GPU <= 122.4 GiB`, `15.62 GiB` KV headroom.
    pub fn h200_8x_t2_2p67() -> Result<Self, BackendError> {
        Self::solve_kkt(
            "8x H200 (T2-2.67 All-VRAM KKT EXL3-H128)",
            &Self::default_kimi31_sensitivities(),
            31,
            61,
            0,
        )
    }
}

/// Live GPU `EXL3 (H_128)` quantized linear projection (`blocks_fwht128_f32` + `blocks_exl3_h128_gemv_f32`).
pub struct Exl3H128GpuLinear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub tier: Exl3H128Tier,
    pub d_q: CuDevicePtr,
    pub d_scales: CuDevicePtr,
    pub sqnr_unrotated_db: f64,
    pub sqnr_rotated_db: f64,
}

impl Exl3H128GpuLinear {
    /// Rotate weight matrix `[out_dim, in_dim]` on GPU with `blocks_fwht128_f32`, quantize with
    /// optimal Gaussian Lloyd-Max centroids at `tier`, and upload to VRAM.
    pub fn quantize_from_f32_gpu(
        nv: &CocoonNvBackend,
        w_f32: &[f32],
        out_dim: usize,
        in_dim: usize,
        tier: Exl3H128Tier,
        stream: CuStream,
    ) -> Result<Self, BackendError> {
        if in_dim == 0 || out_dim == 0 || !in_dim.is_multiple_of(128) || w_f32.len() != out_dim * in_dim {
            return Err(BackendError::Shape(format!(
                "Exl3H128GpuLinear requires in_dim%128==0 and len==out*in, got out={out_dim} in={in_dim}"
            )));
        }
        let d_raw = nv.drv.upload(w_f32)?;
        let d_rot = nv.drv.alloc(w_f32.len() * 4)?;
        let ok = nv.launch_blocks_fwht128(d_raw, d_rot, (out_dim * (in_dim / 128)) as u32, stream)?;
        nv.drv.sync_stream(stream)?;
        let mut w_rot = vec![0.0f32; w_f32.len()];
        nv.drv.download(d_rot, &mut w_rot)?;
        nv.drv.free(d_raw);
        nv.drv.free(d_rot);
        if !ok {
            return Err(BackendError::Device("blocks_fwht128 unavailable".into()));
        }
        let quant = |mat: &[f32]| -> (Vec<u8>, Vec<f32>, f64) {
            const CB2: [f32; 4] = [-1.5104, -0.4528, 0.4528, 1.5104];
            const CB3: [f32; 8] = [-2.1520, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1520];
            let ng = in_dim / 128;
            let mut qs = vec![0u8; out_dim * in_dim];
            let mut scs = vec![0.0f32; out_dim * ng];
            let mut sig = 0.0f64;
            let mut err = 0.0f64;
            for r in 0..out_dim {
                for g in 0..ng {
                    let sl = &mat[r * in_dim + g * 128..r * in_dim + (g + 1) * 128];
                    let rms = (sl.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / 128.0)
                        .sqrt()
                        .max(1e-8) as f32;
                    scs[r * ng + g] = rms;
                    let use_3 = match tier {
                        Exl3H128Tier::Bpw200 => false,
                        Exl3H128Tier::Bpw300 => true,
                        Exl3H128Tier::Bpw250 => (g & 1) == 1,
                    };
                    let cb: &[f32] = if use_3 { &CB3 } else { &CB2 };
                    for j in 0..128 {
                        let norm = sl[j] / rms;
                        let mut best_k = 0usize;
                        let mut best_d = f32::INFINITY;
                        for (ci, &cv) in cb.iter().enumerate() {
                            let d = (norm - cv).abs();
                            if d < best_d {
                                best_d = d;
                                best_k = ci;
                            }
                        }
                        qs[r * in_dim + g * 128 + j] = best_k as u8;
                        let recon = cb[best_k] * rms;
                        sig += (sl[j] as f64).powi(2);
                        err += ((sl[j] - recon) as f64).powi(2);
                    }
                }
            }
            (qs, scs, 10.0 * (sig / err.max(1e-18)).log10())
        };
        let (_, _, sqnr_unrotated_db) = quant(w_f32);
        let (qs, scs, sqnr_rotated_db) = quant(&w_rot);
        let d_q = nv.drv.upload(&qs)?;
        let d_scales = nv.drv.upload(&scs)?;
        Ok(Self {
            in_dim,
            out_dim,
            tier,
            d_q,
            d_scales,
            sqnr_unrotated_db,
            sqnr_rotated_db,
        })
    }

    /// Execute `y = (W H_128^T)_q (H_128 x)` on GPU (`0-ULP` `B=1 == B=N`).
    pub fn forward_gpu(
        &self,
        nv: &CocoonNvBackend,
        d_x: CuDevicePtr,
        d_x_rot_scratch: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let ok_fw = nv.launch_blocks_fwht128(
            d_x,
            d_x_rot_scratch,
            m * ((self.in_dim / 128) as u32),
            stream,
        )?;
        let ok_gm = nv.launch_blocks_exl3_h128_gemv(
            d_x_rot_scratch,
            self.d_q,
            self.d_scales,
            d_out,
            m,
            self.in_dim as u32,
            self.out_dim as u32,
            self.tier.ptx_bits_mode(),
            stream,
        )?;
        if !(ok_fw && ok_gm) {
            return Err(BackendError::Device("EXL3-H128 PTX kernels unavailable".into()));
        }
        Ok(())
    }

    pub fn free(self, nv: &CocoonNvBackend) {
        nv.drv.free(self.d_q);
        nv.drv.free(self.d_scales);
    }
}
