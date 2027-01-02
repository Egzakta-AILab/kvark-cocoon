//! Bit-Exact (`0-ULP`) Hybrid CPU AVX2+FMA3 / Scalar NVFP4 MoE Execution (`cpu_nvfp4_moe.rs`).
//!
//! Computes cold Host-RAM routed MoE experts directly out of pinned `ram_slabs` on CPU cores
//! in parallel with GPU hot-VRAM experts + shared expert, eliminating PCIe weight transfers
//! during decode (`M=1..8`) and DFlash2 block verification while preserving **exact 0-ULP
//! IEEE-754 bit-identity** with `ptx_sm120_fast4.rs` (`sm120_nvfp4_moe_ptrtbl_bn1_v2_gu` &
//! `sm120_nvfp4_moe_ptrtbl_w1_v2_down`) across every VRAM placement budget (`8 GB .. 96 GB`).
//!
//! Zero external crates: uses `std::arch::x86_64` AVX2+FMA3 (zero `libm`/`fmaf` DLL calls,
//! 4-group SIMD nibble unpacking + 8-group parallel IEEE-754 tree reduction + 2-row fused
//! activation reuse) with an exact scalar fallback for non-AVX2 / ARM64 hosts, plus a
//! lock-free spin-barrier work-stealing thread pool (zero mutex/syscall overhead during
//! active decode, 0% CPU when idle).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use cocoon_core::BackendError;
use cocoon_nv::driver::{CuDevicePtr, CudaDriver, PinnedHostBuf};

use crate::qwen4::build_e4m3_lut;

/// Exact E2M1 nibbles mapped to `f32`, with nibble `0x8` (`-0.0`) normalized to `+0.0`
/// to match `emit_clear_neg0_nibs` in `ptx_sm120_fast4.rs`.
const E2M1_F32_CANON: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Canonical IEEE-754 polynomial `silu(g) * u`, bit-for-bit identical to
/// `emit_silu_mul_canon_f32` in `ptx_sm120_fast4.rs` (max relative error `3.55e-7` vs `f64`).
#[inline(always)]
pub fn silu_mul_canon_f32(g: f32, u: f32) -> f32 {
    let mut z = -g;
    if z < -87.0f32 {
        z = -87.0f32;
    }
    if z > 87.0f32 {
        z = 87.0f32;
    }
    let t = z * f32::from_bits(0x3FB8_AA3B);
    let ki = t.round_ties_even() as i32;
    let f = t - (ki as f32);
    let mut p = f.mul_add(f32::from_bits(0x3AAF_9324), f32::from_bits(0x3C1E_722A));
    p = f.mul_add(p, f32::from_bits(0x3D63_578A));
    p = f.mul_add(p, f32::from_bits(0x3E75_FCC9));
    p = f.mul_add(p, f32::from_bits(0x3F31_7218));
    p = f.mul_add(p, 1.0f32);
    let pow2k = f32::from_bits(((ki + 127) as u32) << 23);
    let sig = 1.0f32 / (p * pow2k + 1.0f32);
    (g * sig) * u
}

/// Hardware FMA3 version of `silu_mul_canon_f32` (zero `ucrtbase!fmaf`/`rintf` calls on MSVC).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn silu_mul_canon_f32_fma(g: f32, u: f32) -> f32 {
    use std::arch::x86_64::*;
    let mut z = -g;
    if z < -87.0f32 {
        z = -87.0f32;
    }
    if z > 87.0f32 {
        z = 87.0f32;
    }
    let t = z * f32::from_bits(0x3FB8_AA3B);
    let tv = _mm_set_ss(t);
    let kv = _mm_round_ss::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(tv, tv);
    let ki = _mm_cvtss_si32(kv);
    let fv = _mm_sub_ss(tv, kv);
    let mut pv = _mm_fmadd_ss(
        fv,
        _mm_set_ss(f32::from_bits(0x3AAF_9324)),
        _mm_set_ss(f32::from_bits(0x3C1E_722A)),
    );
    pv = _mm_fmadd_ss(fv, pv, _mm_set_ss(f32::from_bits(0x3D63_578A)));
    pv = _mm_fmadd_ss(fv, pv, _mm_set_ss(f32::from_bits(0x3E75_FCC9)));
    pv = _mm_fmadd_ss(fv, pv, _mm_set_ss(f32::from_bits(0x3F31_7218)));
    pv = _mm_fmadd_ss(fv, pv, _mm_set_ss(1.0f32));
    let p = _mm_cvtss_f32(pv);
    let pow2k = f32::from_bits(((ki + 127) as u32) << 23);
    let sig = 1.0f32 / (p * pow2k + 1.0f32);
    (g * sig) * u
}

/// Reduce 32 group lane totals in exact GPU `shfl.sync.bfly.b32` (`16, 8, 4, 2, 1`) tree order.
#[inline(always)]
fn reduce32_canon(lanes: &[f32; 32]) -> f32 {
    let mut a = [0.0f32; 16];
    for i in 0..16 {
        a[i] = lanes[i] + lanes[i + 16];
    }
    let mut b = [0.0f32; 8];
    for i in 0..8 {
        b[i] = a[i] + a[i + 8];
    }
    let c0 = b[0] + b[4];
    let c1 = b[1] + b[5];
    let c2 = b[2] + b[6];
    let c3 = b[3] + b[7];
    let d0 = c0 + c2;
    let d1 = c1 + c3;
    d0 + d1
}

/// AVX2 reduction of 4 `__m256` registers (`lanes[0..8], [8..16], [16..24], [24..32]`)
/// in exact `shfl.sync.bfly.b32` (`16, 8, 4, 2, 1`) IEEE-754 order (0-ULP identical).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn reduce32_avx2(
    l0: std::arch::x86_64::__m256,
    l1: std::arch::x86_64::__m256,
    l2: std::arch::x86_64::__m256,
    l3: std::arch::x86_64::__m256,
) -> f32 {
    use std::arch::x86_64::*;
    let a0 = _mm256_add_ps(l0, l2); // lanes[0..8] + lanes[16..24]
    let a1 = _mm256_add_ps(l1, l3); // lanes[8..16] + lanes[24..32]
    let b = _mm256_add_ps(a0, a1);  // a[0..8] + a[8..16]
    let c = _mm_add_ps(_mm256_castps256_ps128(b), _mm256_extractf128_ps(b, 1)); // [b0+b4, b1+b5, b2+b6, b3+b7]
    let d = _mm_add_ps(c, _mm_movehl_ps(c, c)); // [c0+c2, c1+c3, ...]
    _mm_cvtss_f32(_mm_add_ss(d, _mm_shuffle_ps(d, d, 1)))
}

/// Reduce 4 group product vectors (`vp0..vp3`, each `[p0..p7]`) into one `__m128` holding
/// `[gdot(0), gdot(1), gdot(2), gdot(3)]` in exact `((p0+p4)+(p2+p6)) + ((p1+p5)+(p3+p7))` order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum4_groups_canon(
    vp0: std::arch::x86_64::__m256,
    vp1: std::arch::x86_64::__m256,
    vp2: std::arch::x86_64::__m256,
    vp3: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    let q0 = _mm_add_ps(_mm256_castps256_ps128(vp0), _mm256_extractf128_ps(vp0, 1));
    let q1 = _mm_add_ps(_mm256_castps256_ps128(vp1), _mm256_extractf128_ps(vp1, 1));
    let q2 = _mm_add_ps(_mm256_castps256_ps128(vp2), _mm256_extractf128_ps(vp2, 1));
    let q3 = _mm_add_ps(_mm256_castps256_ps128(vp3), _mm256_extractf128_ps(vp3, 1));
    let t0 = _mm_unpacklo_ps(q0, q1); // [q0_0, q1_0, q0_1, q1_1]
    let t2 = _mm_unpackhi_ps(q0, q1); // [q0_2, q1_2, q0_3, q1_3]
    let t1 = _mm_unpacklo_ps(q2, q3); // [q2_0, q3_0, q2_1, q3_1]
    let t3 = _mm_unpackhi_ps(q2, q3); // [q2_2, q3_2, q2_3, q3_3]
    let s01 = _mm_add_ps(t0, t2);     // [r0(0), r0(1), r1(0), r1(1)]
    let s23 = _mm_add_ps(t1, t3);     // [r0(2), r0(3), r1(2), r1(3)]
    let r0 = _mm_movelh_ps(s01, s23); // [r0(0), r0(1), r0(2), r0(3)]
    let r1 = _mm_movehl_ps(s23, s01); // [r1(0), r1(1), r1(2), r1(3)]
    _mm_add_ps(r0, r1)                // [gdot(0), gdot(1), gdot(2), gdot(3)]
}

/// Deinterleave contiguous `[M, K]` FP32 activations into even/odd `[M, K/2]` slices
/// for zero-shuffle AVX2 group loads. When `scale_half` is true, multiplies by `0.5f32`
/// (exact exponent `-1`, 0-ULP bit-identical for all normal finite floats) so inner AVX2
/// NVFP4 loops avoid two `vmulps` instructions per 16-element group.
#[inline]
pub fn deinterleave_even_odd(x: &[f32], x_even: &mut [f32], x_odd: &mut [f32], scale_half: bool) {
    let pairs = x.len() / 2;
    debug_assert_eq!(x_even.len(), pairs);
    debug_assert_eq!(x_odd.len(), pairs);
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && pairs >= 8 {
        unsafe {
            deinterleave_even_odd_avx2(
                x.as_ptr(),
                x_even.as_mut_ptr(),
                x_odd.as_mut_ptr(),
                pairs,
                scale_half,
            );
        }
        return;
    }
    let s = if scale_half { 0.5f32 } else { 1.0f32 };
    for i in 0..pairs {
        unsafe {
            *x_even.get_unchecked_mut(i) = *x.get_unchecked(i * 2) * s;
            *x_odd.get_unchecked_mut(i) = *x.get_unchecked(i * 2 + 1) * s;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn deinterleave_even_odd_avx2(
    src: *const f32,
    dst_e: *mut f32,
    dst_o: *mut f32,
    pairs: usize,
    scale_half: bool,
) {
    use std::arch::x86_64::*;
    let half = _mm256_set1_ps(0.5f32);
    let mut i = 0usize;
    let lim = pairs & !7;
    if scale_half {
        while i < lim {
            let v0 = _mm256_loadu_ps(src.add(i * 2));
            let v1 = _mm256_loadu_ps(src.add(i * 2 + 8));
            let ev_shuf = _mm256_shuffle_ps::<0x88>(v0, v1);
            let od_shuf = _mm256_shuffle_ps::<0xDD>(v0, v1);
            let ev = _mm256_mul_ps(
                _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(ev_shuf))),
                half,
            );
            let od = _mm256_mul_ps(
                _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(od_shuf))),
                half,
            );
            _mm256_storeu_ps(dst_e.add(i), ev);
            _mm256_storeu_ps(dst_o.add(i), od);
            i += 8;
        }
        while i < pairs {
            *dst_e.add(i) = *src.add(i * 2) * 0.5f32;
            *dst_o.add(i) = *src.add(i * 2 + 1) * 0.5f32;
            i += 1;
        }
    } else {
        while i < lim {
            let v0 = _mm256_loadu_ps(src.add(i * 2));
            let v1 = _mm256_loadu_ps(src.add(i * 2 + 8));
            let ev_shuf = _mm256_shuffle_ps::<0x88>(v0, v1);
            let od_shuf = _mm256_shuffle_ps::<0xDD>(v0, v1);
            let ev = _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(ev_shuf)));
            let od = _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(od_shuf)));
            _mm256_storeu_ps(dst_e.add(i), ev);
            _mm256_storeu_ps(dst_o.add(i), od);
            i += 8;
        }
        while i < pairs {
            *dst_e.add(i) = *src.add(i * 2);
            *dst_o.add(i) = *src.add(i * 2 + 1);
            i += 1;
        }
    }
}

#[inline(always)]
fn dot16_scalar_canon(w8: &[u8], x_even: &[f32], x_odd: &[f32]) -> f32 {
    let mut p = [0.0f32; 8];
    for k in 0..8 {
        let byte = unsafe { *w8.get_unchecked(k) };
        let we = E2M1_F32_CANON[(byte & 0x0F) as usize];
        let wo = E2M1_F32_CANON[(byte >> 4) as usize];
        let xe = unsafe { *x_even.get_unchecked(k) };
        let xo = unsafe { *x_odd.get_unchecked(k) };
        p[k] = wo.mul_add(xo, we * xe);
    }
    let q0 = p[0] + p[4];
    let q1 = p[1] + p[5];
    let q2 = p[2] + p[6];
    let q3 = p[3] + p[7];
    (q0 + q2) + (q1 + q3)
}

/// Unpack 4 consecutive NVFP4 groups (32 bytes = 64 weights) and compute `hsum4_groups_canon`
/// for TWO rows (`wa`, `wb`) at `r_cnt == 1` with <= 10 live YMM registers (ZERO stack spills!).
/// Expects pre-halved `xe_ptr` / `xo_ptr` (`0.5 * x`, 0-ULP exact!) so zero `vmulps(..., half)` needed.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot4_groups_2rows_r1_avx2(
    wa32: *const u8,
    wb32: *const u8,
    xe_ptr: *const f32,
    xo_ptr: *const f32,
    lut_i8: std::arch::x86_64::__m256i,
    mask_0f: std::arch::x86_64::__m256i,
) -> (std::arch::x86_64::__m128, std::arch::x86_64::__m128) {
    use std::arch::x86_64::*;
    let rawa = _mm256_loadu_si256(wa32 as *const __m256i);
    let rawb = _mm256_loadu_si256(wb32 as *const __m256i);
    let wea_i8 = _mm256_shuffle_epi8(lut_i8, _mm256_and_si256(rawa, mask_0f));
    let woa_i8 = _mm256_shuffle_epi8(lut_i8, _mm256_and_si256(_mm256_srli_epi16(rawa, 4), mask_0f));
    let web_i8 = _mm256_shuffle_epi8(lut_i8, _mm256_and_si256(rawb, mask_0f));
    let wob_i8 = _mm256_shuffle_epi8(lut_i8, _mm256_and_si256(_mm256_srli_epi16(rawb, 4), mask_0f));

    let wea_lo = _mm256_castsi256_si128(wea_i8);
    let woa_lo = _mm256_castsi256_si128(woa_i8);
    let web_lo = _mm256_castsi256_si128(web_i8);
    let wob_lo = _mm256_castsi256_si128(wob_i8);

    // Group 0
    let xe = _mm256_loadu_ps(xe_ptr);
    let xo = _mm256_loadu_ps(xo_ptr);
    let vpa0 = _mm256_fmadd_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(woa_lo)), xo,
        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wea_lo)), xe),
    );
    let vpb0 = _mm256_fmadd_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wob_lo)), xo,
        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(web_lo)), xe),
    );
    let qa0 = _mm_add_ps(_mm256_castps256_ps128(vpa0), _mm256_extractf128_ps(vpa0, 1));
    let qb0 = _mm_add_ps(_mm256_castps256_ps128(vpb0), _mm256_extractf128_ps(vpb0, 1));

    // Group 1 + immediate fold into sa01 / sb01 (reduces live XMM pressure by 2 regs)
    let xe = _mm256_loadu_ps(xe_ptr.add(8));
    let xo = _mm256_loadu_ps(xo_ptr.add(8));
    let vpa1 = _mm256_fmadd_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(woa_lo))), xo,
        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(wea_lo))), xe),
    );
    let vpb1 = _mm256_fmadd_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(wob_lo))), xo,
        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(web_lo))), xe),
    );
    let qa1 = _mm_add_ps(_mm256_castps256_ps128(vpa1), _mm256_extractf128_ps(vpa1, 1));
    let qb1 = _mm_add_ps(_mm256_castps256_ps128(vpb1), _mm256_extractf128_ps(vpb1, 1));
    let sa01 = _mm_add_ps(_mm_unpacklo_ps(qa0, qa1), _mm_unpackhi_ps(qa0, qa1));
    let sb01 = _mm_add_ps(_mm_unpacklo_ps(qb0, qb1), _mm_unpackhi_ps(qb0, qb1));

    let wea_hi = _mm256_extracti128_si256::<1>(wea_i8);
    let woa_hi = _mm256_extracti128_si256::<1>(woa_i8);
    let web_hi = _mm256_extracti128_si256::<1>(web_i8);
    let wob_hi = _mm256_extracti128_si256::<1>(wob_i8);

    // Group 2
    let xe = _mm256_loadu_ps(xe_ptr.add(16));
    let xo = _mm256_loadu_ps(xo_ptr.add(16));
    let vpa2 = _mm256_fmadd_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(woa_hi)), xo,
        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wea_hi)), xe),
    );
    let vpb2 = _mm256_fmadd_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wob_hi)), xo,
        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(web_hi)), xe),
    );
    let qa2 = _mm_add_ps(_mm256_castps256_ps128(vpa2), _mm256_extractf128_ps(vpa2, 1));
    let qb2 = _mm_add_ps(_mm256_castps256_ps128(vpb2), _mm256_extractf128_ps(vpb2, 1));

    // Group 3 + immediate fold into sa23 / sb23
    let xe = _mm256_loadu_ps(xe_ptr.add(24));
    let xo = _mm256_loadu_ps(xo_ptr.add(24));
    let vpa3 = _mm256_fmadd_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(woa_hi))), xo,
        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(wea_hi))), xe),
    );
    let vpb3 = _mm256_fmadd_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(wob_hi))), xo,
        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(web_hi))), xe),
    );
    let qa3 = _mm_add_ps(_mm256_castps256_ps128(vpa3), _mm256_extractf128_ps(vpa3, 1));
    let qb3 = _mm_add_ps(_mm256_castps256_ps128(vpb3), _mm256_extractf128_ps(vpb3, 1));
    let sa23 = _mm_add_ps(_mm_unpacklo_ps(qa2, qa3), _mm_unpackhi_ps(qa2, qa3));
    let sb23 = _mm_add_ps(_mm_unpacklo_ps(qb2, qb3), _mm_unpackhi_ps(qb2, qb3));

    let gda = _mm_add_ps(_mm_movelh_ps(sa01, sa23), _mm_movehl_ps(sa23, sa01));
    let gdb = _mm_add_ps(_mm_movelh_ps(sb01, sb23), _mm_movehl_ps(sb23, sb01));

    (gda, gdb)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn load_4scales(s_ptr: *const u8, e4m3_lut: &[f32; 256]) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    let s0 = *e4m3_lut.get_unchecked(*s_ptr as usize);
    let s1 = *e4m3_lut.get_unchecked(*s_ptr.add(1) as usize);
    let s2 = *e4m3_lut.get_unchecked(*s_ptr.add(2) as usize);
    let s3 = *e4m3_lut.get_unchecked(*s_ptr.add(3) as usize);
    _mm_setr_ps(s0, s1, s2, s3)
}

/// Fused 2-row dot product (`r_cnt == 1`, `sk == 4`) — shares `xe/xo` loads between `row_a` and `row_b`
/// (e.g., `gate[row]` and `up[row]`) with zero `fmaf` calls, zero YMM spills, and exact 0-ULP GPU tree order!
/// w2-r37 (Lean 4 Wave2Laptop8GbR37.lean): When `n_chunks == 4` (100% of Qwen4 H=2048 Gate/Up),
/// folds `(q=0 + q=2)` into 2 live YMMs before `(q=1 + q=3)` (max 4 acc YMMs vs 8 -> 0 YMM spills!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_2rows_sk4_r1_avx2(
    wa_row: *const u8,
    sa_row: *const u8,
    wb_row: *const u8,
    sb_row: *const u8,
    xe_ptr: *const f32,
    xo_ptr: *const f32,
    k_dim: usize,
    e4m3_lut: &[f32; 256],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let n_chunks = k_dim >> 9;
    let lut128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    let lut_i8 = _mm256_broadcastsi128_si256(lut128);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mut wsum_a = [0.0f32; 4];
    let mut wsum_b = [0.0f32; 4];

    if n_chunks == 4 {
        let z = _mm256_setzero_ps();
        for w in 0..4usize {
            let g_base = w << 5;
            let eval_q = |q: usize| -> (__m256, __m256) {
                let g0 = g_base + (q << 3);
                let g4 = g0 + 4;
                let off0 = g0 << 3;
                let off4 = g4 << 3;
                let (da_lo, db_lo) = dot4_groups_2rows_r1_avx2(
                    wa_row.add(off0), wb_row.add(off0), xe_ptr.add(off0), xo_ptr.add(off0),
                    lut_i8, mask_0f,
                );
                let (da_hi, db_hi) = dot4_groups_2rows_r1_avx2(
                    wa_row.add(off4), wb_row.add(off4), xe_ptr.add(off4), xo_ptr.add(off4),
                    lut_i8, mask_0f,
                );
                let da8 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(da_lo), da_hi);
                let db8 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(db_lo), db_hi);
                let sca8 = _mm256_insertf128_ps::<1>(
                    _mm256_castps128_ps256(load_4scales(sa_row.add(g0), e4m3_lut)),
                    load_4scales(sa_row.add(g4), e4m3_lut),
                );
                let scb8 = _mm256_insertf128_ps::<1>(
                    _mm256_castps128_ps256(load_4scales(sb_row.add(g0), e4m3_lut)),
                    load_4scales(sb_row.add(g4), e4m3_lut),
                );
                (_mm256_fmadd_ps(da8, sca8, z), _mm256_fmadd_ps(db8, scb8, z))
            };
            let (la0, lb0) = eval_q(0);
            let (la2, lb2) = eval_q(2);
            let a0 = _mm256_add_ps(la0, la2);
            let b0 = _mm256_add_ps(lb0, lb2);
            let (la1, lb1) = eval_q(1);
            let (la3, lb3) = eval_q(3);
            let ba = _mm256_add_ps(a0, _mm256_add_ps(la1, la3));
            let bb = _mm256_add_ps(b0, _mm256_add_ps(lb1, lb3));
            let ca = _mm_add_ps(_mm256_castps256_ps128(ba), _mm256_extractf128_ps(ba, 1));
            let da = _mm_add_ps(ca, _mm_movehl_ps(ca, ca));
            wsum_a[w] = _mm_cvtss_f32(_mm_add_ss(da, _mm_shuffle_ps(da, da, 1)));
            let cb = _mm_add_ps(_mm256_castps256_ps128(bb), _mm256_extractf128_ps(bb, 1));
            let db = _mm_add_ps(cb, _mm_movehl_ps(cb, cb));
            wsum_b[w] = _mm_cvtss_f32(_mm_add_ss(db, _mm_shuffle_ps(db, db, 1)));
        }
        return (
            (wsum_a[0] + wsum_a[1]) + (wsum_a[2] + wsum_a[3]),
            (wsum_b[0] + wsum_b[1]) + (wsum_b[2] + wsum_b[3]),
        );
    }

    for w in 0..4usize {
        let mut la = [_mm256_setzero_ps(); 4];
        let mut lb = [_mm256_setzero_ps(); 4];
        let mut ch = w;
        while ch < n_chunks {
            let g_base = ch << 5;
            for q in 0..4usize {
                let g0 = g_base + (q << 3);
                let g4 = g0 + 4;
                let off0 = g0 << 3;
                let off4 = g4 << 3;
                let (da_lo, db_lo) = dot4_groups_2rows_r1_avx2(
                    wa_row.add(off0), wb_row.add(off0), xe_ptr.add(off0), xo_ptr.add(off0),
                    lut_i8, mask_0f,
                );
                let (da_hi, db_hi) = dot4_groups_2rows_r1_avx2(
                    wa_row.add(off4), wb_row.add(off4), xe_ptr.add(off4), xo_ptr.add(off4),
                    lut_i8, mask_0f,
                );
                let da8 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(da_lo), da_hi);
                let db8 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(db_lo), db_hi);
                let sca8 = _mm256_insertf128_ps::<1>(
                    _mm256_castps128_ps256(load_4scales(sa_row.add(g0), e4m3_lut)),
                    load_4scales(sa_row.add(g4), e4m3_lut),
                );
                let scb8 = _mm256_insertf128_ps::<1>(
                    _mm256_castps128_ps256(load_4scales(sb_row.add(g0), e4m3_lut)),
                    load_4scales(sb_row.add(g4), e4m3_lut),
                );
                la[q] = _mm256_fmadd_ps(da8, sca8, la[q]);
                lb[q] = _mm256_fmadd_ps(db8, scb8, lb[q]);
            }
            ch += 4;
        }
        wsum_a[w] = reduce32_avx2(la[0], la[1], la[2], la[3]);
        wsum_b[w] = reduce32_avx2(lb[0], lb[1], lb[2], lb[3]);
    }
    (
        (wsum_a[0] + wsum_a[1]) + (wsum_a[2] + wsum_a[3]),
        (wsum_b[0] + wsum_b[1]) + (wsum_b[2] + wsum_b[3]),
    )
}

/// Fused 2-row dot product (`r_cnt == 1`, `sk == 1`, used by `down_proj`) — shares `ae/ao`
/// across 2 adjacent output rows with zero `fmaf` calls, zero YMM spills, and exact 0-ULP GPU tree order!
/// w2-r37: Zero-spill `n_chunks == 1` fast path (`I=512`, 100% of Qwen4 Down).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_2rows_sk1_r1_avx2(
    wa_row: *const u8,
    sa_row: *const u8,
    wb_row: *const u8,
    sb_row: *const u8,
    xe_ptr: *const f32,
    xo_ptr: *const f32,
    k_dim: usize,
    e4m3_lut: &[f32; 256],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let n_chunks = k_dim >> 9;
    let lut128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    let lut_i8 = _mm256_broadcastsi128_si256(lut128);
    let mask_0f = _mm256_set1_epi8(0x0F);

    if n_chunks == 1 {
        let z = _mm256_setzero_ps();
        let eval_q = |q: usize| -> (__m256, __m256) {
            let g0 = q << 3;
            let g4 = g0 + 4;
            let off0 = g0 << 3;
            let off4 = g4 << 3;
            let (da_lo, db_lo) = dot4_groups_2rows_r1_avx2(
                wa_row.add(off0), wb_row.add(off0), xe_ptr.add(off0), xo_ptr.add(off0),
                lut_i8, mask_0f,
            );
            let (da_hi, db_hi) = dot4_groups_2rows_r1_avx2(
                wa_row.add(off4), wb_row.add(off4), xe_ptr.add(off4), xo_ptr.add(off4),
                lut_i8, mask_0f,
            );
            let da8 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(da_lo), da_hi);
            let db8 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(db_lo), db_hi);
            let sca8 = _mm256_insertf128_ps::<1>(
                _mm256_castps128_ps256(load_4scales(sa_row.add(g0), e4m3_lut)),
                load_4scales(sa_row.add(g4), e4m3_lut),
            );
            let scb8 = _mm256_insertf128_ps::<1>(
                _mm256_castps128_ps256(load_4scales(sb_row.add(g0), e4m3_lut)),
                load_4scales(sb_row.add(g4), e4m3_lut),
            );
            (_mm256_fmadd_ps(da8, sca8, z), _mm256_fmadd_ps(db8, scb8, z))
        };
        let (la0, lb0) = eval_q(0);
        let (la2, lb2) = eval_q(2);
        let a0 = _mm256_add_ps(la0, la2);
        let b0 = _mm256_add_ps(lb0, lb2);
        let (la1, lb1) = eval_q(1);
        let (la3, lb3) = eval_q(3);
        let ba = _mm256_add_ps(a0, _mm256_add_ps(la1, la3));
        let bb = _mm256_add_ps(b0, _mm256_add_ps(lb1, lb3));
        let ca = _mm_add_ps(_mm256_castps256_ps128(ba), _mm256_extractf128_ps(ba, 1));
        let da = _mm_add_ps(ca, _mm_movehl_ps(ca, ca));
        let cb = _mm_add_ps(_mm256_castps256_ps128(bb), _mm256_extractf128_ps(bb, 1));
        let db = _mm_add_ps(cb, _mm_movehl_ps(cb, cb));
        return (
            _mm_cvtss_f32(_mm_add_ss(da, _mm_shuffle_ps(da, da, 1))),
            _mm_cvtss_f32(_mm_add_ss(db, _mm_shuffle_ps(db, db, 1))),
        );
    }

    let mut la = [_mm256_setzero_ps(); 4];
    let mut lb = [_mm256_setzero_ps(); 4];

    for ch in 0..n_chunks {
        let g_base = ch << 5;
        for q in 0..4usize {
            let g0 = g_base + (q << 3);
            let g4 = g0 + 4;
            let off0 = g0 << 3;
            let off4 = g4 << 3;
            let (da_lo, db_lo) = dot4_groups_2rows_r1_avx2(
                wa_row.add(off0), wb_row.add(off0), xe_ptr.add(off0), xo_ptr.add(off0),
                lut_i8, mask_0f,
            );
            let (da_hi, db_hi) = dot4_groups_2rows_r1_avx2(
                wa_row.add(off4), wb_row.add(off4), xe_ptr.add(off4), xo_ptr.add(off4),
                lut_i8, mask_0f,
            );
            let da8 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(da_lo), da_hi);
            let db8 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(db_lo), db_hi);
            let sca8 = _mm256_insertf128_ps::<1>(
                _mm256_castps128_ps256(load_4scales(sa_row.add(g0), e4m3_lut)),
                load_4scales(sa_row.add(g4), e4m3_lut),
            );
            let scb8 = _mm256_insertf128_ps::<1>(
                _mm256_castps128_ps256(load_4scales(sb_row.add(g0), e4m3_lut)),
                load_4scales(sb_row.add(g4), e4m3_lut),
            );
            la[q] = _mm256_fmadd_ps(da8, sca8, la[q]);
            lb[q] = _mm256_fmadd_ps(db8, scb8, lb[q]);
        }
    }
    (
        reduce32_avx2(la[0], la[1], la[2], la[3]),
        reduce32_avx2(lb[0], lb[1], lb[2], lb[3]),
    )
}

/// Unpack 4 consecutive NVFP4 groups (32 bytes = 64 weights) ONCE and compute `hsum4_groups_canon`
/// for TWO tokens (`xe0/xo0`, `xe1/xo1`) sharing one weight row (`w32`), `<= 14` live YMM regs (ZERO spills!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot4_groups_1row_r2_avx2(
    w32: *const u8,
    xe0: *const f32,
    xo0: *const f32,
    xe1: *const f32,
    xo1: *const f32,
    lut_i8: std::arch::x86_64::__m256i,
    mask_0f: std::arch::x86_64::__m256i,
) -> (std::arch::x86_64::__m128, std::arch::x86_64::__m128) {
    use std::arch::x86_64::*;
    let raw = _mm256_loadu_si256(w32 as *const __m256i);
    let we_i8 = _mm256_shuffle_epi8(lut_i8, _mm256_and_si256(raw, mask_0f));
    let wo_i8 = _mm256_shuffle_epi8(lut_i8, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f));
    let we_lo = _mm256_castsi256_si128(we_i8);
    let wo_lo = _mm256_castsi256_si128(wo_i8);

    // Group 0
    let we = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(we_lo));
    let wo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wo_lo));
    let vpa0 = _mm256_fmadd_ps(wo, _mm256_loadu_ps(xo0), _mm256_mul_ps(we, _mm256_loadu_ps(xe0)));
    let vpb0 = _mm256_fmadd_ps(wo, _mm256_loadu_ps(xo1), _mm256_mul_ps(we, _mm256_loadu_ps(xe1)));
    let qa0 = _mm_add_ps(_mm256_castps256_ps128(vpa0), _mm256_extractf128_ps(vpa0, 1));
    let qb0 = _mm_add_ps(_mm256_castps256_ps128(vpb0), _mm256_extractf128_ps(vpb0, 1));

    // Group 1 + immediate fold into sa01 / sb01 (<= 14 live YMMs -> zero spills!)
    let we = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(we_lo)));
    let wo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(wo_lo)));
    let vpa1 = _mm256_fmadd_ps(wo, _mm256_loadu_ps(xo0.add(8)), _mm256_mul_ps(we, _mm256_loadu_ps(xe0.add(8))));
    let vpb1 = _mm256_fmadd_ps(wo, _mm256_loadu_ps(xo1.add(8)), _mm256_mul_ps(we, _mm256_loadu_ps(xe1.add(8))));
    let qa1 = _mm_add_ps(_mm256_castps256_ps128(vpa1), _mm256_extractf128_ps(vpa1, 1));
    let qb1 = _mm_add_ps(_mm256_castps256_ps128(vpb1), _mm256_extractf128_ps(vpb1, 1));
    let sa01 = _mm_add_ps(_mm_unpacklo_ps(qa0, qa1), _mm_unpackhi_ps(qa0, qa1));
    let sb01 = _mm_add_ps(_mm_unpacklo_ps(qb0, qb1), _mm_unpackhi_ps(qb0, qb1));

    let we_hi = _mm256_extracti128_si256::<1>(we_i8);
    let wo_hi = _mm256_extracti128_si256::<1>(wo_i8);

    // Group 2
    let we = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(we_hi));
    let wo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wo_hi));
    let vpa2 = _mm256_fmadd_ps(wo, _mm256_loadu_ps(xo0.add(16)), _mm256_mul_ps(we, _mm256_loadu_ps(xe0.add(16))));
    let vpb2 = _mm256_fmadd_ps(wo, _mm256_loadu_ps(xo1.add(16)), _mm256_mul_ps(we, _mm256_loadu_ps(xe1.add(16))));
    let qa2 = _mm_add_ps(_mm256_castps256_ps128(vpa2), _mm256_extractf128_ps(vpa2, 1));
    let qb2 = _mm_add_ps(_mm256_castps256_ps128(vpb2), _mm256_extractf128_ps(vpb2, 1));

    // Group 3 + immediate fold into sa23 / sb23
    let we = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(we_hi)));
    let wo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(wo_hi)));
    let vpa3 = _mm256_fmadd_ps(wo, _mm256_loadu_ps(xo0.add(24)), _mm256_mul_ps(we, _mm256_loadu_ps(xe0.add(24))));
    let vpb3 = _mm256_fmadd_ps(wo, _mm256_loadu_ps(xo1.add(24)), _mm256_mul_ps(we, _mm256_loadu_ps(xe1.add(24))));
    let qa3 = _mm_add_ps(_mm256_castps256_ps128(vpa3), _mm256_extractf128_ps(vpa3, 1));
    let qb3 = _mm_add_ps(_mm256_castps256_ps128(vpb3), _mm256_extractf128_ps(vpb3, 1));
    let sa23 = _mm_add_ps(_mm_unpacklo_ps(qa2, qa3), _mm_unpackhi_ps(qa2, qa3));
    let sb23 = _mm_add_ps(_mm_unpacklo_ps(qb2, qb3), _mm_unpackhi_ps(qb2, qb3));

    let gda = _mm_add_ps(_mm_movelh_ps(sa01, sa23), _mm_movehl_ps(sa23, sa01));
    let gdb = _mm_add_ps(_mm_movelh_ps(sb01, sb23), _mm_movehl_ps(sb23, sb01));
    (gda, gdb)
}

/// Zero-spill 1-row x 2-token AVX2+FMA3 dot product (`q`-outer -> only 2 live YMM accs,
/// `<= 14` total YMMs, 0 stack spills, exact 0-ULP GPU tree order!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_1row_r2_avx2(
    w_row: *const u8,
    s_row: *const u8,
    xe0: *const f32,
    xo0: *const f32,
    xe1: *const f32,
    xo1: *const f32,
    k_dim: usize,
    sk: usize,
    e4m3_lut: &[f32; 256],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let n_chunks = k_dim >> 9;
    let lut128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    let lut_i8 = _mm256_broadcastsi128_si256(lut128);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mut wsum_a = [0.0f32; 4];
    let mut wsum_b = [0.0f32; 4];

    for w in 0..sk {
        let mut la = [_mm256_setzero_ps(); 4];
        let mut lb = [_mm256_setzero_ps(); 4];
        for q in 0..4usize {
            let mut aa = _mm256_setzero_ps();
            let mut ab = _mm256_setzero_ps();
            let mut ch = w;
            while ch < n_chunks {
                let g0 = (ch << 5) + (q << 3);
                let g4 = g0 + 4;
                let off0 = g0 << 3;
                let off4 = g4 << 3;
                let (da_lo, db_lo) = dot4_groups_1row_r2_avx2(
                    w_row.add(off0), xe0.add(off0), xo0.add(off0), xe1.add(off0), xo1.add(off0),
                    lut_i8, mask_0f,
                );
                let (da_hi, db_hi) = dot4_groups_1row_r2_avx2(
                    w_row.add(off4), xe0.add(off4), xo0.add(off4), xe1.add(off4), xo1.add(off4),
                    lut_i8, mask_0f,
                );
                let da8 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(da_lo), da_hi);
                let db8 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(db_lo), db_hi);
                let sc8 = _mm256_insertf128_ps::<1>(
                    _mm256_castps128_ps256(load_4scales(s_row.add(g0), e4m3_lut)),
                    load_4scales(s_row.add(g4), e4m3_lut),
                );
                aa = _mm256_fmadd_ps(da8, sc8, aa);
                ab = _mm256_fmadd_ps(db8, sc8, ab);
                ch += sk;
            }
            la[q] = aa;
            lb[q] = ab;
        }
        wsum_a[w] = reduce32_avx2(la[0], la[1], la[2], la[3]);
        wsum_b[w] = reduce32_avx2(lb[0], lb[1], lb[2], lb[3]);
    }
    if sk == 4 {
        (
            (wsum_a[0] + wsum_a[1]) + (wsum_a[2] + wsum_a[3]),
            (wsum_b[0] + wsum_b[1]) + (wsum_b[2] + wsum_b[3]),
        )
    } else {
        (wsum_a[0], wsum_b[0])
    }
}

/// Zero-spill 1-row × 1-token AVX2+FMA3 dot product (tail for odd `r_cnt = 3, 5, 7`, `<= 8` live YMM regs!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_1row_r1_avx2(
    w_row: *const u8,
    s_row: *const u8,
    xe0: *const f32,
    xo0: *const f32,
    k_dim: usize,
    sk: usize,
    e4m3_lut: &[f32; 256],
) -> f32 {
    use std::arch::x86_64::*;
    let n_chunks = k_dim >> 9;
    let lut128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    let lut_i8 = _mm256_broadcastsi128_si256(lut128);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mut wsum = [0.0f32; 4];

    for w in 0..sk {
        let mut la = [_mm256_setzero_ps(); 4];
        let mut ch = w;
        while ch < n_chunks {
            let g_base = ch << 5;
            for q in 0..4usize {
                let g0 = g_base + (q << 3);
                let g4 = g0 + 4;
                let off0 = g0 << 3;
                let off4 = g4 << 3;
                let eval4 = |off: usize| -> __m128 {
                    let raw = _mm256_loadu_si256(w_row.add(off) as *const __m256i);
                    let we_i8 = _mm256_shuffle_epi8(lut_i8, _mm256_and_si256(raw, mask_0f));
                    let wo_i8 = _mm256_shuffle_epi8(lut_i8, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f));
                    let we_lo = _mm256_castsi256_si128(we_i8);
                    let wo_lo = _mm256_castsi256_si128(wo_i8);
                    let we_hi = _mm256_extracti128_si256::<1>(we_i8);
                    let wo_hi = _mm256_extracti128_si256::<1>(wo_i8);
                    let vp0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wo_lo)), _mm256_loadu_ps(xo0.add(off)), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(we_lo)), _mm256_loadu_ps(xe0.add(off))));
                    let vp1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(wo_lo))), _mm256_loadu_ps(xo0.add(off + 8)), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(we_lo))), _mm256_loadu_ps(xe0.add(off + 8))));
                    let vp2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wo_hi)), _mm256_loadu_ps(xo0.add(off + 16)), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(we_hi)), _mm256_loadu_ps(xe0.add(off + 16))));
                    let vp3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(wo_hi))), _mm256_loadu_ps(xo0.add(off + 24)), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(we_hi))), _mm256_loadu_ps(xe0.add(off + 24))));
                    hsum4_groups_canon(vp0, vp1, vp2, vp3)
                };
                let da8 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(eval4(off0)), eval4(off4));
                let sc8 = _mm256_insertf128_ps::<1>(
                    _mm256_castps128_ps256(load_4scales(s_row.add(g0), e4m3_lut)),
                    load_4scales(s_row.add(g4), e4m3_lut),
                );
                la[q] = _mm256_fmadd_ps(da8, sc8, la[q]);
            }
            ch += sk;
        }
        wsum[w] = reduce32_avx2(la[0], la[1], la[2], la[3]);
    }
    if sk == 4 {
        (wsum[0] + wsum[1]) + (wsum[2] + wsum[3])
    } else {
        wsum[0]
    }
}

/// Evaluate 4 consecutive NVFP4 groups (32 bytes = 64 weights) for `R` tokens (`R = 2..=8`)
/// sharing one weight row (`w32`) and 4 E4M3 scales (`s4`), unpacking nibbles & scales ONCE!
/// Uses `r`-outer inside the unpacked `we_i8`/`wo_i8` registers (<= 10 live YMMs -> ZERO stack
/// spills for all `R = 2..=8`!) and returns `res[r] = _mm_fmadd_ps(gdot4[r], sc4, +0.0)` —
/// 0-ULP bit-identical to GPU PTX!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn eval_q8_rn_avx2<const R: usize>(
    w32: *const u8,
    s4: *const u8,
    xe_ptrs: &[*const f32; 8],
    xo_ptrs: &[*const f32; 8],
    off: usize,
    lut_i8: std::arch::x86_64::__m256i,
    mask_0f: std::arch::x86_64::__m256i,
    e4m3_lut: &[f32; 256],
) -> [std::arch::x86_64::__m128; R] {
    use std::arch::x86_64::*;
    let raw = _mm256_loadu_si256(w32 as *const __m256i);
    let we_i8 = _mm256_shuffle_epi8(lut_i8, _mm256_and_si256(raw, mask_0f));
    let wo_i8 = _mm256_shuffle_epi8(lut_i8, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f));
    let we_lo = _mm256_castsi256_si128(we_i8);
    let wo_lo = _mm256_castsi256_si128(wo_i8);
    let we_hi = _mm256_extracti128_si256::<1>(we_i8);
    let wo_hi = _mm256_extracti128_si256::<1>(wo_i8);
    let we0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(we_lo));
    let wo0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wo_lo));
    let we1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(we_lo)));
    let wo1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(wo_lo)));
    let we2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(we_hi));
    let wo2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wo_hi));
    let we3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(we_hi)));
    let wo3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(wo_hi)));
    let sc4 = load_4scales(s4, e4m3_lut);
    let z = _mm_setzero_ps();
    let mut out = [_mm_setzero_ps(); R];
    for r in 0..R {
        let xe_p = (*xe_ptrs.get_unchecked(r)).add(off);
        let xo_p = (*xo_ptrs.get_unchecked(r)).add(off);
        let vp0 = _mm256_fmadd_ps(wo0, _mm256_loadu_ps(xo_p), _mm256_mul_ps(we0, _mm256_loadu_ps(xe_p)));
        let vp1 = _mm256_fmadd_ps(wo1, _mm256_loadu_ps(xo_p.add(8)), _mm256_mul_ps(we1, _mm256_loadu_ps(xe_p.add(8))));
        let vp2 = _mm256_fmadd_ps(wo2, _mm256_loadu_ps(xo_p.add(16)), _mm256_mul_ps(we2, _mm256_loadu_ps(xe_p.add(16))));
        let vp3 = _mm256_fmadd_ps(wo3, _mm256_loadu_ps(xo_p.add(24)), _mm256_mul_ps(we3, _mm256_loadu_ps(xe_p.add(24))));
        let gdot4 = hsum4_groups_canon(vp0, vp1, vp2, vp3);
        *out.get_unchecked_mut(r) = _mm_fmadd_ps(gdot4, sc4, z);
    }
    out
}

/// Evaluate 4 consecutive NVFP4 groups (32 bytes = 64 weights) for TWO rows (`wa32`, `wb32`)
/// and `R` tokens (`R = 2..=8`), sharing `xe`/`xo` activation loads across both rows and
/// unpacking nibbles & scales ONCE for all `R` tokens. 0-ULP bit-identical to GPU PTX!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn eval_q8_2rows_rn_avx2<const R: usize>(
    wa32: *const u8,
    sa4: *const u8,
    wb32: *const u8,
    sb4: *const u8,
    xe_ptrs: &[*const f32; 8],
    xo_ptrs: &[*const f32; 8],
    off: usize,
    lut_i8: std::arch::x86_64::__m256i,
    mask_0f: std::arch::x86_64::__m256i,
    e4m3_lut: &[f32; 256],
) -> ([std::arch::x86_64::__m128; R], [std::arch::x86_64::__m128; R]) {
    use std::arch::x86_64::*;
    let rawa = _mm256_loadu_si256(wa32 as *const __m256i);
    let rawb = _mm256_loadu_si256(wb32 as *const __m256i);
    let wea_i8 = _mm256_shuffle_epi8(lut_i8, _mm256_and_si256(rawa, mask_0f));
    let woa_i8 = _mm256_shuffle_epi8(lut_i8, _mm256_and_si256(_mm256_srli_epi16(rawa, 4), mask_0f));
    let web_i8 = _mm256_shuffle_epi8(lut_i8, _mm256_and_si256(rawb, mask_0f));
    let wob_i8 = _mm256_shuffle_epi8(lut_i8, _mm256_and_si256(_mm256_srli_epi16(rawb, 4), mask_0f));
    let wea_lo = _mm256_castsi256_si128(wea_i8);
    let woa_lo = _mm256_castsi256_si128(woa_i8);
    let web_lo = _mm256_castsi256_si128(web_i8);
    let wob_lo = _mm256_castsi256_si128(wob_i8);

    let mut sa01 = [_mm_setzero_ps(); R];
    let mut sb01 = [_mm_setzero_ps(); R];
    // Group 0
    {
        let wea = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wea_lo));
        let woa = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(woa_lo));
        let web = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(web_lo));
        let wob = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wob_lo));
        for r in 0..R {
            let xe = _mm256_loadu_ps((*xe_ptrs.get_unchecked(r)).add(off));
            let xo = _mm256_loadu_ps((*xo_ptrs.get_unchecked(r)).add(off));
            let vpa = _mm256_fmadd_ps(woa, xo, _mm256_mul_ps(wea, xe));
            let vpb = _mm256_fmadd_ps(wob, xo, _mm256_mul_ps(web, xe));
            sa01[r] = _mm_add_ps(_mm256_castps256_ps128(vpa), _mm256_extractf128_ps(vpa, 1));
            sb01[r] = _mm_add_ps(_mm256_castps256_ps128(vpb), _mm256_extractf128_ps(vpb, 1));
        }
    }
    // Group 1 + immediate fold
    {
        let wea = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(wea_lo)));
        let woa = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(woa_lo)));
        let web = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(web_lo)));
        let wob = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(wob_lo)));
        for r in 0..R {
            let xe = _mm256_loadu_ps((*xe_ptrs.get_unchecked(r)).add(off + 8));
            let xo = _mm256_loadu_ps((*xo_ptrs.get_unchecked(r)).add(off + 8));
            let vpa = _mm256_fmadd_ps(woa, xo, _mm256_mul_ps(wea, xe));
            let vpb = _mm256_fmadd_ps(wob, xo, _mm256_mul_ps(web, xe));
            let qa1 = _mm_add_ps(_mm256_castps256_ps128(vpa), _mm256_extractf128_ps(vpa, 1));
            let qb1 = _mm_add_ps(_mm256_castps256_ps128(vpb), _mm256_extractf128_ps(vpb, 1));
            let qa0 = sa01[r];
            let qb0 = sb01[r];
            sa01[r] = _mm_add_ps(_mm_unpacklo_ps(qa0, qa1), _mm_unpackhi_ps(qa0, qa1));
            sb01[r] = _mm_add_ps(_mm_unpacklo_ps(qb0, qb1), _mm_unpackhi_ps(qb0, qb1));
        }
    }

    let wea_hi = _mm256_extracti128_si256::<1>(wea_i8);
    let woa_hi = _mm256_extracti128_si256::<1>(woa_i8);
    let web_hi = _mm256_extracti128_si256::<1>(web_i8);
    let wob_hi = _mm256_extracti128_si256::<1>(wob_i8);

    let mut sa23 = [_mm_setzero_ps(); R];
    let mut sb23 = [_mm_setzero_ps(); R];
    // Group 2
    {
        let wea = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wea_hi));
        let woa = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(woa_hi));
        let web = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(web_hi));
        let wob = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wob_hi));
        for r in 0..R {
            let xe = _mm256_loadu_ps((*xe_ptrs.get_unchecked(r)).add(off + 16));
            let xo = _mm256_loadu_ps((*xo_ptrs.get_unchecked(r)).add(off + 16));
            let vpa = _mm256_fmadd_ps(woa, xo, _mm256_mul_ps(wea, xe));
            let vpb = _mm256_fmadd_ps(wob, xo, _mm256_mul_ps(web, xe));
            sa23[r] = _mm_add_ps(_mm256_castps256_ps128(vpa), _mm256_extractf128_ps(vpa, 1));
            sb23[r] = _mm_add_ps(_mm256_castps256_ps128(vpb), _mm256_extractf128_ps(vpb, 1));
        }
    }
    // Group 3 + fold + scale FMA
    let sca4 = load_4scales(sa4, e4m3_lut);
    let scb4 = load_4scales(sb4, e4m3_lut);
    let z = _mm_setzero_ps();
    {
        let wea = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(wea_hi)));
        let woa = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(woa_hi)));
        let web = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(web_hi)));
        let wob = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(wob_hi)));
        for r in 0..R {
            let xe = _mm256_loadu_ps((*xe_ptrs.get_unchecked(r)).add(off + 24));
            let xo = _mm256_loadu_ps((*xo_ptrs.get_unchecked(r)).add(off + 24));
            let vpa = _mm256_fmadd_ps(woa, xo, _mm256_mul_ps(wea, xe));
            let vpb = _mm256_fmadd_ps(wob, xo, _mm256_mul_ps(web, xe));
            let qa3 = _mm_add_ps(_mm256_castps256_ps128(vpa), _mm256_extractf128_ps(vpa, 1));
            let qb3 = _mm_add_ps(_mm256_castps256_ps128(vpb), _mm256_extractf128_ps(vpb, 1));
            let fa23 = _mm_add_ps(_mm_unpacklo_ps(sa23[r], qa3), _mm_unpackhi_ps(sa23[r], qa3));
            let fb23 = _mm_add_ps(_mm_unpacklo_ps(sb23[r], qb3), _mm_unpackhi_ps(sb23[r], qb3));
            let gda = _mm_add_ps(_mm_movelh_ps(sa01[r], fa23), _mm_movehl_ps(fa23, sa01[r]));
            let gdb = _mm_add_ps(_mm_movelh_ps(sb01[r], fb23), _mm_movehl_ps(fb23, sb01[r]));
            sa01[r] = _mm_fmadd_ps(gda, sca4, z);
            sb01[r] = _mm_fmadd_ps(gdb, scb4, z);
        }
    }
    (sa01, sb01)
}

/// Strictly sequential streaming 2-row x `R`-token (`R = 2..=8`) single-chunk AVX2+FMA3 dot product:
/// streams all 8 quads linearly (`0, 32, 64, ..., 224`) for full hardware L1/L2 prefetching,
/// shares `xe`/`xo` loads across BOTH rows (`Gate+Up` or adjacent `Down` rows), and reduces in
/// exact GPU `reduce32` IEEE-754 tree order (0-ULP bit-identical!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_2rows_single_chunk_rn_avx2<const R: usize>(
    wa_row: *const u8,
    sa_row: *const u8,
    wb_row: *const u8,
    sb_row: *const u8,
    xe_ptrs: &[*const f32; 8],
    xo_ptrs: &[*const f32; 8],
    sk: usize,
    e4m3_lut: &[f32; 256],
    out_a: &mut [f32; 8],
    out_b: &mut [f32; 8],
) {
    use std::arch::x86_64::*;
    let lut128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    let lut_i8 = _mm256_broadcastsi128_si256(lut128);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mut wsum_a = [[0.0f32; 4]; R];
    let mut wsum_b = [[0.0f32; 4]; R];

    for w in 0..sk {
        let g_base = w << 5;
        let off_base = g_base << 3;
        // Paired reduction order `(0+4)+(2+6)` + `(1+5)+(3+7)`: 4x fewer live XMM accumulators
        // (zero stack spills + tiny L1I footprint) with 0-ULP bit-identical IEEE-754 tree order!
        let (va0, vb0) = eval_q8_2rows_rn_avx2::<R>(wa_row.add(off_base), sa_row.add(g_base), wb_row.add(off_base), sb_row.add(g_base), xe_ptrs, xo_ptrs, off_base, lut_i8, mask_0f, e4m3_lut);
        let (va4, vb4) = eval_q8_2rows_rn_avx2::<R>(wa_row.add(off_base + 128), sa_row.add(g_base + 16), wb_row.add(off_base + 128), sb_row.add(g_base + 16), xe_ptrs, xo_ptrs, off_base + 128, lut_i8, mask_0f, e4m3_lut);
        let mut ea = [_mm_setzero_ps(); R];
        let mut eb = [_mm_setzero_ps(); R];
        for r in 0..R {
            ea[r] = _mm_add_ps(va0[r], va4[r]);
            eb[r] = _mm_add_ps(vb0[r], vb4[r]);
        }
        let (va2, vb2) = eval_q8_2rows_rn_avx2::<R>(wa_row.add(off_base + 64), sa_row.add(g_base + 8), wb_row.add(off_base + 64), sb_row.add(g_base + 8), xe_ptrs, xo_ptrs, off_base + 64, lut_i8, mask_0f, e4m3_lut);
        let (va6, vb6) = eval_q8_2rows_rn_avx2::<R>(wa_row.add(off_base + 192), sa_row.add(g_base + 24), wb_row.add(off_base + 192), sb_row.add(g_base + 24), xe_ptrs, xo_ptrs, off_base + 192, lut_i8, mask_0f, e4m3_lut);
        for r in 0..R {
            ea[r] = _mm_add_ps(ea[r], _mm_add_ps(va2[r], va6[r]));
            eb[r] = _mm_add_ps(eb[r], _mm_add_ps(vb2[r], vb6[r]));
        }
        let (va1, vb1) = eval_q8_2rows_rn_avx2::<R>(wa_row.add(off_base + 32), sa_row.add(g_base + 4), wb_row.add(off_base + 32), sb_row.add(g_base + 4), xe_ptrs, xo_ptrs, off_base + 32, lut_i8, mask_0f, e4m3_lut);
        let (va5, vb5) = eval_q8_2rows_rn_avx2::<R>(wa_row.add(off_base + 160), sa_row.add(g_base + 20), wb_row.add(off_base + 160), sb_row.add(g_base + 20), xe_ptrs, xo_ptrs, off_base + 160, lut_i8, mask_0f, e4m3_lut);
        let mut oa = [_mm_setzero_ps(); R];
        let mut ob = [_mm_setzero_ps(); R];
        for r in 0..R {
            oa[r] = _mm_add_ps(va1[r], va5[r]);
            ob[r] = _mm_add_ps(vb1[r], vb5[r]);
        }
        let (va3, vb3) = eval_q8_2rows_rn_avx2::<R>(wa_row.add(off_base + 96), sa_row.add(g_base + 12), wb_row.add(off_base + 96), sb_row.add(g_base + 12), xe_ptrs, xo_ptrs, off_base + 96, lut_i8, mask_0f, e4m3_lut);
        let (va7, vb7) = eval_q8_2rows_rn_avx2::<R>(wa_row.add(off_base + 224), sa_row.add(g_base + 28), wb_row.add(off_base + 224), sb_row.add(g_base + 28), xe_ptrs, xo_ptrs, off_base + 224, lut_i8, mask_0f, e4m3_lut);
        for r in 0..R {
            let ca = _mm_add_ps(ea[r], _mm_add_ps(oa[r], _mm_add_ps(va3[r], va7[r])));
            let da = _mm_add_ps(ca, _mm_movehl_ps(ca, ca));
            wsum_a[r][w] = _mm_cvtss_f32(_mm_add_ss(da, _mm_shuffle_ps(da, da, 1)));
            let cb = _mm_add_ps(eb[r], _mm_add_ps(ob[r], _mm_add_ps(vb3[r], vb7[r])));
            let db = _mm_add_ps(cb, _mm_movehl_ps(cb, cb));
            wsum_b[r][w] = _mm_cvtss_f32(_mm_add_ss(db, _mm_shuffle_ps(db, db, 1)));
        }
    }
    if sk == 4 {
        for r in 0..R {
            *out_a.get_unchecked_mut(r) = (wsum_a[r][0] + wsum_a[r][1]) + (wsum_a[r][2] + wsum_a[r][3]);
            *out_b.get_unchecked_mut(r) = (wsum_b[r][0] + wsum_b[r][1]) + (wsum_b[r][2] + wsum_b[r][3]);
        }
    } else {
        for r in 0..R {
            *out_a.get_unchecked_mut(r) = wsum_a[r][0];
            *out_b.get_unchecked_mut(r) = wsum_b[r][0];
        }
    }
}

/// Dispatch fused 2-row x `r_cnt` (`r_cnt = 2..=8`) dot product when `n_chunks == sk`,
/// falling back to separate `dot_row_sk_rn_avx2` calls otherwise.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_2rows_sk_rn_avx2(
    wa_row: *const u8,
    sa_row: *const u8,
    wb_row: *const u8,
    sb_row: *const u8,
    x_even_ptrs: &[*const f32; 8],
    x_odd_ptrs: &[*const f32; 8],
    r_cnt: usize,
    k_dim: usize,
    sk: usize,
    e4m3_lut: &[f32; 256],
    out_a: &mut [f32; 8],
    out_b: &mut [f32; 8],
) {
    let n_chunks = k_dim >> 9;
    if (sk == 1 || sk == 4) && n_chunks == sk {
        // Use 2-row fused only for R=2..=3 where register pressure fits 16 YMMs; for R>=4
        // 1-row `r`-outer keeps 0 spills and 0 L1I bloat while still reusing unpacked weights xR!
        match r_cnt {
            2 => dot_2rows_single_chunk_rn_avx2::<2>(wa_row, sa_row, wb_row, sb_row, x_even_ptrs, x_odd_ptrs, sk, e4m3_lut, out_a, out_b),
            3 => dot_2rows_single_chunk_rn_avx2::<3>(wa_row, sa_row, wb_row, sb_row, x_even_ptrs, x_odd_ptrs, sk, e4m3_lut, out_a, out_b),
            _ => {
                dot_row_sk_rn_avx2(wa_row, sa_row, x_even_ptrs, x_odd_ptrs, r_cnt, k_dim, sk, e4m3_lut, out_a);
                dot_row_sk_rn_avx2(wb_row, sb_row, x_even_ptrs, x_odd_ptrs, r_cnt, k_dim, sk, e4m3_lut, out_b);
            }
        }
        return;
    }
    dot_row_sk_rn_avx2(wa_row, sa_row, x_even_ptrs, x_odd_ptrs, r_cnt, k_dim, sk, e4m3_lut, out_a);
    dot_row_sk_rn_avx2(wb_row, sb_row, x_even_ptrs, x_odd_ptrs, r_cnt, k_dim, sk, e4m3_lut, out_b);
}

/// Fast single-pass `n_chunks == sk` multi-token (`R = 2..=8`) AVX2+FMA3 row dot product:
/// linearly streams all 8 quads (`q8 = 0..8`) sequentially for hardware stream prefetching,
/// unpacks FP4 nibbles & E4M3 scales ONCE for all `R` tokens, and reduces in exact GPU `reduce32`
/// IEEE-754 tree order (0-ULP bit-identical!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_1row_single_chunk_rn_avx2<const R: usize>(
    w_row: *const u8,
    s_row: *const u8,
    xe_ptrs: &[*const f32; 8],
    xo_ptrs: &[*const f32; 8],
    sk: usize,
    e4m3_lut: &[f32; 256],
    out_r: &mut [f32; 8],
) {
    use std::arch::x86_64::*;
    let lut128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    let lut_i8 = _mm256_broadcastsi128_si256(lut128);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mut wsum = [[0.0f32; 4]; R];

    for w in 0..sk {
        let g_base = w << 5;
        let off_base = g_base << 3;
        let v0 = eval_q8_rn_avx2::<R>(w_row.add(off_base), s_row.add(g_base), xe_ptrs, xo_ptrs, off_base, lut_i8, mask_0f, e4m3_lut);
        let v4 = eval_q8_rn_avx2::<R>(w_row.add(off_base + 128), s_row.add(g_base + 16), xe_ptrs, xo_ptrs, off_base + 128, lut_i8, mask_0f, e4m3_lut);
        let mut ev = [_mm_setzero_ps(); R];
        for r in 0..R { ev[r] = _mm_add_ps(v0[r], v4[r]); }
        let v2 = eval_q8_rn_avx2::<R>(w_row.add(off_base + 64), s_row.add(g_base + 8), xe_ptrs, xo_ptrs, off_base + 64, lut_i8, mask_0f, e4m3_lut);
        let v6 = eval_q8_rn_avx2::<R>(w_row.add(off_base + 192), s_row.add(g_base + 24), xe_ptrs, xo_ptrs, off_base + 192, lut_i8, mask_0f, e4m3_lut);
        for r in 0..R { ev[r] = _mm_add_ps(ev[r], _mm_add_ps(v2[r], v6[r])); }
        let v1 = eval_q8_rn_avx2::<R>(w_row.add(off_base + 32), s_row.add(g_base + 4), xe_ptrs, xo_ptrs, off_base + 32, lut_i8, mask_0f, e4m3_lut);
        let v5 = eval_q8_rn_avx2::<R>(w_row.add(off_base + 160), s_row.add(g_base + 20), xe_ptrs, xo_ptrs, off_base + 160, lut_i8, mask_0f, e4m3_lut);
        let mut od = [_mm_setzero_ps(); R];
        for r in 0..R { od[r] = _mm_add_ps(v1[r], v5[r]); }
        let v3 = eval_q8_rn_avx2::<R>(w_row.add(off_base + 96), s_row.add(g_base + 12), xe_ptrs, xo_ptrs, off_base + 96, lut_i8, mask_0f, e4m3_lut);
        let v7 = eval_q8_rn_avx2::<R>(w_row.add(off_base + 224), s_row.add(g_base + 28), xe_ptrs, xo_ptrs, off_base + 224, lut_i8, mask_0f, e4m3_lut);
        for r in 0..R {
            let c = _mm_add_ps(ev[r], _mm_add_ps(od[r], _mm_add_ps(v3[r], v7[r])));
            let d = _mm_add_ps(c, _mm_movehl_ps(c, c));
            wsum[r][w] = _mm_cvtss_f32(_mm_add_ss(d, _mm_shuffle_ps(d, d, 1)));
        }
    }
    if sk == 4 {
        for r in 0..R {
            *out_r.get_unchecked_mut(r) = (wsum[r][0] + wsum[r][1]) + (wsum[r][2] + wsum[r][3]);
        }
    } else {
        for r in 0..R {
            *out_r.get_unchecked_mut(r) = wsum[r][0];
        }
    }
}

/// Multi-token (`r_cnt = 1..8`) AVX2+FMA3 row dot product (expects pre-halved `x_even/x_odd`).
/// Uses single-pass specialized `<const R>` kernels when `n_chunks == sk` (100% of Qwen4 Gate/Up/Down:
/// unpacks FP4 nibbles & E4M3 scales ONCE for all `r_cnt` tokens with exact 0-ULP GPU tree order!),
/// falling back to zero-spill `r2`/`r1` pairs for larger `k_dim`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_row_sk_rn_avx2(
    w_row: *const u8,
    s_row: *const u8,
    x_even_ptrs: &[*const f32; 8],
    x_odd_ptrs: &[*const f32; 8],
    r_cnt: usize,
    k_dim: usize,
    sk: usize,
    e4m3_lut: &[f32; 256],
    out_r: &mut [f32; 8],
) {
    let n_chunks = k_dim >> 9;
    if (sk == 1 || sk == 4) && n_chunks == sk {
        match r_cnt {
            1 => {
                *out_r.get_unchecked_mut(0) = dot_1row_r1_avx2(
                    w_row, s_row, *x_even_ptrs.get_unchecked(0), *x_odd_ptrs.get_unchecked(0),
                    k_dim, sk, e4m3_lut,
                );
            }
            2 => dot_1row_single_chunk_rn_avx2::<2>(w_row, s_row, x_even_ptrs, x_odd_ptrs, sk, e4m3_lut, out_r),
            3 => dot_1row_single_chunk_rn_avx2::<3>(w_row, s_row, x_even_ptrs, x_odd_ptrs, sk, e4m3_lut, out_r),
            4 => dot_1row_single_chunk_rn_avx2::<4>(w_row, s_row, x_even_ptrs, x_odd_ptrs, sk, e4m3_lut, out_r),
            5 => dot_1row_single_chunk_rn_avx2::<5>(w_row, s_row, x_even_ptrs, x_odd_ptrs, sk, e4m3_lut, out_r),
            6 => dot_1row_single_chunk_rn_avx2::<6>(w_row, s_row, x_even_ptrs, x_odd_ptrs, sk, e4m3_lut, out_r),
            7 => dot_1row_single_chunk_rn_avx2::<7>(w_row, s_row, x_even_ptrs, x_odd_ptrs, sk, e4m3_lut, out_r),
            8 => dot_1row_single_chunk_rn_avx2::<8>(w_row, s_row, x_even_ptrs, x_odd_ptrs, sk, e4m3_lut, out_r),
            _ => {}
        }
        return;
    }
    if sk == 1 || sk == 4 {
        let mut r = 0usize;
        while r + 1 < r_cnt {
            let (a, b) = dot_1row_r2_avx2(
                w_row,
                s_row,
                *x_even_ptrs.get_unchecked(r),
                *x_odd_ptrs.get_unchecked(r),
                *x_even_ptrs.get_unchecked(r + 1),
                *x_odd_ptrs.get_unchecked(r + 1),
                k_dim,
                sk,
                e4m3_lut,
            );
            *out_r.get_unchecked_mut(r) = a;
            *out_r.get_unchecked_mut(r + 1) = b;
            r += 2;
        }
        if r < r_cnt {
            *out_r.get_unchecked_mut(r) = dot_1row_r1_avx2(
                w_row,
                s_row,
                *x_even_ptrs.get_unchecked(r),
                *x_odd_ptrs.get_unchecked(r),
                k_dim,
                sk,
                e4m3_lut,
            );
        }
        return;
    }
    use std::arch::x86_64::*;
    let n_chunks = k_dim >> 9;
    let lut128 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    let lut_i8 = _mm256_broadcastsi128_si256(lut128);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mut wsum = [[0.0f32; 4]; 8];

    for w in 0..sk {
        let mut lanes = [[_mm_setzero_ps(); 8]; 8];
        let mut ch = w;
        while ch < n_chunks {
            let g_base = ch << 5;
            for q4 in 0..8usize {
                let g0 = g_base + (q4 << 2);
                let off0 = g0 << 3;
                let sc4 = load_4scales(s_row.add(g0), e4m3_lut);
                let raw = _mm256_loadu_si256(w_row.add(off0) as *const __m256i);
                let we_i8 = _mm256_shuffle_epi8(lut_i8, _mm256_and_si256(raw, mask_0f));
                let wo_i8 = _mm256_shuffle_epi8(lut_i8, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f));

                let we_lo = _mm256_castsi256_si128(we_i8);
                let wo_lo = _mm256_castsi256_si128(wo_i8);
                let mut q0 = [_mm_setzero_ps(); 8];
                let mut q1 = [_mm_setzero_ps(); 8];
                let mut q2 = [_mm_setzero_ps(); 8];
                let mut q3 = [_mm_setzero_ps(); 8];

                // Unpack 1 group (we, wo = 2 YMMs) at a time -> ZERO YMM register spills!
                let we = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(we_lo));
                let wo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wo_lo));
                for r in 0..r_cnt {
                    let xe_p = (*x_even_ptrs.get_unchecked(r)).add(off0);
                    let xo_p = (*x_odd_ptrs.get_unchecked(r)).add(off0);
                    let vp = _mm256_fmadd_ps(wo, _mm256_loadu_ps(xo_p), _mm256_mul_ps(we, _mm256_loadu_ps(xe_p)));
                    *q0.get_unchecked_mut(r) = _mm_add_ps(_mm256_castps256_ps128(vp), _mm256_extractf128_ps(vp, 1));
                }
                let we = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(we_lo)));
                let wo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(wo_lo)));
                for r in 0..r_cnt {
                    let xe_p = (*x_even_ptrs.get_unchecked(r)).add(off0 + 8);
                    let xo_p = (*x_odd_ptrs.get_unchecked(r)).add(off0 + 8);
                    let vp = _mm256_fmadd_ps(wo, _mm256_loadu_ps(xo_p), _mm256_mul_ps(we, _mm256_loadu_ps(xe_p)));
                    *q1.get_unchecked_mut(r) = _mm_add_ps(_mm256_castps256_ps128(vp), _mm256_extractf128_ps(vp, 1));
                }
                let we_hi = _mm256_extracti128_si256::<1>(we_i8);
                let wo_hi = _mm256_extracti128_si256::<1>(wo_i8);
                let we = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(we_hi));
                let wo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wo_hi));
                for r in 0..r_cnt {
                    let xe_p = (*x_even_ptrs.get_unchecked(r)).add(off0 + 16);
                    let xo_p = (*x_odd_ptrs.get_unchecked(r)).add(off0 + 16);
                    let vp = _mm256_fmadd_ps(wo, _mm256_loadu_ps(xo_p), _mm256_mul_ps(we, _mm256_loadu_ps(xe_p)));
                    *q2.get_unchecked_mut(r) = _mm_add_ps(_mm256_castps256_ps128(vp), _mm256_extractf128_ps(vp, 1));
                }
                let we = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(we_hi)));
                let wo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(wo_hi)));
                for r in 0..r_cnt {
                    let xe_p = (*x_even_ptrs.get_unchecked(r)).add(off0 + 24);
                    let xo_p = (*x_odd_ptrs.get_unchecked(r)).add(off0 + 24);
                    let vp = _mm256_fmadd_ps(wo, _mm256_loadu_ps(xo_p), _mm256_mul_ps(we, _mm256_loadu_ps(xe_p)));
                    *q3.get_unchecked_mut(r) = _mm_add_ps(_mm256_castps256_ps128(vp), _mm256_extractf128_ps(vp, 1));
                }
                for r in 0..r_cnt {
                    let a0 = *q0.get_unchecked(r);
                    let a1 = *q1.get_unchecked(r);
                    let a2 = *q2.get_unchecked(r);
                    let a3 = *q3.get_unchecked(r);
                    let s01 = _mm_add_ps(_mm_unpacklo_ps(a0, a1), _mm_unpackhi_ps(a0, a1));
                    let s23 = _mm_add_ps(_mm_unpacklo_ps(a2, a3), _mm_unpackhi_ps(a2, a3));
                    let gdot4 = _mm_add_ps(_mm_movelh_ps(s01, s23), _mm_movehl_ps(s23, s01));
                    let slot = lanes.get_unchecked_mut(r).get_unchecked_mut(q4);
                    *slot = _mm_fmadd_ps(gdot4, sc4, *slot);
                }
            }
            ch += sk;
        }
        for r in 0..r_cnt {
            let l0 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(lanes[r][0]), lanes[r][1]);
            let l1 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(lanes[r][2]), lanes[r][3]);
            let l2 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(lanes[r][4]), lanes[r][5]);
            let l3 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(lanes[r][6]), lanes[r][7]);
            wsum[r][w] = reduce32_avx2(l0, l1, l2, l3);
        }
    }
    if sk == 4 {
        for r in 0..r_cnt {
            out_r[r] = (wsum[r][0] + wsum[r][1]) + (wsum[r][2] + wsum[r][3]);
        }
    } else {
        for r in 0..r_cnt {
            out_r[r] = wsum[r][0];
        }
    }
}

fn dot_row_scalar(
    w_row: &[u8],
    s_row: &[u8],
    x_even_ptrs: &[*const f32; 8],
    x_odd_ptrs: &[*const f32; 8],
    r_cnt: usize,
    k_dim: usize,
    sk: usize,
    e4m3_lut: &[f32; 256],
    out_r: &mut [f32; 8],
) {
    let n_chunks = k_dim >> 9;
    let mut wsum = [[0.0f32; 4]; 8];
    for w in 0..sk {
        let mut lanes = [[0.0f32; 32]; 8];
        let mut ch = w;
        while ch < n_chunks {
            let g_base = ch << 5;
            for l in 0..32usize {
                let g = g_base + l;
                let sc = e4m3_lut[s_row[g] as usize];
                let w8 = &w_row[g * 8..g * 8 + 8];
                for r in 0..r_cnt {
                    let xe = unsafe { std::slice::from_raw_parts(x_even_ptrs[r].add(g * 8), 8) };
                    let xo = unsafe { std::slice::from_raw_parts(x_odd_ptrs[r].add(g * 8), 8) };
                    let gdot = dot16_scalar_canon(w8, xe, xo);
                    lanes[r][l] = gdot.mul_add(sc, lanes[r][l]);
                }
            }
            ch += sk;
        }
        for r in 0..r_cnt {
            wsum[r][w] = reduce32_canon(&lanes[r]);
        }
    }
    if sk == 4 {
        for r in 0..r_cnt {
            out_r[r] = (wsum[r][0] + wsum[r][1]) + (wsum[r][2] + wsum[r][3]);
        }
    } else {
        for r in 0..r_cnt {
            out_r[r] = wsum[r][0];
        }
    }
}

// ============================================================================
// cycle3-r78: Exact-i32 Group-16 AVX2 (`vpmaddubsw + vpmaddwd`) CPU MoE
// 100% 0-ULP bit-identical to GPU `ptx_sm120_fast18.rs` (`dp4a.s32.s32`)!
// ============================================================================

const E2M1_X2_I32_CANON: [i32; 16] = [
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
];

/// Exact IEEE-754 group-16 F32 -> S8 quantization into even/odd deinterleaved `i8` arrays
/// plus `x_scale[g]` and `x_bias[g] = 12 * sum(xq)` (for zero-sign-fixup unsigned `vpmaddubsw`).
/// 100% 0-ULP bit-identical to GPU `sm120_f32_to_s8_g16_canon_vec`!
#[inline]
pub fn quantize_f32_to_s8_g16_eo(
    src: &[f32],
    xq_even: &mut [i8],
    xq_odd: &mut [i8],
    xs: &mut [f32],
    xb: &mut [i32],
) {
    let ng = src.len() >> 4;
    debug_assert_eq!(src.len(), ng << 4);
    debug_assert!(xq_even.len() >= ng << 3 && xq_odd.len() >= ng << 3);
    debug_assert!(xs.len() >= ng && xb.len() >= ng);
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        unsafe {
            quantize_f32_to_s8_g16_eo_avx2(
                src.as_ptr(),
                xq_even.as_mut_ptr(),
                xq_odd.as_mut_ptr(),
                xs.as_mut_ptr(),
                xb.as_mut_ptr(),
                ng,
            );
        }
        return;
    }
    quantize_f32_to_s8_g16_eo_scalar(src, xq_even, xq_odd, xs, xb);
}

#[inline]
fn quantize_f32_to_s8_g16_eo_scalar(
    src: &[f32],
    xq_even: &mut [i8],
    xq_odd: &mut [i8],
    xs: &mut [f32],
    xb: &mut [i32],
) {
    let ng = src.len() >> 4;
    let inv127 = f32::from_bits(0x3C01_0204);
    for g in 0..ng {
        let base = g << 4;
        let mut amax = 0.0f32;
        for j in 0..16 {
            let a = unsafe { *src.get_unchecked(base + j) }.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax > 0.0f32 {
            unsafe {
                *xs.get_unchecked_mut(g) = amax * inv127;
            }
            let inv = 127.0f32 / amax;
            let mut sum = 0i32;
            let eo_base = g << 3;
            for j in 0..8 {
                let q0 = (unsafe { *src.get_unchecked(base + j * 2) } * inv)
                    .round_ties_even()
                    .clamp(-127.0f32, 127.0f32) as i32;
                let q1 = (unsafe { *src.get_unchecked(base + j * 2 + 1) } * inv)
                    .round_ties_even()
                    .clamp(-127.0f32, 127.0f32) as i32;
                sum += q0 + q1;
                unsafe {
                    *xq_even.get_unchecked_mut(eo_base + j) = q0 as i8;
                    *xq_odd.get_unchecked_mut(eo_base + j) = q1 as i8;
                }
            }
            unsafe {
                *xb.get_unchecked_mut(g) = sum * 12;
            }
        } else {
            let eo_base = g << 3;
            unsafe {
                *xs.get_unchecked_mut(g) = 0.0f32;
                *xb.get_unchecked_mut(g) = 0;
                std::ptr::write_bytes(xq_even.as_mut_ptr().add(eo_base), 0, 8);
                std::ptr::write_bytes(xq_odd.as_mut_ptr().add(eo_base), 0, 8);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn quantize_f32_to_s8_g16_eo_avx2(
    src: *const f32,
    xq_even: *mut i8,
    xq_odd: *mut i8,
    xs: *mut f32,
    xb: *mut i32,
    ng: usize,
) {
    use std::arch::x86_64::*;
    let sign_mask = _mm256_set1_ps(f32::from_bits(0x7FFF_FFFF));
    let v_lo = _mm256_set1_epi32(-127);
    let v_hi = _mm256_set1_epi32(127);
    let inv127 = f32::from_bits(0x3C01_0204);
    let shuf_eo = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    for g in 0..ng {
        let p = src.add(g << 4);
        let f0 = _mm256_loadu_ps(p);
        let f1 = _mm256_loadu_ps(p.add(8));
        let m8 = _mm256_max_ps(_mm256_and_ps(f0, sign_mask), _mm256_and_ps(f1, sign_mask));
        let m4 = _mm_max_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps(m8, 1));
        let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        let m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
        let amax = _mm_cvtss_f32(m1);
        let eo_off = g << 3;
        if amax > 0.0f32 {
            *xs.add(g) = amax * inv127;
            let inv = _mm256_set1_ps(127.0f32 / amax);
            let q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(f0, inv)), v_lo), v_hi);
            let q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(f1, inv)), v_lo), v_hi);
            // Sum all 16 quantized i32s for bias = 12 * sum(q)
            let s8 = _mm256_add_epi32(q0, q1);
            let s4 = _mm_add_epi32(_mm256_castsi256_si128(s8), _mm256_extracti128_si256::<1>(s8));
            let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32::<0x4E>(s4));
            let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0xB1>(s2));
            *xb.add(g) = _mm_cvtsi128_si32(s1) * 12;
            // Pack 16 i32 -> 16 i8 in exact order [0..15]
            let q0_16 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256::<1>(q0));
            let q1_16 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256::<1>(q1));
            let q16_i8 = _mm_packs_epi16(q0_16, q1_16);
            let eo = _mm_shuffle_epi8(q16_i8, shuf_eo);
            std::ptr::write_unaligned(xq_even.add(eo_off) as *mut i64, _mm_cvtsi128_si64(eo));
            std::ptr::write_unaligned(xq_odd.add(eo_off) as *mut i64, _mm_extract_epi64::<1>(eo));
        } else {
            *xs.add(g) = 0.0f32;
            *xb.add(g) = 0;
            std::ptr::write_unaligned(xq_even.add(eo_off) as *mut i64, 0);
            std::ptr::write_unaligned(xq_odd.add(eo_off) as *mut i64, 0);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn load_8scales_half(s_ptr: *const u8, e4m3_half_lut: &[f32; 256]) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    _mm256_setr_ps(
        *e4m3_half_lut.get_unchecked(*s_ptr as usize),
        *e4m3_half_lut.get_unchecked(*s_ptr.add(1) as usize),
        *e4m3_half_lut.get_unchecked(*s_ptr.add(2) as usize),
        *e4m3_half_lut.get_unchecked(*s_ptr.add(3) as usize),
        *e4m3_half_lut.get_unchecked(*s_ptr.add(4) as usize),
        *e4m3_half_lut.get_unchecked(*s_ptr.add(5) as usize),
        *e4m3_half_lut.get_unchecked(*s_ptr.add(6) as usize),
        *e4m3_half_lut.get_unchecked(*s_ptr.add(7) as usize),
    )
}

/// Core 8-group (`64 B` = 1 full cache line = 128 NVFP4 weights) Exact-`i32` AVX2 dot helper:
/// computes 8 exact `i32` group dots for ONE token given already-unpacked biased unsigned weights
/// `(we0, wo0)` (groups 0..4) and `(we1, wo1)` (groups 4..8).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot8_groups_i32_1tok_avx2(
    we0: std::arch::x86_64::__m256i,
    wo0: std::arch::x86_64::__m256i,
    we1: std::arch::x86_64::__m256i,
    wo1: std::arch::x86_64::__m256i,
    xe_p: *const i8,
    xo_p: *const i8,
    xb_p: *const i32,
    ones_i16: std::arch::x86_64::__m256i,
    perm_idx: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let xe0 = _mm256_loadu_si256(xe_p as *const __m256i);
    let xo0 = _mm256_loadu_si256(xo_p as *const __m256i);
    let s16_0 = _mm256_add_epi16(_mm256_maddubs_epi16(we0, xe0), _mm256_maddubs_epi16(wo0, xo0));
    let s32_0 = _mm256_madd_epi16(s16_0, ones_i16);

    let xe1 = _mm256_loadu_si256(xe_p.add(32) as *const __m256i);
    let xo1 = _mm256_loadu_si256(xo_p.add(32) as *const __m256i);
    let s16_1 = _mm256_add_epi16(_mm256_maddubs_epi16(we1, xe1), _mm256_maddubs_epi16(wo1, xo1));
    let s32_1 = _mm256_madd_epi16(s16_1, ones_i16);

    let f0 = _mm256_castsi256_ps(s32_0);
    let f1 = _mm256_castsi256_ps(s32_1);
    let ev = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(f0, f1));
    let od = _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(f0, f1));
    let sum_p = _mm256_add_epi32(ev, od);
    let dot8 = _mm256_sub_epi32(
        _mm256_permutevar8x32_epi32(sum_p, perm_idx),
        _mm256_loadu_si256(xb_p as *const __m256i),
    );
    _mm256_cvtepi32_ps(dot8)
}

/// Exact-`i32` 2-row x 1-token AVX2 `vpmaddubsw+vpmaddwd` dot product (`0-ULP` == GPU `dp4a.s32.s32`!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_2rows_i32_r1_avx2(
    wa_row: *const u8,
    sa_row: *const u8,
    wb_row: *const u8,
    sb_row: *const u8,
    xe_ptr: *const i8,
    xo_ptr: *const i8,
    xs_ptr: *const f32,
    xb_ptr: *const i32,
    k_dim: usize,
    e4m3_half_lut: &[f32; 256],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let n_chunks = k_dim >> 9;
    let lut128 = _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0);
    let lut_u8 = _mm256_broadcastsi128_si256(lut128);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_i16 = _mm256_set1_epi16(1);
    let perm_idx = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    let mut la = [_mm256_setzero_ps(); 4];
    let mut lb = [_mm256_setzero_ps(); 4];

    for ch in 0..n_chunks {
        let g_base = ch << 5;
        for q in 0..4usize {
            let g0 = g_base + (q << 3);
            let off = g0 << 3;
            if off + 256 < (k_dim >> 1) {
                _mm_prefetch::<_MM_HINT_T0>(wa_row.add(off + 256) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(wb_row.add(off + 256) as *const i8);
            }
            let fxs = _mm256_loadu_ps(xs_ptr.add(g0));
            let xe0 = _mm256_loadu_si256(xe_ptr.add(off) as *const __m256i);
            let xo0 = _mm256_loadu_si256(xo_ptr.add(off) as *const __m256i);
            let xe1 = _mm256_loadu_si256(xe_ptr.add(off + 32) as *const __m256i);
            let xo1 = _mm256_loadu_si256(xo_ptr.add(off + 32) as *const __m256i);
            let xb8 = _mm256_loadu_si256(xb_ptr.add(g0) as *const __m256i);

            // Row A
            let ra0 = _mm256_loadu_si256(wa_row.add(off) as *const __m256i);
            let ra1 = _mm256_loadu_si256(wa_row.add(off + 32) as *const __m256i);
            let wea0 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(ra0, mask_0f));
            let woa0 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(_mm256_srli_epi16(ra0, 4), mask_0f));
            let wea1 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(ra1, mask_0f));
            let woa1 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(_mm256_srli_epi16(ra1, 4), mask_0f));
            let sa32_0 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(wea0, xe0), _mm256_maddubs_epi16(woa0, xo0)), ones_i16);
            let sa32_1 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(wea1, xe1), _mm256_maddubs_epi16(woa1, xo1)), ones_i16);
            let eva = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(_mm256_castsi256_ps(sa32_0), _mm256_castsi256_ps(sa32_1)));
            let oda = _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(_mm256_castsi256_ps(sa32_0), _mm256_castsi256_ps(sa32_1)));
            let da8 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_permutevar8x32_epi32(_mm256_add_epi32(eva, oda), perm_idx), xb8));
            let fsca = _mm256_mul_ps(load_8scales_half(sa_row.add(g0), e4m3_half_lut), fxs);
            la[q] = _mm256_fmadd_ps(da8, fsca, la[q]);

            // Row B
            let rb0 = _mm256_loadu_si256(wb_row.add(off) as *const __m256i);
            let rb1 = _mm256_loadu_si256(wb_row.add(off + 32) as *const __m256i);
            let web0 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(rb0, mask_0f));
            let wob0 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(_mm256_srli_epi16(rb0, 4), mask_0f));
            let web1 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(rb1, mask_0f));
            let wob1 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(_mm256_srli_epi16(rb1, 4), mask_0f));
            let sb32_0 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(web0, xe0), _mm256_maddubs_epi16(wob0, xo0)), ones_i16);
            let sb32_1 = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(web1, xe1), _mm256_maddubs_epi16(wob1, xo1)), ones_i16);
            let evb = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(_mm256_castsi256_ps(sb32_0), _mm256_castsi256_ps(sb32_1)));
            let odb = _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(_mm256_castsi256_ps(sb32_0), _mm256_castsi256_ps(sb32_1)));
            let db8 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_permutevar8x32_epi32(_mm256_add_epi32(evb, odb), perm_idx), xb8));
            let fscb = _mm256_mul_ps(load_8scales_half(sb_row.add(g0), e4m3_half_lut), fxs);
            lb[q] = _mm256_fmadd_ps(db8, fscb, lb[q]);
        }
    }
    (
        reduce32_avx2(la[0], la[1], la[2], la[3]),
        reduce32_avx2(lb[0], lb[1], lb[2], lb[3]),
    )
}

/// Zero-spill single-row x `R`-token (`R = 2..=8`) Exact-`i32` AVX2 `vpmaddubsw+vpmaddwd` dot product
/// (Lean 4 `Wave2Laptop8GbR34.lean` Theorem 5): uses `q`-outer (`0..4`), `ch`-inner (`0..n_chunks`)
/// so only `R` (`<= 8`) live YMM accumulators exist (down from `8 * R <= 64` in the old fused 2-row
/// implementation -> zero YMM stack spills!), while preserving exact per-lane `ch = 0..n_chunks` FMA
/// evaluation order (100% 0-ULP bit-identical to GPU `ptx_sm120_fast18.rs`!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_1row_i32_rn_avx2<const R: usize>(
    w_row: *const u8,
    s_row: *const u8,
    xe_ptrs: &[*const i8; 8],
    xo_ptrs: &[*const i8; 8],
    xs_ptrs: &[*const f32; 8],
    xb_ptrs: &[*const i32; 8],
    k_dim: usize,
    e4m3_half_lut: &[f32; 256],
    out: &mut [f32; 8],
) {
    use std::arch::x86_64::*;
    let n_chunks = k_dim >> 9;
    let lut128 = _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0);
    let lut_u8 = _mm256_broadcastsi128_si256(lut128);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_i16 = _mm256_set1_epi16(1);
    let perm_idx = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    let mut lq = [[_mm256_setzero_ps(); 4]; R];

    for q in 0..4usize {
        let mut acc = [_mm256_setzero_ps(); R];
        for ch in 0..n_chunks {
            let g0 = (ch << 5) + (q << 3);
            let off = g0 << 3;
            let r0 = _mm256_loadu_si256(w_row.add(off) as *const __m256i);
            let r1 = _mm256_loadu_si256(w_row.add(off + 32) as *const __m256i);
            let we0 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(r0, mask_0f));
            let wo0 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(_mm256_srli_epi16(r0, 4), mask_0f));
            let we1 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(r1, mask_0f));
            let wo1 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(_mm256_srli_epi16(r1, 4), mask_0f));
            let fws = load_8scales_half(s_row.add(g0), e4m3_half_lut);
            for r in 0..R {
                let d8 = dot8_groups_i32_1tok_avx2(
                    we0, wo0, we1, wo1,
                    (*xe_ptrs.get_unchecked(r)).add(off),
                    (*xo_ptrs.get_unchecked(r)).add(off),
                    (*xb_ptrs.get_unchecked(r)).add(g0),
                    ones_i16, perm_idx,
                );
                let fsc = _mm256_mul_ps(fws, _mm256_loadu_ps((*xs_ptrs.get_unchecked(r)).add(g0)));
                let slot = acc.get_unchecked_mut(r);
                *slot = _mm256_fmadd_ps(d8, fsc, *slot);
            }
        }
        for r in 0..R {
            *lq.get_unchecked_mut(r).get_unchecked_mut(q) = *acc.get_unchecked(r);
        }
    }
    for r in 0..R {
        *out.get_unchecked_mut(r) = reduce32_avx2(lq[r][0], lq[r][1], lq[r][2], lq[r][3]);
    }
}

/// Exact-`i32` 2-row x `R`-token (`R = 2..=8`) AVX2 `vpmaddubsw+vpmaddwd` dot product:
/// unpacks each 64-byte weight cache line ONCE and reuses it across ALL `R` tokens!
/// 100% 0-ULP bit-identical to GPU `sm120_nvfp4_moe_ptrtbl_i32_gu_f32` & `down_f32`!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_2rows_i32_rn_avx2<const R: usize>(
    wa_row: *const u8,
    sa_row: *const u8,
    wb_row: *const u8,
    sb_row: *const u8,
    xe_ptrs: &[*const i8; 8],
    xo_ptrs: &[*const i8; 8],
    xs_ptrs: &[*const f32; 8],
    xb_ptrs: &[*const i32; 8],
    k_dim: usize,
    e4m3_half_lut: &[f32; 256],
    out_a: &mut [f32; 8],
    out_b: &mut [f32; 8],
) {
    dot_1row_i32_rn_avx2::<R>(wa_row, sa_row, xe_ptrs, xo_ptrs, xs_ptrs, xb_ptrs, k_dim, e4m3_half_lut, out_a);
    dot_1row_i32_rn_avx2::<R>(wb_row, sb_row, xe_ptrs, xo_ptrs, xs_ptrs, xb_ptrs, k_dim, e4m3_half_lut, out_b);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_2rows_i32_dispatch_avx2(
    wa_row: *const u8,
    sa_row: *const u8,
    wb_row: *const u8,
    sb_row: *const u8,
    xe_ptrs: &[*const i8; 8],
    xo_ptrs: &[*const i8; 8],
    xs_ptrs: &[*const f32; 8],
    xb_ptrs: &[*const i32; 8],
    r_cnt: usize,
    k_dim: usize,
    e4m3_half_lut: &[f32; 256],
    out_a: &mut [f32; 8],
    out_b: &mut [f32; 8],
) {
    match r_cnt {
        1 => {
            let (a, b) = dot_2rows_i32_r1_avx2(
                wa_row, sa_row, wb_row, sb_row,
                xe_ptrs[0], xo_ptrs[0], xs_ptrs[0], xb_ptrs[0],
                k_dim, e4m3_half_lut,
            );
            out_a[0] = a;
            out_b[0] = b;
        }
        2 => dot_2rows_i32_rn_avx2::<2>(wa_row, sa_row, wb_row, sb_row, xe_ptrs, xo_ptrs, xs_ptrs, xb_ptrs, k_dim, e4m3_half_lut, out_a, out_b),
        3 => dot_2rows_i32_rn_avx2::<3>(wa_row, sa_row, wb_row, sb_row, xe_ptrs, xo_ptrs, xs_ptrs, xb_ptrs, k_dim, e4m3_half_lut, out_a, out_b),
        4 => dot_2rows_i32_rn_avx2::<4>(wa_row, sa_row, wb_row, sb_row, xe_ptrs, xo_ptrs, xs_ptrs, xb_ptrs, k_dim, e4m3_half_lut, out_a, out_b),
        5 => dot_2rows_i32_rn_avx2::<5>(wa_row, sa_row, wb_row, sb_row, xe_ptrs, xo_ptrs, xs_ptrs, xb_ptrs, k_dim, e4m3_half_lut, out_a, out_b),
        6 => dot_2rows_i32_rn_avx2::<6>(wa_row, sa_row, wb_row, sb_row, xe_ptrs, xo_ptrs, xs_ptrs, xb_ptrs, k_dim, e4m3_half_lut, out_a, out_b),
        7 => dot_2rows_i32_rn_avx2::<7>(wa_row, sa_row, wb_row, sb_row, xe_ptrs, xo_ptrs, xs_ptrs, xb_ptrs, k_dim, e4m3_half_lut, out_a, out_b),
        _ => dot_2rows_i32_rn_avx2::<8>(wa_row, sa_row, wb_row, sb_row, xe_ptrs, xo_ptrs, xs_ptrs, xb_ptrs, k_dim, e4m3_half_lut, out_a, out_b),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_1row_i32_avx2(
    w_row: *const u8,
    s_row: *const u8,
    xe_ptrs: &[*const i8; 8],
    xo_ptrs: &[*const i8; 8],
    xs_ptrs: &[*const f32; 8],
    xb_ptrs: &[*const i32; 8],
    r_cnt: usize,
    k_dim: usize,
    e4m3_half_lut: &[f32; 256],
    out_r: &mut [f32; 8],
) {
    use std::arch::x86_64::*;
    let n_chunks = k_dim >> 9;
    let lut128 = _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0);
    let lut_u8 = _mm256_broadcastsi128_si256(lut128);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_i16 = _mm256_set1_epi16(1);
    let perm_idx = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    let mut la = [[_mm256_setzero_ps(); 4]; 8];
    for ch in 0..n_chunks {
        let g_base = ch << 5;
        for q in 0..4usize {
            let g0 = g_base + (q << 3);
            let off = g0 << 3;
            let r0 = _mm256_loadu_si256(w_row.add(off) as *const __m256i);
            let r1 = _mm256_loadu_si256(w_row.add(off + 32) as *const __m256i);
            let we0 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(r0, mask_0f));
            let wo0 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(_mm256_srli_epi16(r0, 4), mask_0f));
            let we1 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(r1, mask_0f));
            let wo1 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(_mm256_srli_epi16(r1, 4), mask_0f));
            let fws = load_8scales_half(s_row.add(g0), e4m3_half_lut);
            for r in 0..r_cnt {
                let d8 = dot8_groups_i32_1tok_avx2(
                    we0, wo0, we1, wo1,
                    (*xe_ptrs.get_unchecked(r)).add(off),
                    (*xo_ptrs.get_unchecked(r)).add(off),
                    (*xb_ptrs.get_unchecked(r)).add(g0),
                    ones_i16, perm_idx,
                );
                let fsc = _mm256_mul_ps(fws, _mm256_loadu_ps((*xs_ptrs.get_unchecked(r)).add(g0)));
                la[r][q] = _mm256_fmadd_ps(d8, fsc, la[r][q]);
            }
        }
    }
    for r in 0..r_cnt {
        out_r[r] = reduce32_avx2(la[r][0], la[r][1], la[r][2], la[r][3]);
    }
}

/// Exact scalar fallback for `i32` group-16 MoE (0-ULP bit-identical to AVX2 & GPU `dp4a.s32.s32`!).
fn dot_row_i32_scalar(
    w_row: &[u8],
    s_row: &[u8],
    xe_ptrs: &[*const i8; 8],
    xo_ptrs: &[*const i8; 8],
    xs_ptrs: &[*const f32; 8],
    r_cnt: usize,
    k_dim: usize,
    e4m3_half_lut: &[f32; 256],
    out_r: &mut [f32; 8],
) {
    let n_chunks = k_dim >> 9;
    let mut lanes = [[0.0f32; 32]; 8];
    for ch in 0..n_chunks {
        let g_base = ch << 5;
        for l in 0..32usize {
            let g = g_base + l;
            let fws = e4m3_half_lut[s_row[g] as usize];
            let w8 = &w_row[g * 8..g * 8 + 8];
            for r in 0..r_cnt {
                let mut dot = 0i32;
                let xe = unsafe { std::slice::from_raw_parts(xe_ptrs[r].add(g * 8), 8) };
                let xo = unsafe { std::slice::from_raw_parts(xo_ptrs[r].add(g * 8), 8) };
                for j in 0..8 {
                    let b = w8[j];
                    dot += E2M1_X2_I32_CANON[(b & 0x0F) as usize] * (xe[j] as i32);
                    dot += E2M1_X2_I32_CANON[(b >> 4) as usize] * (xo[j] as i32);
                }
                let fsc = fws * unsafe { *xs_ptrs[r].add(g) };
                lanes[r][l] = (dot as f32).mul_add(fsc, lanes[r][l]);
            }
        }
    }
    for r in 0..r_cnt {
        out_r[r] = reduce32_canon(&lanes[r]);
    }
}

/// GPU ready flag values in `HybridMailbox::gpu_ready[layer]`.
pub const HYBRID_GPU_PENDING: u32 = 0;
pub const HYBRID_GPU_READY: u32 = 1;
pub const HYBRID_GPU_ABORTED: u32 = 2;

/// CPU completion flag values in `HybridMailbox::cpu_done[layer]`.
pub const HYBRID_CPU_PENDING: u32 = 0;
pub const HYBRID_CPU_DONE: u32 = 1;
pub const HYBRID_CPU_ABORT: u32 = 2;

/// Persistent per-layer fault status bitmask returned by `HybridMailbox::layer_status`.
pub const HYBRID_LAYER_STATUS_OK: u32 = 0;
pub const HYBRID_LAYER_ERR_GPU_TIMEOUT: u32 = 1;
pub const HYBRID_LAYER_ERR_CPU_ABORT: u32 = 2;

/// Default GPU spin-poll limit (~1.25 s at 500 ns/poll), matching `ptx_sm120_fast4.rs:1274`.
pub const HYBRID_MAILBOX_DEFAULT_MAX_POLLS: u32 = 2_500_000;

/// Exact byte layout of a `HybridMailbox` backing buffer.
/// All alignment and pairwise non-overlap invariants are formally machine-checked in
/// `proofs/hybrid_mailbox_timeout_safety.lean`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridMailboxLayout {
    pub num_layers: usize,
    pub max_m: usize,
    pub h: usize,
    pub top_k: usize,
    pub nl_bytes: usize,
    pub pairs_bytes: usize,
    pub off_gpu_ready: usize,
    pub off_cpu_done: usize,
    pub off_cold_count: usize,
    pub off_gpu_timeout: usize,
    pub off_gpu_abort: usize,
    pub off_step_abort: usize,
    pub off_eids: usize,
    pub off_wts: usize,
    pub off_cold_pairs: usize,
    pub off_x: usize,
    pub x_bytes: usize,
    pub off_cold_out: usize,
    pub cold_out_bytes: usize,
    pub total_bytes: usize,
}

impl HybridMailboxLayout {
    pub fn compute(num_layers: usize, max_m: usize, h: usize, top_k: usize) -> Self {
        let nl_bytes = (num_layers * 4).div_ceil(256) * 256;
        let max_pairs = max_m * top_k;
        let pairs_bytes = (max_pairs * 4).div_ceil(256) * 256;
        let off_gpu_ready = 0usize;
        let off_cpu_done = off_gpu_ready + nl_bytes;
        let off_cold_count = off_cpu_done + nl_bytes;
        let off_gpu_timeout = off_cold_count + nl_bytes;
        let off_gpu_abort = off_gpu_timeout + nl_bytes;
        let off_step_abort = off_gpu_abort + nl_bytes;
        let off_eids = off_step_abort + 256;
        let off_wts = off_eids + pairs_bytes;
        let off_cold_pairs = off_wts + pairs_bytes;
        let off_x = (off_cold_pairs + pairs_bytes).div_ceil(4096) * 4096;
        let x_bytes = (max_m * h * 4).div_ceil(256) * 256;
        let off_cold_out = off_x + x_bytes;
        let cold_out_bytes = max_pairs * h * 4;
        let total_bytes = off_cold_out + cold_out_bytes;
        Self {
            num_layers,
            max_m,
            h,
            top_k,
            nl_bytes,
            pairs_bytes,
            off_gpu_ready,
            off_cpu_done,
            off_cold_count,
            off_gpu_timeout,
            off_gpu_abort,
            off_step_abort,
            off_eids,
            off_wts,
            off_cold_pairs,
            off_x,
            x_bytes,
            off_cold_out,
            cold_out_bytes,
            total_bytes,
        }
    }
}

/// Abort all pending layers (`cpu_done == PENDING -> ABORT`) and set `step_abort = 1`.
///
/// # Safety
/// `cpu_done_base` must point to `num_layers` properly aligned `AtomicU32` words and
/// `step_abort_ptr` must point to a properly aligned `AtomicU32`, both valid for the call.
#[inline]
unsafe fn abort_remaining_layers_raw(
    cpu_done_base: *const AtomicU32,
    step_abort_ptr: *const AtomicU32,
    num_layers: usize,
    _from_layer: usize,
) {
    (*step_abort_ptr).store(1, Ordering::Release);
    for l in 0..num_layers {
        let _ = (*cpu_done_base.add(l)).compare_exchange(
            HYBRID_CPU_PENDING,
            HYBRID_CPU_ABORT,
            Ordering::Release,
            Ordering::Relaxed,
        );
    }
    std::sync::atomic::fence(Ordering::SeqCst);
}

#[inline]
unsafe fn reset_step_flags_raw(base: *const u8, layout: &HybridMailboxLayout) {
    let ready = base.add(layout.off_gpu_ready) as *const AtomicU32;
    let done = base.add(layout.off_cpu_done) as *const AtomicU32;
    let cnt = base.add(layout.off_cold_count) as *const AtomicU32;
    let to = base.add(layout.off_gpu_timeout) as *const AtomicU32;
    let ab = base.add(layout.off_gpu_abort) as *const AtomicU32;
    let sa = &*(base.add(layout.off_step_abort) as *const AtomicU32);
    for l in 0..layout.num_layers {
        (*ready.add(l)).store(HYBRID_GPU_PENDING, Ordering::Relaxed);
        (*done.add(l)).store(HYBRID_CPU_PENDING, Ordering::Relaxed);
        (*cnt.add(l)).store(0, Ordering::Relaxed);
        (*to.add(l)).store(0, Ordering::Relaxed);
        (*ab.add(l)).store(0, Ordering::Relaxed);
    }
    sa.store(0, Ordering::Relaxed);
    std::sync::atomic::fence(Ordering::SeqCst);
}

#[inline]
unsafe fn layer_status_raw(base: *const u8, layout: &HybridMailboxLayout, layer: usize) -> u32 {
    debug_assert!(layer < layout.num_layers);
    let to = &*(base.add(layout.off_gpu_timeout + layer * 4) as *const AtomicU32);
    let ab = &*(base.add(layout.off_gpu_abort + layer * 4) as *const AtomicU32);
    let done = &*(base.add(layout.off_cpu_done + layer * 4) as *const AtomicU32);
    let mut mask = HYBRID_LAYER_STATUS_OK;
    if to.load(Ordering::Acquire) != 0 {
        mask |= HYBRID_LAYER_ERR_GPU_TIMEOUT;
    }
    if ab.load(Ordering::Acquire) != 0 || done.load(Ordering::Acquire) == HYBRID_CPU_ABORT {
        mask |= HYBRID_LAYER_ERR_CPU_ABORT;
    }
    mask
}

#[inline]
unsafe fn step_aborted_raw(base: *const u8, layout: &HybridMailboxLayout) -> bool {
    let sa = &*(base.add(layout.off_step_abort) as *const AtomicU32);
    sa.load(Ordering::Acquire) != 0
}

#[inline]
unsafe fn check_step_errors_raw(
    base: *const u8,
    layout: &HybridMailboxLayout,
) -> Result<(), BackendError> {
    std::sync::atomic::fence(Ordering::Acquire);
    let mut first_timeout: Option<usize> = None;
    let mut timeout_count = 0usize;
    let mut first_abort: Option<usize> = None;
    let mut abort_count = 0usize;
    for l in 0..layout.num_layers {
        let st = layer_status_raw(base, layout, l);
        if (st & HYBRID_LAYER_ERR_GPU_TIMEOUT) != 0 {
            if first_timeout.is_none() {
                first_timeout = Some(l);
            }
            timeout_count += 1;
        }
        if (st & HYBRID_LAYER_ERR_CPU_ABORT) != 0 {
            if first_abort.is_none() {
                first_abort = Some(l);
            }
            abort_count += 1;
        }
    }
    if let Some(l) = first_timeout {
        return Err(BackendError::Device(format!(
            "HybridMailbox GPU timeout persisted at layer {l} (timeout_layers={timeout_count}, abort_layers={abort_count}); refusing to emit tokens"
        )));
    }
    if let Some(l) = first_abort {
        return Err(BackendError::Device(format!(
            "HybridMailbox step aborted at layer {l} (abort_layers={abort_count}); refusing to emit tokens"
        )));
    }
    if step_aborted_raw(base, layout) {
        return Err(BackendError::Device(
            "HybridMailbox step_abort flag persisted; refusing to emit tokens".into(),
        ));
    }
    Ok(())
}

#[inline]
unsafe fn wait_gpu_ready_raw(
    base: *const u8,
    layout: &HybridMailboxLayout,
    layer: usize,
    timeout_ms: u64,
) -> Result<(), BackendError> {
    debug_assert!(layer < layout.num_layers);
    let flag = &*(base.add(layout.off_gpu_ready + layer * 4) as *const AtomicU32);
    let sa = &*(base.add(layout.off_step_abort) as *const AtomicU32);
    let done_base = base.add(layout.off_cpu_done) as *const AtomicU32;
    let mut spins = 0u32;
    let t0 = std::time::Instant::now();
    loop {
        let v = flag.load(Ordering::Acquire);
        if v == HYBRID_GPU_READY {
            if sa.load(Ordering::Acquire) != 0 {
                abort_remaining_layers_raw(done_base, sa as *const AtomicU32, layout.num_layers, layer);
                return Err(check_step_errors_raw(base, layout).unwrap_err());
            }
            return Ok(());
        }
        if v != HYBRID_GPU_PENDING {
            abort_remaining_layers_raw(done_base, sa as *const AtomicU32, layout.num_layers, layer);
            return Err(BackendError::Device(format!(
                "HybridMailbox GPU aborted before layer {layer} (gpu_ready={v}); releasing remaining layers"
            )));
        }
        std::hint::spin_loop();
        spins = spins.wrapping_add(1);
        if (spins & 0xFF) == 0 && sa.load(Ordering::Acquire) != 0 {
            abort_remaining_layers_raw(done_base, sa as *const AtomicU32, layout.num_layers, layer);
            return Err(check_step_errors_raw(base, layout).unwrap_err());
        }
        if (spins & 0xFFFF) == 0 && t0.elapsed().as_millis() as u64 > timeout_ms {
            abort_remaining_layers_raw(done_base, sa as *const AtomicU32, layout.num_layers, layer);
            return Err(BackendError::Device(format!(
                "HybridMailbox timeout waiting for GPU layer {layer} after {timeout_ms}ms; released remaining layers"
            )));
        }
    }
}

/// RAII abort guard for `drive_hybrid_mailbox`: releases all remaining GPU layers on ANY early
/// error return or panic unless explicitly disarmed after every layer succeeds.
pub struct HybridMailboxStepGuard {
    cpu_done_base: *const AtomicU32,
    step_abort_ptr: *const AtomicU32,
    num_layers: usize,
    cur_layer: usize,
    armed: bool,
}

impl HybridMailboxStepGuard {
    #[inline]
    pub fn set_layer(&mut self, layer: usize) {
        self.cur_layer = layer;
    }

    #[inline]
    pub fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for HybridMailboxStepGuard {
    fn drop(&mut self) {
        if self.armed {
            // SAFETY: Guard is scoped strictly within the lifetime of its parent mailbox buffer.
            unsafe {
                abort_remaining_layers_raw(
                    self.cpu_done_base,
                    self.step_abort_ptr,
                    self.num_layers,
                    self.cur_layer,
                );
            }
        }
    }
}

/// Zero-sync `DEVICEMAP` GPU<->CPU mailbox enabling single-CUDA-Graph Hybrid GPU+CPU MoE
/// execution with zero WDDM/CUDA stream synchronizations per layer.
pub struct HybridMailbox {
    buf: PinnedHostBuf,
    layout: HybridMailboxLayout,
}

impl HybridMailbox {
    pub fn alloc(
        drv: &CudaDriver,
        num_layers: usize,
        max_m: usize,
        h: usize,
        top_k: usize,
    ) -> Result<Self, BackendError> {
        let layout = HybridMailboxLayout::compute(num_layers, max_m, h, top_k);
        let mut buf = drv.alloc_pinned_host_mapped(layout.total_bytes)?;
        if buf.dev_ptr() == 0 {
            return Err(BackendError::Unavailable(
                "HybridMailbox requires DEVICEMAP pinned host memory".into(),
            ));
        }
        buf.as_mut_slice().fill(0);
        Ok(Self { buf, layout })
    }

    #[inline]
    pub fn layout(&self) -> &HybridMailboxLayout {
        &self.layout
    }

    #[inline]
    pub fn dev_gpu_ready(&self, layer: usize) -> CuDevicePtr {
        debug_assert!(layer < self.layout.num_layers);
        self.buf.dev_ptr() + (self.layout.off_gpu_ready + layer * 4) as u64
    }

    #[inline]
    pub fn dev_cpu_done(&self, layer: usize) -> CuDevicePtr {
        debug_assert!(layer < self.layout.num_layers);
        self.buf.dev_ptr() + (self.layout.off_cpu_done + layer * 4) as u64
    }

    #[inline]
    pub fn dev_cold_count(&self, layer: usize) -> CuDevicePtr {
        debug_assert!(layer < self.layout.num_layers);
        self.buf.dev_ptr() + (self.layout.off_cold_count + layer * 4) as u64
    }

    #[inline]
    pub fn dev_gpu_timeout(&self, layer: usize) -> CuDevicePtr {
        debug_assert!(layer < self.layout.num_layers);
        self.buf.dev_ptr() + (self.layout.off_gpu_timeout + layer * 4) as u64
    }

    #[inline]
    pub fn dev_gpu_abort(&self, layer: usize) -> CuDevicePtr {
        debug_assert!(layer < self.layout.num_layers);
        self.buf.dev_ptr() + (self.layout.off_gpu_abort + layer * 4) as u64
    }

    #[inline]
    pub fn dev_step_abort(&self) -> CuDevicePtr {
        self.buf.dev_ptr() + self.layout.off_step_abort as u64
    }

    #[inline]
    pub fn dev_eids(&self) -> CuDevicePtr {
        self.buf.dev_ptr() + self.layout.off_eids as u64
    }

    #[inline]
    pub fn dev_wts(&self) -> CuDevicePtr {
        self.buf.dev_ptr() + self.layout.off_wts as u64
    }

    #[inline]
    pub fn dev_cold_pairs(&self) -> CuDevicePtr {
        self.buf.dev_ptr() + self.layout.off_cold_pairs as u64
    }

    #[inline]
    pub fn dev_x(&self) -> CuDevicePtr {
        self.buf.dev_ptr() + self.layout.off_x as u64
    }

    #[inline]
    pub fn dev_cold_out(&self) -> CuDevicePtr {
        self.buf.dev_ptr() + self.layout.off_cold_out as u64
    }

    #[inline]
    pub fn reset_step_flags(&self) {
        let base = self.buf.as_ptr() as *const u8;
        unsafe { reset_step_flags_raw(base, &self.layout) };
    }

    /// Arm an RAII abort guard that releases all remaining GPU layers if the CPU side returns an
    /// error or panics mid-step. Caller must ensure the guard drops before `self` is dropped.
    #[inline]
    pub fn arm_step_abort_guard(&self) -> HybridMailboxStepGuard {
        let base = self.buf.as_ptr() as *const u8;
        unsafe {
            HybridMailboxStepGuard {
                cpu_done_base: base.add(self.layout.off_cpu_done) as *const AtomicU32,
                step_abort_ptr: base.add(self.layout.off_step_abort) as *const AtomicU32,
                num_layers: self.layout.num_layers,
                cur_layer: 0,
                armed: true,
            }
        }
    }

    /// Release all pending GPU layers immediately (`step_abort = 1`, `cpu_done[pending] = ABORT`).
    #[inline]
    pub fn abort_remaining_layers(&self, from_layer: usize) {
        let base = self.buf.as_ptr() as *const u8;
        unsafe {
            abort_remaining_layers_raw(
                base.add(self.layout.off_cpu_done) as *const AtomicU32,
                base.add(self.layout.off_step_abort) as *const AtomicU32,
                self.layout.num_layers,
                from_layer,
            );
        }
    }

    /// Persistent per-layer fault bitmask (`HYBRID_LAYER_STATUS_OK`, `HYBRID_LAYER_ERR_GPU_TIMEOUT`,
    /// `HYBRID_LAYER_ERR_CPU_ABORT`).
    #[inline]
    pub fn layer_status(&self, layer: usize) -> u32 {
        unsafe { layer_status_raw(self.buf.as_ptr() as *const u8, &self.layout, layer) }
    }

    #[inline]
    pub fn step_aborted(&self) -> bool {
        unsafe { step_aborted_raw(self.buf.as_ptr() as *const u8, &self.layout) }
    }

    /// Verify zero persistent GPU timeouts or aborts occurred on any layer in the current step.
    /// Must be checked BEFORE emitting or committing tokens.
    #[inline]
    pub fn check_step_errors(&self) -> Result<(), BackendError> {
        unsafe { check_step_errors_raw(self.buf.as_ptr() as *const u8, &self.layout) }
    }

    /// Spin-wait until GPU layer `layer` has written `x`, `eids`, `wts` and released `gpu_ready[layer]`.
    #[inline]
    pub fn wait_gpu_ready(&self, layer: usize, timeout_ms: u64) -> Result<(), BackendError> {
        unsafe { wait_gpu_ready_raw(self.buf.as_ptr() as *const u8, &self.layout, layer, timeout_ms) }
    }

    /// Publish `cold_count[layer]` and release `cpu_done[layer] = 1` for GPU `wait_scatter_cold_v2`.
    #[inline]
    pub fn signal_cpu_done(&self, layer: usize, n_cold: u32) {
        debug_assert!(layer < self.layout.num_layers);
        unsafe {
            let base = self.buf.as_ptr() as *const u8;
            let cnt = &*(base.add(self.layout.off_cold_count + layer * 4) as *const AtomicU32);
            cnt.store(n_cold, Ordering::Relaxed);
            let done = &*(base.add(self.layout.off_cpu_done + layer * 4) as *const AtomicU32);
            done.store(HYBRID_CPU_DONE, Ordering::Release);
        }
    }

    #[inline]
    pub fn eids_slice(&self, m: usize) -> &[u32] {
        debug_assert!(m <= self.layout.max_m);
        unsafe {
            std::slice::from_raw_parts(
                (self.buf.as_ptr() as *const u8).add(self.layout.off_eids) as *const u32,
                m * self.layout.top_k,
            )
        }
    }

    #[inline]
    pub fn wts_slice(&self, m: usize) -> &[f32] {
        debug_assert!(m <= self.layout.max_m);
        unsafe {
            std::slice::from_raw_parts(
                (self.buf.as_ptr() as *const u8).add(self.layout.off_wts) as *const f32,
                m * self.layout.top_k,
            )
        }
    }

    #[inline]
    pub fn x_slice(&self, m: usize) -> &[f32] {
        debug_assert!(m <= self.layout.max_m);
        unsafe {
            std::slice::from_raw_parts(
                (self.buf.as_ptr() as *const u8).add(self.layout.off_x) as *const f32,
                m * self.layout.h,
            )
        }
    }

    #[inline]
    pub fn cold_pairs_mut(&mut self) -> &mut [u32] {
        unsafe {
            std::slice::from_raw_parts_mut(
                (self.buf.as_mut_ptr() as *mut u8).add(self.layout.off_cold_pairs) as *mut u32,
                self.layout.max_m * self.layout.top_k,
            )
        }
    }

    #[inline]
    pub fn cold_out_mut(&mut self, n_cold: usize) -> &mut [f32] {
        debug_assert!(n_cold <= self.layout.max_m * self.layout.top_k);
        unsafe {
            std::slice::from_raw_parts_mut(
                (self.buf.as_mut_ptr() as *mut u8).add(self.layout.off_cold_out) as *mut f32,
                n_cold * self.layout.h,
            )
        }
    }

    /// Disjoint mutable access to `cold_out` while reading `x` (non-overlapping offsets in `buf`).
    #[inline]
    pub fn x_and_cold_out_mut(&mut self, m: usize, n_cold: usize) -> (&[f32], &mut [f32]) {
        debug_assert!(m <= self.layout.max_m && n_cold <= self.layout.max_m * self.layout.top_k);
        let base = self.buf.as_mut_ptr() as *mut u8;
        unsafe {
            let x = std::slice::from_raw_parts(base.add(self.layout.off_x) as *const f32, m * self.layout.h);
            let out = std::slice::from_raw_parts_mut(
                base.add(self.layout.off_cold_out) as *mut f32,
                n_cold * self.layout.h,
            );
            (x, out)
        }
    }
}

/// Pure host-RAM `HybridMailbox` sharing the exact same `HybridMailboxLayout` and atomic
/// handshake/abort/error state machine as `HybridMailbox`, usable in zero-GPU deterministic tests.
pub struct HostHybridMailbox {
    raw: Vec<u8>,
    base_off: usize,
    layout: HybridMailboxLayout,
}

// SAFETY: All cross-thread control flags are accessed via `AtomicU32` with Release/Acquire/SeqCst;
// payload slots obey the single-owner GPU<->CPU handshake.
unsafe impl Send for HostHybridMailbox {}
unsafe impl Sync for HostHybridMailbox {}

impl HostHybridMailbox {
    pub fn new(num_layers: usize, max_m: usize, h: usize, top_k: usize) -> Self {
        let layout = HybridMailboxLayout::compute(num_layers, max_m, h, top_k);
        let raw = vec![0u8; layout.total_bytes + 4096];
        let ptr = raw.as_ptr() as usize;
        let base_off = (4096 - (ptr & 4095)) & 4095;
        Self { raw, base_off, layout }
    }

    #[inline]
    fn base_ptr(&self) -> *const u8 {
        unsafe { self.raw.as_ptr().add(self.base_off) }
    }

    #[inline]
    pub fn layout(&self) -> &HybridMailboxLayout {
        &self.layout
    }

    #[inline]
    pub fn reset_step_flags(&self) {
        unsafe { reset_step_flags_raw(self.base_ptr(), &self.layout) };
    }

    #[inline]
    pub fn arm_step_abort_guard(&self) -> HybridMailboxStepGuard {
        let base = self.base_ptr();
        unsafe {
            HybridMailboxStepGuard {
                cpu_done_base: base.add(self.layout.off_cpu_done) as *const AtomicU32,
                step_abort_ptr: base.add(self.layout.off_step_abort) as *const AtomicU32,
                num_layers: self.layout.num_layers,
                cur_layer: 0,
                armed: true,
            }
        }
    }

    #[inline]
    pub fn abort_remaining_layers(&self, from_layer: usize) {
        let base = self.base_ptr();
        unsafe {
            abort_remaining_layers_raw(
                base.add(self.layout.off_cpu_done) as *const AtomicU32,
                base.add(self.layout.off_step_abort) as *const AtomicU32,
                self.layout.num_layers,
                from_layer,
            );
        }
    }

    #[inline]
    pub fn layer_status(&self, layer: usize) -> u32 {
        unsafe { layer_status_raw(self.base_ptr(), &self.layout, layer) }
    }

    #[inline]
    pub fn step_aborted(&self) -> bool {
        unsafe { step_aborted_raw(self.base_ptr(), &self.layout) }
    }

    #[inline]
    pub fn check_step_errors(&self) -> Result<(), BackendError> {
        unsafe { check_step_errors_raw(self.base_ptr(), &self.layout) }
    }

    #[inline]
    pub fn wait_gpu_ready(&self, layer: usize, timeout_ms: u64) -> Result<(), BackendError> {
        unsafe { wait_gpu_ready_raw(self.base_ptr(), &self.layout, layer, timeout_ms) }
    }

    #[inline]
    pub fn signal_cpu_done(&self, layer: usize, n_cold: u32) {
        debug_assert!(layer < self.layout.num_layers);
        unsafe {
            let base = self.base_ptr();
            let cnt = &*(base.add(self.layout.off_cold_count + layer * 4) as *const AtomicU32);
            cnt.store(n_cold, Ordering::Relaxed);
            let done = &*(base.add(self.layout.off_cpu_done + layer * 4) as *const AtomicU32);
            done.store(HYBRID_CPU_DONE, Ordering::Release);
        }
    }

    /// Mirrors `sm120_hybrid_signal_cpu_v2` on host memory: if `step_abort != 0`, publishes
    /// `HYBRID_GPU_ABORTED` without touching payload; otherwise publishes `HYBRID_GPU_READY`.
    #[inline]
    pub fn gpu_signal_layer_v2(&self, layer: usize) -> u32 {
        debug_assert!(layer < self.layout.num_layers);
        unsafe {
            let base = self.base_ptr();
            let sa = &*(base.add(self.layout.off_step_abort) as *const AtomicU32);
            let ready = &*(base.add(self.layout.off_gpu_ready + layer * 4) as *const AtomicU32);
            let val = if sa.load(Ordering::Acquire) != 0 {
                HYBRID_GPU_ABORTED
            } else {
                HYBRID_GPU_READY
            };
            ready.store(val, Ordering::Release);
            val
        }
    }

    /// Mirrors one CTA of `sm120_hybrid_wait_scatter_cold_v2` on host memory.
    /// Returns `Ok(n_cold)` on clean `HYBRID_CPU_DONE`, or `Err(fault_mask)` on timeout/abort.
    pub fn gpu_wait_layer_v2_cta(
        &self,
        layer: usize,
        timeout: std::time::Duration,
    ) -> Result<u32, u32> {
        debug_assert!(layer < self.layout.num_layers);
        unsafe {
            let base = self.base_ptr();
            let done = &*(base.add(self.layout.off_cpu_done + layer * 4) as *const AtomicU32);
            let cnt = &*(base.add(self.layout.off_cold_count + layer * 4) as *const AtomicU32);
            let to = &*(base.add(self.layout.off_gpu_timeout + layer * 4) as *const AtomicU32);
            let ab = &*(base.add(self.layout.off_gpu_abort + layer * 4) as *const AtomicU32);
            let sa = &*(base.add(self.layout.off_step_abort) as *const AtomicU32);
            let t0 = std::time::Instant::now();
            let mut polls = 0u32;
            loop {
                let v = done.load(Ordering::Acquire);
                if v == HYBRID_CPU_DONE {
                    return Ok(cnt.load(Ordering::Acquire));
                }
                if v != HYBRID_CPU_PENDING {
                    ab.store(1, Ordering::Release);
                    sa.store(1, Ordering::Release);
                    return Err(HYBRID_LAYER_ERR_CPU_ABORT);
                }
                if (polls & 63) == 0 && sa.load(Ordering::Acquire) != 0 {
                    ab.store(1, Ordering::Release);
                    sa.store(1, Ordering::Release);
                    return Err(HYBRID_LAYER_ERR_CPU_ABORT);
                }
                if t0.elapsed() >= timeout {
                    to.store(1, Ordering::Release);
                    sa.store(1, Ordering::Release);
                    return Err(HYBRID_LAYER_ERR_GPU_TIMEOUT);
                }
                polls = polls.wrapping_add(1);
                std::thread::yield_now();
            }
        }
    }

    #[inline]
    pub fn cpu_done_raw(&self, layer: usize) -> u32 {
        debug_assert!(layer < self.layout.num_layers);
        unsafe {
            let done = &*(self.base_ptr().add(self.layout.off_cpu_done + layer * 4) as *const AtomicU32);
            done.load(Ordering::Acquire)
        }
    }

    #[inline]
    pub fn write_cold_out_u32(&self, slot: usize, val: u32) {
        debug_assert!(slot < self.layout.max_m * self.layout.top_k * self.layout.h);
        unsafe {
            let p = self.base_ptr().add(self.layout.off_cold_out) as *const AtomicU32;
            (*p.add(slot)).store(val, Ordering::Release);
        }
    }

    #[inline]
    pub fn read_cold_out_u32(&self, slot: usize) -> u32 {
        debug_assert!(slot < self.layout.max_m * self.layout.top_k * self.layout.h);
        unsafe {
            let p = self.base_ptr().add(self.layout.off_cold_out) as *const AtomicU32;
            (*p.add(slot)).load(Ordering::Acquire)
        }
    }
}

/// One cold expert scheduled for parallel CPU execution (up to 8 routed tokens per chunk).
#[derive(Clone, Copy)]
pub struct CpuColdExpertJob {
    pub blob_ptr: usize, // *const u8 as usize
    pub scale2: [f32; 3],
    pub r_cnt: usize,
    pub tok_ids: [usize; 8],
    pub weights: [f32; 8],
    /// Index into `cold_out_buf` (`[total_cold_pairs, H]`) for each routed item `0..r_cnt`.
    pub out_slots: [usize; 8],
    /// Index into `act_buf` (`[total_cold_pairs, I]`) for each routed item `0..r_cnt`.
    pub act_slots: [usize; 8],
}

/// Shared execution descriptor passed to worker threads during a single MoE phase.
#[derive(Clone, Copy)]
struct PhaseCtx {
    phase: u8, // 0 = GU+SwiGLU, 1 = Down
    jobs_ptr: usize,
    n_jobs: usize,
    rows_per_chunk: usize,
    chunks_per_job: usize,
    total_chunks: usize,
    h_dim: usize,
    i_dim: usize,
    off_gw: usize,
    off_gs: usize,
    off_uw: usize,
    off_us: usize,
    off_dw: usize,
    off_ds: usize,
    x_even_ptr: usize,
    x_odd_ptr: usize,
    act_even_ptr: usize,
    act_odd_ptr: usize,
    // cycle3-r78 Exact-i32 group-16 pointers (used for phase 3/4/5)
    x_scales_ptr: usize,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    x_bias_ptr: usize,
    a_scales_ptr: usize,
    a_bias_ptr: usize,
    out_ptr: usize,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    use_avx2: bool,
}

impl Default for PhaseCtx {
    fn default() -> Self {
        Self {
            phase: 0,
            jobs_ptr: 0,
            n_jobs: 0,
            rows_per_chunk: 64,
            chunks_per_job: 0,
            total_chunks: 0,
            h_dim: 2048,
            i_dim: 512,
            off_gw: 0,
            off_gs: 0,
            off_uw: 0,
            off_us: 0,
            off_dw: 0,
            off_ds: 0,
            x_even_ptr: 0,
            x_odd_ptr: 0,
            act_even_ptr: 0,
            act_odd_ptr: 0,
            x_scales_ptr: 0,
            x_bias_ptr: 0,
            a_scales_ptr: 0,
            a_bias_ptr: 0,
            out_ptr: 0,
            use_avx2: false,
        }
    }
}

const PHASE_RING_SIZE: usize = 16;

struct PhaseSlot {
    slot_epoch: AtomicU64,
    next_chunk: AtomicUsize,
    chunks_done: AtomicUsize,
    in_slot: AtomicUsize,
    ctx: std::cell::UnsafeCell<PhaseCtx>,
}

impl PhaseSlot {
    fn new() -> Self {
        Self {
            slot_epoch: AtomicU64::new(0),
            next_chunk: AtomicUsize::new(0),
            chunks_done: AtomicUsize::new(0),
            in_slot: AtomicUsize::new(0),
            ctx: std::cell::UnsafeCell::new(PhaseCtx::default()),
        }
    }
}

struct PoolShared {
    epoch: AtomicU64,
    sleeping_workers: AtomicUsize,
    shutdown: AtomicBool,
    n_workers: usize,
    slots: [PhaseSlot; PHASE_RING_SIZE],
    wake_mu: Mutex<u64>,
    wake_cv: Condvar,
    e4m3_lut: [f32; 256],
    e4m3_half_lut: [f32; 256],
}

unsafe impl Sync for PoolShared {}
unsafe impl Send for PoolShared {}

#[cfg(windows)]
fn detect_fast_core_affinity_mask() -> Option<(usize, usize)> {
    // Query Win32 GetLogicalProcessorInformationEx(RelationProcessorCore = 0) to detect
    // hybrid P-core / E-core / LP-E-core efficiency classes and build an affinity mask
    // excluding low-power LP-E cores so spinning AVX2 workers never hit 15 ms LP-E stalls.
    extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship: u32,
            buffer: *mut u8,
            returned_length: *mut u32,
        ) -> i32;
    }
    const RELATION_PROCESSOR_CORE: u32 = 0;
    let mut len: u32 = 0;
    unsafe {
        let _ = GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len);
    }
    if len == 0 || len > 1024 * 1024 {
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    let ok = unsafe {
        GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf.as_mut_ptr(), &mut len)
    };
    if ok == 0 {
        return None;
    }
    let mut cores: Vec<(u8, usize)> = Vec::new();
    let mut off = 0usize;
    let total = len as usize;
    while off + 8 <= total {
        let rel = u32::from_ne_bytes(buf[off..off + 4].try_into().ok()?);
        let sz = u32::from_ne_bytes(buf[off + 4..off + 8].try_into().ok()?) as usize;
        if sz < 8 || off + sz > total {
            break;
        }
        // SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX:
        // offset 0: Relationship (u32), 4: Size (u32), 8: Flags (u8), 9: EfficiencyClass (u8),
        // 10..30: Reserved[20], 30: GroupCount (u16), 32: GROUP_AFFINITY { Mask: usize, Group: u16, Reserved[3] }
        if rel == RELATION_PROCESSOR_CORE && sz >= 32 + std::mem::size_of::<usize>() + 2 {
            let eff = buf[off + 9];
            let g_cnt = u16::from_ne_bytes([buf[off + 30], buf[off + 31]]) as usize;
            if g_cnt >= 1 {
                let mask_off = off + 32;
                let mask = usize::from_ne_bytes(
                    buf[mask_off..mask_off + std::mem::size_of::<usize>()]
                        .try_into()
                        .ok()?,
                );
                let grp = u16::from_ne_bytes([
                    buf[mask_off + std::mem::size_of::<usize>()],
                    buf[mask_off + std::mem::size_of::<usize>() + 1],
                ]);
                if grp == 0 && mask != 0 {
                    cores.push((eff, mask));
                }
            }
        }
        off += sz;
    }
    if cores.is_empty() {
        return None;
    }
    let mut classes: Vec<u8> = cores.iter().map(|&(e, _)| e).collect();
    classes.sort_unstable();
    classes.dedup();
    let min_eff = classes[0];
    // On 3-tier hybrid CPUs (e.g., Arrow Lake 6P + 8E + 2LP-E), exclude the lowest LP-E class.
    // On 2-tier CPUs, keep all P+E cores if total logical CPUs <= 16.
    let mut fast_mask = 0usize;
    let mut fast_cpus = 0usize;
    for &(eff, mask) in &cores {
        if classes.len() >= 3 && eff == min_eff {
            continue;
        }
        fast_mask |= mask;
        fast_cpus += mask.count_ones() as usize;
    }
    if fast_mask != 0 && fast_cpus >= 4 {
        Some((fast_mask, fast_cpus))
    } else {
        None
    }
}

#[cfg(windows)]
fn pin_thread_fast_cores(affinity_mask: usize) {
    extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn SetThreadAffinityMask(hthread: *mut std::ffi::c_void, mask: usize) -> usize;
        fn SetThreadPriority(hthread: *mut std::ffi::c_void, npriority: i32) -> i32;
    }
    unsafe {
        let th = GetCurrentThread();
        if affinity_mask != 0 {
            let _ = SetThreadAffinityMask(th, affinity_mask);
        }
        // THREAD_PRIORITY_ABOVE_NORMAL (1): prevents Windows EcoQoS / background preemption spikes
        // during active cold-MoE decode steps without starving OS/WDDM critical threads.
        let _ = SetThreadPriority(th, 1);
    }
}

#[cfg(not(windows))]
fn detect_fast_core_affinity_mask() -> Option<(usize, usize)> {
    None
}

#[cfg(not(windows))]
fn pin_thread_fast_cores(_affinity_mask: usize) {}

/// Persistent lock-free work-stealing CPU worker pool with wait-free `chunks_done` completion
/// (preempted/sleeping workers never block phase completion!).
pub struct CpuMoePool {
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
    use_avx2: bool,
    #[allow(dead_code)]
    fast_mask: usize,
    // Reusable scratch buffers (zero per-layer allocations!)
    x_even: Vec<f32>,
    x_odd: Vec<f32>,
    act_even: Vec<f32>,
    act_odd: Vec<f32>,
    // cycle3-r78 Exact-i32 group-16 scratch buffers
    xq_even: Vec<i8>,
    xq_odd: Vec<i8>,
    x_scales: Vec<f32>,
    x_bias: Vec<i32>,
    aq_even: Vec<i8>,
    aq_odd: Vec<i8>,
    a_scales: Vec<f32>,
    a_bias: Vec<i32>,
}

impl CpuMoePool {
    pub fn new(max_m: usize, h_dim: usize, i_dim: usize) -> Self {
        let env_t: Option<usize> = std::env::var("COCOON_CPU_MOE_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&v| v > 0);
        let fast_topo = detect_fast_core_affinity_mask();
        let fast_mask = fast_topo.map(|(m, _)| m).unwrap_or(0);
        let n_total = env_t.unwrap_or_else(|| {
            let nc = cocoon_format::num_cpus();
            if cfg!(windows) {
                // cycle3-r100: With spin=250 barrier already active (r92), measured DFlash2 M=8 A/B
                // on Core Ultra 9 285H (14 fast P+E cores) proves 12T beats 10T and 8T across
                // code (+13.4%), structured (+7.4%), and prose (+2.7%) while leaving 4 cores for WDDM.
                if let Some((_, fast_cpus)) = fast_topo {
                    if fast_cpus >= 14 {
                        // w2-r40 (Lean 4 Wave2BlackwellR40.lean): Live Core Ultra 9 285H (14 fast P+E + 2 LP-E)
                        // sweep proved 8T is the U-shaped optimum (code 4.46 ms vs 14T 8.09 ms, 12T 5.93 ms,
                        // 10T 4.67 ms, 6T 4.96 ms): leaves 6 fast P+E + 2 LP-E cores free for WDDM/OS scheduling.
                        8
                    } else if fast_cpus >= 12 {
                        ((fast_cpus * 3) / 4).clamp(8, 12)
                    } else {
                        ((fast_cpus * 3) / 5).clamp(6, 10)
                    }
                } else {
                    ((nc * 1) / 2).clamp(4, 10)
                }
            } else if nc >= 12 {
                ((nc * 5) / 8).clamp(4, 12)
            } else {
                nc.saturating_sub(1).clamp(2, 8)
            }
        });
        let n_workers = n_total.saturating_sub(1); // calling thread also participates!
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        let mut e4m3_lut = build_e4m3_lut();
        let mut e4m3_half_lut = e4m3_lut;
        for v in &mut e4m3_half_lut {
            *v *= 0.5f32;
        }
        if use_avx2 {
            // AVX2 nibble LUT stores 2*E2M1 integers [-12..+12]. Folding *0.5f32 into the
            // E4M3 scale LUT (every nonzero E4M3 >= 2^-9, so 0.5*scale >= 2^-10 is always
            // normal) eliminates pre-halving x/act and removes the subnormal rounding edge
            // case near FLT_MIN, giving 0-ULP bit-identity with GPU on all finite floats.
            e4m3_lut = e4m3_half_lut;
        }
        let shared = Arc::new(PoolShared {
            epoch: AtomicU64::new(0),
            sleeping_workers: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            n_workers,
            slots: std::array::from_fn(|_| PhaseSlot::new()),
            wake_mu: Mutex::new(0),
            wake_cv: Condvar::new(),
            e4m3_lut,
            e4m3_half_lut,
        });

        let mut handles = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let sh = Arc::clone(&shared);
            handles.push(
                std::thread::Builder::new()
                    .name("cocoon-cpu-moe".into())
                    .spawn(move || {
                        pin_thread_fast_cores(fast_mask);
                        worker_loop(sh);
                    })
                    .expect("spawn cocoon-cpu-moe worker"),
            );
        }

        let max_pairs = max_m.max(8) * 8;
        Self {
            shared,
            handles,
            use_avx2,
            fast_mask,
            x_even: vec![0.0f32; max_m.max(8) * (h_dim / 2)],
            x_odd: vec![0.0f32; max_m.max(8) * (h_dim / 2)],
            act_even: vec![0.0f32; max_pairs * (i_dim / 2)],
            act_odd: vec![0.0f32; max_pairs * (i_dim / 2)],
            xq_even: vec![0i8; max_m.max(8) * (h_dim / 2)],
            xq_odd: vec![0i8; max_m.max(8) * (h_dim / 2)],
            x_scales: vec![0.0f32; max_m.max(8) * (h_dim / 16)],
            x_bias: vec![0i32; max_m.max(8) * (h_dim / 16)],
            aq_even: vec![0i8; max_pairs * (i_dim / 2)],
            aq_odd: vec![0i8; max_pairs * (i_dim / 2)],
            a_scales: vec![0.0f32; max_pairs * (i_dim / 16)],
            a_bias: vec![0i32; max_pairs * (i_dim / 16)],
        }
    }

    pub fn num_threads(&self) -> usize {
        self.shared.n_workers + 1
    }

    pub fn has_avx2_fma(&self) -> bool {
        self.use_avx2
    }

    /// Execute all cold NVFP4 experts in `jobs` (`GU+SwiGLU` -> `Down * weight`), writing
    /// each routed pair's `[H]` output into `out_buf[job.out_slots[r] * H ..]`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_cold_experts(
        &mut self,
        x_in: &[f32],
        m: usize,
        h_dim: usize,
        i_dim: usize,
        off_gw: usize,
        off_gs: usize,
        off_uw: usize,
        off_us: usize,
        off_dw: usize,
        off_ds: usize,
        jobs: &[CpuColdExpertJob],
        total_cold_pairs: usize,
        out_buf: &mut [f32],
    ) {
        if cocoon_nv::CocoonNvBackend::hybrid_i32_moe_enabled() {
            self.run_cold_experts_i32(
                x_in, m, h_dim, i_dim, off_gw, off_gs, off_uw, off_us, off_dw, off_ds,
                jobs, total_cold_pairs, out_buf,
            );
            return;
        }
        if jobs.is_empty() || total_cold_pairs == 0 {
            return;
        }
        #[cfg(windows)]
        if self.fast_mask != 0 {
            thread_local! {
                static CALLER_PINNED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
            }
            CALLER_PINNED.with(|c| {
                if !c.get() {
                    pin_thread_fast_cores(self.fast_mask);
                    c.set(true);
                }
            });
        }
        let need_x_half = m * (h_dim / 2);
        if self.x_even.len() < need_x_half {
            self.x_even.resize(need_x_half, 0.0);
            self.x_odd.resize(need_x_half, 0.0);
        }
        let need_act_half = total_cold_pairs * (i_dim / 2);
        if self.act_even.len() < need_act_half {
            self.act_even.resize(need_act_half, 0.0);
            self.act_odd.resize(need_act_half, 0.0);
        }
        deinterleave_even_odd(
            &x_in[..m * h_dim],
            &mut self.x_even[..need_x_half],
            &mut self.x_odd[..need_x_half],
            false,
        );

        // cycle3-r69: Single-phase per-expert L1D-resident fused Gate+Up+SwiGLU -> Down dispatch
        // when `jobs.len() >= num_threads` and `i_dim <= 512` (typical on 8 GB Laptop DFlash2
        // M=4..8 verify with 20..50 cold experts across 12 threads!). Eliminates 1 global barrier
        // per layer (80 -> 40/step), cuts atomic fetch_add 16x, keeps `act_even`/`act_odd` 100% in
        // L1D stack (2..16 KiB), and calls the exact same AVX2/scalar kernels -> 0-ULP identical!
        let allow_fused = {
            static NO_FUSED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            !*NO_FUSED.get_or_init(|| std::env::var("COCOON_CPU_MOE_NO_FUSED").ok().as_deref() == Some("1"))
        };
        // cycle3-r71: Gate single-phase L1D-fused dispatch to `jobs.len() >= 4 * num_threads`
        // (eliminates thread tail imbalance on 10..47 cold experts during 8 GB laptop M=4..8
        // verify; live laptop profile showed -9.9 ms/step = 1.37x faster with 0-ULP identity!).
        let fused_min_jobs = {
            static FUSED_MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *FUSED_MIN.get_or_init(|| {
                std::env::var("COCOON_CPU_MOE_FUSED_MIN_JOBS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| self.num_threads().saturating_mul(4))
            })
        };
        if allow_fused && i_dim <= 512 && jobs.len() >= fused_min_jobs {
            let ctx_fused = PhaseCtx {
                phase: 2,
                jobs_ptr: jobs.as_ptr() as usize,
                n_jobs: jobs.len(),
                rows_per_chunk: i_dim,
                chunks_per_job: 1,
                total_chunks: jobs.len(),
                h_dim,
                i_dim,
                off_gw,
                off_gs,
                off_uw,
                off_us,
                off_dw,
                off_ds,
                x_even_ptr: self.x_even.as_ptr() as usize,
                x_odd_ptr: self.x_odd.as_ptr() as usize,
                act_even_ptr: self.act_even.as_mut_ptr() as usize,
                act_odd_ptr: self.act_odd.as_mut_ptr() as usize,
                x_scales_ptr: 0,
                x_bias_ptr: 0,
                a_scales_ptr: 0,
                a_bias_ptr: 0,
                out_ptr: out_buf.as_mut_ptr() as usize,
                use_avx2: self.use_avx2,
            };
            self.dispatch_phase(ctx_fused);
            return;
        }

        // Phase 0: Gate + Up + Canonical SwiGLU (fine chunks -> low tail latency even if a thread is preempted)
        let rows_gu = if jobs.len() >= 12 { 32usize } else { 16usize };
        let chunks_gu = i_dim.div_ceil(rows_gu);
        let ctx0 = PhaseCtx {
            phase: 0,
            jobs_ptr: jobs.as_ptr() as usize,
            n_jobs: jobs.len(),
            rows_per_chunk: rows_gu,
            chunks_per_job: chunks_gu,
            total_chunks: jobs.len() * chunks_gu,
            h_dim,
            i_dim,
            off_gw,
            off_gs,
            off_uw,
            off_us,
            off_dw,
            off_ds,
            x_even_ptr: self.x_even.as_ptr() as usize,
            x_odd_ptr: self.x_odd.as_ptr() as usize,
            act_even_ptr: self.act_even.as_mut_ptr() as usize,
            act_odd_ptr: self.act_odd.as_mut_ptr() as usize,
            x_scales_ptr: 0,
            x_bias_ptr: 0,
            a_scales_ptr: 0,
            a_bias_ptr: 0,
            out_ptr: out_buf.as_mut_ptr() as usize,
            use_avx2: self.use_avx2,
        };
        self.dispatch_phase(ctx0);

        // Phase 0 writes `act_even`/`act_odd` directly (pre-halved when AVX2), eliminating the
        // single-threaded deinterleave barrier between Gate+Up and Down!

        // Phase 1: Down projection * scale2 * routing_weight
        let rows_dn = if jobs.len() >= 12 { 128usize } else { 64usize };
        let chunks_dn = h_dim.div_ceil(rows_dn);
        let ctx1 = PhaseCtx {
            phase: 1,
            rows_per_chunk: rows_dn,
            chunks_per_job: chunks_dn,
            total_chunks: jobs.len() * chunks_dn,
            ..ctx0
        };
        self.dispatch_phase(ctx1);
    }

    /// Execute cold NVFP4 experts using Exact-`i32` group-16 AVX2 `vpmaddubsw+vpmaddwd`
    /// (`0-ULP` bit-identical to GPU `ptx_sm120_fast18.rs` `dp4a.s32.s32` MoE!).
    #[allow(clippy::too_many_arguments)]
    pub fn run_cold_experts_i32(
        &mut self,
        x_in: &[f32],
        m: usize,
        h_dim: usize,
        i_dim: usize,
        off_gw: usize,
        off_gs: usize,
        off_uw: usize,
        off_us: usize,
        off_dw: usize,
        off_ds: usize,
        jobs: &[CpuColdExpertJob],
        total_cold_pairs: usize,
        out_buf: &mut [f32],
    ) {
        if jobs.is_empty() || total_cold_pairs == 0 {
            return;
        }
        #[cfg(windows)]
        if self.fast_mask != 0 {
            thread_local! {
                static CALLER_PINNED_I32: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
            }
            CALLER_PINNED_I32.with(|c| {
                if !c.get() {
                    pin_thread_fast_cores(self.fast_mask);
                    c.set(true);
                }
            });
        }
        let need_x_half = m * (h_dim / 2);
        let need_x_g = m * (h_dim / 16);
        if self.xq_even.len() < need_x_half {
            self.xq_even.resize(need_x_half, 0);
            self.xq_odd.resize(need_x_half, 0);
        }
        if self.x_scales.len() < need_x_g {
            self.x_scales.resize(need_x_g, 0.0);
            self.x_bias.resize(need_x_g, 0);
        }
        let need_a_half = total_cold_pairs * (i_dim / 2);
        let need_a_g = total_cold_pairs * (i_dim / 16);
        if self.aq_even.len() < need_a_half {
            self.aq_even.resize(need_a_half, 0);
            self.aq_odd.resize(need_a_half, 0);
        }
        if self.a_scales.len() < need_a_g {
            self.a_scales.resize(need_a_g, 0.0);
            self.a_bias.resize(need_a_g, 0);
        }
        quantize_f32_to_s8_g16_eo(
            &x_in[..m * h_dim],
            &mut self.xq_even[..need_x_half],
            &mut self.xq_odd[..need_x_half],
            &mut self.x_scales[..need_x_g],
            &mut self.x_bias[..need_x_g],
        );
        let allow_fused = {
            static NO_FUSED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            !*NO_FUSED.get_or_init(|| std::env::var("COCOON_CPU_MOE_NO_FUSED").ok().as_deref() == Some("1"))
        };
        // w2-r34 (Lean 4 Wave2Laptop8GbR34.lean Theorem 5): Match FP32 `4 * num_threads` (`48`)
        // threshold so `12..47` cold experts on M=8 verify use fine-grained two-phase work-stealing
        // (eliminates P/E-core single-expert stragglers: -4.3 ms/step, +6.6% structured_tool, 0-ULP!).
        let fused_min_jobs_i32 = {
            static FUSED_MIN_I32: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *FUSED_MIN_I32.get_or_init(|| {
                std::env::var("COCOON_CPU_MOE_FUSED_MIN_JOBS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| self.num_threads().saturating_mul(4).max(1))
            })
        };
        if allow_fused && i_dim <= 512 && jobs.len() >= fused_min_jobs_i32 {
            let ctx5 = PhaseCtx {
                phase: 5,
                jobs_ptr: jobs.as_ptr() as usize,
                n_jobs: jobs.len(),
                rows_per_chunk: i_dim,
                chunks_per_job: 1,
                total_chunks: jobs.len(),
                h_dim,
                i_dim,
                off_gw,
                off_gs,
                off_uw,
                off_us,
                off_dw,
                off_ds,
                x_even_ptr: self.xq_even.as_ptr() as usize,
                x_odd_ptr: self.xq_odd.as_ptr() as usize,
                act_even_ptr: self.aq_even.as_mut_ptr() as usize,
                act_odd_ptr: self.aq_odd.as_mut_ptr() as usize,
                x_scales_ptr: self.x_scales.as_ptr() as usize,
                x_bias_ptr: self.x_bias.as_ptr() as usize,
                a_scales_ptr: self.a_scales.as_mut_ptr() as usize,
                a_bias_ptr: self.a_bias.as_mut_ptr() as usize,
                out_ptr: out_buf.as_mut_ptr() as usize,
                use_avx2: self.use_avx2,
            };
            self.dispatch_phase(ctx5);
            return;
        }
        let rows_gu = if jobs.len() >= 12 { 32usize } else { 16usize };
        let chunks_gu = i_dim.div_ceil(rows_gu);
        let ctx3 = PhaseCtx {
            phase: 3,
            jobs_ptr: jobs.as_ptr() as usize,
            n_jobs: jobs.len(),
            rows_per_chunk: rows_gu,
            chunks_per_job: chunks_gu,
            total_chunks: jobs.len() * chunks_gu,
            h_dim,
            i_dim,
            off_gw,
            off_gs,
            off_uw,
            off_us,
            off_dw,
            off_ds,
            x_even_ptr: self.xq_even.as_ptr() as usize,
            x_odd_ptr: self.xq_odd.as_ptr() as usize,
            act_even_ptr: self.aq_even.as_mut_ptr() as usize,
            act_odd_ptr: self.aq_odd.as_mut_ptr() as usize,
            x_scales_ptr: self.x_scales.as_ptr() as usize,
            x_bias_ptr: self.x_bias.as_ptr() as usize,
            a_scales_ptr: self.a_scales.as_mut_ptr() as usize,
            a_bias_ptr: self.a_bias.as_mut_ptr() as usize,
            out_ptr: out_buf.as_mut_ptr() as usize,
            use_avx2: self.use_avx2,
        };
        self.dispatch_phase(ctx3);
        let rows_dn = if jobs.len() >= 12 { 128usize } else { 64usize };
        let chunks_dn = h_dim.div_ceil(rows_dn);
        let ctx4 = PhaseCtx {
            phase: 4,
            rows_per_chunk: rows_dn,
            chunks_per_job: chunks_dn,
            total_chunks: jobs.len() * chunks_dn,
            ..ctx3
        };
        self.dispatch_phase(ctx4);
    }

    fn dispatch_phase(&mut self, ctx: PhaseCtx) {
        if self.shared.n_workers == 0 || ctx.total_chunks <= 1 {
            for idx in 0..ctx.total_chunks {
                exec_chunk(&ctx, &self.shared.e4m3_lut, &self.shared.e4m3_half_lut, idx);
            }
            return;
        }
        let new_ep = self.shared.epoch.load(Ordering::Relaxed) + 1;
        let slot = &self.shared.slots[(new_ep as usize) & (PHASE_RING_SIZE - 1)];
        // Wait only if a stray worker from 16 phases ago is still referencing this ring slot.
        while slot.in_slot.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        unsafe {
            *slot.ctx.get() = ctx;
        }
        slot.next_chunk.store(0, Ordering::Relaxed);
        slot.chunks_done.store(0, Ordering::Relaxed);
        slot.slot_epoch.store(new_ep, Ordering::Release);
        self.shared.epoch.store(new_ep, Ordering::Release);
        // Lock-free fast path: zero mutex/syscall when workers are hot-spinning!
        if self.shared.sleeping_workers.load(Ordering::Acquire) > 0 {
            let mut w = self.shared.wake_mu.lock().unwrap();
            *w = new_ep;
            self.shared.wake_cv.notify_all();
        }
        // Calling thread participates in work stealing too
        let local_done = steal_and_exec_phase(slot, &ctx, &self.shared.e4m3_lut, &self.shared.e4m3_half_lut);
        if local_done > 0 {
            slot.chunks_done.fetch_add(local_done, Ordering::Release);
        }
        // Wait ONLY for chunks to complete — sleeping/preempted workers that claimed 0 chunks never stall us!
        // Yield periodically so a preempted worker holding a chunk is never starved on Windows.
        let mut wait_spins = 0u32;
        while slot.chunks_done.load(Ordering::Acquire) < ctx.total_chunks {
            wait_spins = wait_spins.wrapping_add(1);
            if (wait_spins & 0x3FF) == 0 {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    }
}

impl Drop for CpuMoePool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        let new_ep = self.shared.epoch.fetch_add(1, Ordering::Release) + 1;
        {
            let mut w = self.shared.wake_mu.lock().unwrap();
            *w = new_ep;
            self.shared.wake_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn worker_loop(shared: Arc<PoolShared>) {
    static SPIN_US: std::sync::OnceLock<u128> = std::sync::OnceLock::new();
    let spin_limit_us = *SPIN_US.get_or_init(|| {
        std::env::var("COCOON_CPU_MOE_SPIN_US")
            .ok()
            .and_then(|v| v.parse::<u128>().ok())
            // w2-r37 (Lean 4 Wave2Laptop8GbR37.lean): avg wait_gpu = 276 us/layer (> old 250 us!).
            // 1500 us eliminates all 40 per-layer Windows Condvar kernel wakeups while idling <= 1.5 ms.
            .unwrap_or(if cfg!(windows) { 1_500 } else { 20_000 })
    });
    let mut seen_ep = 0u64;
    loop {
        // Hot spin for 20 ms during active token stream (covers 40-layer inter-layer gaps,
        // DFlash2 draft passes (~2 ms), and Windows Balanced-plan Condvar wake spikes,
        // while still dropping to 0% CPU promptly between requests). Overridable via COCOON_CPU_MOE_SPIN_US.
        let mut spins = 0u32;
        let spin_start = std::time::Instant::now();
        let mut cur_ep = shared.epoch.load(Ordering::Acquire);
        while cur_ep == seen_ep {
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            spins = spins.wrapping_add(1);
            if (spins & 0x03FF) != 0 || spin_start.elapsed().as_micros() < spin_limit_us {
                std::hint::spin_loop();
                cur_ep = shared.epoch.load(Ordering::Acquire);
            } else {
                shared.sleeping_workers.fetch_add(1, Ordering::AcqRel);
                let mut g = shared.wake_mu.lock().unwrap();
                cur_ep = shared.epoch.load(Ordering::Acquire);
                while cur_ep == seen_ep && !shared.shutdown.load(Ordering::Acquire) {
                    if *g > seen_ep {
                        cur_ep = *g;
                        break;
                    }
                    g = shared.wake_cv.wait(g).unwrap();
                    cur_ep = shared.epoch.load(Ordering::Acquire);
                }
                drop(g);
                shared.sleeping_workers.fetch_sub(1, Ordering::AcqRel);
                break;
            }
        }
        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }
        seen_ep = cur_ep;
        let slot = &shared.slots[(cur_ep as usize) & (PHASE_RING_SIZE - 1)];
        slot.in_slot.fetch_add(1, Ordering::AcqRel);
        if slot.slot_epoch.load(Ordering::Acquire) == cur_ep {
            let ctx = unsafe { *slot.ctx.get() };
            let local_done = steal_and_exec_phase(slot, &ctx, &shared.e4m3_lut, &shared.e4m3_half_lut);
            if local_done > 0 {
                slot.chunks_done.fetch_add(local_done, Ordering::Release);
            }
        }
        slot.in_slot.fetch_sub(1, Ordering::Release);
    }
}

#[inline]
fn steal_and_exec_phase(
    slot: &PhaseSlot,
    ctx: &PhaseCtx,
    e4m3_lut: &[f32; 256],
    e4m3_half_lut: &[f32; 256],
) -> usize {
    #[cfg(target_arch = "x86_64")]
    if ctx.use_avx2 {
        return unsafe { steal_and_exec_phase_avx2(slot, ctx, e4m3_lut, e4m3_half_lut) };
    }
    let mut local_done = 0usize;
    loop {
        let idx = slot.next_chunk.fetch_add(1, Ordering::Relaxed);
        if idx >= ctx.total_chunks {
            break;
        }
        exec_chunk(ctx, e4m3_lut, e4m3_half_lut, idx);
        local_done += 1;
    }
    local_done
}

/// Whole-phase AVX2+FMA3 work-stealing loop: enters `target_feature(enable = "avx2,fma")`
/// ONCE per phase (instead of per row!), eliminating ~765K Windows x64 ABI `XMM6..XMM15`
/// callee-save stack spills and `vzeroupper` transitions per decode/verify step while keeping
/// exact 0-ULP bit-identity with GPU PTX.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn steal_and_exec_phase_avx2(
    slot: &PhaseSlot,
    ctx: &PhaseCtx,
    e4m3_lut: &[f32; 256],
    e4m3_half_lut: &[f32; 256],
) -> usize {
    let mut local_done = 0usize;
    loop {
        let idx = slot.next_chunk.fetch_add(1, Ordering::Relaxed);
        if idx >= ctx.total_chunks {
            break;
        }
        exec_chunk_avx2(ctx, e4m3_lut, e4m3_half_lut, idx);
        local_done += 1;
    }
    local_done
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn exec_chunk_avx2(
    ctx: &PhaseCtx,
    e4m3_lut: &[f32; 256],
    e4m3_half_lut: &[f32; 256],
    chunk_idx: usize,
) {
    let job_idx = chunk_idx / ctx.chunks_per_job;
    let local_c = chunk_idx % ctx.chunks_per_job;
    if job_idx >= ctx.n_jobs {
        return;
    }
    let job = *(ctx.jobs_ptr as *const CpuColdExpertJob).add(job_idx);
    let blob = job.blob_ptr as *const u8;
    let r_cnt = job.r_cnt;
    if ctx.phase >= 3 {
        let h_half = ctx.h_dim >> 1;
        let h_g = ctx.h_dim >> 4;
        let i_half = ctx.i_dim >> 1;
        let i_g = ctx.i_dim >> 4;
        let wg_base = blob.add(ctx.off_gw);
        let sg_base = blob.add(ctx.off_gs);
        let wu_base = blob.add(ctx.off_uw);
        let su_base = blob.add(ctx.off_us);
        let wd_base = blob.add(ctx.off_dw);
        let sd_base = blob.add(ctx.off_ds);
        let out_base = ctx.out_ptr as *mut f32;
        if ctx.phase == 5 {
            // Single-phase L1D-resident Exact-i32 GU+SwiGLU -> quantize -> Down!
            let xe_base = ctx.x_even_ptr as *const i8;
            let xo_base = ctx.x_odd_ptr as *const i8;
            let xs_base = ctx.x_scales_ptr as *const f32;
            let xb_base = ctx.x_bias_ptr as *const i32;
            let mut xe_ptrs = [std::ptr::null::<i8>(); 8];
            let mut xo_ptrs = [std::ptr::null::<i8>(); 8];
            let mut xs_ptrs = [std::ptr::null::<f32>(); 8];
            let mut xb_ptrs = [std::ptr::null::<i32>(); 8];
            for r in 0..r_cnt {
                let t = job.tok_ids[r];
                xe_ptrs[r] = xe_base.add(t * h_half);
                xo_ptrs[r] = xo_base.add(t * h_half);
                xs_ptrs[r] = xs_base.add(t * h_g);
                xb_ptrs[r] = xb_base.add(t * h_g);
            }
            let mut aq_e = [[0i8; 256]; 8];
            let mut aq_o = [[0i8; 256]; 8];
            let mut a_sc = [[0.0f32; 32]; 8];
            let mut a_bi = [[0i32; 32]; 8];
            let mut act16 = [[0.0f32; 16]; 8];
            let mut g_out = [0.0f32; 8];
            let mut u_out = [0.0f32; 8];
            let (s2g, s2u, s2d) = (job.scale2[0], job.scale2[1], job.scale2[2]);
            let mut g_row = 0usize;
            while g_row < ctx.i_dim {
                let g_idx = g_row >> 4;
                for j in 0..16usize {
                    let row = g_row + j;
                    let w_off = row * h_half;
                    let s_off = row * h_g;
                    dot_2rows_i32_dispatch_avx2(
                        wg_base.add(w_off), sg_base.add(s_off),
                        wu_base.add(w_off), su_base.add(s_off),
                        &xe_ptrs, &xo_ptrs, &xs_ptrs, &xb_ptrs,
                        r_cnt, ctx.h_dim, e4m3_half_lut, &mut g_out, &mut u_out,
                    );
                    for r in 0..r_cnt {
                        act16[r][j] = silu_mul_canon_f32_fma(g_out[r] * s2g, u_out[r] * s2u);
                    }
                }
                for r in 0..r_cnt {
                    quantize_f32_to_s8_g16_eo_avx2(
                        act16[r].as_ptr(),
                        aq_e[r].as_mut_ptr().add(g_idx << 3),
                        aq_o[r].as_mut_ptr().add(g_idx << 3),
                        a_sc[r].as_mut_ptr().add(g_idx),
                        a_bi[r].as_mut_ptr().add(g_idx),
                        1,
                    );
                }
                g_row += 16;
            }
            let mut ae_ptrs = [std::ptr::null::<i8>(); 8];
            let mut ao_ptrs = [std::ptr::null::<i8>(); 8];
            let mut as_ptrs = [std::ptr::null::<f32>(); 8];
            let mut ab_ptrs = [std::ptr::null::<i32>(); 8];
            for r in 0..r_cnt {
                ae_ptrs[r] = aq_e[r].as_ptr();
                ao_ptrs[r] = aq_o[r].as_ptr();
                as_ptrs[r] = a_sc[r].as_ptr();
                ab_ptrs[r] = a_bi[r].as_ptr();
            }
            let mut da_out = [0.0f32; 8];
            let mut db_out = [0.0f32; 8];
            let mut out_tile = [[0.0f32; 64]; 8];
            let mut b0 = 0usize;
            while b0 < ctx.h_dim {
                let b1 = (b0 + 64).min(ctx.h_dim);
                let blen = b1 - b0;
                let mut bi = 0usize;
                while bi + 1 < blen {
                    let row = b0 + bi;
                    dot_2rows_i32_dispatch_avx2(
                        wd_base.add(row * i_half), sd_base.add(row * i_g),
                        wd_base.add((row + 1) * i_half), sd_base.add((row + 1) * i_g),
                        &ae_ptrs, &ao_ptrs, &as_ptrs, &ab_ptrs,
                        r_cnt, ctx.i_dim, e4m3_half_lut, &mut da_out, &mut db_out,
                    );
                    for r in 0..r_cnt {
                        let wt = job.weights[r];
                        out_tile[r][bi] = (da_out[r] * s2d) * wt;
                        out_tile[r][bi + 1] = (db_out[r] * s2d) * wt;
                    }
                    bi += 2;
                }
                if bi < blen {
                    let row = b0 + bi;
                    dot_1row_i32_avx2(
                        wd_base.add(row * i_half), sd_base.add(row * i_g),
                        &ae_ptrs, &ao_ptrs, &as_ptrs, &ab_ptrs,
                        r_cnt, ctx.i_dim, e4m3_half_lut, &mut da_out,
                    );
                    for r in 0..r_cnt {
                        out_tile[r][bi] = (da_out[r] * s2d) * job.weights[r];
                    }
                }
                for r in 0..r_cnt {
                    std::ptr::copy_nonoverlapping(out_tile[r].as_ptr(), out_base.add(job.out_slots[r] * ctx.h_dim + b0), blen);
                }
                b0 = b1;
            }
            return;
        }
        if ctx.phase == 3 {
            // Two-phase Exact-i32 GU+SwiGLU + inline per-16-row activation quantization
            let row0 = local_c * ctx.rows_per_chunk;
            let row1 = (row0 + ctx.rows_per_chunk).min(ctx.i_dim);
            let xe_base = ctx.x_even_ptr as *const i8;
            let xo_base = ctx.x_odd_ptr as *const i8;
            let xs_base = ctx.x_scales_ptr as *const f32;
            let xb_base = ctx.x_bias_ptr as *const i32;
            let ae_base = ctx.act_even_ptr as *mut i8;
            let ao_base = ctx.act_odd_ptr as *mut i8;
            let as_base = ctx.a_scales_ptr as *mut f32;
            let ab_base = ctx.a_bias_ptr as *mut i32;
            let mut xe_ptrs = [std::ptr::null::<i8>(); 8];
            let mut xo_ptrs = [std::ptr::null::<i8>(); 8];
            let mut xs_ptrs = [std::ptr::null::<f32>(); 8];
            let mut xb_ptrs = [std::ptr::null::<i32>(); 8];
            for r in 0..r_cnt {
                let t = job.tok_ids[r];
                xe_ptrs[r] = xe_base.add(t * h_half);
                xo_ptrs[r] = xo_base.add(t * h_half);
                xs_ptrs[r] = xs_base.add(t * h_g);
                xb_ptrs[r] = xb_base.add(t * h_g);
            }
            let (s2g, s2u) = (job.scale2[0], job.scale2[1]);
            let mut g_out = [0.0f32; 8];
            let mut u_out = [0.0f32; 8];
            let mut act16 = [[0.0f32; 16]; 8];
            let mut g_row = row0;
            while g_row < row1 {
                let g_idx = g_row >> 4;
                for j in 0..16usize {
                    let row = g_row + j;
                    let w_off = row * h_half;
                    let s_off = row * h_g;
                    dot_2rows_i32_dispatch_avx2(
                        wg_base.add(w_off), sg_base.add(s_off),
                        wu_base.add(w_off), su_base.add(s_off),
                        &xe_ptrs, &xo_ptrs, &xs_ptrs, &xb_ptrs,
                        r_cnt, ctx.h_dim, e4m3_half_lut, &mut g_out, &mut u_out,
                    );
                    for r in 0..r_cnt {
                        act16[r][j] = silu_mul_canon_f32_fma(g_out[r] * s2g, u_out[r] * s2u);
                    }
                }
                for r in 0..r_cnt {
                    let aslot = job.act_slots[r];
                    quantize_f32_to_s8_g16_eo_avx2(
                        act16[r].as_ptr(),
                        ae_base.add(aslot * i_half + (g_idx << 3)),
                        ao_base.add(aslot * i_half + (g_idx << 3)),
                        as_base.add(aslot * i_g + g_idx),
                        ab_base.add(aslot * i_g + g_idx),
                        1,
                    );
                }
                g_row += 16;
            }
            return;
        }
        // Phase 4: Two-phase Exact-i32 Down
        let row0 = local_c * ctx.rows_per_chunk;
        let row1 = (row0 + ctx.rows_per_chunk).min(ctx.h_dim);
        let ae_base = ctx.act_even_ptr as *const i8;
        let ao_base = ctx.act_odd_ptr as *const i8;
        let as_base = ctx.a_scales_ptr as *const f32;
        let ab_base = ctx.a_bias_ptr as *const i32;
        let mut ae_ptrs = [std::ptr::null::<i8>(); 8];
        let mut ao_ptrs = [std::ptr::null::<i8>(); 8];
        let mut as_ptrs = [std::ptr::null::<f32>(); 8];
        let mut ab_ptrs = [std::ptr::null::<i32>(); 8];
        for r in 0..r_cnt {
            let aslot = job.act_slots[r];
            ae_ptrs[r] = ae_base.add(aslot * i_half);
            ao_ptrs[r] = ao_base.add(aslot * i_half);
            as_ptrs[r] = as_base.add(aslot * i_g);
            ab_ptrs[r] = ab_base.add(aslot * i_g);
        }
        let s2d = job.scale2[2];
        let mut da_out = [0.0f32; 8];
        let mut db_out = [0.0f32; 8];
        let mut out_tile = [[0.0f32; 64]; 8];
        let mut b0 = row0;
        while b0 < row1 {
            let b1 = (b0 + 64).min(row1);
            let blen = b1 - b0;
            let mut bi = 0usize;
            while bi + 1 < blen {
                let row = b0 + bi;
                dot_2rows_i32_dispatch_avx2(
                    wd_base.add(row * i_half), sd_base.add(row * i_g),
                    wd_base.add((row + 1) * i_half), sd_base.add((row + 1) * i_g),
                    &ae_ptrs, &ao_ptrs, &as_ptrs, &ab_ptrs,
                    r_cnt, ctx.i_dim, e4m3_half_lut, &mut da_out, &mut db_out,
                );
                for r in 0..r_cnt {
                    let wt = job.weights[r];
                    out_tile[r][bi] = (da_out[r] * s2d) * wt;
                    out_tile[r][bi + 1] = (db_out[r] * s2d) * wt;
                }
                bi += 2;
            }
            if bi < blen {
                let row = b0 + bi;
                dot_1row_i32_avx2(
                    wd_base.add(row * i_half), sd_base.add(row * i_g),
                    &ae_ptrs, &ao_ptrs, &as_ptrs, &ab_ptrs,
                    r_cnt, ctx.i_dim, e4m3_half_lut, &mut da_out,
                );
                for r in 0..r_cnt {
                    out_tile[r][bi] = (da_out[r] * s2d) * job.weights[r];
                }
            }
            for r in 0..r_cnt {
                std::ptr::copy_nonoverlapping(out_tile[r].as_ptr(), out_base.add(job.out_slots[r] * ctx.h_dim + b0), blen);
            }
            b0 = b1;
        }
        return;
    }
    if ctx.phase == 2 {
        let h_half = ctx.h_dim >> 1;
        let h_g = ctx.h_dim >> 4;
        let i_half = ctx.i_dim >> 1;
        let i_g = ctx.i_dim >> 4;
        let xe_base = ctx.x_even_ptr as *const f32;
        let xo_base = ctx.x_odd_ptr as *const f32;
        let wg_base = blob.add(ctx.off_gw);
        let sg_base = blob.add(ctx.off_gs);
        let wu_base = blob.add(ctx.off_uw);
        let su_base = blob.add(ctx.off_us);
        let wd_base = blob.add(ctx.off_dw);
        let sd_base = blob.add(ctx.off_ds);
        let out_base = ctx.out_ptr as *mut f32;
        let s2g = job.scale2[0];
        let s2u = job.scale2[1];
        let s2d = job.scale2[2];

        if r_cnt == 1 {
            let mut ae_loc = [0.0f32; 256];
            let mut ao_loc = [0.0f32; 256];
            let xe_p = xe_base.add(job.tok_ids[0] * h_half);
            let xo_p = xo_base.add(job.tok_ids[0] * h_half);
            for row in 0..ctx.i_dim {
                let w_off = row * h_half;
                let s_off = row * h_g;
                let (g_raw, u_raw) = dot_2rows_sk4_r1_avx2(
                    wg_base.add(w_off),
                    sg_base.add(s_off),
                    wu_base.add(w_off),
                    su_base.add(s_off),
                    xe_p,
                    xo_p,
                    ctx.h_dim,
                    e4m3_lut,
                );
                let val = silu_mul_canon_f32_fma(g_raw * s2g, u_raw * s2u);
                if (row & 1) == 0 {
                    *ae_loc.get_unchecked_mut(row >> 1) = val;
                } else {
                    *ao_loc.get_unchecked_mut(row >> 1) = val;
                }
            }
            let out_dst = out_base.add(job.out_slots[0] * ctx.h_dim);
            let wt = job.weights[0];
            let ae_p = ae_loc.as_ptr();
            let ao_p = ao_loc.as_ptr();
            let mut row = 0usize;
            while row + 1 < ctx.h_dim {
                let (da, db) = dot_2rows_sk1_r1_avx2(
                    wd_base.add(row * i_half),
                    sd_base.add(row * i_g),
                    wd_base.add((row + 1) * i_half),
                    sd_base.add((row + 1) * i_g),
                    ae_p,
                    ao_p,
                    ctx.i_dim,
                    e4m3_lut,
                );
                *out_dst.add(row) = (da * s2d) * wt;
                *out_dst.add(row + 1) = (db * s2d) * wt;
                row += 2;
            }
            if row < ctx.h_dim {
                let mut d_out = [0.0f32; 8];
                let mut ae_ptrs = [std::ptr::null::<f32>(); 8];
                let mut ao_ptrs = [std::ptr::null::<f32>(); 8];
                ae_ptrs[0] = ae_p;
                ao_ptrs[0] = ao_p;
                dot_row_sk_rn_avx2(
                    wd_base.add(row * i_half),
                    sd_base.add(row * i_g),
                    &ae_ptrs,
                    &ao_ptrs,
                    1,
                    ctx.i_dim,
                    1,
                    e4m3_lut,
                    &mut d_out,
                );
                *out_dst.add(row) = (d_out[0] * s2d) * wt;
            }
            return;
        }

        let mut ae_loc = [[0.0f32; 256]; 8];
        let mut ao_loc = [[0.0f32; 256]; 8];
        let mut xe_ptrs = [std::ptr::null::<f32>(); 8];
        let mut xo_ptrs = [std::ptr::null::<f32>(); 8];
        for r in 0..r_cnt {
            let off = job.tok_ids[r] * h_half;
            xe_ptrs[r] = xe_base.add(off);
            xo_ptrs[r] = xo_base.add(off);
        }
        let mut g_out = [0.0f32; 8];
        let mut u_out = [0.0f32; 8];
        for row in 0..ctx.i_dim {
            let w_off = row * h_half;
            let s_off = row * h_g;
            let half_row = row >> 1;
            let is_even = (row & 1) == 0;
            dot_2rows_sk_rn_avx2(wg_base.add(w_off), sg_base.add(s_off), wu_base.add(w_off), su_base.add(s_off), &xe_ptrs, &xo_ptrs, r_cnt, ctx.h_dim, 4, e4m3_lut, &mut g_out, &mut u_out);
            for r in 0..r_cnt {
                let val = silu_mul_canon_f32_fma(g_out[r] * s2g, u_out[r] * s2u);
                if is_even {
                    *ae_loc.get_unchecked_mut(r).get_unchecked_mut(half_row) = val;
                } else {
                    *ao_loc.get_unchecked_mut(r).get_unchecked_mut(half_row) = val;
                }
            }
        }
        let mut ae_ptrs = [std::ptr::null::<f32>(); 8];
        let mut ao_ptrs = [std::ptr::null::<f32>(); 8];
        for r in 0..r_cnt {
            ae_ptrs[r] = ae_loc[r].as_ptr();
            ao_ptrs[r] = ao_loc[r].as_ptr();
        }
        let mut da_out = [0.0f32; 8];
        let mut db_out = [0.0f32; 8];
        let mut out_tile = [[0.0f32; 64]; 8];
        let mut b0 = 0usize;
        while b0 < ctx.h_dim {
            let b1 = (b0 + 64).min(ctx.h_dim);
            let blen = b1 - b0;
            let mut bi = 0usize;
            while bi + 1 < blen {
                let row = b0 + bi;
                dot_2rows_sk_rn_avx2(
                    wd_base.add(row * i_half), sd_base.add(row * i_g),
                    wd_base.add((row + 1) * i_half), sd_base.add((row + 1) * i_g),
                    &ae_ptrs, &ao_ptrs, r_cnt, ctx.i_dim, 1, e4m3_lut, &mut da_out, &mut db_out,
                );
                for r in 0..r_cnt {
                    let wt = job.weights[r];
                    out_tile[r][bi] = (da_out[r] * s2d) * wt;
                    out_tile[r][bi + 1] = (db_out[r] * s2d) * wt;
                }
                bi += 2;
            }
            if bi < blen {
                let row = b0 + bi;
                dot_row_sk_rn_avx2(wd_base.add(row * i_half), sd_base.add(row * i_g), &ae_ptrs, &ao_ptrs, r_cnt, ctx.i_dim, 1, e4m3_lut, &mut da_out);
                for r in 0..r_cnt {
                    out_tile[r][bi] = (da_out[r] * s2d) * job.weights[r];
                }
            }
            for r in 0..r_cnt {
                std::ptr::copy_nonoverlapping(out_tile[r].as_ptr(), out_base.add(job.out_slots[r] * ctx.h_dim + b0), blen);
            }
            b0 = b1;
        }
        return;
    }
    if ctx.phase == 0 {
        let row0 = local_c * ctx.rows_per_chunk;
        let row1 = (row0 + ctx.rows_per_chunk).min(ctx.i_dim);
        let h_half = ctx.h_dim >> 1;
        let h_g = ctx.h_dim >> 4;
        let xe_base = ctx.x_even_ptr as *const f32;
        let xo_base = ctx.x_odd_ptr as *const f32;
        let wg_base = blob.add(ctx.off_gw);
        let sg_base = blob.add(ctx.off_gs);
        let wu_base = blob.add(ctx.off_uw);
        let su_base = blob.add(ctx.off_us);
        let ae_base = ctx.act_even_ptr as *mut f32;
        let ao_base = ctx.act_odd_ptr as *mut f32;
        let i_half = ctx.i_dim >> 1;
        let s2g = job.scale2[0];
        let s2u = job.scale2[1];
        if r_cnt == 1 {
            let xe_p = xe_base.add(job.tok_ids[0] * h_half);
            let xo_p = xo_base.add(job.tok_ids[0] * h_half);
            let ae_dst = ae_base.add(job.act_slots[0] * i_half);
            let ao_dst = ao_base.add(job.act_slots[0] * i_half);
            for row in row0..row1 {
                if row + 2 < row1 {
                    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                    let pf_w = (row + 2) * h_half;
                    let pf_s = (row + 2) * h_g;
                    let mut off = 0usize;
                    while off < h_half {
                        _mm_prefetch::<_MM_HINT_T0>(wg_base.add(pf_w + off) as *const i8);
                        _mm_prefetch::<_MM_HINT_T0>(wu_base.add(pf_w + off) as *const i8);
                        off += 128;
                    }
                    _mm_prefetch::<_MM_HINT_T0>(sg_base.add(pf_s) as *const i8);
                    _mm_prefetch::<_MM_HINT_T0>(su_base.add(pf_s) as *const i8);
                }
                let w_off = row * h_half;
                let s_off = row * h_g;
                let (g_raw, u_raw) = dot_2rows_sk4_r1_avx2(
                    wg_base.add(w_off),
                    sg_base.add(s_off),
                    wu_base.add(w_off),
                    su_base.add(s_off),
                    xe_p,
                    xo_p,
                    ctx.h_dim,
                    e4m3_lut,
                );
                let val = silu_mul_canon_f32_fma(g_raw * s2g, u_raw * s2u);
                if (row & 1) == 0 {
                    *ae_dst.add(row >> 1) = val;
                } else {
                    *ao_dst.add(row >> 1) = val;
                }
            }
            return;
        }
        let mut xe_ptrs = [std::ptr::null::<f32>(); 8];
        let mut xo_ptrs = [std::ptr::null::<f32>(); 8];
        for r in 0..r_cnt {
            let off = job.tok_ids[r] * h_half;
            xe_ptrs[r] = xe_base.add(off);
            xo_ptrs[r] = xo_base.add(off);
        }
        let mut g_out = [0.0f32; 8];
        let mut u_out = [0.0f32; 8];
        for row in row0..row1 {
            if row + 2 < row1 {
                use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                let pf_w = (row + 2) * h_half;
                let pf_s = (row + 2) * h_g;
                let mut off = 0usize;
                while off < h_half {
                    _mm_prefetch::<_MM_HINT_T0>(wg_base.add(pf_w + off) as *const i8);
                    _mm_prefetch::<_MM_HINT_T0>(wu_base.add(pf_w + off) as *const i8);
                    off += 128;
                }
                _mm_prefetch::<_MM_HINT_T0>(sg_base.add(pf_s) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(su_base.add(pf_s) as *const i8);
            }
            let w_off = row * h_half;
            let s_off = row * h_g;
            dot_2rows_sk_rn_avx2(wg_base.add(w_off), sg_base.add(s_off), wu_base.add(w_off), su_base.add(s_off), &xe_ptrs, &xo_ptrs, r_cnt, ctx.h_dim, 4, e4m3_lut, &mut g_out, &mut u_out);
            let half_row = row >> 1;
            let is_even = (row & 1) == 0;
            for r in 0..r_cnt {
                let val = silu_mul_canon_f32_fma(g_out[r] * s2g, u_out[r] * s2u);
                if is_even {
                    *ae_base.add(job.act_slots[r] * i_half + half_row) = val;
                } else {
                    *ao_base.add(job.act_slots[r] * i_half + half_row) = val;
                }
            }
        }
    } else {
        let row0 = local_c * ctx.rows_per_chunk;
        let row1 = (row0 + ctx.rows_per_chunk).min(ctx.h_dim);
        let i_half = ctx.i_dim >> 1;
        let i_g = ctx.i_dim >> 4;
        let ae_base = ctx.act_even_ptr as *const f32;
        let ao_base = ctx.act_odd_ptr as *const f32;
        let wd_base = blob.add(ctx.off_dw);
        let sd_base = blob.add(ctx.off_ds);
        let out_base = ctx.out_ptr as *mut f32;
        let s2d = job.scale2[2];
        if r_cnt == 1 {
            let ae_p = ae_base.add(job.act_slots[0] * i_half);
            let ao_p = ao_base.add(job.act_slots[0] * i_half);
            let out_dst = out_base.add(job.out_slots[0] * ctx.h_dim);
            let wt = job.weights[0];
            let mut row = row0;
            while row + 1 < row1 {
                if row + 5 < row1 {
                    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                    let pf_w0 = (row + 4) * i_half;
                    let pf_w1 = (row + 5) * i_half;
                    let mut off = 0usize;
                    while off < i_half {
                        _mm_prefetch::<_MM_HINT_T0>(wd_base.add(pf_w0 + off) as *const i8);
                        _mm_prefetch::<_MM_HINT_T0>(wd_base.add(pf_w1 + off) as *const i8);
                        off += 128;
                    }
                    _mm_prefetch::<_MM_HINT_T0>(sd_base.add((row + 4) * i_g) as *const i8);
                }
                let (da, db) = dot_2rows_sk1_r1_avx2(
                    wd_base.add(row * i_half),
                    sd_base.add(row * i_g),
                    wd_base.add((row + 1) * i_half),
                    sd_base.add((row + 1) * i_g),
                    ae_p,
                    ao_p,
                    ctx.i_dim,
                    e4m3_lut,
                );
                *out_dst.add(row) = (da * s2d) * wt;
                *out_dst.add(row + 1) = (db * s2d) * wt;
                row += 2;
            }
            if row < row1 {
                let mut d_out = [0.0f32; 8];
                let mut ae_ptrs = [std::ptr::null::<f32>(); 8];
                let mut ao_ptrs = [std::ptr::null::<f32>(); 8];
                ae_ptrs[0] = ae_p;
                ao_ptrs[0] = ao_p;
                dot_row_sk_rn_avx2(wd_base.add(row * i_half), sd_base.add(row * i_g), &ae_ptrs, &ao_ptrs, 1, ctx.i_dim, 1, e4m3_lut, &mut d_out);
                *out_dst.add(row) = (d_out[0] * s2d) * wt;
            }
            return;
        }
        let mut ae_ptrs = [std::ptr::null::<f32>(); 8];
        let mut ao_ptrs = [std::ptr::null::<f32>(); 8];
        for r in 0..r_cnt {
            let off = job.act_slots[r] * i_half;
            ae_ptrs[r] = ae_base.add(off);
            ao_ptrs[r] = ao_base.add(off);
        }
        let mut da_out = [0.0f32; 8];
        let mut db_out = [0.0f32; 8];
        let mut out_tile = [[0.0f32; 64]; 8];
        let mut b0 = row0;
        while b0 < row1 {
            let b1 = (b0 + 64).min(row1);
            let blen = b1 - b0;
            let mut bi = 0usize;
            while bi + 1 < blen {
                let row = b0 + bi;
                dot_2rows_sk_rn_avx2(
                    wd_base.add(row * i_half), sd_base.add(row * i_g),
                    wd_base.add((row + 1) * i_half), sd_base.add((row + 1) * i_g),
                    &ae_ptrs, &ao_ptrs, r_cnt, ctx.i_dim, 1, e4m3_lut, &mut da_out, &mut db_out,
                );
                for r in 0..r_cnt {
                    let wt = job.weights[r];
                    out_tile[r][bi] = (da_out[r] * s2d) * wt;
                    out_tile[r][bi + 1] = (db_out[r] * s2d) * wt;
                }
                bi += 2;
            }
            if bi < blen {
                let row = b0 + bi;
                dot_row_sk_rn_avx2(wd_base.add(row * i_half), sd_base.add(row * i_g), &ae_ptrs, &ao_ptrs, r_cnt, ctx.i_dim, 1, e4m3_lut, &mut da_out);
                for r in 0..r_cnt {
                    out_tile[r][bi] = (da_out[r] * s2d) * job.weights[r];
                }
            }
            for r in 0..r_cnt {
                std::ptr::copy_nonoverlapping(out_tile[r].as_ptr(), out_base.add(job.out_slots[r] * ctx.h_dim + b0), blen);
            }
            b0 = b1;
        }
    }
}

fn exec_chunk(ctx: &PhaseCtx, e4m3_lut: &[f32; 256], e4m3_half_lut: &[f32; 256], chunk_idx: usize) {
    #[cfg(target_arch = "x86_64")]
    if ctx.use_avx2 && ctx.phase >= 3 {
        unsafe { exec_chunk_avx2(ctx, e4m3_lut, e4m3_half_lut, chunk_idx) };
        return;
    }
    let job_idx = chunk_idx / ctx.chunks_per_job;
    let local_c = chunk_idx % ctx.chunks_per_job;
    if job_idx >= ctx.n_jobs {
        return;
    }
    let job = unsafe { *(ctx.jobs_ptr as *const CpuColdExpertJob).add(job_idx) };
    let blob = job.blob_ptr as *const u8;
    let r_cnt = job.r_cnt;
    if ctx.phase >= 3 {
        let h_half = ctx.h_dim >> 1;
        let h_g = ctx.h_dim >> 4;
        let i_half = ctx.i_dim >> 1;
        let i_g = ctx.i_dim >> 4;
        let wg_base = unsafe { blob.add(ctx.off_gw) };
        let sg_base = unsafe { blob.add(ctx.off_gs) };
        let wu_base = unsafe { blob.add(ctx.off_uw) };
        let su_base = unsafe { blob.add(ctx.off_us) };
        let wd_base = unsafe { blob.add(ctx.off_dw) };
        let sd_base = unsafe { blob.add(ctx.off_ds) };
        let out_base = ctx.out_ptr as *mut f32;
        if ctx.phase == 5 {
            let xe_base = ctx.x_even_ptr as *const i8;
            let xo_base = ctx.x_odd_ptr as *const i8;
            let xs_base = ctx.x_scales_ptr as *const f32;
            let mut xe_ptrs = [std::ptr::null::<i8>(); 8];
            let mut xo_ptrs = [std::ptr::null::<i8>(); 8];
            let mut xs_ptrs = [std::ptr::null::<f32>(); 8];
            for r in 0..r_cnt {
                let t = job.tok_ids[r];
                xe_ptrs[r] = unsafe { xe_base.add(t * h_half) };
                xo_ptrs[r] = unsafe { xo_base.add(t * h_half) };
                xs_ptrs[r] = unsafe { xs_base.add(t * h_g) };
            }
            let mut aq_e = [[0i8; 256]; 8];
            let mut aq_o = [[0i8; 256]; 8];
            let mut a_sc = [[0.0f32; 32]; 8];
            let mut a_bi = [[0i32; 32]; 8];
            let mut act16 = [[0.0f32; 16]; 8];
            let mut g_out = [0.0f32; 8];
            let mut u_out = [0.0f32; 8];
            let (s2g, s2u, s2d) = (job.scale2[0], job.scale2[1], job.scale2[2]);
            for g_idx in 0..i_g {
                for j in 0..16usize {
                    let row = (g_idx << 4) + j;
                    unsafe {
                        dot_row_i32_scalar(
                            std::slice::from_raw_parts(wg_base.add(row * h_half), h_half),
                            std::slice::from_raw_parts(sg_base.add(row * h_g), h_g),
                            &xe_ptrs, &xo_ptrs, &xs_ptrs, r_cnt, ctx.h_dim, e4m3_half_lut, &mut g_out,
                        );
                        dot_row_i32_scalar(
                            std::slice::from_raw_parts(wu_base.add(row * h_half), h_half),
                            std::slice::from_raw_parts(su_base.add(row * h_g), h_g),
                            &xe_ptrs, &xo_ptrs, &xs_ptrs, r_cnt, ctx.h_dim, e4m3_half_lut, &mut u_out,
                        );
                    }
                    for r in 0..r_cnt {
                        act16[r][j] = silu_mul_canon_f32(g_out[r] * s2g, u_out[r] * s2u);
                    }
                }
                for r in 0..r_cnt {
                    quantize_f32_to_s8_g16_eo_scalar(
                        &act16[r],
                        &mut aq_e[r][g_idx * 8..g_idx * 8 + 8],
                        &mut aq_o[r][g_idx * 8..g_idx * 8 + 8],
                        &mut a_sc[r][g_idx..g_idx + 1],
                        &mut a_bi[r][g_idx..g_idx + 1],
                    );
                }
            }
            let mut ae_ptrs = [std::ptr::null::<i8>(); 8];
            let mut ao_ptrs = [std::ptr::null::<i8>(); 8];
            let mut as_ptrs = [std::ptr::null::<f32>(); 8];
            for r in 0..r_cnt {
                ae_ptrs[r] = aq_e[r].as_ptr();
                ao_ptrs[r] = aq_o[r].as_ptr();
                as_ptrs[r] = a_sc[r].as_ptr();
            }
            let mut d_out = [0.0f32; 8];
            for row in 0..ctx.h_dim {
                unsafe {
                    dot_row_i32_scalar(
                        std::slice::from_raw_parts(wd_base.add(row * i_half), i_half),
                        std::slice::from_raw_parts(sd_base.add(row * i_g), i_g),
                        &ae_ptrs, &ao_ptrs, &as_ptrs, r_cnt, ctx.i_dim, e4m3_half_lut, &mut d_out,
                    );
                    for r in 0..r_cnt {
                        *out_base.add(job.out_slots[r] * ctx.h_dim + row) = (d_out[r] * s2d) * job.weights[r];
                    }
                }
            }
            return;
        }
        if ctx.phase == 3 {
            let row0 = local_c * ctx.rows_per_chunk;
            let row1 = (row0 + ctx.rows_per_chunk).min(ctx.i_dim);
            let xe_base = ctx.x_even_ptr as *const i8;
            let xo_base = ctx.x_odd_ptr as *const i8;
            let xs_base = ctx.x_scales_ptr as *const f32;
            let ae_base = ctx.act_even_ptr as *mut i8;
            let ao_base = ctx.act_odd_ptr as *mut i8;
            let as_base = ctx.a_scales_ptr as *mut f32;
            let ab_base = ctx.a_bias_ptr as *mut i32;
            let mut xe_ptrs = [std::ptr::null::<i8>(); 8];
            let mut xo_ptrs = [std::ptr::null::<i8>(); 8];
            let mut xs_ptrs = [std::ptr::null::<f32>(); 8];
            for r in 0..r_cnt {
                let t = job.tok_ids[r];
                xe_ptrs[r] = unsafe { xe_base.add(t * h_half) };
                xo_ptrs[r] = unsafe { xo_base.add(t * h_half) };
                xs_ptrs[r] = unsafe { xs_base.add(t * h_g) };
            }
            let (s2g, s2u) = (job.scale2[0], job.scale2[1]);
            let mut g_out = [0.0f32; 8];
            let mut u_out = [0.0f32; 8];
            let mut act16 = [[0.0f32; 16]; 8];
            let mut g_row = row0;
            while g_row < row1 {
                let g_idx = g_row >> 4;
                for j in 0..16usize {
                    let row = g_row + j;
                    unsafe {
                        dot_row_i32_scalar(
                            std::slice::from_raw_parts(wg_base.add(row * h_half), h_half),
                            std::slice::from_raw_parts(sg_base.add(row * h_g), h_g),
                            &xe_ptrs, &xo_ptrs, &xs_ptrs, r_cnt, ctx.h_dim, e4m3_half_lut, &mut g_out,
                        );
                        dot_row_i32_scalar(
                            std::slice::from_raw_parts(wu_base.add(row * h_half), h_half),
                            std::slice::from_raw_parts(su_base.add(row * h_g), h_g),
                            &xe_ptrs, &xo_ptrs, &xs_ptrs, r_cnt, ctx.h_dim, e4m3_half_lut, &mut u_out,
                        );
                    }
                    for r in 0..r_cnt {
                        act16[r][j] = silu_mul_canon_f32(g_out[r] * s2g, u_out[r] * s2u);
                    }
                }
                for r in 0..r_cnt {
                    let aslot = job.act_slots[r];
                    unsafe {
                        quantize_f32_to_s8_g16_eo_scalar(
                            &act16[r],
                            std::slice::from_raw_parts_mut(ae_base.add(aslot * i_half + g_idx * 8), 8),
                            std::slice::from_raw_parts_mut(ao_base.add(aslot * i_half + g_idx * 8), 8),
                            std::slice::from_raw_parts_mut(as_base.add(aslot * i_g + g_idx), 1),
                            std::slice::from_raw_parts_mut(ab_base.add(aslot * i_g + g_idx), 1),
                        );
                    }
                }
                g_row += 16;
            }
            return;
        }
        let row0 = local_c * ctx.rows_per_chunk;
        let row1 = (row0 + ctx.rows_per_chunk).min(ctx.h_dim);
        let ae_base = ctx.act_even_ptr as *const i8;
        let ao_base = ctx.act_odd_ptr as *const i8;
        let as_base = ctx.a_scales_ptr as *const f32;
        let mut ae_ptrs = [std::ptr::null::<i8>(); 8];
        let mut ao_ptrs = [std::ptr::null::<i8>(); 8];
        let mut as_ptrs = [std::ptr::null::<f32>(); 8];
        for r in 0..r_cnt {
            let aslot = job.act_slots[r];
            ae_ptrs[r] = unsafe { ae_base.add(aslot * i_half) };
            ao_ptrs[r] = unsafe { ao_base.add(aslot * i_half) };
            as_ptrs[r] = unsafe { as_base.add(aslot * i_g) };
        }
        let s2d = job.scale2[2];
        let mut d_out = [0.0f32; 8];
        for row in row0..row1 {
            unsafe {
                dot_row_i32_scalar(
                    std::slice::from_raw_parts(wd_base.add(row * i_half), i_half),
                    std::slice::from_raw_parts(sd_base.add(row * i_g), i_g),
                    &ae_ptrs, &ao_ptrs, &as_ptrs, r_cnt, ctx.i_dim, e4m3_half_lut, &mut d_out,
                );
                for r in 0..r_cnt {
                    *out_base.add(job.out_slots[r] * ctx.h_dim + row) = (d_out[r] * s2d) * job.weights[r];
                }
            }
        }
        return;
    }
    if ctx.phase == 2 {
        // Single-phase L1D-resident fused Gate+Up+SwiGLU -> Down for one complete expert job.
        // Uses stack `ae_loc`/`ao_loc` (up to 8 * 256 f32 = 8 KiB each) and identical dot/SiLU
        // calls as phases 0+1 -> guaranteed 0-ULP bit-identical!
        let h_half = ctx.h_dim >> 1;
        let h_g = ctx.h_dim >> 4;
        let i_half = ctx.i_dim >> 1;
        let i_g = ctx.i_dim >> 4;
        debug_assert!(i_half <= 256 && r_cnt <= 8);
        let xe_base = ctx.x_even_ptr as *const f32;
        let xo_base = ctx.x_odd_ptr as *const f32;
        let wg_base = unsafe { blob.add(ctx.off_gw) };
        let sg_base = unsafe { blob.add(ctx.off_gs) };
        let wu_base = unsafe { blob.add(ctx.off_uw) };
        let su_base = unsafe { blob.add(ctx.off_us) };
        let wd_base = unsafe { blob.add(ctx.off_dw) };
        let sd_base = unsafe { blob.add(ctx.off_ds) };
        let out_base = ctx.out_ptr as *mut f32;
        let s2g = job.scale2[0];
        let s2u = job.scale2[1];
        let s2d = job.scale2[2];

        #[cfg(target_arch = "x86_64")]
        if ctx.use_avx2 && r_cnt == 1 {
            let mut ae_loc = [0.0f32; 256];
            let mut ao_loc = [0.0f32; 256];
            let xe_p = unsafe { xe_base.add(job.tok_ids[0] * h_half) };
            let xo_p = unsafe { xo_base.add(job.tok_ids[0] * h_half) };
            for row in 0..ctx.i_dim {
                let w_off = row * h_half;
                let s_off = row * h_g;
                unsafe {
                    let (g_raw, u_raw) = dot_2rows_sk4_r1_avx2(
                        wg_base.add(w_off),
                        sg_base.add(s_off),
                        wu_base.add(w_off),
                        su_base.add(s_off),
                        xe_p,
                        xo_p,
                        ctx.h_dim,
                        e4m3_lut,
                    );
                    let val = silu_mul_canon_f32_fma(g_raw * s2g, u_raw * s2u);
                    if (row & 1) == 0 {
                        ae_loc[row >> 1] = val;
                    } else {
                        ao_loc[row >> 1] = val;
                    }
                }
            }
            let out_dst = unsafe { out_base.add(job.out_slots[0] * ctx.h_dim) };
            let wt = job.weights[0];
            let ae_p = ae_loc.as_ptr();
            let ao_p = ao_loc.as_ptr();
            let mut row = 0usize;
            while row + 1 < ctx.h_dim {
                let wa = unsafe { wd_base.add(row * i_half) };
                let sa = unsafe { sd_base.add(row * i_g) };
                let wb = unsafe { wd_base.add((row + 1) * i_half) };
                let sb = unsafe { sd_base.add((row + 1) * i_g) };
                unsafe {
                    let (da, db) = dot_2rows_sk1_r1_avx2(wa, sa, wb, sb, ae_p, ao_p, ctx.i_dim, e4m3_lut);
                    *out_dst.add(row) = (da * s2d) * wt;
                    *out_dst.add(row + 1) = (db * s2d) * wt;
                }
                row += 2;
            }
            if row < ctx.h_dim {
                let mut d_out = [0.0f32; 8];
                let mut ae_ptrs = [std::ptr::null::<f32>(); 8];
                let mut ao_ptrs = [std::ptr::null::<f32>(); 8];
                ae_ptrs[0] = ae_p;
                ao_ptrs[0] = ao_p;
                unsafe {
                    dot_row_sk_rn_avx2(
                        wd_base.add(row * i_half),
                        sd_base.add(row * i_g),
                        &ae_ptrs,
                        &ao_ptrs,
                        1,
                        ctx.i_dim,
                        1,
                        e4m3_lut,
                        &mut d_out,
                    );
                    *out_dst.add(row) = (d_out[0] * s2d) * wt;
                }
            }
            return;
        }

        let mut ae_loc = [[0.0f32; 256]; 8];
        let mut ao_loc = [[0.0f32; 256]; 8];
        let mut xe_ptrs = [std::ptr::null::<f32>(); 8];
        let mut xo_ptrs = [std::ptr::null::<f32>(); 8];
        for r in 0..r_cnt {
            let off = job.tok_ids[r] * h_half;
            xe_ptrs[r] = unsafe { xe_base.add(off) };
            xo_ptrs[r] = unsafe { xo_base.add(off) };
        }
        let mut g_out = [0.0f32; 8];
        let mut u_out = [0.0f32; 8];
        for row in 0..ctx.i_dim {
            let w_off = row * h_half;
            let s_off = row * h_g;
            let half_row = row >> 1;
            let is_even = (row & 1) == 0;
            #[cfg(target_arch = "x86_64")]
            if ctx.use_avx2 {
                unsafe {
                    dot_row_sk_rn_avx2(
                        wg_base.add(w_off),
                        sg_base.add(s_off),
                        &xe_ptrs,
                        &xo_ptrs,
                        r_cnt,
                        ctx.h_dim,
                        4,
                        e4m3_lut,
                        &mut g_out,
                    );
                    dot_row_sk_rn_avx2(
                        wu_base.add(w_off),
                        su_base.add(s_off),
                        &xe_ptrs,
                        &xo_ptrs,
                        r_cnt,
                        ctx.h_dim,
                        4,
                        e4m3_lut,
                        &mut u_out,
                    );
                    for r in 0..r_cnt {
                        let val = silu_mul_canon_f32_fma(g_out[r] * s2g, u_out[r] * s2u);
                        if is_even {
                            ae_loc[r][half_row] = val;
                        } else {
                            ao_loc[r][half_row] = val;
                        }
                    }
                }
                continue;
            }
            unsafe {
                dot_row_scalar(
                    std::slice::from_raw_parts(wg_base.add(w_off), h_half),
                    std::slice::from_raw_parts(sg_base.add(s_off), h_g),
                    &xe_ptrs,
                    &xo_ptrs,
                    r_cnt,
                    ctx.h_dim,
                    4,
                    e4m3_lut,
                    &mut g_out,
                );
                dot_row_scalar(
                    std::slice::from_raw_parts(wu_base.add(w_off), h_half),
                    std::slice::from_raw_parts(su_base.add(s_off), h_g),
                    &xe_ptrs,
                    &xo_ptrs,
                    r_cnt,
                    ctx.h_dim,
                    4,
                    e4m3_lut,
                    &mut u_out,
                );
            }
            for r in 0..r_cnt {
                let val = silu_mul_canon_f32(g_out[r] * s2g, u_out[r] * s2u);
                if is_even {
                    ae_loc[r][half_row] = val;
                } else {
                    ao_loc[r][half_row] = val;
                }
            }
        }

        let mut ae_ptrs = [std::ptr::null::<f32>(); 8];
        let mut ao_ptrs = [std::ptr::null::<f32>(); 8];
        for r in 0..r_cnt {
            ae_ptrs[r] = ae_loc[r].as_ptr();
            ao_ptrs[r] = ao_loc[r].as_ptr();
        }
        let mut d_out = [0.0f32; 8];
        let mut out_tile = [[0.0f32; 64]; 8];
        let mut b0 = 0usize;
        while b0 < ctx.h_dim {
            let b1 = (b0 + 64).min(ctx.h_dim);
            let blen = b1 - b0;
            for (bi, row) in (b0..b1).enumerate() {
                let w_off = row * i_half;
                let s_off = row * i_g;
                #[cfg(target_arch = "x86_64")]
                if ctx.use_avx2 {
                    unsafe {
                        if row + 2 < ctx.h_dim {
                            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                                wd_base.add((row + 2) * i_half) as *const i8,
                            );
                        }
                        dot_row_sk_rn_avx2(
                            wd_base.add(w_off),
                            sd_base.add(s_off),
                            &ae_ptrs,
                            &ao_ptrs,
                            r_cnt,
                            ctx.i_dim,
                            1,
                            e4m3_lut,
                            &mut d_out,
                        );
                    }
                } else {
                    unsafe {
                        dot_row_scalar(
                            std::slice::from_raw_parts(wd_base.add(w_off), i_half),
                            std::slice::from_raw_parts(sd_base.add(s_off), i_g),
                            &ae_ptrs,
                            &ao_ptrs,
                            r_cnt,
                            ctx.i_dim,
                            1,
                            e4m3_lut,
                            &mut d_out,
                        );
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                unsafe {
                    dot_row_scalar(
                        std::slice::from_raw_parts(wd_base.add(w_off), i_half),
                        std::slice::from_raw_parts(sd_base.add(s_off), i_g),
                        &ae_ptrs,
                        &ao_ptrs,
                        r_cnt,
                        ctx.i_dim,
                        1,
                        e4m3_lut,
                        &mut d_out,
                    );
                }
                for r in 0..r_cnt {
                    out_tile[r][bi] = (d_out[r] * s2d) * job.weights[r];
                }
            }
            for r in 0..r_cnt {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        out_tile[r].as_ptr(),
                        out_base.add(job.out_slots[r] * ctx.h_dim + b0),
                        blen,
                    );
                }
            }
            b0 = b1;
        }
        return;
    }
    if ctx.phase == 0 {
        let row0 = local_c * ctx.rows_per_chunk;
        let row1 = (row0 + ctx.rows_per_chunk).min(ctx.i_dim);
        let h_half = ctx.h_dim >> 1;
        let h_g = ctx.h_dim >> 4;
        let xe_base = ctx.x_even_ptr as *const f32;
        let xo_base = ctx.x_odd_ptr as *const f32;
        let wg_base = unsafe { blob.add(ctx.off_gw) };
        let sg_base = unsafe { blob.add(ctx.off_gs) };
        let wu_base = unsafe { blob.add(ctx.off_uw) };
        let su_base = unsafe { blob.add(ctx.off_us) };
        let ae_base = ctx.act_even_ptr as *mut f32;
        let ao_base = ctx.act_odd_ptr as *mut f32;
        let i_half = ctx.i_dim >> 1;
        let s2g = job.scale2[0];
        let s2u = job.scale2[1];

        #[cfg(target_arch = "x86_64")]
        if ctx.use_avx2 && r_cnt == 1 {
            let xe_p = unsafe { xe_base.add(job.tok_ids[0] * h_half) };
            let xo_p = unsafe { xo_base.add(job.tok_ids[0] * h_half) };
            let ae_dst = unsafe { ae_base.add(job.act_slots[0] * i_half) };
            let ao_dst = unsafe { ao_base.add(job.act_slots[0] * i_half) };
            for row in row0..row1 {
                let w_off = row * h_half;
                let s_off = row * h_g;
                unsafe {
                    let (g_raw, u_raw) = dot_2rows_sk4_r1_avx2(
                        wg_base.add(w_off),
                        sg_base.add(s_off),
                        wu_base.add(w_off),
                        su_base.add(s_off),
                        xe_p,
                        xo_p,
                        ctx.h_dim,
                        e4m3_lut,
                    );
                    let val = silu_mul_canon_f32_fma(g_raw * s2g, u_raw * s2u);
                    if (row & 1) == 0 {
                        *ae_dst.add(row >> 1) = val;
                    } else {
                        *ao_dst.add(row >> 1) = val;
                    }
                }
            }
            return;
        }

        let mut xe_ptrs = [std::ptr::null::<f32>(); 8];
        let mut xo_ptrs = [std::ptr::null::<f32>(); 8];
        for r in 0..r_cnt {
            let off = job.tok_ids[r] * h_half;
            xe_ptrs[r] = unsafe { xe_base.add(off) };
            xo_ptrs[r] = unsafe { xo_base.add(off) };
        }
        let mut g_out = [0.0f32; 8];
        let mut u_out = [0.0f32; 8];
        for row in row0..row1 {
            let w_off = row * h_half;
            let s_off = row * h_g;
            #[cfg(target_arch = "x86_64")]
            if ctx.use_avx2 {
                unsafe {
                    dot_row_sk_rn_avx2(
                        wg_base.add(w_off),
                        sg_base.add(s_off),
                        &xe_ptrs,
                        &xo_ptrs,
                        r_cnt,
                        ctx.h_dim,
                        4,
                        e4m3_lut,
                        &mut g_out,
                    );
                    dot_row_sk_rn_avx2(
                        wu_base.add(w_off),
                        su_base.add(s_off),
                        &xe_ptrs,
                        &xo_ptrs,
                        r_cnt,
                        ctx.h_dim,
                        4,
                        e4m3_lut,
                        &mut u_out,
                    );
                    let half_row = row >> 1;
                    let is_even = (row & 1) == 0;
                    for r in 0..r_cnt {
                        let val = silu_mul_canon_f32_fma(g_out[r] * s2g, u_out[r] * s2u);
                        if is_even {
                            *ae_base.add(job.act_slots[r] * i_half + half_row) = val;
                        } else {
                            *ao_base.add(job.act_slots[r] * i_half + half_row) = val;
                        }
                    }
                }
                continue;
            }
            unsafe {
                dot_row_scalar(
                    std::slice::from_raw_parts(wg_base.add(w_off), h_half),
                    std::slice::from_raw_parts(sg_base.add(s_off), h_g),
                    &xe_ptrs,
                    &xo_ptrs,
                    r_cnt,
                    ctx.h_dim,
                    4,
                    e4m3_lut,
                    &mut g_out,
                );
                dot_row_scalar(
                    std::slice::from_raw_parts(wu_base.add(w_off), h_half),
                    std::slice::from_raw_parts(su_base.add(s_off), h_g),
                    &xe_ptrs,
                    &xo_ptrs,
                    r_cnt,
                    ctx.h_dim,
                    4,
                    e4m3_lut,
                    &mut u_out,
                );
            }
            let half_row = row >> 1;
            let is_even = (row & 1) == 0;
            for r in 0..r_cnt {
                let val = silu_mul_canon_f32(g_out[r] * s2g, u_out[r] * s2u);
                unsafe {
                    if is_even {
                        *ae_base.add(job.act_slots[r] * i_half + half_row) = val;
                    } else {
                        *ao_base.add(job.act_slots[r] * i_half + half_row) = val;
                    }
                }
            }
        }
    } else {
        let row0 = local_c * ctx.rows_per_chunk;
        let row1 = (row0 + ctx.rows_per_chunk).min(ctx.h_dim);
        let i_half = ctx.i_dim >> 1;
        let i_g = ctx.i_dim >> 4;
        let ae_base = ctx.act_even_ptr as *const f32;
        let ao_base = ctx.act_odd_ptr as *const f32;
        let wd_base = unsafe { blob.add(ctx.off_dw) };
        let sd_base = unsafe { blob.add(ctx.off_ds) };
        let out_base = ctx.out_ptr as *mut f32;
        let s2d = job.scale2[2];

        #[cfg(target_arch = "x86_64")]
        if ctx.use_avx2 && r_cnt == 1 {
            let ae_p = unsafe { ae_base.add(job.act_slots[0] * i_half) };
            let ao_p = unsafe { ao_base.add(job.act_slots[0] * i_half) };
            let out_dst = unsafe { out_base.add(job.out_slots[0] * ctx.h_dim) };
            let wt = job.weights[0];
            let mut row = row0;
            while row + 1 < row1 {
                let wa = unsafe { wd_base.add(row * i_half) };
                let sa = unsafe { sd_base.add(row * i_g) };
                let wb = unsafe { wd_base.add((row + 1) * i_half) };
                let sb = unsafe { sd_base.add((row + 1) * i_g) };
                unsafe {
                    let (da, db) = dot_2rows_sk1_r1_avx2(wa, sa, wb, sb, ae_p, ao_p, ctx.i_dim, e4m3_lut);
                    *out_dst.add(row) = (da * s2d) * wt;
                    *out_dst.add(row + 1) = (db * s2d) * wt;
                }
                row += 2;
            }
            if row < row1 {
                let mut d_out = [0.0f32; 8];
                let mut ae_ptrs = [std::ptr::null::<f32>(); 8];
                let mut ao_ptrs = [std::ptr::null::<f32>(); 8];
                ae_ptrs[0] = ae_p;
                ao_ptrs[0] = ao_p;
                unsafe {
                    dot_row_sk_rn_avx2(
                        wd_base.add(row * i_half),
                        sd_base.add(row * i_g),
                        &ae_ptrs,
                        &ao_ptrs,
                        1,
                        ctx.i_dim,
                        1,
                        e4m3_lut,
                        &mut d_out,
                    );
                    *out_dst.add(row) = (d_out[0] * s2d) * wt;
                }
            }
            return;
        }

        let mut ae_ptrs = [std::ptr::null::<f32>(); 8];
        let mut ao_ptrs = [std::ptr::null::<f32>(); 8];
        for r in 0..r_cnt {
            let off = job.act_slots[r] * i_half;
            ae_ptrs[r] = unsafe { ae_base.add(off) };
            ao_ptrs[r] = unsafe { ao_base.add(off) };
        }
        let mut d_out = [0.0f32; 8];
        // Stage up to 64 rows in L1D stack tile, then burst-copy contiguous 256B strips per token
        // into `out_buf` (eliminates 8 KiB-strided scatter into `HybridMailbox` DEVICEMAP pinned RAM!).
        let mut out_tile = [[0.0f32; 64]; 8];
        let mut b0 = row0;
        while b0 < row1 {
            let b1 = (b0 + 64).min(row1);
            let blen = b1 - b0;
            for (bi, row) in (b0..b1).enumerate() {
                let w_off = row * i_half;
                let s_off = row * i_g;
                #[cfg(target_arch = "x86_64")]
                if ctx.use_avx2 {
                    unsafe {
                        if row + 2 < row1 {
                            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                                wd_base.add((row + 2) * i_half) as *const i8,
                            );
                        }
                        dot_row_sk_rn_avx2(
                            wd_base.add(w_off),
                            sd_base.add(s_off),
                            &ae_ptrs,
                            &ao_ptrs,
                            r_cnt,
                            ctx.i_dim,
                            1,
                            e4m3_lut,
                            &mut d_out,
                        );
                    }
                } else {
                    unsafe {
                        dot_row_scalar(
                            std::slice::from_raw_parts(wd_base.add(w_off), i_half),
                            std::slice::from_raw_parts(sd_base.add(s_off), i_g),
                            &ae_ptrs,
                            &ao_ptrs,
                            r_cnt,
                            ctx.i_dim,
                            1,
                            e4m3_lut,
                            &mut d_out,
                        );
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                unsafe {
                    dot_row_scalar(
                        std::slice::from_raw_parts(wd_base.add(w_off), i_half),
                        std::slice::from_raw_parts(sd_base.add(s_off), i_g),
                        &ae_ptrs,
                        &ao_ptrs,
                        r_cnt,
                        ctx.i_dim,
                        1,
                        e4m3_lut,
                        &mut d_out,
                    );
                }
                for r in 0..r_cnt {
                    out_tile[r][bi] = (d_out[r] * s2d) * job.weights[r];
                }
            }
            for r in 0..r_cnt {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        out_tile[r].as_ptr(),
                        out_base.add(job.out_slots[r] * ctx.h_dim + b0),
                        blen,
                    );
                }
            }
            b0 = b1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cocoon_nv::CocoonNvBackend;
    use std::time::Instant;

    #[test]
    fn test_cpu_nvfp4_moe_0ulp_vs_gpu_and_bw() {
        // 1. Always verify silu_mul_canon_f32 vs f64 reference (runs even without GPU)
        for i in -1000..=1000 {
            let g = (i as f32) * 0.025;
            let u = ((i % 17) as f32 - 8.0) * 0.37;
            let got = silu_mul_canon_f32(g, u);
            let ref64 = ((g as f64) / (1.0 + (-(g as f64)).exp())) * (u as f64);
            let err = ((got as f64) - ref64).abs();
            let tol = 2e-6 * ref64.abs().max(1.0);
            assert!(err <= tol, "silu mismatch g={g} u={u}: got={got} ref={ref64} err={err}");
        }

        // 2. GPU vs CPU AVX2+FMA3 0-ULP bit-exact verification + live DDR5 bandwidth benchmark
        let Ok(nv) = CocoonNvBackend::init(0) else {
            eprintln!("[skip] no CUDA GPU");
            return;
        };
        if nv.use_hopper_wgmma || nv.fn_sm120_nvfp4_moe_ptrtbl_bn1_v2_gu.is_none() {
            eprintln!("[skip] sm120_fast4 not loaded on this GPU");
            return;
        }
        let h = 2048usize;
        let id = 512usize;
        let off_gw = 0usize;
        let off_gs = id * (h / 2);
        let off_uw = off_gs + id * (h / 16);
        let off_us = off_uw + id * (h / 2);
        let off_dw = off_us + id * (h / 16);
        let off_ds = off_dw + h * (id / 2);
        let blob_bytes = off_ds + h * (id / 16);
        let stride = (blob_bytes + 255) & !255;
        let n_exp = 24usize;

        // Deterministic pseudo-random NVFP4 expert blobs (including 0x8 `-0.0` nibbles!)
        let mut blobs = vec![0u8; n_exp * stride];
        let mut s2_all = vec![1.0f32; 256 * 3];
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for e in 0..n_exp {
            let base = e * stride;
            for b in 0..blob_bytes {
                let v = (next_u64() & 0xFF) as u8;
                let is_scale = (b >= off_gs && b < off_uw)
                    || (b >= off_us && b < off_dw)
                    || (b >= off_ds && b < blob_bytes);
                blobs[base + b] = if is_scale { 0x20 + (v & 0x2F) } else { v };
            }
            s2_all[e * 3] = 0.03125 + ((e % 5) as f32) * 0.01;
            s2_all[e * 3 + 1] = 0.025 + ((e % 7) as f32) * 0.008;
            s2_all[e * 3 + 2] = 0.04 + ((e % 3) as f32) * 0.012;
        }
        let m = 8usize;
        let mut x_h = vec![0.0f32; m * h];
        for v in &mut x_h {
            *v = (((next_u64() & 0xFFFF) as f32) / 32768.0 - 1.0) * 1.3;
        }
        let mut eids = vec![0u32; m * 8];
        let mut wts = vec![0.0f32; m * 8];
        for t in 0..m {
            for k in 0..8 {
                eids[t * 8 + k] = ((t * 3 + k * 2) % n_exp) as u32;
                wts[t * 8 + k] = 0.05 + (k as f32) * 0.025;
            }
        }

        // Upload to GPU and run GPU canonical ptrtbl kernel for M=1 and M=8
        let stream = nv.drv.create_stream().unwrap();
        let d_slab = nv.drv.upload(&blobs).unwrap();
        let d_s2 = nv.drv.upload(&s2_all).unwrap();
        let d_x = nv.drv.upload(&x_h).unwrap();
        let d_eids = nv.drv.upload(&eids).unwrap();
        let d_wts = nv.drv.upload(&wts).unwrap();
        let d_bp = nv.drv.alloc(256 * 64 * 4).unwrap();
        let d_bw = nv.drv.alloc(256 * 64 * 4).unwrap();
        let d_bc = nv.drv.alloc(1536 * 4).unwrap();
        let d_act = nv.drv.alloc(64 * 8 * id * 4).unwrap();
        let d_tmp = nv.drv.alloc(64 * 8 * h * 4).unwrap();
        let d_y = nv.drv.alloc(64 * h * 4).unwrap();

        let mut pool = CpuMoePool::new(8, h, id);
        eprintln!(
            "[cpu-moe] threads={} avx2_fma={} blob={:.2} MiB",
            pool.num_threads(),
            pool.has_avx2_fma(),
            blob_bytes as f64 / (1024.0 * 1024.0)
        );

        for &mm in &[1usize, 8usize] {
            nv.set_exec_phase(cocoon_nv::ExecPhase::Decode);
            let ok = nv
                .launch_q4_nvfp4_moe_ptrtbl_canon_f32(
                    d_x, d_slab, 0, d_s2, d_eids, d_wts, d_bp, d_bw, d_bc, 0, d_act, d_tmp, d_y,
                    stride as u64, off_gw as u32, off_gs as u32, off_uw as u32, off_us as u32,
                    off_dw as u32, off_ds as u32, mm as u32, h as u32, id as u32, 64, stream,
                )
                .unwrap();
            assert!(ok);
            nv.drv.sync_stream(stream).unwrap();
            let mut gpu_tmp = vec![0.0f32; mm * 8 * h];
            nv.drv.download(d_tmp, &mut gpu_tmp).unwrap();

            // Build CPU jobs covering all active experts for mm tokens
            let mut by_exp: std::collections::BTreeMap<usize, Vec<(usize, usize, f32)>> =
                std::collections::BTreeMap::new();
            for t in 0..mm {
                for k in 0..8 {
                    let e = eids[t * 8 + k] as usize;
                    by_exp.entry(e).or_default().push((t, t * 8 + k, wts[t * 8 + k]));
                }
            }
            let mut jobs = Vec::new();
            let mut pair_to_slot = vec![0usize; mm * 8];
            let mut slot = 0usize;
            for (e, list) in &by_exp {
                for ch in list.chunks(8) {
                    let mut job = CpuColdExpertJob {
                        blob_ptr: unsafe { blobs.as_ptr().add(e * stride) } as usize,
                        scale2: [s2_all[e * 3], s2_all[e * 3 + 1], s2_all[e * 3 + 2]],
                        r_cnt: ch.len(),
                        tok_ids: [0; 8],
                        weights: [0.0; 8],
                        out_slots: [0; 8],
                        act_slots: [0; 8],
                    };
                    for (ri, &(tok, pair, wt)) in ch.iter().enumerate() {
                        job.tok_ids[ri] = tok;
                        job.weights[ri] = wt;
                        job.out_slots[ri] = slot;
                        job.act_slots[ri] = slot;
                        pair_to_slot[pair] = slot;
                        slot += 1;
                    }
                    jobs.push(job);
                }
            }
            let mut cpu_out = vec![0.0f32; slot * h];
            pool.run_cold_experts(
                &x_h[..mm * h], mm, h, id, off_gw, off_gs, off_uw, off_us, off_dw, off_ds,
                &jobs, slot, &mut cpu_out,
            );

            // BIT-FOR-BIT 0-ULP COMPARISON!
            let mut bit_mm = 0usize;
            let mut max_ulp = 0u32;
            for pair in 0..(mm * 8) {
                let cs = pair_to_slot[pair];
                for c in 0..h {
                    let gv = gpu_tmp[pair * h + c];
                    let cv = cpu_out[cs * h + c];
                    if gv.to_bits() != cv.to_bits() {
                        bit_mm += 1;
                        let ulp = gv.to_bits().abs_diff(cv.to_bits());
                        if ulp > max_ulp {
                            max_ulp = ulp;
                        }
                        if bit_mm <= 5 {
                            eprintln!("DIFF M={mm} pair={pair} col={c}: gpu={gv} ({:#010x}) cpu={cv} ({:#010x})", gv.to_bits(), cv.to_bits());
                        }
                    }
                }
            }
            assert_eq!(bit_mm, 0, "M={mm}: CPU AVX2 vs GPU PTX had {bit_mm} bit mismatches (max_ulp={max_ulp})");

            // Benchmark GPU VRAM vs CPU DDR5 latency
            let iters = 40;
            let t0 = Instant::now();
            for _ in 0..iters {
                nv.launch_q4_nvfp4_moe_ptrtbl_canon_f32(
                    d_x, d_slab, 0, d_s2, d_eids, d_wts, d_bp, d_bw, d_bc, 0, d_act, d_tmp, d_y,
                    stride as u64, off_gw as u32, off_gs as u32, off_uw as u32, off_us as u32,
                    off_dw as u32, off_ds as u32, mm as u32, h as u32, id as u32, 64, stream,
                )
                .unwrap();
            }
            nv.drv.sync_stream(stream).unwrap();
            let gpu_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            let t0b = Instant::now();
            for _ in 0..iters {
                nv.launch_q4_nvfp4_moe_ptrtbl(
                    d_x, d_slab, 0, d_s2, d_eids, d_wts, d_bp, d_bw, d_bc, 0, d_act, d_tmp, d_y,
                    stride as u64, off_gw as u32, off_gs as u32, off_uw as u32, off_us as u32,
                    off_dw as u32, off_ds as u32, mm as u32, h as u32, id as u32, 64, stream,
                )
                .unwrap();
            }
            nv.drv.sync_stream(stream).unwrap();
            let gpu_def_us = t0b.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            // Warmup CPU pool so all threads are spinning
            for _ in 0..5 {
                pool.run_cold_experts(
                    &x_h[..mm * h], mm, h, id, off_gw, off_gs, off_uw, off_us, off_dw, off_ds,
                    &jobs, slot, &mut cpu_out,
                );
            }
            let t1 = Instant::now();
            for _ in 0..iters {
                pool.run_cold_experts(
                    &x_h[..mm * h], mm, h, id, off_gw, off_gs, off_uw, off_us, off_dw, off_ds,
                    &jobs, slot, &mut cpu_out,
                );
            }
            let cpu_us = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            let bytes = (jobs.len() * blob_bytes) as f64;
            eprintln!(
                "[cpu-moe M={mm}] 0-ULP EXACT (0/{}) | exp={} | GPU_CANON={:.1} us ({:.1} GB/s) | GPU_DEF={:.1} us ({:.1} GB/s) | CPU_AVX2={:.1} us ({:.1} GB/s)",
                mm * 8 * h,
                jobs.len(),
                gpu_us,
                bytes / (gpu_us * 1e3),
                gpu_def_us,
                bytes / (gpu_def_us * 1e3),
                cpu_us,
                bytes / (cpu_us * 1e3),
            );
        }

        for p in [d_slab, d_s2, d_x, d_eids, d_wts, d_bp, d_bw, d_bc, d_act, d_tmp, d_y] {
            nv.drv.free(p);
        }
        nv.drv.destroy_stream(stream);
    }

    #[test]
    fn test_sm120_hybrid_mailbox_graph_roundtrip() {
        let Ok(nv) = cocoon_nv::CocoonNvBackend::init(0) else {
            return;
        };
        if nv.fn_sm120_hybrid_signal_cpu.is_none() || nv.fn_sm120_hybrid_wait_scatter_cold.is_none() {
            eprintln!("skipping mailbox test: hybrid mailbox PTX functions unavailable");
            return;
        }
        let stream = nv.drv.create_stream().unwrap();
        let n_layers = 40usize;
        let h = 2048usize;
        let top_k = 8usize;
        let mut mb = HybridMailbox::alloc(&nv.drv, n_layers, 8, h, top_k).unwrap();

        for &m in &[1usize, 8usize] {
            let x_h: Vec<f32> = (0..(m * h)).map(|i| ((i % 97) as f32) * 0.125 - 6.0).collect();
            let eids_h: Vec<u32> = (0..(m * top_k)).map(|i| (i * 7 + 3) as u32 % 256).collect();
            let wts_h: Vec<f32> = (0..(m * top_k)).map(|i| 0.05 + (i as f32) * 0.01).collect();
            let d_x = nv.drv.upload(&x_h).unwrap();
            let d_eids = nv.drv.upload(&eids_h).unwrap();
            let d_wts = nv.drv.upload(&wts_h).unwrap();
            let d_tmp = nv.drv.alloc(m * top_k * h * 4).unwrap();

            // Capture ONE single 40-layer CUDA Graph containing all 40 signal+wait_scatter pairs!
            nv.drv.sync_stream(stream).unwrap();
            nv.drv.begin_capture(stream).unwrap();
            for l in 0..n_layers {
                nv.launch_sm120_hybrid_signal_cpu(
                    d_x,
                    d_eids,
                    d_wts,
                    mb.dev_x(),
                    mb.dev_eids(),
                    mb.dev_wts(),
                    mb.dev_gpu_ready(l),
                    m as u32,
                    h as u32,
                    top_k as u32,
                    stream,
                )
                .unwrap();
                nv.launch_sm120_hybrid_wait_scatter_cold(
                    mb.dev_cpu_done(l),
                    mb.dev_cold_count(l),
                    mb.dev_cold_pairs(),
                    mb.dev_cold_out(),
                    d_tmp,
                    h as u32,
                    m as u32,
                    stream,
                )
                .unwrap();
            }
            let graph = nv.drv.end_capture(stream).unwrap();
            let exec = nv.drv.instantiate_graph(graph).unwrap();
            nv.drv.destroy_graph(graph);

            // Warmup + 10 timed 40-layer graph launches
            let n_cold = if m == 1 { 3usize } else { 24usize };
            let iters = 10usize;
            let mut total_ms = 0.0f64;
            for it in 0..(iters + 2) {
                mb.reset_step_flags();
                let t0 = Instant::now();
                nv.drv.launch_graph(exec, stream).unwrap();
                let _ = nv.drv.stream_query(stream).unwrap();
                for l in 0..n_layers {
                    mb.wait_gpu_ready(l, 1000).unwrap();
                    if it == 0 {
                        assert_eq!(mb.eids_slice(m), &eids_h[..]);
                        assert_eq!(mb.x_slice(m)[0].to_bits(), x_h[0].to_bits());
                        assert_eq!(mb.x_slice(m)[m * h - 1].to_bits(), x_h[m * h - 1].to_bits());
                    }
                    {
                        let cp = mb.cold_pairs_mut();
                        for r in 0..n_cold {
                            cp[r] = ((r * 2 + (l & 1)) % (m * top_k)) as u32;
                        }
                    }
                    if it == 0 || it == iters + 1 {
                        let out = mb.cold_out_mut(n_cold);
                        for r in 0..n_cold {
                            let tag = ((l as u32) << 16) | (r as u32);
                            out[r * h] = f32::from_bits(0x3f80_0000 ^ tag);
                            out[r * h + h - 1] = f32::from_bits(0x4000_0000 ^ tag);
                        }
                    }
                    mb.signal_cpu_done(l, n_cold as u32);
                }
                nv.drv.sync_stream(stream).unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                if it >= 2 {
                    total_ms += ms;
                }
            }

            // Verify final layer (l = 39) values landed bit-exact in VRAM d_tmp!
            let mut gpu_tmp = vec![0.0f32; m * top_k * h];
            nv.drv.download(d_tmp, &mut gpu_tmp).unwrap();
            let last_l = n_layers - 1;
            for r in 0..n_cold {
                let pair = (r * 2 + (last_l & 1)) % (m * top_k);
                let tag = ((last_l as u32) << 16) | (r as u32);
                assert_eq!(gpu_tmp[pair * h].to_bits(), 0x3f80_0000 ^ tag);
                assert_eq!(gpu_tmp[pair * h + h - 1].to_bits(), 0x4000_0000 ^ tag);
            }
            let avg_ms = total_ms / (iters as f64);
            eprintln!(
                "[hybrid-mailbox M={m} n_cold={n_cold}] 40-layer single-graph roundtrip = {:.3} ms ({:.1} us/layer) — BIT-EXACT!",
                avg_ms,
                avg_ms * 1000.0 / (n_layers as f64)
            );
            nv.drv.destroy_graph_exec(exec);
            for p in [d_x, d_eids, d_wts, d_tmp] {
                nv.drv.free(p);
            }
        }
        nv.drv.destroy_stream(stream);
    }

    /// Live GPU PTX v2 roundtrip + timeout + CPU-abort verification (`ptx_hybrid_mailbox_v2.rs`).
    /// Exercises real `sm120_hybrid_signal_cpu_v2` + `sm120_hybrid_wait_scatter_cold_v2` inside a
    /// captured CUDA Graph (skipping cleanly when no CUDA device is available).
    #[test]
    fn test_sm120_hybrid_mailbox_v2_gpu_roundtrip_and_timeout() {
        let Ok(nv) = cocoon_nv::CocoonNvBackend::init(0) else {
            return;
        };
        if nv.fn_sm120_hybrid_signal_cpu_v2.is_none()
            || nv.fn_sm120_hybrid_wait_scatter_cold_v2.is_none()
        {
            eprintln!("skipping mailbox v2 GPU test: v2 PTX functions unavailable");
            return;
        }
        let stream = nv.drv.create_stream().unwrap();
        let n_layers = 4usize;
        let h = 256usize;
        let top_k = 8usize;
        let m = 1usize;
        let mut mb = HybridMailbox::alloc(&nv.drv, n_layers, m, h, top_k).unwrap();
        let x_h = vec![1.0f32; m * h];
        let eids_h: Vec<u32> = (0..top_k as u32).collect();
        let wts_h = vec![0.125f32; top_k];
        let d_x = nv.drv.upload(&x_h).unwrap();
        let d_eids = nv.drv.upload(&eids_h).unwrap();
        let d_wts = nv.drv.upload(&wts_h).unwrap();
        let d_tmp = nv.drv.alloc(m * top_k * h * 4).unwrap();

        // Capture a short-timeout graph (max_polls = 2000 ~ 1 ms) to verify persistent timeout reporting.
        nv.drv.sync_stream(stream).unwrap();
        nv.drv.begin_capture(stream).unwrap();
        for l in 0..n_layers {
            nv.launch_sm120_hybrid_signal_cpu_v2(
                d_x,
                d_eids,
                d_wts,
                mb.dev_x(),
                mb.dev_eids(),
                mb.dev_wts(),
                mb.dev_gpu_ready(l),
                mb.dev_step_abort(),
                m as u32,
                h as u32,
                top_k as u32,
                stream,
            )
            .unwrap();
            nv.launch_sm120_hybrid_wait_scatter_cold_v2(
                mb.dev_cpu_done(l),
                mb.dev_cold_count(l),
                mb.dev_cold_pairs(),
                mb.dev_cold_out(),
                d_tmp,
                mb.dev_gpu_timeout(l),
                mb.dev_gpu_abort(l),
                mb.dev_step_abort(),
                h as u32,
                2_000,
                stream,
            )
            .unwrap();
        }
        let graph = nv.drv.end_capture(stream).unwrap();
        let exec = nv.drv.instantiate_graph(graph).unwrap();
        nv.drv.destroy_graph(graph);

        // 1. Clean path: zero faults
        mb.reset_step_flags();
        nv.drv.launch_graph(exec, stream).unwrap();
        let _ = nv.drv.stream_query(stream).unwrap();
        for l in 0..n_layers {
            mb.wait_gpu_ready(l, 2000).unwrap();
            mb.cold_pairs_mut()[0] = 0;
            mb.cold_out_mut(1)[0] = f32::from_bits(0x3f80_0000 ^ (l as u32));
            mb.signal_cpu_done(l, 1);
        }
        nv.drv.sync_stream(stream).unwrap();
        mb.check_step_errors().unwrap();

        // 2. Timeout path: intentionally delay layer 1 -> layer 1 records persistent GPU timeout,
        //    layers 2..4 short-circuit via step_abort, and check_step_errors() returns Err!
        mb.reset_step_flags();
        nv.drv.launch_graph(exec, stream).unwrap();
        let _ = nv.drv.stream_query(stream).unwrap();
        mb.wait_gpu_ready(0, 2000).unwrap();
        mb.signal_cpu_done(0, 0);
        mb.wait_gpu_ready(1, 2000).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        nv.drv.sync_stream(stream).unwrap();
        assert_ne!(mb.layer_status(1) & HYBRID_LAYER_ERR_GPU_TIMEOUT, 0);
        assert!(mb.step_aborted());
        assert!(mb.check_step_errors().is_err());

        nv.drv.destroy_graph_exec(exec);
        for p in [d_x, d_eids, d_wts, d_tmp] {
            nv.drv.free(p);
        }
        nv.drv.destroy_stream(stream);
    }

    /// Controller Note 3 #3 regression test for the two laptop prompts (`heplus_HumanEval_131`
    /// and `heplus_HumanEval_42` in `invariance_logits_100_t0_c3.jsonl`) that diverged in
    /// `cycle3-r47` when a cold Host-RAM expert hit E4M3 subnormal scale bytes (`0x01..=0x07`,
    /// `0x81..=0x87`) and multiplied by `0.5f32` separately instead of folding `* 0.5f32` into
    /// `e4m3_lut` (causing a 1-ULP difference vs `sm120_fast4` GPU PTX).
    #[test]
    fn test_cpu_nvfp4_e4m3_subnormal_lut_regression_humaneval_131_42() {
        let lut_raw = build_e4m3_lut();
        let mut lut_half = [0.0f32; 256];
        for i in 0..256 {
            lut_half[i] = lut_raw[i] * 0.5f32;
        }
        // Verify exact bit-identity of all 14 E4M3 subnormals (0x01..=0x07, 0x81..=0x87)
        for &code in &[
            0x01u8, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
            0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
        ] {
            let mag = (code & 0x07) as f32 * 2.0f32.powi(-9);
            let want = if (code & 0x80) != 0 { -mag } else { mag } * 0.5f32;
            assert_eq!(
                lut_half[code as usize].to_bits(),
                want.to_bits(),
                "E4M3 subnormal code {code:#04x} half-LUT mismatch"
            );
        }

        // Build an expert blob populated heavily with E4M3 subnormals + `-0.0` (0x8) nibbles
        // and assert 0-ULP identity between CPU AVX2+FMA3, CPU scalar, and GPU `sm120_fast4`!
        let (h, id) = (2048usize, 512usize);
        let off_gw = 0usize;
        let off_gs = id * (h / 2);
        let off_uw = off_gs + id * (h / 16);
        let off_us = off_uw + id * (h / 2);
        let off_dw = off_us + id * (h / 16);
        let off_ds = off_dw + h * (id / 2);
        let blob_bytes = off_ds + h * (id / 16);
        let stride = (blob_bytes + 255) & !255;
        let sub_codes: [u8; 16] = [
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
            0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x38,
        ];
        let mut blob = vec![0u8; stride];
        let mut rng = 0x1310_0042_CAFE_BABEu64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for b in 0..blob_bytes {
            let v = (next_u64() & 0xFF) as u8;
            let is_scale = (b >= off_gs && b < off_uw)
                || (b >= off_us && b < off_dw)
                || (b >= off_ds && b < blob_bytes);
            blob[b] = if is_scale { sub_codes[(v & 0x0F) as usize] } else { v };
        }
        let mut x_h = vec![0.0f32; h];
        for v in &mut x_h {
            *v = (((next_u64() & 0xFFFF) as f32) / 32768.0 - 1.0) * 1.75;
        }
        let s2 = [0.0625f32, 0.0475f32, 0.03125f32];
        let wt = 0.25f32;

        // 1. CPU AVX2/pool vs exact CPU scalar tree reference (runs on every CPU host)
        let mut pool = CpuMoePool::new(2, h, id);
        let job = CpuColdExpertJob {
            blob_ptr: blob.as_ptr() as usize,
            scale2: s2,
            r_cnt: 1,
            tok_ids: [0; 8],
            weights: [wt, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            out_slots: [0; 8],
            act_slots: [0; 8],
        };
        let mut cpu_pool_out = vec![0.0f32; h];
        pool.run_cold_experts(
            &x_h, 1, h, id, off_gw, off_gs, off_uw, off_us, off_dw, off_ds,
            &[job], 1, &mut cpu_pool_out,
        );

        let mut scalar_out = vec![0.0f32; h];
        if CocoonNvBackend::hybrid_i32_moe_enabled() {
            let mut lut_half = lut_raw;
            for v in &mut lut_half {
                *v *= 0.5f32;
            }
            let (mut xe, mut xo, mut xs, mut xb) = (vec![0i8; h / 2], vec![0i8; h / 2], vec![0.0f32; h / 16], vec![0i32; h / 16]);
            quantize_f32_to_s8_g16_eo(&x_h, &mut xe, &mut xo, &mut xs, &mut xb);
            let (xe_ptrs, xo_ptrs, xs_ptrs) = ([xe.as_ptr(); 8], [xo.as_ptr(); 8], [xs.as_ptr(); 8]);
            let mut act = vec![0.0f32; id];
            for row in 0..id {
                let (mut g_out, mut u_out) = ([0.0f32; 8], [0.0f32; 8]);
                dot_row_i32_scalar(
                    &blob[off_gw + row * (h / 2)..off_gw + (row + 1) * (h / 2)],
                    &blob[off_gs + row * (h / 16)..off_gs + (row + 1) * (h / 16)],
                    &xe_ptrs, &xo_ptrs, &xs_ptrs, 1, h, &lut_half, &mut g_out,
                );
                dot_row_i32_scalar(
                    &blob[off_uw + row * (h / 2)..off_uw + (row + 1) * (h / 2)],
                    &blob[off_us + row * (h / 16)..off_us + (row + 1) * (h / 16)],
                    &xe_ptrs, &xo_ptrs, &xs_ptrs, 1, h, &lut_half, &mut u_out,
                );
                act[row] = silu_mul_canon_f32(g_out[0] * s2[0], u_out[0] * s2[1]);
            }
            let (mut ae, mut ao, mut a_s, mut ab) = (vec![0i8; id / 2], vec![0i8; id / 2], vec![0.0f32; id / 16], vec![0i32; id / 16]);
            quantize_f32_to_s8_g16_eo(&act, &mut ae, &mut ao, &mut a_s, &mut ab);
            let (ae_ptrs, ao_ptrs, as_ptrs) = ([ae.as_ptr(); 8], [ao.as_ptr(); 8], [a_s.as_ptr(); 8]);
            for row in 0..h {
                let mut d_out = [0.0f32; 8];
                dot_row_i32_scalar(
                    &blob[off_dw + row * (id / 2)..off_dw + (row + 1) * (id / 2)],
                    &blob[off_ds + row * (id / 16)..off_ds + (row + 1) * (id / 16)],
                    &ae_ptrs, &ao_ptrs, &as_ptrs, 1, id, &lut_half, &mut d_out,
                );
                scalar_out[row] = (d_out[0] * s2[2]) * wt;
            }
        } else {
            let mut xe = vec![0.0f32; h / 2];
            let mut xo = vec![0.0f32; h / 2];
            for i in 0..(h / 2) {
                xe[i] = x_h[2 * i];
                xo[i] = x_h[2 * i + 1];
            }
            let xe_ptrs = [xe.as_ptr(); 8];
            let xo_ptrs = [xo.as_ptr(); 8];
            let mut act = vec![0.0f32; id];
            for row in 0..id {
                let mut g_out = [0.0f32; 8];
                let mut u_out = [0.0f32; 8];
                dot_row_scalar(
                    &blob[off_gw + row * (h / 2)..off_gw + (row + 1) * (h / 2)],
                    &blob[off_gs + row * (h / 16)..off_gs + (row + 1) * (h / 16)],
                    &xe_ptrs, &xo_ptrs, 1, h, 4, &lut_raw, &mut g_out,
                );
                dot_row_scalar(
                    &blob[off_uw + row * (h / 2)..off_uw + (row + 1) * (h / 2)],
                    &blob[off_us + row * (h / 16)..off_us + (row + 1) * (h / 16)],
                    &xe_ptrs, &xo_ptrs, 1, h, 4, &lut_raw, &mut u_out,
                );
                act[row] = silu_mul_canon_f32(g_out[0] * s2[0], u_out[0] * s2[1]);
            }
            let mut ae = vec![0.0f32; id / 2];
            let mut ao = vec![0.0f32; id / 2];
            for i in 0..(id / 2) {
                ae[i] = act[2 * i];
                ao[i] = act[2 * i + 1];
            }
            let ae_ptrs = [ae.as_ptr(); 8];
            let ao_ptrs = [ao.as_ptr(); 8];
            for row in 0..h {
                let mut d_out = [0.0f32; 8];
                dot_row_scalar(
                    &blob[off_dw + row * (id / 2)..off_dw + (row + 1) * (id / 2)],
                    &blob[off_ds + row * (id / 16)..off_ds + (row + 1) * (id / 16)],
                    &ae_ptrs, &ao_ptrs, 1, id, 1, &lut_raw, &mut d_out,
                );
                scalar_out[row] = (d_out[0] * s2[2]) * wt;
            }
        }
        for c in 0..h {
            assert_eq!(
                cpu_pool_out[c].to_bits(),
                scalar_out[c].to_bits(),
                "subnormal CPU AVX2 vs scalar mismatch at col={c}"
            );
        }

        // 2. If GPU with sm120_fast4 is present, verify exact 0-ULP GPU == CPU on subnormals!
        let Ok(nv) = CocoonNvBackend::init(0) else { return };
        if nv.use_hopper_wgmma || nv.fn_sm120_nvfp4_moe_ptrtbl_bn1_v2_gu.is_none() {
            return;
        }
        let stream = nv.drv.create_stream().unwrap();
        let mut s2_all = vec![1.0f32; 256 * 3];
        s2_all[0] = s2[0];
        s2_all[1] = s2[1];
        s2_all[2] = s2[2];
        let eids = [0u32; 8];
        let wts = [wt, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let d_slab = nv.drv.upload(&blob).unwrap();
        let d_s2 = nv.drv.upload(&s2_all).unwrap();
        let d_x = nv.drv.upload(&x_h).unwrap();
        let d_eids = nv.drv.upload(&eids).unwrap();
        let d_wts = nv.drv.upload(&wts).unwrap();
        let d_bp = nv.drv.alloc(256 * 64 * 4).unwrap();
        let d_bw = nv.drv.alloc(256 * 64 * 4).unwrap();
        let d_bc = nv.drv.alloc(1536 * 4).unwrap();
        let d_act = nv.drv.alloc(64 * 8 * id * 4).unwrap();
        let d_tmp = nv.drv.alloc(64 * 8 * h * 4).unwrap();
        let d_y = nv.drv.alloc(64 * h * 4).unwrap();
        nv.set_exec_phase(cocoon_nv::ExecPhase::Decode);
        assert!(nv
            .launch_q4_nvfp4_moe_ptrtbl_canon_f32(
                d_x, d_slab, 0, d_s2, d_eids, d_wts, d_bp, d_bw, d_bc, 0, d_act, d_tmp, d_y,
                stride as u64, off_gw as u32, off_gs as u32, off_uw as u32, off_us as u32,
                off_dw as u32, off_ds as u32, 1, h as u32, id as u32, 64, stream,
            )
            .unwrap());
        nv.drv.sync_stream(stream).unwrap();
        let mut gpu_tmp = vec![0.0f32; 8 * h];
        nv.drv.download(d_tmp, &mut gpu_tmp).unwrap();
        for c in 0..h {
            assert_eq!(
                gpu_tmp[c].to_bits(),
                cpu_pool_out[c].to_bits(),
                "HumanEval_131/42 subnormal GPU vs CPU 0-ULP mismatch at col={c}"
            );
        }
        for p in [d_slab, d_s2, d_x, d_eids, d_wts, d_bp, d_bw, d_bc, d_act, d_tmp, d_y] {
            nv.drv.free(p);
        }
        nv.drv.destroy_stream(stream);
    }

    #[test]
    fn test_cpu_nvfp4_moe_single_phase_fused_0ulp() {
        let h = 2048usize;
        let id = 512usize;
        let off_gw = 0usize;
        let off_gs = id * (h / 2);
        let off_uw = off_gs + id * (h / 16);
        let off_us = off_uw + id * (h / 2);
        let off_dw = off_us + id * (h / 16);
        let off_ds = off_dw + h * (id / 2);
        let stride = off_ds + h * (id / 16);
        let mut blob = vec![0u8; stride];
        let mut rng: u64 = 0x51a7_9921_c001_beef;
        for b in &mut blob {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (rng >> 56) as u8;
        }
        for s in &mut blob[off_gs..off_uw] {
            *s = (*s & 0x77).max(0x01);
        }
        for s in &mut blob[off_us..off_dw] {
            *s = (*s & 0x77).max(0x01);
        }
        for s in &mut blob[off_ds..stride] {
            *s = (*s & 0x77).max(0x01);
        }
        let m = 8usize;
        let mut x_h = vec![0.0f32; m * h];
        for (i, v) in x_h.iter_mut().enumerate() {
            *v = (((i as i32 * 37) % 101) as f32 - 50.0) * 0.017;
        }
        let mut pool = CpuMoePool::new(m, h, id);
        let n_jobs = pool.num_threads().max(16);
        let mut jobs = Vec::with_capacity(n_jobs);
        let mut slot = 0usize;
        for ji in 0..n_jobs {
            let r_cnt = (ji % 4) + 1;
            let mut job = CpuColdExpertJob {
                blob_ptr: blob.as_ptr() as usize,
                scale2: [0.0021, 0.0019, 0.0023],
                r_cnt,
                tok_ids: [0; 8],
                weights: [0.0; 8],
                out_slots: [0; 8],
                act_slots: [0; 8],
            };
            for r in 0..r_cnt {
                job.tok_ids[r] = (ji + r) % m;
                job.weights[r] = 0.1 + 0.07 * (r as f32);
                job.out_slots[r] = slot;
                job.act_slots[r] = slot;
                slot += 1;
            }
            jobs.push(job);
        }
        let total_pairs = slot;
        let mut out_fused = vec![0.0f32; total_pairs * h];
        let mut out_two_phase = vec![0.0f32; total_pairs * h];

        // 1. Single-phase fused (jobs.len() >= num_threads)
        pool.run_cold_experts(
            &x_h, m, h, id, off_gw, off_gs, off_uw, off_us, off_dw, off_ds,
            &jobs, total_pairs, &mut out_fused,
        );

        // 2. Two-phase reference (run 1 job at a time so jobs.len() < num_threads)
        for job in &jobs {
            let mut sub_job = *job;
            let mut sub_out = vec![0.0f32; job.r_cnt * h];
            for r in 0..job.r_cnt {
                sub_job.out_slots[r] = r;
                sub_job.act_slots[r] = r;
            }
            pool.run_cold_experts(
                &x_h, m, h, id, off_gw, off_gs, off_uw, off_us, off_dw, off_ds,
                std::slice::from_ref(&sub_job), job.r_cnt, &mut sub_out,
            );
            for r in 0..job.r_cnt {
                let dst = job.out_slots[r] * h;
                out_two_phase[dst..dst + h].copy_from_slice(&sub_out[r * h..(r + 1) * h]);
            }
        }
        for i in 0..out_fused.len() {
            assert_eq!(
                out_fused[i].to_bits(),
                out_two_phase[i].to_bits(),
                "single-phase fused CPU MoE vs two-phase mismatch at idx={i}"
            );
        }
    }

    #[test]
    fn test_cpu_nvfp4_moe_i32_0ulp_vs_gpu_dp4a_and_bw() {
        use cocoon_nv::CocoonNvBackend;
        let h = 2048usize;
        let id = 512usize;
        let off_gw = 0usize;
        let off_gs = id * (h / 2);
        let off_uw = off_gs + id * (h / 16);
        let off_us = off_uw + id * (h / 2);
        let off_dw = off_us + id * (h / 16);
        let off_ds = off_dw + h * (id / 2);
        let stride = ((off_ds + h * (id / 16)) + 255) & !255usize;

        let n_exp = 256usize;
        let mut blobs = vec![0u8; n_exp * stride];
        let mut rng: u64 = 0x7878_CAFE_1337_BEEFu64;
        for b in blobs.iter_mut() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (rng >> 56) as u8;
        }
        for e in 0..n_exp {
            let base = e * stride;
            for s in &mut blobs[base + off_gs..base + off_uw] { *s = (*s & 0x37).max(0x18); }
            for s in &mut blobs[base + off_us..base + off_dw] { *s = (*s & 0x37).max(0x18); }
            for s in &mut blobs[base + off_ds..base + off_ds + h * (id / 16)] { *s = (*s & 0x37).max(0x18); }
        }
        let mut x_h = vec![0.0f32; 8 * h];
        for (i, v) in x_h.iter_mut().enumerate() {
            *v = (((i as i32 * 41 + 7) % 199) as f32 - 99.0) * 0.013;
        }

        let mut pool = CpuMoePool::new(8, h, id);
        // 1. Verify 0-ULP CPU AVX2 i32 (fused & two-phase) == CPU scalar i32 == GPU dp4a.s32.s32 for M=1 and M=8!
        let Ok(nv) = CocoonNvBackend::init(0) else { return };
        if !nv.use_hopper_wgmma {
            let f_q16 = nv.fn_sm120_f32_to_s8_g16_canon_vec.expect("f_q16");
            let f_gu = nv.fn_sm120_nvfp4_moe_ptrtbl_i32_gu.expect("f_gu");
            let f_dn = nv.fn_sm120_nvfp4_moe_ptrtbl_i32_down.expect("f_dn");
            let stream = nv.drv.create_stream().unwrap();
            let n_gpu_exp = 64usize;
            let d_slab = nv.drv.upload(&blobs[..n_gpu_exp * stride]).unwrap();
            let mut s2_all = vec![0.0f32; 256 * 3];
            for e in 0..n_gpu_exp {
                s2_all[e * 3] = 0.21 + (e as f32) * 0.001;
                s2_all[e * 3 + 1] = 0.23 + (e as f32) * 0.001;
                s2_all[e * 3 + 2] = 0.25 + (e as f32) * 0.001;
            }
            let d_s2 = nv.drv.upload(&s2_all).unwrap();
            let max_m = 64u32;
            let d_bp = nv.drv.alloc(256 * (max_m as usize) * 4).unwrap();
            let d_bw = nv.drv.alloc(256 * (max_m as usize) * 4).unwrap();
            let d_bc = nv.drv.alloc(2048 * 4).unwrap();
            let d_act = nv.drv.alloc(8 * 8 * id * 4).unwrap();
            let d_tmp = nv.drv.alloc(8 * 8 * h * 4).unwrap();
            let d_xq = nv.drv.alloc(8 * 8 * id.max(h)).unwrap();
            let d_xs = nv.drv.alloc((8 * 8 * id.max(h) / 16) * 4).unwrap();

            for m_cur in [1usize, 8usize] {
                let mut eids = vec![0u32; m_cur * 8];
                let mut wts = vec![0.0f32; m_cur * 8];
                for t in 0..m_cur {
                    for s in 0..8 {
                        eids[t * 8 + s] = ((t * 3 + s * 7) % n_gpu_exp) as u32;
                        wts[t * 8 + s] = 0.07 + 0.02 * (s as f32);
                    }
                }
                let d_x = nv.drv.upload(&x_h[..m_cur * h]).unwrap();
                let d_eids = nv.drv.upload(&eids).unwrap();
                let d_wts = nv.drv.upload(&wts).unwrap();
                nv.drv.memset_zero_async(d_tmp, m_cur * 8 * h * 4, stream).unwrap();
                let (mut pe, mut pw, mut pbp, mut pbw, mut pbc, mut pm, mut pmm) =
                    (d_eids, d_wts, d_bp, d_bw, d_bc, m_cur as u32, max_m);
                let mut ab: [*mut std::ffi::c_void; 7] = [
                    &mut pe as *mut _ as *mut _, &mut pw as *mut _ as *mut _,
                    &mut pbp as *mut _ as *mut _, &mut pbw as *mut _ as *mut _,
                    &mut pbc as *mut _ as *mut _, &mut pm as *mut _ as *mut _,
                    &mut pmm as *mut _ as *mut _,
                ];
                let (mut px, mut pxq, mut pxs, mut ng_x) = (d_x, d_xq, d_xs, (m_cur * h / 16) as u32);
                let mut qx_a: [*mut std::ffi::c_void; 4] = [
                    &mut px as *mut _ as *mut _, &mut pxq as *mut _ as *mut _,
                    &mut pxs as *mut _ as *mut _, &mut ng_x as *mut _ as *mut _,
                ];
                let (mut psl, mut ppt, mut ps2, mut pa, mut pst) = (d_slab, 0u64, d_s2, d_act, stride as u64);
                let (mut ogw, mut ogs, mut ouw, mut ous, mut ph, mut pi) =
                    (off_gw as u32, off_gs as u32, off_uw as u32, off_us as u32, h as u32, id as u32);
                let mut gu_a: [*mut std::ffi::c_void; 16] = [
                    &mut pxq as *mut _ as *mut _, &mut pxs as *mut _ as *mut _,
                    &mut psl as *mut _ as *mut _, &mut ppt as *mut _ as *mut _,
                    &mut ps2 as *mut _ as *mut _, &mut pbp as *mut _ as *mut _,
                    &mut pbc as *mut _ as *mut _, &mut pa as *mut _ as *mut _,
                    &mut pst as *mut _ as *mut _, &mut ogw as *mut _ as *mut _,
                    &mut ogs as *mut _ as *mut _, &mut ouw as *mut _ as *mut _,
                    &mut ous as *mut _ as *mut _, &mut ph as *mut _ as *mut _,
                    &mut pi as *mut _ as *mut _, &mut pmm as *mut _ as *mut _,
                ];
                let mut ng_a = (m_cur * 8 * id / 16) as u32;
                let mut qa_a: [*mut std::ffi::c_void; 4] = [
                    &mut pa as *mut _ as *mut _, &mut pxq as *mut _ as *mut _,
                    &mut pxs as *mut _ as *mut _, &mut ng_a as *mut _ as *mut _,
                ];
                let (mut ptmp, mut odw, mut ods) = (d_tmp, off_dw as u32, off_ds as u32);
                let mut dn_a: [*mut std::ffi::c_void; 15] = [
                    &mut pxq as *mut _ as *mut _, &mut pxs as *mut _ as *mut _,
                    &mut psl as *mut _ as *mut _, &mut ppt as *mut _ as *mut _,
                    &mut ps2 as *mut _ as *mut _, &mut pbp as *mut _ as *mut _,
                    &mut pbw as *mut _ as *mut _, &mut pbc as *mut _ as *mut _,
                    &mut ptmp as *mut _ as *mut _, &mut pst as *mut _ as *mut _,
                    &mut odw as *mut _ as *mut _, &mut ods as *mut _ as *mut _,
                    &mut ph as *mut _ as *mut _, &mut pi as *mut _ as *mut _,
                    &mut pmm as *mut _ as *mut _,
                ];
                let gy = (m_cur * 8).clamp(1, 256) as u32;
                unsafe {
                    nv.drv.launch_on_stream(nv.fn_q4_moe_bucket, 1, 256, stream, &mut ab).unwrap();
                    nv.drv.launch_on_stream(f_q16, ng_x.div_ceil(32), 128, stream, &mut qx_a).unwrap();
                    nv.drv.launch_2d_on_stream(f_gu, (id as u32).div_ceil(16), gy, 256, stream, &mut gu_a).unwrap();
                    nv.drv.launch_on_stream(f_q16, ng_a.div_ceil(32), 128, stream, &mut qa_a).unwrap();
                    nv.drv.launch_2d_on_stream(f_dn, (h as u32).div_ceil(32), gy, 256, stream, &mut dn_a).unwrap();
                }
                nv.drv.sync_stream(stream).unwrap();
                let mut gpu_out = vec![0.0f32; m_cur * 8 * h];
                nv.drv.download(d_tmp, &mut gpu_out).unwrap();

                // Build matching CPU jobs grouped by expert
                let mut by_exp: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); n_gpu_exp];
                for t in 0..m_cur {
                    for s in 0..8 {
                        let pair = t * 8 + s;
                        by_exp[eids[pair] as usize].push((t, pair, wts[pair]));
                    }
                }
                let mut jobs = Vec::new();
                for (eid, list) in by_exp.iter().enumerate() {
                    for ch in list.chunks(8) {
                        let mut job = CpuColdExpertJob {
                            blob_ptr: unsafe { blobs.as_ptr().add(eid * stride) } as usize,
                            scale2: [s2_all[eid * 3], s2_all[eid * 3 + 1], s2_all[eid * 3 + 2]],
                            r_cnt: ch.len(),
                            tok_ids: [0; 8],
                            weights: [0.0; 8],
                            out_slots: [0; 8],
                            act_slots: [0; 8],
                        };
                        for (ri, &(t, pair, wt)) in ch.iter().enumerate() {
                            job.tok_ids[ri] = t;
                            job.weights[ri] = wt;
                            job.out_slots[ri] = pair;
                            job.act_slots[ri] = pair;
                        }
                        jobs.push(job);
                    }
                }
                let mut cpu_out = vec![0.0f32; m_cur * 8 * h];
                pool.run_cold_experts_i32(
                    &x_h[..m_cur * h], m_cur, h, id, off_gw, off_gs, off_uw, off_us, off_dw, off_ds,
                    &jobs, m_cur * 8, &mut cpu_out,
                );
                let mut mism = 0usize;
                for i in 0..cpu_out.len() {
                    if cpu_out[i].to_bits() != gpu_out[i].to_bits() {
                        if mism < 4 {
                            eprintln!("  M={m_cur} idx={i}: cpu_avx2={} ({:#010x}) != gpu_dp4a={} ({:#010x})",
                                cpu_out[i], cpu_out[i].to_bits(), gpu_out[i], gpu_out[i].to_bits());
                        }
                        mism += 1;
                    }
                }
                assert_eq!(mism, 0, "CPU AVX2 i32 MoE MUST be 0-ULP identical to GPU dp4a.s32.s32 at M={m_cur}!");
                nv.drv.free(d_x);
                nv.drv.free(d_eids);
                nv.drv.free(d_wts);
            }
            for p in [d_slab, d_s2, d_bp, d_bw, d_bc, d_act, d_tmp, d_xq, d_xs] { nv.drv.free(p); }
            nv.drv.destroy_stream(stream);
        }

        // 2. Out-of-L3 (256 unique experts = 452 MiB) DDR5 bandwidth benchmark: old F32 AVX2 vs new Exact-i32 AVX2!
        let expert_bytes = (3 * id * (h / 2) + 3 * id * (h / 16)) as f64;
        for (label, m_cur, r_per_job, n_jobs) in [
            ("M=1 (256 cold exp x r=1)", 1usize, 1usize, 256usize),
            ("M=8 (256 cold exp x r=2)", 8usize, 2usize, 256usize),
            ("M=8 (64 cold exp x r=4)", 8usize, 4usize, 64usize),
        ] {
            let mut jobs = Vec::with_capacity(n_jobs);
            let mut pair_cnt = 0usize;
            for ji in 0..n_jobs {
                let mut job = CpuColdExpertJob {
                    blob_ptr: unsafe { blobs.as_ptr().add((ji % n_exp) * stride) } as usize,
                    scale2: [0.21, 0.23, 0.25],
                    r_cnt: r_per_job,
                    tok_ids: [0; 8],
                    weights: [0.125; 8],
                    out_slots: [0; 8],
                    act_slots: [0; 8],
                };
                for r in 0..r_per_job {
                    job.tok_ids[r] = (ji + r) % m_cur;
                    job.out_slots[r] = pair_cnt % 64;
                    job.act_slots[r] = pair_cnt % 64;
                    pair_cnt += 1;
                }
                jobs.push(job);
            }
            let mut out = vec![0.0f32; 64 * h];
            // Warmup + measure old F32 AVX2
            pool.run_cold_experts(&x_h[..m_cur * h], m_cur, h, id, off_gw, off_gs, off_uw, off_us, off_dw, off_ds, &jobs, 64, &mut out);
            let t0 = std::time::Instant::now();
            let iters = if n_jobs == 256 { 3 } else { 10 };
            for _ in 0..iters {
                pool.run_cold_experts(&x_h[..m_cur * h], m_cur, h, id, off_gw, off_gs, off_uw, off_us, off_dw, off_ds, &jobs, 64, &mut out);
            }
            let ms_f32 = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let bw_f32 = ((n_jobs as f64) * expert_bytes) / (ms_f32 * 1e6);

            // Warmup + measure new Exact-i32 AVX2
            pool.run_cold_experts_i32(&x_h[..m_cur * h], m_cur, h, id, off_gw, off_gs, off_uw, off_us, off_dw, off_ds, &jobs, 64, &mut out);
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                pool.run_cold_experts_i32(&x_h[..m_cur * h], m_cur, h, id, off_gw, off_gs, off_uw, off_us, off_dw, off_ds, &jobs, 64, &mut out);
            }
            let ms_i32 = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let bw_i32 = ((n_jobs as f64) * expert_bytes) / (ms_i32 * 1e6);
            eprintln!(
                "[cpu_moe i32 {label} T={}] 0-ULP GPU==CPU PASS | F32={ms_f32:.2}ms ({bw_f32:.1} GB/s) -> i32={ms_i32:.2}ms ({bw_i32:.1} GB/s, {:.2}x!)",
                pool.num_threads(), ms_f32 / ms_i32
            );
        }
    }
}
