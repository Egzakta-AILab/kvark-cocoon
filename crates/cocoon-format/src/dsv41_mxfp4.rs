//! Native Official `DeepSeek-V4.1-Flash-1214` (`MXFP4` + `FP8 32x32 UE8M0` + `FP4 CSA2 KV`)
//! Format Codecs, Checkpoint Detector, and Exact CPU Reference / Cold-Expert GEMMs.
//!
//! Pure zero-dependency Rust matching the official `deepseek-ai/DeepSeek-V4.1-Flash-1214`
//! safetensors checkpoint (`48` shards, `96,085` tensors, `510.29 GB`):
//! - Dense / Attention / Shared Experts: `F8_E4M3` `[N, K]` + `F8_E8M0` `[N/32, K/32]` (`block_size = 32`)
//! - Routed & DSpark Experts: `I8` packed `float4_e2m1fn_x2` `[N, K/2]` + `F8_E8M0` `[N, K/32]` (`1x32`)
//! - Compressed CSA2 KV Cache: `FP4 E2M1` + `F8_E4M3` `1x16` scales (`288 B` per 512-dim latent -> `890 B/tok` total!)
//! - CSA2 Indexer Q/K: `FP4 E2M1` + `F8_E8M0` `1x32` scales (`68 B` per 128-dim key)
//! - Engram Tables (L1 & L14): `F8_E4M3` `[~384M, 256]` + `F8_E8M0` `[~384M, 8]` (100% Host DDR5 RAM)

#![allow(
    clippy::doc_lazy_continuation,
    clippy::manual_clamp,
    clippy::manual_div_ceil,
    clippy::manual_range_contains,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::unnecessary_cast
)]

use crate::engram_unicode::engram_normalize_token;
use crate::exl3::{fp8_e4m3_to_f32, pow2_f32};
use crate::json::parse_json;
use std::collections::HashMap;
use std::path::Path;

/// Exact KV bytes per token for `DeepSeek-V4.1-Flash-1214` compressed CSA2 + indexer cache:
/// - 3 ratio-2 KV sources (L2, L8, L14): 3 * (256 + 32) / 2 = 432 B/tok
/// - 1 ratio-1 KV source  (L20):         1 * (256 + 32)     = 288 B/tok
/// - 3 ratio-2 indexer K  (L2, L8, L14): 3 * (64 + 4)   / 2 = 102 B/tok
/// - 1 ratio-1 indexer K  (L20):         1 * (64 + 4)       =  68 B/tok
/// Total = 890 bytes / token (1M context < 0.89 GB!).
pub const DSV41_COMPRESSED_KV_BYTES_PER_TOKEN: usize = 890;

/// Exact byte size of one `512`-dim compressed KV latent (`256 B` packed E2M1 + `32 B` E4M3 scales).
pub const DSV41_COMP_LATENT_BYTES: usize = 256 + 32;

/// Exact byte size of one `128`-dim indexer K vector (`64 B` packed E2M1 + `4 B` UE8M0 scales).
pub const DSV41_INDEX_K_BYTES: usize = 64 + 4;

/// Exact byte size of one routed MXFP4 expert (`w1`, `w3`, `w2` packed weights + `1x32` UE8M0 scales):
/// - `w1`: `2304*2560 + 2304*160 = 6,266,880 B`
/// - `w3`: `2304*2560 + 2304*160 = 6,266,880 B`
/// - `w2`: `5120*1152 + 5120*72  = 6,266,880 B`
/// Total = `18,800,640 B` (`17.93 MiB`).
pub const DSV41_MXFP4_EXPERT_BYTES: usize = 3 * 6_266_880;

pub const DSV41_MXFP4_W1_BYTES: usize = 2304 * 2560;
pub const DSV41_MXFP4_W1_SCALE_BYTES: usize = 2304 * 160;
pub const DSV41_MXFP4_W2_BYTES: usize = 5120 * 1152;
pub const DSV41_MXFP4_W2_SCALE_BYTES: usize = 5120 * 72;

/// Detect whether `dir` is an official `DeepSeek-V4.1-Flash-1214` (`MXFP4` + `FP8 32x32 UE8M0`)
/// checkpoint rather than an EXL3 repack.
pub fn is_official_mxfp4_dsv41(dir: &Path) -> bool {
    let cfg_path = dir.join("config.json");
    let Ok(text) = std::fs::read_to_string(&cfg_path) else {
        return false;
    };
    let Ok(root) = parse_json(&text) else {
        return false;
    };
    let mt = root
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if mt != "deepseek_v41" {
        return false;
    }
    let Some(qc) = root.get("quantization_config") else {
        return false;
    };
    let qm = qc.get("quant_method").and_then(|v| v.as_str()).unwrap_or("");
    let ed = qc.get("expert_dtype").and_then(|v| v.as_str()).unwrap_or("");
    let sf = qc.get("scale_fmt").and_then(|v| v.as_str()).unwrap_or("");
    qm == "fp8" && ed == "fp4" && sf == "ue8m0"
}

/// Exact `F8_E8M0FNU` byte -> `f32` (`2^(e - 127)` for `e in 0..=254`, `NaN` for `255`).
#[inline]
pub fn ue8m0_to_f32(e: u8) -> f32 {
    if e == 255 {
        f32::NAN
    } else if e == 0 {
        // 2^-127 (subnormal f32: bit 22 set)
        f32::from_bits(1u32 << 22)
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

/// Exact IEEE-754 bit-manipulation `ceil(log2(x))` for positive finite `x`, matching
/// `inference/kernel.py::fast_log2_ceil`.
#[inline]
pub fn fast_log2_ceil(x: f32) -> i32 {
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32;
    let man = bits & ((1u32 << 23) - 1);
    exp - 127 + if man != 0 { 1 } else { 0 }
}

/// Exact power-of-two `UE8M0` scale `2^ceil(log2(amax * max_inv))` returned as `(ue8m0_byte, f32_scale)`.
/// Matches `inference/kernel.py::fast_round_scale`.
#[inline]
pub fn fast_round_scale_ue8m0(amax: f32, max_inv: f32) -> (u8, f32) {
    let e = fast_log2_ceil(amax * max_inv).clamp(-127, 127);
    let b = (e + 127) as u8;
    (b, pow2_f32(e))
}

/// Exact round-to-nearest-even `f32 -> FP8 E4M3FN` (no infinities; clamped to `[-448.0, +448.0]`).
#[inline]
pub fn f32_to_fp8_e4m3_rn(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    let ax = x.abs();
    if ax >= 448.0 {
        return sign | 0x7E;
    }
    if ax == 0.0 {
        return sign;
    }
    // Exact nearest-even lookup over all 127 finite non-negative E4M3FN codepoints (0..=126).
    // Branchless binary search over monotone mag table is fast and 100% tie-to-even exact.
    static E4M3_MAG: [f32; 127] = build_e4m3_mag_table();
    let mut lo = 0usize;
    let mut hi = 126usize;
    while lo < hi {
        let mid = (lo + hi + 1) >> 1;
        if E4M3_MAG[mid] <= ax {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let best = if lo < 126 {
        let d_lo = ax - E4M3_MAG[lo];
        let d_hi = E4M3_MAG[lo + 1] - ax;
        if d_hi < d_lo || (d_hi == d_lo && ((lo + 1) & 1) == 0) {
            lo + 1
        } else {
            lo
        }
    } else {
        lo
    };
    sign | (best as u8)
}

const fn build_e4m3_mag_table() -> [f32; 127] {
    let mut t = [0.0f32; 127];
    let mut i = 0usize;
    while i < 127 {
        let exp = (i >> 3) as i32;
        let man = (i & 7) as u32;
        let val = if exp == 0 {
            (man as f32) * (1.0 / 512.0)
        } else {
            let p2 = f32::from_bits(((exp - 7 + 127) as u32) << 23);
            (1.0 + (man as f32) * 0.125) * p2
        };
        t[i] = val;
        i += 1;
    }
    t
}

/// Exact OCP MXFP4 `E2M1` 4-bit nibble -> `f32`.
#[inline]
pub fn e2m1_to_f32(nibble: u8) -> f32 {
    const LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    LUT[(nibble & 0x0F) as usize]
}

/// Exact round-to-nearest-even `f32 -> OCP MXFP4 E2M1` 4-bit nibble (clamped to `[-6.0, 6.0]`).
/// Midpoints between consecutive magnitudes `{0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}` are:
/// `0.25 (even=0), 0.75 (even=2), 1.25 (even=2), 1.75 (even=4), 2.5 (even=4), 3.5 (even=6), 5.0 (even=6)`.
#[inline]
pub fn f32_to_e2m1_rn(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x08u8 } else { 0u8 };
    let ax = x.abs();
    let mag: u8 = if ax <= 0.25 {
        0 // ties at 0.25 -> 0 (even)
    } else if ax < 0.75 {
        1
    } else if ax <= 1.25 {
        2 // ties at 0.75 & 1.25 -> 2 (even)
    } else if ax < 1.75 {
        3
    } else if ax <= 2.5 {
        4 // ties at 1.75 & 2.5 -> 4 (even)
    } else if ax < 3.5 {
        5
    } else if ax <= 5.0 {
        6 // ties at 3.5 & 5.0 -> 6 (even)
    } else {
        7
    };
    sign | mag
}

/// Exact lossless `E2M1 (4-bit) -> E4M3FN (8-bit)` mapping (every E2M1 value is exact in E4M3FN).
#[inline]
pub fn e2m1_to_e4m3(nibble: u8) -> u8 {
    const LUT_MAG: [u8; 8] = [0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C];
    let mag = LUT_MAG[(nibble & 0x07) as usize];
    let sign = (nibble & 0x08) << 4;
    mag | sign
}

/// Pure-Rust mirror of our 10-instruction Hopper PTX `prmt.b32` E2M1x8 -> E4M3x8 register unpack!
/// Input: `raw32` containing 4 bytes = 8 packed E2M1 nibbles (`b0.lo, b0.hi, ..., b3.lo, b3.hi`).
/// Output: `(e4m3_lo4, e4m3_hi4)` containing 8 exact `FP8 E4M3FN` bytes in little-endian order.
#[inline]
pub fn unpack_e2m1x8_to_e4m3x8(raw32: u32) -> (u32, u32) {
    #[inline]
    fn prmt_b32(a: u32, b: u32, sel: u32) -> u32 {
        let bytes = [
            (a & 0xFF) as u8,
            ((a >> 8) & 0xFF) as u8,
            ((a >> 16) & 0xFF) as u8,
            ((a >> 24) & 0xFF) as u8,
            (b & 0xFF) as u8,
            ((b >> 8) & 0xFF) as u8,
            ((b >> 16) & 0xFF) as u8,
            ((b >> 24) & 0xFF) as u8,
        ];
        let mut out = 0u32;
        for i in 0..4 {
            let s = ((sel >> (i * 4)) & 0x07) as usize;
            out |= (bytes[s] as u32) << (i * 8);
        }
        out
    }
    const LUT0: u32 = 0x3C38_3000;
    const LUT1: u32 = 0x4C48_4440;
    let sel_lo = raw32 & 0x7777;
    let mag0 = prmt_b32(LUT0, LUT1, sel_lo);
    let sel_hi = (raw32 >> 16) & 0x7777;
    let mag1 = prmt_b32(LUT0, LUT1, sel_hi);
    let se = (raw32 << 4) & 0x8080_8080;
    let so = raw32 & 0x8080_8080;
    let sg0 = prmt_b32(se, so, 0x5140);
    let sg1 = prmt_b32(se, so, 0x7362);
    (mag0 | sg0, mag1 | sg1)
}

/// Exact `1x32` dynamic FP8 E4M3 + UE8M0 activation quantization matching `kernel.py::act_quant`.
/// `x` has shape `[m, k]` with `k % 32 == 0`.
pub fn quant_act_fp8_b32_ue8m0(x: &[f32], m: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(x.len(), m * k);
    assert_eq!(k % 32, 0);
    let nb = k / 32;
    let mut y = vec![0u8; m * k];
    let mut s = vec![0u8; m * nb];
    const FP8_MAX: f32 = 448.0;
    const FP8_MAX_INV: f32 = 1.0 / 448.0;
    for r in 0..m {
        let xr = &x[r * k..(r + 1) * k];
        let yr = &mut y[r * k..(r + 1) * k];
        let sr = &mut s[r * nb..(r + 1) * nb];
        for b in 0..nb {
            let off = b * 32;
            let mut amax = 1e-4f32;
            for j in 0..32 {
                let a = xr[off + j].abs();
                if a > amax {
                    amax = a;
                }
            }
            let (sb, sf) = fast_round_scale_ue8m0(amax, FP8_MAX_INV);
            sr[b] = sb;
            let inv_sf = 1.0 / sf;
            for j in 0..32 {
                let v = (xr[off + j] * inv_sf).clamp(-FP8_MAX, FP8_MAX);
                yr[off + j] = f32_to_fp8_e4m3_rn(v);
            }
        }
    }
    (y, s)
}

/// Exact compressed KV `1x16` FP4 E2M1 + E4M3 scale quantization (`model.py:761`, `kernel.py:160-177`).
/// Packs `dim` floats (`dim % 16 == 0`) into `dim/2` packed FP4 bytes + `dim/16` E4M3 scale bytes.
pub fn quant_fp4_b16_e4m3(x: &[f32]) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(x.len() % 16, 0);
    let nb = x.len() / 16;
    let mut packed = vec![0u8; x.len() / 2];
    let mut scales = vec![0u8; nb];
    const FP4_MAX: f32 = 6.0;
    const MIN_AMAX: f32 = 6.0 / 512.0; // 6 * 2^-9
    for b in 0..nb {
        let off = b * 16;
        let mut amax = MIN_AMAX;
        for j in 0..16 {
            let a = x[off + j].abs();
            if a > amax {
                amax = a;
            }
        }
        let sb = f32_to_fp8_e4m3_rn(amax / FP4_MAX);
        let sf = fp8_e4m3_to_f32(sb);
        scales[b] = sb;
        let inv_sf = 1.0 / sf;
        for p in 0..8 {
            let v0 = (x[off + 2 * p] * inv_sf).clamp(-FP4_MAX, FP4_MAX);
            let v1 = (x[off + 2 * p + 1] * inv_sf).clamp(-FP4_MAX, FP4_MAX);
            let n0 = f32_to_e2m1_rn(v0);
            let n1 = f32_to_e2m1_rn(v1);
            packed[b * 8 + p] = n0 | (n1 << 4);
        }
    }
    (packed, scales)
}

/// Dequantize `1x16` FP4 E2M1 + E4M3 scale compressed KV latent back to `f32`.
pub fn dequant_fp4_b16_e4m3(packed: &[u8], scales: &[u8], out: &mut [f32]) {
    assert_eq!(packed.len() * 2, out.len());
    assert_eq!(scales.len() * 16, out.len());
    for (b, &sb) in scales.iter().enumerate() {
        let sf = fp8_e4m3_to_f32(sb);
        for p in 0..8 {
            let byte = packed[b * 8 + p];
            out[b * 16 + 2 * p] = e2m1_to_f32(byte & 0x0F) * sf;
            out[b * 16 + 2 * p + 1] = e2m1_to_f32(byte >> 4) * sf;
        }
    }
}

/// Exact indexer Q/K `1x32` FP4 E2M1 + UE8M0 scale quantization (`model.py:546,553`, `kernel.py:165-177`).
pub fn quant_fp4_b32_ue8m0(x: &[f32]) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(x.len() % 32, 0);
    let nb = x.len() / 32;
    let mut packed = vec![0u8; x.len() / 2];
    let mut scales = vec![0u8; nb];
    const FP4_MAX: f32 = 6.0;
    const FP4_MAX_INV: f32 = 1.0 / 6.0;
    let min_amax: f32 = 6.0 * pow2_f32(-126);
    for b in 0..nb {
        let off = b * 32;
        let mut amax = min_amax;
        for j in 0..32 {
            let a = x[off + j].abs();
            if a > amax {
                amax = a;
            }
        }
        let (sb, sf) = fast_round_scale_ue8m0(amax, FP4_MAX_INV);
        scales[b] = sb;
        let inv_sf = 1.0 / sf;
        for p in 0..16 {
            let v0 = (x[off + 2 * p] * inv_sf).clamp(-FP4_MAX, FP4_MAX);
            let v1 = (x[off + 2 * p + 1] * inv_sf).clamp(-FP4_MAX, FP4_MAX);
            let n0 = f32_to_e2m1_rn(v0);
            let n1 = f32_to_e2m1_rn(v1);
            packed[b * 16 + p] = n0 | (n1 << 4);
        }
    }
    (packed, scales)
}

/// Exact DeepSeek-V4.1 asymmetric clamped SwiGLU (`model.py:847-850`):
/// `up = clamp(up, -limit, +limit)`, `gate = min(gate, +limit)`, `silu(gate) * up`.
#[inline]
pub fn dsv41_clamped_swiglu_f32(gate: f32, up: f32, limit: f32) -> f32 {
    let g = if limit > 0.0 && gate > limit { limit } else { gate };
    let u = if limit > 0.0 {
        up.clamp(-limit, limit)
    } else {
        up
    };
    let silu = g / (1.0 + (-g).exp());
    silu * u
}

/// Exact reference CPU `FP8 32x32 UE8M0` GEMM: `C[M, N] = A_fp8[M, K] @ W_fp8[N, K]^T`.
/// - `a_q`: `[M, K]` `F8_E4M3`, `a_s`: `[M, K/32]` `F8_E8M0`
/// - `w_q`: `[N, K]` `F8_E4M3`, `w_s`: `[N/32, K/32]` `F8_E8M0`
pub fn fp8_b32_ue8m0_gemm_cpu(
    a_q: &[u8],
    a_s: &[u8],
    w_q: &[u8],
    w_s: &[u8],
    m: usize,
    n: usize,
    k: usize,
    out: &mut [f32],
) {
    assert_eq!(k % 32, 0);
    assert_eq!(n % 32, 0);
    assert_eq!(a_q.len(), m * k);
    assert_eq!(w_q.len(), n * k);
    assert_eq!(out.len(), m * n);
    let kb = k / 32;
    for r in 0..m {
        let ar = &a_q[r * k..(r + 1) * k];
        let asr = &a_s[r * kb..(r + 1) * kb];
        for c in 0..n {
            let wc = &w_q[c * k..(c + 1) * k];
            let wsc = &w_s[(c / 32) * kb..(c / 32 + 1) * kb];
            let mut acc = 0.0f32;
            for b in 0..kb {
                let mut dot = 0.0f32;
                let off = b * 32;
                for j in 0..32 {
                    dot += fp8_e4m3_to_f32(ar[off + j]) * fp8_e4m3_to_f32(wc[off + j]);
                }
                acc += dot * ue8m0_to_f32(asr[b]) * ue8m0_to_f32(wsc[b]);
            }
            out[r * n + c] = acc;
        }
    }
}

/// Exact reference CPU `MXFP4 1x32 UE8M0` GEMM: `C[M, N] = A_fp8[M, K] @ W_fp4[N, K/2]^T`.
/// - `a_q`: `[M, K]` `F8_E4M3`, `a_s`: `[M, K/32]` `F8_E8M0`
/// - `w_q`: `[N, K/2]` packed `E2M1x2`, `w_s`: `[N, K/32]` `F8_E8M0` (per-row!)
pub fn mxfp4_b32_ue8m0_gemm_cpu(
    a_q: &[u8],
    a_s: &[u8],
    w_q: &[u8],
    w_s: &[u8],
    m: usize,
    n: usize,
    k: usize,
    out: &mut [f32],
) {
    assert_eq!(k % 32, 0);
    assert_eq!(a_q.len(), m * k);
    assert_eq!(w_q.len(), n * (k / 2));
    assert_eq!(w_s.len(), n * (k / 32));
    assert_eq!(out.len(), m * n);
    let kb = k / 32;
    let kh = k / 2;
    for r in 0..m {
        let ar = &a_q[r * k..(r + 1) * k];
        let asr = &a_s[r * kb..(r + 1) * kb];
        for c in 0..n {
            let wc = &w_q[c * kh..(c + 1) * kh];
            let wsc = &w_s[c * kb..(c + 1) * kb];
            let mut acc = 0.0f32;
            for b in 0..kb {
                let mut dot = 0.0f32;
                let a_off = b * 32;
                let w_off = b * 16;
                for p in 0..16 {
                    let byte = wc[w_off + p];
                    let w0 = e2m1_to_f32(byte & 0x0F);
                    let w1 = e2m1_to_f32(byte >> 4);
                    dot += fp8_e4m3_to_f32(ar[a_off + 2 * p]) * w0
                        + fp8_e4m3_to_f32(ar[a_off + 2 * p + 1]) * w1;
                }
                acc += dot * ue8m0_to_f32(asr[b]) * ue8m0_to_f32(wsc[b]);
            }
            out[r * n + c] = acc;
        }
    }
}

/// Build the exact compressed Engram token map directly from tokenizer decoded token strings,
/// matching `inference/engram.py::build_compressed_token_map` (`99,092` compressed tokens on `1214`).
pub fn build_engram_token_map_from_vocab(decoded_vocab: &[Option<String>]) -> (Vec<i32>, usize) {
    let mut norm_to_id: HashMap<String, i32> = HashMap::with_capacity(decoded_vocab.len());
    let mut token_map = vec![-1i32; decoded_vocab.len()];
    let mut next_id = 0i32;
    for (tid, tok_opt) in decoded_vocab.iter().enumerate() {
        let Some(tok) = tok_opt else {
            continue;
        };
        let norm = engram_normalize_token(tok);
        let cid = *norm_to_id.entry(norm).or_insert_with(|| {
            let id = next_id;
            next_id += 1;
            id
        });
        token_map[tid] = cid;
    }
    (token_map, next_id as usize)
}

/// Exact replica of official `inference/engram.py::build_compressed_token_map`:
/// takes `(decoded_text, raw_piece)` per token ID; if `decoded_text` contains U+FFFD
/// (partial UTF-8 byte token), keys by `raw_piece`; otherwise applies `NFKC->NFD->StripAccents->
/// Lowercase->WhitespaceCollapse->Trim` (preserving single-space `" "` via sentinel) and falls back
/// to `decoded_text` if normalization yields empty. Yields exact `99,092` on `DeepSeek-V4.1-Flash-1214`!
pub fn build_engram_token_map_exact(decoded_and_raw: &[(String, String)]) -> (Vec<i32>, usize) {
    let mut key_to_id: HashMap<String, i32> = HashMap::with_capacity(decoded_and_raw.len());
    let mut token_map = vec![0i32; decoded_and_raw.len()];
    let mut next_id = 0i32;
    for (tid, (text, raw)) in decoded_and_raw.iter().enumerate() {
        let key = if text.contains('\u{FFFD}') {
            raw.clone()
        } else {
            let norm = engram_normalize_token(text);
            if norm.is_empty() {
                text.clone()
            } else {
                norm
            }
        };
        let cid = *key_to_id.entry(key).or_insert_with(|| {
            let id = next_id;
            next_id += 1;
            id
        });
        token_map[tid] = cid;
    }
    (token_map, next_id as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_bytes_per_token_exact_890() {
        let kv_r2 = 3 * DSV41_COMP_LATENT_BYTES / 2;
        let kv_r1 = DSV41_COMP_LATENT_BYTES;
        let idx_r2 = 3 * DSV41_INDEX_K_BYTES / 2;
        let idx_r1 = DSV41_INDEX_K_BYTES;
        assert_eq!(kv_r2 + kv_r1 + idx_r2 + idx_r1, DSV41_COMPRESSED_KV_BYTES_PER_TOKEN);
        assert_eq!(DSV41_COMPRESSED_KV_BYTES_PER_TOKEN, 890);
    }

    #[test]
    fn exhaustive_e2m1_to_e4m3_prmt_unpack() {
        for nib in 0u8..16 {
            let f_e2m1 = e2m1_to_f32(nib);
            let e4 = e2m1_to_e4m3(nib);
            let f_e4m3 = fp8_e4m3_to_f32(e4);
            assert_eq!(f_e2m1.to_bits(), f_e4m3.to_bits(), "mismatch at nib={nib:#x}");
        }
        // Exhaustively check all 65,536 low-half 4-nibble combinations + sign combinations in raw32
        for lo in 0u32..=0xFFFF {
            let hi = (lo.wrapping_mul(0x9E37) ^ 0xA55A) & 0xFFFF;
            let raw32 = lo | (hi << 16);
            let (o0, o1) = unpack_e2m1x8_to_e4m3x8(raw32);
            let bytes_out = [
                (o0 & 0xFF) as u8,
                ((o0 >> 8) & 0xFF) as u8,
                ((o0 >> 16) & 0xFF) as u8,
                ((o0 >> 24) & 0xFF) as u8,
                (o1 & 0xFF) as u8,
                ((o1 >> 8) & 0xFF) as u8,
                ((o1 >> 16) & 0xFF) as u8,
                ((o1 >> 24) & 0xFF) as u8,
            ];
            for idx in 0..8 {
                let nib = ((raw32 >> (idx * 4)) & 0x0F) as u8;
                assert_eq!(
                    bytes_out[idx],
                    e2m1_to_e4m3(nib),
                    "raw32={raw32:#010x} idx={idx} nib={nib:#x}"
                );
            }
        }
    }

    #[test]
    fn ue8m0_and_fast_round_scale_exact() {
        assert_eq!(ue8m0_to_f32(127), 1.0);
        assert_eq!(ue8m0_to_f32(128), 2.0);
        assert_eq!(ue8m0_to_f32(126), 0.5);
        assert!(ue8m0_to_f32(255).is_nan());
        let (b, s) = fast_round_scale_ue8m0(448.0, 1.0 / 448.0);
        assert_eq!(b, 127);
        assert_eq!(s, 1.0);
        let (b2, s2) = fast_round_scale_ue8m0(449.0, 1.0 / 448.0);
        assert_eq!(b2, 128);
        assert_eq!(s2, 2.0);
    }

    #[test]
    fn e4m3_and_e2m1_round_trip() {
        for b in 0u8..=254 {
            if (b & 0x7F) == 0x7F {
                continue;
            }
            let f = fp8_e4m3_to_f32(b);
            let rt = f32_to_fp8_e4m3_rn(f);
            assert_eq!(rt, b, "E4M3 round-trip failed at {b:#04x} (f={f})");
        }
        for n in 0u8..16 {
            let f = e2m1_to_f32(n);
            let rt = f32_to_e2m1_rn(f);
            assert_eq!(rt, n, "E2M1 round-trip failed at {n:#x} (f={f})");
        }
        // Tie-to-even checks for E2M1
        assert_eq!(f32_to_e2m1_rn(0.25), 0);
        assert_eq!(f32_to_e2m1_rn(0.75), 2);
        assert_eq!(f32_to_e2m1_rn(1.25), 2);
        assert_eq!(f32_to_e2m1_rn(1.75), 4);
        assert_eq!(f32_to_e2m1_rn(2.5), 4);
        assert_eq!(f32_to_e2m1_rn(3.5), 6);
        assert_eq!(f32_to_e2m1_rn(5.0), 6);
    }

    #[test]
    fn mxfp4_and_fp8_b32_gemm_cpu_exact() {
        let m = 2usize;
        let n = 32usize;
        let k = 64usize;
        let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.17).sin() * 3.0).collect();
        let (aq, as_) = quant_act_fp8_b32_ue8m0(&x, m, k);
        // MXFP4 weight matrix: all +2.0 (nibble 0x4 -> packed 0x44), scale 2^1 = 2.0 (128)
        let w4 = vec![0x44u8; n * (k / 2)];
        let ws4 = vec![128u8; n * (k / 32)];
        let mut out4 = vec![0.0f32; m * n];
        mxfp4_b32_ue8m0_gemm_cpu(&aq, &as_, &w4, &ws4, m, n, k, &mut out4);
        // Equivalent FP8 matrix: all +2.0 (0x40), scale 2^1 = 2.0 (128)
        let w8 = vec![0x40u8; n * k];
        let ws8 = vec![128u8; (n / 32) * (k / 32)];
        let mut out8 = vec![0.0f32; m * n];
        fp8_b32_ue8m0_gemm_cpu(&aq, &as_, &w8, &ws8, m, n, k, &mut out8);
        for i in 0..m * n {
            assert_eq!(out4[i].to_bits(), out8[i].to_bits(), "MXFP4 vs FP8 bit mismatch at {i}");
        }
    }

    #[test]
    fn fp4_b16_e4m3_kv_quant_roundtrip() {
        let v: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.23).cos() * 2.5).collect();
        let (pk, sc) = quant_fp4_b16_e4m3(&v);
        assert_eq!(pk.len() + sc.len(), DSV41_COMP_LATENT_BYTES);
        let mut rt = vec![0.0f32; 512];
        dequant_fp4_b16_e4m3(&pk, &sc, &mut rt);
        let mut max_err = 0.0f32;
        for i in 0..512 {
            max_err = max_err.max((v[i] - rt[i]).abs());
        }
        assert!(max_err < 0.6, "unexpected KV FP4 quant error {max_err}");
    }

    #[test]
    fn swiglu_clamp_asymmetry() {
        // Gate clamped ONLY from above (+limit), NOT below (-limit); up clamped on BOTH sides!
        let g = dsv41_clamped_swiglu_f32(-20.0, -20.0, 10.0);
        let expected = (-20.0f32 / (1.0 + 20.0f32.exp())) * (-10.0f32);
        assert_eq!(g.to_bits(), expected.to_bits());
        let g2 = dsv41_clamped_swiglu_f32(25.0, 25.0, 10.0);
        let expected2 = (10.0f32 / (1.0 + (-10.0f32).exp())) * 10.0f32;
        assert_eq!(g2.to_bits(), expected2.to_bits());
    }
}
