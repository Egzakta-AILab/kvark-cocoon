//! Cocoon `.ccn` Layered Planar Checkpoint Format & Codecs (100% Zero-Dependency Pure Rust).
//!
//! Implements:
//! - Exact IEEE-754 BF16 <-> F32 conversion helpers.
//! - **Stratum A (`StratumATensor`)**: 2-bit planar MSB skeleton packed for
//!   warp-coalesced GPU Bit-Serial GEMV (`plane0`/`plane1` + per-128-group FP32 scale)
//!   and Four-Russians CPU AVX2 `VPSHUFB` nibble-LUT (`2` weights per 4-bit nibble).
//! - **Stratum B (`TcaTbeTensor`)**: Tensor-Core-Aware Triple-Bitmap Encoding
//!   (inspired by ZipServ ASPLOS'26) achieving ~30% **bit-exact lossless** BF16
//!   compression with branch-free 1-register 64-bit exponent LUT + `popc` parallel
//!   escape indexing.
//! - **`.ccn` Binary Container**: 4 KB-aligned binary checkpoint with native OS zero-copy
//!   memory mapping (`CreateFileMappingW`/`MapViewOfFile` on Windows, `mmap` on Unix)
//!   and IEEE 802.3 CRC32 integrity verification.

use std::fmt;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub mod archive;
pub mod crypto;
pub mod dsv41_mxfp4;
pub mod engram_unicode;
pub mod exl3;
pub mod gguf;
pub mod http_client;
pub mod json;
pub mod profile;
pub mod record;
pub mod safetensors;

pub const CCN_MAGIC: [u8; 8] = *b"CCN\x01PLNR";
pub const CCN_ALIGN: usize = 4096;
pub const GROUP_SIZE: usize = 128;

#[derive(Debug)]
pub enum FormatError {
    InvalidShape(String),
    InvalidHeader,
    ChecksumMismatch { expected: u32, actual: u32 },
    Io(std::io::Error),
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape(s) => write!(f, "dimension mismatch: {s}"),
            Self::InvalidHeader => write!(f, "invalid .ccn header or magic"),
            Self::ChecksumMismatch { expected, actual } => {
                write!(f, "checksum mismatch: expected {expected:#010x}, got {actual:#010x}")
            }
            Self::Io(e) => write!(f, "I/O error: {e}"),
        }
    }
}

impl std::error::Error for FormatError {}

impl From<std::io::Error> for FormatError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Zero-dependency IEEE 802.3 CRC32 implementation.
pub struct Crc32 {
    state: u32,
}

impl Default for Crc32 {
    fn default() -> Self {
        Self::new()
    }
}

impl Crc32 {
    pub fn new() -> Self {
        Self { state: 0xFFFF_FFFF }
    }

    pub fn update(&mut self, bytes: &[u8]) {
        const TABLE: [u32; 256] = {
            let mut t = [0u32; 256];
            let mut i = 0;
            while i < 256 {
                let mut c = i as u32;
                let mut k = 0;
                while k < 8 {
                    if (c & 1) != 0 {
                        c = 0xEDB8_8320 ^ (c >> 1);
                    } else {
                        c >>= 1;
                    }
                    k += 1;
                }
                t[i] = c;
                i += 1;
            }
            t
        };
        let mut crc = self.state;
        for &b in bytes {
            crc = TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
        }
        self.state = crc;
    }

    pub fn finalize(self) -> u32 {
        !self.state
    }
}

/// Lightweight zero-dependency parallel execution helper using `std::thread::scope`.
pub fn num_cpus() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}

pub fn par_chunks_mut_exec<T: Send>(
    slice: &mut [T],
    unit_stride: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    let total_units = slice.len() / unit_stride;
    if total_units == 0 {
        return;
    }
    let threads = num_cpus().min(total_units);
    let units_per_thread = total_units.div_ceil(threads);
    let f_ref = &f;

    std::thread::scope(|s| {
        let mut rest = slice;
        let mut unit_offset = 0usize;
        while !rest.is_empty() {
            let take_units = units_per_thread.min(total_units - unit_offset);
            let (chunk, next) = rest.split_at_mut(take_units * unit_stride);
            let start_u = unit_offset;
            s.spawn(move || {
                for local_u in 0..take_units {
                    let sub = &mut chunk[local_u * unit_stride..(local_u + 1) * unit_stride];
                    f_ref(start_u + local_u, sub);
                }
            });
            unit_offset += take_units;
            rest = next;
        }
    });
}

/// Convert `f32` to `bf16` (stored in `u16`) with round-to-nearest-even.
#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Exact bit-preserving conversion from `bf16` (`u16`) to `f32`.
#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Deterministic Box-Muller Gaussian generator producing realistic LLM BF16 weights
/// (`sigma ~ 0.025`, matching Llama/Qwen/DeepSeek/Kimi FFN & expert distributions).
pub fn generate_llm_bf16_weights(rows: usize, cols: usize, sigma: f32, seed: u64) -> Vec<u16> {
    let mut out = vec![0u16; rows * cols];
    par_chunks_mut_exec(&mut out, cols, |r, row_slice| {
        let mut state = seed.wrapping_add((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let next_u64 = |s: &mut u64| -> u64 {
            *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut c = 0;
        while c < cols {
            let u1 = (((next_u64(&mut state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)))
                .max(1e-12);
            let u2 = ((next_u64(&mut state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            let radius = (-2.0 * u1.ln()).sqrt();
            let theta = std::f64::consts::TAU * u2;
            row_slice[c] = f32_to_bf16((radius * theta.cos()) as f32 * sigma);
            if c + 1 < cols {
                row_slice[c + 1] = f32_to_bf16((radius * theta.sin()) as f32 * sigma);
            }
            c += 2;
        }
    });
    out
}

/// Explicit precision contract.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecisionMode {
    L0Exact = 0,
    L1Adaptive = 1,
    L2Extreme = 2,
}

impl PrecisionMode {
    fn from_u32(v: u32) -> Result<Self, FormatError> {
        match v {
            0 => Ok(Self::L0Exact),
            1 => Ok(Self::L1Adaptive),
            2 => Ok(Self::L2Extreme),
            _ => Err(FormatError::InvalidHeader),
        }
    }
}

/// **Stratum A**: 2-bit planar/nibble-packed skeleton (pinned in Tier-0 VRAM / Tier-1 RAM).
///
/// Layout per group of `GROUP_SIZE = 128` weights (`32` lanes x `4` consecutive weights/lane):
/// - `packed`: `rows * (cols / 4)` bytes. Byte `g * 32 + lane` holds 4 consecutive 2-bit codes
///   `c0 | (c1 << 2) | (c2 << 4) | (c3 << 6)` for columns `g*128 + lane*4 + {0,1,2,3}`.
///   Enables 1 coalesced 32-byte GPU warp load + 1 `ld.global.nc.v4.f32` activation load AND
///   zero-conversion AVX2 Four-Russians nibble LUT packing!
/// - `scales`: 1 Lloyd-Max optimal `f32` step per 128 weights.
///
/// Footprint: `2.25 bits/weight` (**7.11x smaller than BF16**).
#[derive(Debug, Clone)]
pub struct StratumATensor {
    pub rows: usize,
    pub cols: usize,
    pub packed: Vec<u8>,
    pub scales: Vec<f32>,
}

impl StratumATensor {
    pub fn from_bf16(bf16: &[u16], rows: usize, cols: usize) -> Result<Self, FormatError> {
        if !cols.is_multiple_of(GROUP_SIZE) || bf16.len() != rows * cols {
            return Err(FormatError::InvalidShape(format!(
                "expected cols % {GROUP_SIZE} == 0 and len == rows*cols, got {rows}x{cols}"
            )));
        }
        let groups_per_row = cols / GROUP_SIZE;
        let bytes_per_row = cols / 4;
        let mut packed = vec![0u8; rows * bytes_per_row];
        let mut scales = vec![0f32; rows * groups_per_row];

        let threads = num_cpus().min(rows);
        let rows_per_t = rows.div_ceil(threads);
        std::thread::scope(|s| {
            let mut p_rest = packed.as_mut_slice();
            let mut s_rest = scales.as_mut_slice();
            let mut r_off = 0usize;
            while r_off < rows {
                let take = rows_per_t.min(rows - r_off);
                let (p_chunk, p_next) = p_rest.split_at_mut(take * bytes_per_row);
                let (s_chunk, s_next) = s_rest.split_at_mut(take * groups_per_row);
                let start_r = r_off;
                s.spawn(move || {
                    for lr in 0..take {
                        let r = start_r + lr;
                        let row_w = &bf16[r * cols..(r + 1) * cols];
                        let row_p = &mut p_chunk[lr * bytes_per_row..(lr + 1) * bytes_per_row];
                        let row_s = &mut s_chunk[lr * groups_per_row..(lr + 1) * groups_per_row];
                        for g in 0..groups_per_row {
                            let grp = &row_w[g * GROUP_SIZE..(g + 1) * GROUP_SIZE];
                            // Exact Lloyd-Max MSE-optimal 2-bit Gaussian step for symmetric
                            // levels {-3, -1, +1, +3} * step: step* = 0.498 * rms (cosine ~ 0.94!).
                            let mut sum_sq = 0.0f32;
                            for &w in grp {
                                let wf = bf16_to_f32(w);
                                sum_sq += wf * wf;
                            }
                            let rms = (sum_sq / (GROUP_SIZE as f32)).sqrt();
                            let step = rms * 0.498;
                            let inv_step = if step > 0.0 { 1.0 / step } else { 0.0 };
                            row_s[g] = step;

                            for lane in 0..32 {
                                let base = lane * 4;
                                let mut byte = 0u8;
                                for t in 0..4 {
                                    let val = bf16_to_f32(grp[base + t]) * inv_step;
                                    let code: u8 = if val < -2.0 {
                                        0
                                    } else if val < 0.0 {
                                        1
                                    } else if val < 2.0 {
                                        2
                                    } else {
                                        3
                                    };
                                    byte |= code << (t * 2);
                                }
                                row_p[g * 32 + lane] = byte;
                            }
                        }
                    }
                });
                r_off += take;
                p_rest = p_next;
                s_rest = s_next;
            }
        });

        Ok(Self {
            rows,
            cols,
            packed,
            scales,
        })
    }

    pub fn byte_size(&self) -> usize {
        self.packed.len() + self.scales.len() * 4
    }

    pub fn bits_per_weight(&self) -> f64 {
        (self.byte_size() as f64 * 8.0) / ((self.rows * self.cols) as f64)
    }

    pub fn dequantize_f32(&self) -> Vec<f32> {
        let groups_per_row = self.cols / GROUP_SIZE;
        let bytes_per_row = self.cols / 4;
        let mut out = vec![0f32; self.rows * self.cols];
        for r in 0..self.rows {
            for g in 0..groups_per_row {
                let scale = self.scales[r * groups_per_row + g];
                for lane in 0..32 {
                    let byte = self.packed[r * bytes_per_row + g * 32 + lane];
                    for t in 0..4 {
                        let c = (byte >> (t * 2)) & 3;
                        out[r * self.cols + g * GROUP_SIZE + lane * 4 + t] =
                            (2.0 * (c as f32) - 3.0) * scale;
                    }
                }
            }
        }
        out
    }

    /// Zero-copy alias to Four-Russians CPU AVX2 nibble-LUT bytes (`4` weights/byte).
    pub fn to_cpu_nibble_lut_bytes(&self) -> &[u8] {
        &self.packed
    }
}

/// **Stratum B (`L0-EXACT`)**: Lossless Tensor-Core-Aware Triple-Bitmap Encoding (`TCA-TBE`).
/// Achieves ~30% lossless reduction with 0-ULP bit-exact reconstruction directly in GPU registers.
#[derive(Debug, Clone)]
pub struct TcaTbeTensor {
    pub rows: usize,
    pub cols: usize,
    pub exp_lut_u64: u64,
    pub bitmaps: Vec<u32>,
    pub sign_mant_u32: Vec<u32>,
    pub group_esc_offsets: Vec<u32>,
    pub escapes: Vec<u8>,
}

impl TcaTbeTensor {
    pub fn encode_bf16(bf16: &[u16], rows: usize, cols: usize) -> Result<Self, FormatError> {
        if !cols.is_multiple_of(GROUP_SIZE) || bf16.len() != rows * cols {
            return Err(FormatError::InvalidShape(format!(
                "expected cols % {GROUP_SIZE} == 0 and len == rows*cols, got {rows}x{cols}"
            )));
        }

        // 1. Parallel histogram of 256 BF16 exponents -> Top-7 register codebook
        let threads = num_cpus().min(rows.max(1));
        let chunk_len = bf16.len().div_ceil(threads);
        let hist: [u64; 256] = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for chunk in bf16.chunks(chunk_len.max(1)) {
                handles.push(s.spawn(move || {
                    let mut local = [0u64; 256];
                    for &w in chunk {
                        local[((w >> 7) & 0xFF) as usize] += 1;
                    }
                    local
                }));
            }
            let mut merged = [0u64; 256];
            for h in handles {
                let local = h.join().unwrap();
                for i in 0..256 {
                    merged[i] += local[i];
                }
            }
            merged
        });

        let mut order: Vec<(usize, u64)> = hist.iter().copied().enumerate().collect();
        order.sort_by_key(|a| std::cmp::Reverse(a.1));

        let mut exp_to_code = [7u8; 256];
        let mut exp_lut_u64 = 0u64;
        for (code, &(exp, _)) in order.iter().take(7).enumerate() {
            exp_to_code[exp] = code as u8;
            exp_lut_u64 |= (exp as u64) << (code * 8);
        }

        let groups_per_row = cols / GROUP_SIZE;
        let tiles_per_row = cols / 32;

        // 2. Parallel row-block encoding
        type EncodedRowBlock = (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u8>);
        let rows_per_t = rows.div_ceil(threads);
        let blocks: Vec<EncodedRowBlock> = std::thread::scope(|s| {
            let mut handles = Vec::new();
            let mut r_off = 0;
            while r_off < rows {
                let take = rows_per_t.min(rows - r_off);
                let start_r = r_off;
                let exp_map = exp_to_code;
                handles.push(s.spawn(move || {
                    let mut bm = vec![0u32; take * tiles_per_row * 3];
                    let mut sm = vec![0u32; take * groups_per_row * 32];
                    let mut esc_rel = vec![0u32; take * groups_per_row];
                    let mut esc = Vec::new();

                    for lr in 0..take {
                        let row_w = &bf16[(start_r + lr) * cols..(start_r + lr + 1) * cols];
                        for g in 0..groups_per_row {
                            let lg = lr * groups_per_row + g;
                            esc_rel[lg] = esc.len() as u32;
                            let g_base = g * GROUP_SIZE;
                            for t in 0..4 {
                                let mut bm0 = 0u32;
                                let mut bm1 = 0u32;
                                let mut bm2 = 0u32;
                                for lane in 0..32 {
                                    // Lane owns 4 consecutive columns: g_base + lane*4 + t!
                                    // Enables 1x 128-bit ld.global.nc.v4.f32 for activations!
                                    let w = row_w[g_base + lane * 4 + t];
                                    let exp = ((w >> 7) & 0xFF) as usize;
                                    let code = exp_map[exp];
                                    bm0 |= ((code & 1) as u32) << lane;
                                    bm1 |= (((code >> 1) & 1) as u32) << lane;
                                    bm2 |= (((code >> 2) & 1) as u32) << lane;
                                    if code == 7 {
                                        esc.push(exp as u8);
                                    }
                                    let sm_b = (((w >> 8) & 0x80) | (w & 0x7F)) as u32;
                                    sm[lg * 32 + lane] |= sm_b << (t * 8);
                                }
                                let bm_idx = (lg * 4 + t) * 3;
                                bm[bm_idx] = bm0;
                                bm[bm_idx + 1] = bm1;
                                bm[bm_idx + 2] = bm2;
                            }
                        }
                    }
                    (bm, sm, esc_rel, esc)
                }));
                r_off += take;
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let total_esc: usize = blocks.iter().map(|b| b.3.len()).sum();
        let mut bitmaps = Vec::with_capacity(rows * tiles_per_row * 3);
        let mut sign_mant_u32 = Vec::with_capacity(rows * groups_per_row * 32);
        let mut group_esc_offsets = Vec::with_capacity(rows * groups_per_row);
        let mut escapes = Vec::with_capacity(total_esc);

        for (bm, sm, esc_rel, esc) in blocks {
            let base = escapes.len() as u32;
            bitmaps.extend_from_slice(&bm);
            sign_mant_u32.extend_from_slice(&sm);
            for rel in esc_rel {
                group_esc_offsets.push(base + rel);
            }
            escapes.extend_from_slice(&esc);
        }

        Ok(Self {
            rows,
            cols,
            exp_lut_u64,
            bitmaps,
            sign_mant_u32,
            group_esc_offsets,
            escapes,
        })
    }

    pub fn decode_bf16(&self) -> Vec<u16> {
        let groups_per_row = self.cols / GROUP_SIZE;
        let mut out = vec![0u16; self.rows * self.cols];
        par_chunks_mut_exec(&mut out, self.cols, |r, dst| {
            for g in 0..groups_per_row {
                let g_idx = r * groups_per_row + g;
                let mut esc_cursor = self.group_esc_offsets[g_idx] as usize;
                for t in 0..4 {
                    let bm_idx = (g_idx * 4 + t) * 3;
                    let bm0 = self.bitmaps[bm_idx];
                    let bm1 = self.bitmaps[bm_idx + 1];
                    let bm2 = self.bitmaps[bm_idx + 2];
                    let esc_mask = bm0 & bm1 & bm2;
                    for lane in 0..32 {
                        let c = (((bm2 >> lane) & 1) << 2)
                            | (((bm1 >> lane) & 1) << 1)
                            | ((bm0 >> lane) & 1);
                        let exp: u16 = if c < 7 {
                            ((self.exp_lut_u64 >> (c * 8)) & 0xFF) as u16
                        } else {
                            let lower_mask = if lane == 0 { 0 } else { (1u32 << lane) - 1 };
                            let rank = (esc_mask & lower_mask).count_ones() as usize;
                            self.escapes[esc_cursor + rank] as u16
                        };
                        let sm =
                            ((self.sign_mant_u32[g_idx * 32 + lane] >> (t * 8)) & 0xFF) as u16;
                        dst[g * GROUP_SIZE + lane * 4 + t] =
                            ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F);
                    }
                    esc_cursor += esc_mask.count_ones() as usize;
                }
            }
        });
        out
    }

    pub fn byte_size(&self) -> usize {
        self.bitmaps.len() * 4
            + self.sign_mant_u32.len() * 4
            + self.group_esc_offsets.len() * 4
            + self.escapes.len()
    }

    pub fn bits_per_weight(&self) -> f64 {
        (self.byte_size() as f64 * 8.0) / ((self.rows * self.cols) as f64)
    }

    pub fn escape_fraction(&self) -> f64 {
        (self.escapes.len() as f64) / ((self.rows * self.cols) as f64)
    }
}

/// Directly transcode a raw `.ccn` Stratum B (lossless TCA-TBE) mmap entry into a 4-bit symmetric
/// `Q4_128` Stratum A skeleton (`packed_u16_bytes` [64B/group], `scales` [4B/group], `4.25 bpw`,
/// cosine similarity > 0.996!) across all CPU cores without re-packing the `.ccn` file on disk.
pub fn transcode_tca_tbe_raw_to_stratum_a4(
    raw: &[u8],
    sub_lens: [u64; 4],
    exp_lut_u64: u64,
    rows: usize,
    cols: usize,
) -> (Vec<u8>, Vec<f32>) {
    let bm_len = sub_lens[0] as usize;
    let sm_len = sub_lens[1] as usize;
    let eo_len = sub_lens[2] as usize;
    let es_len = sub_lens[3] as usize;

    let bm_bytes = &raw[0..bm_len];
    let sm_bytes = &raw[bm_len..bm_len + sm_len];
    let eo_bytes = &raw[bm_len + sm_len..bm_len + sm_len + eo_len];
    let escapes = &raw[bm_len + sm_len + eo_len..bm_len + sm_len + eo_len + es_len];

    let read_u32 = |buf: &[u8], idx: usize| -> u32 {
        let o = idx * 4;
        u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]])
    };

    let groups_per_row = cols / GROUP_SIZE;
    let bytes_per_row = groups_per_row * 64; // 32 lanes x 2 bytes/lane = 64 bytes per 128-weight group
    let mut packed = vec![0u8; rows * bytes_per_row];
    let mut scales = vec![0f32; rows * groups_per_row];

    let threads = num_cpus().min(rows.max(1));
    let rows_per_t = rows.div_ceil(threads);
    std::thread::scope(|s| {
        let mut p_rest = packed.as_mut_slice();
        let mut s_rest = scales.as_mut_slice();
        let mut r_off = 0usize;
        while r_off < rows {
            let take = rows_per_t.min(rows - r_off);
            let (p_chunk, p_next) = p_rest.split_at_mut(take * bytes_per_row);
            let (s_chunk, s_next) = s_rest.split_at_mut(take * groups_per_row);
            let start_r = r_off;
            s.spawn(move || {
                let mut grp_f = [0.0f32; GROUP_SIZE];
                for lr in 0..take {
                    let r = start_r + lr;
                    let row_p = &mut p_chunk[lr * bytes_per_row..(lr + 1) * bytes_per_row];
                    let row_s = &mut s_chunk[lr * groups_per_row..(lr + 1) * groups_per_row];
                    for (g, scale_slot) in row_s.iter_mut().enumerate().take(groups_per_row) {
                        let g_idx = r * groups_per_row + g;
                        let mut esc_cursor = read_u32(eo_bytes, g_idx) as usize;
                        let mut max_abs = 0.0f32;
                        for t in 0..4 {
                            let bm_idx = (g_idx * 4 + t) * 3;
                            let bm0 = read_u32(bm_bytes, bm_idx);
                            let bm1 = read_u32(bm_bytes, bm_idx + 1);
                            let bm2 = read_u32(bm_bytes, bm_idx + 2);
                            let esc_mask = bm0 & bm1 & bm2;
                            for lane in 0..32 {
                                let c = (((bm2 >> lane) & 1) << 2)
                                    | (((bm1 >> lane) & 1) << 1)
                                    | ((bm0 >> lane) & 1);
                                let exp: u16 = if c < 7 {
                                    ((exp_lut_u64 >> (c * 8)) & 0xFF) as u16
                                } else {
                                    let lower_mask = if lane == 0 { 0 } else { (1u32 << lane) - 1 };
                                    let rank = (esc_mask & lower_mask).count_ones() as usize;
                                    escapes[esc_cursor + rank] as u16
                                };
                                let sm_word = read_u32(sm_bytes, g_idx * 32 + lane);
                                let sm = ((sm_word >> (t * 8)) & 0xFF) as u16;
                                let bf = ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F);
                                let val = bf16_to_f32(bf);
                                grp_f[lane * 4 + t] = val;
                                let a = val.abs();
                                if a > max_abs {
                                    max_abs = a;
                                }
                            }
                            esc_cursor += esc_mask.count_ones() as usize;
                        }
                        let scale = max_abs / 7.0;
                        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                        *scale_slot = scale;
                        for lane in 0..32 {
                            let b = lane * 4;
                            let q0 = (grp_f[b] * inv_scale).round().clamp(-7.0, 7.0) as i32 + 8;
                            let q1 = (grp_f[b + 1] * inv_scale).round().clamp(-7.0, 7.0) as i32 + 8;
                            let q2 = (grp_f[b + 2] * inv_scale).round().clamp(-7.0, 7.0) as i32 + 8;
                            let q3 = (grp_f[b + 3] * inv_scale).round().clamp(-7.0, 7.0) as i32 + 8;
                            let word: u16 = (q0 as u16)
                                | ((q1 as u16) << 4)
                                | ((q2 as u16) << 8)
                                | ((q3 as u16) << 12);
                            let out_o = g * 64 + lane * 2;
                            let le = word.to_le_bytes();
                            row_p[out_o] = le[0];
                            row_p[out_o + 1] = le[1];
                        }
                    }
                }
            });
            r_off += take;
            p_rest = p_next;
            s_rest = s_next;
        }
    });

    (packed, scales)
}

#[derive(Debug, Clone)]
pub struct CocoonLayeredTensor {
    pub name: String,
    pub precision_mode: PrecisionMode,
    pub stratum_a: StratumATensor,
    pub stratum_b: TcaTbeTensor,
}

#[derive(Debug, Clone)]
pub struct CcnManifest {
    pub version: u32,
    pub rows: usize,
    pub cols: usize,
    pub precision_mode: PrecisionMode,
    pub exp_lut_u64: u64,
    pub sa_planes_offset: u64,
    pub sa_planes_bytes: u64,
    pub sa_scales_offset: u64,
    pub sa_scales_bytes: u64,
    pub sb_bitmaps_offset: u64,
    pub sb_bitmaps_bytes: u64,
    pub sb_sm_offset: u64,
    pub sb_sm_bytes: u64,
    pub sb_esc_off_offset: u64,
    pub sb_esc_off_bytes: u64,
    pub sb_escapes_offset: u64,
    pub sb_escapes_bytes: u64,
    pub payload_crc32: u32,
}

impl CcnManifest {
    fn to_header_bytes(&self) -> [u8; 160] {
        fn put_u32(buf: &mut [u8], cur: &mut usize, v: u32) {
            buf[*cur..*cur + 4].copy_from_slice(&v.to_le_bytes());
            *cur += 4;
        }
        fn put_u64(buf: &mut [u8], cur: &mut usize, v: u64) {
            buf[*cur..*cur + 8].copy_from_slice(&v.to_le_bytes());
            *cur += 8;
        }
        let mut buf = [0u8; 160];
        buf[0..8].copy_from_slice(&CCN_MAGIC);
        let mut cur = 8usize;
        put_u32(&mut buf, &mut cur, self.version);
        put_u32(&mut buf, &mut cur, self.precision_mode as u32);
        put_u64(&mut buf, &mut cur, self.rows as u64);
        put_u64(&mut buf, &mut cur, self.cols as u64);
        put_u64(&mut buf, &mut cur, self.exp_lut_u64);
        put_u64(&mut buf, &mut cur, self.sa_planes_offset);
        put_u64(&mut buf, &mut cur, self.sa_planes_bytes);
        put_u64(&mut buf, &mut cur, self.sa_scales_offset);
        put_u64(&mut buf, &mut cur, self.sa_scales_bytes);
        put_u64(&mut buf, &mut cur, self.sb_bitmaps_offset);
        put_u64(&mut buf, &mut cur, self.sb_bitmaps_bytes);
        put_u64(&mut buf, &mut cur, self.sb_sm_offset);
        put_u64(&mut buf, &mut cur, self.sb_sm_bytes);
        put_u64(&mut buf, &mut cur, self.sb_esc_off_offset);
        put_u64(&mut buf, &mut cur, self.sb_esc_off_bytes);
        put_u64(&mut buf, &mut cur, self.sb_escapes_offset);
        put_u64(&mut buf, &mut cur, self.sb_escapes_bytes);
        put_u32(&mut buf, &mut cur, self.payload_crc32);
        buf
    }

    fn from_header_bytes(buf: &[u8]) -> Result<Self, FormatError> {
        if buf.len() < 160 || buf[0..8] != CCN_MAGIC {
            return Err(FormatError::InvalidHeader);
        }
        fn get_u32(buf: &[u8], cur: &mut usize) -> u32 {
            let v = u32::from_le_bytes(buf[*cur..*cur + 4].try_into().unwrap());
            *cur += 4;
            v
        }
        fn get_u64(buf: &[u8], cur: &mut usize) -> u64 {
            let v = u64::from_le_bytes(buf[*cur..*cur + 8].try_into().unwrap());
            *cur += 8;
            v
        }
        let mut cur = 8usize;
        let version = get_u32(buf, &mut cur);
        let precision_mode = PrecisionMode::from_u32(get_u32(buf, &mut cur))?;
        let rows = get_u64(buf, &mut cur) as usize;
        let cols = get_u64(buf, &mut cur) as usize;
        let exp_lut_u64 = get_u64(buf, &mut cur);
        let sa_planes_offset = get_u64(buf, &mut cur);
        let sa_planes_bytes = get_u64(buf, &mut cur);
        let sa_scales_offset = get_u64(buf, &mut cur);
        let sa_scales_bytes = get_u64(buf, &mut cur);
        let sb_bitmaps_offset = get_u64(buf, &mut cur);
        let sb_bitmaps_bytes = get_u64(buf, &mut cur);
        let sb_sm_offset = get_u64(buf, &mut cur);
        let sb_sm_bytes = get_u64(buf, &mut cur);
        let sb_esc_off_offset = get_u64(buf, &mut cur);
        let sb_esc_off_bytes = get_u64(buf, &mut cur);
        let sb_escapes_offset = get_u64(buf, &mut cur);
        let sb_escapes_bytes = get_u64(buf, &mut cur);
        let payload_crc32 = get_u32(buf, &mut cur);
        Ok(Self {
            version,
            rows,
            cols,
            precision_mode,
            exp_lut_u64,
            sa_planes_offset,
            sa_planes_bytes,
            sa_scales_offset,
            sa_scales_bytes,
            sb_bitmaps_offset,
            sb_bitmaps_bytes,
            sb_sm_offset,
            sb_sm_bytes,
            sb_esc_off_offset,
            sb_esc_off_bytes,
            sb_escapes_offset,
            sb_escapes_bytes,
            payload_crc32,
        })
    }
}

fn align_up(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

fn as_u8_slice<T>(slice: &[T]) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice))
    }
}

/// Write a 4 KB-aligned `.ccn` checkpoint file for zero-copy OS memory mapping.
pub fn write_ccn_file(path: &Path, tensor: &CocoonLayeredTensor) -> Result<CcnManifest, FormatError> {
    let sa_p = &tensor.stratum_a.packed;
    let sa_s = as_u8_slice(&tensor.stratum_a.scales);
    let sb_bm = as_u8_slice(&tensor.stratum_b.bitmaps);
    let sb_sm = as_u8_slice(&tensor.stratum_b.sign_mant_u32);
    let sb_eo = as_u8_slice(&tensor.stratum_b.group_esc_offsets);
    let sb_es = &tensor.stratum_b.escapes;

    let mut hasher = Crc32::new();
    for s in [sa_p, sa_s, sb_bm, sb_sm, sb_eo, sb_es] {
        hasher.update(s);
    }
    let crc = hasher.finalize();

    let mut cursor = CCN_ALIGN as u64;
    let sa_planes_offset = cursor;
    cursor = align_up(cursor + sa_p.len() as u64, 64);
    let sa_scales_offset = cursor;
    cursor = align_up(cursor + sa_s.len() as u64, CCN_ALIGN as u64);

    let sb_bitmaps_offset = cursor;
    cursor = align_up(cursor + sb_bm.len() as u64, 64);
    let sb_sm_offset = cursor;
    cursor = align_up(cursor + sb_sm.len() as u64, 64);
    let sb_esc_off_offset = cursor;
    cursor = align_up(cursor + sb_eo.len() as u64, 64);
    let sb_escapes_offset = cursor;

    let manifest = CcnManifest {
        version: 1,
        rows: tensor.stratum_a.rows,
        cols: tensor.stratum_a.cols,
        precision_mode: tensor.precision_mode,
        exp_lut_u64: tensor.stratum_b.exp_lut_u64,
        sa_planes_offset,
        sa_planes_bytes: sa_p.len() as u64,
        sa_scales_offset,
        sa_scales_bytes: sa_s.len() as u64,
        sb_bitmaps_offset,
        sb_bitmaps_bytes: sb_bm.len() as u64,
        sb_sm_offset,
        sb_sm_bytes: sb_sm.len() as u64,
        sb_esc_off_offset,
        sb_esc_off_bytes: sb_eo.len() as u64,
        sb_escapes_offset,
        sb_escapes_bytes: sb_es.len() as u64,
        payload_crc32: crc,
    };

    let header_bytes = manifest.to_header_bytes();
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    let mut pos = 0u64;

    w.write_all(&header_bytes)?;
    pos += header_bytes.len() as u64;

    let write_padded = |w: &mut BufWriter<File>, pos: &mut u64, target_off: u64, data: &[u8]| -> std::io::Result<()> {
        let pad = (target_off - *pos) as usize;
        if pad > 0 {
            let zeros = vec![0u8; pad];
            w.write_all(&zeros)?;
            *pos += pad as u64;
        }
        w.write_all(data)?;
        *pos += data.len() as u64;
        Ok(())
    };

    write_padded(&mut w, &mut pos, sa_planes_offset, sa_p)?;
    write_padded(&mut w, &mut pos, sa_scales_offset, sa_s)?;
    write_padded(&mut w, &mut pos, sb_bitmaps_offset, sb_bm)?;
    write_padded(&mut w, &mut pos, sb_sm_offset, sb_sm)?;
    write_padded(&mut w, &mut pos, sb_esc_off_offset, sb_eo)?;
    write_padded(&mut w, &mut pos, sb_escapes_offset, sb_es)?;
    w.flush()?;

    Ok(manifest)
}

/// Zero-dependency OS-native read-only memory map (Windows `MapViewOfFile` / Unix `mmap`).
pub(crate) struct NativeMmap {
    ptr: *const u8,
    len: usize,
    #[cfg(windows)]
    mapping_handle: *mut std::ffi::c_void,
    _file: File,
}

unsafe impl Send for NativeMmap {}
unsafe impl Sync for NativeMmap {}

impl NativeMmap {
    #[cfg(windows)]
    pub(crate) fn map(file: File) -> std::io::Result<Self> {
        use std::ffi::c_void;
        use std::os::windows::io::AsRawHandle;

        const PAGE_READONLY: u32 = 0x02;
        const FILE_MAP_READ: u32 = 0x04;

        extern "system" {
            fn CreateFileMappingW(
                hfile: *mut c_void,
                attrs: *mut c_void,
                protect: u32,
                max_hi: u32,
                max_lo: u32,
                name: *const u16,
            ) -> *mut c_void;
            fn MapViewOfFile(
                hmapping: *mut c_void,
                access: u32,
                off_hi: u32,
                off_lo: u32,
                bytes: usize,
            ) -> *mut c_void;
            fn CloseHandle(h: *mut c_void) -> i32;
        }

        let len = file.metadata()?.len() as usize;
        let handle = file.as_raw_handle();
        let mapping = unsafe {
            CreateFileMappingW(handle, std::ptr::null_mut(), PAGE_READONLY, 0, 0, std::ptr::null())
        };
        if mapping.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len) };
        if view.is_null() {
            unsafe { CloseHandle(mapping) };
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self {
            ptr: view as *const u8,
            len,
            mapping_handle: mapping,
            _file: file,
        })
    }

    #[cfg(not(windows))]
    pub(crate) fn map(file: File) -> std::io::Result<Self> {
        use std::ffi::c_void;
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn mmap(
                addr: *mut c_void,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                off: i64,
            ) -> *mut c_void;
        }
        let len = file.metadata()?.len() as usize;
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, 1, 2, file.as_raw_fd(), 0) };
        if ptr as isize == -1 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self {
            ptr: ptr as *const u8,
            len,
            _file: file,
        })
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for NativeMmap {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            extern "system" {
                fn UnmapViewOfFile(addr: *const std::ffi::c_void) -> i32;
                fn CloseHandle(h: *mut std::ffi::c_void) -> i32;
            }
            UnmapViewOfFile(self.ptr as *const std::ffi::c_void);
            CloseHandle(self.mapping_handle);
        }
        #[cfg(not(windows))]
        unsafe {
            extern "C" {
                fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
            }
            munmap(self.ptr as *mut std::ffi::c_void, self.len);
        }
    }
}

/// Zero-copy memory-mapped `.ccn` checkpoint reader.
pub struct MmapCcnFile {
    mmap: NativeMmap,
    pub manifest: CcnManifest,
}

impl MmapCcnFile {
    pub fn open(path: &Path) -> Result<Self, FormatError> {
        let file = File::open(path)?;
        let mmap = NativeMmap::map(file)?;
        let data = mmap.as_slice();
        if data.len() < CCN_ALIGN {
            return Err(FormatError::InvalidHeader);
        }
        let manifest = CcnManifest::from_header_bytes(data)?;

        let slice = |off: u64, len: u64| &data[off as usize..(off + len) as usize];
        let mut hasher = Crc32::new();
        hasher.update(slice(manifest.sa_planes_offset, manifest.sa_planes_bytes));
        hasher.update(slice(manifest.sa_scales_offset, manifest.sa_scales_bytes));
        hasher.update(slice(manifest.sb_bitmaps_offset, manifest.sb_bitmaps_bytes));
        hasher.update(slice(manifest.sb_sm_offset, manifest.sb_sm_bytes));
        hasher.update(slice(manifest.sb_esc_off_offset, manifest.sb_esc_off_bytes));
        hasher.update(slice(manifest.sb_escapes_offset, manifest.sb_escapes_bytes));
        let actual = hasher.finalize();
        if actual != manifest.payload_crc32 {
            return Err(FormatError::ChecksumMismatch {
                expected: manifest.payload_crc32,
                actual,
            });
        }
        Ok(Self { mmap, manifest })
    }

    pub fn stratum_a_planes_bytes(&self) -> &[u8] {
        let off = self.manifest.sa_planes_offset as usize;
        &self.mmap.as_slice()[off..off + self.manifest.sa_planes_bytes as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tca_tbe_is_bit_exact_and_compresses_over_28_percent() {
        let rows = 256;
        let cols = 1024;
        let weights = generate_llm_bf16_weights(rows, cols, 0.025, 42);
        let encoded = TcaTbeTensor::encode_bf16(&weights, rows, cols).unwrap();
        let decoded = encoded.decode_bf16();

        assert_eq!(weights.len(), decoded.len());
        let mismatches = weights
            .iter()
            .zip(decoded.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(mismatches, 0, "TCA-TBE must be 100% bit-exact lossless!");

        let raw_bytes = rows * cols * 2;
        let ratio = 1.0 - (encoded.byte_size() as f64 / raw_bytes as f64);
        assert!(
            ratio >= 0.28,
            "expected >=28% lossless compression, got {:.2}% ({:.2} bpw, esc={:.3}%)",
            ratio * 100.0,
            encoded.bits_per_weight(),
            encoded.escape_fraction() * 100.0
        );
    }

    #[test]
    fn stratum_a_roundtrip_and_ccn_mmap_integrity() {
        let rows = 128;
        let cols = 512;
        let weights = generate_llm_bf16_weights(rows, cols, 0.03, 99);
        let sa = StratumATensor::from_bf16(&weights, rows, cols).unwrap();
        let sb = TcaTbeTensor::encode_bf16(&weights, rows, cols).unwrap();
        assert!(sa.bits_per_weight() < 2.3);

        let approx = sa.dequantize_f32();
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&w, &q) in weights.iter().zip(approx.iter()) {
            let wf = bf16_to_f32(w) as f64;
            let qf = q as f64;
            dot += wf * qf;
            na += wf * wf;
            nb += qf * qf;
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos > 0.90, "expected Stratum A cosine > 0.90, got {cos:.4}");

        let tmp = std::env::temp_dir().join("cocoon_test_expert.ccn");
        let layered = CocoonLayeredTensor {
            name: "layers.0.mlp.experts.42.gate_proj".into(),
            precision_mode: PrecisionMode::L0Exact,
            stratum_a: sa,
            stratum_b: sb,
        };
        let m = write_ccn_file(&tmp, &layered).unwrap();
        let mapped = MmapCcnFile::open(&tmp).unwrap();
        assert_eq!(mapped.manifest.payload_crc32, m.payload_crc32);
        assert_eq!(mapped.stratum_a_planes_bytes().len() as u64, m.sa_planes_bytes);
        drop(mapped);
        let _ = std::fs::remove_file(&tmp);
    }
}
