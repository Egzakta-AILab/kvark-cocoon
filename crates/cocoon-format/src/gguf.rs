//! Zero-dependency pure-Rust GGUF v2/v3 streaming & mmap parser.
//!
//! Supports:
//! - Fast header-only inspection (`GgufFile::open_header_only`, zero full-file mmap) for
//!   `detect_model_family` and metadata queries on multi-ten-gigabyte `.gguf` files.
//! - Zero-copy `mmap` access (`GgufFile::open`) + exact file byte offsets (`tensor_abs_offset`)
//!   for direct GPU upload, zero-VRAM positional `pread`/`mmap` PLE tables (`IQ4_NL`, `Q8_0`),
//!   and 3-tier `Qwen4TieredPool` expert loading.
//! - Exact upstream `ggml` CPU dequantizers for `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `IQ4_NL`,
//!   `Q4_K`, `Q5_K`, and `Q6_K` (verified against live `Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF` blocks).

use crate::safetensors::f16_to_f32;
use crate::{bf16_to_f32, f32_to_bf16, FormatError, NativeMmap};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";

/// Upstream `ggml` IQ4_NL non-linear 4-bit lookup table (`ggml-quants.c`).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    IQ4_NL,
    BF16,
    Other(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            10 => Self::Q2_K,
            11 => Self::Q3_K,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            20 => Self::IQ4_NL,
            30 => Self::BF16,
            other => Self::Other(other),
        }
    }

    pub const fn to_u32(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q2_K => 10,
            Self::Q3_K => 11,
            Self::Q4_K => 12,
            Self::Q5_K => 13,
            Self::Q6_K => 14,
            Self::IQ4_NL => 20,
            Self::BF16 => 30,
            Self::Other(v) => v,
        }
    }

    /// Number of logical elements per quantized block (`QK`).
    pub const fn block_size(self) -> Option<usize> {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => Some(1),
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::IQ4_NL => Some(32),
            Self::Q2_K | Self::Q3_K | Self::Q4_K | Self::Q5_K | Self::Q6_K => Some(256),
            Self::Other(_) => None,
        }
    }

    /// Exact byte size of one quantized block (`sizeof(block_*)`).
    pub const fn type_bytes(self) -> Option<usize> {
        match self {
            Self::F32 => Some(4),
            Self::F16 | Self::BF16 => Some(2),
            Self::Q4_0 => Some(18),
            Self::Q4_1 => Some(20),
            Self::Q5_0 => Some(22),
            Self::Q5_1 => Some(24),
            Self::Q8_0 => Some(34),
            Self::Q2_K => Some(84),
            Self::Q3_K => Some(110),
            Self::Q4_K => Some(144),
            Self::Q5_K => Some(176),
            Self::Q6_K => Some(210),
            Self::IQ4_NL => Some(18),
            Self::Other(_) => None,
        }
    }

    /// Exact byte length of one contiguous inner row (`ne0` elements).
    pub fn row_bytes(self, ne0: usize) -> Result<usize, FormatError> {
        let bs = self
            .block_size()
            .ok_or_else(|| FormatError::InvalidShape(format!("unsupported ggml_type {:?}", self)))?;
        let tb = self.type_bytes().unwrap();
        if !ne0.is_multiple_of(bs) {
            return Err(FormatError::InvalidShape(format!(
                "GGUF row dim {ne0} not divisible by {:?} block_size {bs}",
                self
            )));
        }
        (ne0 / bs)
            .checked_mul(tb)
            .ok_or_else(|| FormatError::InvalidShape("GGUF row_bytes overflow".into()))
    }

    /// Exact total byte length of a tensor with GGUF `dims` (`dims[0]` = inner `ne0`).
    pub fn tensor_bytes(self, dims: &[usize]) -> Result<usize, FormatError> {
        if dims.is_empty() {
            return Ok(0);
        }
        let rb = self.row_bytes(dims[0])?;
        let mut outer = 1usize;
        for &d in &dims[1..] {
            outer = outer
                .checked_mul(d)
                .ok_or_else(|| FormatError::InvalidShape("GGUF tensor dims overflow".into()))?;
        }
        rb.checked_mul(outer)
            .ok_or_else(|| FormatError::InvalidShape("GGUF tensor_bytes overflow".into()))
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q2_K => "Q2_K",
            Self::Q3_K => "Q3_K",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::IQ4_NL => "IQ4_NL",
            Self::BF16 => "BF16",
            Self::Other(_) => "OTHER",
        }
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U32(u32),
    I32(i32),
    F32(f32),
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    String(String),
    U32Array(Vec<u32>),
    I32Array(Vec<i32>),
    U64Array(Vec<u64>),
    I64Array(Vec<i64>),
    F32Array(Vec<f32>),
    BoolArray(Vec<bool>),
    StringArray(Vec<String>),
    ArrayLen(usize),
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    pub ggml_type: GgmlType,
    pub offset: u64,
}

pub struct GgufFile {
    mmap: Option<NativeMmap>,
    pub path: PathBuf,
    pub version: u32,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: BTreeMap<String, GgufTensorInfo>,
    pub data_offset: usize,
}

struct BinReader<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> BinReader<'a> {
    fn remaining(&self) -> usize {
        self.b.len().saturating_sub(self.i)
    }
    fn read_u8(&mut self) -> Result<u8, FormatError> {
        if self.i + 1 > self.b.len() {
            return Err(FormatError::InvalidHeader);
        }
        let v = self.b[self.i];
        self.i += 1;
        Ok(v)
    }
    fn read_u16(&mut self) -> Result<u16, FormatError> {
        if self.i + 2 > self.b.len() {
            return Err(FormatError::InvalidHeader);
        }
        let v = u16::from_le_bytes(self.b[self.i..self.i + 2].try_into().unwrap());
        self.i += 2;
        Ok(v)
    }
    fn read_u32(&mut self) -> Result<u32, FormatError> {
        if self.i + 4 > self.b.len() {
            return Err(FormatError::InvalidHeader);
        }
        let v = u32::from_le_bytes(self.b[self.i..self.i + 4].try_into().unwrap());
        self.i += 4;
        Ok(v)
    }
    fn read_u64(&mut self) -> Result<u64, FormatError> {
        if self.i + 8 > self.b.len() {
            return Err(FormatError::InvalidHeader);
        }
        let v = u64::from_le_bytes(self.b[self.i..self.i + 8].try_into().unwrap());
        self.i += 8;
        Ok(v)
    }
    fn read_string(&mut self) -> Result<String, FormatError> {
        let len_u64 = self.read_u64()?;
        if len_u64 > self.remaining() as u64 {
            return Err(FormatError::InvalidHeader);
        }
        let len = len_u64 as usize;
        let s = String::from_utf8_lossy(&self.b[self.i..self.i + len]).into_owned();
        self.i += len;
        Ok(s)
    }
    fn skip_string(&mut self) -> Result<(), FormatError> {
        let len_u64 = self.read_u64()?;
        if len_u64 > self.remaining() as u64 {
            return Err(FormatError::InvalidHeader);
        }
        self.i += len_u64 as usize;
        Ok(())
    }
    fn read_val(&mut self, vtype: u32, keep_large_arrays: bool) -> Result<GgufValue, FormatError> {
        match vtype {
            0 | 1 => Ok(GgufValue::U32(self.read_u8()? as u32)),
            2 | 3 => Ok(GgufValue::U32(self.read_u16()? as u32)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_u32()? as i32)),
            6 => Ok(GgufValue::F32(f32::from_bits(self.read_u32()?))),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::String(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let count_u64 = self.read_u64()?;
                let min_elem_bytes: u64 = match elem_type {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4..=6 => 4,
                    8 | 10 | 11 | 12 => 8,
                    9 => 12,
                    _ => return Err(FormatError::InvalidHeader),
                };
                if count_u64 > (self.remaining() as u64) / min_elem_bytes {
                    return Err(FormatError::InvalidHeader);
                }
                let count = count_u64 as usize;
                if !keep_large_arrays && count > 1024 {
                    for _ in 0..count {
                        if elem_type == 8 {
                            self.skip_string()?;
                        } else {
                            let _ = self.read_val(elem_type, false)?;
                        }
                    }
                    return Ok(GgufValue::ArrayLen(count));
                }
                match elem_type {
                    4 => {
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(self.read_u32()?);
                        }
                        Ok(GgufValue::U32Array(v))
                    }
                    5 => {
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(self.read_u32()? as i32);
                        }
                        Ok(GgufValue::I32Array(v))
                    }
                    6 => {
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(f32::from_bits(self.read_u32()?));
                        }
                        Ok(GgufValue::F32Array(v))
                    }
                    7 => {
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(self.read_u8()? != 0);
                        }
                        Ok(GgufValue::BoolArray(v))
                    }
                    8 => {
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(self.read_string()?);
                        }
                        Ok(GgufValue::StringArray(v))
                    }
                    10 => {
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(self.read_u64()?);
                        }
                        Ok(GgufValue::U64Array(v))
                    }
                    11 => {
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(self.read_u64()? as i64);
                        }
                        Ok(GgufValue::I64Array(v))
                    }
                    _ => {
                        for _ in 0..count {
                            let _ = self.read_val(elem_type, false)?;
                        }
                        Ok(GgufValue::ArrayLen(count))
                    }
                }
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_u64()? as i64)),
            12 => Ok(GgufValue::F64(f64::from_bits(self.read_u64()?))),
            _ => Err(FormatError::InvalidHeader),
        }
    }
}

type ParsedGgufHeader = (
    u32,
    BTreeMap<String, GgufValue>,
    BTreeMap<String, GgufTensorInfo>,
    usize,
);

fn parse_header_bytes(
    bytes: &[u8],
    keep_large_arrays: bool,
) -> Result<ParsedGgufHeader, FormatError> {
    if bytes.len() < 24 || bytes[0..4] != GGUF_MAGIC {
        return Err(FormatError::InvalidHeader);
    }
    let mut r = BinReader { b: bytes, i: 4 };
    let version = r.read_u32()?;
    if !(2..=3).contains(&version) {
        return Err(FormatError::InvalidHeader);
    }
    let tensor_count_u64 = r.read_u64()?;
    let kv_count_u64 = r.read_u64()?;
    // Guard against OOM on adversarial/fuzzed headers
    if kv_count_u64 > (r.remaining() as u64) / 12 || tensor_count_u64 > (r.remaining() as u64) / 24 {
        return Err(FormatError::InvalidHeader);
    }
    let tensor_count = tensor_count_u64 as usize;
    let kv_count = kv_count_u64 as usize;

    let mut metadata = BTreeMap::new();
    for _ in 0..kv_count {
        let key = r.read_string()?;
        let vtype = r.read_u32()?;
        let val = r.read_val(vtype, keep_large_arrays)?;
        metadata.insert(key, val);
    }

    let mut tensors = BTreeMap::new();
    for _ in 0..tensor_count {
        let name = r.read_string()?;
        let n_dims = r.read_u32()? as usize;
        if n_dims > 8 || (n_dims * 8) > r.remaining() {
            return Err(FormatError::InvalidHeader);
        }
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(r.read_u64()? as usize);
        }
        let ggml_type = GgmlType::from_u32(r.read_u32()?);
        let offset = r.read_u64()?;
        tensors.insert(
            name.clone(),
            GgufTensorInfo {
                name,
                dims,
                ggml_type,
                offset,
            },
        );
    }

    let alignment = match metadata.get("general.alignment") {
        Some(GgufValue::U32(a)) if *a > 0 && a.is_power_of_two() => *a as usize,
        _ => 32,
    };
    let data_offset = (r.i + alignment - 1) & !(alignment - 1);
    Ok((version, metadata, tensors, data_offset))
}

impl GgufFile {
    /// Open and mmap a `.gguf` file with full metadata (including tokenizer arrays) and tensor index.
    pub fn open(path: &Path) -> Result<Self, FormatError> {
        Self::open_with_options(path, true)
    }

    /// Open and mmap a `.gguf` file, optionally skipping large tokenizer arrays (`keep_large_arrays=false`)
    /// when loading weights only (cuts load time and host RAM when tokenizer is loaded separately).
    pub fn open_with_options(path: &Path, keep_large_arrays: bool) -> Result<Self, FormatError> {
        let file = File::open(path)?;
        let mmap = NativeMmap::map(file)?;
        let (version, metadata, tensors, data_offset) =
            parse_header_bytes(mmap.as_slice(), keep_large_arrays)?;
        Ok(Self {
            mmap: Some(mmap),
            path: path.to_path_buf(),
            version,
            metadata,
            tensors,
            data_offset,
        })
    }

    /// Lightweight header-only reader (reads up to 32 MiB prefix, no full-file mmap) for
    /// fast family detection and metadata inspection on arbitrarily large `.gguf` checkpoints.
    pub fn open_header_only(path: &Path, keep_large_arrays: bool) -> Result<Self, FormatError> {
        let mut f = File::open(path)?;
        let file_len = f.metadata()?.len() as usize;
        if file_len < 24 {
            return Err(FormatError::InvalidHeader);
        }
        // Grow read window up to 64 MiB (covers 250k+ vocab GGUF headers cleanly)
        let mut cap = file_len.min(16 * 1024 * 1024);
        loop {
            let mut buf = vec![0u8; cap];
            f.read_exact(&mut buf)?;
            match parse_header_bytes(&buf, keep_large_arrays) {
                Ok((version, metadata, tensors, data_offset)) => {
                    return Ok(Self {
                        mmap: None,
                        path: path.to_path_buf(),
                        version,
                        metadata,
                        tensors,
                        data_offset,
                    });
                }
                Err(FormatError::InvalidHeader) if cap < file_len && cap < 64 * 1024 * 1024 => {
                    use std::io::Seek;
                    f.seek(std::io::SeekFrom::Start(0))?;
                    cap = file_len.min(cap * 2);
                }
                Err(e) => return Err(e),
            }
        }
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        match self.metadata.get(key) {
            Some(GgufValue::String(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        match self.metadata.get(key) {
            Some(GgufValue::U32(v)) => Some(*v as u64),
            Some(GgufValue::I32(v)) if *v >= 0 => Some(*v as u64),
            Some(GgufValue::U64(v)) => Some(*v),
            Some(GgufValue::I64(v)) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn get_f64(&self, key: &str) -> Option<f64> {
        match self.metadata.get(key) {
            Some(GgufValue::F32(v)) => Some(*v as f64),
            Some(GgufValue::F64(v)) => Some(*v),
            Some(GgufValue::U32(v)) => Some(*v as f64),
            Some(GgufValue::I32(v)) => Some(*v as f64),
            Some(GgufValue::U64(v)) => Some(*v as f64),
            _ => None,
        }
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        match self.metadata.get(key) {
            Some(GgufValue::Bool(b)) => Some(*b),
            _ => None,
        }
    }

    pub fn get_u64_array(&self, key: &str) -> Option<Vec<u64>> {
        match self.metadata.get(key) {
            Some(GgufValue::U64Array(v)) => Some(v.clone()),
            Some(GgufValue::I64Array(v)) => Some(v.iter().map(|&x| x as u64).collect()),
            Some(GgufValue::U32Array(v)) => Some(v.iter().map(|&x| x as u64).collect()),
            Some(GgufValue::I32Array(v)) => Some(v.iter().map(|&x| x as u64).collect()),
            _ => None,
        }
    }

    pub fn get_i32_array(&self, key: &str) -> Option<&[i32]> {
        match self.metadata.get(key) {
            Some(GgufValue::I32Array(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn get_bool_array(&self, key: &str) -> Option<&[bool]> {
        match self.metadata.get(key) {
            Some(GgufValue::BoolArray(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn get_str_array(&self, key: &str) -> Option<&[String]> {
        match self.metadata.get(key) {
            Some(GgufValue::StringArray(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Return `(abs_file_offset, byte_len, ggml_type, dims)` for a tensor.
    pub fn tensor_loc(&self, name: &str) -> Result<(u64, usize, GgmlType, Vec<usize>), FormatError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| FormatError::InvalidShape(format!("missing GGUF tensor {name}")))?;
        let nbytes = info.ggml_type.tensor_bytes(&info.dims)?;
        let abs_off = (self.data_offset as u64)
            .checked_add(info.offset)
            .ok_or_else(|| FormatError::InvalidShape("GGUF tensor offset overflow".into()))?;
        Ok((abs_off, nbytes, info.ggml_type, info.dims.clone()))
    }

    /// Zero-copy raw byte slice for `name` (requires full `GgufFile::open` mmap).
    pub fn tensor_raw_bytes(&self, name: &str) -> Result<(&GgufTensorInfo, &[u8]), FormatError> {
        let mmap = self
            .mmap
            .as_ref()
            .ok_or_else(|| FormatError::InvalidShape("GgufFile opened header-only; no mmap".into()))?;
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| FormatError::InvalidShape(format!("missing GGUF tensor {name}")))?;
        let nbytes = info.ggml_type.tensor_bytes(&info.dims)?;
        let base = self.data_offset + info.offset as usize;
        let all = mmap.as_slice();
        if base + nbytes > all.len() {
            return Err(FormatError::InvalidShape(format!(
                "GGUF tensor {name} range [{base}..{}) exceeds file len {}",
                base + nbytes,
                all.len()
            )));
        }
        Ok((info, &all[base..base + nbytes]))
    }

    /// Stream-read and dequantize any supported GGUF tensor into `Vec<f32>`.
    pub fn read_as_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), FormatError> {
        let (info, raw) = self.tensor_raw_bytes(name)?;
        let numel: usize = info.dims.iter().product();
        let mut out = vec![0.0f32; numel];
        dequant_slice_to_f32(info.ggml_type, raw, &mut out)?;
        Ok((info.dims.clone(), out))
    }

    /// Stream-read and dequantize any supported GGUF tensor into `Vec<u16>` (BF16).
    pub fn read_as_bf16(&self, name: &str) -> Result<(Vec<usize>, Vec<u16>), FormatError> {
        let (info, raw) = self.tensor_raw_bytes(name)?;
        if info.ggml_type == GgmlType::BF16 {
            let out: Vec<u16> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            return Ok((info.dims.clone(), out));
        }
        let numel: usize = info.dims.iter().product();
        let mut f32s = vec![0.0f32; numel];
        dequant_slice_to_f32(info.ggml_type, raw, &mut f32s)?;
        let out: Vec<u16> = f32s.into_iter().map(f32_to_bf16).collect();
        Ok((info.dims.clone(), out))
    }
}

#[inline(always)]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Exact upstream `ggml` `Q8_0` (`32` elems / `34` bytes) dequantization into `out`.
pub fn dequant_q8_0_to_f32(raw: &[u8], out: &mut [f32]) {
    let n_blocks = out.len() / 32;
    for b in 0..n_blocks {
        let p = b * 34;
        let d = f16_to_f32(u16::from_le_bytes([raw[p], raw[p + 1]]));
        let dst = &mut out[b * 32..(b + 1) * 32];
        for j in 0..32 {
            dst[j] = d * ((raw[p + 2 + j] as i8) as f32);
        }
    }
}

/// Exact upstream `ggml` `IQ4_NL` (`32` elems / `18` bytes, split low/high halves) dequantization into `out`.
pub fn dequant_iq4_nl_to_f32(raw: &[u8], out: &mut [f32]) {
    let n_blocks = out.len() / 32;
    for b in 0..n_blocks {
        let p = b * 18;
        let d = f16_to_f32(u16::from_le_bytes([raw[p], raw[p + 1]]));
        let qs = &raw[p + 2..p + 18];
        let dst = &mut out[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let byte = qs[j];
            dst[j] = d * (KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32);
            dst[16 + j] = d * (KVALUES_IQ4NL[(byte >> 4) as usize] as f32);
        }
    }
}

/// Exact upstream `ggml` `Q4_0` (`32` elems / `18` bytes, split low/high halves) dequantization into `out`.
pub fn dequant_q4_0_to_f32(raw: &[u8], out: &mut [f32]) {
    let n_blocks = out.len() / 32;
    for b in 0..n_blocks {
        let p = b * 18;
        let d = f16_to_f32(u16::from_le_bytes([raw[p], raw[p + 1]]));
        let qs = &raw[p + 2..p + 18];
        let dst = &mut out[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let byte = qs[j];
            dst[j] = d * (((byte & 0x0F) as i32 - 8) as f32);
            dst[16 + j] = d * (((byte >> 4) as i32 - 8) as f32);
        }
    }
}

/// Exact upstream `ggml` `Q4_K` (`256` elems / `144` bytes) dequantization into `out`.
pub fn dequant_q4_k_to_f32(raw: &[u8], out: &mut [f32]) {
    let n_blocks = out.len() / 256;
    for b in 0..n_blocks {
        let p = b * 144;
        let d = f16_to_f32(u16::from_le_bytes([raw[p], raw[p + 1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([raw[p + 2], raw[p + 3]]));
        let scales = &raw[p + 4..p + 16];
        let qs = &raw[p + 16..p + 144];
        let dst = &mut out[b * 256..(b + 1) * 256];
        for c in 0..4 {
            let (sc1, m1) = get_scale_min_k4(2 * c, scales);
            let (sc2, m2) = get_scale_min_k4(2 * c + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            let q = &qs[32 * c..32 * (c + 1)];
            let base = 64 * c;
            for l in 0..32 {
                dst[base + l] = d1 * ((q[l] & 0x0F) as f32) - min1;
                dst[base + 32 + l] = d2 * ((q[l] >> 4) as f32) - min2;
            }
        }
    }
}

/// Exact upstream `ggml` `Q5_K` (`256` elems / `176` bytes) dequantization into `out`.
pub fn dequant_q5_k_to_f32(raw: &[u8], out: &mut [f32]) {
    let n_blocks = out.len() / 256;
    for b in 0..n_blocks {
        let p = b * 176;
        let d = f16_to_f32(u16::from_le_bytes([raw[p], raw[p + 1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([raw[p + 2], raw[p + 3]]));
        let scales = &raw[p + 4..p + 16];
        let qh = &raw[p + 16..p + 48];
        let qs = &raw[p + 48..p + 176];
        let dst = &mut out[b * 256..(b + 1) * 256];
        for c in 0..4 {
            let (sc1, m1) = get_scale_min_k4(2 * c, scales);
            let (sc2, m2) = get_scale_min_k4(2 * c + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            let u1 = 1u8 << (2 * c);
            let u2 = 1u8 << (2 * c + 1);
            let q = &qs[32 * c..32 * (c + 1)];
            let base = 64 * c;
            for l in 0..32 {
                let lo = (q[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                let hi = (q[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                dst[base + l] = d1 * (lo as f32) - min1;
                dst[base + 32 + l] = d2 * (hi as f32) - min2;
            }
        }
    }
}

/// Exact upstream `ggml` `Q6_K` (`256` elems / `210` bytes) dequantization into `out`.
pub fn dequant_q6_k_to_f32(raw: &[u8], out: &mut [f32]) {
    let n_blocks = out.len() / 256;
    for b in 0..n_blocks {
        let p = b * 210;
        let ql = &raw[p..p + 128];
        let qh = &raw[p + 128..p + 192];
        let sc = &raw[p + 192..p + 208];
        let d = f16_to_f32(u16::from_le_bytes([raw[p + 208], raw[p + 209]]));
        let dst = &mut out[b * 256..(b + 1) * 256];
        for n in 0..2 {
            let qlo = 64 * n;
            let qho = 32 * n;
            let sco = 8 * n;
            let yo = 128 * n;
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[qlo + l] & 0x0F) | ((qh[qho + l] & 3) << 4)) as i32) - 32;
                let q2 = (((ql[qlo + l + 32] & 0x0F) | (((qh[qho + l] >> 2) & 3) << 4)) as i32) - 32;
                let q3 = (((ql[qlo + l] >> 4) | (((qh[qho + l] >> 4) & 3) << 4)) as i32) - 32;
                let q4 = (((ql[qlo + l + 32] >> 4) | (((qh[qho + l] >> 6) & 3) << 4)) as i32) - 32;
                dst[yo + l] = d * ((sc[sco + is] as i8) as f32) * (q1 as f32);
                dst[yo + l + 32] = d * ((sc[sco + is + 2] as i8) as f32) * (q2 as f32);
                dst[yo + l + 64] = d * ((sc[sco + is + 4] as i8) as f32) * (q3 as f32);
                dst[yo + l + 96] = d * ((sc[sco + is + 6] as i8) as f32) * (q4 as f32);
            }
        }
    }
}

pub fn dequant_slice_to_f32(ty: GgmlType, raw: &[u8], out: &mut [f32]) -> Result<(), FormatError> {
    let need = ty.row_bytes(out.len())?;
    if raw.len() < need {
        return Err(FormatError::InvalidShape(format!(
            "GGUF dequant {:?} needs {need} B, got {}",
            ty,
            raw.len()
        )));
    }
    match ty {
        GgmlType::F32 => {
            for (dst, c) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*c);
            }
        }
        GgmlType::F16 => {
            for (dst, c) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                *dst = f16_to_f32(u16::from_le_bytes(*c));
            }
        }
        GgmlType::BF16 => {
            for (dst, c) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                *dst = bf16_to_f32(u16::from_le_bytes(*c));
            }
        }
        GgmlType::Q4_0 => dequant_q4_0_to_f32(raw, out),
        GgmlType::Q8_0 => dequant_q8_0_to_f32(raw, out),
        GgmlType::IQ4_NL => dequant_iq4_nl_to_f32(raw, out),
        GgmlType::Q4_K => dequant_q4_k_to_f32(raw, out),
        GgmlType::Q5_K => dequant_q5_k_to_f32(raw, out),
        GgmlType::Q6_K => dequant_q6_k_to_f32(raw, out),
        other => {
            return Err(FormatError::InvalidShape(format!(
                "GGUF ggml_type {other:?} not yet implemented"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn gguf_v3_parser_reads_metadata_and_q8_0_weights() {
        let tmp = std::env::temp_dir().join(format!("cocoon_test_model_{}.gguf", std::process::id()));
        {
            let mut f = File::create(&tmp).unwrap();
            f.write_all(&GGUF_MAGIC).unwrap();
            f.write_all(&3u32.to_le_bytes()).unwrap(); // v3
            f.write_all(&1u64.to_le_bytes()).unwrap(); // 1 tensor
            f.write_all(&1u64.to_le_bytes()).unwrap(); // 1 kv
            let k = b"general.architecture";
            let v = b"kimi_k3";
            f.write_all(&(k.len() as u64).to_le_bytes()).unwrap();
            f.write_all(k).unwrap();
            f.write_all(&8u32.to_le_bytes()).unwrap(); // string
            f.write_all(&(v.len() as u64).to_le_bytes()).unwrap();
            f.write_all(v).unwrap();
            let tn = b"blk.0.ffn_gate.0.weight";
            f.write_all(&(tn.len() as u64).to_le_bytes()).unwrap();
            f.write_all(tn).unwrap();
            f.write_all(&1u32.to_le_bytes()).unwrap();
            f.write_all(&32u64.to_le_bytes()).unwrap();
            f.write_all(&8u32.to_le_bytes()).unwrap(); // Q8_0
            f.write_all(&0u64.to_le_bytes()).unwrap();
            let pos = f.metadata().unwrap().len() as usize;
            let aligned = (pos + 31) & !31;
            f.write_all(&vec![0u8; aligned - pos]).unwrap();
            f.write_all(&0x3C00u16.to_le_bytes()).unwrap(); // f16 1.0
            let quants: Vec<u8> = (0u8..32u8).collect();
            f.write_all(&quants).unwrap();
        }

        let gguf = GgufFile::open(&tmp).unwrap();
        assert_eq!(gguf.version, 3);
        assert_eq!(gguf.get_str("general.architecture"), Some("kimi_k3"));
        let (dims, w) = gguf.read_as_bf16("blk.0.ffn_gate.0.weight").unwrap();
        assert_eq!(dims, vec![32]);
        assert!((crate::bf16_to_f32(w[7]) - 7.0).abs() < 1e-3);
        let hdr_only = GgufFile::open_header_only(&tmp, false).unwrap();
        assert_eq!(hdr_only.get_str("general.architecture"), Some("kimi_k3"));
        drop(gguf);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn gguf_kquant_and_iq4nl_dequant_exact_reference() {
        // 1. IQ4_NL: d = 0.5 (0x3800), byte 0 = 0xF0 (lo=0 -> -127, hi=15 -> +113)
        let mut iq4 = vec![0u8; 18];
        iq4[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        iq4[2] = 0xF0;
        let mut out32 = vec![0.0f32; 32];
        dequant_iq4_nl_to_f32(&iq4, &mut out32);
        assert!((out32[0] - (-63.5)).abs() < 1e-5);
        assert!((out32[16] - 56.5).abs() < 1e-5);

        // 2. Q4_K: d=1.0, dmin=0.5, sc[0]=2, m[0]=3, qs[0]=0x54 (lo=4, hi=5), sc[1]=1, m[1]=1
        let mut q4k = vec![0u8; 144];
        q4k[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        q4k[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        q4k[4] = 2; // sc0=2
        q4k[5] = 1; // sc1=1
        q4k[8] = 3; // m0=3
        q4k[9] = 1; // m1=1
        q4k[16] = 0x54;
        let mut out256 = vec![0.0f32; 256];
        dequant_q4_k_to_f32(&q4k, &mut out256);
        assert!((out256[0] - (2.0 * 4.0 - 1.5)).abs() < 1e-5);
        assert!((out256[32] - (1.0 * 5.0 - 0.5)).abs() < 1e-5);

        // 3. Q5_K: d=1.0, dmin=0.0, sc[0]=1, qh[0]=0x03 (both u1=1 and u2=2 set), qs[0]=0x21 (lo=1+16=17, hi=2+16=18)
        let mut q5k = vec![0u8; 176];
        q5k[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        q5k[4] = 1;
        q5k[5] = 1;
        q5k[16] = 0x03;
        q5k[48] = 0x21;
        dequant_q5_k_to_f32(&q5k, &mut out256);
        assert!((out256[0] - 17.0).abs() < 1e-5);
        assert!((out256[32] - 18.0).abs() < 1e-5);

        // 4. Q6_K: d=0.5, sc[0]=2, ql[0]=0x05, qh[0]=0x02 (bits 0..2 = 2 -> 2<<4 | 5 = 37 -> 37-32 = +5)
        let mut q6k = vec![0u8; 210];
        q6k[0] = 0x05;
        q6k[128] = 0x02;
        q6k[192] = 2u8;
        q6k[208..210].copy_from_slice(&0x3800u16.to_le_bytes());
        dequant_q6_k_to_f32(&q6k, &mut out256);
        assert!((out256[0] - 5.0).abs() < 1e-5);
    }

    #[test]
    fn w5_fuzz_gguf_header_parser_std_only_zero_panics() {
        let tmp = std::env::temp_dir().join(format!("cocoon_fuzz_gguf_{}.gguf", std::process::id()));
        let mut st = 0x660F_F022u64;
        let mut next = || -> u64 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            st
        };
        let mut huge_cnt = Vec::new();
        huge_cnt.extend_from_slice(b"GGUF");
        huge_cnt.extend_from_slice(&3u32.to_le_bytes());
        huge_cnt.extend_from_slice(&u64::MAX.to_le_bytes());
        huge_cnt.extend_from_slice(&u64::MAX.to_le_bytes());
        std::fs::write(&tmp, &huge_cnt).unwrap();
        assert!(GgufFile::open(&tmp).is_err());

        for _ in 0..256 {
            let len = (next() % 256) as usize;
            let mut buf = vec![0u8; len];
            for b in &mut buf {
                *b = (next() >> 32) as u8;
            }
            if len >= 8 && (next() & 1) == 0 {
                buf[0..4].copy_from_slice(b"GGUF");
                buf[4..8].copy_from_slice(&3u32.to_le_bytes());
            }
            std::fs::write(&tmp, &buf).unwrap();
            let _ = GgufFile::open(&tmp);
        }
        let _ = std::fs::remove_file(&tmp);
    }
}
