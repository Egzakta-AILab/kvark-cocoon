//! Zero-dependency pure-Rust GGUF v2/v3 streaming parser.
//!
//! Supports zero-copy `mmap` inspection of standard llama.cpp / HuggingFace `.gguf` checkpoints,
//! metadata KV extraction, and streaming dequantization (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`) to BF16
//! for direct ingestion into Cocoon's `.ccn` layered planar archive!

use crate::safetensors::f16_to_f32;
use crate::{f32_to_bf16, FormatError, NativeMmap};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q8_0,
    BF16,
    Other(u32),
}

impl GgmlType {
    fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            8 => Self::Q8_0,
            30 => Self::BF16,
            other => Self::Other(other),
        }
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U32(u32),
    I32(i32),
    F32(f32),
    U64(u64),
    Bool(bool),
    String(String),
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
    mmap: NativeMmap,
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
        let len = self.read_u64()? as usize;
        if self.i + len > self.b.len() {
            return Err(FormatError::InvalidHeader);
        }
        let s = String::from_utf8_lossy(&self.b[self.i..self.i + len]).into_owned();
        self.i += len;
        Ok(s)
    }
    fn read_val(&mut self, vtype: u32) -> Result<GgufValue, FormatError> {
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
                let count = self.read_u64()? as usize;
                for _ in 0..count {
                    let _ = self.read_val(elem_type)?;
                }
                Ok(GgufValue::ArrayLen(count))
            }
            10 | 11 | 12 => Ok(GgufValue::U64(self.read_u64()?)),
            _ => Err(FormatError::InvalidHeader),
        }
    }
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self, FormatError> {
        let file = File::open(path)?;
        let mmap = NativeMmap::map(file)?;
        let bytes = mmap.as_slice();
        if bytes.len() < 24 || bytes[0..4] != GGUF_MAGIC {
            return Err(FormatError::InvalidHeader);
        }
        let mut r = BinReader { b: bytes, i: 4 };
        let version = r.read_u32()?;
        if version < 2 || version > 3 {
            return Err(FormatError::InvalidHeader);
        }
        let tensor_count = r.read_u64()? as usize;
        let kv_count = r.read_u64()? as usize;

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = r.read_string()?;
            let vtype = r.read_u32()?;
            let val = r.read_val(vtype)?;
            metadata.insert(key, val);
        }

        let mut tensors = BTreeMap::new();
        for _ in 0..tensor_count {
            let name = r.read_string()?;
            let n_dims = r.read_u32()? as usize;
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
            Some(GgufValue::U32(a)) => *a as usize,
            _ => 32,
        };
        let data_offset = (r.i + alignment - 1) & !(alignment - 1);

        Ok(Self {
            mmap,
            version,
            metadata,
            tensors,
            data_offset,
        })
    }

    /// Stream-read and dequantize a GGUF tensor (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`) into BF16.
    pub fn read_as_bf16(&self, name: &str) -> Result<(Vec<usize>, Vec<u16>), FormatError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| FormatError::InvalidShape(format!("missing GGUF tensor {name}")))?;
        let numel: usize = info.dims.iter().product();
        let base = self.data_offset + info.offset as usize;
        let all = self.mmap.as_slice();

        let out = match info.ggml_type {
            GgmlType::BF16 => {
                let raw = &all[base..base + numel * 2];
                raw.chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect()
            }
            GgmlType::F16 => {
                let raw = &all[base..base + numel * 2];
                raw.chunks_exact(2)
                    .map(|c| f32_to_bf16(f16_to_f32(u16::from_le_bytes([c[0], c[1]]))))
                    .collect()
            }
            GgmlType::F32 => {
                let raw = &all[base..base + numel * 4];
                raw.chunks_exact(4)
                    .map(|c| f32_to_bf16(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                    .collect()
            }
            GgmlType::Q8_0 => {
                // Q8_0 block: 32 weights -> 2-byte f16 scale + 32 i8 quants = 34 bytes
                let n_blocks = numel / 32;
                let mut res = Vec::with_capacity(numel);
                let mut p = base;
                for _ in 0..n_blocks {
                    let scale = f16_to_f32(u16::from_le_bytes([all[p], all[p + 1]]));
                    for j in 0..32 {
                        let q = all[p + 2 + j] as i8;
                        res.push(f32_to_bf16(scale * (q as f32)));
                    }
                    p += 34;
                }
                res
            }
            GgmlType::Q4_0 => {
                // Q4_0 block: 32 weights -> 2-byte f16 scale + 16 packed bytes = 18 bytes
                let n_blocks = numel / 32;
                let mut res = Vec::with_capacity(numel);
                let mut p = base;
                for _ in 0..n_blocks {
                    let scale = f16_to_f32(u16::from_le_bytes([all[p], all[p + 1]]));
                    for j in 0..16 {
                        let byte = all[p + 2 + j];
                        let lo = ((byte & 0x0F) as i32 - 8) as f32;
                        let hi = ((byte >> 4) as i32 - 8) as f32;
                        res.push(f32_to_bf16(scale * lo));
                        res.push(f32_to_bf16(scale * hi));
                    }
                    p += 18;
                }
                res
            }
            GgmlType::Other(t) => {
                return Err(FormatError::InvalidShape(format!(
                    "GGUF ggml_type {t} not yet implemented in Milestone 1 converter"
                )))
            }
        };
        Ok((info.dims.clone(), out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn gguf_v3_parser_reads_metadata_and_q8_0_weights() {
        let tmp = std::env::temp_dir().join("cocoon_test_model.gguf");
        {
            let mut f = File::create(&tmp).unwrap();
            f.write_all(&GGUF_MAGIC).unwrap();
            f.write_all(&3u32.to_le_bytes()).unwrap(); // v3
            f.write_all(&1u64.to_le_bytes()).unwrap(); // 1 tensor
            f.write_all(&1u64.to_le_bytes()).unwrap(); // 1 kv
            // KV: "general.architecture" = "kimi_k3"
            let k = b"general.architecture";
            let v = b"kimi_k3";
            f.write_all(&(k.len() as u64).to_le_bytes()).unwrap();
            f.write_all(k).unwrap();
            f.write_all(&8u32.to_le_bytes()).unwrap(); // string
            f.write_all(&(v.len() as u64).to_le_bytes()).unwrap();
            f.write_all(v).unwrap();
            // Tensor: "blk.0.ffn_gate.0.weight", dims=[32], Q8_0, offset=0
            let tn = b"blk.0.ffn_gate.0.weight";
            f.write_all(&(tn.len() as u64).to_le_bytes()).unwrap();
            f.write_all(tn).unwrap();
            f.write_all(&1u32.to_le_bytes()).unwrap();
            f.write_all(&32u64.to_le_bytes()).unwrap();
            f.write_all(&8u32.to_le_bytes()).unwrap(); // Q8_0
            f.write_all(&0u64.to_le_bytes()).unwrap();
            // Pad to 32-byte alignment
            let pos = f.metadata().unwrap().len() as usize;
            let aligned = (pos + 31) & !31;
            f.write_all(&vec![0u8; aligned - pos]).unwrap();
            // Q8_0 block: scale = 1.0 in f16 (0x3C00), quants = 0..32
            f.write_all(&0x3C00u16.to_le_bytes()).unwrap();
            let quants: Vec<u8> = (0u8..32u8).collect();
            f.write_all(&quants).unwrap();
        }

        let gguf = GgufFile::open(&tmp).unwrap();
        assert_eq!(gguf.version, 3);
        match gguf.metadata.get("general.architecture") {
            Some(GgufValue::String(s)) => assert_eq!(s, "kimi_k3"),
            other => panic!("unexpected metadata: {other:?}"),
        }
        let (dims, w) = gguf.read_as_bf16("blk.0.ffn_gate.0.weight").unwrap();
        assert_eq!(dims, vec![32]);
        assert!((crate::bf16_to_f32(w[7]) - 7.0).abs() < 1e-3);
        drop(gguf);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn w5_fuzz_gguf_header_parser_std_only_zero_panics() {
        let tmp = std::env::temp_dir().join(format!("cocoon_fuzz_gguf_{}.gguf", std::process::id()));
        let mut st = 0x660F_F022u64;
        let mut next = || -> u64 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            st
        };
        // Adversarial headers: truncated, bad magic, huge tensor/kv counts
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
