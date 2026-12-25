//! Multi-Tensor `.ccn` Model Archive (`CcnModelConfig`, `CcnArchiveWriter`, `MmapCcnArchive`).
//!
//! Packs an entire MoE + Hybrid Attention Transformer (dense BF16 attention/routers +
//! Stratum A 2-bit skeletons + Stratum B bit-exact TCA-TBE routed experts) into one
//! 4 KB-aligned memory-mapped file for O(1)-RAM streaming across VRAM, RAM, and NVMe tiers.

use crate::{FormatError, NativeMmap, StratumATensor, TcaTbeTensor, CCN_ALIGN};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub const CCN_ARCHIVE_MAGIC: [u8; 8] = *b"CCN\x02MODL";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum AttentionKind {
    GqaRope = 0,
    HybridKdaMlaNope = 1,
}

/// Complete model architecture metadata stored in the `.ccn` archive header.
#[derive(Debug, Clone)]
pub struct CcnModelConfig {
    pub num_layers: u32,
    pub hidden_dim: u32,
    pub intermediate_dim: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub vocab_size: u32,
    pub attention_kind: AttentionKind,
    /// For hybrid models like Kimi K3.1: every `mla_every_n` layer is GQA/MLA; others are KDA!
    pub mla_every_n: u32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub eos_token_id: u32,
    pub bos_token_id: u32,
    pub qk_norm: bool,
    pub norm_topk_prob: bool,
    pub tie_word_embeddings: bool,
    pub max_position_embeddings: u32,
}

impl Default for CcnModelConfig {
    fn default() -> Self {
        Self {
            num_layers: 0,
            hidden_dim: 0,
            intermediate_dim: 0,
            num_heads: 0,
            num_kv_heads: 0,
            head_dim: 0,
            num_experts: 0,
            top_k: 0,
            vocab_size: 0,
            attention_kind: AttentionKind::GqaRope,
            mla_every_n: 1,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            eos_token_id: 0,
            bos_token_id: 0,
            qk_norm: false,
            norm_topk_prob: false,
            tie_word_embeddings: false,
            max_position_embeddings: 4096,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum EntryKind {
    DenseBf16 = 0,
    ExpertStratumA = 1,
    ExpertStratumB = 2,
}

#[derive(Debug, Clone)]
pub struct ArchiveEntry {
    pub name: String,
    pub kind: EntryKind,
    pub rows: u32,
    pub cols: u32,
    /// For Stratum B TCA-TBE: 64-bit Top-7 register exponent LUT.
    pub exp_lut_u64: u64,
    pub offset: u64,
    pub byte_len: u64,
    /// Sub-slice lengths within `[offset..offset+byte_len]` for multi-buffer tensors:
    /// - Stratum A: `[packed_bytes, scales_bytes, 0, 0]`
    /// - Stratum B: `[bitmaps_bytes, sm_u32_bytes, esc_off_bytes, escapes_bytes]`
    pub sub_lens: [u64; 4],
}

fn align_up(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

fn as_bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

/// Streaming writer that appends dense & expert strata to a 4 KB-aligned `.ccn` archive
/// without holding the full model in RAM!
pub struct CcnArchiveWriter {
    w: BufWriter<File>,
    config: CcnModelConfig,
    entries: Vec<ArchiveEntry>,
    pos: u64,
}

impl CcnArchiveWriter {
    pub fn create(path: &Path, config: CcnModelConfig) -> Result<Self, FormatError> {
        let f = File::create(path)?;
        let mut w = BufWriter::with_capacity(16 * 1024 * 1024, f);
        // Reserve 4 KB fixed superblock header (patched on `finish()`)
        w.write_all(&[0u8; CCN_ALIGN])?;
        Ok(Self {
            w,
            config,
            entries: Vec::new(),
            pos: CCN_ALIGN as u64,
        })
    }

    fn pad_to(&mut self, align: u64) -> Result<(), FormatError> {
        let target = align_up(self.pos, align);
        let pad = (target - self.pos) as usize;
        if pad > 0 {
            self.w.write_all(&vec![0u8; pad])?;
            self.pos = target;
        }
        Ok(())
    }

    pub fn add_dense_bf16(
        &mut self,
        name: impl Into<String>,
        rows: usize,
        cols: usize,
        data: &[u16],
    ) -> Result<(), FormatError> {
        self.pad_to(64)?;
        let off = self.pos;
        let bytes = as_bytes(data);
        self.w.write_all(bytes)?;
        self.pos += bytes.len() as u64;
        self.entries.push(ArchiveEntry {
            name: name.into(),
            kind: EntryKind::DenseBf16,
            rows: rows as u32,
            cols: cols as u32,
            exp_lut_u64: 0,
            offset: off,
            byte_len: bytes.len() as u64,
            sub_lens: [bytes.len() as u64, 0, 0, 0],
        });
        Ok(())
    }

    pub fn add_expert_stratum_a(
        &mut self,
        name: impl Into<String>,
        sa: &StratumATensor,
    ) -> Result<(), FormatError> {
        self.pad_to(64)?;
        let off = self.pos;
        let p = &sa.packed;
        let s = as_bytes(&sa.scales);
        self.w.write_all(p)?;
        self.w.write_all(s)?;
        let total = (p.len() + s.len()) as u64;
        self.pos += total;
        self.entries.push(ArchiveEntry {
            name: name.into(),
            kind: EntryKind::ExpertStratumA,
            rows: sa.rows as u32,
            cols: sa.cols as u32,
            exp_lut_u64: 0,
            offset: off,
            byte_len: total,
            sub_lens: [p.len() as u64, s.len() as u64, 0, 0],
        });
        Ok(())
    }

    pub fn add_expert_stratum_b(
        &mut self,
        name: impl Into<String>,
        sb: &TcaTbeTensor,
    ) -> Result<(), FormatError> {
        self.pad_to(64)?;
        let off = self.pos;
        let bm = as_bytes(&sb.bitmaps);
        let sm = as_bytes(&sb.sign_mant_u32);
        let eo = as_bytes(&sb.group_esc_offsets);
        let es = &sb.escapes;
        self.w.write_all(bm)?;
        self.w.write_all(sm)?;
        self.w.write_all(eo)?;
        self.w.write_all(es)?;
        let total = (bm.len() + sm.len() + eo.len() + es.len()) as u64;
        self.pos += total;
        self.entries.push(ArchiveEntry {
            name: name.into(),
            kind: EntryKind::ExpertStratumB,
            rows: sb.rows as u32,
            cols: sb.cols as u32,
            exp_lut_u64: sb.exp_lut_u64,
            offset: off,
            byte_len: total,
            sub_lens: [
                bm.len() as u64,
                sm.len() as u64,
                eo.len() as u64,
                es.len() as u64,
            ],
        });
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64, FormatError> {
        use std::io::{Seek, SeekFrom};
        self.pad_to(64)?;
        let dir_offset = self.pos;
        let mut dir_bytes = Vec::new();
        dir_bytes.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for e in &self.entries {
            let nb = e.name.as_bytes();
            dir_bytes.extend_from_slice(&(nb.len() as u32).to_le_bytes());
            dir_bytes.extend_from_slice(nb);
            dir_bytes.extend_from_slice(&(e.kind as u32).to_le_bytes());
            dir_bytes.extend_from_slice(&e.rows.to_le_bytes());
            dir_bytes.extend_from_slice(&e.cols.to_le_bytes());
            dir_bytes.extend_from_slice(&e.exp_lut_u64.to_le_bytes());
            dir_bytes.extend_from_slice(&e.offset.to_le_bytes());
            dir_bytes.extend_from_slice(&e.byte_len.to_le_bytes());
            for sl in e.sub_lens {
                dir_bytes.extend_from_slice(&sl.to_le_bytes());
            }
        }
        self.w.write_all(&dir_bytes)?;
        self.pos += dir_bytes.len() as u64;
        let total_size = self.pos;

        // Patch 4 KB superblock at offset 0
        fn put32(sb: &mut [u8], c: &mut usize, v: u32) {
            sb[*c..*c + 4].copy_from_slice(&v.to_le_bytes());
            *c += 4;
        }
        fn put64(sb: &mut [u8], c: &mut usize, v: u64) {
            sb[*c..*c + 8].copy_from_slice(&v.to_le_bytes());
            *c += 8;
        }
        let mut sb = [0u8; 128];
        sb[0..8].copy_from_slice(&CCN_ARCHIVE_MAGIC);
        let mut c = 8usize;
        put32(&mut sb, &mut c, self.config.num_layers);
        put32(&mut sb, &mut c, self.config.hidden_dim);
        put32(&mut sb, &mut c, self.config.intermediate_dim);
        put32(&mut sb, &mut c, self.config.num_heads);
        put32(&mut sb, &mut c, self.config.num_kv_heads);
        put32(&mut sb, &mut c, self.config.head_dim);
        put32(&mut sb, &mut c, self.config.num_experts);
        put32(&mut sb, &mut c, self.config.top_k);
        put32(&mut sb, &mut c, self.config.vocab_size);
        put32(&mut sb, &mut c, self.config.attention_kind as u32);
        put32(&mut sb, &mut c, self.config.mla_every_n);
        let flags: u32 = (self.config.qk_norm as u32)
            | ((self.config.norm_topk_prob as u32) << 1)
            | ((self.config.tie_word_embeddings as u32) << 2);
        put32(&mut sb, &mut c, flags);
        put64(&mut sb, &mut c, dir_offset);
        put64(&mut sb, &mut c, dir_bytes.len() as u64);
        // Extended model hyperparameters (offsets 72..96)
        put32(&mut sb, &mut c, self.config.rms_norm_eps.to_bits());
        put32(&mut sb, &mut c, self.config.rope_theta.to_bits());
        put32(&mut sb, &mut c, self.config.eos_token_id);
        put32(&mut sb, &mut c, self.config.bos_token_id);
        put32(&mut sb, &mut c, self.config.max_position_embeddings);

        self.w.flush()?;
        let mut file = self.w.into_inner().map_err(|e| e.into_error())?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&sb)?;
        file.flush()?;
        Ok(total_size)
    }
}

/// Zero-copy memory-mapped `.ccn` multi-tensor model archive.
pub struct MmapCcnArchive {
    mmap: NativeMmap,
    pub config: CcnModelConfig,
    pub entries: HashMap<String, ArchiveEntry>,
}

impl MmapCcnArchive {
    pub fn open(path: &Path) -> Result<Self, FormatError> {
        let f = File::open(path)?;
        let mmap = NativeMmap::map(f)?;
        let b = mmap.as_slice();
        if b.len() < CCN_ALIGN || b[0..8] != CCN_ARCHIVE_MAGIC {
            return Err(FormatError::InvalidHeader);
        }
        let get32 = |off: usize| u32::from_le_bytes(b[off..off + 4].try_into().unwrap());
        let get64 = |off: usize| u64::from_le_bytes(b[off..off + 8].try_into().unwrap());

        let flags = get32(52);
        let raw_eps = f32::from_bits(get32(72));
        let raw_theta = f32::from_bits(get32(76));
        let raw_max_pos = get32(88);
        let config = CcnModelConfig {
            num_layers: get32(8),
            hidden_dim: get32(12),
            intermediate_dim: get32(16),
            num_heads: get32(20),
            num_kv_heads: get32(24),
            head_dim: get32(28),
            num_experts: get32(32),
            top_k: get32(36),
            vocab_size: get32(40),
            attention_kind: if get32(44) == 1 {
                AttentionKind::HybridKdaMlaNope
            } else {
                AttentionKind::GqaRope
            },
            mla_every_n: get32(48),
            rms_norm_eps: if raw_eps > 0.0 { raw_eps } else { 1e-5 },
            rope_theta: if raw_theta > 0.0 { raw_theta } else { 10000.0 },
            eos_token_id: get32(80),
            bos_token_id: get32(84),
            qk_norm: (flags & 1) != 0,
            norm_topk_prob: (flags & 2) != 0,
            tie_word_embeddings: (flags & 4) != 0,
            max_position_embeddings: if raw_max_pos > 0 { raw_max_pos } else { 4096 },
        };
        let dir_offset = get64(56) as usize;
        let dir_len = get64(64) as usize;
        if dir_offset + dir_len > b.len() {
            return Err(FormatError::InvalidHeader);
        }

        let mut cur = dir_offset;
        let count = u32::from_le_bytes(b[cur..cur + 4].try_into().unwrap()) as usize;
        cur += 4;
        let mut entries = HashMap::with_capacity(count);
        for _ in 0..count {
            let nlen = u32::from_le_bytes(b[cur..cur + 4].try_into().unwrap()) as usize;
            cur += 4;
            let name = std::str::from_utf8(&b[cur..cur + nlen])
                .map_err(|_| FormatError::InvalidHeader)?
                .to_string();
            cur += nlen;
            let kind = match u32::from_le_bytes(b[cur..cur + 4].try_into().unwrap()) {
                0 => EntryKind::DenseBf16,
                1 => EntryKind::ExpertStratumA,
                2 => EntryKind::ExpertStratumB,
                _ => return Err(FormatError::InvalidHeader),
            };
            cur += 4;
            let rows = u32::from_le_bytes(b[cur..cur + 4].try_into().unwrap());
            let cols = u32::from_le_bytes(b[cur + 4..cur + 8].try_into().unwrap());
            let exp_lut_u64 = u64::from_le_bytes(b[cur + 8..cur + 16].try_into().unwrap());
            let offset = u64::from_le_bytes(b[cur + 16..cur + 24].try_into().unwrap());
            let byte_len = u64::from_le_bytes(b[cur + 24..cur + 32].try_into().unwrap());
            cur += 32;
            let mut sub_lens = [0u64; 4];
            for sl in &mut sub_lens {
                *sl = u64::from_le_bytes(b[cur..cur + 8].try_into().unwrap());
                cur += 8;
            }
            entries.insert(
                name.clone(),
                ArchiveEntry {
                    name,
                    kind,
                    rows,
                    cols,
                    exp_lut_u64,
                    offset,
                    byte_len,
                    sub_lens,
                },
            );
        }

        Ok(Self {
            mmap,
            config,
            entries,
        })
    }

    pub fn entry_bytes(&self, entry: &ArchiveEntry) -> &[u8] {
        let s = entry.offset as usize;
        let e = s + entry.byte_len as usize;
        &self.mmap.as_slice()[s..e]
    }

    pub fn raw_slice(&self) -> &[u8] {
        self.mmap.as_slice()
    }
}
