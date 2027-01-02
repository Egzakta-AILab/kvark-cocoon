//! Zero-dependency pure-Rust HuggingFace SafeTensors streaming parser.
//!
//! Format spec:
//! - Bytes `0..8`: little-endian `u64` JSON header byte length `N`.
//! - Bytes `8..8+N`: UTF-8 JSON mapping tensor names to `{"dtype": "...", "shape": [...], "data_offsets": [start, end]}`.
//! - Bytes `8+N..`: raw tensor data referenced by `[start, end)` relative to `8+N`.

use crate::{f32_to_bf16, FormatError, NativeMmap};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafeDtype {
    BF16,
    F16,
    F32,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    F8E4M3,
    F8E8M0,
}

impl SafeDtype {
    #[inline]
    pub fn elem_bytes(self) -> usize {
        match self {
            Self::I8 | Self::U8 | Self::F8E4M3 | Self::F8E8M0 => 1,
            Self::BF16 | Self::F16 | Self::I16 | Self::U16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::I64 => 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SafeTensorEntry {
    pub name: String,
    pub dtype: SafeDtype,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

/// Lightweight header-only SafeTensors shard reader (does NOT mmap multi-GB files).
/// Ideal for multi-shard checkpoints (e.g. 57 GB Qwen4 / Kvark-Sparkle-2.0) where only
/// selected tensors are streamed directly into VRAM/RAM or fetched via `pread`/`seek_read`.
pub struct SafeTensorsShard {
    pub path: std::path::PathBuf,
    pub data_base: u64,
    pub tensors: BTreeMap<String, SafeTensorEntry>,
}

impl SafeTensorsShard {
    pub fn open_header(path: &Path) -> Result<Self, FormatError> {
        use std::io::Read;
        let mut f = File::open(path)?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let hdr_len = u64::from_le_bytes(len_buf) as usize;
        if hdr_len > 256 * 1024 * 1024 {
            return Err(FormatError::InvalidHeader);
        }
        let mut hdr_bytes = vec![0u8; hdr_len];
        f.read_exact(&mut hdr_bytes)?;
        let hdr_str = std::str::from_utf8(&hdr_bytes).map_err(|_| FormatError::InvalidHeader)?;
        let tensors = parse_safetensors_header(hdr_str)?;
        Ok(Self {
            path: path.to_path_buf(),
            data_base: 8 + hdr_len as u64,
            tensors,
        })
    }

    /// Read raw bytes of a tensor using positional file I/O (thread-safe across shared `File`).
    pub fn read_raw_from_file(&self, file: &File, entry: &SafeTensorEntry) -> Result<Vec<u8>, FormatError> {
        let n = entry.end.saturating_sub(entry.start);
        let mut buf = vec![0u8; n];
        let off = self.data_base + entry.start as u64;
        read_exact_at_file(file, off, &mut buf)?;
        Ok(buf)
    }
}

/// Cross-platform thread-safe positional exact read (`pread` on Unix, `seek_read` on Windows).
pub fn read_exact_at_file(file: &File, mut offset: u64, mut dst: &mut [u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    use std::os::unix::fs::FileExt;
    #[cfg(windows)]
    use std::os::windows::fs::FileExt;
    while !dst.is_empty() {
        #[cfg(unix)]
        let n = file.read_at(dst, offset)?;
        #[cfg(windows)]
        let n = file.seek_read(dst, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF during positional read",
            ));
        }
        offset += n as u64;
        dst = &mut dst[n..];
    }
    Ok(())
}

/// Open a file bypassing the OS page cache (`FILE_FLAG_NO_BUFFERING` on Windows,
/// `O_DIRECT` on Linux) for honest cold-NVMe benchmarks and zero page-cache pollution.
pub fn open_file_direct(path: &Path) -> std::io::Result<File> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_NO_BUFFERING)
            .open(path)
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(target_arch = "aarch64")]
        const O_DIRECT: i32 = 0x10000;
        #[cfg(not(target_arch = "aarch64"))]
        const O_DIRECT: i32 = 0x4000;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_DIRECT)
            .open(path)
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        File::open(path)
    }
}

struct DirectBounceBuf {
    ptr: *mut u8,
    cap: usize,
}

impl DirectBounceBuf {
    fn new() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            cap: 0,
        }
    }

    fn ensure(&mut self, need: usize) -> &mut [u8] {
        let aligned = (need.max(4096) + 4095) & !4095;
        if aligned > self.cap {
            if !self.ptr.is_null() {
                unsafe {
                    std::alloc::dealloc(
                        self.ptr,
                        std::alloc::Layout::from_size_align_unchecked(self.cap, 4096),
                    );
                }
            }
            let layout = std::alloc::Layout::from_size_align(aligned, 4096)
                .expect("4096-byte aligned layout");
            let p = unsafe { std::alloc::alloc(layout) };
            assert!(!p.is_null(), "OOM allocating {aligned}-byte direct I/O bounce buffer");
            self.ptr = p;
            self.cap = aligned;
        }
        unsafe { std::slice::from_raw_parts_mut(self.ptr, aligned) }
    }
}

impl Drop for DirectBounceBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                std::alloc::dealloc(
                    self.ptr,
                    std::alloc::Layout::from_size_align_unchecked(self.cap, 4096),
                );
            }
            self.ptr = std::ptr::null_mut();
            self.cap = 0;
        }
    }
}

thread_local! {
    static DIRECT_BOUNCE: std::cell::RefCell<DirectBounceBuf> =
        std::cell::RefCell::new(DirectBounceBuf::new());
}

/// Thread-safe unbuffered positional read on a file opened via [`open_file_direct`].
/// Automatically aligns file offset, transfer size, and bounce memory to 4096-byte sectors.
pub fn read_exact_at_direct(file: &File, offset: u64, dst: &mut [u8]) -> std::io::Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    #[cfg(unix)]
    use std::os::unix::fs::FileExt;
    #[cfg(windows)]
    use std::os::windows::fs::FileExt;

    let aligned_off = offset & !4095u64;
    let head = (offset - aligned_off) as usize;
    let need_end = head + dst.len();
    let aligned_len = (need_end + 4095) & !4095usize;

    DIRECT_BOUNCE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let buf = guard.ensure(aligned_len);
        let mut got = 0usize;
        while got < need_end {
            let cur_off = aligned_off + got as u64;
            let rem = aligned_len - got;
            #[cfg(unix)]
            let n = file.read_at(&mut buf[got..got + rem], cur_off)?;
            #[cfg(windows)]
            let n = file.seek_read(&mut buf[got..got + rem], cur_off)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF during direct positional read",
                ));
            }
            got += n;
        }
        dst.copy_from_slice(&buf[head..need_end]);
        Ok(())
    })
}

/// Zero-copy memory-mapped SafeTensors reader.
pub struct SafeTensorsFile {
    mmap: NativeMmap,
    data_base: usize,
    pub tensors: BTreeMap<String, SafeTensorEntry>,
}

/// Convert IEEE-754 F16 bits (`u16`) to `f32`.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            // Subnormal f16
            let mut m = mant;
            let mut e = 127i32 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            f32::from_bits(sign | ((e as u32) << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

impl SafeTensorsFile {
    pub fn open(path: &Path) -> Result<Self, FormatError> {
        let file = File::open(path)?;
        let mmap = NativeMmap::map(file)?;
        let bytes = mmap.as_slice();
        if bytes.len() < 8 {
            return Err(FormatError::InvalidHeader);
        }
        let hdr_len_u64 = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let hdr_len = usize::try_from(hdr_len_u64).map_err(|_| FormatError::InvalidHeader)?;
        let data_base = 8usize.checked_add(hdr_len).ok_or(FormatError::InvalidHeader)?;
        if hdr_len > 256 * 1024 * 1024 || data_base > bytes.len() {
            return Err(FormatError::InvalidHeader);
        }
        let hdr_str = std::str::from_utf8(&bytes[8..data_base])
            .map_err(|_| FormatError::InvalidHeader)?;
        let tensors = parse_safetensors_header(hdr_str)?;
        Ok(Self {
            mmap,
            data_base,
            tensors,
        })
    }

    pub fn raw_bytes(&self, entry: &SafeTensorEntry) -> Result<&[u8], FormatError> {
        let s = self.data_base.checked_add(entry.start).ok_or(FormatError::InvalidHeader)?;
        let e = self.data_base.checked_add(entry.end).ok_or(FormatError::InvalidHeader)?;
        let all = self.mmap.as_slice();
        if e > all.len() || s > e {
            return Err(FormatError::InvalidHeader);
        }
        Ok(&all[s..e])
    }

    /// Stream-read any supported tensor (`BF16`, `F16`, `F32`) directly as BF16 `Vec<u16>`.
    pub fn read_as_bf16(&self, name: &str) -> Result<(Vec<usize>, Vec<u16>), FormatError> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| FormatError::InvalidShape(format!("missing tensor {name}")))?;
        let raw = self.raw_bytes(entry)?;
        let numel: usize = entry.shape.iter().product();
        let out = match entry.dtype {
            SafeDtype::BF16 => {
                if raw.len() != numel * 2 {
                    return Err(FormatError::InvalidShape("bf16 byte length mismatch".into()));
                }
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect()
            }
            SafeDtype::F16 => {
                if raw.len() != numel * 2 {
                    return Err(FormatError::InvalidShape("f16 byte length mismatch".into()));
                }
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f32_to_bf16(f16_to_f32(u16::from_le_bytes(*c))))
                    .collect()
            }
            SafeDtype::F32 => {
                if raw.len() != numel * 4 {
                    return Err(FormatError::InvalidShape("f32 byte length mismatch".into()));
                }
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32_to_bf16(f32::from_le_bytes(*c)))
                    .collect()
            }
            other => {
                return Err(FormatError::InvalidShape(format!(
                    "dtype {other:?} requires scale dequantization"
                )))
            }
        };
        Ok((entry.shape.clone(), out))
    }
}

const MAX_SAFETENSORS_JSON_DEPTH: usize = 64;

/// Minimal, strict, zero-dependency JSON parser for SafeTensors headers.
struct JsonCursor<'a> {
    s: &'a [u8],
    i: usize,
    depth: usize,
}

impl<'a> JsonCursor<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\n' | b'\r' | b'\t') {
            self.i += 1;
        }
    }

    fn expect(&mut self, ch: u8) -> Result<(), FormatError> {
        self.skip_ws();
        if self.i < self.s.len() && self.s[self.i] == ch {
            self.i += 1;
            Ok(())
        } else {
            Err(FormatError::InvalidHeader)
        }
    }

    fn parse_string(&mut self) -> Result<String, FormatError> {
        self.expect(b'"')?;
        let mut out = String::new();
        while self.i < self.s.len() {
            let b = self.s[self.i];
            self.i += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                if self.i >= self.s.len() {
                    return Err(FormatError::InvalidHeader);
                }
                let esc = self.s[self.i];
                self.i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    _ => out.push(esc as char),
                }
            } else {
                out.push(b as char);
            }
        }
        Err(FormatError::InvalidHeader)
    }

    fn parse_usize(&mut self) -> Result<usize, FormatError> {
        self.skip_ws();
        let start = self.i;
        while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
            self.i += 1;
        }
        if self.i == start {
            return Err(FormatError::InvalidHeader);
        }
        std::str::from_utf8(&self.s[start..self.i])
            .map_err(|_| FormatError::InvalidHeader)?
            .parse::<usize>()
            .map_err(|_| FormatError::InvalidHeader)
    }

    fn parse_usize_array(&mut self) -> Result<Vec<usize>, FormatError> {
        self.expect(b'[')?;
        let mut vals = Vec::new();
        self.skip_ws();
        if self.i < self.s.len() && self.s[self.i] == b']' {
            self.i += 1;
            return Ok(vals);
        }
        loop {
            vals.push(self.parse_usize()?);
            self.skip_ws();
            if self.i < self.s.len() && self.s[self.i] == b',' {
                self.i += 1;
            } else {
                self.expect(b']')?;
                return Ok(vals);
            }
        }
    }

    fn skip_value(&mut self) -> Result<(), FormatError> {
        self.skip_ws();
        if self.i >= self.s.len() {
            return Err(FormatError::InvalidHeader);
        }
        match self.s[self.i] {
            b'"' => {
                let _ = self.parse_string()?;
                Ok(())
            }
            b'{' => {
                if self.depth >= MAX_SAFETENSORS_JSON_DEPTH {
                    return Err(FormatError::InvalidHeader);
                }
                self.depth += 1;
                self.i += 1;
                self.skip_ws();
                if self.i < self.s.len() && self.s[self.i] == b'}' {
                    self.i += 1;
                    self.depth -= 1;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.expect(b':')?;
                    self.skip_value()?;
                    self.skip_ws();
                    if self.i < self.s.len() && self.s[self.i] == b',' {
                        self.i += 1;
                    } else {
                        self.expect(b'}')?;
                        self.depth -= 1;
                        return Ok(());
                    }
                }
            }
            b'[' => {
                if self.depth >= MAX_SAFETENSORS_JSON_DEPTH {
                    return Err(FormatError::InvalidHeader);
                }
                self.depth += 1;
                self.i += 1;
                self.skip_ws();
                if self.i < self.s.len() && self.s[self.i] == b']' {
                    self.i += 1;
                    self.depth -= 1;
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    self.skip_ws();
                    if self.i < self.s.len() && self.s[self.i] == b',' {
                        self.i += 1;
                    } else {
                        self.expect(b']')?;
                        self.depth -= 1;
                        return Ok(());
                    }
                }
            }
            _ => {
                while self.i < self.s.len()
                    && !matches!(self.s[self.i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t')
                {
                    self.i += 1;
                }
                Ok(())
            }
        }
    }
}

pub fn parse_safetensors_header(json: &str) -> Result<BTreeMap<String, SafeTensorEntry>, FormatError> {
    let mut cur = JsonCursor {
        s: json.as_bytes(),
        i: 0,
        depth: 0,
    };
    let mut map = BTreeMap::new();
    cur.expect(b'{')?;
    cur.skip_ws();
    if cur.i < cur.s.len() && cur.s[cur.i] == b'}' {
        return Ok(map);
    }
    loop {
        let name = cur.parse_string()?;
        cur.expect(b':')?;
        if name == "__metadata__" {
            cur.skip_value()?;
        } else {
            cur.expect(b'{')?;
            let mut dtype = None;
            let mut shape = Vec::new();
            let mut offsets = Vec::new();
            loop {
                let field = cur.parse_string()?;
                cur.expect(b':')?;
                match field.as_str() {
                    "dtype" => {
                        let d = cur.parse_string()?;
                        dtype = Some(match d.as_str() {
                            "BF16" => SafeDtype::BF16,
                            "F16" => SafeDtype::F16,
                            "F32" => SafeDtype::F32,
                            "I8" => SafeDtype::I8,
                            "U8" => SafeDtype::U8,
                            "I16" => SafeDtype::I16,
                            "U16" => SafeDtype::U16,
                            "I32" => SafeDtype::I32,
                            "U32" => SafeDtype::U32,
                            "I64" => SafeDtype::I64,
                            "F8_E4M3" => SafeDtype::F8E4M3,
                            "F8_E8M0" => SafeDtype::F8E8M0,
                            _ => return Err(FormatError::InvalidHeader),
                        });
                    }
                    "shape" => shape = cur.parse_usize_array()?,
                    "data_offsets" => offsets = cur.parse_usize_array()?,
                    _ => cur.skip_value()?,
                }
                cur.skip_ws();
                if cur.i < cur.s.len() && cur.s[cur.i] == b',' {
                    cur.i += 1;
                } else {
                    cur.expect(b'}')?;
                    break;
                }
            }
            if offsets.len() != 2 {
                return Err(FormatError::InvalidHeader);
            }
            map.insert(
                name.clone(),
                SafeTensorEntry {
                    name,
                    dtype: dtype.ok_or(FormatError::InvalidHeader)?,
                    shape,
                    start: offsets[0],
                    end: offsets[1],
                },
            );
        }
        cur.skip_ws();
        if cur.i < cur.s.len() && cur.s[cur.i] == b',' {
            cur.i += 1;
        } else {
            cur.expect(b'}')?;
            break;
        }
    }
    Ok(map)
}

/// Write a valid `.safetensors` file (used for unit testing & streaming converter verification).
pub fn write_safetensors_bf16(
    path: &Path,
    tensors: &[(&str, &[usize], &[u16])],
) -> Result<(), FormatError> {
    use std::io::{BufWriter, Write};
    let mut header = String::from("{");
    let mut offset = 0usize;
    for (idx, (name, shape, data)) in tensors.iter().enumerate() {
        if idx > 0 {
            header.push(',');
        }
        let bytes = data.len() * 2;
        let shape_str = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[{shape_str}],\"data_offsets\":[{offset},{}]}}",
            offset + bytes
        ));
        offset += bytes;
    }
    header.push('}');
    let hdr_bytes = header.as_bytes();
    let f = File::create(path)?;
    let mut w = BufWriter::new(f);
    w.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
    w.write_all(hdr_bytes)?;
    for (_, _, data) in tensors {
        for &b in *data {
            w.write_all(&b.to_le_bytes())?;
        }
    }
    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate_llm_bf16_weights;

    #[test]
    fn safetensors_roundtrip_parses_real_format_bit_exactly() {
        let w = generate_llm_bf16_weights(64, 128, 0.025, 11);
        let tmp = std::env::temp_dir().join("cocoon_test_st.safetensors");
        write_safetensors_bf16(&tmp, &[("model.layers.0.mlp.experts.0.gate_proj.weight", &[64, 128], &w)]).unwrap();
        let st = SafeTensorsFile::open(&tmp).unwrap();
        let (shape, read_back) = st
            .read_as_bf16("model.layers.0.mlp.experts.0.gate_proj.weight")
            .unwrap();
        assert_eq!(shape, vec![64, 128]);
        assert_eq!(read_back, w);
        drop(st);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn direct_io_unaligned_reads_match_buffered_bit_exactly() {
        let tmp = std::env::temp_dir().join("cocoon_test_direct_io.bin");
        // Non-sector-multiple length (11,337 bytes) to test mid-sector, multi-sector, and tail-EOF reads
        let payload: Vec<u8> = (0..11_337usize).map(|i| ((i * 131 + 17) & 0xFF) as u8).collect();
        std::fs::write(&tmp, &payload).unwrap();

        let f_dir = open_file_direct(&tmp).unwrap();
        for &(off, len) in &[(0usize, 128), (13, 257), (4090, 5000), (8192, 3145), (11_300, 37)] {
            let mut got = vec![0u8; len];
            read_exact_at_direct(&f_dir, off as u64, &mut got).unwrap();
            assert_eq!(got, &payload[off..off + len], "direct I/O mismatch at off={off} len={len}");
        }
        drop(f_dir);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn w5_fuzz_safetensors_header_parser_std_only_zero_panics() {
        // Adversarial deep nesting inside __metadata__ must fail cleanly (no stack overflow)
        let deep = format!(
            "{{\"__metadata__\":{}{}}}",
            "[".repeat(5000),
            "]".repeat(5000)
        );
        assert!(parse_safetensors_header(&deep).is_err());

        // Malicious u64::MAX header length file must fail cleanly (no OOM)
        let tmp = std::env::temp_dir().join(format!("cocoon_fuzz_st_{}.safetensors", std::process::id()));
        std::fs::write(&tmp, u64::MAX.to_le_bytes()).unwrap();
        assert!(SafeTensorsFile::open(&tmp).is_err());
        let _ = std::fs::remove_file(&tmp);

        let mut st = 0x5AFE_7E57u64;
        let mut next = || -> u64 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            st
        };
        let alphabet = b"{\"w\":{\"dtype\":\"BF16\",\"shape\":[1,2],\"data_offsets\":[0,4]},\"__metadata__\":[],}";
        for _ in 0..1000 {
            let len = (next() % 160) as usize;
            let mut s = String::with_capacity(len);
            for _ in 0..len {
                s.push(alphabet[(next() as usize) % alphabet.len()] as char);
            }
            let _ = parse_safetensors_header(&s);
        }
    }
}
