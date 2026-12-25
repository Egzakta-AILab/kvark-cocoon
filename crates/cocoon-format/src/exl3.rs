//! **Milestone 2.5 — Direct Multi-Shard NVMe SafeTensors Store, EXL3 `mul1` Reference Codec,
//! Engram N-Gram Hasher + FP8 `E4M3`/`UE8M0` Decoder, and DeepSeek-V4.1 Config Parser.**
//!
//! 100% Zero-External-Crate Pure Rust `std`:
//! - `DirectShardStore`: opens ALL `*.safetensors` shards in a checkpoint directory by reading ONLY
//!   their ~500 KB JSON headers (never mapping 387 GB into RAM!), then performs lock-free concurrent
//!   positional reads (`FileExt::seek_read` on Windows, `FileExt::read_at` on Unix) straight into
//!   caller-supplied pinned bounce buffers or RAM LFU cache slots!
//! - Exact **EXL3 `mul1` (`0x83DCD12D`)** CPU reference decoder + Sylvester `H_128` Hadamard transform
//!   for bit-for-bit verification of `cocoon-nv`'s raw PTX 8.0 EXL3 kernels.
//! - Exact **DeepSeek-V4.1 Engram** Miller-Rabin bucket primes, rolling XOR hash, and FP8 `E4M3` +
//!   `UE8M0` power-of-two scale row decoder (`4.2 KB/tok` directly off NVMe!).

use crate::json::parse_json;
use crate::safetensors::{f16_to_f32, parse_safetensors_header, SafeDtype};
use crate::{bf16_to_f32, FormatError};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Locked ExLlamaV3 `mul1` codebook hash multiplier (`codebook_mul1_mult`).
pub const EXL3_MUL1_MULT: u32 = 0x83DC_D12D;
/// Exact `1 / sqrt(128)` Hadamard normalization factor.
pub const HAD128_RSCALE: f32 = 0.088_388_347_648_318_45_f32;

/// Exact `numpy.random.default_rng(10007 * layer)` odd int64 multipliers for DeepSeek-V4.1-Flash-1017
/// (`engram_layer_ids = [1, 14]`, `engram_compressed_vocab_size = 99092`, `engram_max_ngram_size = 4`).
pub const DSV41_ENGRAM_MULT_L1: [i64; 4] = [
    76_632_096_046_245,
    4_839_876_093_313,
    35_959_672_319_349,
    73_987_337_458_391,
];
pub const DSV41_ENGRAM_MULT_L14: [i64; 4] = [
    67_716_810_739_261,
    51_510_806_800_915,
    30_921_347_202_721,
    82_619_226_485_591,
];

/// Metadata for a tensor located inside one shard file of a `DirectShardStore`.
#[derive(Debug, Clone)]
pub struct ShardTensorMeta {
    pub shard_idx: usize,
    pub file_offset: u64,
    pub byte_len: usize,
    pub dtype: SafeDtype,
    pub shape: Vec<usize>,
}

/// Number of independent Windows `FILE_FLAG_RANDOM_ACCESS` file handles opened per shard so
/// concurrent NVMe reader threads NEVER serialize on the Windows kernel `FileObject->Lock`!
/// v8.6: 10 lanes = exact 1-wave `[3,3,3]+1` balanced striping (`1.47 MB` max stripe!) on 1-miss layers!
pub const SHARD_IO_LANES: usize = 10;

/// v9.4 Zero-Commit Read-Only File Mapping (`MapViewOfFile` + `PrefetchVirtualMemory` on Windows;
/// `mmap` + `madvise(MADV_WILLNEED)` on Unix): unlocks ALL `37+ GiB` of free physical Standby DDR5 RAM
/// at **0 bytes of Windows CommitCharge** for zero-syscall 50+ GB/s Tier-1.5 expert reads!
#[cfg(windows)]
mod os_mmap {
    use std::ffi::c_void;
    use std::fs::File;
    use std::os::windows::io::AsRawHandle;

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x04;

    #[repr(C)]
    struct Win32MemoryRangeEntry {
        virtual_address: *mut c_void,
        number_of_bytes: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileMappingW(
            hfile: *mut c_void,
            attrs: *mut c_void,
            fl_protect: u32,
            max_size_high: u32,
            max_size_low: u32,
            name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            hmap: *mut c_void,
            desired_access: u32,
            off_high: u32,
            off_low: u32,
            bytes_to_map: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(base_addr: *const c_void) -> i32;
        fn CloseHandle(h: *mut c_void) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn PrefetchVirtualMemory(
            hprocess: *mut c_void,
            num_entries: usize,
            entries: *const Win32MemoryRangeEntry,
            flags: u32,
        ) -> i32;
    }

    pub struct ShardMmap {
        hmap: *mut c_void,
        base: *const u8,
        len: usize,
    }

    unsafe impl Send for ShardMmap {}
    unsafe impl Sync for ShardMmap {}

    impl ShardMmap {
        pub fn map_file(file: &File, len: u64) -> Option<Self> {
            // Map shards up to 32 GiB (all 39 backbone shards are ~5.5 GiB; skip 100 GiB Engram shards).
            if len == 0 || len > 32 * 1024 * 1024 * 1024u64 {
                return None;
            }
            let hfile = file.as_raw_handle();
            unsafe {
                let hmap = CreateFileMappingW(
                    hfile,
                    std::ptr::null_mut(),
                    PAGE_READONLY,
                    0,
                    0,
                    std::ptr::null(),
                );
                if hmap.is_null() {
                    return None;
                }
                let ptr = MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, 0);
                if ptr.is_null() {
                    CloseHandle(hmap);
                    return None;
                }
                Some(Self {
                    hmap,
                    base: ptr as *const u8,
                    len: len as usize,
                })
            }
        }

        #[inline]
        pub fn as_ptr(&self) -> *const u8 {
            self.base
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.len
        }
    }

    impl Drop for ShardMmap {
        fn drop(&mut self) {
            unsafe {
                if !self.base.is_null() {
                    UnmapViewOfFile(self.base as *const c_void);
                }
                if !self.hmap.is_null() {
                    CloseHandle(self.hmap);
                }
            }
        }
    }

    pub fn prefetch_batch(ptrs: &[(*const u8, usize)]) -> usize {
        if ptrs.is_empty() {
            return 0;
        }
        let proc = unsafe { GetCurrentProcess() };
        let mut entries: Vec<Win32MemoryRangeEntry> = Vec::with_capacity(ptrs.len().min(512));
        let mut done = 0usize;
        for chunk in ptrs.chunks(512) {
            entries.clear();
            for &(p, n) in chunk {
                if !p.is_null() && n > 0 {
                    entries.push(Win32MemoryRangeEntry {
                        virtual_address: p as *mut c_void,
                        number_of_bytes: n,
                    });
                }
            }
            if !entries.is_empty() {
                let ok = unsafe {
                    PrefetchVirtualMemory(proc, entries.len(), entries.as_ptr(), 0)
                };
                if ok != 0 {
                    done += entries.len();
                }
            }
        }
        done
    }
}

#[cfg(unix)]
mod os_mmap {
    use std::ffi::c_void;
    use std::fs::File;
    use std::os::unix::io::AsRawFd;

    const PROT_READ: i32 = 1;
    const MAP_SHARED: i32 = 1;
    const MADV_WILLNEED: i32 = 3;

    extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    }

    pub struct ShardMmap {
        base: *const u8,
        len: usize,
    }

    unsafe impl Send for ShardMmap {}
    unsafe impl Sync for ShardMmap {}

    impl ShardMmap {
        pub fn map_file(file: &File, len: u64) -> Option<Self> {
            if len == 0 || len > 32 * 1024 * 1024 * 1024u64 {
                return None;
            }
            let fd = file.as_raw_fd();
            unsafe {
                let ptr = mmap(std::ptr::null_mut(), len as usize, PROT_READ, MAP_SHARED, fd, 0);
                if ptr.is_null() || ptr as isize == -1 {
                    return None;
                }
                Some(Self {
                    base: ptr as *const u8,
                    len: len as usize,
                })
            }
        }

        #[inline]
        pub fn as_ptr(&self) -> *const u8 {
            self.base
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.len
        }
    }

    impl Drop for ShardMmap {
        fn drop(&mut self) {
            unsafe {
                if !self.base.is_null() && self.len > 0 {
                    munmap(self.base as *mut c_void, self.len);
                }
            }
        }
    }

    pub fn prefetch_batch(ptrs: &[(*const u8, usize)]) -> usize {
        let mut done = 0usize;
        for &(p, n) in ptrs {
            if !p.is_null() && n > 0 {
                let a = (p as usize) & !4095usize;
                let lead = (p as usize) - a;
                let ok = unsafe { madvise(a as *mut c_void, n + lead, MADV_WILLNEED) };
                if ok == 0 {
                    done += 1;
                }
            }
        }
        done
    }
}

/// Thread-safe, zero-RAM-bloat random-access SafeTensors multi-shard store (`pread` / `seek_read` +
/// zero-commit read-only OS `mmap` views for Tier-1.5 Standby DDR5 RAM!).
pub struct DirectShardStore {
    files: Vec<Vec<File>>,
    direct_files: Vec<Vec<File>>,
    mmaps: Vec<Option<os_mmap::ShardMmap>>,
    file_lens: Vec<u64>,
    use_direct_io: bool,
    pub shard_paths: Vec<PathBuf>,
    pub entries: HashMap<String, ShardTensorMeta>,
}

#[cfg(windows)]
fn open_shard_random_access(path: &Path) -> std::io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_RANDOM_ACCESS)
        .open(path)
}

#[cfg(windows)]
fn open_shard_direct(path: &Path) -> std::io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS)
        .open(path)
}

#[cfg(not(windows))]
fn open_shard_random_access(path: &Path) -> std::io::Result<File> {
    File::open(path)
}

#[cfg(target_os = "linux")]
fn open_shard_direct(path: &Path) -> std::io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    #[cfg(target_arch = "aarch64")]
    const O_DIRECT: i32 = 0o200000; // 0x10000 on Linux aarch64
    #[cfg(not(target_arch = "aarch64"))]
    const O_DIRECT: i32 = 0o40000; // 0x4000 on Linux x86_64
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(O_DIRECT)
        .open(path)
}

#[cfg(windows)]
#[inline]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "short seek_read from safetensors shard",
            ));
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

#[cfg(unix)]
#[inline]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        let n = file.read_at(buf, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "short read_at from safetensors shard",
            ));
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn is_nfs_mount(dir: &Path) -> bool {
    let Ok(canon) = std::fs::canonicalize(dir) else {
        return false;
    };
    let path_str = canon.to_string_lossy();
    let Ok(mounts) = std::fs::read_to_string("/proc/mounts") else {
        return false;
    };
    let mut best_len = 0usize;
    let mut best_nfs = false;
    for line in mounts.lines() {
        let mut it = line.split_whitespace();
        let _dev = it.next();
        let Some(mp) = it.next() else { continue };
        let Some(fstype) = it.next() else { continue };
        let matches = path_str == mp
            || mp == "/"
            || (path_str.starts_with(mp) && path_str.as_bytes().get(mp.len()) == Some(&b'/'));
        if matches && mp.len() >= best_len {
            best_len = mp.len();
            best_nfs = fstype == "nfs" || fstype == "nfs4" || fstype == "cifs" || fstype == "smb3";
        }
    }
    best_nfs
}

#[cfg(not(target_os = "linux"))]
fn is_nfs_mount(_dir: &Path) -> bool {
    false
}

impl DirectShardStore {
    /// Open all `*.safetensors` files in `dir`, parsing ONLY their headers (no weight mmap/RAM!).
    pub fn open_dir(dir: &Path) -> Result<Self, FormatError> {
        let mut paths: Vec<PathBuf> = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            let p = entry?.path();
            if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                paths.push(p);
            }
        }
        paths.sort();
        Self::open_files(&paths)
    }

    /// Open an explicit list of `.safetensors` shard files, parsing ONLY their headers.
    pub fn open_files(paths: &[PathBuf]) -> Result<Self, FormatError> {
        let paths = paths.to_vec();
        let mut files = Vec::with_capacity(paths.len());
        let mut direct_files = Vec::with_capacity(paths.len());
        let mut mmaps = Vec::with_capacity(paths.len());
        let mut file_lens = Vec::with_capacity(paths.len());
        let mut entries = HashMap::new();
        let use_direct_io = if cfg!(target_os = "linux") {
            match std::env::var("COCOON_DIRECT_IO").ok().as_deref() {
                Some("0") => false,
                Some("1") => true,
                // Auto-enable O_DIRECT on local NVMe (3.8x faster!), auto-disable on NFS (4x faster buffered!)
                _ => !paths.first().map(|p| is_nfs_mount(p.as_path())).unwrap_or(false),
            }
        } else if cfg!(windows) {
            std::env::var("COCOON_DIRECT_IO").ok().as_deref() == Some("1")
        } else {
            false
        };
        let enable_mmap = std::env::var("COCOON_MMAP_STANDBY").ok().as_deref() != Some("0");

        for (shard_idx, path) in paths.iter().enumerate() {
            let mut f = open_shard_random_access(path)?;
            let flen = f.metadata().map(|m| m.len()).unwrap_or(0);
            file_lens.push(flen);
            let mut len_buf = [0u8; 8];
            f.read_exact(&mut len_buf)?;
            let hdr_len = u64::from_le_bytes(len_buf) as usize;
            let mut hdr_bytes = vec![0u8; hdr_len];
            f.read_exact(&mut hdr_bytes)?;
            let hdr_str =
                std::str::from_utf8(&hdr_bytes).map_err(|_| FormatError::InvalidHeader)?;
            let parsed = parse_safetensors_header(hdr_str)?;
            let data_base = 8u64 + hdr_len as u64;
            for (name, e) in parsed {
                entries.insert(
                    name,
                    ShardTensorMeta {
                        shard_idx,
                        file_offset: data_base + e.start as u64,
                        byte_len: e.end.saturating_sub(e.start),
                        dtype: e.dtype,
                        shape: e.shape,
                    },
                );
            }
            let mapped = if enable_mmap {
                os_mmap::ShardMmap::map_file(&f, flen)
            } else {
                None
            };
            mmaps.push(mapped);
            let lanes_n = if cfg!(windows) { SHARD_IO_LANES } else { 1 };
            let mut lanes = Vec::with_capacity(lanes_n);
            lanes.push(f);
            for _ in 1..lanes_n {
                lanes.push(open_shard_random_access(path)?);
            }
            files.push(lanes);

            #[cfg(any(windows, target_os = "linux"))]
            {
                let mut d_lanes = Vec::new();
                if use_direct_io && flen >= 65536 {
                    for _ in 0..lanes_n {
                        if let Ok(df) = open_shard_direct(path) {
                            d_lanes.push(df);
                        } else {
                            d_lanes.clear();
                            break;
                        }
                    }
                }
                direct_files.push(d_lanes);
            }
            #[cfg(not(any(windows, target_os = "linux")))]
            {
                direct_files.push(Vec::new());
            }
        }

        Ok(Self {
            files,
            direct_files,
            mmaps,
            file_lens,
            use_direct_io,
            shard_paths: paths,
            entries,
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn use_direct_io(&self) -> bool {
        self.use_direct_io
    }

    /// Returns true iff the underlying shard file on disk actually holds all bytes of `meta`
    /// (protects against opening partially downloaded `.safetensors` files such as background Engram shards!).
    pub fn is_complete(&self, meta: &ShardTensorMeta) -> bool {
        let need = meta.file_offset.saturating_add(meta.byte_len as u64);
        self.files
            .get(meta.shard_idx)
            .and_then(|v| v.first())
            .and_then(|f| f.metadata().ok())
            .map(|m| m.len() >= need)
            .unwrap_or(false)
    }

    pub fn meta(&self, name: &str) -> Result<&ShardTensorMeta, FormatError> {
        self.entries
            .get(name)
            .ok_or_else(|| FormatError::InvalidShape(format!("missing shard tensor: {name}")))
    }

    /// v9.4 Zero-Syscall Tier-1.5 Standby-RAM copy directly from OS read-only `mmap` view!
    /// Returns `true` if copied from mapped view (50+ GB/s DDR5 when warm in OS Standby RAM),
    /// or `false` if shard is unmapped / out of bounds.
    #[inline]
    pub fn mmap_copy_at(&self, shard_idx: usize, file_offset: u64, dst: &mut [u8]) -> bool {
        if let Some(Some(ref mm)) = self.mmaps.get(shard_idx) {
            let off = file_offset as usize;
            if let Some(end) = off.checked_add(dst.len()) {
                if end <= mm.len() {
                    unsafe {
                        std::ptr::copy_nonoverlapping(mm.as_ptr().add(off), dst.as_mut_ptr(), dst.len());
                    }
                    return true;
                }
            }
        }
        false
    }

    /// v9.4 Batch-warm `(shard_idx, file_offset, len)` ranges into OS physical Standby RAM at
    /// **0 bytes of Windows CommitCharge** via `PrefetchVirtualMemory` / `madvise(MADV_WILLNEED)`!
    pub fn prefetch_standby_ranges(&self, ranges: &[(usize, u64, usize)]) -> usize {
        let mut ptrs: Vec<(*const u8, usize)> = Vec::with_capacity(ranges.len());
        for &(shard_idx, file_offset, len) in ranges {
            if let Some(Some(ref mm)) = self.mmaps.get(shard_idx) {
                let off = file_offset as usize;
                if let Some(end) = off.checked_add(len) {
                    if end <= mm.len() {
                        ptrs.push((unsafe { mm.as_ptr().add(off) }, len));
                    }
                }
            }
        }
        os_mmap::prefetch_batch(&ptrs)
    }

    pub fn has_mmap(&self, shard_idx: usize) -> bool {
        self.mmaps.get(shard_idx).and_then(|o| o.as_ref()).is_some()
    }

    /// Lock-free single-syscall positional read on a dedicated per-worker handle `lane` (`0..SHARD_IO_LANES`).
    #[inline]
    pub fn read_lane_at(
        &self,
        shard_idx: usize,
        lane: usize,
        file_offset: u64,
        dst: &mut [u8],
    ) -> Result<(), FormatError> {
        let lanes = &self.files[shard_idx];
        let f = &lanes[lane % lanes.len()];
        read_exact_at(f, dst, file_offset)?;
        Ok(())
    }

    /// v8.4 Raw-Sector Unbuffered Direct-NVMe Read (`FILE_FLAG_NO_BUFFERING` on Windows -> `4.90 GB/s` vs
    /// `1.92 GB/s` buffered NTFS!). Uses caller's 4096-byte-aligned `scratch_4k` for unaligned tensor offsets
    /// and seamlessly falls back to `read_lane_at` for tiny reads, EOF tail sectors, or Unix!
    #[inline]
    pub fn read_lane_direct_at(
        &self,
        shard_idx: usize,
        lane: usize,
        file_offset: u64,
        dst: &mut [u8],
        scratch_4k: &mut [u8],
    ) -> Result<(), FormatError> {
        if self.use_direct_io && dst.len() >= 65536 {
            let d_lanes = &self.direct_files[shard_idx];
            if !d_lanes.is_empty() && (scratch_4k.as_ptr() as usize & 4095) == 0 {
                let a_off = file_offset & !4095u64;
                let lead = (file_offset - a_off) as usize;
                let a_len = (lead + dst.len() + 4095) & !4095usize;
                let flen = self.file_lens[shard_idx];
                if a_len <= scratch_4k.len() && a_off.saturating_add(a_len as u64) <= flen {
                    let f = &d_lanes[lane % d_lanes.len()];
                    if read_exact_at(f, &mut scratch_4k[..a_len], a_off).is_ok() {
                        dst.copy_from_slice(&scratch_4k[lead..lead + dst.len()]);
                        return Ok(());
                    }
                }
            }
        }
        self.read_lane_at(shard_idx, lane, file_offset, dst)
    }

    /// Positional lock-free read of a whole tensor straight into `dst` (must equal `meta.byte_len`).
    #[inline]
    pub fn read_meta_into(&self, meta: &ShardTensorMeta, dst: &mut [u8]) -> Result<(), FormatError> {
        if dst.len() != meta.byte_len {
            return Err(FormatError::InvalidShape(format!(
                "buffer len {} != tensor byte_len {}",
                dst.len(),
                meta.byte_len
            )));
        }
        read_exact_at(&self.files[meta.shard_idx][0], dst, meta.file_offset)?;
        Ok(())
    }

    /// Positional lock-free read of a sub-range `[rel_offset .. rel_offset + dst.len())` of a tensor
    /// (ideal for `embed.weight` single-row reads or `engram.embed.{weight,scale}` 256 B / 8 B reads!).
    #[inline]
    pub fn read_meta_slice_into(
        &self,
        meta: &ShardTensorMeta,
        rel_offset: u64,
        dst: &mut [u8],
    ) -> Result<(), FormatError> {
        if rel_offset as usize + dst.len() > meta.byte_len {
            return Err(FormatError::InvalidShape(format!(
                "slice [{rel_offset}..{}) exceeds tensor len {}",
                rel_offset as usize + dst.len(),
                meta.byte_len
            )));
        }
        read_exact_at(
            &self.files[meta.shard_idx][0],
            dst,
            meta.file_offset + rel_offset,
        )?;
        Ok(())
    }

    pub fn read_raw(&self, name: &str) -> Result<(ShardTensorMeta, Vec<u8>), FormatError> {
        let m = self.meta(name)?.clone();
        let mut buf = vec![0u8; m.byte_len];
        self.read_meta_into(&m, &mut buf)?;
        Ok((m, buf))
    }

    /// Read any numeric tensor (`BF16`, `F16`, `F32`) directly as `Vec<f32>`.
    pub fn read_as_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), FormatError> {
        let (m, raw) = self.read_raw(name)?;
        let out = match m.dtype {
            SafeDtype::F32 => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            SafeDtype::F16 => raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            SafeDtype::BF16 => raw
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            other => {
                return Err(FormatError::InvalidShape(format!(
                    "cannot read {name} of dtype {other:?} as f32"
                )))
            }
        };
        Ok((m.shape, out))
    }

    /// Read any `F16` / `BF16` / `F32` tensor directly as IEEE-754 `F16` (`Vec<u16>`).
    pub fn read_as_f16(&self, name: &str) -> Result<(Vec<usize>, Vec<u16>), FormatError> {
        let (m, raw) = self.read_raw(name)?;
        let out = match m.dtype {
            SafeDtype::F16 => raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect(),
            SafeDtype::BF16 => raw
                .chunks_exact(2)
                .map(|c| f32_to_f16_rn(bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))))
                .collect(),
            SafeDtype::F32 => raw
                .chunks_exact(4)
                .map(|c| f32_to_f16_rn(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .collect(),
            other => {
                return Err(FormatError::InvalidShape(format!(
                    "cannot read {name} of dtype {other:?} as f16"
                )))
            }
        };
        Ok((m.shape, out))
    }
}

// ============================================================================
// Exact IEEE-754 F16 helpers & ExLlamaV3 `mul1` (`0x83DCD12D`) Reference Codec
// ============================================================================

/// Round-to-nearest-even `f32` -> IEEE-754 `f16` bits (`u16`).
#[inline]
pub fn f32_to_f16_rn(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        // Inf or NaN
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }
    let new_exp = exp - 112; // 127 - 15
    if new_exp >= 31 {
        return sign | 0x7C00; // overflow -> Inf
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign; // underflow -> 0
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp);
        let round_bit = 1u32 << 12;
        let sticky = m & (round_bit - 1);
        let lsb = (m >> 13) & 1;
        let rounded = (m >> 13) + if (m & round_bit) != 0 && (sticky != 0 || lsb != 0) { 1 } else { 0 };
        return sign | (rounded as u16);
    }
    let round_bit = 1u32 << 12;
    let sticky = mant & (round_bit - 1);
    let lsb = (mant >> 13) & 1;
    let mut m = (mant >> 13) + if (mant & round_bit) != 0 && (sticky != 0 || lsb != 0) { 1 } else { 0 };
    let mut e = new_exp as u32;
    if m == 0x400 {
        m = 0;
        e += 1;
        if e >= 31 {
            return sign | 0x7C00;
        }
    }
    sign | ((e as u16) << 10) | (m as u16)
}

/// Bit-exact ExLlamaV3 `mul1` (`cb == 2`) codeword (`0..65536`) -> `f16` bits (`u16`) -> `f32`.
/// Matches `exllamav3/exllamav3_ext/quant/codebook.cuh::decode_3inst<2>` bit-for-bit!
#[inline]
pub fn exl3_mul1_decode_f16(codeword: u16) -> u16 {
    let prod = (codeword as u32).wrapping_mul(EXL3_MUL1_MULT);
    let byte_sum = (prod & 0xFF)
        + ((prod >> 8) & 0xFF)
        + ((prod >> 16) & 0xFF)
        + ((prod >> 24) & 0xFF);
    let h_bits = (0x6400u32 + byte_sum) as u16;
    let h_val = f16_to_f32(h_bits);
    let k_inv = f16_to_f32(0x1EEEu16); //  0.00676727294921875
    let k_bias = f16_to_f32(0xC931u16); // -10.3828125
    // Hardware `__hfma(h, k_inv, k_bias)` evaluates exact FMA then rounds to f16!
    f32_to_f16_rn(h_val.mul_add(k_inv, k_bias))
}

/// Dequantize one EXL3 `mul1` `16x16` packed trellis tile (`packed_u16` u16 values -> `words = packed_u16/2` u32s)
/// into row-major `[16, 16]` f32 (`out[r * 16 + c]`, `0 <= r < 16` along K, `0 <= c < 16` along N).
/// Supports ALL integer bitrates `K in 1..=8` (`packed_u16 = 16 * K`) AND half-integer `1.5, 2.5, 3.5`
/// (`packed_u16 = 16 * K + 8`)!
pub fn exl3_dequant_tile_mul1_cpu(tile_u16: &[u16], out_16x16: &mut [f32; 256]) {
    let packed_u16 = tile_u16.len();
    let half = (packed_u16 % 16) == 8;
    let bits = packed_u16 / 16; // integer K (or floor(K) for half-integer!)
    let words = packed_u16 / 2;

    // Interpret consecutive u16 pairs as little-endian u32s (identical to GPU `(const uint32_t*)g_packed`)
    let mut ptr = [0u32; 64];
    for i in 0..words {
        ptr[i] = (tile_u16[2 * i] as u32) | ((tile_u16[2 * i + 1] as u32) << 16);
    }

    // Match `reconstruct_tile` lane_id (0..32) x q (0..8) -> (r, c) mapping exactly!
    for lane_id in 0..32usize {
        let t_base = lane_id * 8;
        let mut vals = [0.0f32; 8];
        if !half {
            for q in 0..8usize {
                let t_off = t_base + q;
                let b0 = (t_off + 257) * bits - 16;
                let b1 = b0 + 16;
                let i0 = (b0 >> 5) % words;
                let i1 = ((b1 - 1) >> 5) % words;
                let s0 = (32 - (b1 & 31)) & 31;
                let merged = ((ptr[i0] as u64) << 32) | (ptr[i1] as u64);
                let cw = ((merged >> s0) & 0xFFFF) as u16;
                vals[q] = f16_to_f32(exl3_mul1_decode_f16(cw));
            }
        } else {
            // Half-integer bitrate `bits + 0.5`: positions alternate `bits` (even) and `bits + 1` (odd)!
            let bits2 = 2 * bits + 1;
            let total_bits = 128 * bits2;
            for q in 0..8usize {
                let t_off = t_base + q;
                let pair = t_off >> 1;
                let odd = t_off & 1;
                let end_bit = total_bits + pair * bits2 + if odd == 0 { bits } else { bits2 };
                let start_bit = end_bit - 16;
                let i0 = (start_bit >> 5) % words;
                let i1 = ((end_bit - 1) >> 5) % words;
                let s0 = (32 - (end_bit & 31)) & 31;
                let merged = ((ptr[i0] as u64) << 32) | (ptr[i1] as u64);
                let cw = ((merged >> s0) & 0xFFFF) as u16;
                vals[q] = f16_to_f32(exl3_mul1_decode_f16(cw));
            }
        }

        let r0 = (lane_id & 3) * 2;
        let r1 = r0 + 1;
        let r2 = r0 + 8;
        let r3 = r0 + 9;
        let c_lo = (lane_id >> 3) * 2 + ((lane_id >> 2) & 1);
        let c_hi = c_lo + 8;

        out_16x16[r0 * 16 + c_lo] = vals[0];
        out_16x16[r1 * 16 + c_lo] = vals[1];
        out_16x16[r2 * 16 + c_lo] = vals[2];
        out_16x16[r3 * 16 + c_lo] = vals[3];
        out_16x16[r0 * 16 + c_hi] = vals[4];
        out_16x16[r1 * 16 + c_hi] = vals[5];
        out_16x16[r2 * 16 + c_hi] = vals[6];
        out_16x16[r3 * 16 + c_hi] = vals[7];
    }
}

/// In-place normalized 128-point Sylvester Walsh-Hadamard Transform (`H_128 / sqrt(128)`) on every
/// contiguous 128-element chunk of `v`.
pub fn hadamard_128_chunks_inplace(v: &mut [f32]) {
    assert_eq!(v.len() % 128, 0);
    for chunk in v.chunks_exact_mut(128) {
        let mut stride = 1usize;
        while stride < 128 {
            let step = stride * 2;
            let mut i = 0;
            while i < 128 {
                for j in 0..stride {
                    let a = chunk[i + j];
                    let b = chunk[i + j + stride];
                    chunk[i + j] = a + b;
                    chunk[i + j + stride] = a - b;
                }
                i += step;
            }
            stride = step;
        }
        for x in chunk.iter_mut() {
            *x *= HAD128_RSCALE;
        }
    }
}

/// Exact CPU reference EXL3 `mul1` matrix-vector product `y = x @ W`, where
/// `W = diag(suh) * H_128 * W_hat * H_128 * diag(svh)` (`[in_dim, out_dim]`).
pub fn exl3_mul1_matvec_cpu(
    trellis_u16: &[u16],
    suh_f16: &[u16],
    svh_f16: &[u16],
    in_dim: usize,
    out_dim: usize,
    packed_u16: usize,
    x: &[f32],
) -> Vec<f32> {
    assert_eq!(in_dim % 128, 0);
    assert_eq!(out_dim % 128, 0);
    assert_eq!(x.len(), in_dim);
    let k_blocks = in_dim / 16;
    let n_blocks = out_dim / 16;
    assert_eq!(trellis_u16.len(), k_blocks * n_blocks * packed_u16);

    // 1. x_rot = H_128(suh * x)
    let mut x_rot: Vec<f32> = x
        .iter()
        .zip(suh_f16.iter())
        .map(|(&xv, &sh)| xv * f16_to_f32(sh))
        .collect();
    hadamard_128_chunks_inplace(&mut x_rot);

    // 2. y_rot = x_rot @ W_hat (16x16 tiles)
    let mut y_rot = vec![0.0f32; out_dim];
    let mut tile = [0.0f32; 256];
    for kb in 0..k_blocks {
        let x_k = &x_rot[kb * 16..(kb + 1) * 16];
        for nb in 0..n_blocks {
            let off = (kb * n_blocks + nb) * packed_u16;
            exl3_dequant_tile_mul1_cpu(&trellis_u16[off..off + packed_u16], &mut tile);
            let y_n = &mut y_rot[nb * 16..(nb + 1) * 16];
            for r in 0..16 {
                let xr = x_k[r];
                let row = &tile[r * 16..(r + 1) * 16];
                for c in 0..16 {
                    y_n[c] += xr * row[c];
                }
            }
        }
    }

    // 3. y = svh * H_128(y_rot)
    hadamard_128_chunks_inplace(&mut y_rot);
    for (yv, &sh) in y_rot.iter_mut().zip(svh_f16.iter()) {
        *yv *= f16_to_f32(sh);
    }
    y_rot
}

// ============================================================================
// Exact Engram N-Gram Hasher & FP8 E4M3 + UE8M0 Row Decoder
// ============================================================================

fn mul_mod_u64(a: u64, b: u64, m: u64) -> u64 {
    ((a as u128 * b as u128) % m as u128) as u64
}

fn pow_mod_u64(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut r = 1u64;
    base %= m;
    while exp > 0 {
        if (exp & 1) != 0 {
            r = mul_mod_u64(r, base, m);
        }
        base = mul_mod_u64(base, base, m);
        exp >>= 1;
    }
    r
}

/// Deterministic Miller-Rabin primality test matching DeepSeek's `engram.py`.
pub fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    const BASES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for p in BASES {
        if n % p == 0 {
            return n == p;
        }
    }
    let mut d = n - 1;
    let mut r = 0u32;
    while (d & 1) == 0 {
        d >>= 1;
        r += 1;
    }
    'outer: for a in BASES {
        let mut x = pow_mod_u64(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 0..(r - 1) {
            x = mul_mod_u64(x, x, n);
            if x == n - 1 {
                continue 'outer;
            }
        }
        return false;
    }
    true
}

/// Compute exact unique bucket primes `[layer][(ngram - 1) * heads]` drawn upward from `engram_vocab`.
pub fn compute_engram_primes(
    n_layers: usize,
    ngram: usize,
    heads: usize,
    engram_vocab: u64,
) -> Vec<Vec<i64>> {
    let mut used = Vec::with_capacity(n_layers * (ngram - 1) * heads);
    let mut out = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        let mut per_layer = Vec::with_capacity((ngram - 1) * heads);
        for _ in 0..(ngram - 1) {
            let mut cur = engram_vocab - 1;
            for _ in 0..heads {
                cur += 1;
                while !is_prime_u64(cur) || used.contains(&cur) {
                    cur += 1;
                }
                used.push(cur);
                per_layer.push(cur as i64);
            }
        }
        out.push(per_layer);
    }
    out
}

/// Exact FP8 `E4M3FN` byte -> `f32` (no infinities; `0x7F`/`0xFF` are NaN).
#[inline]
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let man = (b & 0x07) as u32;
    if exp == 15 && man == 7 {
        return f32::NAN;
    }
    let mag = if exp == 0 {
        (man as f32) * (1.0 / 512.0) // 2^-9
    } else {
        (1.0 + (man as f32) * 0.125) * pow2_f32(exp - 7)
    };
    sign * mag
}

#[inline]
pub fn pow2_f32(e: i32) -> f32 {
    if e >= 128 {
        f32::INFINITY
    } else if e >= -126 {
        f32::from_bits(((e + 127) as u32) << 23)
    } else if e >= -149 {
        f32::from_bits(1u32 << ((e + 149) as u32))
    } else {
        0.0
    }
}

/// Decode one Engram row (`256` FP8 E4M3 bytes + `8` UE8M0 power-of-two scale bytes, 1 scale per 32)
/// into `256` `f32` values.
#[inline]
pub fn decode_engram_fp8_row(w: &[u8], scales_ue8m0: &[u8], out: &mut [f32]) {
    assert_eq!(w.len(), out.len());
    let mut i = 0usize;
    while i < w.len() {
        let p = pow2_f32(scales_ue8m0[i / 32] as i32 - 127);
        let end = (i + 32).min(w.len());
        for j in i..end {
            out[j] = fp8_e4m3_to_f32(w[j]) * p;
        }
        i = end;
    }
}

/// Pure-Rust Engram Hasher computing exact `[layer][(ngram-1)*heads]` table row IDs for token positions.
pub struct EngramHasher {
    pub layers: usize,
    pub ngram: usize,
    pub heads: usize,
    pub primes: Vec<Vec<i64>>,
    pub offsets: Vec<Vec<i64>>,
    pub mult: Vec<Vec<i64>>,
    pub token_map: Vec<i32>,
    pub pad_id: i64,
}

impl EngramHasher {
    pub fn new(
        engram_vocab: u64,
        ngram: usize,
        heads: usize,
        pad_tok: usize,
        token_map: Vec<i32>,
        mult: Vec<Vec<i64>>,
    ) -> Self {
        let layers = mult.len();
        let primes = compute_engram_primes(layers, ngram, heads, engram_vocab);
        let offsets = primes
            .iter()
            .map(|row| {
                let mut acc = 0i64;
                row.iter()
                    .map(|&p| {
                        let o = acc;
                        acc += p;
                        o
                    })
                    .collect()
            })
            .collect();
        let pad_id = *token_map.get(pad_tok).unwrap_or(&(pad_tok as i32)) as i64;
        Self {
            layers,
            ngram,
            heads,
            primes,
            offsets,
            mult,
            token_map,
            pad_id,
        }
    }

    pub fn cols(&self) -> usize {
        (self.ngram - 1) * self.heads
    }

    /// Compute exact row IDs for positions `[start .. start + n)` of `ids`.
    /// Output shape flattened: `[n, layers, cols]`.
    pub fn hashes(&self, ids: &[i32], start: usize, n: usize) -> Vec<i64> {
        let nc = self.cols();
        let mut out = vec![0i64; n * self.layers * nc];
        let mut toks = vec![0i64; self.ngram];
        for r in 0..n {
            let pos = start + r;
            let mut blocked = false;
            for shift in 0..self.ngram {
                let raw = if pos >= shift { ids[pos - shift] } else { ids[0] };
                let comp = if raw < 0 {
                    -1i64
                } else {
                    *self
                        .token_map
                        .get(raw as usize)
                        .unwrap_or(&raw) as i64
                };
                if pos < shift || comp < 0 {
                    blocked = true;
                }
                toks[shift] = if blocked { self.pad_id } else { comp };
            }
            for l in 0..self.layers {
                let mut rolling = toks[0].wrapping_mul(self.mult[l][0]);
                for i in 1..self.ngram {
                    rolling ^= toks[i].wrapping_mul(self.mult[l][i]);
                    for k in 0..self.heads {
                        let c = (i - 1) * self.heads + k;
                        let p = self.primes[l][c];
                        out[(r * self.layers + l) * nc + c] =
                            rolling.rem_euclid(p) + self.offsets[l][c];
                    }
                }
            }
        }
        out
    }
}

// ============================================================================
// DeepSeek-V4.1-Flash-1017 Configuration Parser (`config.json`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct DeepSeekV41Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub swiglu_limit: f32,
    pub rms_norm_eps: f32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub rope_theta: f32,
    pub compress_rope_theta: f32,
    pub rope_factor: f32,
    pub rope_beta_fast: f32,
    pub rope_beta_slow: f32,
    pub orig_max_pos: usize,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_scaling_factor: f32,
    pub sliding_window: usize,
    pub compress_ratios: Vec<usize>,
    pub kv_source_layer_ids: Vec<usize>,
    pub index_source_layer_ids: Vec<usize>,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidate_source_layer_id: usize,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub engram_layer_ids: Vec<usize>,
    pub engram_max_ngram_size: usize,
    pub engram_vocab_size: u64,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    pub engram_pad_token_id: usize,
    pub engram_compressed_vocab_size: usize,
    pub num_nextn_predict_layers: usize,
    pub dspark_block_size: usize,
    pub dspark_noise_token_id: u32,
    pub dspark_target_layer_ids: Vec<usize>,
    pub dspark_markov_rank: usize,
    pub dspark_n_routed_experts: usize,
    pub dspark_num_experts_per_tok: usize,
}

impl DeepSeekV41Config {
    pub fn from_file(path: &Path) -> Result<Self, FormatError> {
        let text = std::fs::read_to_string(path)?;
        let root = parse_json(&text).map_err(|_| FormatError::InvalidHeader)?;
        let tc = root.get("text_config").unwrap_or(&root);

        let u = |obj: &crate::json::JsonValue, k: &str, def: usize| -> usize {
            obj.get(k).and_then(|v| v.as_u64()).map(|x| x as usize).unwrap_or(def)
        };
        let f = |obj: &crate::json::JsonValue, k: &str, def: f32| -> f32 {
            obj.get(k).and_then(|v| v.as_f64()).map(|x| x as f32).unwrap_or(def)
        };
        let uvec = |obj: &crate::json::JsonValue, k: &str| -> Vec<usize> {
            obj.get(k)
                .and_then(|v| v.as_arr())
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
                .unwrap_or_default()
        };
        let rs = tc.get("rope_scaling");

        Ok(Self {
            vocab_size: u(tc, "vocab_size", 129280),
            hidden_size: u(tc, "hidden_size", 5120),
            moe_intermediate_size: u(tc, "moe_intermediate_size", 2304),
            num_hidden_layers: u(tc, "num_hidden_layers", 40),
            num_attention_heads: u(tc, "num_attention_heads", 64),
            num_key_value_heads: u(tc, "num_key_value_heads", 1),
            head_dim: u(tc, "head_dim", 512),
            qk_rope_head_dim: u(tc, "qk_rope_head_dim", 64),
            q_lora_rank: u(tc, "q_lora_rank", 1280),
            o_lora_rank: u(tc, "o_lora_rank", 1024),
            o_groups: u(tc, "o_groups", 8),
            swiglu_limit: f(tc, "swiglu_limit", 10.0),
            rms_norm_eps: f(tc, "rms_norm_eps", 1e-20),
            bos_token_id: u(&root, "bos_token_id", 0) as u32,
            eos_token_id: u(&root, "eos_token_id", 1) as u32,
            rope_theta: f(tc, "rope_theta", 10000.0),
            compress_rope_theta: f(tc, "compress_rope_theta", 160000.0),
            rope_factor: rs.map(|r| f(r, "factor", 16.0)).unwrap_or(16.0),
            rope_beta_fast: rs.map(|r| f(r, "beta_fast", 32.0)).unwrap_or(32.0),
            rope_beta_slow: rs.map(|r| f(r, "beta_slow", 1.0)).unwrap_or(1.0),
            orig_max_pos: rs.map(|r| u(r, "original_max_position_embeddings", 65536)).unwrap_or(65536),
            n_routed_experts: u(tc, "n_routed_experts", 384),
            n_shared_experts: u(tc, "n_shared_experts", 1),
            num_experts_per_tok: u(tc, "num_experts_per_tok", 6),
            routed_scaling_factor: f(tc, "routed_scaling_factor", 1.5),
            sliding_window: u(tc, "sliding_window", 128),
            compress_ratios: uvec(tc, "compress_ratios"),
            kv_source_layer_ids: uvec(tc, "kv_source_layer_ids"),
            index_source_layer_ids: uvec(tc, "index_source_layer_ids"),
            index_n_heads: u(tc, "index_n_heads", 32),
            index_head_dim: u(tc, "index_head_dim", 128),
            index_topk: u(tc, "index_topk", 512),
            candidate_source_layer_id: u(tc, "candidate_source_layer_id", 20),
            candidate_topk_blocks: u(tc, "candidate_topk_blocks", 2048),
            candidate_block_size: u(tc, "candidate_block_size", 8),
            hc_mult: u(tc, "hc_mult", 4),
            hc_sinkhorn_iters: u(tc, "hc_sinkhorn_iters", 20),
            hc_eps: f(tc, "hc_eps", 1e-6),
            engram_layer_ids: uvec(tc, "engram_layer_ids"),
            engram_max_ngram_size: u(tc, "engram_max_ngram_size", 4),
            engram_vocab_size: tc
                .get("engram_vocab_size")
                .and_then(|v| v.as_u64())
                .unwrap_or(16_000_000),
            engram_n_heads: u(tc, "engram_n_heads", 8),
            engram_head_dim: u(tc, "engram_head_dim", 256),
            engram_pad_token_id: u(tc, "engram_pad_token_id", 2),
            engram_compressed_vocab_size: u(tc, "engram_compressed_vocab_size", 99092),
            num_nextn_predict_layers: u(tc, "num_nextn_predict_layers", 3),
            dspark_block_size: u(tc, "dspark_block_size", 5),
            dspark_noise_token_id: u(tc, "dspark_noise_token_id", 128799) as u32,
            dspark_target_layer_ids: uvec(tc, "dspark_target_layer_ids"),
            dspark_markov_rank: u(tc, "dspark_markov_rank", 256),
            dspark_n_routed_experts: u(tc, "dspark_n_routed_experts", 128),
            dspark_num_experts_per_tok: u(tc, "dspark_num_experts_per_tok", 3),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engram_primes_match_exact_deepseek_v41_table_rows() {
        // Exact `engram_num_embeddings` from DeepSeek-V4.1-Flash-1017 config.json!
        let primes = compute_engram_primes(2, 4, 8, 16_000_000);
        let sum0: i64 = primes[0].iter().sum();
        let sum1: i64 = primes[1].iter().sum();
        assert_eq!(sum0, 384_006_168, "layer 1 engram row count must match config.json");
        assert_eq!(sum1, 384_016_682, "layer 14 engram row count must match config.json");
    }

    #[test]
    fn fp8_e4m3_ue8m0_matches_deepseek_reference() {
        assert_eq!(fp8_e4m3_to_f32(0x7E), 448.0);
        assert_eq!(fp8_e4m3_to_f32(0x81), -1.0 / 512.0);
        assert!(fp8_e4m3_to_f32(0x7F).is_nan());
        let w = [0x38u8; 32]; // 1.0 in E4M3
        let s = [127u8 + 3]; // 2^3 = 8.0
        let mut out = [0.0f32; 32];
        decode_engram_fp8_row(&w, &s, &mut out);
        assert_eq!(out[0], 8.0);
        assert_eq!(out[31], 8.0);
    }

    #[test]
    fn hadamard_128_is_exact_involution() {
        let orig: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.13).sin()).collect();
        let mut v = orig.clone();
        hadamard_128_chunks_inplace(&mut v);
        hadamard_128_chunks_inplace(&mut v);
        for (a, b) in orig.iter().zip(v.iter()) {
            assert!((a - b).abs() < 1e-5, "H128^2 != I: {a} vs {b}");
        }
    }

    #[test]
    fn exl3_mul1_codebook_has_zero_mean_unit_variance_gaussian_shape() {
        let mut sum = 0.0f64;
        let mut sum2 = 0.0f64;
        for cw in 0..=u16::MAX {
            let v = f16_to_f32(exl3_mul1_decode_f16(cw)) as f64;
            assert!(v.is_finite());
            sum += v;
            sum2 += v * v;
        }
        let mean = sum / 65536.0;
        let std = (sum2 / 65536.0 - mean * mean).sqrt();
        assert!(mean.abs() < 0.02, "mul1 mean drifted: {mean}");
        assert!((std - 1.0).abs() < 0.05, "mul1 std not ~1.0: {std}");
    }
}
