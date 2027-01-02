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

#![allow(
    clippy::doc_lazy_continuation,
    clippy::manual_clamp,
    clippy::manual_div_ceil,
    clippy::manual_range_contains,
    clippy::missing_safety_doc,
    clippy::needless_range_loop,
    clippy::needless_return,
    clippy::too_many_arguments,
    clippy::unnecessary_cast
)]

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
#[allow(clippy::excessive_precision)]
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
            // Wave-10b (Lean 4 Theorem 65): On 64-bit Unix, read-only `MAP_SHARED` maps directly
            // onto OS page cache with 0 anonymous RAM, covering 94.56 GiB Engram shards (0 pread syscalls!).
            let default_max_gib: u64 = if cfg!(target_pointer_width = "64") { 256 } else { 32 };
            let max_gib = std::env::var("COCOON_MMAP_MAX_GIB")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(default_max_gib)
                .clamp(1, 1024);
            let max_bytes = max_gib.saturating_mul(1024 * 1024 * 1024);
            if len == 0 || len > max_bytes {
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

#[cfg(target_os = "linux")]
fn open_shard_random_access(path: &Path) -> std::io::Result<File> {
    use std::os::unix::io::AsRawFd;
    extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    const POSIX_FADV_RANDOM: i32 = 1;
    let f = File::open(path)?;
    unsafe {
        let _ = posix_fadvise(f.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM);
    }
    Ok(f)
}

#[cfg(all(not(windows), not(target_os = "linux")))]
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

    /// Wave J-E1 (Lean 4 Spark Theorem 24.1): Drop clean Linux file page-cache pages across every
    /// open shard (`POSIX_FADV_DONTNEED`) so unified-memory GPUs (`GB10 121.69 GiB` UMA) allocate
    /// `d_vram_slab` and `PrefillDevCache` as contiguous 2 MiB hugepages with zero `kswapd` shattering.
    pub fn drop_page_cache(&self) {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            extern "C" {
                fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
            }
            const POSIX_FADV_DONTNEED: i32 = 4;
            for lanes in &self.files {
                if let Some(f) = lanes.first() {
                    unsafe {
                        let _ = posix_fadvise(f.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED);
                    }
                }
            }
        }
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

    /// Wave J-L1 (Lean 4 Spark Theorem 31.1): Buffered `POSIX_FADV_RANDOM` positional read followed
    /// immediately by `POSIX_FADV_DONTNEED` on the exact 4K-aligned span (`2.7x` faster median than
    /// `O_DIRECT` 16-par on DGX Spark NVMe, `6x` lower tail, `0 B` persistent OS page-cache growth!).
    #[inline]
    pub fn read_lane_at_dontneed(
        &self,
        shard_idx: usize,
        lane: usize,
        file_offset: u64,
        dst: &mut [u8],
    ) -> Result<(), FormatError> {
        let lanes = &self.files[shard_idx];
        let f = &lanes[lane % lanes.len()];
        read_exact_at(f, dst, file_offset)?;
        #[cfg(target_os = "linux")]
        if !dst.is_empty() {
            use std::os::unix::io::AsRawFd;
            extern "C" {
                fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
            }
            const POSIX_FADV_DONTNEED: i32 = 4;
            let a_off = (file_offset & !4095u64) as i64;
            let lead = (file_offset as usize) & 4095;
            let a_len = ((lead + dst.len() + 4095) & !4095usize) as i64;
            unsafe {
                let _ = posix_fadvise(f.as_raw_fd(), a_off, a_len, POSIX_FADV_DONTNEED);
            }
        }
        Ok(())
    }

    /// Wave J-M1 (Lean 4 Spark Theorem 32.1): Off-critical-path bulk `POSIX_FADV_DONTNEED`
    /// for one shard (`1` syscall every 256 decode tokens or once per prefill chunk instead of
    /// 48x/token inline inode-lock stalls -> kills 10.2 ms spikes while bounding OS cache <= 32 MiB!).
    #[inline]
    pub fn evict_shard_dontneed(&self, shard_idx: usize) {
        #[cfg(target_os = "linux")]
        if let Some(lanes) = self.files.get(shard_idx) {
            if let Some(f) = lanes.first() {
                use std::os::unix::io::AsRawFd;
                extern "C" {
                    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
                }
                const POSIX_FADV_DONTNEED: i32 = 4;
                unsafe {
                    let _ = posix_fadvise(f.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED);
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = shard_idx;
    }

    /// Wave J-N1 (Lean 4 Spark Theorem 33.1): True when `O_DIRECT` shard handles are open for direct NVMe `io_uring`.
    #[inline]
    pub fn has_direct_io(&self) -> bool {
        self.use_direct_io && self.direct_files.iter().any(|v| !v.is_empty())
    }

    /// Raw `O_DIRECT` fd for `shard_idx` on Linux (used by `UringDirectBatchReader`).
    #[cfg(target_os = "linux")]
    #[inline]
    pub fn direct_fd(&self, shard_idx: usize) -> Option<i32> {
        use std::os::unix::io::AsRawFd;
        self.direct_files
            .get(shard_idx)
            .and_then(|v| v.first())
            .map(|f| f.as_raw_fd())
    }

    /// Byte length of shard `shard_idx` on disk.
    #[inline]
    pub fn file_len(&self, shard_idx: usize) -> u64 {
        self.file_lens.get(shard_idx).copied().unwrap_or(0)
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

    /// Wave I-1 (Lean 4 Spark Theorem 19.1): 4K-aligned unbuffered `O_DIRECT` read for small
    /// random Engram weight rows (`256 B`) on local NVMe — bypasses Linux page cache & 128 KB
    /// readahead (`32x` less NVMe amplification, `0` kswapd reclaim stalls on 121.69 GiB UMA!).
    #[inline]
    pub fn read_lane_direct_small_at(
        &self,
        shard_idx: usize,
        lane: usize,
        file_offset: u64,
        dst: &mut [u8],
        scratch_4k: &mut [u8],
    ) -> Result<(), FormatError> {
        if self.use_direct_io && !dst.is_empty() {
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
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            SafeDtype::F16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            SafeDtype::BF16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_to_f32(u16::from_le_bytes(*c)))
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
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect(),
            SafeDtype::BF16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32_to_f16_rn(bf16_to_f32(u16::from_le_bytes(*c))))
                .collect(),
            SafeDtype::F32 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32_to_f16_rn(f32::from_le_bytes(*c)))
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
            for (q, val_slot) in vals.iter_mut().enumerate() {
                let t_off = t_base + q;
                let b0 = (t_off + 257) * bits - 16;
                let b1 = b0 + 16;
                let i0 = (b0 >> 5) % words;
                let i1 = ((b1 - 1) >> 5) % words;
                let s0 = (32 - (b1 & 31)) & 31;
                let merged = ((ptr[i0] as u64) << 32) | (ptr[i1] as u64);
                let cw = ((merged >> s0) & 0xFFFF) as u16;
                *val_slot = f16_to_f32(exl3_mul1_decode_f16(cw));
            }
        } else {
            // Half-integer bitrate `bits + 0.5`: positions alternate `bits` (even) and `bits + 1` (odd)!
            let bits2 = 2 * bits + 1;
            let total_bits = 128 * bits2;
            for (q, val_slot) in vals.iter_mut().enumerate() {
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
                *val_slot = f16_to_f32(exl3_mul1_decode_f16(cw));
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
    for chunk in v.as_chunks_mut::<128>().0 {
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
// High-Throughput AVX-512 / AVX2+FMA+F16C Batched EXL3 `mul1` CPU Engine
// ============================================================================

/// Precomputed bit-extraction plan for all 32 EXL3 warp-lanes (`g in 0..4, c in 0..8`),
/// matching `ptx_dsv41_halfint.rs` and `exl3_dequant_tile_mul1_cpu` bit-for-bit across
/// every integer and half-integer bitrate (`1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0`).
#[derive(Clone, Copy, Debug)]
pub struct Exl3TileBitPlan {
    pub packed_u16: usize,
    pub words: usize,
    pub r8: u32,
    pub r9: u32,
    pub i0: [u8; 32],
    pub i1: [u8; 32],
    pub i2: [u8; 32],
    pub s: [u8; 32],
}

impl Exl3TileBitPlan {
    pub fn new(packed_u16: usize) -> Self {
        debug_assert!(
            packed_u16 >= 16 && packed_u16 <= 96 && (packed_u16 & 7) == 0,
            "unsupported EXL3 packed_u16={packed_u16}"
        );
        let words = packed_u16 / 2;
        let bits = (packed_u16 >> 4) as u32;
        let is_half = (packed_u16 & 8) != 0;
        let r8 = bits;
        let r9 = if is_half { bits + 1 } else { bits };
        let mut i0 = [0u8; 32];
        let mut i1 = [0u8; 32];
        let mut i2 = [0u8; 32];
        let mut s = [0u8; 32];
        for g in 0..4usize {
            for c in 0..8usize {
                let lane = (c * 4 + g) as u32;
                let start_bit = if is_half {
                    (128 + lane * 4) * (2 * bits + 1) + bits - 16
                } else {
                    (lane * 8 + 257) * bits - 16
                };
                let w0 = ((start_bit >> 5) as usize) % words;
                let w1 = if w0 + 1 >= words { 0 } else { w0 + 1 };
                let w2 = if w1 + 1 >= words { 0 } else { w1 + 1 };
                let idx = g * 8 + c;
                i0[idx] = w0 as u8;
                i1[idx] = w1 as u8;
                i2[idx] = w2 as u8;
                s[idx] = (start_bit & 31) as u8;
            }
        }
        Self {
            packed_u16,
            words,
            r8,
            r9,
            i0,
            i1,
            i2,
            s,
        }
    }
}

/// Exact shared IEEE-754 `exp(z)` for `z in [-87.0, 87.0]` matching `ptx_dsv41_exact.rs`
/// instruction-for-instruction (`0-ULP` CPU == GPU bit-for-bit identity, `< 1 ULP` vs true `exp`).
#[inline(always)]
fn exp_f32_exact_core(z: f32) -> f32 {
    const LOG2E: f32 = f32::from_bits(0x3FB8_AA3B);
    const NEG_LN2_HI: f32 = f32::from_bits(0xBF31_7200);
    const NEG_LN2_LO: f32 = f32::from_bits(0xB5BF_BE8E);
    const C6: f32 = f32::from_bits(0x3AB6_0B61);
    const C5: f32 = f32::from_bits(0x3C08_8889);
    const C4: f32 = f32::from_bits(0x3D2A_AAAB);
    const C3: f32 = f32::from_bits(0x3E2A_AAAB);
    const C2: f32 = f32::from_bits(0x3F00_0000);
    let kf = (z * LOG2E).round_ties_even();
    let ki = kf as i32;
    let r = kf.mul_add(NEG_LN2_HI, z);
    let r = kf.mul_add(NEG_LN2_LO, r);
    let p = r.mul_add(C6, C5);
    let p = r.mul_add(p, C4);
    let p = r.mul_add(p, C3);
    let p = r.mul_add(p, C2);
    let p = r.mul_add(p, 1.0f32);
    let p = r.mul_add(p, 1.0f32);
    let scale = f32::from_bits(((ki + 127) as u32) << 23);
    p * scale
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
#[inline]
unsafe fn dsv41_clamped_swiglu_f32_fma(g: f32, u: f32, limit: f32) -> f32 {
    let gc = g.min(limit);
    let uc = u.max(-limit).min(limit);
    let z = (-gc).max(-87.0f32).min(87.0f32);
    let e = exp_f32_exact_core(z);
    let sig = 1.0f32 / (e + 1.0f32);
    (gc * sig) * uc
}

/// Canonical Clamped SwiGLU matching `dsv41_had128_post_swiglu_pre_exact_grouped_f32` (`0-ULP` CPU==GPU!):
/// `g' = min(g, limit)`, `u' = clamp(u, -limit, limit)`, `out = (g' * sigmoid(g')) * u'`.
#[inline(always)]
pub fn dsv41_clamped_swiglu_f32(g: f32, u: f32, limit: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("fma") {
        return unsafe { dsv41_clamped_swiglu_f32_fma(g, u, limit) };
    }
    let gc = g.min(limit);
    let uc = u.max(-limit).min(limit);
    let z = (-gc).max(-87.0f32).min(87.0f32);
    let e = exp_f32_exact_core(z);
    let sig = 1.0f32 / (e + 1.0f32);
    (gc * sig) * uc
}

/// Returns `true` iff this CPU will execute `exl3_mul1_strip_matmat_cpu_raw` for `packed_u16`
/// through the algebraic `EXACT-I14` SIMD kernel (AVX-512 VBMI2+VNNI or AVX2 `VPMADDWD`) that is
/// `0-ULP` bit-identical to `ptx_dsv41_exact.rs` (`dsv41_exl3_exact_{dual_,}grouped_f32`).
#[inline]
pub fn exl3_cpu_uses_exact_vnni(packed_u16: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !(16..=64).contains(&packed_u16) || (packed_u16 & 7) != 0 {
            return false;
        }
        let has_avx512_exact = std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vbmi2")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c");
        let has_avx2_exact = std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c");
        return has_avx512_exact || has_avx2_exact;
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = packed_u16;
        false
    }
}

/// 0-ULP IEEE-754 hardware F16C (`vcvtph2ps`) dual `suh1`/`suh3` scaling for 128-element chunks.
#[inline]
pub unsafe fn exl3_scale_f16_dual_128(
    x_src: *const f32,
    suh1_le: *const u8,
    suh3_le: *const u8,
    dst1: *mut f32,
    dst2: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c") {
        exl3_scale_f16_dual_128_f16c(x_src, suh1_le, suh3_le, dst1, dst2);
        return;
    }
    for c in 0..128usize {
        let xv = *x_src.add(c);
        let h1 = u16::from_le_bytes([*suh1_le.add(c * 2), *suh1_le.add(c * 2 + 1)]);
        let h3 = u16::from_le_bytes([*suh3_le.add(c * 2), *suh3_le.add(c * 2 + 1)]);
        *dst1.add(c) = xv * f16_to_f32(h1);
        *dst2.add(c) = xv * f16_to_f32(h3);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn exl3_scale_f16_dual_128_f16c(
    x_src: *const f32,
    suh1_le: *const u8,
    suh3_le: *const u8,
    dst1: *mut f32,
    dst2: *mut f32,
) {
    use std::arch::x86_64::*;
    let mut c = 0usize;
    while c < 128 {
        let xv = _mm256_loadu_ps(x_src.add(c));
        let h1 = _mm_loadu_si128(suh1_le.add(c * 2) as *const __m128i);
        let h3 = _mm_loadu_si128(suh3_le.add(c * 2) as *const __m128i);
        _mm256_storeu_ps(dst1.add(c), _mm256_mul_ps(xv, _mm256_cvtph_ps(h1)));
        _mm256_storeu_ps(dst2.add(c), _mm256_mul_ps(xv, _mm256_cvtph_ps(h3)));
        c += 8;
    }
}

/// 0-ULP IEEE-754 hardware F16C (`vcvtph2ps`) `svh1`/`svh3` + ClampedSwiGLU + `suh2` for 128-element chunks.
#[inline]
pub unsafe fn exl3_swiglu_f16_128(
    g_src: *const f32,
    u_src: *const f32,
    svh1_le: *const u8,
    svh3_le: *const u8,
    suh2_le: *const u8,
    dst: *mut f32,
    limit: f32,
) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c") {
        exl3_swiglu_f16_128_f16c(g_src, u_src, svh1_le, svh3_le, suh2_le, dst, limit);
        return;
    }
    for c in 0..128usize {
        let hs1 = u16::from_le_bytes([*svh1_le.add(c * 2), *svh1_le.add(c * 2 + 1)]);
        let hs3 = u16::from_le_bytes([*svh3_le.add(c * 2), *svh3_le.add(c * 2 + 1)]);
        let hu2 = u16::from_le_bytes([*suh2_le.add(c * 2), *suh2_le.add(c * 2 + 1)]);
        let gv = *g_src.add(c) * f16_to_f32(hs1);
        let uv = *u_src.add(c) * f16_to_f32(hs3);
        *dst.add(c) = dsv41_clamped_swiglu_f32(gv, uv, limit) * f16_to_f32(hu2);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn exl3_swiglu_f16_128_f16c(
    g_src: *const f32,
    u_src: *const f32,
    svh1_le: *const u8,
    svh3_le: *const u8,
    suh2_le: *const u8,
    dst: *mut f32,
    limit: f32,
) {
    use std::arch::x86_64::*;
    let mut gv_buf = [0.0f32; 8];
    let mut uv_buf = [0.0f32; 8];
    let mut hu2_buf = [0.0f32; 8];
    let mut c = 0usize;
    while c < 128 {
        let g = _mm256_loadu_ps(g_src.add(c));
        let u = _mm256_loadu_ps(u_src.add(c));
        let s1 = _mm256_cvtph_ps(_mm_loadu_si128(svh1_le.add(c * 2) as *const __m128i));
        let s3 = _mm256_cvtph_ps(_mm_loadu_si128(svh3_le.add(c * 2) as *const __m128i));
        let s2 = _mm256_cvtph_ps(_mm_loadu_si128(suh2_le.add(c * 2) as *const __m128i));
        _mm256_storeu_ps(gv_buf.as_mut_ptr(), _mm256_mul_ps(g, s1));
        _mm256_storeu_ps(uv_buf.as_mut_ptr(), _mm256_mul_ps(u, s3));
        _mm256_storeu_ps(hu2_buf.as_mut_ptr(), s2);
        for i in 0..8usize {
            *dst.add(c + i) = dsv41_clamped_swiglu_f32(gv_buf[i], uv_buf[i], limit) * hu2_buf[i];
        }
        c += 8;
    }
}

/// 0-ULP IEEE-754 hardware F16C (`vcvtph2ps`) `y * (svh2 * rw_sc)` scatter for 128-element chunks.
#[inline]
pub unsafe fn exl3_scale_f16_scatter_128(
    y_src: *const f32,
    svh2_le: *const u8,
    dst: *mut f32,
    rw_sc: f32,
) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c") {
        exl3_scale_f16_scatter_128_f16c(y_src, svh2_le, dst, rw_sc);
        return;
    }
    for c in 0..128usize {
        let hs2 = u16::from_le_bytes([*svh2_le.add(c * 2), *svh2_le.add(c * 2 + 1)]);
        *dst.add(c) = *y_src.add(c) * (f16_to_f32(hs2) * rw_sc);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn exl3_scale_f16_scatter_128_f16c(
    y_src: *const f32,
    svh2_le: *const u8,
    dst: *mut f32,
    rw_sc: f32,
) {
    use std::arch::x86_64::*;
    let v_rw = _mm256_set1_ps(rw_sc);
    let mut c = 0usize;
    while c < 128 {
        let yv = _mm256_loadu_ps(y_src.add(c));
        let hs = _mm256_cvtph_ps(_mm_loadu_si128(svh2_le.add(c * 2) as *const __m128i));
        let sc = _mm256_mul_ps(hs, v_rw);
        _mm256_storeu_ps(dst.add(c), _mm256_mul_ps(yv, sc));
        c += 8;
    }
}

/// Round every element of `v` through IEEE-754 `f16` (round-to-nearest-even),
/// matching the GPU Tensor Core `cvt.rn.f16x2.f32` activation conversion.
#[inline]
pub fn round_f32_to_f16_inplace(v: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c") {
        unsafe {
            round_f32_to_f16_inplace_f16c(v);
        }
        return;
    }
    for x in v.iter_mut() {
        *x = f16_to_f32(f32_to_f16_rn(*x));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn round_f32_to_f16_inplace_f16c(v: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = v.len();
    let ptr = v.as_mut_ptr();
    let mut i = 0usize;
    let lim = len & !7;
    while i < lim {
        let x = _mm256_loadu_ps(ptr.add(i));
        let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(x);
        let xr = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(ptr.add(i), xr);
        i += 8;
    }
    while i < len {
        *ptr.add(i) = f16_to_f32(f32_to_f16_rn(*ptr.add(i)));
        i += 1;
    }
}

/// Fast SIMD-accelerated in-place normalized 128-point Sylvester Walsh-Hadamard Transform.
/// Matches `hadamard_128_chunks_inplace` in exact stage order (`stride = 1, 2, 4, 8, 16, 32, 64`).
#[inline]
pub fn hadamard_128_chunks_inplace_fast(v: &mut [f32]) {
    debug_assert_eq!(v.len() % 128, 0);
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        unsafe {
            hadamard_128_chunks_inplace_avx2(v);
        }
        return;
    }
    hadamard_128_chunks_inplace(v);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hadamard_128_chunks_inplace_avx2(v: &mut [f32]) {
    use std::arch::x86_64::*;
    let rscale = _mm256_set1_ps(HAD128_RSCALE);
    let sign_alt = _mm256_setr_ps(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
    let mut base = 0usize;
    let ptr = v.as_mut_ptr();
    while base < v.len() {
        let p = ptr.add(base);
        // Load all 16 x 8-float vectors into registers and run stages 1, 2, 4 locally!
        let mut r = [_mm256_setzero_ps(); 16];
        for i in 0..16 {
            let x = _mm256_loadu_ps(p.add(i * 8));
            // Stage 1 (stride=1): [a+b, a-b, c+d, c-d, ...]
            let x_even = _mm256_moveldup_ps(x);
            let x_odd = _mm256_movehdup_ps(x);
            let s1 = _mm256_add_ps(x_even, _mm256_mul_ps(x_odd, sign_alt));
            // Stage 2 (stride=2): pairs of 2
            let lo2 = _mm256_shuffle_ps::<0x44>(s1, s1); // [0,1,0,1, 4,5,4,5]
            let hi2 = _mm256_shuffle_ps::<0xEE>(s1, s1); // [2,3,2,3, 6,7,6,7]
            let sign2 = _mm256_setr_ps(1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0);
            let s2 = _mm256_add_ps(lo2, _mm256_mul_ps(hi2, sign2));
            // Stage 4 (stride=4): 128-bit lane butterfly
            let lo4 = _mm256_permute2f128_ps::<0x00>(s2, s2);
            let hi4 = _mm256_permute2f128_ps::<0x11>(s2, s2);
            let sign4 = _mm256_setr_ps(1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0);
            r[i] = _mm256_add_ps(lo4, _mm256_mul_ps(hi4, sign4));
        }
        // Stage 8 (stride=1 vector)
        for i in (0..16).step_by(2) {
            let a = r[i];
            let b = r[i + 1];
            r[i] = _mm256_add_ps(a, b);
            r[i + 1] = _mm256_sub_ps(a, b);
        }
        // Stage 16 (stride=2 vectors)
        for i in (0..16).step_by(4) {
            for j in 0..2 {
                let a = r[i + j];
                let b = r[i + j + 2];
                r[i + j] = _mm256_add_ps(a, b);
                r[i + j + 2] = _mm256_sub_ps(a, b);
            }
        }
        // Stage 32 (stride=4 vectors)
        for i in (0..16).step_by(8) {
            for j in 0..4 {
                let a = r[i + j];
                let b = r[i + j + 4];
                r[i + j] = _mm256_add_ps(a, b);
                r[i + j + 4] = _mm256_sub_ps(a, b);
            }
        }
        // Stage 64 (stride=8 vectors) + normalize by 1/sqrt(128)
        for j in 0..8 {
            let a = r[j];
            let b = r[j + 8];
            _mm256_storeu_ps(p.add(j * 8), _mm256_mul_ps(_mm256_add_ps(a, b), rscale));
            _mm256_storeu_ps(p.add((j + 8) * 8), _mm256_mul_ps(_mm256_sub_ps(a, b), rscale));
        }
        base += 128;
    }
}

/// Fast SIMD-accelerated in-place UNSCALED 128-point Sylvester Walsh-Hadamard Transform (`H_128`).
/// Matches `exl3_had128_scatter_slot_grouped_f32` and `dsv41_prefill_had128_scatter_slot_f32`
/// (`0-ULP` when followed by `y * (svh * (rw * HAD128_RSCALE))`).
#[inline]
pub fn hadamard_128_chunks_inplace_unscaled_fast(v: &mut [f32]) {
    debug_assert_eq!(v.len() % 128, 0);
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        unsafe {
            hadamard_128_chunks_inplace_unscaled_avx2(v);
        }
        return;
    }
    for chunk in v.as_chunks_mut::<128>().0 {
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
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hadamard_128_chunks_inplace_unscaled_avx2(v: &mut [f32]) {
    use std::arch::x86_64::*;
    let sign_alt = _mm256_setr_ps(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
    let sign2 = _mm256_setr_ps(1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0);
    let sign4 = _mm256_setr_ps(1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0);
    let mut base = 0usize;
    let ptr = v.as_mut_ptr();
    while base < v.len() {
        let p = ptr.add(base);
        let mut r = [_mm256_setzero_ps(); 16];
        for i in 0..16 {
            let x = _mm256_loadu_ps(p.add(i * 8));
            let x_even = _mm256_moveldup_ps(x);
            let x_odd = _mm256_movehdup_ps(x);
            let s1 = _mm256_add_ps(x_even, _mm256_mul_ps(x_odd, sign_alt));
            let lo2 = _mm256_shuffle_ps::<0x44>(s1, s1);
            let hi2 = _mm256_shuffle_ps::<0xEE>(s1, s1);
            let s2 = _mm256_add_ps(lo2, _mm256_mul_ps(hi2, sign2));
            let lo4 = _mm256_permute2f128_ps::<0x00>(s2, s2);
            let hi4 = _mm256_permute2f128_ps::<0x11>(s2, s2);
            r[i] = _mm256_add_ps(lo4, _mm256_mul_ps(hi4, sign4));
        }
        for i in (0..16).step_by(2) {
            let a = r[i];
            let b = r[i + 1];
            r[i] = _mm256_add_ps(a, b);
            r[i + 1] = _mm256_sub_ps(a, b);
        }
        for i in (0..16).step_by(4) {
            for j in 0..2 {
                let a = r[i + j];
                let b = r[i + j + 2];
                r[i + j] = _mm256_add_ps(a, b);
                r[i + j + 2] = _mm256_sub_ps(a, b);
            }
        }
        for i in (0..16).step_by(8) {
            for j in 0..4 {
                let a = r[i + j];
                let b = r[i + j + 4];
                r[i + j] = _mm256_add_ps(a, b);
                r[i + j + 4] = _mm256_sub_ps(a, b);
            }
        }
        for j in 0..8 {
            let a = r[j];
            let b = r[j + 8];
            _mm256_storeu_ps(p.add(j * 8), _mm256_add_ps(a, b));
            _mm256_storeu_ps(p.add((j + 8) * 8), _mm256_sub_ps(a, b));
        }
        base += 128;
    }
}

/// Compute `out_y_rot[m][0..128] = sum_{kb=0..k_blocks} x_rot[m][kb*16..+16] @ W_hat[kb, nb_start..nb_start+8]`
/// directly from raw little-endian `trellis_bytes` (`[k_blocks, n_blocks, packed_u16]` u16) for `1 <= batch_m <= 8`
/// simultaneous tokens.
///
/// Uses AVX-512F+BW+FMA+F16C (2 tiles / 16 columns simultaneously in ZMM registers) when available,
/// falling back to AVX2+FMA+F16C (1 tile / 8 columns in YMM registers) or exact scalar.
///
/// Accumulates `kb = 0..k_blocks` in exact deterministic per-token order independent of `batch_m`
/// (0-ULP bit-identical between `M = 1` and `M = 8` for Rashomon K1 == K8 determinism!).
pub fn exl3_mul1_chunk128_matmat_cpu(
    trellis_bytes: &[u8],
    x_rot: &[f32],
    out_y_rot: &mut [f32],
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    plan: &Exl3TileBitPlan,
    batch_m: usize,
) {
    debug_assert!((1..=8).contains(&batch_m));
    debug_assert!(nb_start + 8 <= n_blocks);
    debug_assert_eq!(out_y_rot.len(), batch_m * 128);
    let in_dim = k_blocks * 16;
    debug_assert!(x_rot.len() >= batch_m * in_dim);

    #[cfg(target_arch = "x86_64")]
    {
        if plan.packed_u16 <= 64
            && k_blocks > 0
            && (k_blocks & 15) == 0
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vbmi2")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            unsafe {
                exl3_mul1_chunk128_avx512_vbmi2_vnni_dispatch(
                    trellis_bytes.as_ptr(),
                    x_rot.as_ptr(),
                    out_y_rot.as_mut_ptr(),
                    k_blocks,
                    n_blocks,
                    nb_start,
                    plan,
                    batch_m,
                );
            }
            return;
        }
        if plan.packed_u16 <= 64
            && k_blocks > 0
            && (k_blocks & 15) == 0
            && matches!((plan.r8, plan.r9), (1, 1) | (1, 2) | (2, 2) | (2, 3) | (3, 3) | (3, 4) | (4, 4))
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            unsafe {
                exl3_mul1_strip_avx2_i14_dispatch(
                    trellis_bytes.as_ptr(),
                    x_rot.as_ptr(),
                    out_y_rot.as_mut_ptr(),
                    128,
                    k_blocks,
                    n_blocks,
                    nb_start,
                    8,
                    plan,
                    batch_m,
                );
            }
            return;
        }
        if plan.packed_u16 <= 64
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vbmi2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            unsafe {
                exl3_mul1_chunk128_avx512_vbmi2_dispatch(
                    trellis_bytes.as_ptr(),
                    x_rot.as_ptr(),
                    out_y_rot.as_mut_ptr(),
                    k_blocks,
                    n_blocks,
                    nb_start,
                    plan,
                    batch_m,
                );
            }
            return;
        }
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            unsafe {
                exl3_mul1_chunk128_avx512_dispatch(
                    trellis_bytes.as_ptr(),
                    x_rot.as_ptr(),
                    out_y_rot.as_mut_ptr(),
                    k_blocks,
                    n_blocks,
                    nb_start,
                    plan,
                    batch_m,
                );
            }
            return;
        }
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            unsafe {
                exl3_mul1_chunk128_avx2_dispatch(
                    trellis_bytes.as_ptr(),
                    x_rot.as_ptr(),
                    out_y_rot.as_mut_ptr(),
                    k_blocks,
                    n_blocks,
                    nb_start,
                    plan,
                    batch_m,
                );
            }
            return;
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        if plan.packed_u16 <= 64
            && k_blocks > 0
            && (k_blocks & 15) == 0
            && matches!((plan.r8, plan.r9), (1, 1) | (1, 2) | (2, 2) | (2, 3) | (3, 3) | (3, 4) | (4, 4))
        {
            let n_blk = k_blocks / 2;
            let mut sc = vec![0.0f32; batch_m * n_blk];
            let mut qp = vec![0i32; batch_m * n_blk * 16];
            let mut xs = vec![0.0f32; batch_m];
            unsafe {
                exl3_quantize_x_i14_pairs_raw(
                    x_rot.as_ptr(),
                    sc.as_mut_ptr(),
                    n_blk,
                    qp.as_mut_ptr(),
                    n_blk * 16,
                    xs.as_mut_ptr(),
                    k_blocks,
                    batch_m,
                );
                exl3_mul1_strip_i14_scalar_preq(
                    trellis_bytes.as_ptr(),
                    sc.as_ptr(),
                    n_blk,
                    qp.as_ptr(),
                    n_blk * 16,
                    xs.as_ptr(),
                    out_y_rot.as_mut_ptr(),
                    128,
                    k_blocks,
                    n_blocks,
                    nb_start,
                    8,
                    plan,
                    batch_m,
                );
            }
            return;
        }
    }

    exl3_mul1_chunk128_scalar(
        trellis_bytes,
        x_rot,
        out_y_rot,
        k_blocks,
        n_blocks,
        nb_start,
        plan,
        batch_m,
    );
}

/// Raw-pointer variant of `exl3_mul1_strip_matmat_cpu` safe for concurrent disjoint-column
/// strip workers writing different `[nb_start*16 .. (nb_start+nb_count)*16]` ranges of `y_ptr`.
///
/// Pre-quantize `batch_m` rows of rotated FP32 activations (`in_dim = k_blocks * 16`, `k_blocks % 16 == 0`)
/// into packed 16-bit `EXACT-I14` pair buffers (`16` `i32`s per 32-elem block = `in_dim / 2` `i32`s/row),
/// per-block scales (`in_dim / 32` `f32`s/row), and per-row bias sums (`x_sum[0..batch_m]`).
/// Calling this ONCE per expert eliminates `N_threads` redundant quantizations inside strip workers!
///
/// # Safety
/// Caller must ensure `x_ptr` has `batch_m * k_blocks * 16` valid `f32`s, `sc_out` has `batch_m * sc_stride`
/// `f32`s (`sc_stride >= k_blocks / 2`), `qp_out` has `batch_m * qp_stride` `i32`s (`qp_stride >= k_blocks * 8`),
/// and `x_sum_out` has `batch_m` `f32`s.
#[allow(clippy::too_many_arguments)]
pub unsafe fn exl3_quantize_x_i14_pairs_raw(
    x_ptr: *const f32,
    sc_out: *mut f32,
    sc_stride: usize,
    qp_out: *mut i32,
    qp_stride: usize,
    x_sum_out: *mut f32,
    k_blocks: usize,
    batch_m: usize,
) {
    let in_dim = k_blocks * 16;
    let b_q = k_blocks / 16;
    let k_inv = f16_to_f32(0x1EEEu16);
    let k_bias = f16_to_f32(0xC931u16);
    let c0 = 1024.0f32 * k_inv + k_bias;

    #[inline(always)]
    fn pack_i16_pair(a: i32, b: i32) -> i32 {
        (((a as i16) as u16) as u32 | ((((b as i16) as u16) as u32) << 16)) as i32
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw");
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = !use_avx512 && std::is_x86_feature_detected!("avx2");

    let mut q_tmp = [0i32; 32];
    for m in 0..batch_m {
        let xp = x_ptr.add(m * in_dim);
        let scm = sc_out.add(m * sc_stride);
        let qpm = qp_out.add(m * qp_stride);
        let mut s_tot = 0.0f32;
        for q in 0..8usize {
            let mut xs_q = 0.0f32;
            for b in (q * b_q)..((q + 1) * b_q) {
                let (sc, qsum_f) = {
                    #[cfg(target_arch = "x86_64")]
                    {
                        if use_avx512 {
                            quantize_x32_i14_avx512(xp.add(b * 32), q_tmp.as_mut_ptr())
                        } else if use_avx2 {
                            quantize_x32_i14_avx2(xp.add(b * 32), q_tmp.as_mut_ptr())
                        } else {
                            quantize_x32_i14_scalar(xp.add(b * 32), q_tmp.as_mut_ptr())
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        quantize_x32_i14_scalar(xp.add(b * 32), q_tmp.as_mut_ptr())
                    }
                };
                *scm.add(b) = sc;
                xs_q = qsum_f.mul_add(sc, xs_q);
                let dst = qpm.add(b * 16);
                *dst.add(0) = pack_i16_pair(q_tmp[0], q_tmp[1]);
                *dst.add(1) = pack_i16_pair(q_tmp[2], q_tmp[3]);
                *dst.add(2) = pack_i16_pair(q_tmp[8], q_tmp[9]);
                *dst.add(3) = pack_i16_pair(q_tmp[10], q_tmp[11]);
                *dst.add(4) = pack_i16_pair(q_tmp[4], q_tmp[5]);
                *dst.add(5) = pack_i16_pair(q_tmp[6], q_tmp[7]);
                *dst.add(6) = pack_i16_pair(q_tmp[12], q_tmp[13]);
                *dst.add(7) = pack_i16_pair(q_tmp[14], q_tmp[15]);
                *dst.add(8) = pack_i16_pair(q_tmp[16], q_tmp[17]);
                *dst.add(9) = pack_i16_pair(q_tmp[18], q_tmp[19]);
                *dst.add(10) = pack_i16_pair(q_tmp[24], q_tmp[25]);
                *dst.add(11) = pack_i16_pair(q_tmp[26], q_tmp[27]);
                *dst.add(12) = pack_i16_pair(q_tmp[20], q_tmp[21]);
                *dst.add(13) = pack_i16_pair(q_tmp[22], q_tmp[23]);
                *dst.add(14) = pack_i16_pair(q_tmp[28], q_tmp[29]);
                *dst.add(15) = pack_i16_pair(q_tmp[30], q_tmp[31]);
            }
            s_tot += xs_q;
        }
        *x_sum_out.add(m) = s_tot * c0;
    }
}

#[inline]
unsafe fn quantize_x32_i14_scalar(xp: *const f32, q_out: *mut i32) -> (f32, f32) {
    let mut amax = 0.0f32;
    for i in 0..32 {
        let a = (*xp.add(i)).abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 {
        for i in 0..32 {
            *q_out.add(i) = 0;
        }
        return (0.0, 0.0);
    }
    let sc = amax * (1.0f32 / 16256.0f32);
    let isc = 16256.0f32 / amax;
    let mut qsum = 0i32;
    for i in 0..32 {
        let q = ((*xp.add(i) * isc).round_ties_even() as i32).clamp(-16256, 16256);
        *q_out.add(i) = q;
        qsum += q;
    }
    (sc, qsum as f32)
}

/// Pre-quantized linear-streaming EXL3 strip matmat: skips per-worker activation quantization!
/// Falls back cleanly to `exl3_mul1_strip_matmat_cpu_raw` if this CPU/bitrate lacks AVX-512 VNNI.
///
/// # Safety
/// Same invariants as `exl3_mul1_strip_matmat_cpu_raw`, plus `sc_ptr`, `qp_ptr`, `x_sum_ptr` produced
/// by `exl3_quantize_x_i14_pairs_raw` for the same `x_rot`, `k_blocks`, and `batch_m`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn exl3_mul1_strip_preq_matmat_cpu_raw(
    trellis_bytes: &[u8],
    x_rot: &[f32],
    sc_ptr: *const f32,
    sc_stride: usize,
    qp_ptr: *const i32,
    qp_stride: usize,
    x_sum_ptr: *const f32,
    y_ptr: *mut f32,
    out_stride: usize,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    nb_count: usize,
    plan: &Exl3TileBitPlan,
    batch_m: usize,
) {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (sc_ptr, sc_stride, qp_ptr, qp_stride, x_sum_ptr);
    #[cfg(target_arch = "x86_64")]
    {
        if plan.packed_u16 <= 64
            && k_blocks > 0
            && (k_blocks & 15) == 0
            && matches!((plan.r8, plan.r9), (1, 1) | (1, 2) | (2, 2) | (2, 3) | (3, 3) | (3, 4) | (4, 4))
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vbmi2")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            exl3_mul1_strip_avx512_vbmi2_vnni_preq_dispatch(
                trellis_bytes.as_ptr(),
                sc_ptr,
                sc_stride,
                qp_ptr,
                qp_stride,
                x_sum_ptr,
                y_ptr,
                out_stride,
                k_blocks,
                n_blocks,
                nb_start,
                nb_count,
                plan,
                batch_m,
            );
            return;
        }
        if plan.packed_u16 <= 64
            && k_blocks > 0
            && (k_blocks & 15) == 0
            && matches!((plan.r8, plan.r9), (1, 1) | (1, 2) | (2, 2) | (2, 3) | (3, 3) | (3, 4) | (4, 4))
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            exl3_mul1_strip_avx2_i14_preq_dispatch(
                trellis_bytes.as_ptr(),
                sc_ptr,
                sc_stride,
                qp_ptr,
                qp_stride,
                x_sum_ptr,
                y_ptr.add(nb_start * 16),
                out_stride,
                k_blocks,
                n_blocks,
                nb_start,
                nb_count,
                plan,
                batch_m,
            );
            return;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        if plan.packed_u16 <= 64
            && k_blocks > 0
            && (k_blocks & 15) == 0
            && matches!((plan.r8, plan.r9), (1, 1) | (1, 2) | (2, 2) | (2, 3) | (3, 3) | (3, 4) | (4, 4))
        {
            exl3_mul1_strip_i14_scalar_preq(
                trellis_bytes.as_ptr(),
                sc_ptr,
                sc_stride,
                qp_ptr,
                qp_stride,
                x_sum_ptr,
                y_ptr.add(nb_start * 16),
                out_stride,
                k_blocks,
                n_blocks,
                nb_start,
                nb_count,
                plan,
                batch_m,
            );
            return;
        }
        let _ = (sc_ptr, sc_stride, qp_ptr, qp_stride, x_sum_ptr);
    }
    exl3_mul1_strip_matmat_cpu_raw(
        trellis_bytes,
        x_rot,
        y_ptr,
        out_stride,
        k_blocks,
        n_blocks,
        nb_start,
        nb_count,
        plan,
        batch_m,
    );
}

/// Returns true iff `exl3_mul1_strip_preq_qslice_cpu_raw` has a native 0-ULP Q-split kernel
/// on this CPU for `packed_u16` (Lean 4 Theorems 7.2-7.3).
#[inline]
pub fn exl3_cpu_supports_qsplit(packed_u16: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !(16..=64).contains(&packed_u16) || (packed_u16 & 7) != 0 {
            return false;
        }
        (std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vbmi2")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c"))
            || (std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = packed_u16;
        false
    }
}

/// Compute ONE independent K-quant slice `q_idx in 0..8` of `exl3_mul1_strip_preq_matmat_cpu_raw`
/// and store raw pre-scaled `acc_q` floats into `y_ptr[m * out_stride + nb_start*16 ..]`.
/// Combined with `exl3_reduce_q8_finalize_f32` in fixed order `q = 0..8`, this is mathematically
/// `0-ULP` bit-for-bit identical to the sequential `for q in 0..8` loop (Lean 4 Theorem 7.3)
/// while turning narrow strided N-strips into wide contiguous `540 KiB` DRAM streams!
///
/// # Safety
/// Same invariants as `exl3_mul1_strip_preq_matmat_cpu_raw`, plus `q_idx < 8` and `1 <= batch_m <= 8`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn exl3_mul1_strip_preq_qslice_cpu_raw(
    trellis_bytes: &[u8],
    sc_ptr: *const f32,
    sc_stride: usize,
    qp_ptr: *const i32,
    qp_stride: usize,
    y_ptr: *mut f32,
    out_stride: usize,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    nb_count: usize,
    plan: &Exl3TileBitPlan,
    batch_m: usize,
    q_idx: usize,
) -> bool {
    debug_assert!(q_idx < 8 && (1..=8).contains(&batch_m));
    #[cfg(target_arch = "x86_64")]
    {
        if plan.packed_u16 <= 64
            && k_blocks > 0
            && (k_blocks & 15) == 0
            && (1..=8).contains(&batch_m)
            && q_idx < 8
            && matches!((plan.r8, plan.r9), (1, 1) | (1, 2) | (2, 2) | (2, 3) | (3, 3) | (3, 4) | (4, 4))
        {
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vbmi2")
                && std::is_x86_feature_detected!("avx512vnni")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c")
            {
                exl3_mul1_strip_avx512_vbmi2_vnni_preq_qslice_dispatch(
                    trellis_bytes.as_ptr(),
                    sc_ptr,
                    sc_stride,
                    qp_ptr,
                    qp_stride,
                    y_ptr,
                    out_stride,
                    k_blocks,
                    n_blocks,
                    nb_start,
                    nb_count,
                    plan,
                    batch_m,
                    q_idx,
                );
                return true;
            }
            if std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c")
            {
                exl3_mul1_strip_avx2_i14_preq_qslice_dispatch(
                    trellis_bytes.as_ptr(),
                    sc_ptr,
                    sc_stride,
                    qp_ptr,
                    qp_stride,
                    y_ptr.add(nb_start * 16),
                    out_stride,
                    k_blocks,
                    n_blocks,
                    nb_start,
                    nb_count,
                    plan,
                    batch_m,
                    q_idx,
                );
                return true;
            }
        }
    }
    let _ = (trellis_bytes, sc_ptr, sc_stride, qp_ptr, qp_stride, y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, batch_m, q_idx);
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (
        trellis_bytes,
        sc_ptr,
        sc_stride,
        qp_ptr,
        qp_stride,
        y_ptr,
        out_stride,
        k_blocks,
        n_blocks,
        nb_start,
        nb_count,
        plan,
        batch_m,
        q_idx,
    );
    false
}

/// Fixed-order `0-ULP` 8-way Q-split reduction + EXL3 `k_inv`/`x_sum` finalization:
/// `dst[i] = fma((((((((0.0 + q0[i]) + q1[i]) + q2[i]) + q3[i]) + q4[i]) + q5[i]) + q6[i]) + q7[i]), k_inv, x_sum)`.
///
/// # Safety
/// `q0.add(q * q_stride_elems + i)` for `q in 0..8, i in 0..len` and `dst.add(i)` for `i in 0..len`
/// must be valid, readable/writable, and non-overlapping.
pub unsafe fn exl3_reduce_q8_finalize_f32(
    q0: *const f32,
    q_stride_elems: usize,
    dst: *mut f32,
    len: usize,
    x_sum: f32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            exl3_reduce_q8_finalize_f32_avx2(q0, q_stride_elems, dst, len, x_sum);
            return;
        }
    }
    let k_inv = f16_to_f32(0x1EEEu16);
    for i in 0..len {
        let mut tot = 0.0f32;
        for q in 0..8usize {
            tot += *q0.add(q * q_stride_elems + i);
        }
        *dst.add(i) = tot.mul_add(k_inv, x_sum);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exl3_reduce_q8_finalize_f32_avx2(
    q0: *const f32,
    q_stride_elems: usize,
    dst: *mut f32,
    len: usize,
    x_sum: f32,
) {
    use std::arch::x86_64::*;
    let k_inv = f16_to_f32(0x1EEEu16);
    let v_kinv = _mm256_set1_ps(k_inv);
    let v_bias = _mm256_set1_ps(x_sum);
    let p0 = q0;
    let p1 = q0.add(q_stride_elems);
    let p2 = q0.add(2 * q_stride_elems);
    let p3 = q0.add(3 * q_stride_elems);
    let p4 = q0.add(4 * q_stride_elems);
    let p5 = q0.add(5 * q_stride_elems);
    let p6 = q0.add(6 * q_stride_elems);
    let p7 = q0.add(7 * q_stride_elems);
    let mut i = 0usize;
    while i + 8 <= len {
        let mut t = _mm256_setzero_ps();
        t = _mm256_add_ps(t, _mm256_loadu_ps(p0.add(i)));
        t = _mm256_add_ps(t, _mm256_loadu_ps(p1.add(i)));
        t = _mm256_add_ps(t, _mm256_loadu_ps(p2.add(i)));
        t = _mm256_add_ps(t, _mm256_loadu_ps(p3.add(i)));
        t = _mm256_add_ps(t, _mm256_loadu_ps(p4.add(i)));
        t = _mm256_add_ps(t, _mm256_loadu_ps(p5.add(i)));
        t = _mm256_add_ps(t, _mm256_loadu_ps(p6.add(i)));
        t = _mm256_add_ps(t, _mm256_loadu_ps(p7.add(i)));
        _mm256_storeu_ps(dst.add(i), _mm256_fmadd_ps(t, v_kinv, v_bias));
        i += 8;
    }
    while i < len {
        let mut tot = 0.0f32;
        for q in 0..8usize {
            tot += *q0.add(q * q_stride_elems + i);
        }
        *dst.add(i) = tot.mul_add(k_inv, x_sum);
        i += 1;
    }
}

/// # Safety
/// Caller must ensure `trellis_ptr`, `x_ptr`, and the column range `[nb_start*16..(nb_start+nb_count)*16]`
/// of each row `0..batch_m` in `y_ptr` (stride `out_stride`) are valid and disjoint from other writers.
#[allow(clippy::too_many_arguments)]
pub unsafe fn exl3_mul1_strip_matmat_cpu_raw(
    trellis_bytes: &[u8],
    x_rot: &[f32],
    y_ptr: *mut f32,
    out_stride: usize,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    nb_count: usize,
    plan: &Exl3TileBitPlan,
    batch_m: usize,
) {
    debug_assert!((1..=32).contains(&batch_m));
    debug_assert!(nb_count > 0 && (nb_count & 7) == 0 && nb_start + nb_count <= n_blocks);
    debug_assert!(out_stride >= (nb_start + nb_count) * 16);

    #[cfg(target_arch = "x86_64")]
    {
        if plan.packed_u16 <= 64
            && k_blocks > 0
            && (k_blocks & 15) == 0
            && matches!((plan.r8, plan.r9), (1, 1) | (1, 2) | (2, 2) | (2, 3) | (3, 3) | (3, 4) | (4, 4))
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vbmi2")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            exl3_mul1_strip_avx512_vbmi2_vnni_dispatch(
                trellis_bytes.as_ptr(),
                x_rot.as_ptr(),
                y_ptr,
                out_stride,
                k_blocks,
                n_blocks,
                nb_start,
                nb_count,
                plan,
                batch_m,
            );
            return;
        }
        if plan.packed_u16 <= 64
            && k_blocks > 0
            && (k_blocks & 15) == 0
            && matches!((plan.r8, plan.r9), (1, 1) | (1, 2) | (2, 2) | (2, 3) | (3, 3) | (3, 4) | (4, 4))
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            exl3_mul1_strip_avx2_i14_dispatch(
                trellis_bytes.as_ptr(),
                x_rot.as_ptr(),
                y_ptr.add(nb_start * 16),
                out_stride,
                k_blocks,
                n_blocks,
                nb_start,
                nb_count,
                plan,
                batch_m,
            );
            return;
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        if plan.packed_u16 <= 64
            && k_blocks > 0
            && (k_blocks & 15) == 0
            && matches!((plan.r8, plan.r9), (1, 1) | (1, 2) | (2, 2) | (2, 3) | (3, 3) | (3, 4) | (4, 4))
        {
            let n_blk = k_blocks / 2;
            let mut sc = vec![0.0f32; batch_m * n_blk];
            let mut qp = vec![0i32; batch_m * n_blk * 16];
            let mut xs = vec![0.0f32; batch_m];
            exl3_quantize_x_i14_pairs_raw(
                x_rot.as_ptr(),
                sc.as_mut_ptr(),
                n_blk,
                qp.as_mut_ptr(),
                n_blk * 16,
                xs.as_mut_ptr(),
                k_blocks,
                batch_m,
            );
            exl3_mul1_strip_i14_scalar_preq(
                trellis_bytes.as_ptr(),
                sc.as_ptr(),
                n_blk,
                qp.as_ptr(),
                n_blk * 16,
                xs.as_ptr(),
                y_ptr.add(nb_start * 16),
                out_stride,
                k_blocks,
                n_blocks,
                nb_start,
                nb_count,
                plan,
                batch_m,
            );
            return;
        }
    }

    let mut tmp = [0.0f32; 8 * 128];
    let in_dim = k_blocks * 16;
    let mut m0 = 0usize;
    while m0 < batch_m {
        let m_take = (batch_m - m0).min(8);
        let x_sub = &x_rot[m0 * in_dim..(m0 + m_take) * in_dim];
        let mut off = 0usize;
        while off < nb_count {
            let nb = nb_start + off;
            exl3_mul1_chunk128_matmat_cpu(
                trellis_bytes,
                x_sub,
                &mut tmp[..m_take * 128],
                k_blocks,
                n_blocks,
                nb,
                plan,
                m_take,
            );
            let col0 = nb * 16;
            for m in 0..m_take {
                std::ptr::copy_nonoverlapping(
                    tmp.as_ptr().add(m * 128),
                    y_ptr.add((m0 + m) * out_stride + col0),
                    128,
                );
            }
            off += 8;
        }
        m0 += m_take;
    }
}

/// Linear-streaming wide-strip EXL3 `mul1` matmat (`nb_count` contiguous `16`-col tiles, multiple of 8).
/// Eliminates the `11-25 KiB` per-`kb` DRAM row-buffer thrashing and double-pass `half=0..2` walk of
/// narrow `chunk128` on real DRAM slabs, writing directly to `out_y_rot[m * out_stride + nb*16..]`.
/// Bit-exact `0-ULP` identical to `exl3_mul1_chunk128_matmat_cpu` across `M = 1..=8`.
#[allow(clippy::too_many_arguments)]
pub fn exl3_mul1_strip_matmat_cpu(
    trellis_bytes: &[u8],
    x_rot: &[f32],
    out_y_rot: &mut [f32],
    out_stride: usize,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    nb_count: usize,
    plan: &Exl3TileBitPlan,
    batch_m: usize,
) {
    debug_assert!(out_y_rot.len() >= batch_m * out_stride);
    unsafe {
        exl3_mul1_strip_matmat_cpu_raw(
            trellis_bytes,
            x_rot,
            out_y_rot.as_mut_ptr(),
            out_stride,
            k_blocks,
            n_blocks,
            nb_start,
            nb_count,
            plan,
            batch_m,
        );
    }
}

/// Pure-scalar bit-exact `EXACT-I14` fallback for non-x86_64 targets (e.g. ARM64 DGX Spark `aarch64`):
/// matches AVX-512 VNNI, AVX2 I14, and GPU `ptx_dsv41_exact.rs` `0-ULP` bit-for-bit across `1.0..=4.0 bpw`!
#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
unsafe fn exl3_mul1_strip_i14_scalar_preq(
    trellis_ptr: *const u8,
    sc_ptr_base: *const f32,
    sc_stride: usize,
    qp_ptr_base: *const i32,
    qp_stride: usize,
    x_sum_ptr: *const f32,
    y_ptr: *mut f32,
    out_stride: usize,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    nb_count: usize,
    plan: &Exl3TileBitPlan,
    batch_m: usize,
) {
    let tile_bytes = plan.packed_u16 * 2;
    let row_bytes = n_blocks * tile_bytes;
    let b_q = k_blocks / 16;
    let k_inv = f16_to_f32(0x1EEEu16);
    let r8 = plan.r8 as u32;
    let r9 = plan.r9 as u32;
    let shifts = [
        0u32,
        r9,
        r9 + r8,
        2 * r9 + r8,
        2 * (r9 + r8),
        3 * r9 + 2 * r8,
        3 * (r9 + r8),
        4 * r9 + 3 * r8,
    ];
    let g_pairs: [(usize, usize); 4] = [(0, 2), (1, 3), (4, 6), (5, 7)];

    #[inline(always)]
    fn mul1_bsum(cw: u16) -> i32 {
        let p = (cw as u32).wrapping_mul(EXL3_MUL1_MULT);
        ((p & 0xFF) + ((p >> 8) & 0xFF) + ((p >> 16) & 0xFF) + ((p >> 24) & 0xFF)) as i32
    }

    let mut tot = vec![[0.0f32; 16]; batch_m];
    let mut acc = vec![[0.0f32; 16]; batch_m];
    let mut iacc = vec![[0i32; 16]; batch_m];

    for t in 0..nb_count {
        for m in 0..batch_m {
            tot[m] = [0.0f32; 16];
        }
        let nb_col = nb_start + t;
        for q in 0..8usize {
            for m in 0..batch_m {
                acc[m] = [0.0f32; 16];
            }
            for b in (q * b_q)..((q + 1) * b_q) {
                for m in 0..batch_m {
                    iacc[m] = [0i32; 16];
                }
                for kh in 0..2usize {
                    let kb = 2 * b + kh;
                    let t_ptr = trellis_ptr.add(kb * row_bytes + nb_col * tile_bytes) as *const u32;
                    for g in 0..4usize {
                        let (p0, p1) = g_pairs[g];
                        let g8 = g * 8;
                        for c in 0..8usize {
                            let idx = g8 + c;
                            let w0 = std::ptr::read_unaligned(t_ptr.add(*plan.i0.get_unchecked(idx) as usize));
                            let w1 = std::ptr::read_unaligned(t_ptr.add(*plan.i1.get_unchecked(idx) as usize));
                            let w2 = std::ptr::read_unaligned(t_ptr.add(*plan.i2.get_unchecked(idx) as usize));
                            let sh = *plan.s.get_unchecked(idx) as u32;
                            let v_hi = ((((w0 as u64) << 32) | (w1 as u64)) << sh) >> 32;
                            let v_lo = ((((w1 as u64) << 32) | (w2 as u64)) << sh) >> 32;
                            let v64 = (v_hi << 32) | (v_lo & 0xFFFF_FFFF);
                            let bs = [
                                mul1_bsum(((v64 << shifts[0]) >> 48) as u16),
                                mul1_bsum(((v64 << shifts[1]) >> 48) as u16),
                                mul1_bsum(((v64 << shifts[2]) >> 48) as u16),
                                mul1_bsum(((v64 << shifts[3]) >> 48) as u16),
                                mul1_bsum(((v64 << shifts[4]) >> 48) as u16),
                                mul1_bsum(((v64 << shifts[5]) >> 48) as u16),
                                mul1_bsum(((v64 << shifts[6]) >> 48) as u16),
                                mul1_bsum(((v64 << shifts[7]) >> 48) as u16),
                            ];
                            for m in 0..batch_m {
                                let qp = qp_ptr_base.add(m * qp_stride + b * 16 + kh * 8);
                                let iv0 = *qp.add(p0);
                                let iv1 = *qp.add(p1);
                                let a0 = (iv0 as i16) as i32;
                                let b0 = (iv0 >> 16) as i32;
                                let a1 = (iv1 as i16) as i32;
                                let b1 = (iv1 >> 16) as i32;
                                iacc[m][c] += bs[0] * a0 + bs[1] * b0 + bs[2] * a1 + bs[3] * b1;
                                iacc[m][c + 8] += bs[4] * a0 + bs[5] * b0 + bs[6] * a1 + bs[7] * b1;
                            }
                        }
                    }
                }
                for m in 0..batch_m {
                    let sc = *sc_ptr_base.add(m * sc_stride + b);
                    for col in 0..16usize {
                        acc[m][col] = (iacc[m][col] as f32).mul_add(sc, acc[m][col]);
                    }
                }
            }
            for m in 0..batch_m {
                for col in 0..16usize {
                    tot[m][col] += acc[m][col];
                }
            }
        }
        let col_off = t * 16;
        for m in 0..batch_m {
            let xs = *x_sum_ptr.add(m);
            let dst = y_ptr.add(m * out_stride + col_off);
            for col in 0..16usize {
                *dst.add(col) = tot[m][col].mul_add(k_inv, xs);
            }
        }
    }
}

fn exl3_mul1_chunk128_scalar(
    trellis_bytes: &[u8],
    x_rot: &[f32],
    out_y_rot: &mut [f32],
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    plan: &Exl3TileBitPlan,
    batch_m: usize,
) {
    out_y_rot.fill(0.0f32);
    let in_dim = k_blocks * 16;
    let tile_bytes = plan.packed_u16 * 2;
    let row_bytes = n_blocks * tile_bytes;
    let mut tile_u16 = [0u16; 96];
    let mut tile_f32 = [0.0f32; 256];
    for kb in 0..k_blocks {
        let kb_off = kb * row_bytes + nb_start * tile_bytes;
        for local_nb in 0..8usize {
            let t_off = kb_off + local_nb * tile_bytes;
            let src = &trellis_bytes[t_off..t_off + tile_bytes];
            for i in 0..plan.packed_u16 {
                tile_u16[i] = u16::from_le_bytes([src[2 * i], src[2 * i + 1]]);
            }
            exl3_dequant_tile_mul1_cpu(&tile_u16[..plan.packed_u16], &mut tile_f32);
            for m in 0..batch_m {
                let x_k = &x_rot[m * in_dim + kb * 16..m * in_dim + kb * 16 + 16];
                let y_n = &mut out_y_rot[m * 128 + local_nb * 16..m * 128 + local_nb * 16 + 16];
                for r in 0..16 {
                    let xr = x_k[r];
                    let row = &tile_f32[r * 16..(r + 1) * 16];
                    for c in 0..16 {
                        y_n[c] = xr.mul_add(row[c], y_n[c]);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn exl3_mul1_chunk128_avx2_dispatch(
    trellis_ptr: *const u8,
    x_ptr: *const f32,
    y_ptr: *mut f32,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    plan: &Exl3TileBitPlan,
    batch_m: usize,
) {
    macro_rules! dispatch_m {
        ($r8:expr, $r9:expr, $ir8:expr, $ir9:expr) => {
            match batch_m {
                1 => exl3_mul1_chunk128_avx2_inner::<1, $r8, $r9, $ir8, $ir9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                2 => exl3_mul1_chunk128_avx2_inner::<2, $r8, $r9, $ir8, $ir9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                3 => exl3_mul1_chunk128_avx2_inner::<3, $r8, $r9, $ir8, $ir9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                4 => exl3_mul1_chunk128_avx2_inner::<4, $r8, $r9, $ir8, $ir9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                5 => exl3_mul1_chunk128_avx2_inner::<5, $r8, $r9, $ir8, $ir9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                6 => exl3_mul1_chunk128_avx2_inner::<6, $r8, $r9, $ir8, $ir9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                7 => exl3_mul1_chunk128_avx2_inner::<7, $r8, $r9, $ir8, $ir9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                _ => exl3_mul1_chunk128_avx2_inner::<8, $r8, $r9, $ir8, $ir9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
            }
        };
    }
    match (plan.r8, plan.r9) {
        (2, 2) => dispatch_m!(2, 2, 30, 30),
        (2, 3) => dispatch_m!(2, 3, 30, 29),
        (3, 3) => dispatch_m!(3, 3, 29, 29),
        (3, 4) => dispatch_m!(3, 4, 29, 28),
        (4, 4) => dispatch_m!(4, 4, 28, 28),
        (4, 5) => dispatch_m!(4, 5, 28, 27),
        (5, 5) => dispatch_m!(5, 5, 27, 27),
        (6, 6) => dispatch_m!(6, 6, 26, 26),
        _ => exl3_mul1_chunk128_avx2_generic(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan, batch_m),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn mul1_decode8_avx2(
    v_hi: std::arch::x86_64::__m256i,
    v_mult: std::arch::x86_64::__m256i,
    v_00ff: std::arch::x86_64::__m256i,
    v_ones16: std::arch::x86_64::__m256i,
    v_1024: std::arch::x86_64::__m256i,
    v_kinv: std::arch::x86_64::__m256,
    v_kbias: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let cw = _mm256_srli_epi32::<16>(v_hi);
    let prod = _mm256_mullo_epi32(cw, v_mult);
    let lo = _mm256_and_si256(prod, v_00ff);
    let hi = _mm256_and_si256(_mm256_srli_epi16::<8>(prod), v_00ff);
    let s16 = _mm256_add_epi16(lo, hi);
    let bsum = _mm256_madd_epi16(s16, v_ones16);
    let h_val = _mm256_cvtepi32_ps(_mm256_add_epi32(bsum, v_1024));
    let f = _mm256_fmadd_ps(h_val, v_kinv, v_kbias);
    let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(f);
    _mm256_cvtph_ps(h)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn exl3_mul1_chunk128_avx2_inner<const M: usize, const R8: i32, const R9: i32, const IR8: i32, const IR9: i32>(
    trellis_ptr: *const u8,
    x_ptr: *const f32,
    y_ptr: *mut f32,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    plan: &Exl3TileBitPlan,
) {
    use std::arch::x86_64::*;
    let in_dim = k_blocks * 16;
    let tile_bytes = plan.packed_u16 * 2;
    let row_bytes = n_blocks * tile_bytes;

    let v_mult = _mm256_set1_epi32(EXL3_MUL1_MULT as i32);
    let v_00ff = _mm256_set1_epi32(0x00FF_00FFu32 as i32);
    let v_ones16 = _mm256_set1_epi16(1);
    let v_1024 = _mm256_set1_epi32(1024);
    let v_kinv = _mm256_set1_ps(f16_to_f32(0x1EEEu16));
    let v_kbias = _mm256_set1_ps(f16_to_f32(0xC931u16));

    // Zero local [M][128] accumulator buffer in L1 stack
    let mut y_acc = [[0.0f32; 128]; M];
    let mut hi_arr = [0u32; 8];
    let mut lo_arr = [0u32; 8];

    macro_rules! shift_pair {
        ($vh:ident, $vl:ident, $sh:ident, $rsh:ident) => {{
            $vh = _mm256_or_si256(_mm256_slli_epi32::<$sh>($vh), _mm256_srli_epi32::<$rsh>($vl));
            $vl = _mm256_slli_epi32::<$sh>($vl);
        }};
    }

    for kb in 0..k_blocks {
        let kb_base = trellis_ptr.add(kb * row_bytes + nb_start * tile_bytes);
        if kb + 2 < k_blocks {
            let pf = trellis_ptr.add((kb + 2) * row_bytes + nb_start * tile_bytes) as *const i8;
            for cl in 0..10 {
                _mm_prefetch::<_MM_HINT_T0>(pf.add(cl * 64));
            }
        }
        let x_off_kb = kb * 16;

        for local_nb in 0..8usize {
            let t_ptr = kb_base.add(local_nb * tile_bytes) as *const u32;
            let y_col = local_nb * 16;

            let mut acc_lo = [_mm256_setzero_ps(); M];
            let mut acc_hi = [_mm256_setzero_ps(); M];
            for m in 0..M {
                acc_lo[m] = _mm256_loadu_ps(y_acc[m].as_ptr().add(y_col));
                acc_hi[m] = _mm256_loadu_ps(y_acc[m].as_ptr().add(y_col + 8));
            }

            for g in 0..4usize {
                let g8 = g * 8;
                for c in 0..8usize {
                    let idx = g8 + c;
                    let w0 = std::ptr::read_unaligned(t_ptr.add(*plan.i0.get_unchecked(idx) as usize));
                    let w1 = std::ptr::read_unaligned(t_ptr.add(*plan.i1.get_unchecked(idx) as usize));
                    let w2 = std::ptr::read_unaligned(t_ptr.add(*plan.i2.get_unchecked(idx) as usize));
                    let sh = *plan.s.get_unchecked(idx) as u32;
                    let p01 = ((w0 as u64) << 32) | (w1 as u64);
                    let p12 = ((w1 as u64) << 32) | (w2 as u64);
                    *hi_arr.get_unchecked_mut(c) = ((p01 << sh) >> 32) as u32;
                    *lo_arr.get_unchecked_mut(c) = ((p12 << sh) >> 32) as u32;
                }
                let mut v_hi = _mm256_loadu_si256(hi_arr.as_ptr() as *const __m256i);
                let mut v_lo = _mm256_loadu_si256(lo_arr.as_ptr() as *const __m256i);

                let r0 = g * 2;
                let r1 = r0 + 1;
                let r2 = r0 + 8;
                let r3 = r0 + 9;

                // q=0 -> (r0, lo)
                let w = mul1_decode8_avx2(v_hi, v_mult, v_00ff, v_ones16, v_1024, v_kinv, v_kbias);
                for m in 0..M {
                    let xv = _mm256_set1_ps(*x_ptr.add(m * in_dim + x_off_kb + r0));
                    acc_lo[m] = _mm256_fmadd_ps(xv, w, acc_lo[m]);
                }
                shift_pair!(v_hi, v_lo, R9, IR9);

                // q=1 -> (r1, lo)
                let w = mul1_decode8_avx2(v_hi, v_mult, v_00ff, v_ones16, v_1024, v_kinv, v_kbias);
                for m in 0..M {
                    let xv = _mm256_set1_ps(*x_ptr.add(m * in_dim + x_off_kb + r1));
                    acc_lo[m] = _mm256_fmadd_ps(xv, w, acc_lo[m]);
                }
                shift_pair!(v_hi, v_lo, R8, IR8);

                // q=2 -> (r2, lo)
                let w = mul1_decode8_avx2(v_hi, v_mult, v_00ff, v_ones16, v_1024, v_kinv, v_kbias);
                for m in 0..M {
                    let xv = _mm256_set1_ps(*x_ptr.add(m * in_dim + x_off_kb + r2));
                    acc_lo[m] = _mm256_fmadd_ps(xv, w, acc_lo[m]);
                }
                shift_pair!(v_hi, v_lo, R9, IR9);

                // q=3 -> (r3, lo)
                let w = mul1_decode8_avx2(v_hi, v_mult, v_00ff, v_ones16, v_1024, v_kinv, v_kbias);
                for m in 0..M {
                    let xv = _mm256_set1_ps(*x_ptr.add(m * in_dim + x_off_kb + r3));
                    acc_lo[m] = _mm256_fmadd_ps(xv, w, acc_lo[m]);
                }
                shift_pair!(v_hi, v_lo, R8, IR8);

                // q=4 -> (r0, hi)
                let w = mul1_decode8_avx2(v_hi, v_mult, v_00ff, v_ones16, v_1024, v_kinv, v_kbias);
                for m in 0..M {
                    let xv = _mm256_set1_ps(*x_ptr.add(m * in_dim + x_off_kb + r0));
                    acc_hi[m] = _mm256_fmadd_ps(xv, w, acc_hi[m]);
                }
                shift_pair!(v_hi, v_lo, R9, IR9);

                // q=5 -> (r1, hi)
                let w = mul1_decode8_avx2(v_hi, v_mult, v_00ff, v_ones16, v_1024, v_kinv, v_kbias);
                for m in 0..M {
                    let xv = _mm256_set1_ps(*x_ptr.add(m * in_dim + x_off_kb + r1));
                    acc_hi[m] = _mm256_fmadd_ps(xv, w, acc_hi[m]);
                }
                shift_pair!(v_hi, v_lo, R8, IR8);

                // q=6 -> (r2, hi)
                let w = mul1_decode8_avx2(v_hi, v_mult, v_00ff, v_ones16, v_1024, v_kinv, v_kbias);
                for m in 0..M {
                    let xv = _mm256_set1_ps(*x_ptr.add(m * in_dim + x_off_kb + r2));
                    acc_hi[m] = _mm256_fmadd_ps(xv, w, acc_hi[m]);
                }
                shift_pair!(v_hi, v_lo, R9, IR9);

                // q=7 -> (r3, hi)
                let w = mul1_decode8_avx2(v_hi, v_mult, v_00ff, v_ones16, v_1024, v_kinv, v_kbias);
                for m in 0..M {
                    let xv = _mm256_set1_ps(*x_ptr.add(m * in_dim + x_off_kb + r3));
                    acc_hi[m] = _mm256_fmadd_ps(xv, w, acc_hi[m]);
                }
            }

            for m in 0..M {
                _mm256_storeu_ps(y_acc[m].as_mut_ptr().add(y_col), acc_lo[m]);
                _mm256_storeu_ps(y_acc[m].as_mut_ptr().add(y_col + 8), acc_hi[m]);
            }
        }
    }

    for m in 0..M {
        std::ptr::copy_nonoverlapping(y_acc[m].as_ptr(), y_ptr.add(m * 128), 128);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn exl3_mul1_chunk128_avx2_generic(
    trellis_ptr: *const u8,
    x_ptr: *const f32,
    y_ptr: *mut f32,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    plan: &Exl3TileBitPlan,
    batch_m: usize,
) {
    use std::arch::x86_64::*;
    let in_dim = k_blocks * 16;
    let tile_bytes = plan.packed_u16 * 2;
    let row_bytes = n_blocks * tile_bytes;

    let v_mult = _mm256_set1_epi32(EXL3_MUL1_MULT as i32);
    let v_00ff = _mm256_set1_epi32(0x00FF_00FFu32 as i32);
    let v_ones16 = _mm256_set1_epi16(1);
    let v_1024 = _mm256_set1_epi32(1024);
    let v_kinv = _mm256_set1_ps(f16_to_f32(0x1EEEu16));
    let v_kbias = _mm256_set1_ps(f16_to_f32(0xC931u16));

    let v_r8 = _mm256_set1_epi32(plan.r8 as i32);
    let v_ir8 = _mm256_set1_epi32((32 - plan.r8) as i32);
    let v_r9 = _mm256_set1_epi32(plan.r9 as i32);
    let v_ir9 = _mm256_set1_epi32((32 - plan.r9) as i32);

    let mut y_acc = [[0.0f32; 128]; 8];
    let mut hi_arr = [0u32; 8];
    let mut lo_arr = [0u32; 8];

    for kb in 0..k_blocks {
        let kb_base = trellis_ptr.add(kb * row_bytes + nb_start * tile_bytes);
        let x_off_kb = kb * 16;
        for local_nb in 0..8usize {
            let t_ptr = kb_base.add(local_nb * tile_bytes) as *const u32;
            let y_col = local_nb * 16;
            let mut acc_lo = [_mm256_setzero_ps(); 8];
            let mut acc_hi = [_mm256_setzero_ps(); 8];
            for m in 0..batch_m {
                acc_lo[m] = _mm256_loadu_ps(y_acc[m].as_ptr().add(y_col));
                acc_hi[m] = _mm256_loadu_ps(y_acc[m].as_ptr().add(y_col + 8));
            }
            for g in 0..4usize {
                let g8 = g * 8;
                for c in 0..8usize {
                    let idx = g8 + c;
                    let w0 = std::ptr::read_unaligned(t_ptr.add(*plan.i0.get_unchecked(idx) as usize));
                    let w1 = std::ptr::read_unaligned(t_ptr.add(*plan.i1.get_unchecked(idx) as usize));
                    let w2 = std::ptr::read_unaligned(t_ptr.add(*plan.i2.get_unchecked(idx) as usize));
                    let sh = *plan.s.get_unchecked(idx) as u32;
                    let p01 = ((w0 as u64) << 32) | (w1 as u64);
                    let p12 = ((w1 as u64) << 32) | (w2 as u64);
                    *hi_arr.get_unchecked_mut(c) = ((p01 << sh) >> 32) as u32;
                    *lo_arr.get_unchecked_mut(c) = ((p12 << sh) >> 32) as u32;
                }
                let mut v_hi = _mm256_loadu_si256(hi_arr.as_ptr() as *const __m256i);
                let mut v_lo = _mm256_loadu_si256(lo_arr.as_ptr() as *const __m256i);
                let rows = [g * 2, g * 2 + 1, g * 2 + 8, g * 2 + 9];
                for q in 0..8usize {
                    let w = mul1_decode8_avx2(v_hi, v_mult, v_00ff, v_ones16, v_1024, v_kinv, v_kbias);
                    let r = rows[q & 3];
                    if q < 4 {
                        for m in 0..batch_m {
                            let xv = _mm256_set1_ps(*x_ptr.add(m * in_dim + x_off_kb + r));
                            acc_lo[m] = _mm256_fmadd_ps(xv, w, acc_lo[m]);
                        }
                    } else {
                        for m in 0..batch_m {
                            let xv = _mm256_set1_ps(*x_ptr.add(m * in_dim + x_off_kb + r));
                            acc_hi[m] = _mm256_fmadd_ps(xv, w, acc_hi[m]);
                        }
                    }
                    if q < 7 {
                        let (vs, vis) = if (q & 1) == 0 { (v_r9, v_ir9) } else { (v_r8, v_ir8) };
                        v_hi = _mm256_or_si256(_mm256_sllv_epi32(v_hi, vs), _mm256_srlv_epi32(v_lo, vis));
                        v_lo = _mm256_sllv_epi32(v_lo, vs);
                    }
                }
            }
            for m in 0..batch_m {
                _mm256_storeu_ps(y_acc[m].as_mut_ptr().add(y_col), acc_lo[m]);
                _mm256_storeu_ps(y_acc[m].as_mut_ptr().add(y_col + 8), acc_hi[m]);
            }
        }
    }
    for m in 0..batch_m {
        std::ptr::copy_nonoverlapping(y_acc[m].as_ptr(), y_ptr.add(m * 128), 128);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,fma,f16c")]
#[inline]
unsafe fn mul1_decode16_avx512(
    v_hi: std::arch::x86_64::__m512i,
    v_mult: std::arch::x86_64::__m512i,
    v_00ff: std::arch::x86_64::__m512i,
    v_ones16: std::arch::x86_64::__m512i,
    v_1024: std::arch::x86_64::__m512i,
    v_kinv: std::arch::x86_64::__m512,
    v_kbias: std::arch::x86_64::__m512,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let cw = _mm512_srli_epi32::<16>(v_hi);
    let prod = _mm512_mullo_epi32(cw, v_mult);
    let lo = _mm512_and_si512(prod, v_00ff);
    let hi = _mm512_and_si512(_mm512_srli_epi16::<8>(prod), v_00ff);
    let s16 = _mm512_add_epi16(lo, hi);
    let bsum = _mm512_madd_epi16(s16, v_ones16);
    let h_val = _mm512_cvtepi32_ps(_mm512_add_epi32(bsum, v_1024));
    let f = _mm512_fmadd_ps(h_val, v_kinv, v_kbias);
    let h = _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(f);
    _mm512_cvtph_ps(h)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,fma,f16c")]
unsafe fn exl3_mul1_chunk128_avx512_dispatch(
    trellis_ptr: *const u8,
    x_ptr: *const f32,
    y_ptr: *mut f32,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    plan: &Exl3TileBitPlan,
    batch_m: usize,
) {
    macro_rules! dispatch_m {
        ($r8:expr, $r9:expr, $ir8:expr, $ir9:expr) => {
            match batch_m {
                1 => exl3_mul1_chunk128_avx512_inner::<1, $r8, $r9, $ir8, $ir9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                2 => exl3_mul1_chunk128_avx512_inner::<2, $r8, $r9, $ir8, $ir9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                3 => exl3_mul1_chunk128_avx512_inner::<3, $r8, $r9, $ir8, $ir9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                4 => exl3_mul1_chunk128_avx512_inner::<4, $r8, $r9, $ir8, $ir9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                5 => exl3_mul1_chunk128_avx512_inner::<5, $r8, $r9, $ir8, $ir9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                6 => exl3_mul1_chunk128_avx512_inner::<6, $r8, $r9, $ir8, $ir9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                7 => exl3_mul1_chunk128_avx512_inner::<7, $r8, $r9, $ir8, $ir9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                _ => exl3_mul1_chunk128_avx512_inner::<8, $r8, $r9, $ir8, $ir9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
            }
        };
    }
    match (plan.r8, plan.r9) {
        (2, 2) => dispatch_m!(2, 2, 30, 30),
        (2, 3) => dispatch_m!(2, 3, 30, 29),
        (3, 3) => dispatch_m!(3, 3, 29, 29),
        (3, 4) => dispatch_m!(3, 4, 29, 28),
        (4, 4) => dispatch_m!(4, 4, 28, 28),
        (4, 5) => dispatch_m!(4, 5, 28, 27),
        (5, 5) => dispatch_m!(5, 5, 27, 27),
        (6, 6) => dispatch_m!(6, 6, 26, 26),
        _ => exl3_mul1_chunk128_avx2_generic(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan, batch_m),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,fma,f16c")]
unsafe fn exl3_mul1_chunk128_avx512_inner<const M: usize, const R8: u32, const R9: u32, const IR8: u32, const IR9: u32>(
    trellis_ptr: *const u8,
    x_ptr: *const f32,
    y_ptr: *mut f32,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    plan: &Exl3TileBitPlan,
) {
    use std::arch::x86_64::*;
    let in_dim = k_blocks * 16;
    let tile_bytes = plan.packed_u16 * 2;
    let row_bytes = n_blocks * tile_bytes;

    let v_mult = _mm512_set1_epi32(EXL3_MUL1_MULT as i32);
    let v_00ff = _mm512_set1_epi32(0x00FF_00FFu32 as i32);
    let v_ones16 = _mm512_set1_epi16(1);
    let v_1024 = _mm512_set1_epi32(1024);
    let v_kinv = _mm512_set1_ps(f16_to_f32(0x1EEEu16));
    let v_kbias = _mm512_set1_ps(f16_to_f32(0xC931u16));

    // Process 2 contiguous nb tiles per step (4 pairs = 8 nb = 128 cols)!
    // Store pair-interleaved [4 pairs][2 halves (lo/hi)][M][16 floats] in L1 stack!
    let mut y_pair_lo = [[_mm512_setzero_ps(); M]; 4];
    let mut y_pair_hi = [[_mm512_setzero_ps(); M]; 4];
    let mut hi_arr = [0u32; 16];
    let mut lo_arr = [0u32; 16];

    macro_rules! shift_pair512 {
        ($vh:ident, $vl:ident, $sh:ident, $rsh:ident) => {{
            $vh = _mm512_or_si512(_mm512_slli_epi32::<$sh>($vh), _mm512_srli_epi32::<$rsh>($vl));
            $vl = _mm512_slli_epi32::<$sh>($vl);
        }};
    }

    for kb in 0..k_blocks {
        let kb_base = trellis_ptr.add(kb * row_bytes + nb_start * tile_bytes);
        if kb + 2 < k_blocks {
            let pf = trellis_ptr.add((kb + 2) * row_bytes + nb_start * tile_bytes) as *const i8;
            for cl in 0..10 {
                _mm_prefetch::<_MM_HINT_T0>(pf.add(cl * 64));
            }
        }
        let x_off_kb = kb * 16;

        for pair in 0..4usize {
            let t0_ptr = kb_base.add((pair * 2) * tile_bytes) as *const u32;
            let t1_ptr = kb_base.add((pair * 2 + 1) * tile_bytes) as *const u32;
            let mut acc_lo = y_pair_lo[pair];
            let mut acc_hi = y_pair_hi[pair];

            for g in 0..4usize {
                let g8 = g * 8;
                for c in 0..8usize {
                    let idx = g8 + c;
                    let i0 = *plan.i0.get_unchecked(idx) as usize;
                    let i1 = *plan.i1.get_unchecked(idx) as usize;
                    let i2 = *plan.i2.get_unchecked(idx) as usize;
                    let sh = *plan.s.get_unchecked(idx) as u32;

                    let a0 = std::ptr::read_unaligned(t0_ptr.add(i0));
                    let a1 = std::ptr::read_unaligned(t0_ptr.add(i1));
                    let a2 = std::ptr::read_unaligned(t0_ptr.add(i2));
                    *hi_arr.get_unchecked_mut(c) = (((((a0 as u64) << 32) | (a1 as u64)) << sh) >> 32) as u32;
                    *lo_arr.get_unchecked_mut(c) = (((((a1 as u64) << 32) | (a2 as u64)) << sh) >> 32) as u32;

                    let b0 = std::ptr::read_unaligned(t1_ptr.add(i0));
                    let b1 = std::ptr::read_unaligned(t1_ptr.add(i1));
                    let b2 = std::ptr::read_unaligned(t1_ptr.add(i2));
                    *hi_arr.get_unchecked_mut(8 + c) = (((((b0 as u64) << 32) | (b1 as u64)) << sh) >> 32) as u32;
                    *lo_arr.get_unchecked_mut(8 + c) = (((((b1 as u64) << 32) | (b2 as u64)) << sh) >> 32) as u32;
                }
                let mut v_hi = _mm512_loadu_si512(hi_arr.as_ptr() as *const __m512i);
                let mut v_lo = _mm512_loadu_si512(lo_arr.as_ptr() as *const __m512i);

                let r0 = g * 2;
                let r1 = r0 + 1;
                let r2 = r0 + 8;
                let r3 = r0 + 9;

                // q=0 -> (r0, lo)
                let w = mul1_decode16_avx512(v_hi, v_mult, v_00ff, v_ones16, v_1024, v_kinv, v_kbias);
                for m in 0..M {
                    let xv = _mm512_set1_ps(*x_ptr.add(m * in_dim + x_off_kb + r0));
                    acc_lo[m] = _mm512_fmadd_ps(xv, w, acc_lo[m]);
                }
                shift_pair512!(v_hi, v_lo, R9, IR9);

                // q=1 -> (r1, lo)
                let w = mul1_decode16_avx512(v_hi, v_mult, v_00ff, v_ones16, v_1024, v_kinv, v_kbias);
                for m in 0..M {
                    let xv = _mm512_set1_ps(*x_ptr.add(m * in_dim + x_off_kb + r1));
                    acc_lo[m] = _mm512_fmadd_ps(xv, w, acc_lo[m]);
                }
                shift_pair512!(v_hi, v_lo, R8, IR8);

                // q=2 -> (r2, lo)
                let w = mul1_decode16_avx512(v_hi, v_mult, v_00ff, v_ones16, v_1024, v_kinv, v_kbias);
                for m in 0..M {
                    let xv = _mm512_set1_ps(*x_ptr.add(m * in_dim + x_off_kb + r2));
                    acc_lo[m] = _mm512_fmadd_ps(xv, w, acc_lo[m]);
                }
                shift_pair512!(v_hi, v_lo, R9, IR9);

                // q=3 -> (r3, lo)
                let w = mul1_decode16_avx512(v_hi, v_mult, v_00ff, v_ones16, v_1024, v_kinv, v_kbias);
                for m in 0..M {
                    let xv = _mm512_set1_ps(*x_ptr.add(m * in_dim + x_off_kb + r3));
                    acc_lo[m] = _mm512_fmadd_ps(xv, w, acc_lo[m]);
                }
                shift_pair512!(v_hi, v_lo, R8, IR8);

                // q=4 -> (r0, hi)
                let w = mul1_decode16_avx512(v_hi, v_mult, v_00ff, v_ones16, v_1024, v_kinv, v_kbias);
                for m in 0..M {
                    let xv = _mm512_set1_ps(*x_ptr.add(m * in_dim + x_off_kb + r0));
                    acc_hi[m] = _mm512_fmadd_ps(xv, w, acc_hi[m]);
                }
                shift_pair512!(v_hi, v_lo, R9, IR9);

                // q=5 -> (r1, hi)
                let w = mul1_decode16_avx512(v_hi, v_mult, v_00ff, v_ones16, v_1024, v_kinv, v_kbias);
                for m in 0..M {
                    let xv = _mm512_set1_ps(*x_ptr.add(m * in_dim + x_off_kb + r1));
                    acc_hi[m] = _mm512_fmadd_ps(xv, w, acc_hi[m]);
                }
                shift_pair512!(v_hi, v_lo, R8, IR8);

                // q=6 -> (r2, hi)
                let w = mul1_decode16_avx512(v_hi, v_mult, v_00ff, v_ones16, v_1024, v_kinv, v_kbias);
                for m in 0..M {
                    let xv = _mm512_set1_ps(*x_ptr.add(m * in_dim + x_off_kb + r2));
                    acc_hi[m] = _mm512_fmadd_ps(xv, w, acc_hi[m]);
                }
                shift_pair512!(v_hi, v_lo, R9, IR9);

                // q=7 -> (r3, hi)
                let w = mul1_decode16_avx512(v_hi, v_mult, v_00ff, v_ones16, v_1024, v_kinv, v_kbias);
                for m in 0..M {
                    let xv = _mm512_set1_ps(*x_ptr.add(m * in_dim + x_off_kb + r3));
                    acc_hi[m] = _mm512_fmadd_ps(xv, w, acc_hi[m]);
                }
            }

            y_pair_lo[pair] = acc_lo;
            y_pair_hi[pair] = acc_hi;
        }
    }

    // Unpack pair-interleaved ZMMs into contiguous [M][128] output
    let mut tmp_lo = [0.0f32; 16];
    let mut tmp_hi = [0.0f32; 16];
    for pair in 0..4usize {
        let c0 = pair * 32;
        for m in 0..M {
            _mm512_storeu_ps(tmp_lo.as_mut_ptr(), y_pair_lo[pair][m]);
            _mm512_storeu_ps(tmp_hi.as_mut_ptr(), y_pair_hi[pair][m]);
            let dst = y_ptr.add(m * 128 + c0);
            std::ptr::copy_nonoverlapping(tmp_lo.as_ptr(), dst, 8);
            std::ptr::copy_nonoverlapping(tmp_hi.as_ptr(), dst.add(8), 8);
            std::ptr::copy_nonoverlapping(tmp_lo.as_ptr().add(8), dst.add(16), 8);
            std::ptr::copy_nonoverlapping(tmp_hi.as_ptr().add(8), dst.add(24), 8);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,fma,f16c")]
unsafe fn exl3_mul1_chunk128_avx512_vbmi2_dispatch(
    trellis_ptr: *const u8,
    x_ptr: *const f32,
    y_ptr: *mut f32,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    plan: &Exl3TileBitPlan,
    batch_m: usize,
) {
    macro_rules! dispatch_vbmi2 {
        ($r8:expr, $r9:expr) => {
            match batch_m {
                1 => exl3_mul1_chunk128_avx512_vbmi2_inner::<1, $r8, $r9, $r8, $r9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                2 => exl3_mul1_chunk128_avx512_vbmi2_inner::<2, $r8, $r9, $r8, $r9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                3 => exl3_mul1_chunk128_avx512_vbmi2_inner::<3, $r8, $r9, $r8, $r9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                4 => exl3_mul1_chunk128_avx512_vbmi2_inner::<4, $r8, $r9, $r8, $r9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                5 => exl3_mul1_chunk128_avx512_vbmi2_inner::<5, $r8, $r9, $r8, $r9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                6 => exl3_mul1_chunk128_avx512_vbmi2_inner::<6, $r8, $r9, $r8, $r9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                7 => exl3_mul1_chunk128_avx512_vbmi2_inner::<7, $r8, $r9, $r8, $r9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                _ => exl3_mul1_chunk128_avx512_vbmi2_inner::<8, $r8, $r9, $r8, $r9>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
            }
        };
    }
    match (plan.r8, plan.r9) {
        (2, 2) => dispatch_vbmi2!(2, 2),
        (2, 3) => dispatch_vbmi2!(2, 3),
        (3, 3) => dispatch_vbmi2!(3, 3),
        (3, 4) => dispatch_vbmi2!(3, 4),
        (4, 4) => dispatch_vbmi2!(4, 4),
        _ => exl3_mul1_chunk128_avx512_dispatch(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan, batch_m),
    }
}

/// Exact integer EXL3 `mul1` decode (`w_int = dpbusd(0, cw * MULT, 0x01010101) in [0..=1020]`)
/// for bit-exact `EXACT-I14` (`VPDPWSSD`) CPU == GPU `IMMA.16832` execution!
/// Eliminates `_mm512_cvtepi32_ps` from all 16 inner loop steps!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn mul1_bsum16_i32_avx512_vnni(
    v_hi: std::arch::x86_64::__m512i,
    v_mult: std::arch::x86_64::__m512i,
    v_0101: std::arch::x86_64::__m512i,
    v_zero: std::arch::x86_64::__m512i,
) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    let cw = _mm512_srli_epi32::<16>(v_hi);
    let prod = _mm512_mullo_epi32(cw, v_mult);
    _mm512_dpbusd_epi32(v_zero, prod, v_0101)
}

/// Bit-exact `EXACT-I14` 32-element block quantizer (`q in [-16256..+16256]`, `scale = amax * (1/16256)`),
/// 0-ULP identical to GPU `emit_quant_store_i14` in `ptx_dsv41_exact.rs`!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn quantize_x32_i14_avx512(xp: *const f32, q_out: *mut i32) -> (f32, f32) {
    use std::arch::x86_64::*;
    let v0 = _mm512_loadu_ps(xp);
    let v1 = _mm512_loadu_ps(xp.add(16));
    let abs_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    let a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), abs_mask));
    let a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), abs_mask));
    let am16 = _mm512_max_ps(a0, a1);
    let am8 = _mm256_max_ps(_mm512_castps512_ps256(am16), _mm512_extractf32x8_ps::<1>(am16));
    let am4 = _mm_max_ps(_mm256_castps256_ps128(am8), _mm256_extractf128_ps::<1>(am8));
    let am2 = _mm_max_ps(am4, _mm_movehl_ps(am4, am4));
    let am1 = _mm_max_ss(am2, _mm_shuffle_ps::<1>(am2, am2));
    let amax = _mm_cvtss_f32(am1);
    if amax == 0.0 {
        let z = _mm512_setzero_si512();
        _mm512_storeu_si512(q_out as *mut __m512i, z);
        _mm512_storeu_si512(q_out.add(16) as *mut __m512i, z);
        return (0.0f32, 0.0f32);
    }
    let sc = amax * (1.0f32 / 16256.0f32);
    let isc = 16256.0f32 / amax;
    let v_isc = _mm512_set1_ps(isc);
    let v_lo = _mm512_set1_epi32(-16256);
    let v_hi = _mm512_set1_epi32(16256);
    let q0 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v0, v_isc)), v_lo), v_hi);
    let q1 = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v1, v_isc)), v_lo), v_hi);
    _mm512_storeu_si512(q_out as *mut __m512i, q0);
    _mm512_storeu_si512(q_out.add(16) as *mut __m512i, q1);
    let s16 = _mm512_add_epi32(q0, q1);
    let s8 = _mm256_add_epi32(_mm512_castsi512_si256(s16), _mm512_extracti64x4_epi64::<1>(s16));
    let s4 = _mm_add_epi32(_mm256_castsi256_si128(s8), _mm256_extracti128_si256::<1>(s8));
    let s2 = _mm_add_epi32(s4, _mm_srli_si128::<8>(s4));
    let s1 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
    let qsum = _mm_cvtsi128_si32(s1);
    (sc, qsum as f32)
}

/// Bit-exact AVX2 `EXACT-I14` 32-element block quantizer (`q in [-16256..+16256]`, `scale = amax * (1/16256)`),
/// 0-ULP identical to `quantize_x32_i14_avx512` and GPU `emit_quant_store_i14` in `ptx_dsv41_exact.rs`!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn quantize_x32_i14_avx2(xp: *const f32, q_out: *mut i32) -> (f32, f32) {
    use std::arch::x86_64::*;
    let v0 = _mm256_loadu_ps(xp);
    let v1 = _mm256_loadu_ps(xp.add(8));
    let v2 = _mm256_loadu_ps(xp.add(16));
    let v3 = _mm256_loadu_ps(xp.add(24));
    let abs_mask = _mm256_set1_epi32(0x7FFF_FFFFu32 as i32);
    let a0 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(v0), abs_mask));
    let a1 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(v1), abs_mask));
    let a2 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(v2), abs_mask));
    let a3 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(v3), abs_mask));
    let am8 = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
    let am4 = _mm_max_ps(_mm256_castps256_ps128(am8), _mm256_extractf128_ps::<1>(am8));
    let am2 = _mm_max_ps(am4, _mm_movehl_ps(am4, am4));
    let am1 = _mm_max_ss(am2, _mm_shuffle_ps::<1>(am2, am2));
    let amax = _mm_cvtss_f32(am1);
    if amax == 0.0 {
        let z = _mm256_setzero_si256();
        _mm256_storeu_si256(q_out as *mut __m256i, z);
        _mm256_storeu_si256(q_out.add(8) as *mut __m256i, z);
        _mm256_storeu_si256(q_out.add(16) as *mut __m256i, z);
        _mm256_storeu_si256(q_out.add(24) as *mut __m256i, z);
        return (0.0f32, 0.0f32);
    }
    let sc = amax * (1.0f32 / 16256.0f32);
    let isc = 16256.0f32 / amax;
    let v_isc = _mm256_set1_ps(isc);
    let v_lo = _mm256_set1_epi32(-16256);
    let v_hi = _mm256_set1_epi32(16256);
    let q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, v_isc)), v_lo), v_hi);
    let q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v1, v_isc)), v_lo), v_hi);
    let q2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v2, v_isc)), v_lo), v_hi);
    let q3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v3, v_isc)), v_lo), v_hi);
    _mm256_storeu_si256(q_out as *mut __m256i, q0);
    _mm256_storeu_si256(q_out.add(8) as *mut __m256i, q1);
    _mm256_storeu_si256(q_out.add(16) as *mut __m256i, q2);
    _mm256_storeu_si256(q_out.add(24) as *mut __m256i, q3);
    let s8 = _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3));
    let s4 = _mm_add_epi32(_mm256_castsi256_si128(s8), _mm256_extracti128_si256::<1>(s8));
    let s2 = _mm_add_epi32(s4, _mm_srli_si128::<8>(s4));
    let s1 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
    let qsum = _mm_cvtsi128_si32(s1);
    (sc, qsum as f32)
}

/// 16-wide 16-bit EXL3 `mul1` decode (`w_int = b0+b1+b2+b3 in [0..=1020]` packed as `16 x i16`):
/// decodes TWO consecutive 8-lane codeword vectors packed as `[cw_a[c], cw_b[c]]` in `cw_ab`
/// using 6 standard 1-cycle AVX2 instructions (`vpmullw + vpmulhuw + vpaddw + vpmaddubsw`),
/// ready for direct `_mm256_madd_epi16` (`VPMADDWD`) + `_mm256_add_epi32` (`VPADDD`)!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn mul1_bsum16_from_cw_avx2(
    cw_ab: std::arch::x86_64::__m256i,
    v_mlo: std::arch::x86_64::__m256i,
    v_mhi: std::arch::x86_64::__m256i,
    v_0101: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let p_lo = _mm256_mullo_epi16(cw_ab, v_mlo);
    let p_hi = _mm256_add_epi16(
        _mm256_mulhi_epu16(cw_ab, v_mlo),
        _mm256_mullo_epi16(cw_ab, v_mhi),
    );
    _mm256_add_epi16(
        _mm256_maddubs_epi16(p_lo, v_0101),
        _mm256_maddubs_epi16(p_hi, v_0101),
    )
}

/// Extract 8 16-bit codewords at cumulative left-shift `S` into bits `[15..0]` of each 32-bit lane
/// (bits `[31..16]` are ignored by `_mm256_blend_epi16::<0xAA>`). Zero serial shift dependency!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn extract_lo16_cw_avx2<const S: i32>(
    v_hi: std::arch::x86_64::__m256i,
    v_lo: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    match S {
        0 => _mm256_srli_epi32::<16>(v_hi),
        1 => _mm256_srli_epi32::<15>(v_hi),
        2 => _mm256_srli_epi32::<14>(v_hi),
        3 => _mm256_srli_epi32::<13>(v_hi),
        4 => _mm256_srli_epi32::<12>(v_hi),
        5 => _mm256_srli_epi32::<11>(v_hi),
        6 => _mm256_srli_epi32::<10>(v_hi),
        7 => _mm256_srli_epi32::<9>(v_hi),
        8 => _mm256_srli_epi32::<8>(v_hi),
        9 => _mm256_srli_epi32::<7>(v_hi),
        10 => _mm256_srli_epi32::<6>(v_hi),
        11 => _mm256_srli_epi32::<5>(v_hi),
        12 => _mm256_srli_epi32::<4>(v_hi),
        13 => _mm256_srli_epi32::<3>(v_hi),
        14 => _mm256_srli_epi32::<2>(v_hi),
        15 => _mm256_srli_epi32::<1>(v_hi),
        16 => v_hi,
        18 => _mm256_or_si256(_mm256_slli_epi32::<2>(v_hi), _mm256_srli_epi32::<30>(v_lo)),
        20 => _mm256_or_si256(_mm256_slli_epi32::<4>(v_hi), _mm256_srli_epi32::<28>(v_lo)),
        21 => _mm256_or_si256(_mm256_slli_epi32::<5>(v_hi), _mm256_srli_epi32::<27>(v_lo)),
        24 => _mm256_or_si256(_mm256_slli_epi32::<8>(v_hi), _mm256_srli_epi32::<24>(v_lo)),
        _ => unreachable!(),
    }
}

/// Extract 8 16-bit codewords at cumulative left-shift `S` into bits `[31..16]` of each 32-bit lane
/// (bits `[15..0]` are ignored by `_mm256_blend_epi16::<0xAA>`). Zero serial shift dependency!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn extract_hi16_cw_avx2<const S: i32>(
    v_hi: std::arch::x86_64::__m256i,
    v_lo: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    match S {
        1 => _mm256_slli_epi32::<1>(v_hi),
        2 => _mm256_slli_epi32::<2>(v_hi),
        3 => _mm256_slli_epi32::<3>(v_hi),
        4 => _mm256_slli_epi32::<4>(v_hi),
        5 => _mm256_slli_epi32::<5>(v_hi),
        6 => _mm256_slli_epi32::<6>(v_hi),
        7 => _mm256_slli_epi32::<7>(v_hi),
        8 => _mm256_slli_epi32::<8>(v_hi),
        9 => _mm256_slli_epi32::<9>(v_hi),
        10 => _mm256_slli_epi32::<10>(v_hi),
        11 => _mm256_slli_epi32::<11>(v_hi),
        12 => _mm256_slli_epi32::<12>(v_hi),
        13 => _mm256_slli_epi32::<13>(v_hi),
        14 => _mm256_slli_epi32::<14>(v_hi),
        15 => _mm256_slli_epi32::<15>(v_hi),
        16 => _mm256_slli_epi32::<16>(v_hi),
        18 => _mm256_or_si256(_mm256_slli_epi32::<18>(v_hi), _mm256_srli_epi32::<14>(v_lo)),
        20 => _mm256_or_si256(_mm256_slli_epi32::<20>(v_hi), _mm256_srli_epi32::<12>(v_lo)),
        21 => _mm256_or_si256(_mm256_slli_epi32::<21>(v_hi), _mm256_srli_epi32::<11>(v_lo)),
        25 => _mm256_or_si256(_mm256_slli_epi32::<25>(v_hi), _mm256_srli_epi32::<7>(v_lo)),
        28 => _mm256_or_si256(_mm256_slli_epi32::<28>(v_hi), _mm256_srli_epi32::<4>(v_lo)),
        _ => unreachable!(),
    }
}

/// Load `WORDS` (`8, 12, 16, 20, 24, 28, 32`) u32 trellis words into 4 AVX2 registers with exact
/// byte bounds (never reads past the tile!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_tile_words_avx2<const WORDS: usize>(
    p: *const i32,
    v_zero: std::arch::x86_64::__m256i,
) -> (
    std::arch::x86_64::__m256i,
    std::arch::x86_64::__m256i,
    std::arch::x86_64::__m256i,
    std::arch::x86_64::__m256i,
) {
    use std::arch::x86_64::*;
    match WORDS {
        8 => (_mm256_loadu_si256(p as *const __m256i), v_zero, v_zero, v_zero),
        12 => (
            _mm256_loadu_si256(p as *const __m256i),
            _mm256_zextsi128_si256(_mm_loadu_si128(p.add(8) as *const __m128i)),
            v_zero,
            v_zero,
        ),
        16 => (
            _mm256_loadu_si256(p as *const __m256i),
            _mm256_loadu_si256(p.add(8) as *const __m256i),
            v_zero,
            v_zero,
        ),
        20 => (
            _mm256_loadu_si256(p as *const __m256i),
            _mm256_loadu_si256(p.add(8) as *const __m256i),
            _mm256_zextsi128_si256(_mm_loadu_si128(p.add(16) as *const __m128i)),
            v_zero,
        ),
        24 => (
            _mm256_loadu_si256(p as *const __m256i),
            _mm256_loadu_si256(p.add(8) as *const __m256i),
            _mm256_loadu_si256(p.add(16) as *const __m256i),
            v_zero,
        ),
        28 => (
            _mm256_loadu_si256(p as *const __m256i),
            _mm256_loadu_si256(p.add(8) as *const __m256i),
            _mm256_loadu_si256(p.add(16) as *const __m256i),
            _mm256_zextsi128_si256(_mm_loadu_si128(p.add(24) as *const __m128i)),
        ),
        32 => (
            _mm256_loadu_si256(p as *const __m256i),
            _mm256_loadu_si256(p.add(8) as *const __m256i),
            _mm256_loadu_si256(p.add(16) as *const __m256i),
            _mm256_loadu_si256(p.add(24) as *const __m256i),
        ),
        _ => unreachable!(),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn perm_tile_word_avx2<const WORDS: usize>(
    t0: std::arch::x86_64::__m256i,
    t1: std::arch::x86_64::__m256i,
    t2: std::arch::x86_64::__m256i,
    t3: std::arch::x86_64::__m256i,
    idx: std::arch::x86_64::__m256i,
    sel1: std::arch::x86_64::__m256i,
    sel2: std::arch::x86_64::__m256i,
    sel3: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    if WORDS <= 8 {
        _mm256_permutevar8x32_epi32(t0, idx)
    } else if WORDS <= 16 {
        _mm256_blendv_epi8(
            _mm256_permutevar8x32_epi32(t0, idx),
            _mm256_permutevar8x32_epi32(t1, idx),
            sel1,
        )
    } else if WORDS <= 24 {
        let p01 = _mm256_blendv_epi8(
            _mm256_permutevar8x32_epi32(t0, idx),
            _mm256_permutevar8x32_epi32(t1, idx),
            sel1,
        );
        _mm256_blendv_epi8(p01, _mm256_permutevar8x32_epi32(t2, idx), sel2)
    } else {
        let p01 = _mm256_blendv_epi8(
            _mm256_permutevar8x32_epi32(t0, idx),
            _mm256_permutevar8x32_epi32(t1, idx),
            sel1,
        );
        let p23 = _mm256_blendv_epi8(
            _mm256_permutevar8x32_epi32(t2, idx),
            _mm256_permutevar8x32_epi32(t3, idx),
            sel3,
        );
        _mm256_blendv_epi8(p01, p23, sel2)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn exl3_mul1_strip_avx2_i14_dispatch(
    trellis_ptr: *const u8,
    x_ptr: *const f32,
    y_ptr: *mut f32,
    out_stride: usize,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    nb_count: usize,
    plan: &Exl3TileBitPlan,
    batch_m: usize,
) {
    let n_blk = k_blocks / 2;
    let use_stack = n_blk <= 160 && batch_m <= 8;
    let mut sc_stack: std::mem::MaybeUninit<[f32; 8 * 160]> = std::mem::MaybeUninit::uninit();
    let mut qp_stack: std::mem::MaybeUninit<[i32; 8 * 160 * 16]> = std::mem::MaybeUninit::uninit();
    let mut xs_stack = [0.0f32; 8];
    let mut sc_heap = if use_stack { Vec::new() } else { vec![0.0f32; batch_m * n_blk] };
    let mut qp_heap = if use_stack { Vec::new() } else { vec![0i32; batch_m * n_blk * 16] };
    let mut xs_heap = if use_stack { Vec::new() } else { vec![0.0f32; batch_m] };
    let sc_stride = if use_stack { 160usize } else { n_blk };
    let qp_stride = sc_stride * 16;
    let sc_ptr = if use_stack { sc_stack.as_mut_ptr() as *mut f32 } else { sc_heap.as_mut_ptr() };
    let qp_ptr = if use_stack { qp_stack.as_mut_ptr() as *mut i32 } else { qp_heap.as_mut_ptr() };
    let xs_ptr = if use_stack { xs_stack.as_mut_ptr() } else { xs_heap.as_mut_ptr() };
    exl3_quantize_x_i14_pairs_raw(
        x_ptr,
        sc_ptr,
        sc_stride,
        qp_ptr,
        qp_stride,
        xs_ptr,
        k_blocks,
        batch_m,
    );
    exl3_mul1_strip_avx2_i14_preq_dispatch(
        trellis_ptr,
        sc_ptr,
        sc_stride,
        qp_ptr,
        qp_stride,
        xs_ptr,
        y_ptr,
        out_stride,
        k_blocks,
        n_blocks,
        nb_start,
        nb_count,
        plan,
        batch_m,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn exl3_mul1_strip_avx2_i14_preq_dispatch(
    trellis_ptr: *const u8,
    sc_ptr: *const f32,
    sc_stride: usize,
    qp_ptr: *const i32,
    qp_stride: usize,
    x_sum_ptr: *const f32,
    y_ptr: *mut f32,
    out_stride: usize,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    nb_count: usize,
    plan: &Exl3TileBitPlan,
    batch_m: usize,
) {
    macro_rules! dispatch_avx2_strip {
        ($w:expr, $s1:expr, $s2:expr, $s3:expr, $s4:expr, $s5:expr, $s6:expr, $s7:expr) => {
            match batch_m {
                1 => exl3_mul1_strip_avx2_i14_inner::<1, $w, $s1, $s2, $s3, $s4, $s5, $s6, $s7, false>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, x_sum_ptr, y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, 0),
                2 => exl3_mul1_strip_avx2_i14_inner::<2, $w, $s1, $s2, $s3, $s4, $s5, $s6, $s7, false>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, x_sum_ptr, y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, 0),
                3 => exl3_mul1_strip_avx2_i14_inner::<3, $w, $s1, $s2, $s3, $s4, $s5, $s6, $s7, false>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, x_sum_ptr, y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, 0),
                4 => exl3_mul1_strip_avx2_i14_inner::<4, $w, $s1, $s2, $s3, $s4, $s5, $s6, $s7, false>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, x_sum_ptr, y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, 0),
                _ => exl3_mul1_strip_avx2_i14_bigm_inner::<$w, $s1, $s2, $s3, $s4, $s5, $s6, $s7, false>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, x_sum_ptr, y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, batch_m, 0),
            }
        };
    }
    match (plan.r8, plan.r9) {
        (1, 1) => dispatch_avx2_strip!(8, 1, 2, 3, 4, 5, 6, 7),
        (1, 2) => dispatch_avx2_strip!(12, 2, 3, 5, 6, 8, 9, 11),
        (2, 2) => dispatch_avx2_strip!(16, 2, 4, 6, 8, 10, 12, 14),
        (2, 3) => dispatch_avx2_strip!(20, 3, 5, 8, 10, 13, 15, 18),
        (3, 3) => dispatch_avx2_strip!(24, 3, 6, 9, 12, 15, 18, 21),
        (3, 4) => dispatch_avx2_strip!(28, 4, 7, 11, 14, 18, 21, 25),
        (4, 4) => dispatch_avx2_strip!(32, 4, 8, 12, 16, 20, 24, 28),
        _ => unreachable!(),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn exl3_mul1_strip_avx2_i14_preq_qslice_dispatch(
    trellis_ptr: *const u8,
    sc_ptr: *const f32,
    sc_stride: usize,
    qp_ptr: *const i32,
    qp_stride: usize,
    y_ptr: *mut f32,
    out_stride: usize,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    nb_count: usize,
    plan: &Exl3TileBitPlan,
    batch_m: usize,
    q_idx: usize,
) {
    let dummy_xs = [0.0f32; 8];
    macro_rules! dispatch_avx2_qslice {
        ($w:expr, $s1:expr, $s2:expr, $s3:expr, $s4:expr, $s5:expr, $s6:expr, $s7:expr) => {
            match batch_m {
                1 => exl3_mul1_strip_avx2_i14_inner::<1, $w, $s1, $s2, $s3, $s4, $s5, $s6, $s7, true>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, dummy_xs.as_ptr(), y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, q_idx),
                2 => exl3_mul1_strip_avx2_i14_inner::<2, $w, $s1, $s2, $s3, $s4, $s5, $s6, $s7, true>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, dummy_xs.as_ptr(), y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, q_idx),
                3 => exl3_mul1_strip_avx2_i14_inner::<3, $w, $s1, $s2, $s3, $s4, $s5, $s6, $s7, true>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, dummy_xs.as_ptr(), y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, q_idx),
                4 => exl3_mul1_strip_avx2_i14_inner::<4, $w, $s1, $s2, $s3, $s4, $s5, $s6, $s7, true>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, dummy_xs.as_ptr(), y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, q_idx),
                _ => exl3_mul1_strip_avx2_i14_bigm_inner::<$w, $s1, $s2, $s3, $s4, $s5, $s6, $s7, true>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, dummy_xs.as_ptr(), y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, batch_m, q_idx),
            }
        };
    }
    match (plan.r8, plan.r9) {
        (1, 1) => dispatch_avx2_qslice!(8, 1, 2, 3, 4, 5, 6, 7),
        (1, 2) => dispatch_avx2_qslice!(12, 2, 3, 5, 6, 8, 9, 11),
        (2, 2) => dispatch_avx2_qslice!(16, 2, 4, 6, 8, 10, 12, 14),
        (2, 3) => dispatch_avx2_qslice!(20, 3, 5, 8, 10, 13, 15, 18),
        (3, 3) => dispatch_avx2_qslice!(24, 3, 6, 9, 12, 15, 18, 21),
        (3, 4) => dispatch_avx2_qslice!(28, 4, 7, 11, 14, 18, 21, 25),
        (4, 4) => dispatch_avx2_qslice!(32, 4, 8, 12, 16, 20, 24, 28),
        _ => unreachable!(),
    }
}

/// Linear-streaming bit-exact `EXACT-I14` AVX2 (`VPMADDWD` + `VPADDD`) EXL3 `mul1` strip kernel
/// (`1.0..=4.0 bpw`, `words <= 32`, `k_blocks % 16 == 0`).
/// Zero store-to-load forwarding stalls (100% in-register `VPERMD` + `VPBLENDVB` + `VPSLLVD`/`VPSRLVD`),
/// zero serial shift chain, and `0-ULP` bit-for-bit identical to AVX-512 VNNI and GPU
/// `ptx_dsv41_exact.rs` (`dsv41_exl3_exact_{dual_,}grouped_f32`)!
/// Note: `y_ptr` is pre-offset to column `nb_start * 16` (or `0` for `chunk128`), so column `t`
/// writes to `y_ptr + m * out_stride + (sub_off + t) * 16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn exl3_mul1_strip_avx2_i14_inner<
    const M: usize,
    const WORDS: usize,
    const S1: i32,
    const S2: i32,
    const S3: i32,
    const S4: i32,
    const S5: i32,
    const S6: i32,
    const S7: i32,
    const SINGLE_Q: bool,
>(
    trellis_ptr: *const u8,
    sc_ptr_base: *const f32,
    sc_stride: usize,
    qp_ptr_base: *const i32,
    qp_stride: usize,
    x_sum_ptr: *const f32,
    y_ptr: *mut f32,
    out_stride: usize,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    nb_count: usize,
    plan: &Exl3TileBitPlan,
    q_idx: usize,
) {
    use std::arch::x86_64::*;
    const MAX_SUB_NB: usize = 160;
    const TILE_BLK: usize = 32;
    let tile_bytes = plan.packed_u16 * 2;
    let row_bytes = n_blocks * tile_bytes;

    let v_mlo = _mm256_set1_epi16((EXL3_MUL1_MULT & 0xFFFF) as u16 as i16);
    let v_mhi = _mm256_set1_epi16((EXL3_MUL1_MULT >> 16) as u16 as i16);
    let v_0101 = _mm256_set1_epi8(1);
    let v_zero = _mm256_setzero_si256();
    let k_inv = f16_to_f32(0x1EEEu16);
    let v_kinv_256 = _mm256_set1_ps(k_inv);

    let b_q = k_blocks / 16;
    let mut x_sum = [0.0f32; M];
    for m in 0..M {
        x_sum[m] = *x_sum_ptr.add(m);
    }

    // Precompute per-group (g=0..4) in-register permute indices, blend masks, and variable shifts.
    let mut g_idx = [[v_zero; 3]; 4];
    let mut g_sel1 = [[v_zero; 3]; 4];
    let mut g_sel2 = [[v_zero; 3]; 4];
    let mut g_sel3 = [[v_zero; 3]; 4];
    let mut g_shl = [v_zero; 4];
    let mut g_shr = [v_zero; 4];
    for g in 0..4usize {
        let mut shl_arr = [0i32; 8];
        let mut shr_arr = [0i32; 8];
        for c in 0..8usize {
            let s = plan.s[g * 8 + c] as i32;
            shl_arr[c] = s;
            shr_arr[c] = 32 - s;
        }
        g_shl[g] = _mm256_loadu_si256(shl_arr.as_ptr() as *const __m256i);
        g_shr[g] = _mm256_loadu_si256(shr_arr.as_ptr() as *const __m256i);
        let src_tables: [&[u8; 32]; 3] = [&plan.i0, &plan.i1, &plan.i2];
        for k in 0..3usize {
            let mut idx_arr = [0i32; 8];
            let mut s1_arr = [0i32; 8];
            let mut s2_arr = [0i32; 8];
            let mut s3_arr = [0i32; 8];
            for c in 0..8usize {
                let w = src_tables[k][g * 8 + c] as i32;
                idx_arr[c] = w & 7;
                s1_arr[c] = if (w & 8) != 0 { -1 } else { 0 };
                s2_arr[c] = if w >= 16 { -1 } else { 0 };
                s3_arr[c] = if w >= 24 { -1 } else { 0 };
            }
            g_idx[g][k] = _mm256_loadu_si256(idx_arr.as_ptr() as *const __m256i);
            g_sel1[g][k] = _mm256_loadu_si256(s1_arr.as_ptr() as *const __m256i);
            g_sel2[g][k] = _mm256_loadu_si256(s2_arr.as_ptr() as *const __m256i);
            g_sel3[g][k] = _mm256_loadu_si256(s3_arr.as_ptr() as *const __m256i);
        }
    }

    // Group -> qp slot pairs (matches `exl3_quantize_x_i14_pairs_raw` layout exactly):
    // g=0 -> (0, 2), g=1 -> (1, 3), g=2 -> (4, 6), g=3 -> (5, 7)
    macro_rules! step_strip_g_avx2 {
        ($t0:expr, $t1:expr, $t2:expr, $t3:expr, $g:expr, $iv0:expr, $iv1:expr, $iacc_lo:expr, $iacc_hi:expr) => {{
            let a0 = perm_tile_word_avx2::<WORDS>(
                $t0, $t1, $t2, $t3, g_idx[$g][0], g_sel1[$g][0], g_sel2[$g][0], g_sel3[$g][0],
            );
            let a1 = perm_tile_word_avx2::<WORDS>(
                $t0, $t1, $t2, $t3, g_idx[$g][1], g_sel1[$g][1], g_sel2[$g][1], g_sel3[$g][1],
            );
            let v_hi = _mm256_or_si256(
                _mm256_sllv_epi32(a0, g_shl[$g]),
                _mm256_srlv_epi32(a1, g_shr[$g]),
            );
            let v_lo = if S7 > 16 {
                let a2 = perm_tile_word_avx2::<WORDS>(
                    $t0, $t1, $t2, $t3, g_idx[$g][2], g_sel1[$g][2], g_sel2[$g][2], g_sel3[$g][2],
                );
                _mm256_or_si256(
                    _mm256_sllv_epi32(a1, g_shl[$g]),
                    _mm256_srlv_epi32(a2, g_shr[$g]),
                )
            } else {
                v_zero
            };

            // Pair 0 (slots 0 & 1 -> iacc_lo)
            let cw01 = _mm256_blend_epi16::<0xAA>(
                extract_lo16_cw_avx2::<0>(v_hi, v_lo),
                extract_hi16_cw_avx2::<S1>(v_hi, v_lo),
            );
            let w01 = mul1_bsum16_from_cw_avx2(cw01, v_mlo, v_mhi, v_0101);
            for m in 0..M {
                let iv = _mm256_set1_epi32($iv0[m]);
                $iacc_lo[m] = _mm256_add_epi32($iacc_lo[m], _mm256_madd_epi16(w01, iv));
            }

            // Pair 1 (slots 2 & 3 -> iacc_lo)
            let cw23 = _mm256_blend_epi16::<0xAA>(
                extract_lo16_cw_avx2::<S2>(v_hi, v_lo),
                extract_hi16_cw_avx2::<S3>(v_hi, v_lo),
            );
            let w23 = mul1_bsum16_from_cw_avx2(cw23, v_mlo, v_mhi, v_0101);
            for m in 0..M {
                let iv = _mm256_set1_epi32($iv1[m]);
                $iacc_lo[m] = _mm256_add_epi32($iacc_lo[m], _mm256_madd_epi16(w23, iv));
            }

            // Pair 2 (slots 4 & 5 -> iacc_hi)
            let cw45 = _mm256_blend_epi16::<0xAA>(
                extract_lo16_cw_avx2::<S4>(v_hi, v_lo),
                extract_hi16_cw_avx2::<S5>(v_hi, v_lo),
            );
            let w45 = mul1_bsum16_from_cw_avx2(cw45, v_mlo, v_mhi, v_0101);
            for m in 0..M {
                let iv = _mm256_set1_epi32($iv0[m]);
                $iacc_hi[m] = _mm256_add_epi32($iacc_hi[m], _mm256_madd_epi16(w45, iv));
            }

            // Pair 3 (slots 6 & 7 -> iacc_hi)
            let cw67 = _mm256_blend_epi16::<0xAA>(
                extract_lo16_cw_avx2::<S6>(v_hi, v_lo),
                extract_hi16_cw_avx2::<S7>(v_hi, v_lo),
            );
            let w67 = mul1_bsum16_from_cw_avx2(cw67, v_mlo, v_mhi, v_0101);
            for m in 0..M {
                let iv = _mm256_set1_epi32($iv1[m]);
                $iacc_hi[m] = _mm256_add_epi32($iacc_hi[m], _mm256_madd_epi16(w67, iv));
            }
        }};
    }

    let mut sub_off = 0usize;
    let mut tot_buf: [std::mem::MaybeUninit<[[__m256; M]; 2]>; MAX_SUB_NB] =
        [std::mem::MaybeUninit::uninit(); MAX_SUB_NB];
    let mut acc_buf: [std::mem::MaybeUninit<[[__m256; M]; 2]>; MAX_SUB_NB] =
        [std::mem::MaybeUninit::uninit(); MAX_SUB_NB];
    // L1D-resident single-row `iacc_blk` (`2 KB` at M=1, `16 KB` at M=8 < 32 KB Zen 3 L1D):
    let mut iacc_blk: std::mem::MaybeUninit<[[[__m256i; M]; 2]; TILE_BLK]> =
        std::mem::MaybeUninit::uninit();
    let iacc_ptr = iacc_blk.as_mut_ptr() as *mut [[__m256i; M]; 2];

    let q_lo = if SINGLE_Q { q_idx } else { 0usize };
    let q_hi = if SINGLE_Q { q_idx + 1 } else { 8usize };
    while sub_off < nb_count {
        let sub_n = (nb_count - sub_off).min(MAX_SUB_NB);
        if !SINGLE_Q {
            for t in 0..sub_n {
                tot_buf[t].write([[_mm256_setzero_ps(); M]; 2]);
            }
        }
        let tot = std::slice::from_raw_parts_mut(tot_buf.as_mut_ptr() as *mut [[__m256; M]; 2], sub_n);
        let acc = std::slice::from_raw_parts_mut(acc_buf.as_mut_ptr() as *mut [[__m256; M]; 2], sub_n);
        let mut kb_base = trellis_ptr.add(q_lo * b_q * 2 * row_bytes + (nb_start + sub_off) * tile_bytes);

        for q in q_lo..q_hi {
            for t in 0..sub_n {
                acc[t] = [[_mm256_setzero_ps(); M]; 2];
            }
            for b in (q * b_q)..((q + 1) * b_q) {
                let kb1_base = kb_base.add(row_bytes);
                let mut v_sc = [_mm256_setzero_ps(); M];
                for m in 0..M {
                    v_sc[m] = _mm256_set1_ps(*sc_ptr_base.add(m * sc_stride + b));
                }
                let mut t_blk = 0usize;
                while t_blk < sub_n {
                    let blk_len = (sub_n - t_blk).min(TILE_BLK);
                    // Pass 1: K-tile kh = 0 (`kb = 2*b`)
                    let mut iv = [[0i32; M]; 8];
                    for m in 0..M {
                        let qp = qp_ptr_base.add(m * qp_stride + b * 16);
                        for k in 0..8usize {
                            iv[k][m] = *qp.add(k);
                        }
                    }
                    let mut t0_ptr = kb_base.add(t_blk * tile_bytes);
                    for lt in 0..blk_len {
                        if lt + 6 < blk_len {
                            _mm_prefetch::<_MM_HINT_T0>(t0_ptr.add(6 * tile_bytes) as *const i8);
                        } else {
                            let nt = lt + 6 - blk_len;
                            if nt < blk_len {
                                _mm_prefetch::<_MM_HINT_T0>(kb1_base.add((t_blk + nt) * tile_bytes) as *const i8);
                            }
                        }
                        let (w0, w1, w2, w3) = load_tile_words_avx2::<WORDS>(t0_ptr as *const i32, v_zero);
                        let mut iacc_lo = [v_zero; M];
                        let mut iacc_hi = [v_zero; M];
                        step_strip_g_avx2!(w0, w1, w2, w3, 0, iv[0], iv[2], iacc_lo, iacc_hi);
                        step_strip_g_avx2!(w0, w1, w2, w3, 1, iv[1], iv[3], iacc_lo, iacc_hi);
                        step_strip_g_avx2!(w0, w1, w2, w3, 2, iv[4], iv[6], iacc_lo, iacc_hi);
                        step_strip_g_avx2!(w0, w1, w2, w3, 3, iv[5], iv[7], iacc_lo, iacc_hi);
                        (*iacc_ptr.add(lt))[0] = iacc_lo;
                        (*iacc_ptr.add(lt))[1] = iacc_hi;
                        t0_ptr = t0_ptr.add(tile_bytes);
                    }
                    // Pass 2: K-tile kh = 1 (`kb = 2*b + 1`)
                    for m in 0..M {
                        let qp = qp_ptr_base.add(m * qp_stride + b * 16 + 8);
                        for k in 0..8usize {
                            iv[k][m] = *qp.add(k);
                        }
                    }
                    let mut t1_ptr = kb1_base.add(t_blk * tile_bytes);
                    for lt in 0..blk_len {
                        let t = t_blk + lt;
                        if lt + 6 < blk_len {
                            _mm_prefetch::<_MM_HINT_T0>(t1_ptr.add(6 * tile_bytes) as *const i8);
                        }
                        let (w0, w1, w2, w3) = load_tile_words_avx2::<WORDS>(t1_ptr as *const i32, v_zero);
                        let mut iacc_lo = (*iacc_ptr.add(lt))[0];
                        let mut iacc_hi = (*iacc_ptr.add(lt))[1];
                        step_strip_g_avx2!(w0, w1, w2, w3, 0, iv[0], iv[2], iacc_lo, iacc_hi);
                        step_strip_g_avx2!(w0, w1, w2, w3, 1, iv[1], iv[3], iacc_lo, iacc_hi);
                        step_strip_g_avx2!(w0, w1, w2, w3, 2, iv[4], iv[6], iacc_lo, iacc_hi);
                        step_strip_g_avx2!(w0, w1, w2, w3, 3, iv[5], iv[7], iacc_lo, iacc_hi);
                        for m in 0..M {
                            acc[t][0][m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_lo[m]), v_sc[m], acc[t][0][m]);
                            acc[t][1][m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc_hi[m]), v_sc[m], acc[t][1][m]);
                        }
                        t1_ptr = t1_ptr.add(tile_bytes);
                    }
                    t_blk += blk_len;
                }
                kb_base = kb_base.add(2 * row_bytes);
            }
            if !SINGLE_Q {
                for t in 0..sub_n {
                    for m in 0..M {
                        tot[t][0][m] = _mm256_add_ps(tot[t][0][m], acc[t][0][m]);
                        tot[t][1][m] = _mm256_add_ps(tot[t][1][m], acc[t][1][m]);
                    }
                }
            }
        }

        if SINGLE_Q {
            for t in 0..sub_n {
                let col_off = (sub_off + t) * 16;
                for m in 0..M {
                    _mm256_storeu_ps(y_ptr.add(m * out_stride + col_off), acc[t][0][m]);
                    _mm256_storeu_ps(y_ptr.add(m * out_stride + col_off + 8), acc[t][1][m]);
                }
            }
        } else {
            for t in 0..sub_n {
                let col_off = (sub_off + t) * 16;
                for m in 0..M {
                    let v_bias = _mm256_set1_ps(x_sum[m]);
                    let lo256 = _mm256_fmadd_ps(tot[t][0][m], v_kinv_256, v_bias);
                    let hi256 = _mm256_fmadd_ps(tot[t][1][m], v_kinv_256, v_bias);
                    _mm256_storeu_ps(y_ptr.add(m * out_stride + col_off), lo256);
                    _mm256_storeu_ps(y_ptr.add(m * out_stride + col_off + 8), hi256);
                }
            }
        }
        sub_off += sub_n;
    }
}

/// 1-pass multi-token (`batch_m` in `9..=32`) bit-exact AVX2 `EXACT-I14` strip kernel:
/// decodes each EXL3 weight tile ONCE for up to 32 prefill tokens, cutting DRAM reads & EXL3
/// codeword decodes by 2x-4x during 2K/32K prefill while staying 0-ULP bit-identical to `M = 1`!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn exl3_mul1_strip_avx2_i14_bigm_inner<
    const WORDS: usize,
    const S1: i32,
    const S2: i32,
    const S3: i32,
    const S4: i32,
    const S5: i32,
    const S6: i32,
    const S7: i32,
    const SINGLE_Q: bool,
>(
    trellis_ptr: *const u8,
    sc_ptr_base: *const f32,
    sc_stride: usize,
    qp_ptr_base: *const i32,
    qp_stride: usize,
    x_sum_ptr: *const f32,
    y_ptr: *mut f32,
    out_stride: usize,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    nb_count: usize,
    plan: &Exl3TileBitPlan,
    batch_m: usize,
    q_idx: usize,
) {
    use std::arch::x86_64::*;
    const MAX_BIG_M: usize = 32;
    const MAX_SUB_NB: usize = 32;
    debug_assert!((1..=MAX_BIG_M).contains(&batch_m));
    let tile_bytes = plan.packed_u16 * 2;
    let row_bytes = n_blocks * tile_bytes;

    let v_mlo = _mm256_set1_epi16((EXL3_MUL1_MULT & 0xFFFF) as u16 as i16);
    let v_mhi = _mm256_set1_epi16((EXL3_MUL1_MULT >> 16) as u16 as i16);
    let v_0101 = _mm256_set1_epi8(1);
    let v_zero = _mm256_setzero_si256();
    let k_inv = f16_to_f32(0x1EEEu16);
    let v_kinv_256 = _mm256_set1_ps(k_inv);

    let b_q = k_blocks / 16;
    let mut x_sum = [0.0f32; MAX_BIG_M];
    for m in 0..batch_m {
        x_sum[m] = *x_sum_ptr.add(m);
    }

    let mut g_idx = [[v_zero; 3]; 4];
    let mut g_sel1 = [[v_zero; 3]; 4];
    let mut g_sel2 = [[v_zero; 3]; 4];
    let mut g_sel3 = [[v_zero; 3]; 4];
    let mut g_shl = [v_zero; 4];
    let mut g_shr = [v_zero; 4];
    for g in 0..4usize {
        let mut shl_arr = [0i32; 8];
        let mut shr_arr = [0i32; 8];
        for c in 0..8usize {
            let s = plan.s[g * 8 + c] as i32;
            shl_arr[c] = s;
            shr_arr[c] = 32 - s;
        }
        g_shl[g] = _mm256_loadu_si256(shl_arr.as_ptr() as *const __m256i);
        g_shr[g] = _mm256_loadu_si256(shr_arr.as_ptr() as *const __m256i);
        let src_tables: [&[u8; 32]; 3] = [&plan.i0, &plan.i1, &plan.i2];
        for k in 0..3usize {
            let mut idx_arr = [0i32; 8];
            let mut s1_arr = [0i32; 8];
            let mut s2_arr = [0i32; 8];
            let mut s3_arr = [0i32; 8];
            for c in 0..8usize {
                let w = src_tables[k][g * 8 + c] as i32;
                idx_arr[c] = w & 7;
                s1_arr[c] = if (w & 8) != 0 { -1 } else { 0 };
                s2_arr[c] = if w >= 16 { -1 } else { 0 };
                s3_arr[c] = if w >= 24 { -1 } else { 0 };
            }
            g_idx[g][k] = _mm256_loadu_si256(idx_arr.as_ptr() as *const __m256i);
            g_sel1[g][k] = _mm256_loadu_si256(s1_arr.as_ptr() as *const __m256i);
            g_sel2[g][k] = _mm256_loadu_si256(s2_arr.as_ptr() as *const __m256i);
            g_sel3[g][k] = _mm256_loadu_si256(s3_arr.as_ptr() as *const __m256i);
        }
    }

    macro_rules! decode_tile_bsum_g_avx2 {
        ($t0:expr, $t1:expr, $t2:expr, $t3:expr, $g:expr, $wlo:expr, $whi:expr, $k0:expr, $k1:expr) => {{
            let a0 = perm_tile_word_avx2::<WORDS>(
                $t0, $t1, $t2, $t3, g_idx[$g][0], g_sel1[$g][0], g_sel2[$g][0], g_sel3[$g][0],
            );
            let a1 = perm_tile_word_avx2::<WORDS>(
                $t0, $t1, $t2, $t3, g_idx[$g][1], g_sel1[$g][1], g_sel2[$g][1], g_sel3[$g][1],
            );
            let v_hi = _mm256_or_si256(
                _mm256_sllv_epi32(a0, g_shl[$g]),
                _mm256_srlv_epi32(a1, g_shr[$g]),
            );
            let v_lo = if S7 > 16 {
                let a2 = perm_tile_word_avx2::<WORDS>(
                    $t0, $t1, $t2, $t3, g_idx[$g][2], g_sel1[$g][2], g_sel2[$g][2], g_sel3[$g][2],
                );
                _mm256_or_si256(
                    _mm256_sllv_epi32(a1, g_shl[$g]),
                    _mm256_srlv_epi32(a2, g_shr[$g]),
                )
            } else {
                v_zero
            };

            let cw01 = _mm256_blend_epi16::<0xAA>(
                extract_lo16_cw_avx2::<0>(v_hi, v_lo),
                extract_hi16_cw_avx2::<S1>(v_hi, v_lo),
            );
            *$wlo.add($k0) = mul1_bsum16_from_cw_avx2(cw01, v_mlo, v_mhi, v_0101);
            let cw23 = _mm256_blend_epi16::<0xAA>(
                extract_lo16_cw_avx2::<S2>(v_hi, v_lo),
                extract_hi16_cw_avx2::<S3>(v_hi, v_lo),
            );
            *$wlo.add($k1) = mul1_bsum16_from_cw_avx2(cw23, v_mlo, v_mhi, v_0101);
            let cw45 = _mm256_blend_epi16::<0xAA>(
                extract_lo16_cw_avx2::<S4>(v_hi, v_lo),
                extract_hi16_cw_avx2::<S5>(v_hi, v_lo),
            );
            *$whi.add($k0) = mul1_bsum16_from_cw_avx2(cw45, v_mlo, v_mhi, v_0101);
            let cw67 = _mm256_blend_epi16::<0xAA>(
                extract_lo16_cw_avx2::<S6>(v_hi, v_lo),
                extract_hi16_cw_avx2::<S7>(v_hi, v_lo),
            );
            *$whi.add($k1) = mul1_bsum16_from_cw_avx2(cw67, v_mlo, v_mhi, v_0101);
        }};
    }

    let mut sub_off = 0usize;
    let mut tot_buf: [std::mem::MaybeUninit<[[__m256; MAX_BIG_M]; 2]>; MAX_SUB_NB] =
        [std::mem::MaybeUninit::uninit(); MAX_SUB_NB];
    let mut acc_buf: [std::mem::MaybeUninit<[[__m256; MAX_BIG_M]; 2]>; MAX_SUB_NB] =
        [std::mem::MaybeUninit::uninit(); MAX_SUB_NB];
    let mut w_lo_buf: std::mem::MaybeUninit<[__m256i; 16]> = std::mem::MaybeUninit::uninit();
    let mut w_hi_buf: std::mem::MaybeUninit<[__m256i; 16]> = std::mem::MaybeUninit::uninit();
    let w_lo_ptr = w_lo_buf.as_mut_ptr() as *mut __m256i;
    let w_hi_ptr = w_hi_buf.as_mut_ptr() as *mut __m256i;
    let mut v_sc = [_mm256_setzero_ps(); MAX_BIG_M];

    let q_lo = if SINGLE_Q { q_idx } else { 0usize };
    let q_hi = if SINGLE_Q { q_idx + 1 } else { 8usize };
    while sub_off < nb_count {
        let sub_n = (nb_count - sub_off).min(MAX_SUB_NB);
        let tot = std::slice::from_raw_parts_mut(tot_buf.as_mut_ptr() as *mut [[__m256; MAX_BIG_M]; 2], sub_n);
        let acc = std::slice::from_raw_parts_mut(acc_buf.as_mut_ptr() as *mut [[__m256; MAX_BIG_M]; 2], sub_n);
        if !SINGLE_Q {
            for t in 0..sub_n {
                for m in 0..batch_m {
                    tot[t][0][m] = _mm256_setzero_ps();
                    tot[t][1][m] = _mm256_setzero_ps();
                }
            }
        }
        let mut kb_base = trellis_ptr.add(q_lo * b_q * 2 * row_bytes + (nb_start + sub_off) * tile_bytes);

        for q in q_lo..q_hi {
            for t in 0..sub_n {
                for m in 0..batch_m {
                    acc[t][0][m] = _mm256_setzero_ps();
                    acc[t][1][m] = _mm256_setzero_ps();
                }
            }
            for b in (q * b_q)..((q + 1) * b_q) {
                let kb1_base = kb_base.add(row_bytes);
                for m in 0..batch_m {
                    v_sc[m] = _mm256_set1_ps(*sc_ptr_base.add(m * sc_stride + b));
                }
                let mut t0_ptr = kb_base;
                let mut t1_ptr = kb1_base;
                for t in 0..sub_n {
                    if t + 4 < sub_n {
                        _mm_prefetch::<_MM_HINT_T0>(t0_ptr.add(4 * tile_bytes) as *const i8);
                        _mm_prefetch::<_MM_HINT_T0>(t1_ptr.add(4 * tile_bytes) as *const i8);
                    }
                    // Decode both K-tiles ONCE into L1D `w_lo[0..16], w_hi[0..16]` in exact `qp` order!
                    let (w0, w1, w2, w3) = load_tile_words_avx2::<WORDS>(t0_ptr as *const i32, v_zero);
                    decode_tile_bsum_g_avx2!(w0, w1, w2, w3, 0, w_lo_ptr, w_hi_ptr, 0, 2);
                    decode_tile_bsum_g_avx2!(w0, w1, w2, w3, 1, w_lo_ptr, w_hi_ptr, 1, 3);
                    decode_tile_bsum_g_avx2!(w0, w1, w2, w3, 2, w_lo_ptr, w_hi_ptr, 4, 6);
                    decode_tile_bsum_g_avx2!(w0, w1, w2, w3, 3, w_lo_ptr, w_hi_ptr, 5, 7);
                    let (w0, w1, w2, w3) = load_tile_words_avx2::<WORDS>(t1_ptr as *const i32, v_zero);
                    decode_tile_bsum_g_avx2!(w0, w1, w2, w3, 0, w_lo_ptr, w_hi_ptr, 8, 10);
                    decode_tile_bsum_g_avx2!(w0, w1, w2, w3, 1, w_lo_ptr, w_hi_ptr, 9, 11);
                    decode_tile_bsum_g_avx2!(w0, w1, w2, w3, 2, w_lo_ptr, w_hi_ptr, 12, 14);
                    decode_tile_bsum_g_avx2!(w0, w1, w2, w3, 3, w_lo_ptr, w_hi_ptr, 13, 15);

                    // 4-token register-blocked dot product: 8 accumulators + 2 weights + 4 q = 14 <= 16 YMMs!
                    // ZERO stack spills, ZERO `iacc` stack stores, 100% 2/cyc VPMADDWD saturation!
                    let mut m0 = 0usize;
                    while m0 + 4 <= batch_m {
                        let mut il0 = v_zero;
                        let mut il1 = v_zero;
                        let mut il2 = v_zero;
                        let mut il3 = v_zero;
                        let mut ih0 = v_zero;
                        let mut ih1 = v_zero;
                        let mut ih2 = v_zero;
                        let mut ih3 = v_zero;
                        let qp0 = qp_ptr_base.add(m0 * qp_stride + b * 16);
                        let qp1 = qp_ptr_base.add((m0 + 1) * qp_stride + b * 16);
                        let qp2 = qp_ptr_base.add((m0 + 2) * qp_stride + b * 16);
                        let qp3 = qp_ptr_base.add((m0 + 3) * qp_stride + b * 16);
                        for k in 0..16usize {
                            let wl = *w_lo_ptr.add(k);
                            let wh = *w_hi_ptr.add(k);
                            let q0 = _mm256_set1_epi32(*qp0.add(k));
                            let q1 = _mm256_set1_epi32(*qp1.add(k));
                            let q2 = _mm256_set1_epi32(*qp2.add(k));
                            let q3 = _mm256_set1_epi32(*qp3.add(k));
                            il0 = _mm256_add_epi32(il0, _mm256_madd_epi16(wl, q0));
                            ih0 = _mm256_add_epi32(ih0, _mm256_madd_epi16(wh, q0));
                            il1 = _mm256_add_epi32(il1, _mm256_madd_epi16(wl, q1));
                            ih1 = _mm256_add_epi32(ih1, _mm256_madd_epi16(wh, q1));
                            il2 = _mm256_add_epi32(il2, _mm256_madd_epi16(wl, q2));
                            ih2 = _mm256_add_epi32(ih2, _mm256_madd_epi16(wh, q2));
                            il3 = _mm256_add_epi32(il3, _mm256_madd_epi16(wl, q3));
                            ih3 = _mm256_add_epi32(ih3, _mm256_madd_epi16(wh, q3));
                        }
                        acc[t][0][m0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(il0), v_sc[m0], acc[t][0][m0]);
                        acc[t][1][m0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ih0), v_sc[m0], acc[t][1][m0]);
                        acc[t][0][m0 + 1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(il1), v_sc[m0 + 1], acc[t][0][m0 + 1]);
                        acc[t][1][m0 + 1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ih1), v_sc[m0 + 1], acc[t][1][m0 + 1]);
                        acc[t][0][m0 + 2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(il2), v_sc[m0 + 2], acc[t][0][m0 + 2]);
                        acc[t][1][m0 + 2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ih2), v_sc[m0 + 2], acc[t][1][m0 + 2]);
                        acc[t][0][m0 + 3] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(il3), v_sc[m0 + 3], acc[t][0][m0 + 3]);
                        acc[t][1][m0 + 3] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ih3), v_sc[m0 + 3], acc[t][1][m0 + 3]);
                        m0 += 4;
                    }
                    while m0 < batch_m {
                        let mut il = v_zero;
                        let mut ih = v_zero;
                        let qp = qp_ptr_base.add(m0 * qp_stride + b * 16);
                        for k in 0..16usize {
                            let qv = _mm256_set1_epi32(*qp.add(k));
                            il = _mm256_add_epi32(il, _mm256_madd_epi16(*w_lo_ptr.add(k), qv));
                            ih = _mm256_add_epi32(ih, _mm256_madd_epi16(*w_hi_ptr.add(k), qv));
                        }
                        acc[t][0][m0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(il), v_sc[m0], acc[t][0][m0]);
                        acc[t][1][m0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ih), v_sc[m0], acc[t][1][m0]);
                        m0 += 1;
                    }
                    t0_ptr = t0_ptr.add(tile_bytes);
                    t1_ptr = t1_ptr.add(tile_bytes);
                }
                kb_base = kb_base.add(2 * row_bytes);
            }
            if !SINGLE_Q {
                for t in 0..sub_n {
                    for m in 0..batch_m {
                        tot[t][0][m] = _mm256_add_ps(tot[t][0][m], acc[t][0][m]);
                        tot[t][1][m] = _mm256_add_ps(tot[t][1][m], acc[t][1][m]);
                    }
                }
            }
        }

        if SINGLE_Q {
            for t in 0..sub_n {
                let col_off = (sub_off + t) * 16;
                for m in 0..batch_m {
                    _mm256_storeu_ps(y_ptr.add(m * out_stride + col_off), acc[t][0][m]);
                    _mm256_storeu_ps(y_ptr.add(m * out_stride + col_off + 8), acc[t][1][m]);
                }
            }
        } else {
            for t in 0..sub_n {
                let col_off = (sub_off + t) * 16;
                for m in 0..batch_m {
                    let v_bias = _mm256_set1_ps(x_sum[m]);
                    let lo256 = _mm256_fmadd_ps(tot[t][0][m], v_kinv_256, v_bias);
                    let hi256 = _mm256_fmadd_ps(tot[t][1][m], v_kinv_256, v_bias);
                    _mm256_storeu_ps(y_ptr.add(m * out_stride + col_off), lo256);
                    _mm256_storeu_ps(y_ptr.add(m * out_stride + col_off + 8), hi256);
                }
            }
        }
        sub_off += sub_n;
    }
}

/// Load `WORDS` (`8, 12, 16, 20, 24, 28, 32`) u32 trellis words using 100% UNMASKED SIMD loads.
/// Eliminates the severe AMD Zen 5 masked-`vmovdqu32` LSU stall on `2.5 / 3.0 / 3.5 bpw` tiles!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn load_tile_words_unmasked<const WORDS: usize>(
    p: *const i32,
    v_zero: std::arch::x86_64::__m512i,
) -> (std::arch::x86_64::__m512i, std::arch::x86_64::__m512i) {
    use std::arch::x86_64::*;
    match WORDS {
        8 => (_mm512_zextsi256_si512(_mm256_loadu_si256(p as *const __m256i)), v_zero),
        12 => {
            let lo256 = _mm256_loadu_si256(p as *const __m256i);
            let hi128 = _mm_loadu_si128(p.add(8) as *const __m128i);
            let t_lo = _mm512_inserti64x4::<1>(_mm512_zextsi256_si512(lo256), _mm256_zextsi128_si256(hi128));
            (t_lo, v_zero)
        }
        16 => (_mm512_loadu_si512(p as *const __m512i), v_zero),
        20 => (
            _mm512_loadu_si512(p as *const __m512i),
            _mm512_zextsi128_si512(_mm_loadu_si128(p.add(16) as *const __m128i)),
        ),
        24 => (
            _mm512_loadu_si512(p as *const __m512i),
            _mm512_zextsi256_si512(_mm256_loadu_si256(p.add(16) as *const __m256i)),
        ),
        28 => {
            let lo256 = _mm256_loadu_si256(p.add(16) as *const __m256i);
            let hi128 = _mm_loadu_si128(p.add(24) as *const __m128i);
            let t_hi = _mm512_inserti64x4::<1>(_mm512_zextsi256_si512(lo256), _mm256_zextsi128_si256(hi128));
            (_mm512_loadu_si512(p as *const __m512i), t_hi)
        }
        32 => (
            _mm512_loadu_si512(p as *const __m512i),
            _mm512_loadu_si512(p.add(16) as *const __m512i),
        ),
        _ => unreachable!(),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,avx512vnni,fma,f16c")]
unsafe fn exl3_mul1_chunk128_avx512_vbmi2_vnni_dispatch(
    trellis_ptr: *const u8,
    x_ptr: *const f32,
    y_ptr: *mut f32,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    plan: &Exl3TileBitPlan,
    batch_m: usize,
) {
    macro_rules! dispatch_vnni {
        ($r8:expr, $r9:expr, $w:expr) => {
            match batch_m {
                1 => exl3_mul1_chunk128_avx512_vbmi2_vnni_inner::<1, $r8, $r9, $r8, $r9, $w>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                2 => exl3_mul1_chunk128_avx512_vbmi2_vnni_inner::<2, $r8, $r9, $r8, $r9, $w>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                3 => exl3_mul1_chunk128_avx512_vbmi2_vnni_inner::<3, $r8, $r9, $r8, $r9, $w>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                4 => exl3_mul1_chunk128_avx512_vbmi2_vnni_inner::<4, $r8, $r9, $r8, $r9, $w>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                5 => exl3_mul1_chunk128_avx512_vbmi2_vnni_inner::<5, $r8, $r9, $r8, $r9, $w>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                6 => exl3_mul1_chunk128_avx512_vbmi2_vnni_inner::<6, $r8, $r9, $r8, $r9, $w>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                7 => exl3_mul1_chunk128_avx512_vbmi2_vnni_inner::<7, $r8, $r9, $r8, $r9, $w>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
                _ => exl3_mul1_chunk128_avx512_vbmi2_vnni_inner::<8, $r8, $r9, $r8, $r9, $w>(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan),
            }
        };
    }
    match (plan.r8, plan.r9) {
        (1, 1) => dispatch_vnni!(1, 1, 8),
        (1, 2) => dispatch_vnni!(1, 2, 12),
        (2, 2) => dispatch_vnni!(2, 2, 16),
        (2, 3) => dispatch_vnni!(2, 3, 20),
        (3, 3) => dispatch_vnni!(3, 3, 24),
        (3, 4) => dispatch_vnni!(3, 4, 28),
        (4, 4) => dispatch_vnni!(4, 4, 32),
        _ => exl3_mul1_chunk128_avx512_dispatch(trellis_ptr, x_ptr, y_ptr, k_blocks, n_blocks, nb_start, plan, batch_m),
    }
}

/// Zero-spill bit-exact `EXACT-I14` `VPDPWSSD` AVX-512 VBMI2 + VNNI EXL3 `mul1` kernel
/// (`1.0..=4.0 bpw`, `words <= 32`, `k_blocks % 16 == 0`).
/// Accumulates exact `s32` block dot products over `K = 32` (`2` EXL3 K-tiles) via single-cycle
/// `_mm512_dpwssd_epi32` with ZERO inner-loop float conversions, guaranteeing `0-ULP` bit-for-bit
/// parity with GPU `ptx_dsv41_exact.rs` (`m1`, `m8`, and `IMMA.16832` `m32`)!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,avx512vnni,fma,f16c")]
unsafe fn exl3_mul1_chunk128_avx512_vbmi2_vnni_inner<const M: usize, const R8: i32, const R9: i32, const R8U: u32, const R9U: u32, const WORDS: usize>(
    trellis_ptr: *const u8,
    x_ptr: *const f32,
    y_ptr: *mut f32,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    plan: &Exl3TileBitPlan,
) {
    use std::arch::x86_64::*;
    let in_dim = k_blocks * 16;
    let tile_bytes = plan.packed_u16 * 2;
    let row_bytes = n_blocks * tile_bytes;
    let n_cl_half = (4 * tile_bytes + 63) / 64;

    let v_mult = _mm512_set1_epi32(EXL3_MUL1_MULT as i32);
    let v_0101 = _mm512_set1_epi8(1);
    let v_zero = _mm512_setzero_si512();
    let k_inv = f16_to_f32(0x1EEEu16);
    let k_bias = f16_to_f32(0xC931u16);
    let c0 = 1024.0f32 * k_inv + k_bias;

    // Pre-quantize all `n_blk = k_blocks / 2` blocks of 32 activations into exact `EXACT-I14`
    // and compute bit-exact K-split-8 `x_sum[m] = (sum_q sum_b fma(qsum_f32, sc, xs_q)) * c0`!
    let n_blk = k_blocks / 2;
    let b_q = k_blocks / 16;
    let mut x_sum = [0.0f32; M];
    let mut sc_vec = vec![0.0f32; M * n_blk];
    let mut q_vec = vec![0i32; M * n_blk * 32];
    for m in 0..M {
        let xp = x_ptr.add(m * in_dim);
        let qm = q_vec.as_mut_ptr().add(m * n_blk * 32);
        let scm = sc_vec.as_mut_ptr().add(m * n_blk);
        let mut s_tot = 0.0f32;
        for q in 0..8usize {
            let mut xs_q = 0.0f32;
            for b in (q * b_q)..((q + 1) * b_q) {
                let (sc, qsum_f) = quantize_x32_i14_avx512(xp.add(b * 32), qm.add(b * 32));
                *scm.add(b) = sc;
                xs_q = qsum_f.mul_add(sc, xs_q);
            }
            s_tot += xs_q;
        }
        x_sum[m] = s_tot * c0;
    }

    let mut i0_u32 = [0i32; 32];
    let mut i1_u32 = [0i32; 32];
    let mut i2_u32 = [0i32; 32];
    let mut sh_u32 = [0i32; 32];
    for idx in 0..32 {
        i0_u32[idx] = plan.i0[idx] as i32;
        i1_u32[idx] = plan.i1[idx] as i32;
        i2_u32[idx] = plan.i2[idx] as i32;
        sh_u32[idx] = plan.s[idx] as i32;
    }
    let idx0_01 = _mm512_loadu_si512(i0_u32.as_ptr() as *const __m512i);
    let idx1_01 = _mm512_loadu_si512(i1_u32.as_ptr() as *const __m512i);
    let idx2_01 = _mm512_loadu_si512(i2_u32.as_ptr() as *const __m512i);
    let sh_01 = _mm512_loadu_si512(sh_u32.as_ptr() as *const __m512i);
    let idx0_23 = _mm512_loadu_si512(i0_u32.as_ptr().add(16) as *const __m512i);
    let idx1_23 = _mm512_loadu_si512(i1_u32.as_ptr().add(16) as *const __m512i);
    let idx2_23 = _mm512_loadu_si512(i2_u32.as_ptr().add(16) as *const __m512i);
    let sh_23 = _mm512_loadu_si512(sh_u32.as_ptr().add(16) as *const __m512i);

    macro_rules! step_pair_g_i14 {
        ($t_lo:expr, $t_hi:expr, $i0:expr, $i1:expr, $i2:expr, $sh:expr, $iv:expr, $iacc_lo:expr, $iacc_hi:expr) => {{
            let (a0, a1, a2) = if WORDS <= 16 {
                (
                    _mm512_permutexvar_epi32($i0, $t_lo),
                    _mm512_permutexvar_epi32($i1, $t_lo),
                    _mm512_permutexvar_epi32($i2, $t_lo),
                )
            } else {
                (
                    _mm512_permutex2var_epi32($t_lo, $i0, $t_hi),
                    _mm512_permutex2var_epi32($t_lo, $i1, $t_hi),
                    _mm512_permutex2var_epi32($t_lo, $i2, $t_hi),
                )
            };
            let mut v_hi = _mm512_shldv_epi32(a0, a1, $sh);
            let mut v_lo = _mm512_shldv_epi32(a1, a2, $sh);

            macro_rules! dp_m {
                ($slot:expr, $acc:expr) => {{
                    let w = mul1_bsum16_i32_avx512_vnni(v_hi, v_mult, v_0101, v_zero);
                    for m in 0..M {
                        $acc[m] = _mm512_dpwssd_epi32($acc[m], w, $iv[$slot][m]);
                    }
                }};
            }

            dp_m!(0, $iacc_lo);
            v_hi = _mm512_shldi_epi32::<R9>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R9U>(v_lo);

            dp_m!(1, $iacc_lo);
            v_hi = _mm512_shldi_epi32::<R8>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R8U>(v_lo);

            dp_m!(2, $iacc_lo);
            v_hi = _mm512_shldi_epi32::<R9>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R9U>(v_lo);

            dp_m!(3, $iacc_lo);
            v_hi = _mm512_shldi_epi32::<R8>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R8U>(v_lo);

            dp_m!(0, $iacc_hi);
            v_hi = _mm512_shldi_epi32::<R9>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R9U>(v_lo);

            dp_m!(1, $iacc_hi);
            v_hi = _mm512_shldi_epi32::<R8>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R8U>(v_lo);

            dp_m!(2, $iacc_hi);
            v_hi = _mm512_shldi_epi32::<R9>(v_hi, v_lo);

            dp_m!(3, $iacc_hi);
        }};
    }

    #[inline(always)]
    unsafe fn pack_qpair(lo: i32, hi: i32) -> __m512i {
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm256_set1_epi32(lo)), _mm256_set1_epi32(hi))
    }

    let v_kinv_256 = _mm256_set1_ps(k_inv);
    for half in 0..2usize {
        let nb_off = half * 4;
        let mut tot_lo = [[_mm256_setzero_ps(); M]; 4];
        let mut tot_hi = [[_mm256_setzero_ps(); M]; 4];
        let mut kb_base = trellis_ptr.add((nb_start + nb_off) * tile_bytes);

        for q in 0..8usize {
            let mut y_lo = [[_mm256_setzero_ps(); M]; 4];
            let mut y_hi = [[_mm256_setzero_ps(); M]; 4];
            for b in (q * b_q)..((q + 1) * b_q) {
                let kb0 = b * 2;
                if kb0 + 3 < k_blocks {
                    let pf0 = kb_base.add(2 * row_bytes) as *const i8;
                    let pf1 = kb_base.add(3 * row_bytes) as *const i8;
                    for cl in 0..n_cl_half {
                        _mm_prefetch::<_MM_HINT_T0>(pf0.add(cl * 64));
                        _mm_prefetch::<_MM_HINT_T0>(pf1.add(cl * 64));
                    }
                }
                let mut iacc = [[[v_zero; M]; 2]; 4];
                let mut iv01 = [[v_zero; M]; 4];
                let mut iv23 = [[v_zero; M]; 4];
                for m in 0..M {
                    let qp = q_vec.as_ptr().add((m * n_blk + b) * 32);
                    iv01[0][m] = pack_qpair(*qp.add(0), *qp.add(2));
                    iv01[1][m] = pack_qpair(*qp.add(1), *qp.add(3));
                    iv01[2][m] = pack_qpair(*qp.add(8), *qp.add(10));
                    iv01[3][m] = pack_qpair(*qp.add(9), *qp.add(11));
                    iv23[0][m] = pack_qpair(*qp.add(4), *qp.add(6));
                    iv23[1][m] = pack_qpair(*qp.add(5), *qp.add(7));
                    iv23[2][m] = pack_qpair(*qp.add(12), *qp.add(14));
                    iv23[3][m] = pack_qpair(*qp.add(13), *qp.add(15));
                }
                for t in 0..4usize {
                    let (t0_lo, t0_hi) = load_tile_words_unmasked::<WORDS>(kb_base.add(t * tile_bytes) as *const i32, v_zero);
                    let mut il = [v_zero; M];
                    let mut ih = [v_zero; M];
                    step_pair_g_i14!(t0_lo, t0_hi, idx0_01, idx1_01, idx2_01, sh_01, iv01, il, ih);
                    step_pair_g_i14!(t0_lo, t0_hi, idx0_23, idx1_23, idx2_23, sh_23, iv23, il, ih);
                    iacc[t][0] = il;
                    iacc[t][1] = ih;
                }
                let mut v_sc = [_mm256_setzero_ps(); M];
                for m in 0..M {
                    let qp = q_vec.as_ptr().add((m * n_blk + b) * 32);
                    v_sc[m] = _mm256_set1_ps(*sc_vec.as_ptr().add(m * n_blk + b));
                    iv01[0][m] = pack_qpair(*qp.add(16), *qp.add(18));
                    iv01[1][m] = pack_qpair(*qp.add(17), *qp.add(19));
                    iv01[2][m] = pack_qpair(*qp.add(24), *qp.add(26));
                    iv01[3][m] = pack_qpair(*qp.add(25), *qp.add(27));
                    iv23[0][m] = pack_qpair(*qp.add(20), *qp.add(22));
                    iv23[1][m] = pack_qpair(*qp.add(21), *qp.add(23));
                    iv23[2][m] = pack_qpair(*qp.add(28), *qp.add(30));
                    iv23[3][m] = pack_qpair(*qp.add(29), *qp.add(31));
                }
                let kb1_base = kb_base.add(row_bytes);
                for t in 0..4usize {
                    let (t1_lo, t1_hi) = load_tile_words_unmasked::<WORDS>(kb1_base.add(t * tile_bytes) as *const i32, v_zero);
                    let mut il = iacc[t][0];
                    let mut ih = iacc[t][1];
                    step_pair_g_i14!(t1_lo, t1_hi, idx0_01, idx1_01, idx2_01, sh_01, iv01, il, ih);
                    step_pair_g_i14!(t1_lo, t1_hi, idx0_23, idx1_23, idx2_23, sh_23, iv23, il, ih);
                    for m in 0..M {
                        let slo = _mm256_add_epi32(_mm512_castsi512_si256(il[m]), _mm512_extracti64x4_epi64::<1>(il[m]));
                        let shi = _mm256_add_epi32(_mm512_castsi512_si256(ih[m]), _mm512_extracti64x4_epi64::<1>(ih[m]));
                        y_lo[t][m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(slo), v_sc[m], y_lo[t][m]);
                        y_hi[t][m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(shi), v_sc[m], y_hi[t][m]);
                    }
                }
                kb_base = kb_base.add(2 * row_bytes);
            }
            for t in 0..4usize {
                for m in 0..M {
                    tot_lo[t][m] = _mm256_add_ps(tot_lo[t][m], y_lo[t][m]);
                    tot_hi[t][m] = _mm256_add_ps(tot_hi[t][m], y_hi[t][m]);
                }
            }
        }

        for t in 0..4usize {
            let col_off = (nb_off + t) * 16;
            for m in 0..M {
                let v_bias = _mm256_set1_ps(x_sum[m]);
                let lo256 = _mm256_fmadd_ps(tot_lo[t][m], v_kinv_256, v_bias);
                let hi256 = _mm256_fmadd_ps(tot_hi[t][m], v_kinv_256, v_bias);
                _mm256_storeu_ps(y_ptr.add(m * 128 + col_off), lo256);
                _mm256_storeu_ps(y_ptr.add(m * 128 + col_off + 8), hi256);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
/// 32-wide 16-bit EXL3 `mul1` decode (`w_int = b0+b1+b2+b3 in [0..=1020]` packed as `32 x i16`):
/// decodes TWO consecutive codeword vectors `(v_hi_a, v_hi_b)` simultaneously with ZERO `VPMULLD`
/// (uses 2/cyc `vpmullw + vpmulhuw + vpmaddubsw` across Ports 0+1 on both Xeon & Zen 5) and emits
/// ready-to-dot `[w_a[0], w_b[0], ..., w_a[15], w_b[15]]` directly for 2x-density `VPDPWSSD`!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
unsafe fn mul1_bsum32_i16_avx512(
    v_hi_a: std::arch::x86_64::__m512i,
    v_hi_b: std::arch::x86_64::__m512i,
    v_mlo: std::arch::x86_64::__m512i,
    v_mhi: std::arch::x86_64::__m512i,
    v_0101: std::arch::x86_64::__m512i,
) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    let cw_ab = _mm512_mask_blend_epi16(0x5555_5555u32, v_hi_b, _mm512_srli_epi32::<16>(v_hi_a));
    let p_lo = _mm512_mullo_epi16(cw_ab, v_mlo);
    let p_hi = _mm512_add_epi16(
        _mm512_mulhi_epu16(cw_ab, v_mlo),
        _mm512_mullo_epi16(cw_ab, v_mhi),
    );
    _mm512_add_epi16(
        _mm512_maddubs_epi16(p_lo, v_0101),
        _mm512_maddubs_epi16(p_hi, v_0101),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,avx512vnni,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn exl3_mul1_strip_avx512_vbmi2_vnni_dispatch(
    trellis_ptr: *const u8,
    x_ptr: *const f32,
    y_ptr: *mut f32,
    out_stride: usize,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    nb_count: usize,
    plan: &Exl3TileBitPlan,
    batch_m: usize,
) {
    let n_blk = k_blocks / 2;
    let use_stack = n_blk <= 160 && batch_m <= 8;
    let mut sc_stack: std::mem::MaybeUninit<[f32; 8 * 160]> = std::mem::MaybeUninit::uninit();
    let mut qp_stack: std::mem::MaybeUninit<[i32; 8 * 160 * 16]> = std::mem::MaybeUninit::uninit();
    let mut xs_stack = [0.0f32; 8];
    let mut sc_heap = if use_stack { Vec::new() } else { vec![0.0f32; batch_m * n_blk] };
    let mut qp_heap = if use_stack { Vec::new() } else { vec![0i32; batch_m * n_blk * 16] };
    let mut xs_heap = if use_stack { Vec::new() } else { vec![0.0f32; batch_m] };
    let sc_stride = if use_stack { 160usize } else { n_blk };
    let qp_stride = sc_stride * 16;
    let sc_ptr = if use_stack { sc_stack.as_mut_ptr() as *mut f32 } else { sc_heap.as_mut_ptr() };
    let qp_ptr = if use_stack { qp_stack.as_mut_ptr() as *mut i32 } else { qp_heap.as_mut_ptr() };
    let xs_ptr = if use_stack { xs_stack.as_mut_ptr() } else { xs_heap.as_mut_ptr() };
    exl3_quantize_x_i14_pairs_raw(
        x_ptr,
        sc_ptr,
        sc_stride,
        qp_ptr,
        qp_stride,
        xs_ptr,
        k_blocks,
        batch_m,
    );
    exl3_mul1_strip_avx512_vbmi2_vnni_preq_dispatch(
        trellis_ptr,
        sc_ptr,
        sc_stride,
        qp_ptr,
        qp_stride,
        xs_ptr,
        y_ptr,
        out_stride,
        k_blocks,
        n_blocks,
        nb_start,
        nb_count,
        plan,
        batch_m,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,avx512vnni,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn exl3_mul1_strip_avx512_vbmi2_vnni_preq_dispatch(
    trellis_ptr: *const u8,
    sc_ptr: *const f32,
    sc_stride: usize,
    qp_ptr: *const i32,
    qp_stride: usize,
    x_sum_ptr: *const f32,
    y_ptr: *mut f32,
    out_stride: usize,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    nb_count: usize,
    plan: &Exl3TileBitPlan,
    batch_m: usize,
) {
    macro_rules! dispatch_strip {
        ($r8:expr, $r9:expr, $w:expr) => {
            match batch_m {
                1 => exl3_mul1_strip_avx512_vbmi2_vnni_inner::<1, $r8, $r9, $r8, $r9, $w, false>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, x_sum_ptr, y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, 0),
                2 => exl3_mul1_strip_avx512_vbmi2_vnni_inner::<2, $r8, $r9, $r8, $r9, $w, false>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, x_sum_ptr, y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, 0),
                3 => exl3_mul1_strip_avx512_vbmi2_vnni_inner::<3, $r8, $r9, $r8, $r9, $w, false>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, x_sum_ptr, y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, 0),
                4 => exl3_mul1_strip_avx512_vbmi2_vnni_inner::<4, $r8, $r9, $r8, $r9, $w, false>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, x_sum_ptr, y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, 0),
                5 => exl3_mul1_strip_avx512_vbmi2_vnni_inner::<5, $r8, $r9, $r8, $r9, $w, false>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, x_sum_ptr, y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, 0),
                6 => exl3_mul1_strip_avx512_vbmi2_vnni_inner::<6, $r8, $r9, $r8, $r9, $w, false>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, x_sum_ptr, y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, 0),
                7 => exl3_mul1_strip_avx512_vbmi2_vnni_inner::<7, $r8, $r9, $r8, $r9, $w, false>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, x_sum_ptr, y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, 0),
                8 => exl3_mul1_strip_avx512_vbmi2_vnni_inner::<8, $r8, $r9, $r8, $r9, $w, false>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, x_sum_ptr, y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, 0),
                _ => exl3_mul1_strip_avx512_vbmi2_vnni_bigm_inner::<$r8, $r9, $r8, $r9, $w>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, x_sum_ptr, y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, batch_m),
            }
        };
    }
    match (plan.r8, plan.r9) {
        (1, 1) => dispatch_strip!(1, 1, 8),
        (1, 2) => dispatch_strip!(1, 2, 12),
        (2, 2) => dispatch_strip!(2, 2, 16),
        (2, 3) => dispatch_strip!(2, 3, 20),
        (3, 3) => dispatch_strip!(3, 3, 24),
        (3, 4) => dispatch_strip!(3, 4, 28),
        (4, 4) => dispatch_strip!(4, 4, 32),
        _ => unreachable!(),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,avx512vnni,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn exl3_mul1_strip_avx512_vbmi2_vnni_preq_qslice_dispatch(
    trellis_ptr: *const u8,
    sc_ptr: *const f32,
    sc_stride: usize,
    qp_ptr: *const i32,
    qp_stride: usize,
    y_ptr: *mut f32,
    out_stride: usize,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    nb_count: usize,
    plan: &Exl3TileBitPlan,
    batch_m: usize,
    q_idx: usize,
) {
    let dummy_xs = [0.0f32; 8];
    macro_rules! dispatch_qslice {
        ($r8:expr, $r9:expr, $w:expr) => {
            match batch_m {
                1 => exl3_mul1_strip_avx512_vbmi2_vnni_inner::<1, $r8, $r9, $r8, $r9, $w, true>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, dummy_xs.as_ptr(), y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, q_idx),
                2 => exl3_mul1_strip_avx512_vbmi2_vnni_inner::<2, $r8, $r9, $r8, $r9, $w, true>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, dummy_xs.as_ptr(), y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, q_idx),
                3 => exl3_mul1_strip_avx512_vbmi2_vnni_inner::<3, $r8, $r9, $r8, $r9, $w, true>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, dummy_xs.as_ptr(), y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, q_idx),
                4 => exl3_mul1_strip_avx512_vbmi2_vnni_inner::<4, $r8, $r9, $r8, $r9, $w, true>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, dummy_xs.as_ptr(), y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, q_idx),
                5 => exl3_mul1_strip_avx512_vbmi2_vnni_inner::<5, $r8, $r9, $r8, $r9, $w, true>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, dummy_xs.as_ptr(), y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, q_idx),
                6 => exl3_mul1_strip_avx512_vbmi2_vnni_inner::<6, $r8, $r9, $r8, $r9, $w, true>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, dummy_xs.as_ptr(), y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, q_idx),
                7 => exl3_mul1_strip_avx512_vbmi2_vnni_inner::<7, $r8, $r9, $r8, $r9, $w, true>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, dummy_xs.as_ptr(), y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, q_idx),
                8 => exl3_mul1_strip_avx512_vbmi2_vnni_inner::<8, $r8, $r9, $r8, $r9, $w, true>(trellis_ptr, sc_ptr, sc_stride, qp_ptr, qp_stride, dummy_xs.as_ptr(), y_ptr, out_stride, k_blocks, n_blocks, nb_start, nb_count, plan, q_idx),
                _ => unreachable!(),
            }
        };
    }
    match (plan.r8, plan.r9) {
        (1, 1) => dispatch_qslice!(1, 1, 8),
        (1, 2) => dispatch_qslice!(1, 2, 12),
        (2, 2) => dispatch_qslice!(2, 2, 16),
        (2, 3) => dispatch_qslice!(2, 3, 20),
        (3, 3) => dispatch_qslice!(3, 3, 24),
        (3, 4) => dispatch_qslice!(3, 4, 28),
        (4, 4) => dispatch_qslice!(4, 4, 32),
        _ => unreachable!(),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,avx512vnni,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn exl3_mul1_strip_avx512_vbmi2_vnni_inner<const M: usize, const R8: i32, const R9: i32, const R8U: u32, const R9U: u32, const WORDS: usize, const SINGLE_Q: bool>(
    trellis_ptr: *const u8,
    sc_ptr_base: *const f32,
    sc_stride: usize,
    qp_ptr_base: *const i32,
    qp_stride: usize,
    x_sum_ptr: *const f32,
    y_ptr: *mut f32,
    out_stride: usize,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    nb_count: usize,
    plan: &Exl3TileBitPlan,
    q_idx: usize,
) {
    use std::arch::x86_64::*;
    const MAX_SUB_NB: usize = 160;
    const TILE_BLK: usize = 32;
    let tile_bytes = plan.packed_u16 * 2;
    let row_bytes = n_blocks * tile_bytes;

    let v_mlo = _mm512_set1_epi16((EXL3_MUL1_MULT & 0xFFFF) as u16 as i16);
    let v_mhi = _mm512_set1_epi16((EXL3_MUL1_MULT >> 16) as u16 as i16);
    let v_0101 = _mm512_set1_epi8(1);
    let v_zero = _mm512_setzero_si512();
    let k_inv = f16_to_f32(0x1EEEu16);

    let b_q = k_blocks / 16;
    let mut x_sum = [0.0f32; M];
    for m in 0..M {
        x_sum[m] = *x_sum_ptr.add(m);
    }

    let mut i0_u32 = [0i32; 32];
    let mut i1_u32 = [0i32; 32];
    let mut i2_u32 = [0i32; 32];
    let mut sh_u32 = [0i32; 32];
    for idx in 0..32 {
        i0_u32[idx] = plan.i0[idx] as i32;
        i1_u32[idx] = plan.i1[idx] as i32;
        i2_u32[idx] = plan.i2[idx] as i32;
        sh_u32[idx] = plan.s[idx] as i32;
    }
    let idx0_01 = _mm512_loadu_si512(i0_u32.as_ptr() as *const __m512i);
    let idx1_01 = _mm512_loadu_si512(i1_u32.as_ptr() as *const __m512i);
    let idx2_01 = _mm512_loadu_si512(i2_u32.as_ptr() as *const __m512i);
    let sh_01 = _mm512_loadu_si512(sh_u32.as_ptr() as *const __m512i);
    let idx0_23 = _mm512_loadu_si512(i0_u32.as_ptr().add(16) as *const __m512i);
    let idx1_23 = _mm512_loadu_si512(i1_u32.as_ptr().add(16) as *const __m512i);
    let idx2_23 = _mm512_loadu_si512(i2_u32.as_ptr().add(16) as *const __m512i);
    let sh_23 = _mm512_loadu_si512(sh_u32.as_ptr().add(16) as *const __m512i);

    macro_rules! step_strip_g_i14 {
        ($t_lo:expr, $t_hi:expr, $i0:expr, $i1:expr, $i2:expr, $sh:expr, $iv:expr, $iacc_lo:expr, $iacc_hi:expr) => {{
            let (a0, a1, a2) = if WORDS <= 16 {
                (
                    _mm512_permutexvar_epi32($i0, $t_lo),
                    _mm512_permutexvar_epi32($i1, $t_lo),
                    _mm512_permutexvar_epi32($i2, $t_lo),
                )
            } else {
                (
                    _mm512_permutex2var_epi32($t_lo, $i0, $t_hi),
                    _mm512_permutex2var_epi32($t_lo, $i1, $t_hi),
                    _mm512_permutex2var_epi32($t_lo, $i2, $t_hi),
                )
            };
            let mut v_hi = _mm512_shldv_epi32(a0, a1, $sh);
            let mut v_lo = _mm512_shldv_epi32(a1, a2, $sh);

            // Pair 0 (slots 0 & 1 -> iacc_lo)
            let v_hi_0 = v_hi;
            v_hi = _mm512_shldi_epi32::<R9>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R9U>(v_lo);
            let w01 = mul1_bsum32_i16_avx512(v_hi_0, v_hi, v_mlo, v_mhi, v_0101);
            for m in 0..M {
                $iacc_lo[m] = _mm512_dpwssd_epi32($iacc_lo[m], w01, $iv[0][m]);
            }
            v_hi = _mm512_shldi_epi32::<R8>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R8U>(v_lo);

            // Pair 1 (slots 2 & 3 -> iacc_lo)
            let v_hi_2 = v_hi;
            v_hi = _mm512_shldi_epi32::<R9>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R9U>(v_lo);
            let w23 = mul1_bsum32_i16_avx512(v_hi_2, v_hi, v_mlo, v_mhi, v_0101);
            for m in 0..M {
                $iacc_lo[m] = _mm512_dpwssd_epi32($iacc_lo[m], w23, $iv[1][m]);
            }
            v_hi = _mm512_shldi_epi32::<R8>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R8U>(v_lo);

            // Pair 2 (slots 4 & 5 -> iacc_hi)
            let v_hi_4 = v_hi;
            v_hi = _mm512_shldi_epi32::<R9>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R9U>(v_lo);
            let w45 = mul1_bsum32_i16_avx512(v_hi_4, v_hi, v_mlo, v_mhi, v_0101);
            for m in 0..M {
                $iacc_hi[m] = _mm512_dpwssd_epi32($iacc_hi[m], w45, $iv[0][m]);
            }
            v_hi = _mm512_shldi_epi32::<R8>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R8U>(v_lo);

            // Pair 3 (slots 6 & 7 -> iacc_hi)
            let v_hi_6 = v_hi;
            v_hi = _mm512_shldi_epi32::<R9>(v_hi, v_lo);
            let w67 = mul1_bsum32_i16_avx512(v_hi_6, v_hi, v_mlo, v_mhi, v_0101);
            for m in 0..M {
                $iacc_hi[m] = _mm512_dpwssd_epi32($iacc_hi[m], w67, $iv[1][m]);
            }
        }};
    }

    #[inline(always)]
    unsafe fn pack_qpair(lo: i32, hi: i32) -> __m512i {
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm256_set1_epi32(lo)), _mm256_set1_epi32(hi))
    }

    let v_kinv_256 = _mm256_set1_ps(k_inv);
    let mut sub_off = 0usize;
    let mut tot_buf: [std::mem::MaybeUninit<[[__m256; M]; 2]>; MAX_SUB_NB] =
        [std::mem::MaybeUninit::uninit(); MAX_SUB_NB];
    let mut acc_buf: [std::mem::MaybeUninit<[[__m256; M]; 2]>; MAX_SUB_NB] =
        [std::mem::MaybeUninit::uninit(); MAX_SUB_NB];
    // L1D-resident single-row `iacc_blk` (`4 KB` at M=1, `32 KB` at M=8 < 48 KB Zen 5 L1D):
    // lets Pass 1 (`kb0`) and Pass 2 (`kb1`) each stream 1 contiguous DRAM row with ZERO ZMM spills!
    let mut iacc_blk: std::mem::MaybeUninit<[[[__m512i; M]; 2]; TILE_BLK]> =
        std::mem::MaybeUninit::uninit();
    let iacc_ptr = iacc_blk.as_mut_ptr() as *mut [[__m512i; M]; 2];

    let q_lo = if SINGLE_Q { q_idx } else { 0usize };
    let q_hi = if SINGLE_Q { q_idx + 1 } else { 8usize };
    while sub_off < nb_count {
        let sub_n = (nb_count - sub_off).min(MAX_SUB_NB);
        if !SINGLE_Q {
            for t in 0..sub_n {
                tot_buf[t].write([[_mm256_setzero_ps(); M]; 2]);
            }
        }
        let tot = std::slice::from_raw_parts_mut(tot_buf.as_mut_ptr() as *mut [[__m256; M]; 2], sub_n);
        let acc = std::slice::from_raw_parts_mut(acc_buf.as_mut_ptr() as *mut [[__m256; M]; 2], sub_n);
        let mut kb_base = trellis_ptr.add(q_lo * b_q * 2 * row_bytes + (nb_start + sub_off) * tile_bytes);

        for q in q_lo..q_hi {
            for t in 0..sub_n {
                acc[t] = [[_mm256_setzero_ps(); M]; 2];
            }
            for b in (q * b_q)..((q + 1) * b_q) {
                let kb1_base = kb_base.add(row_bytes);
                let mut v_sc = [_mm256_setzero_ps(); M];
                for m in 0..M {
                    v_sc[m] = _mm256_set1_ps(*sc_ptr_base.add(m * sc_stride + b));
                }
                let mut t_blk = 0usize;
                while t_blk < sub_n {
                    let blk_len = (sub_n - t_blk).min(TILE_BLK);
                    // Pass 1: K-tile kh = 0 (`kb = 2*b`) — ONLY 4 packed `iv` ZMMs per m (ZERO spills!)
                    let mut iv01 = [[v_zero; M]; 2];
                    let mut iv23 = [[v_zero; M]; 2];
                    for m in 0..M {
                        let qp = qp_ptr_base.add(m * qp_stride + b * 16);
                        iv01[0][m] = pack_qpair(*qp.add(0), *qp.add(1));
                        iv01[1][m] = pack_qpair(*qp.add(2), *qp.add(3));
                        iv23[0][m] = pack_qpair(*qp.add(4), *qp.add(5));
                        iv23[1][m] = pack_qpair(*qp.add(6), *qp.add(7));
                    }
                    let mut t0_ptr = kb_base.add(t_blk * tile_bytes);
                    for lt in 0..blk_len {
                        if lt + 6 < blk_len {
                            _mm_prefetch::<_MM_HINT_T0>(t0_ptr.add(6 * tile_bytes) as *const i8);
                        } else {
                            let nt = lt + 6 - blk_len;
                            if nt < blk_len {
                                _mm_prefetch::<_MM_HINT_T0>(kb1_base.add((t_blk + nt) * tile_bytes) as *const i8);
                            }
                        }
                        let (t0_lo, t0_hi) = load_tile_words_unmasked::<WORDS>(t0_ptr as *const i32, v_zero);
                        let mut iacc_lo = [v_zero; M];
                        let mut iacc_hi = [v_zero; M];
                        step_strip_g_i14!(t0_lo, t0_hi, idx0_01, idx1_01, idx2_01, sh_01, iv01, iacc_lo, iacc_hi);
                        step_strip_g_i14!(t0_lo, t0_hi, idx0_23, idx1_23, idx2_23, sh_23, iv23, iacc_lo, iacc_hi);
                        (*iacc_ptr.add(lt))[0] = iacc_lo;
                        (*iacc_ptr.add(lt))[1] = iacc_hi;
                        t0_ptr = t0_ptr.add(tile_bytes);
                    }
                    // Pass 2: K-tile kh = 1 (`kb = 2*b + 1`) — ONLY 4 packed `iv` ZMMs per m (ZERO spills!)
                    for m in 0..M {
                        let qp = qp_ptr_base.add(m * qp_stride + b * 16 + 8);
                        iv01[0][m] = pack_qpair(*qp.add(0), *qp.add(1));
                        iv01[1][m] = pack_qpair(*qp.add(2), *qp.add(3));
                        iv23[0][m] = pack_qpair(*qp.add(4), *qp.add(5));
                        iv23[1][m] = pack_qpair(*qp.add(6), *qp.add(7));
                    }
                    let mut t1_ptr = kb1_base.add(t_blk * tile_bytes);
                    for lt in 0..blk_len {
                        let t = t_blk + lt;
                        if lt + 6 < blk_len {
                            _mm_prefetch::<_MM_HINT_T0>(t1_ptr.add(6 * tile_bytes) as *const i8);
                        }
                        let (t1_lo, t1_hi) = load_tile_words_unmasked::<WORDS>(t1_ptr as *const i32, v_zero);
                        let mut iacc_lo = (*iacc_ptr.add(lt))[0];
                        let mut iacc_hi = (*iacc_ptr.add(lt))[1];
                        step_strip_g_i14!(t1_lo, t1_hi, idx0_01, idx1_01, idx2_01, sh_01, iv01, iacc_lo, iacc_hi);
                        step_strip_g_i14!(t1_lo, t1_hi, idx0_23, idx1_23, idx2_23, sh_23, iv23, iacc_lo, iacc_hi);
                        for m in 0..M {
                            let slo = _mm256_add_epi32(_mm512_castsi512_si256(iacc_lo[m]), _mm512_extracti64x4_epi64::<1>(iacc_lo[m]));
                            let shi = _mm256_add_epi32(_mm512_castsi512_si256(iacc_hi[m]), _mm512_extracti64x4_epi64::<1>(iacc_hi[m]));
                            acc[t][0][m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(slo), v_sc[m], acc[t][0][m]);
                            acc[t][1][m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(shi), v_sc[m], acc[t][1][m]);
                        }
                        t1_ptr = t1_ptr.add(tile_bytes);
                    }
                    t_blk += blk_len;
                }
                kb_base = kb_base.add(2 * row_bytes);
            }
            if !SINGLE_Q {
                for t in 0..sub_n {
                    for m in 0..M {
                        tot[t][0][m] = _mm256_add_ps(tot[t][0][m], acc[t][0][m]);
                        tot[t][1][m] = _mm256_add_ps(tot[t][1][m], acc[t][1][m]);
                    }
                }
            }
        }

        if SINGLE_Q {
            for t in 0..sub_n {
                let col_off = (nb_start + sub_off + t) * 16;
                for m in 0..M {
                    _mm256_storeu_ps(y_ptr.add(m * out_stride + col_off), acc[t][0][m]);
                    _mm256_storeu_ps(y_ptr.add(m * out_stride + col_off + 8), acc[t][1][m]);
                }
            }
        } else {
            for t in 0..sub_n {
                let col_off = (nb_start + sub_off + t) * 16;
                for m in 0..M {
                    let v_bias = _mm256_set1_ps(x_sum[m]);
                    let lo256 = _mm256_fmadd_ps(tot[t][0][m], v_kinv_256, v_bias);
                    let hi256 = _mm256_fmadd_ps(tot[t][1][m], v_kinv_256, v_bias);
                    _mm256_storeu_ps(y_ptr.add(m * out_stride + col_off), lo256);
                    _mm256_storeu_ps(y_ptr.add(m * out_stride + col_off + 8), hi256);
                }
            }
        }
        sub_off += sub_n;
    }
}

/// 1-pass multi-token (`batch_m` in `9..=32`) bit-exact AVX-512 VBMI2+VNNI strip kernel:
/// decodes each EXL3 weight tile ONCE for up to 32 prefill tokens, cutting DRAM reads & EXL3
/// codeword decodes by 2x-4x during 2K/32K prefill while staying 0-ULP bit-identical to `M = 1`!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,avx512vnni,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn exl3_mul1_strip_avx512_vbmi2_vnni_bigm_inner<const R8: i32, const R9: i32, const R8U: u32, const R9U: u32, const WORDS: usize>(
    trellis_ptr: *const u8,
    sc_ptr_base: *const f32,
    sc_stride: usize,
    qp_ptr_base: *const i32,
    qp_stride: usize,
    x_sum_ptr: *const f32,
    y_ptr: *mut f32,
    out_stride: usize,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    nb_count: usize,
    plan: &Exl3TileBitPlan,
    batch_m: usize,
) {
    use std::arch::x86_64::*;
    const MAX_BIG_M: usize = 32;
    const MAX_SUB_NB: usize = 32;
    debug_assert!((1..=MAX_BIG_M).contains(&batch_m));
    let tile_bytes = plan.packed_u16 * 2;
    let row_bytes = n_blocks * tile_bytes;

    let v_mlo = _mm512_set1_epi16((EXL3_MUL1_MULT & 0xFFFF) as u16 as i16);
    let v_mhi = _mm512_set1_epi16((EXL3_MUL1_MULT >> 16) as u16 as i16);
    let v_0101 = _mm512_set1_epi8(1);
    let v_zero = _mm512_setzero_si512();
    let k_inv = f16_to_f32(0x1EEEu16);
    let v_kinv_256 = _mm256_set1_ps(k_inv);

    let b_q = k_blocks / 16;
    let mut x_sum = [0.0f32; MAX_BIG_M];
    for m in 0..batch_m {
        x_sum[m] = *x_sum_ptr.add(m);
    }

    let mut i0_u32 = [0i32; 32];
    let mut i1_u32 = [0i32; 32];
    let mut i2_u32 = [0i32; 32];
    let mut sh_u32 = [0i32; 32];
    for idx in 0..32 {
        i0_u32[idx] = plan.i0[idx] as i32;
        i1_u32[idx] = plan.i1[idx] as i32;
        i2_u32[idx] = plan.i2[idx] as i32;
        sh_u32[idx] = plan.s[idx] as i32;
    }
    let idx0_01 = _mm512_loadu_si512(i0_u32.as_ptr() as *const __m512i);
    let idx1_01 = _mm512_loadu_si512(i1_u32.as_ptr() as *const __m512i);
    let idx2_01 = _mm512_loadu_si512(i2_u32.as_ptr() as *const __m512i);
    let sh_01 = _mm512_loadu_si512(sh_u32.as_ptr() as *const __m512i);
    let idx0_23 = _mm512_loadu_si512(i0_u32.as_ptr().add(16) as *const __m512i);
    let idx1_23 = _mm512_loadu_si512(i1_u32.as_ptr().add(16) as *const __m512i);
    let idx2_23 = _mm512_loadu_si512(i2_u32.as_ptr().add(16) as *const __m512i);
    let sh_23 = _mm512_loadu_si512(sh_u32.as_ptr().add(16) as *const __m512i);

    #[inline(always)]
    unsafe fn pack_qpair(lo: i32, hi: i32) -> __m512i {
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm256_set1_epi32(lo)), _mm256_set1_epi32(hi))
    }

    macro_rules! step_bigm_512 {
        ($t_lo:expr, $t_hi:expr, $i0:expr, $i1:expr, $i2:expr, $sh:expr, $iv:expr, $iacc_lo:expr, $iacc_hi:expr) => {{
            let (a0, a1, a2) = if WORDS <= 16 {
                (
                    _mm512_permutexvar_epi32($i0, $t_lo),
                    _mm512_permutexvar_epi32($i1, $t_lo),
                    _mm512_permutexvar_epi32($i2, $t_lo),
                )
            } else {
                (
                    _mm512_permutex2var_epi32($t_lo, $i0, $t_hi),
                    _mm512_permutex2var_epi32($t_lo, $i1, $t_hi),
                    _mm512_permutex2var_epi32($t_lo, $i2, $t_hi),
                )
            };
            let mut v_hi = _mm512_shldv_epi32(a0, a1, $sh);
            let mut v_lo = _mm512_shldv_epi32(a1, a2, $sh);

            let v_hi_0 = v_hi;
            v_hi = _mm512_shldi_epi32::<R9>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R9U>(v_lo);
            let w01 = mul1_bsum32_i16_avx512(v_hi_0, v_hi, v_mlo, v_mhi, v_0101);
            v_hi = _mm512_shldi_epi32::<R8>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R8U>(v_lo);

            let v_hi_2 = v_hi;
            v_hi = _mm512_shldi_epi32::<R9>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R9U>(v_lo);
            let w23 = mul1_bsum32_i16_avx512(v_hi_2, v_hi, v_mlo, v_mhi, v_0101);
            v_hi = _mm512_shldi_epi32::<R8>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R8U>(v_lo);

            let v_hi_4 = v_hi;
            v_hi = _mm512_shldi_epi32::<R9>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R9U>(v_lo);
            let w45 = mul1_bsum32_i16_avx512(v_hi_4, v_hi, v_mlo, v_mhi, v_0101);
            v_hi = _mm512_shldi_epi32::<R8>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R8U>(v_lo);

            let v_hi_6 = v_hi;
            v_hi = _mm512_shldi_epi32::<R9>(v_hi, v_lo);
            let w67 = mul1_bsum32_i16_avx512(v_hi_6, v_hi, v_mlo, v_mhi, v_0101);

            for m in 0..batch_m {
                let iv_a = *$iv[0].get_unchecked(m);
                let iv_b = *$iv[1].get_unchecked(m);
                let il = _mm512_dpwssd_epi32(*$iacc_lo.get_unchecked(m), w01, iv_a);
                *$iacc_lo.get_unchecked_mut(m) = _mm512_dpwssd_epi32(il, w23, iv_b);
                let ih = _mm512_dpwssd_epi32(*$iacc_hi.get_unchecked(m), w45, iv_a);
                *$iacc_hi.get_unchecked_mut(m) = _mm512_dpwssd_epi32(ih, w67, iv_b);
            }
        }};
    }

    let mut sub_off = 0usize;
    let mut tot_buf: [std::mem::MaybeUninit<[[__m256; MAX_BIG_M]; 2]>; MAX_SUB_NB] =
        [std::mem::MaybeUninit::uninit(); MAX_SUB_NB];
    let mut acc_buf: [std::mem::MaybeUninit<[[__m256; MAX_BIG_M]; 2]>; MAX_SUB_NB] =
        [std::mem::MaybeUninit::uninit(); MAX_SUB_NB];
    let mut iv0_01 = [[v_zero; MAX_BIG_M]; 2];
    let mut iv0_23 = [[v_zero; MAX_BIG_M]; 2];
    let mut iv1_01 = [[v_zero; MAX_BIG_M]; 2];
    let mut iv1_23 = [[v_zero; MAX_BIG_M]; 2];
    let mut v_sc = [_mm256_setzero_ps(); MAX_BIG_M];

    while sub_off < nb_count {
        let sub_n = (nb_count - sub_off).min(MAX_SUB_NB);
        let tot = std::slice::from_raw_parts_mut(tot_buf.as_mut_ptr() as *mut [[__m256; MAX_BIG_M]; 2], sub_n);
        let acc = std::slice::from_raw_parts_mut(acc_buf.as_mut_ptr() as *mut [[__m256; MAX_BIG_M]; 2], sub_n);
        for t in 0..sub_n {
            for m in 0..batch_m {
                tot[t][0][m] = _mm256_setzero_ps();
                tot[t][1][m] = _mm256_setzero_ps();
            }
        }
        let mut kb_base = trellis_ptr.add((nb_start + sub_off) * tile_bytes);

        for q in 0..8usize {
            for t in 0..sub_n {
                for m in 0..batch_m {
                    acc[t][0][m] = _mm256_setzero_ps();
                    acc[t][1][m] = _mm256_setzero_ps();
                }
            }
            for b in (q * b_q)..((q + 1) * b_q) {
                let kb1_base = kb_base.add(row_bytes);
                for m in 0..batch_m {
                    v_sc[m] = _mm256_set1_ps(*sc_ptr_base.add(m * sc_stride + b));
                    let qp = qp_ptr_base.add(m * qp_stride + b * 16);
                    iv0_01[0][m] = pack_qpair(*qp.add(0), *qp.add(1));
                    iv0_01[1][m] = pack_qpair(*qp.add(2), *qp.add(3));
                    iv0_23[0][m] = pack_qpair(*qp.add(4), *qp.add(5));
                    iv0_23[1][m] = pack_qpair(*qp.add(6), *qp.add(7));
                    iv1_01[0][m] = pack_qpair(*qp.add(8), *qp.add(9));
                    iv1_01[1][m] = pack_qpair(*qp.add(10), *qp.add(11));
                    iv1_23[0][m] = pack_qpair(*qp.add(12), *qp.add(13));
                    iv1_23[1][m] = pack_qpair(*qp.add(14), *qp.add(15));
                }
                let mut t0_ptr = kb_base;
                let mut t1_ptr = kb1_base;
                for t in 0..sub_n {
                    if t + 4 < sub_n {
                        _mm_prefetch::<_MM_HINT_T0>(t0_ptr.add(4 * tile_bytes) as *const i8);
                        _mm_prefetch::<_MM_HINT_T0>(t1_ptr.add(4 * tile_bytes) as *const i8);
                    }
                    let mut iacc_lo = [v_zero; MAX_BIG_M];
                    let mut iacc_hi = [v_zero; MAX_BIG_M];
                    let (t0_lo, t0_hi) = load_tile_words_unmasked::<WORDS>(t0_ptr as *const i32, v_zero);
                    step_bigm_512!(t0_lo, t0_hi, idx0_01, idx1_01, idx2_01, sh_01, iv0_01, iacc_lo, iacc_hi);
                    step_bigm_512!(t0_lo, t0_hi, idx0_23, idx1_23, idx2_23, sh_23, iv0_23, iacc_lo, iacc_hi);
                    let (t1_lo, t1_hi) = load_tile_words_unmasked::<WORDS>(t1_ptr as *const i32, v_zero);
                    step_bigm_512!(t1_lo, t1_hi, idx0_01, idx1_01, idx2_01, sh_01, iv1_01, iacc_lo, iacc_hi);
                    step_bigm_512!(t1_lo, t1_hi, idx0_23, idx1_23, idx2_23, sh_23, iv1_23, iacc_lo, iacc_hi);
                    for m in 0..batch_m {
                        let slo = _mm256_add_epi32(_mm512_castsi512_si256(iacc_lo[m]), _mm512_extracti64x4_epi64::<1>(iacc_lo[m]));
                        let shi = _mm256_add_epi32(_mm512_castsi512_si256(iacc_hi[m]), _mm512_extracti64x4_epi64::<1>(iacc_hi[m]));
                        acc[t][0][m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(slo), v_sc[m], acc[t][0][m]);
                        acc[t][1][m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(shi), v_sc[m], acc[t][1][m]);
                    }
                    t0_ptr = t0_ptr.add(tile_bytes);
                    t1_ptr = t1_ptr.add(tile_bytes);
                }
                kb_base = kb_base.add(2 * row_bytes);
            }
            for t in 0..sub_n {
                for m in 0..batch_m {
                    tot[t][0][m] = _mm256_add_ps(tot[t][0][m], acc[t][0][m]);
                    tot[t][1][m] = _mm256_add_ps(tot[t][1][m], acc[t][1][m]);
                }
            }
        }

        for t in 0..sub_n {
            let col_off = (nb_start + sub_off + t) * 16;
            for m in 0..batch_m {
                let v_bias = _mm256_set1_ps(x_sum[m]);
                let lo256 = _mm256_fmadd_ps(tot[t][0][m], v_kinv_256, v_bias);
                let hi256 = _mm256_fmadd_ps(tot[t][1][m], v_kinv_256, v_bias);
                _mm256_storeu_ps(y_ptr.add(m * out_stride + col_off), lo256);
                _mm256_storeu_ps(y_ptr.add(m * out_stride + col_off + 8), hi256);
            }
        }
        sub_off += sub_n;
    }
}

/// High-bandwidth `kb`-outer AVX-512 VBMI2 (`vpermt2d` + `vpshldvd` + `vpshldd`) EXL3 `mul1`
/// kernel for `1.0..=4.0 bpw` (`words <= 32`), fallback when `avx512vnni` is absent.
/// Bit-exact `0-ULP` across `M = 1..=8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,fma,f16c")]
unsafe fn exl3_mul1_chunk128_avx512_vbmi2_inner<const M: usize, const R8: i32, const R9: i32, const R8U: u32, const R9U: u32>(
    trellis_ptr: *const u8,
    x_ptr: *const f32,
    y_ptr: *mut f32,
    k_blocks: usize,
    n_blocks: usize,
    nb_start: usize,
    plan: &Exl3TileBitPlan,
) {
    use std::arch::x86_64::*;
    let in_dim = k_blocks * 16;
    let tile_bytes = plan.packed_u16 * 2;
    let row_bytes = n_blocks * tile_bytes;
    let words = plan.packed_u16 / 2;
    let lo_mask: u16 = if words >= 16 { 0xFFFF } else { ((1u32 << words) - 1) as u16 };
    let hi_mask: u16 = if words > 16 { ((1u32 << (words - 16)) - 1) as u16 } else { 0 };
    let n_cl = (8 * tile_bytes + 63) / 64;

    let v_mult = _mm512_set1_epi32(EXL3_MUL1_MULT as i32);
    let v_00ff = _mm512_set1_epi32(0x00FF_00FFu32 as i32);
    let v_ones16 = _mm512_set1_epi16(1);
    let v_1024 = _mm512_set1_epi32(1024);
    let v_kinv = _mm512_set1_ps(f16_to_f32(0x1EEEu16));
    let v_kbias = _mm512_set1_ps(f16_to_f32(0xC931u16));

    let mut i0_u32 = [0i32; 32];
    let mut i1_u32 = [0i32; 32];
    let mut i2_u32 = [0i32; 32];
    let mut sh_u32 = [0i32; 32];
    for idx in 0..32 {
        i0_u32[idx] = plan.i0[idx] as i32;
        i1_u32[idx] = plan.i1[idx] as i32;
        i2_u32[idx] = plan.i2[idx] as i32;
        sh_u32[idx] = plan.s[idx] as i32;
    }
    let idx0_01 = _mm512_loadu_si512(i0_u32.as_ptr() as *const __m512i);
    let idx1_01 = _mm512_loadu_si512(i1_u32.as_ptr() as *const __m512i);
    let idx2_01 = _mm512_loadu_si512(i2_u32.as_ptr() as *const __m512i);
    let sh_01 = _mm512_loadu_si512(sh_u32.as_ptr() as *const __m512i);
    let idx0_23 = _mm512_loadu_si512(i0_u32.as_ptr().add(16) as *const __m512i);
    let idx1_23 = _mm512_loadu_si512(i1_u32.as_ptr().add(16) as *const __m512i);
    let idx2_23 = _mm512_loadu_si512(i2_u32.as_ptr().add(16) as *const __m512i);
    let sh_23 = _mm512_loadu_si512(sh_u32.as_ptr().add(16) as *const __m512i);

    macro_rules! step_pair_g {
        ($t_lo:expr, $t_hi:expr, $i0:expr, $i1:expr, $i2:expr, $sh:expr, $xv:expr, $acc_lo:expr, $acc_hi:expr) => {{
            let a0 = _mm512_permutex2var_epi32($t_lo, $i0, $t_hi);
            let a1 = _mm512_permutex2var_epi32($t_lo, $i1, $t_hi);
            let a2 = _mm512_permutex2var_epi32($t_lo, $i2, $t_hi);
            let mut v_hi = _mm512_shldv_epi32(a0, a1, $sh);
            let mut v_lo = _mm512_shldv_epi32(a1, a2, $sh);

            macro_rules! fma_m {
                ($slot:expr, $acc:expr) => {{
                    let w = mul1_decode16_avx512(v_hi, v_mult, v_00ff, v_ones16, v_1024, v_kinv, v_kbias);
                    for m in 0..M {
                        $acc[m] = _mm512_fmadd_ps($xv[$slot][m], w, $acc[m]);
                    }
                }};
            }

            fma_m!(0, $acc_lo);
            v_hi = _mm512_shldi_epi32::<R9>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R9U>(v_lo);

            fma_m!(1, $acc_lo);
            v_hi = _mm512_shldi_epi32::<R8>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R8U>(v_lo);

            fma_m!(2, $acc_lo);
            v_hi = _mm512_shldi_epi32::<R9>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R9U>(v_lo);

            fma_m!(3, $acc_lo);
            v_hi = _mm512_shldi_epi32::<R8>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R8U>(v_lo);

            fma_m!(0, $acc_hi);
            v_hi = _mm512_shldi_epi32::<R9>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R9U>(v_lo);

            fma_m!(1, $acc_hi);
            v_hi = _mm512_shldi_epi32::<R8>(v_hi, v_lo);
            v_lo = _mm512_slli_epi32::<R8U>(v_lo);

            fma_m!(2, $acc_hi);
            v_hi = _mm512_shldi_epi32::<R9>(v_hi, v_lo);

            fma_m!(3, $acc_hi);
        }};
    }

    let mut y_lo = [[_mm512_setzero_ps(); M]; 8];
    let mut y_hi = [[_mm512_setzero_ps(); M]; 8];
    let mut kb_base = trellis_ptr.add(nb_start * tile_bytes);

    for kb in 0..k_blocks {
        if kb + 2 < k_blocks {
            let pf = kb_base.add(2 * row_bytes) as *const i8;
            for cl in 0..n_cl {
                _mm_prefetch::<_MM_HINT_T0>(pf.add(cl * 64));
            }
        }
        if kb + 4 < k_blocks {
            let pf2 = kb_base.add(4 * row_bytes) as *const i8;
            for cl in 0..n_cl {
                _mm_prefetch::<_MM_HINT_T1>(pf2.add(cl * 64));
            }
        }
        let x_off = kb * 16;
        let mut xv01 = [[_mm512_setzero_ps(); M]; 4];
        let mut xv23 = [[_mm512_setzero_ps(); M]; 4];
        for m in 0..M {
            let bm = x_ptr.add(m * in_dim + x_off);
            xv01[0][m] = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(_mm256_broadcast_ss(&*bm.add(0))), _mm256_broadcast_ss(&*bm.add(2)));
            xv01[1][m] = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(_mm256_broadcast_ss(&*bm.add(1))), _mm256_broadcast_ss(&*bm.add(3)));
            xv01[2][m] = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(_mm256_broadcast_ss(&*bm.add(8))), _mm256_broadcast_ss(&*bm.add(10)));
            xv01[3][m] = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(_mm256_broadcast_ss(&*bm.add(9))), _mm256_broadcast_ss(&*bm.add(11)));
            xv23[0][m] = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(_mm256_broadcast_ss(&*bm.add(4))), _mm256_broadcast_ss(&*bm.add(6)));
            xv23[1][m] = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(_mm256_broadcast_ss(&*bm.add(5))), _mm256_broadcast_ss(&*bm.add(7)));
            xv23[2][m] = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(_mm256_broadcast_ss(&*bm.add(12))), _mm256_broadcast_ss(&*bm.add(14)));
            xv23[3][m] = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(_mm256_broadcast_ss(&*bm.add(13))), _mm256_broadcast_ss(&*bm.add(15)));
        }
        for local_nb in 0..8usize {
            let t_ptr = kb_base.add(local_nb * tile_bytes) as *const i32;
            let t_lo = _mm512_maskz_loadu_epi32(lo_mask, t_ptr);
            let t_hi = if hi_mask != 0 {
                _mm512_maskz_loadu_epi32(hi_mask, t_ptr.add(16))
            } else {
                _mm512_setzero_si512()
            };
            let mut acc_lo = y_lo[local_nb];
            let mut acc_hi = y_hi[local_nb];
            step_pair_g!(t_lo, t_hi, idx0_01, idx1_01, idx2_01, sh_01, xv01, acc_lo, acc_hi);
            step_pair_g!(t_lo, t_hi, idx0_23, idx1_23, idx2_23, sh_23, xv23, acc_lo, acc_hi);
            y_lo[local_nb] = acc_lo;
            y_hi[local_nb] = acc_hi;
        }
        kb_base = kb_base.add(row_bytes);
    }

    for local_nb in 0..8usize {
        let col_off = local_nb * 16;
        for m in 0..M {
            let lo256 = _mm256_add_ps(
                _mm512_castps512_ps256(y_lo[local_nb][m]),
                _mm512_extractf32x8_ps::<1>(y_lo[local_nb][m]),
            );
            let hi256 = _mm256_add_ps(
                _mm512_castps512_ps256(y_hi[local_nb][m]),
                _mm512_extractf32x8_ps::<1>(y_hi[local_nb][m]),
            );
            _mm256_storeu_ps(y_ptr.add(m * 128 + col_off), lo256);
            _mm256_storeu_ps(y_ptr.add(m * 128 + col_off + 8), hi256);
        }
    }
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
        if n.is_multiple_of(p) {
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
                for (i, &tok_i) in toks.iter().enumerate().take(self.ngram).skip(1) {
                    rolling ^= tok_i.wrapping_mul(self.mult[l][i]);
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
    /// Return true iff `dir` (or `dir/backbone`) holds a recognizable DeepSeek-V4.1 `config.json`.
    pub fn is_dsv41_dir(dir: &Path) -> bool {
        let cand = if dir.join("backbone").join("config.json").is_file() {
            dir.join("backbone").join("config.json")
        } else {
            dir.join("config.json")
        };
        let Ok(text) = std::fs::read_to_string(&cand) else {
            return false;
        };
        let Ok(root) = parse_json(&text) else {
            return false;
        };
        let tc = root.get("text_config").unwrap_or(&root);
        let mt = tc
            .get("model_type")
            .or_else(|| root.get("model_type"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if mt.contains("deepseek_v4") || mt.contains("deepseekv4") || mt.contains("dsv4") {
            return true;
        }
        if let Some(archs) = root.get("architectures").and_then(|v| v.as_arr()) {
            for a in archs {
                if let Some(s) = a.as_str() {
                    let low = s.to_ascii_lowercase();
                    if low.contains("deepseek_v4") || low.contains("deepseekv4") || low.contains("dsv4") {
                        return true;
                    }
                }
            }
        }
        // Fallback structural signature unique to DeepSeek-V4.1-Flash checkpoints
        tc.get("engram_layer_ids").is_some()
            || tc.get("dspark_block_size").is_some()
            || (tc.get("compress_ratios").is_some() && tc.get("q_lora_rank").is_some())
    }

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

// ============================================================================
// Exact Pure-Rust Unicode NFKC -> NFD -> StripAccents(Mn|Mc|Me) for Engram
// Generated from Unicode Character Database (Python stdlib unicodedata).
// ============================================================================

const UNICODE_MARK_RANGES: &[(u32, u32)] = &[
    (0x300, 0x36F), (0x483, 0x489), (0x591, 0x5BD), (0x5BF, 0x5BF), (0x5C1, 0x5C2), (0x5C4, 0x5C5),
    (0x5C7, 0x5C7), (0x610, 0x61A), (0x64B, 0x65F), (0x670, 0x670), (0x6D6, 0x6DC), (0x6DF, 0x6E4),
    (0x6E7, 0x6E8), (0x6EA, 0x6ED), (0x711, 0x711), (0x730, 0x74A), (0x7A6, 0x7B0), (0x7EB, 0x7F3),
    (0x7FD, 0x7FD), (0x816, 0x819), (0x81B, 0x823), (0x825, 0x827), (0x829, 0x82D), (0x859, 0x85B),
    (0x898, 0x89F), (0x8CA, 0x8E1), (0x8E3, 0x903), (0x93A, 0x93C), (0x93E, 0x94F), (0x951, 0x957),
    (0x962, 0x963), (0x981, 0x983), (0x9BC, 0x9BC), (0x9BE, 0x9C4), (0x9C7, 0x9C8), (0x9CB, 0x9CD),
    (0x9D7, 0x9D7), (0x9E2, 0x9E3), (0x9FE, 0x9FE), (0xA01, 0xA03), (0xA3C, 0xA3C), (0xA3E, 0xA42),
    (0xA47, 0xA48), (0xA4B, 0xA4D), (0xA51, 0xA51), (0xA70, 0xA71), (0xA75, 0xA75), (0xA81, 0xA83),
    (0xABC, 0xABC), (0xABE, 0xAC5), (0xAC7, 0xAC9), (0xACB, 0xACD), (0xAE2, 0xAE3), (0xAFA, 0xAFF),
    (0xB01, 0xB03), (0xB3C, 0xB3C), (0xB3E, 0xB44), (0xB47, 0xB48), (0xB4B, 0xB4D), (0xB55, 0xB57),
    (0xB62, 0xB63), (0xB82, 0xB82), (0xBBE, 0xBC2), (0xBC6, 0xBC8), (0xBCA, 0xBCD), (0xBD7, 0xBD7),
    (0xC00, 0xC04), (0xC3C, 0xC3C), (0xC3E, 0xC44), (0xC46, 0xC48), (0xC4A, 0xC4D), (0xC55, 0xC56),
    (0xC62, 0xC63), (0xC81, 0xC83), (0xCBC, 0xCBC), (0xCBE, 0xCC4), (0xCC6, 0xCC8), (0xCCA, 0xCCD),
    (0xCD5, 0xCD6), (0xCE2, 0xCE3), (0xCF3, 0xCF3), (0xD00, 0xD03), (0xD3B, 0xD3C), (0xD3E, 0xD44),
    (0xD46, 0xD48), (0xD4A, 0xD4D), (0xD57, 0xD57), (0xD62, 0xD63), (0xD81, 0xD83), (0xDCA, 0xDCA),
    (0xDCF, 0xDD4), (0xDD6, 0xDD6), (0xDD8, 0xDDF), (0xDF2, 0xDF3), (0xE31, 0xE31), (0xE34, 0xE3A),
    (0xE47, 0xE4E), (0xEB1, 0xEB1), (0xEB4, 0xEBC), (0xEC8, 0xECE), (0xF18, 0xF19), (0xF35, 0xF35),
    (0xF37, 0xF37), (0xF39, 0xF39), (0xF3E, 0xF3F), (0xF71, 0xF84), (0xF86, 0xF87), (0xF8D, 0xF97),
    (0xF99, 0xFBC), (0xFC6, 0xFC6), (0x102B, 0x103E), (0x1056, 0x1059), (0x105E, 0x1060), (0x1062, 0x1064),
    (0x1067, 0x106D), (0x1071, 0x1074), (0x1082, 0x108D), (0x108F, 0x108F), (0x109A, 0x109D), (0x135D, 0x135F),
    (0x1712, 0x1715), (0x1732, 0x1734), (0x1752, 0x1753), (0x1772, 0x1773), (0x17B4, 0x17D3), (0x17DD, 0x17DD),
    (0x180B, 0x180D), (0x180F, 0x180F), (0x1885, 0x1886), (0x18A9, 0x18A9), (0x1920, 0x192B), (0x1930, 0x193B),
    (0x1A17, 0x1A1B), (0x1A55, 0x1A5E), (0x1A60, 0x1A7C), (0x1A7F, 0x1A7F), (0x1AB0, 0x1ACE), (0x1B00, 0x1B04),
    (0x1B34, 0x1B44), (0x1B6B, 0x1B73), (0x1B80, 0x1B82), (0x1BA1, 0x1BAD), (0x1BE6, 0x1BF3), (0x1C24, 0x1C37),
    (0x1CD0, 0x1CD2), (0x1CD4, 0x1CE8), (0x1CED, 0x1CED), (0x1CF4, 0x1CF4), (0x1CF7, 0x1CF9), (0x1DC0, 0x1DFF),
    (0x20D0, 0x20F0), (0x2CEF, 0x2CF1), (0x2D7F, 0x2D7F), (0x2DE0, 0x2DFF), (0x302A, 0x302F), (0x3099, 0x309A),
    (0xA66F, 0xA672), (0xA674, 0xA67D), (0xA69E, 0xA69F), (0xA6F0, 0xA6F1), (0xA802, 0xA802), (0xA806, 0xA806),
    (0xA80B, 0xA80B), (0xA823, 0xA827), (0xA82C, 0xA82C), (0xA880, 0xA881), (0xA8B4, 0xA8C5), (0xA8E0, 0xA8F1),
    (0xA8FF, 0xA8FF), (0xA926, 0xA92D), (0xA947, 0xA953), (0xA980, 0xA983), (0xA9B3, 0xA9C0), (0xA9E5, 0xA9E5),
    (0xAA29, 0xAA36), (0xAA43, 0xAA43), (0xAA4C, 0xAA4D), (0xAA7B, 0xAA7D), (0xAAB0, 0xAAB0), (0xAAB2, 0xAAB4),
    (0xAAB7, 0xAAB8), (0xAABE, 0xAABF), (0xAAC1, 0xAAC1), (0xAAEB, 0xAAEF), (0xAAF5, 0xAAF6), (0xABE3, 0xABEA),
    (0xABEC, 0xABED), (0xFB1E, 0xFB1E), (0xFE00, 0xFE0F), (0xFE20, 0xFE2F), (0x101FD, 0x101FD), (0x102E0, 0x102E0),
    (0x10376, 0x1037A), (0x10A01, 0x10A03), (0x10A05, 0x10A06), (0x10A0C, 0x10A0F), (0x10A38, 0x10A3A), (0x10A3F, 0x10A3F),
    (0x10AE5, 0x10AE6), (0x10D24, 0x10D27), (0x10EAB, 0x10EAC), (0x10EFD, 0x10EFF), (0x10F46, 0x10F50), (0x10F82, 0x10F85),
    (0x11000, 0x11002), (0x11038, 0x11046), (0x11070, 0x11070), (0x11073, 0x11074), (0x1107F, 0x11082), (0x110B0, 0x110BA),
    (0x110C2, 0x110C2), (0x11100, 0x11102), (0x11127, 0x11134), (0x11145, 0x11146), (0x11173, 0x11173), (0x11180, 0x11182),
    (0x111B3, 0x111C0), (0x111C9, 0x111CC), (0x111CE, 0x111CF), (0x1122C, 0x11237), (0x1123E, 0x1123E), (0x11241, 0x11241),
    (0x112DF, 0x112EA), (0x11300, 0x11303), (0x1133B, 0x1133C), (0x1133E, 0x11344), (0x11347, 0x11348), (0x1134B, 0x1134D),
    (0x11357, 0x11357), (0x11362, 0x11363), (0x11366, 0x1136C), (0x11370, 0x11374), (0x11435, 0x11446), (0x1145E, 0x1145E),
    (0x114B0, 0x114C3), (0x115AF, 0x115B5), (0x115B8, 0x115C0), (0x115DC, 0x115DD), (0x11630, 0x11640), (0x116AB, 0x116B7),
    (0x1171D, 0x1172B), (0x1182C, 0x1183A), (0x11930, 0x11935), (0x11937, 0x11938), (0x1193B, 0x1193E), (0x11940, 0x11940),
    (0x11942, 0x11943), (0x119D1, 0x119D7), (0x119DA, 0x119E0), (0x119E4, 0x119E4), (0x11A01, 0x11A0A), (0x11A33, 0x11A39),
    (0x11A3B, 0x11A3E), (0x11A47, 0x11A47), (0x11A51, 0x11A5B), (0x11A8A, 0x11A99), (0x11C2F, 0x11C36), (0x11C38, 0x11C3F),
    (0x11C92, 0x11CA7), (0x11CA9, 0x11CB6), (0x11D31, 0x11D36), (0x11D3A, 0x11D3A), (0x11D3C, 0x11D3D), (0x11D3F, 0x11D45),
    (0x11D47, 0x11D47), (0x11D8A, 0x11D8E), (0x11D90, 0x11D91), (0x11D93, 0x11D97), (0x11EF3, 0x11EF6), (0x11F00, 0x11F01),
    (0x11F03, 0x11F03), (0x11F34, 0x11F3A), (0x11F3E, 0x11F42), (0x13440, 0x13440), (0x13447, 0x13455), (0x16AF0, 0x16AF4),
    (0x16B30, 0x16B36), (0x16F4F, 0x16F4F), (0x16F51, 0x16F87), (0x16F8F, 0x16F92), (0x16FE4, 0x16FE4), (0x16FF0, 0x16FF1),
    (0x1BC9D, 0x1BC9E), (0x1CF00, 0x1CF2D), (0x1CF30, 0x1CF46), (0x1D165, 0x1D169), (0x1D16D, 0x1D172), (0x1D17B, 0x1D182),
    (0x1D185, 0x1D18B), (0x1D1AA, 0x1D1AD), (0x1D242, 0x1D244), (0x1DA00, 0x1DA36), (0x1DA3B, 0x1DA6C), (0x1DA75, 0x1DA75),
    (0x1DA84, 0x1DA84), (0x1DA9B, 0x1DA9F), (0x1DAA1, 0x1DAAF), (0x1E000, 0x1E006), (0x1E008, 0x1E018), (0x1E01B, 0x1E021),
    (0x1E023, 0x1E024), (0x1E026, 0x1E02A), (0x1E08F, 0x1E08F), (0x1E130, 0x1E136), (0x1E2AE, 0x1E2AE), (0x1E2EC, 0x1E2EF),
    (0x1E4EC, 0x1E4EF), (0x1E8D0, 0x1E8D6), (0x1E944, 0x1E94A), (0xE0100, 0xE01EF),
];

const UNICODE_NFKC_POOL: &str = " a23\u{3bc}1o1\u{2044}41\u{2044}23\u{2044}4ACEINOUYceinuyDdGgHhIJijJjKkLlL\u{b7}l\u{b7}\u{2bc}nRrSsTtWwZzDZDzdzLJLjljNJNjnj\u{c6}\u{e6}\u{1b7}\u{292}\u{d8}\u{f8}\u{266}\u{279}\u{27b}\u{281}\u{263}x\u{295}\u{2b9};\u{391}\u{b7}\u{395}\u{397}\u{399}\u{39f}\u{3a5}\u{3a9}\u{3b9}\u{3b1}\u{3b5}\u{3b7}\u{3c5}\u{3bf}\u{3c9}\u{3b2}\u{3b8}\u{3c6}\u{3c0}\u{3ba}\u{3c1}\u{3c2}\u{398}\u{3a3}\u{415}\u{413}\u{406}\u{41a}\u{418}\u{423}\u{438}\u{435}\u{433}\u{456}\u{43a}\u{443}\u{474}\u{475}\u{416}\u{436}\u{410}\u{430}\u{4d8}\u{4d9}\u{417}\u{437}\u{41e}\u{43e}\u{4e8}\u{4e9}\u{42d}\u{44d}\u{427}\u{447}\u{42b}\u{44b}\u{565}\u{582}\u{627}\u{648}\u{64a}\u{627}\u{674}\u{648}\u{674}\u{6c7}\u{674}\u{64a}\u{674}\u{6d5}\u{6c1}\u{6d2}\u{928}\u{930}\u{933}\u{915}\u{916}\u{917}\u{91c}\u{921}\u{922}\u{92b}\u{92f}\u{9a1}\u{9a2}\u{9af}\u{a32}\u{a38}\u{a16}\u{a17}\u{a1c}\u{a2b}\u{b21}\u{b22}\u{b92}\u{e32}\u{eb2}\u{eab}\u{e99}\u{eab}\u{ea1}\u{f0b}\u{f42}\u{f4c}\u{f51}\u{f56}\u{f5b}\u{f40}\u{1025}\u{10dc}\u{1b05}\u{1b07}\u{1b09}\u{1b0b}\u{1b0d}\u{1b11}B\u{18e}M\u{222}P\u{250}\u{251}\u{1d02}b\u{259}\u{25b}\u{25c}m\u{14b}\u{254}\u{1d16}\u{1d17}p\u{1d1d}\u{26f}v\u{1d25}\u{3b3}\u{3b4}\u{3c7}\u{43d}\u{252}\u{255}\u{f0}f\u{25f}\u{261}\u{265}\u{268}\u{269}\u{26a}\u{1d7b}\u{29d}\u{26d}\u{1d85}\u{29f}\u{271}\u{270}\u{272}\u{273}\u{274}\u{275}\u{278}\u{282}\u{283}\u{1ab}\u{289}\u{28a}\u{1d1c}\u{28b}\u{28c}\u{290}\u{291}FVXa\u{2be}\u{3a1}`\u{2010}......\u{2032}\u{2032}\u{2032}\u{2032}\u{2032}\u{2035}\u{2035}\u{2035}\u{2035}\u{2035}!!???!!?\u{2032}\u{2032}\u{2032}\u{2032}0456789+\u{2212}=()Rsa/ca/s\u{b0}Cc/oc/u\u{190}\u{b0}F\u{127}NoQSMTELTM\u{5d0}\u{5d1}\u{5d2}\u{5d3}FAX\u{393}\u{3a0}\u{2211}1\u{2044}71\u{2044}91\u{2044}101\u{2044}32\u{2044}31\u{2044}52\u{2044}53\u{2044}54\u{2044}51\u{2044}65\u{2044}61\u{2044}83\u{2044}85\u{2044}87\u{2044}81\u{2044}IIIIIIVVIVIIVIIIIXXIXIIiiiiiivviviiviiiixxixii0\u{2044}3\u{2190}\u{2192}\u{2194}\u{21d0}\u{21d4}\u{21d2}\u{2203}\u{2208}\u{220b}\u{2223}\u{2225}\u{222b}\u{222b}\u{222b}\u{222b}\u{222b}\u{222e}\u{222e}\u{222e}\u{222e}\u{222e}\u{223c}\u{2243}\u{2245}\u{2248}\u{2261}\u{224d}<>\u{2264}\u{2265}\u{2272}\u{2273}\u{2276}\u{2277}\u{227a}\u{227b}\u{2282}\u{2283}\u{2286}\u{2287}\u{22a2}\u{22a8}\u{22a9}\u{22ab}\u{227c}\u{227d}\u{2291}\u{2292}\u{22b2}\u{22b3}\u{22b4}\u{22b5}\u{3008}\u{3009}1011121314151617181920(1)(2)(3)(4)(5)(6)(7)(8)(9)(10)(11)(12)(13)(14)(15)(16)(17)(18)(19)(20)1.2.3.4.5.6.7.8.9.10.11.12.13.14.15.16.17.18.19.20.(a)(b)(c)(d)(e)(f)(g)(h)(i)(j)(k)(l)(m)(n)(o)(p)(q)(r)(s)(t)(u)(v)(w)(x)(y)(z)q\u{222b}\u{222b}\u{222b}\u{222b}::======\u{2add}\u{2d61}\u{6bcd}\u{9f9f}\u{4e00}\u{4e28}\u{4e36}\u{4e3f}\u{4e59}\u{4e85}\u{4e8c}\u{4ea0}\u{4eba}\u{513f}\u{5165}\u{516b}\u{5182}\u{5196}\u{51ab}\u{51e0}\u{51f5}\u{5200}\u{529b}\u{52f9}\u{5315}\u{531a}\u{5338}\u{5341}\u{535c}\u{5369}\u{5382}\u{53b6}\u{53c8}\u{53e3}\u{56d7}\u{571f}\u{58eb}\u{5902}\u{590a}\u{5915}\u{5927}\u{5973}\u{5b50}\u{5b80}\u{5bf8}\u{5c0f}\u{5c22}\u{5c38}\u{5c6e}\u{5c71}\u{5ddb}\u{5de5}\u{5df1}\u{5dfe}\u{5e72}\u{5e7a}\u{5e7f}\u{5ef4}\u{5efe}\u{5f0b}\u{5f13}\u{5f50}\u{5f61}\u{5f73}\u{5fc3}\u{6208}\u{6236}\u{624b}\u{652f}\u{6534}\u{6587}\u{6597}\u{65a4}\u{65b9}\u{65e0}\u{65e5}\u{66f0}\u{6708}\u{6728}\u{6b20}\u{6b62}\u{6b79}\u{6bb3}\u{6bcb}\u{6bd4}\u{6bdb}\u{6c0f}\u{6c14}\u{6c34}\u{706b}\u{722a}\u{7236}\u{723b}\u{723f}\u{7247}\u{7259}\u{725b}\u{72ac}\u{7384}\u{7389}\u{74dc}\u{74e6}\u{7518}\u{751f}\u{7528}\u{7530}\u{758b}\u{7592}\u{7676}\u{767d}\u{76ae}\u{76bf}\u{76ee}\u{77db}\u{77e2}\u{77f3}\u{793a}\u{79b8}\u{79be}\u{7a74}\u{7acb}\u{7af9}\u{7c73}\u{7cf8}\u{7f36}\u{7f51}\u{7f8a}\u{7fbd}\u{8001}\u{800c}\u{8012}\u{8033}\u{807f}\u{8089}\u{81e3}\u{81ea}\u{81f3}\u{81fc}\u{820c}\u{821b}\u{821f}\u{826e}\u{8272}\u{8278}\u{864d}\u{866b}\u{8840}\u{884c}\u{8863}\u{897e}\u{898b}\u{89d2}\u{8a00}\u{8c37}\u{8c46}\u{8c55}\u{8c78}\u{8c9d}\u{8d64}\u{8d70}\u{8db3}\u{8eab}\u{8eca}\u{8f9b}\u{8fb0}\u{8fb5}\u{9091}\u{9149}\u{91c6}\u{91cc}\u{91d1}\u{9577}\u{9580}\u{961c}\u{96b6}\u{96b9}\u{96e8}\u{9751}\u{975e}\u{9762}\u{9769}\u{97cb}\u{97ed}\u{97f3}\u{9801}\u{98a8}\u{98db}\u{98df}\u{9996}\u{9999}\u{99ac}\u{9aa8}\u{9ad8}\u{9adf}\u{9b25}\u{9b2f}\u{9b32}\u{9b3c}\u{9b5a}\u{9ce5}\u{9e75}\u{9e7f}\u{9ea5}\u{9ebb}\u{9ec3}\u{9ecd}\u{9ed1}\u{9ef9}\u{9efd}\u{9f0e}\u{9f13}\u{9f20}\u{9f3b}\u{9f4a}\u{9f52}\u{9f8d}\u{9f9c}\u{9fa0}\u{3012}\u{5344}\u{5345}\u{304b}\u{304d}\u{304f}\u{3051}\u{3053}\u{3055}\u{3057}\u{3059}\u{305b}\u{305d}\u{305f}\u{3061}\u{3064}\u{3066}\u{3068}\u{306f}\u{3072}\u{3075}\u{3078}\u{307b}\u{3046}\u{309d}\u{3088}\u{308a}\u{30ab}\u{30ad}\u{30af}\u{30b1}\u{30b3}\u{30b5}\u{30b7}\u{30b9}\u{30bb}\u{30bd}\u{30bf}\u{30c1}\u{30c4}\u{30c6}\u{30c8}\u{30cf}\u{30d2}\u{30d5}\u{30d8}\u{30db}\u{30a6}\u{30ef}\u{30f0}\u{30f1}\u{30f2}\u{30fd}\u{30b3}\u{30c8}\u{1100}\u{1101}\u{11aa}\u{1102}\u{11ac}\u{11ad}\u{1103}\u{1104}\u{1105}\u{11b0}\u{11b1}\u{11b2}\u{11b3}\u{11b4}\u{11b5}\u{111a}\u{1106}\u{1107}\u{1108}\u{1121}\u{1109}\u{110a}\u{110b}\u{110c}\u{110d}\u{110e}\u{110f}\u{1110}\u{1111}\u{1112}\u{1161}\u{1162}\u{1163}\u{1164}\u{1165}\u{1166}\u{1167}\u{1168}\u{1169}\u{116a}\u{116b}\u{116c}\u{116d}\u{116e}\u{116f}\u{1170}\u{1171}\u{1172}\u{1173}\u{1174}\u{1175}\u{1160}\u{1114}\u{1115}\u{11c7}\u{11c8}\u{11cc}\u{11ce}\u{11d3}\u{11d7}\u{11d9}\u{111c}\u{11dd}\u{11df}\u{111d}\u{111e}\u{1120}\u{1122}\u{1123}\u{1127}\u{1129}\u{112b}\u{112c}\u{112d}\u{112e}\u{112f}\u{1132}\u{1136}\u{1140}\u{1147}\u{114c}\u{11f1}\u{11f2}\u{1157}\u{1158}\u{1159}\u{1184}\u{1185}\u{1188}\u{1191}\u{1192}\u{1194}\u{119e}\u{11a1}\u{4e09}\u{56db}\u{4e0a}\u{4e2d}\u{4e0b}\u{7532}\u{4e19}\u{4e01}\u{5929}\u{5730}(\u{1100})(\u{1102})(\u{1103})(\u{1105})(\u{1106})(\u{1107})(\u{1109})(\u{110b})(\u{110c})(\u{110e})(\u{110f})(\u{1110})(\u{1111})(\u{1112})(\u{1100}\u{1161})(\u{1102}\u{1161})(\u{1103}\u{1161})(\u{1105}\u{1161})(\u{1106}\u{1161})(\u{1107}\u{1161})(\u{1109}\u{1161})(\u{110b}\u{1161})(\u{110c}\u{1161})(\u{110e}\u{1161})(\u{110f}\u{1161})(\u{1110}\u{1161})(\u{1111}\u{1161})(\u{1112}\u{1161})(\u{110c}\u{116e})(\u{110b}\u{1169}\u{110c}\u{1165}\u{11ab})(\u{110b}\u{1169}\u{1112}\u{116e})(\u{4e00})(\u{4e8c})(\u{4e09})(\u{56db})(\u{4e94})(\u{516d})(\u{4e03})(\u{516b})(\u{4e5d})(\u{5341})(\u{6708})(\u{706b})(\u{6c34})(\u{6728})(\u{91d1})(\u{571f})(\u{65e5})(\u{682a})(\u{6709})(\u{793e})(\u{540d})(\u{7279})(\u{8ca1})(\u{795d})(\u{52b4})(\u{4ee3})(\u{547c})(\u{5b66})(\u{76e3})(\u{4f01})(\u{8cc7})(\u{5354})(\u{796d})(\u{4f11})(\u{81ea})(\u{81f3})\u{554f}\u{5e7c}\u{7b8f}PTE212223242526272829303132333435\u{1100}\u{1161}\u{1102}\u{1161}\u{1103}\u{1161}\u{1105}\u{1161}\u{1106}\u{1161}\u{1107}\u{1161}\u{1109}\u{1161}\u{110b}\u{1161}\u{110c}\u{1161}\u{110e}\u{1161}\u{110f}\u{1161}\u{1110}\u{1161}\u{1111}\u{1161}\u{1112}\u{1161}\u{110e}\u{1161}\u{11b7}\u{1100}\u{1169}\u{110c}\u{116e}\u{110b}\u{1174}\u{110b}\u{116e}\u{4e94}\u{516d}\u{4e03}\u{4e5d}\u{682a}\u{6709}\u{793e}\u{540d}\u{7279}\u{8ca1}\u{795d}\u{52b4}\u{79d8}\u{7537}\u{9069}\u{512a}\u{5370}\u{6ce8}\u{9805}\u{4f11}\u{5199}\u{6b63}\u{5de6}\u{53f3}\u{533b}\u{5b97}\u{5b66}\u{76e3}\u{4f01}\u{8cc7}\u{5354}\u{591c}3637383940414243444546474849501\u{6708}2\u{6708}3\u{6708}4\u{6708}5\u{6708}6\u{6708}7\u{6708}8\u{6708}9\u{6708}10\u{6708}11\u{6708}12\u{6708}HgergeVLTD\u{30a2}\u{30a4}\u{30a8}\u{30aa}\u{30ca}\u{30cb}\u{30cc}\u{30cd}\u{30ce}\u{30de}\u{30df}\u{30e0}\u{30e1}\u{30e2}\u{30e4}\u{30e6}\u{30e8}\u{30e9}\u{30ea}\u{30eb}\u{30ec}\u{30ed}\u{4ee4}\u{548c}\u{30a2}\u{30cf}\u{30fc}\u{30c8}\u{30a2}\u{30eb}\u{30d5}\u{30a1}\u{30a2}\u{30f3}\u{30d8}\u{30a2}\u{30a2}\u{30fc}\u{30eb}\u{30a4}\u{30cb}\u{30f3}\u{30af}\u{30a4}\u{30f3}\u{30c1}\u{30a6}\u{30a9}\u{30f3}\u{30a8}\u{30b9}\u{30af}\u{30fc}\u{30c8}\u{30a8}\u{30fc}\u{30ab}\u{30fc}\u{30aa}\u{30f3}\u{30b9}\u{30aa}\u{30fc}\u{30e0}\u{30ab}\u{30a4}\u{30ea}\u{30ab}\u{30e9}\u{30c3}\u{30c8}\u{30ab}\u{30ed}\u{30ea}\u{30fc}\u{30ab}\u{30ed}\u{30f3}\u{30ab}\u{30f3}\u{30de}\u{30ad}\u{30ab}\u{30ad}\u{30cb}\u{30fc}\u{30ad}\u{30e5}\u{30ea}\u{30fc}\u{30ad}\u{30eb}\u{30bf}\u{30fc}\u{30ad}\u{30ed}\u{30ad}\u{30ed}\u{30af}\u{30e9}\u{30e0}\u{30ad}\u{30ed}\u{30e1}\u{30fc}\u{30c8}\u{30eb}\u{30ad}\u{30ed}\u{30ef}\u{30c3}\u{30c8}\u{30af}\u{30e9}\u{30e0}\u{30af}\u{30e9}\u{30e0}\u{30c8}\u{30f3}\u{30af}\u{30eb}\u{30bb}\u{30a4}\u{30ed}\u{30af}\u{30ed}\u{30fc}\u{30cd}\u{30b1}\u{30fc}\u{30b9}\u{30b3}\u{30eb}\u{30ca}\u{30b3}\u{30fc}\u{30db}\u{30b5}\u{30a4}\u{30af}\u{30eb}\u{30b5}\u{30f3}\u{30c1}\u{30fc}\u{30e0}\u{30b7}\u{30ea}\u{30f3}\u{30af}\u{30bb}\u{30f3}\u{30c1}\u{30bb}\u{30f3}\u{30c8}\u{30bf}\u{30fc}\u{30b9}\u{30c6}\u{30b7}\u{30c8}\u{30eb}\u{30c8}\u{30f3}\u{30ca}\u{30ce}\u{30ce}\u{30c3}\u{30c8}\u{30cf}\u{30a4}\u{30c4}\u{30cf}\u{30fc}\u{30bb}\u{30f3}\u{30c8}\u{30cf}\u{30fc}\u{30c4}\u{30cf}\u{30fc}\u{30ec}\u{30eb}\u{30d2}\u{30a2}\u{30b9}\u{30c8}\u{30eb}\u{30d2}\u{30af}\u{30eb}\u{30d2}\u{30b3}\u{30d2}\u{30eb}\u{30d5}\u{30a1}\u{30e9}\u{30c3}\u{30c8}\u{30d5}\u{30a3}\u{30fc}\u{30c8}\u{30d5}\u{30c3}\u{30b7}\u{30a7}\u{30eb}\u{30d5}\u{30e9}\u{30f3}\u{30d8}\u{30af}\u{30bf}\u{30fc}\u{30eb}\u{30d8}\u{30bd}\u{30d8}\u{30cb}\u{30d2}\u{30d8}\u{30eb}\u{30c4}\u{30d8}\u{30f3}\u{30b9}\u{30d8}\u{30fc}\u{30b7}\u{30d8}\u{30fc}\u{30bf}\u{30db}\u{30a4}\u{30f3}\u{30c8}\u{30db}\u{30eb}\u{30c8}\u{30db}\u{30f3}\u{30db}\u{30f3}\u{30c8}\u{30db}\u{30fc}\u{30eb}\u{30db}\u{30fc}\u{30f3}\u{30de}\u{30a4}\u{30af}\u{30ed}\u{30de}\u{30a4}\u{30eb}\u{30de}\u{30c3}\u{30cf}\u{30de}\u{30eb}\u{30af}\u{30de}\u{30f3}\u{30b7}\u{30e7}\u{30f3}\u{30df}\u{30af}\u{30ed}\u{30f3}\u{30df}\u{30ea}\u{30df}\u{30ea}\u{30cf}\u{30fc}\u{30eb}\u{30e1}\u{30ab}\u{30e1}\u{30ab}\u{30c8}\u{30f3}\u{30e1}\u{30fc}\u{30c8}\u{30eb}\u{30e4}\u{30fc}\u{30c8}\u{30e4}\u{30fc}\u{30eb}\u{30e6}\u{30a2}\u{30f3}\u{30ea}\u{30c3}\u{30c8}\u{30eb}\u{30ea}\u{30e9}\u{30eb}\u{30d2}\u{30fc}\u{30eb}\u{30fc}\u{30d5}\u{30eb}\u{30ec}\u{30e0}\u{30ec}\u{30f3}\u{30c8}\u{30b1}\u{30f3}\u{30ef}\u{30c3}\u{30c8}0\u{70b9}1\u{70b9}2\u{70b9}3\u{70b9}4\u{70b9}5\u{70b9}6\u{70b9}7\u{70b9}8\u{70b9}9\u{70b9}10\u{70b9}11\u{70b9}12\u{70b9}13\u{70b9}14\u{70b9}15\u{70b9}16\u{70b9}17\u{70b9}18\u{70b9}19\u{70b9}20\u{70b9}21\u{70b9}22\u{70b9}23\u{70b9}24\u{70b9}hPadaAUbaroVpcdmdm2dm3IU\u{5e73}\u{6210}\u{662d}\u{548c}\u{5927}\u{6b63}\u{660e}\u{6cbb}\u{682a}\u{5f0f}\u{4f1a}\u{793e}pAnA\u{3bc}AmAkAKBMBGBcalkcalpFnF\u{3bc}F\u{3bc}gmgkgHzkHzMHzGHzTHz\u{3bc}lmldlklfmnm\u{3bc}mmmcmkmmm2cm2m2km2mm3cm3m3km3m\u{2215}sm\u{2215}s2PakPaMPaGParadrad\u{2215}srad\u{2215}s2psns\u{3bc}smspVnV\u{3bc}VmVkVMVpWnW\u{3bc}WmWkWMWk\u{3a9}M\u{3a9}a.m.BqcccdC\u{2215}kgCo.dBGyhaHPinKKKMktlmlnloglxmbmilmolPHp.m.PPMPRsrSvWbV\u{2215}mA\u{2215}m1\u{65e5}2\u{65e5}3\u{65e5}4\u{65e5}5\u{65e5}6\u{65e5}7\u{65e5}8\u{65e5}9\u{65e5}10\u{65e5}11\u{65e5}12\u{65e5}13\u{65e5}14\u{65e5}15\u{65e5}16\u{65e5}17\u{65e5}18\u{65e5}19\u{65e5}20\u{65e5}21\u{65e5}22\u{65e5}23\u{65e5}24\u{65e5}25\u{65e5}26\u{65e5}27\u{65e5}28\u{65e5}29\u{65e5}30\u{65e5}31\u{65e5}gal\u{44a}\u{44c}\u{a76f}\u{126}\u{153}\u{a727}\u{ab37}\u{26b}\u{ab52}\u{28d}\u{8c48}\u{66f4}\u{8cc8}\u{6ed1}\u{4e32}\u{53e5}\u{5951}\u{5587}\u{5948}\u{61f6}\u{7669}\u{7f85}\u{863f}\u{87ba}\u{88f8}\u{908f}\u{6a02}\u{6d1b}\u{70d9}\u{73de}\u{843d}\u{916a}\u{99f1}\u{4e82}\u{5375}\u{6b04}\u{721b}\u{862d}\u{9e1e}\u{5d50}\u{6feb}\u{85cd}\u{8964}\u{62c9}\u{81d8}\u{881f}\u{5eca}\u{6717}\u{6d6a}\u{72fc}\u{90ce}\u{4f86}\u{51b7}\u{52de}\u{64c4}\u{6ad3}\u{7210}\u{76e7}\u{8606}\u{865c}\u{8def}\u{9732}\u{9b6f}\u{9dfa}\u{788c}\u{797f}\u{7da0}\u{83c9}\u{9304}\u{8ad6}\u{58df}\u{5f04}\u{7c60}\u{807e}\u{7262}\u{78ca}\u{8cc2}\u{96f7}\u{58d8}\u{5c62}\u{6a13}\u{6dda}\u{6f0f}\u{7d2f}\u{7e37}\u{964b}\u{52d2}\u{808b}\u{51dc}\u{51cc}\u{7a1c}\u{7dbe}\u{83f1}\u{9675}\u{8b80}\u{62cf}\u{8afe}\u{4e39}\u{5be7}\u{6012}\u{7387}\u{7570}\u{5317}\u{78fb}\u{4fbf}\u{5fa9}\u{4e0d}\u{6ccc}\u{6578}\u{7d22}\u{53c3}\u{585e}\u{7701}\u{8449}\u{8aaa}\u{6bba}\u{6c88}\u{62fe}\u{82e5}\u{63a0}\u{7565}\u{4eae}\u{5169}\u{51c9}\u{6881}\u{7ce7}\u{826f}\u{8ad2}\u{91cf}\u{52f5}\u{5442}\u{5eec}\u{65c5}\u{6ffe}\u{792a}\u{95ad}\u{9a6a}\u{9e97}\u{9ece}\u{66c6}\u{6b77}\u{8f62}\u{5e74}\u{6190}\u{6200}\u{649a}\u{6f23}\u{7149}\u{7489}\u{79ca}\u{7df4}\u{806f}\u{8f26}\u{84ee}\u{9023}\u{934a}\u{5217}\u{52a3}\u{54bd}\u{70c8}\u{88c2}\u{5ec9}\u{5ff5}\u{637b}\u{6bae}\u{7c3e}\u{7375}\u{4ee4}\u{56f9}\u{5dba}\u{601c}\u{73b2}\u{7469}\u{7f9a}\u{8046}\u{9234}\u{96f6}\u{9748}\u{9818}\u{4f8b}\u{79ae}\u{91b4}\u{96b8}\u{60e1}\u{4e86}\u{50da}\u{5bee}\u{5c3f}\u{6599}\u{71ce}\u{7642}\u{84fc}\u{907c}\u{6688}\u{962e}\u{5289}\u{677b}\u{67f3}\u{6d41}\u{6e9c}\u{7409}\u{7559}\u{786b}\u{7d10}\u{985e}\u{622e}\u{9678}\u{502b}\u{5d19}\u{6dea}\u{8f2a}\u{5f8b}\u{6144}\u{6817}\u{9686}\u{5229}\u{540f}\u{5c65}\u{6613}\u{674e}\u{68a8}\u{6ce5}\u{7406}\u{75e2}\u{7f79}\u{88cf}\u{88e1}\u{96e2}\u{533f}\u{6eba}\u{541d}\u{71d0}\u{7498}\u{85fa}\u{96a3}\u{9c57}\u{9e9f}\u{6797}\u{6dcb}\u{81e8}\u{7b20}\u{7c92}\u{72c0}\u{7099}\u{8b58}\u{4ec0}\u{8336}\u{523a}\u{5207}\u{5ea6}\u{62d3}\u{7cd6}\u{5b85}\u{6d1e}\u{66b4}\u{8f3b}\u{964d}\u{5ed3}\u{5140}\u{55c0}\u{585a}\u{6674}\u{51de}\u{732a}\u{76ca}\u{793c}\u{795e}\u{7965}\u{798f}\u{9756}\u{7cbe}\u{8612}\u{8af8}\u{9038}\u{90fd}\u{98ef}\u{98fc}\u{9928}\u{9db4}\u{90de}\u{96b7}\u{4fae}\u{50e7}\u{514d}\u{52c9}\u{52e4}\u{5351}\u{559d}\u{5606}\u{5668}\u{5840}\u{58a8}\u{5c64}\u{6094}\u{6168}\u{618e}\u{61f2}\u{654f}\u{65e2}\u{6691}\u{6885}\u{6d77}\u{6e1a}\u{6f22}\u{716e}\u{722b}\u{7422}\u{7891}\u{7949}\u{7948}\u{7950}\u{7956}\u{798d}\u{798e}\u{7a40}\u{7a81}\u{7bc0}\u{7e09}\u{7e41}\u{7f72}\u{8005}\u{81ed}\u{8279}\u{8457}\u{8910}\u{8996}\u{8b01}\u{8b39}\u{8cd3}\u{8d08}\u{8fb6}\u{96e3}\u{97ff}\u{983b}\u{6075}\u{242ee}\u{8218}\u{4e26}\u{51b5}\u{5168}\u{4f80}\u{5145}\u{5180}\u{52c7}\u{52fa}\u{5555}\u{5599}\u{55e2}\u{58b3}\u{5944}\u{5954}\u{5a62}\u{5b28}\u{5ed2}\u{5ed9}\u{5f69}\u{5fad}\u{60d8}\u{614e}\u{6108}\u{6160}\u{6234}\u{63c4}\u{641c}\u{6452}\u{6556}\u{671b}\u{6756}\u{6edb}\u{6ecb}\u{701e}\u{77a7}\u{7235}\u{72af}\u{7471}\u{7506}\u{753b}\u{761d}\u{761f}\u{76db}\u{76f4}\u{774a}\u{7740}\u{78cc}\u{7ab1}\u{7c7b}\u{7d5b}\u{7f3e}\u{8352}\u{83ef}\u{8779}\u{8941}\u{8986}\u{8abf}\u{8acb}\u{8aed}\u{8b8a}\u{8f38}\u{9072}\u{9199}\u{9276}\u{967c}\u{97db}\u{980b}\u{9b12}\u{2284a}\u{22844}\u{233d5}\u{3b9d}\u{4018}\u{4039}\u{25249}\u{25cd0}\u{27ed3}\u{9f43}\u{9f8e}fffiflffifflst\u{574}\u{576}\u{574}\u{565}\u{574}\u{56b}\u{57e}\u{576}\u{574}\u{56d}\u{5d9}\u{5f2}\u{5e2}\u{5d4}\u{5db}\u{5dc}\u{5dd}\u{5e8}\u{5ea}\u{5e9}\u{5d5}\u{5d6}\u{5d8}\u{5da}\u{5de}\u{5e0}\u{5e1}\u{5e3}\u{5e4}\u{5e6}\u{5e7}\u{5d0}\u{5dc}\u{671}\u{67b}\u{67e}\u{680}\u{67a}\u{67f}\u{679}\u{6a4}\u{6a6}\u{684}\u{683}\u{686}\u{687}\u{68d}\u{68c}\u{68e}\u{688}\u{698}\u{691}\u{6a9}\u{6af}\u{6b3}\u{6b1}\u{6ba}\u{6bb}\u{6be}\u{6ad}\u{6c7}\u{6c6}\u{6c8}\u{6cb}\u{6c5}\u{6c9}\u{6d0}\u{649}\u{64a}\u{627}\u{64a}\u{6d5}\u{64a}\u{648}\u{64a}\u{6c7}\u{64a}\u{6c6}\u{64a}\u{6c8}\u{64a}\u{6d0}\u{64a}\u{649}\u{6cc}\u{64a}\u{62c}\u{64a}\u{62d}\u{64a}\u{645}\u{64a}\u{64a}\u{628}\u{62c}\u{628}\u{62d}\u{628}\u{62e}\u{628}\u{645}\u{628}\u{649}\u{628}\u{64a}\u{62a}\u{62c}\u{62a}\u{62d}\u{62a}\u{62e}\u{62a}\u{645}\u{62a}\u{649}\u{62a}\u{64a}\u{62b}\u{62c}\u{62b}\u{645}\u{62b}\u{649}\u{62b}\u{64a}\u{62c}\u{62d}\u{62c}\u{645}\u{62d}\u{62c}\u{62d}\u{645}\u{62e}\u{62c}\u{62e}\u{62d}\u{62e}\u{645}\u{633}\u{62c}\u{633}\u{62d}\u{633}\u{62e}\u{633}\u{645}\u{635}\u{62d}\u{635}\u{645}\u{636}\u{62c}\u{636}\u{62d}\u{636}\u{62e}\u{636}\u{645}\u{637}\u{62d}\u{637}\u{645}\u{638}\u{645}\u{639}\u{62c}\u{639}\u{645}\u{63a}\u{62c}\u{63a}\u{645}\u{641}\u{62c}\u{641}\u{62d}\u{641}\u{62e}\u{641}\u{645}\u{641}\u{649}\u{641}\u{64a}\u{642}\u{62d}\u{642}\u{645}\u{642}\u{649}\u{642}\u{64a}\u{643}\u{627}\u{643}\u{62c}\u{643}\u{62d}\u{643}\u{62e}\u{643}\u{644}\u{643}\u{645}\u{643}\u{649}\u{643}\u{64a}\u{644}\u{62c}\u{644}\u{62d}\u{644}\u{62e}\u{644}\u{645}\u{644}\u{649}\u{644}\u{64a}\u{645}\u{62c}\u{645}\u{62d}\u{645}\u{62e}\u{645}\u{645}\u{645}\u{649}\u{645}\u{64a}\u{646}\u{62c}\u{646}\u{62d}\u{646}\u{62e}\u{646}\u{645}\u{646}\u{649}\u{646}\u{64a}\u{647}\u{62c}\u{647}\u{645}\u{647}\u{649}\u{647}\u{64a}\u{64a}\u{62e}\u{630}\u{631}\u{64a}\u{631}\u{64a}\u{632}\u{64a}\u{646}\u{628}\u{631}\u{628}\u{632}\u{628}\u{646}\u{62a}\u{631}\u{62a}\u{632}\u{62a}\u{646}\u{62b}\u{631}\u{62b}\u{632}\u{62b}\u{646}\u{645}\u{627}\u{646}\u{631}\u{646}\u{632}\u{646}\u{646}\u{64a}\u{647}\u{628}\u{647}\u{62a}\u{647}\u{635}\u{62e}\u{644}\u{647}\u{646}\u{647}\u{647}\u{62b}\u{647}\u{633}\u{647}\u{634}\u{645}\u{634}\u{647}\u{640}\u{637}\u{649}\u{637}\u{64a}\u{639}\u{649}\u{639}\u{64a}\u{63a}\u{649}\u{63a}\u{64a}\u{633}\u{649}\u{633}\u{64a}\u{634}\u{649}\u{634}\u{64a}\u{62d}\u{649}\u{62d}\u{64a}\u{62c}\u{649}\u{62c}\u{64a}\u{62e}\u{649}\u{62e}\u{64a}\u{635}\u{649}\u{635}\u{64a}\u{636}\u{649}\u{636}\u{64a}\u{634}\u{62c}\u{634}\u{62d}\u{634}\u{62e}\u{634}\u{631}\u{633}\u{631}\u{635}\u{631}\u{636}\u{631}\u{62a}\u{62c}\u{645}\u{62a}\u{62d}\u{62c}\u{62a}\u{62d}\u{645}\u{62a}\u{62e}\u{645}\u{62a}\u{645}\u{62c}\u{62a}\u{645}\u{62d}\u{62a}\u{645}\u{62e}\u{62c}\u{645}\u{62d}\u{62d}\u{645}\u{64a}\u{62d}\u{645}\u{649}\u{633}\u{62d}\u{62c}\u{633}\u{62c}\u{62d}\u{633}\u{62c}\u{649}\u{633}\u{645}\u{62d}\u{633}\u{645}\u{62c}\u{633}\u{645}\u{645}\u{635}\u{62d}\u{62d}\u{635}\u{645}\u{645}\u{634}\u{62d}\u{645}\u{634}\u{62c}\u{64a}\u{634}\u{645}\u{62e}\u{634}\u{645}\u{645}\u{636}\u{62d}\u{649}\u{636}\u{62e}\u{645}\u{637}\u{645}\u{62d}\u{637}\u{645}\u{645}\u{637}\u{645}\u{64a}\u{639}\u{62c}\u{645}\u{639}\u{645}\u{645}\u{639}\u{645}\u{649}\u{63a}\u{645}\u{645}\u{63a}\u{645}\u{64a}\u{63a}\u{645}\u{649}\u{641}\u{62e}\u{645}\u{642}\u{645}\u{62d}\u{642}\u{645}\u{645}\u{644}\u{62d}\u{645}\u{644}\u{62d}\u{64a}\u{644}\u{62d}\u{649}\u{644}\u{62c}\u{62c}\u{644}\u{62e}\u{645}\u{644}\u{645}\u{62d}\u{645}\u{62d}\u{62c}\u{645}\u{62d}\u{645}\u{645}\u{62d}\u{64a}\u{645}\u{62c}\u{62d}\u{645}\u{62c}\u{645}\u{645}\u{62e}\u{62c}\u{645}\u{62e}\u{645}\u{645}\u{62c}\u{62e}\u{647}\u{645}\u{62c}\u{647}\u{645}\u{645}\u{646}\u{62d}\u{645}\u{646}\u{62d}\u{649}\u{646}\u{62c}\u{645}\u{646}\u{62c}\u{649}\u{646}\u{645}\u{64a}\u{646}\u{645}\u{649}\u{64a}\u{645}\u{645}\u{628}\u{62e}\u{64a}\u{62a}\u{62c}\u{64a}\u{62a}\u{62c}\u{649}\u{62a}\u{62e}\u{64a}\u{62a}\u{62e}\u{649}\u{62a}\u{645}\u{64a}\u{62a}\u{645}\u{649}\u{62c}\u{645}\u{64a}\u{62c}\u{62d}\u{649}\u{62c}\u{645}\u{649}\u{633}\u{62e}\u{649}\u{635}\u{62d}\u{64a}\u{634}\u{62d}\u{64a}\u{636}\u{62d}\u{64a}\u{644}\u{62c}\u{64a}\u{644}\u{645}\u{64a}\u{64a}\u{62d}\u{64a}\u{64a}\u{62c}\u{64a}\u{64a}\u{645}\u{64a}\u{645}\u{645}\u{64a}\u{642}\u{645}\u{64a}\u{646}\u{62d}\u{64a}\u{639}\u{645}\u{64a}\u{643}\u{645}\u{64a}\u{646}\u{62c}\u{62d}\u{645}\u{62e}\u{64a}\u{644}\u{62c}\u{645}\u{643}\u{645}\u{645}\u{62c}\u{62d}\u{64a}\u{62d}\u{62c}\u{64a}\u{645}\u{62c}\u{64a}\u{641}\u{645}\u{64a}\u{628}\u{62d}\u{64a}\u{633}\u{62e}\u{64a}\u{646}\u{62c}\u{64a}\u{635}\u{644}\u{6d2}\u{642}\u{644}\u{6d2}\u{627}\u{644}\u{644}\u{647}\u{627}\u{643}\u{628}\u{631}\u{645}\u{62d}\u{645}\u{62f}\u{635}\u{644}\u{639}\u{645}\u{631}\u{633}\u{648}\u{644}\u{639}\u{644}\u{64a}\u{647}\u{648}\u{633}\u{644}\u{645}\u{635}\u{644}\u{649}\u{635}\u{644}\u{649} \u{627}\u{644}\u{644}\u{647} \u{639}\u{644}\u{64a}\u{647} \u{648}\u{633}\u{644}\u{645}\u{62c}\u{644} \u{62c}\u{644}\u{627}\u{644}\u{647}\u{631}\u{6cc}\u{627}\u{644},\u{3001}\u{3002}:!?\u{3016}\u{3017}\u{2014}\u{2013}_{}\u{3014}\u{3015}\u{3010}\u{3011}\u{300a}\u{300b}\u{300c}\u{300d}\u{300e}\u{300f}[]#&*-\\$%@\u{621}\u{628}\u{629}\u{62a}\u{62b}\u{62c}\u{62d}\u{62e}\u{62f}\u{632}\u{633}\u{634}\u{635}\u{636}\u{637}\u{638}\u{639}\u{63a}\u{641}\u{642}\u{643}\u{644}\u{645}\u{646}\u{644}\u{627}\"'/^|~\u{2985}\u{2986}\u{30fb}\u{30a1}\u{30a3}\u{30a5}\u{30a7}\u{30a9}\u{30e3}\u{30e5}\u{30e7}\u{30c3}\u{30fc}\u{30f3}\u{a2}\u{a3}\u{ac}\u{a6}\u{a5}\u{20a9}\u{2502}\u{2191}\u{2193}\u{25a0}\u{25cb}\u{2d0}\u{2d1}\u{299}\u{253}\u{2a3}\u{ab66}\u{2a5}\u{2a4}\u{256}\u{257}\u{1d91}\u{258}\u{25e}\u{2a9}\u{264}\u{262}\u{260}\u{29b}\u{29c}\u{267}\u{284}\u{2aa}\u{2ab}\u{26c}\u{1df04}\u{a78e}\u{26e}\u{1df05}\u{28e}\u{1df06}\u{276}\u{277}\u{27a}\u{1df08}\u{27d}\u{27e}\u{280}\u{2a8}\u{2a6}\u{ab67}\u{2a7}\u{288}\u{2c71}\u{28f}\u{2a1}\u{2a2}\u{298}\u{1c0}\u{1c1}\u{1c2}\u{1df0a}\u{1df1e}\u{11099}\u{1109b}\u{110a5}\u{1d157}\u{1d158}\u{1d1b9}\u{1d1ba}\u{131}\u{237}\u{392}\u{394}\u{396}\u{39a}\u{39b}\u{39c}\u{39d}\u{39e}\u{3a4}\u{3a6}\u{3a7}\u{3a8}\u{2207}\u{3b6}\u{3bb}\u{3bd}\u{3be}\u{3c3}\u{3c4}\u{3c8}\u{2202}\u{3dc}\u{3dd}\u{431}\u{432}\u{434}\u{43b}\u{43c}\u{43f}\u{440}\u{441}\u{442}\u{444}\u{445}\u{446}\u{448}\u{44e}\u{a689}\u{458}\u{4af}\u{4cf}\u{491}\u{455}\u{45f}\u{4ab}\u{a651}\u{4b1}\u{66e}\u{6a1}\u{66f}0.0,1,2,3,4,5,6,7,8,9,(A)(B)(C)(D)(E)(F)(G)(H)(I)(J)(K)(L)(M)(N)(O)(P)(Q)(R)(S)(T)(U)(V)(W)(X)(Y)(Z)\u{3014}S\u{3015}CDWZHVSDSSPPVWCMCMDMRDJ\u{307b}\u{304b}\u{30b3}\u{30b3}\u{5b57}\u{53cc}\u{591a}\u{89e3}\u{4ea4}\u{6620}\u{7121}\u{524d}\u{5f8c}\u{518d}\u{65b0}\u{521d}\u{7d42}\u{8ca9}\u{58f0}\u{5439}\u{6f14}\u{6295}\u{6355}\u{904a}\u{6307}\u{6253}\u{7981}\u{7a7a}\u{5408}\u{6e80}\u{7533}\u{5272}\u{55b6}\u{914d}\u{3014}\u{672c}\u{3015}\u{3014}\u{4e09}\u{3015}\u{3014}\u{4e8c}\u{3015}\u{3014}\u{5b89}\u{3015}\u{3014}\u{70b9}\u{3015}\u{3014}\u{6253}\u{3015}\u{3014}\u{76d7}\u{3015}\u{3014}\u{52dd}\u{3015}\u{3014}\u{6557}\u{3015}\u{5f97}\u{53ef}\u{4e3d}\u{4e38}\u{4e41}\u{20122}\u{4f60}\u{4fbb}\u{5002}\u{507a}\u{5099}\u{50cf}\u{349e}\u{2063a}\u{5154}\u{5164}\u{5177}\u{2051c}\u{34b9}\u{5167}\u{2054b}\u{5197}\u{51a4}\u{4ecc}\u{51ac}\u{291df}\u{5203}\u{34df}\u{523b}\u{5246}\u{5277}\u{3515}\u{5305}\u{5306}\u{5349}\u{535a}\u{5373}\u{537d}\u{537f}\u{20a2c}\u{7070}\u{53ca}\u{53df}\u{20b63}\u{53eb}\u{53f1}\u{5406}\u{549e}\u{5438}\u{5448}\u{5468}\u{54a2}\u{54f6}\u{5510}\u{5553}\u{5563}\u{5584}\u{55ab}\u{55b3}\u{55c2}\u{5716}\u{5717}\u{5651}\u{5674}\u{58ee}\u{57ce}\u{57f4}\u{580d}\u{578b}\u{5832}\u{5831}\u{58ac}\u{214e4}\u{58f2}\u{58f7}\u{5906}\u{5922}\u{5962}\u{216a8}\u{216ea}\u{59ec}\u{5a1b}\u{5a27}\u{59d8}\u{5a66}\u{36ee}\u{36fc}\u{5b08}\u{5b3e}\u{219c8}\u{5bc3}\u{5bd8}\u{5bf3}\u{21b18}\u{5bff}\u{5c06}\u{5f53}\u{3781}\u{5c60}\u{5cc0}\u{5c8d}\u{21de4}\u{5d43}\u{21de6}\u{5d6e}\u{5d6b}\u{5d7c}\u{5de1}\u{5de2}\u{382f}\u{5dfd}\u{5e28}\u{5e3d}\u{5e69}\u{3862}\u{22183}\u{387c}\u{5eb0}\u{5eb3}\u{5eb6}\u{2a392}\u{22331}\u{8201}\u{5f22}\u{38c7}\u{232b8}\u{261da}\u{5f62}\u{5f6b}\u{38e3}\u{5f9a}\u{5fcd}\u{5fd7}\u{5ff9}\u{6081}\u{393a}\u{391c}\u{226d4}\u{60c7}\u{6148}\u{614c}\u{617a}\u{61b2}\u{61a4}\u{61af}\u{61de}\u{6210}\u{621b}\u{625d}\u{62b1}\u{62d4}\u{6350}\u{22b0c}\u{633d}\u{62fc}\u{6368}\u{6383}\u{63e4}\u{22bf1}\u{6422}\u{63c5}\u{63a9}\u{3a2e}\u{6469}\u{647e}\u{649d}\u{6477}\u{3a6c}\u{656c}\u{2300a}\u{65e3}\u{66f8}\u{6649}\u{3b19}\u{3b08}\u{3ae4}\u{5192}\u{5195}\u{6700}\u{669c}\u{80ad}\u{43d9}\u{6721}\u{675e}\u{6753}\u{233c3}\u{3b49}\u{67fa}\u{6785}\u{6852}\u{2346d}\u{688e}\u{681f}\u{6914}\u{6942}\u{69a3}\u{69ea}\u{6aa8}\u{236a3}\u{6adb}\u{3c18}\u{6b21}\u{238a7}\u{6b54}\u{3c4e}\u{6b72}\u{6b9f}\u{6bbb}\u{23a8d}\u{21d0b}\u{23afa}\u{6c4e}\u{23cbc}\u{6cbf}\u{6ccd}\u{6c67}\u{6d16}\u{6d3e}\u{6d69}\u{6d78}\u{6d85}\u{23d1e}\u{6d34}\u{6e2f}\u{6e6e}\u{3d33}\u{6ec7}\u{23ed1}\u{6df9}\u{6f6e}\u{23f5e}\u{23f8e}\u{6fc6}\u{7039}\u{701b}\u{3d96}\u{704a}\u{707d}\u{7077}\u{70ad}\u{20525}\u{7145}\u{24263}\u{719c}\u{243ab}\u{7228}\u{7250}\u{24608}\u{7280}\u{7295}\u{24735}\u{24814}\u{737a}\u{738b}\u{3eac}\u{73a5}\u{3eb8}\u{7447}\u{745c}\u{7485}\u{74ca}\u{3f1b}\u{7524}\u{24c36}\u{753e}\u{24c92}\u{2219f}\u{7610}\u{24fa1}\u{24fb8}\u{25044}\u{3ffc}\u{4008}\u{250f3}\u{250f2}\u{25119}\u{25133}\u{771e}\u{771f}\u{778b}\u{4046}\u{4096}\u{2541d}\u{784e}\u{40e3}\u{25626}\u{2569a}\u{256c5}\u{79eb}\u{412f}\u{7a4a}\u{7a4f}\u{2597c}\u{25aa7}\u{7aee}\u{4202}\u{25bab}\u{7bc6}\u{7bc9}\u{4227}\u{25c80}\u{7cd2}\u{42a0}\u{7ce8}\u{7ce3}\u{7d00}\u{25f86}\u{7d63}\u{4301}\u{7dc7}\u{7e02}\u{7e45}\u{4334}\u{26228}\u{26247}\u{4359}\u{262d9}\u{7f7a}\u{2633e}\u{7f95}\u{7ffa}\u{264da}\u{26523}\u{8060}\u{265a8}\u{8070}\u{2335f}\u{43d5}\u{80b2}\u{8103}\u{440b}\u{813e}\u{5ab5}\u{267a7}\u{267b5}\u{23393}\u{2339c}\u{8204}\u{8f9e}\u{446b}\u{8291}\u{828b}\u{829d}\u{52b3}\u{82b1}\u{82b3}\u{82bd}\u{82e6}\u{26b3c}\u{831d}\u{8363}\u{83ad}\u{8323}\u{83bd}\u{83e7}\u{8353}\u{83ca}\u{83cc}\u{83dc}\u{26c36}\u{26d6b}\u{26cd5}\u{452b}\u{84f1}\u{84f3}\u{8516}\u{273ca}\u{8564}\u{26f2c}\u{455d}\u{4561}\u{26fb1}\u{270d2}\u{456b}\u{8650}\u{8667}\u{8669}\u{86a9}\u{8688}\u{870e}\u{86e2}\u{8728}\u{876b}\u{8786}\u{45d7}\u{87e1}\u{8801}\u{45f9}\u{8860}\u{27667}\u{88d7}\u{88de}\u{4635}\u{88fa}\u{34bb}\u{278ae}\u{27966}\u{46be}\u{46c7}\u{8aa0}\u{27ca8}\u{8cab}\u{8cc1}\u{8d1b}\u{8d77}\u{27f2f}\u{20804}\u{8dcb}\u{8dbc}\u{8df0}\u{208de}\u{8ed4}\u{285d2}\u{285ed}\u{9094}\u{90f1}\u{9111}\u{2872e}\u{911b}\u{9238}\u{92d7}\u{92d8}\u{927c}\u{93f9}\u{9415}\u{28bfa}\u{958b}\u{4995}\u{95b7}\u{28d77}\u{49e6}\u{96c3}\u{5db2}\u{9723}\u{29145}\u{2921a}\u{4a6e}\u{4a76}\u{97e0}\u{2940a}\u{4ab2}\u{29496}\u{9829}\u{295b6}\u{98e2}\u{4b33}\u{9929}\u{99a7}\u{99c2}\u{99fe}\u{4bce}\u{29b30}\u{9c40}\u{9cfd}\u{4cce}\u{4ced}\u{9d67}\u{2a0ce}\u{4cf8}\u{2a105}\u{2a20e}\u{2a291}\u{4d56}\u{9efe}\u{9f05}\u{9f0f}\u{9f16}\u{2a600}";

// Sorted by codepoint: (cp, byte_off, byte_len) into UNICODE_NFKC_POOL
const UNICODE_NFKC_MAP: &[(u32, u32, u8)] = &[
    (0xA0, 0, 1), (0xA8, 0, 1), (0xAA, 1, 1), (0xAF, 0, 1), (0xB2, 2, 1),
    (0xB3, 3, 1), (0xB4, 0, 1), (0xB5, 4, 2), (0xB8, 0, 1), (0xB9, 6, 1),
    (0xBA, 7, 1), (0xBC, 8, 5), (0xBD, 13, 5), (0xBE, 18, 5), (0xC0, 23, 1),
    (0xC1, 23, 1), (0xC2, 23, 1), (0xC3, 23, 1), (0xC4, 23, 1), (0xC5, 23, 1),
    (0xC7, 24, 1), (0xC8, 25, 1), (0xC9, 25, 1), (0xCA, 25, 1), (0xCB, 25, 1),
    (0xCC, 26, 1), (0xCD, 26, 1), (0xCE, 26, 1), (0xCF, 26, 1), (0xD1, 27, 1),
    (0xD2, 28, 1), (0xD3, 28, 1), (0xD4, 28, 1), (0xD5, 28, 1), (0xD6, 28, 1),
    (0xD9, 29, 1), (0xDA, 29, 1), (0xDB, 29, 1), (0xDC, 29, 1), (0xDD, 30, 1),
    (0xE0, 1, 1), (0xE1, 1, 1), (0xE2, 1, 1), (0xE3, 1, 1), (0xE4, 1, 1),
    (0xE5, 1, 1), (0xE7, 31, 1), (0xE8, 32, 1), (0xE9, 32, 1), (0xEA, 32, 1),
    (0xEB, 32, 1), (0xEC, 33, 1), (0xED, 33, 1), (0xEE, 33, 1), (0xEF, 33, 1),
    (0xF1, 34, 1), (0xF2, 7, 1), (0xF3, 7, 1), (0xF4, 7, 1), (0xF5, 7, 1),
    (0xF6, 7, 1), (0xF9, 35, 1), (0xFA, 35, 1), (0xFB, 35, 1), (0xFC, 35, 1),
    (0xFD, 36, 1), (0xFF, 36, 1), (0x100, 23, 1), (0x101, 1, 1), (0x102, 23, 1),
    (0x103, 1, 1), (0x104, 23, 1), (0x105, 1, 1), (0x106, 24, 1), (0x107, 31, 1),
    (0x108, 24, 1), (0x109, 31, 1), (0x10A, 24, 1), (0x10B, 31, 1), (0x10C, 24, 1),
    (0x10D, 31, 1), (0x10E, 37, 1), (0x10F, 38, 1), (0x112, 25, 1), (0x113, 32, 1),
    (0x114, 25, 1), (0x115, 32, 1), (0x116, 25, 1), (0x117, 32, 1), (0x118, 25, 1),
    (0x119, 32, 1), (0x11A, 25, 1), (0x11B, 32, 1), (0x11C, 39, 1), (0x11D, 40, 1),
    (0x11E, 39, 1), (0x11F, 40, 1), (0x120, 39, 1), (0x121, 40, 1), (0x122, 39, 1),
    (0x123, 40, 1), (0x124, 41, 1), (0x125, 42, 1), (0x128, 26, 1), (0x129, 33, 1),
    (0x12A, 26, 1), (0x12B, 33, 1), (0x12C, 26, 1), (0x12D, 33, 1), (0x12E, 26, 1),
    (0x12F, 33, 1), (0x130, 26, 1), (0x132, 43, 2), (0x133, 45, 2), (0x134, 47, 1),
    (0x135, 48, 1), (0x136, 49, 1), (0x137, 50, 1), (0x139, 51, 1), (0x13A, 52, 1),
    (0x13B, 51, 1), (0x13C, 52, 1), (0x13D, 51, 1), (0x13E, 52, 1), (0x13F, 53, 3),
    (0x140, 56, 3), (0x143, 27, 1), (0x144, 34, 1), (0x145, 27, 1), (0x146, 34, 1),
    (0x147, 27, 1), (0x148, 34, 1), (0x149, 59, 3), (0x14C, 28, 1), (0x14D, 7, 1),
    (0x14E, 28, 1), (0x14F, 7, 1), (0x150, 28, 1), (0x151, 7, 1), (0x154, 62, 1),
    (0x155, 63, 1), (0x156, 62, 1), (0x157, 63, 1), (0x158, 62, 1), (0x159, 63, 1),
    (0x15A, 64, 1), (0x15B, 65, 1), (0x15C, 64, 1), (0x15D, 65, 1), (0x15E, 64, 1),
    (0x15F, 65, 1), (0x160, 64, 1), (0x161, 65, 1), (0x162, 66, 1), (0x163, 67, 1),
    (0x164, 66, 1), (0x165, 67, 1), (0x168, 29, 1), (0x169, 35, 1), (0x16A, 29, 1),
    (0x16B, 35, 1), (0x16C, 29, 1), (0x16D, 35, 1), (0x16E, 29, 1), (0x16F, 35, 1),
    (0x170, 29, 1), (0x171, 35, 1), (0x172, 29, 1), (0x173, 35, 1), (0x174, 68, 1),
    (0x175, 69, 1), (0x176, 30, 1), (0x177, 36, 1), (0x178, 30, 1), (0x179, 70, 1),
    (0x17A, 71, 1), (0x17B, 70, 1), (0x17C, 71, 1), (0x17D, 70, 1), (0x17E, 71, 1),
    (0x17F, 65, 1), (0x1A0, 28, 1), (0x1A1, 7, 1), (0x1AF, 29, 1), (0x1B0, 35, 1),
    (0x1C4, 72, 2), (0x1C5, 74, 2), (0x1C6, 76, 2), (0x1C7, 78, 2), (0x1C8, 80, 2),
    (0x1C9, 82, 2), (0x1CA, 84, 2), (0x1CB, 86, 2), (0x1CC, 88, 2), (0x1CD, 23, 1),
    (0x1CE, 1, 1), (0x1CF, 26, 1), (0x1D0, 33, 1), (0x1D1, 28, 1), (0x1D2, 7, 1),
    (0x1D3, 29, 1), (0x1D4, 35, 1), (0x1D5, 29, 1), (0x1D6, 35, 1), (0x1D7, 29, 1),
    (0x1D8, 35, 1), (0x1D9, 29, 1), (0x1DA, 35, 1), (0x1DB, 29, 1), (0x1DC, 35, 1),
    (0x1DE, 23, 1), (0x1DF, 1, 1), (0x1E0, 23, 1), (0x1E1, 1, 1), (0x1E2, 90, 2),
    (0x1E3, 92, 2), (0x1E6, 39, 1), (0x1E7, 40, 1), (0x1E8, 49, 1), (0x1E9, 50, 1),
    (0x1EA, 28, 1), (0x1EB, 7, 1), (0x1EC, 28, 1), (0x1ED, 7, 1), (0x1EE, 94, 2),
    (0x1EF, 96, 2), (0x1F0, 48, 1), (0x1F1, 72, 2), (0x1F2, 74, 2), (0x1F3, 76, 2),
    (0x1F4, 39, 1), (0x1F5, 40, 1), (0x1F8, 27, 1), (0x1F9, 34, 1), (0x1FA, 23, 1),
    (0x1FB, 1, 1), (0x1FC, 90, 2), (0x1FD, 92, 2), (0x1FE, 98, 2), (0x1FF, 100, 2),
    (0x200, 23, 1), (0x201, 1, 1), (0x202, 23, 1), (0x203, 1, 1), (0x204, 25, 1),
    (0x205, 32, 1), (0x206, 25, 1), (0x207, 32, 1), (0x208, 26, 1), (0x209, 33, 1),
    (0x20A, 26, 1), (0x20B, 33, 1), (0x20C, 28, 1), (0x20D, 7, 1), (0x20E, 28, 1),
    (0x20F, 7, 1), (0x210, 62, 1), (0x211, 63, 1), (0x212, 62, 1), (0x213, 63, 1),
    (0x214, 29, 1), (0x215, 35, 1), (0x216, 29, 1), (0x217, 35, 1), (0x218, 64, 1),
    (0x219, 65, 1), (0x21A, 66, 1), (0x21B, 67, 1), (0x21E, 41, 1), (0x21F, 42, 1),
    (0x226, 23, 1), (0x227, 1, 1), (0x228, 25, 1), (0x229, 32, 1), (0x22A, 28, 1),
    (0x22B, 7, 1), (0x22C, 28, 1), (0x22D, 7, 1), (0x22E, 28, 1), (0x22F, 7, 1),
    (0x230, 28, 1), (0x231, 7, 1), (0x232, 30, 1), (0x233, 36, 1), (0x2B0, 42, 1),
    (0x2B1, 102, 2), (0x2B2, 48, 1), (0x2B3, 63, 1), (0x2B4, 104, 2), (0x2B5, 106, 2),
    (0x2B6, 108, 2), (0x2B7, 69, 1), (0x2B8, 36, 1), (0x2D8, 0, 1), (0x2D9, 0, 1),
    (0x2DA, 0, 1), (0x2DB, 0, 1), (0x2DC, 0, 1), (0x2DD, 0, 1), (0x2E0, 110, 2),
    (0x2E1, 52, 1), (0x2E2, 65, 1), (0x2E3, 112, 1), (0x2E4, 113, 2), (0x374, 115, 2),
    (0x37A, 0, 1), (0x37E, 117, 1), (0x384, 0, 1), (0x385, 0, 1), (0x386, 118, 2),
    (0x387, 120, 2), (0x388, 122, 2), (0x389, 124, 2), (0x38A, 126, 2), (0x38C, 128, 2),
    (0x38E, 130, 2), (0x38F, 132, 2), (0x390, 134, 2), (0x3AA, 126, 2), (0x3AB, 130, 2),
    (0x3AC, 136, 2), (0x3AD, 138, 2), (0x3AE, 140, 2), (0x3AF, 134, 2), (0x3B0, 142, 2),
    (0x3CA, 134, 2), (0x3CB, 142, 2), (0x3CC, 144, 2), (0x3CD, 142, 2), (0x3CE, 146, 2),
    (0x3D0, 148, 2), (0x3D1, 150, 2), (0x3D2, 130, 2), (0x3D3, 130, 2), (0x3D4, 130, 2),
    (0x3D5, 152, 2), (0x3D6, 154, 2), (0x3F0, 156, 2), (0x3F1, 158, 2), (0x3F2, 160, 2),
    (0x3F4, 162, 2), (0x3F5, 138, 2), (0x3F9, 164, 2), (0x400, 166, 2), (0x401, 166, 2),
    (0x403, 168, 2), (0x407, 170, 2), (0x40C, 172, 2), (0x40D, 174, 2), (0x40E, 176, 2),
    (0x419, 174, 2), (0x439, 178, 2), (0x450, 180, 2), (0x451, 180, 2), (0x453, 182, 2),
    (0x457, 184, 2), (0x45C, 186, 2), (0x45D, 178, 2), (0x45E, 188, 2), (0x476, 190, 2),
    (0x477, 192, 2), (0x4C1, 194, 2), (0x4C2, 196, 2), (0x4D0, 198, 2), (0x4D1, 200, 2),
    (0x4D2, 198, 2), (0x4D3, 200, 2), (0x4D6, 166, 2), (0x4D7, 180, 2), (0x4DA, 202, 2),
    (0x4DB, 204, 2), (0x4DC, 194, 2), (0x4DD, 196, 2), (0x4DE, 206, 2), (0x4DF, 208, 2),
    (0x4E2, 174, 2), (0x4E3, 178, 2), (0x4E4, 174, 2), (0x4E5, 178, 2), (0x4E6, 210, 2),
    (0x4E7, 212, 2), (0x4EA, 214, 2), (0x4EB, 216, 2), (0x4EC, 218, 2), (0x4ED, 220, 2),
    (0x4EE, 176, 2), (0x4EF, 188, 2), (0x4F0, 176, 2), (0x4F1, 188, 2), (0x4F2, 176, 2),
    (0x4F3, 188, 2), (0x4F4, 222, 2), (0x4F5, 224, 2), (0x4F8, 226, 2), (0x4F9, 228, 2),
    (0x587, 230, 4), (0x622, 234, 2), (0x623, 234, 2), (0x624, 236, 2), (0x625, 234, 2),
    (0x626, 238, 2), (0x675, 240, 4), (0x676, 244, 4), (0x677, 248, 4), (0x678, 252, 4),
    (0x6C0, 256, 2), (0x6C2, 258, 2), (0x6D3, 260, 2), (0x929, 262, 3), (0x931, 265, 3),
    (0x934, 268, 3), (0x958, 271, 3), (0x959, 274, 3), (0x95A, 277, 3), (0x95B, 280, 3),
    (0x95C, 283, 3), (0x95D, 286, 3), (0x95E, 289, 3), (0x95F, 292, 3), (0x9DC, 295, 3),
    (0x9DD, 298, 3), (0x9DF, 301, 3), (0xA33, 304, 3), (0xA36, 307, 3), (0xA59, 310, 3),
    (0xA5A, 313, 3), (0xA5B, 316, 3), (0xA5E, 319, 3), (0xB5C, 322, 3), (0xB5D, 325, 3),
    (0xB94, 328, 3), (0xE33, 331, 3), (0xEB3, 334, 3), (0xEDC, 337, 6), (0xEDD, 343, 6),
    (0xF0C, 349, 3), (0xF43, 352, 3), (0xF4D, 355, 3), (0xF52, 358, 3), (0xF57, 361, 3),
    (0xF5C, 364, 3), (0xF69, 367, 3), (0x1026, 370, 3), (0x10FC, 373, 3), (0x1B06, 376, 3),
    (0x1B08, 379, 3), (0x1B0A, 382, 3), (0x1B0C, 385, 3), (0x1B0E, 388, 3), (0x1B12, 391, 3),
    (0x1D2C, 23, 1), (0x1D2D, 90, 2), (0x1D2E, 394, 1), (0x1D30, 37, 1), (0x1D31, 25, 1),
    (0x1D32, 395, 2), (0x1D33, 39, 1), (0x1D34, 41, 1), (0x1D35, 26, 1), (0x1D36, 47, 1),
    (0x1D37, 49, 1), (0x1D38, 51, 1), (0x1D39, 397, 1), (0x1D3A, 27, 1), (0x1D3C, 28, 1),
    (0x1D3D, 398, 2), (0x1D3E, 400, 1), (0x1D3F, 62, 1), (0x1D40, 66, 1), (0x1D41, 29, 1),
    (0x1D42, 68, 1), (0x1D43, 1, 1), (0x1D44, 401, 2), (0x1D45, 403, 2), (0x1D46, 405, 3),
    (0x1D47, 408, 1), (0x1D48, 38, 1), (0x1D49, 32, 1), (0x1D4A, 409, 2), (0x1D4B, 411, 2),
    (0x1D4C, 413, 2), (0x1D4D, 40, 1), (0x1D4F, 50, 1), (0x1D50, 415, 1), (0x1D51, 416, 2),
    (0x1D52, 7, 1), (0x1D53, 418, 2), (0x1D54, 420, 3), (0x1D55, 423, 3), (0x1D56, 426, 1),
    (0x1D57, 67, 1), (0x1D58, 35, 1), (0x1D59, 427, 3), (0x1D5A, 430, 2), (0x1D5B, 432, 1),
    (0x1D5C, 433, 3), (0x1D5D, 148, 2), (0x1D5E, 436, 2), (0x1D5F, 438, 2), (0x1D60, 152, 2),
    (0x1D61, 440, 2), (0x1D62, 33, 1), (0x1D63, 63, 1), (0x1D64, 35, 1), (0x1D65, 432, 1),
    (0x1D66, 148, 2), (0x1D67, 436, 2), (0x1D68, 158, 2), (0x1D69, 152, 2), (0x1D6A, 440, 2),
    (0x1D78, 442, 2), (0x1D9B, 444, 2), (0x1D9C, 31, 1), (0x1D9D, 446, 2), (0x1D9E, 448, 2),
    (0x1D9F, 413, 2), (0x1DA0, 450, 1), (0x1DA1, 451, 2), (0x1DA2, 453, 2), (0x1DA3, 455, 2),
    (0x1DA4, 457, 2), (0x1DA5, 459, 2), (0x1DA6, 461, 2), (0x1DA7, 463, 3), (0x1DA8, 466, 2),
    (0x1DA9, 468, 2), (0x1DAA, 470, 3), (0x1DAB, 473, 2), (0x1DAC, 475, 2), (0x1DAD, 477, 2),
    (0x1DAE, 479, 2), (0x1DAF, 481, 2), (0x1DB0, 483, 2), (0x1DB1, 485, 2), (0x1DB2, 487, 2),
    (0x1DB3, 489, 2), (0x1DB4, 491, 2), (0x1DB5, 493, 2), (0x1DB6, 495, 2), (0x1DB7, 497, 2),
    (0x1DB8, 499, 3), (0x1DB9, 502, 2), (0x1DBA, 504, 2), (0x1DBB, 71, 1), (0x1DBC, 506, 2),
    (0x1DBD, 508, 2), (0x1DBE, 96, 2), (0x1DBF, 150, 2), (0x1E00, 23, 1), (0x1E01, 1, 1),
    (0x1E02, 394, 1), (0x1E03, 408, 1), (0x1E04, 394, 1), (0x1E05, 408, 1), (0x1E06, 394, 1),
    (0x1E07, 408, 1), (0x1E08, 24, 1), (0x1E09, 31, 1), (0x1E0A, 37, 1), (0x1E0B, 38, 1),
    (0x1E0C, 37, 1), (0x1E0D, 38, 1), (0x1E0E, 37, 1), (0x1E0F, 38, 1), (0x1E10, 37, 1),
    (0x1E11, 38, 1), (0x1E12, 37, 1), (0x1E13, 38, 1), (0x1E14, 25, 1), (0x1E15, 32, 1),
    (0x1E16, 25, 1), (0x1E17, 32, 1), (0x1E18, 25, 1), (0x1E19, 32, 1), (0x1E1A, 25, 1),
    (0x1E1B, 32, 1), (0x1E1C, 25, 1), (0x1E1D, 32, 1), (0x1E1E, 510, 1), (0x1E1F, 450, 1),
    (0x1E20, 39, 1), (0x1E21, 40, 1), (0x1E22, 41, 1), (0x1E23, 42, 1), (0x1E24, 41, 1),
    (0x1E25, 42, 1), (0x1E26, 41, 1), (0x1E27, 42, 1), (0x1E28, 41, 1), (0x1E29, 42, 1),
    (0x1E2A, 41, 1), (0x1E2B, 42, 1), (0x1E2C, 26, 1), (0x1E2D, 33, 1), (0x1E2E, 26, 1),
    (0x1E2F, 33, 1), (0x1E30, 49, 1), (0x1E31, 50, 1), (0x1E32, 49, 1), (0x1E33, 50, 1),
    (0x1E34, 49, 1), (0x1E35, 50, 1), (0x1E36, 51, 1), (0x1E37, 52, 1), (0x1E38, 51, 1),
    (0x1E39, 52, 1), (0x1E3A, 51, 1), (0x1E3B, 52, 1), (0x1E3C, 51, 1), (0x1E3D, 52, 1),
    (0x1E3E, 397, 1), (0x1E3F, 415, 1), (0x1E40, 397, 1), (0x1E41, 415, 1), (0x1E42, 397, 1),
    (0x1E43, 415, 1), (0x1E44, 27, 1), (0x1E45, 34, 1), (0x1E46, 27, 1), (0x1E47, 34, 1),
    (0x1E48, 27, 1), (0x1E49, 34, 1), (0x1E4A, 27, 1), (0x1E4B, 34, 1), (0x1E4C, 28, 1),
    (0x1E4D, 7, 1), (0x1E4E, 28, 1), (0x1E4F, 7, 1), (0x1E50, 28, 1), (0x1E51, 7, 1),
    (0x1E52, 28, 1), (0x1E53, 7, 1), (0x1E54, 400, 1), (0x1E55, 426, 1), (0x1E56, 400, 1),
    (0x1E57, 426, 1), (0x1E58, 62, 1), (0x1E59, 63, 1), (0x1E5A, 62, 1), (0x1E5B, 63, 1),
    (0x1E5C, 62, 1), (0x1E5D, 63, 1), (0x1E5E, 62, 1), (0x1E5F, 63, 1), (0x1E60, 64, 1),
    (0x1E61, 65, 1), (0x1E62, 64, 1), (0x1E63, 65, 1), (0x1E64, 64, 1), (0x1E65, 65, 1),
    (0x1E66, 64, 1), (0x1E67, 65, 1), (0x1E68, 64, 1), (0x1E69, 65, 1), (0x1E6A, 66, 1),
    (0x1E6B, 67, 1), (0x1E6C, 66, 1), (0x1E6D, 67, 1), (0x1E6E, 66, 1), (0x1E6F, 67, 1),
    (0x1E70, 66, 1), (0x1E71, 67, 1), (0x1E72, 29, 1), (0x1E73, 35, 1), (0x1E74, 29, 1),
    (0x1E75, 35, 1), (0x1E76, 29, 1), (0x1E77, 35, 1), (0x1E78, 29, 1), (0x1E79, 35, 1),
    (0x1E7A, 29, 1), (0x1E7B, 35, 1), (0x1E7C, 511, 1), (0x1E7D, 432, 1), (0x1E7E, 511, 1),
    (0x1E7F, 432, 1), (0x1E80, 68, 1), (0x1E81, 69, 1), (0x1E82, 68, 1), (0x1E83, 69, 1),
    (0x1E84, 68, 1), (0x1E85, 69, 1), (0x1E86, 68, 1), (0x1E87, 69, 1), (0x1E88, 68, 1),
    (0x1E89, 69, 1), (0x1E8A, 512, 1), (0x1E8B, 112, 1), (0x1E8C, 512, 1), (0x1E8D, 112, 1),
    (0x1E8E, 30, 1), (0x1E8F, 36, 1), (0x1E90, 70, 1), (0x1E91, 71, 1), (0x1E92, 70, 1),
    (0x1E93, 71, 1), (0x1E94, 70, 1), (0x1E95, 71, 1), (0x1E96, 42, 1), (0x1E97, 67, 1),
    (0x1E98, 69, 1), (0x1E99, 36, 1), (0x1E9A, 513, 3), (0x1E9B, 65, 1), (0x1EA0, 23, 1),
    (0x1EA1, 1, 1), (0x1EA2, 23, 1), (0x1EA3, 1, 1), (0x1EA4, 23, 1), (0x1EA5, 1, 1),
    (0x1EA6, 23, 1), (0x1EA7, 1, 1), (0x1EA8, 23, 1), (0x1EA9, 1, 1), (0x1EAA, 23, 1),
    (0x1EAB, 1, 1), (0x1EAC, 23, 1), (0x1EAD, 1, 1), (0x1EAE, 23, 1), (0x1EAF, 1, 1),
    (0x1EB0, 23, 1), (0x1EB1, 1, 1), (0x1EB2, 23, 1), (0x1EB3, 1, 1), (0x1EB4, 23, 1),
    (0x1EB5, 1, 1), (0x1EB6, 23, 1), (0x1EB7, 1, 1), (0x1EB8, 25, 1), (0x1EB9, 32, 1),
    (0x1EBA, 25, 1), (0x1EBB, 32, 1), (0x1EBC, 25, 1), (0x1EBD, 32, 1), (0x1EBE, 25, 1),
    (0x1EBF, 32, 1), (0x1EC0, 25, 1), (0x1EC1, 32, 1), (0x1EC2, 25, 1), (0x1EC3, 32, 1),
    (0x1EC4, 25, 1), (0x1EC5, 32, 1), (0x1EC6, 25, 1), (0x1EC7, 32, 1), (0x1EC8, 26, 1),
    (0x1EC9, 33, 1), (0x1ECA, 26, 1), (0x1ECB, 33, 1), (0x1ECC, 28, 1), (0x1ECD, 7, 1),
    (0x1ECE, 28, 1), (0x1ECF, 7, 1), (0x1ED0, 28, 1), (0x1ED1, 7, 1), (0x1ED2, 28, 1),
    (0x1ED3, 7, 1), (0x1ED4, 28, 1), (0x1ED5, 7, 1), (0x1ED6, 28, 1), (0x1ED7, 7, 1),
    (0x1ED8, 28, 1), (0x1ED9, 7, 1), (0x1EDA, 28, 1), (0x1EDB, 7, 1), (0x1EDC, 28, 1),
    (0x1EDD, 7, 1), (0x1EDE, 28, 1), (0x1EDF, 7, 1), (0x1EE0, 28, 1), (0x1EE1, 7, 1),
    (0x1EE2, 28, 1), (0x1EE3, 7, 1), (0x1EE4, 29, 1), (0x1EE5, 35, 1), (0x1EE6, 29, 1),
    (0x1EE7, 35, 1), (0x1EE8, 29, 1), (0x1EE9, 35, 1), (0x1EEA, 29, 1), (0x1EEB, 35, 1),
    (0x1EEC, 29, 1), (0x1EED, 35, 1), (0x1EEE, 29, 1), (0x1EEF, 35, 1), (0x1EF0, 29, 1),
    (0x1EF1, 35, 1), (0x1EF2, 30, 1), (0x1EF3, 36, 1), (0x1EF4, 30, 1), (0x1EF5, 36, 1),
    (0x1EF6, 30, 1), (0x1EF7, 36, 1), (0x1EF8, 30, 1), (0x1EF9, 36, 1), (0x1F00, 136, 2),
    (0x1F01, 136, 2), (0x1F02, 136, 2), (0x1F03, 136, 2), (0x1F04, 136, 2), (0x1F05, 136, 2),
    (0x1F06, 136, 2), (0x1F07, 136, 2), (0x1F08, 118, 2), (0x1F09, 118, 2), (0x1F0A, 118, 2),
    (0x1F0B, 118, 2), (0x1F0C, 118, 2), (0x1F0D, 118, 2), (0x1F0E, 118, 2), (0x1F0F, 118, 2),
    (0x1F10, 138, 2), (0x1F11, 138, 2), (0x1F12, 138, 2), (0x1F13, 138, 2), (0x1F14, 138, 2),
    (0x1F15, 138, 2), (0x1F18, 122, 2), (0x1F19, 122, 2), (0x1F1A, 122, 2), (0x1F1B, 122, 2),
    (0x1F1C, 122, 2), (0x1F1D, 122, 2), (0x1F20, 140, 2), (0x1F21, 140, 2), (0x1F22, 140, 2),
    (0x1F23, 140, 2), (0x1F24, 140, 2), (0x1F25, 140, 2), (0x1F26, 140, 2), (0x1F27, 140, 2),
    (0x1F28, 124, 2), (0x1F29, 124, 2), (0x1F2A, 124, 2), (0x1F2B, 124, 2), (0x1F2C, 124, 2),
    (0x1F2D, 124, 2), (0x1F2E, 124, 2), (0x1F2F, 124, 2), (0x1F30, 134, 2), (0x1F31, 134, 2),
    (0x1F32, 134, 2), (0x1F33, 134, 2), (0x1F34, 134, 2), (0x1F35, 134, 2), (0x1F36, 134, 2),
    (0x1F37, 134, 2), (0x1F38, 126, 2), (0x1F39, 126, 2), (0x1F3A, 126, 2), (0x1F3B, 126, 2),
    (0x1F3C, 126, 2), (0x1F3D, 126, 2), (0x1F3E, 126, 2), (0x1F3F, 126, 2), (0x1F40, 144, 2),
    (0x1F41, 144, 2), (0x1F42, 144, 2), (0x1F43, 144, 2), (0x1F44, 144, 2), (0x1F45, 144, 2),
    (0x1F48, 128, 2), (0x1F49, 128, 2), (0x1F4A, 128, 2), (0x1F4B, 128, 2), (0x1F4C, 128, 2),
    (0x1F4D, 128, 2), (0x1F50, 142, 2), (0x1F51, 142, 2), (0x1F52, 142, 2), (0x1F53, 142, 2),
    (0x1F54, 142, 2), (0x1F55, 142, 2), (0x1F56, 142, 2), (0x1F57, 142, 2), (0x1F59, 130, 2),
    (0x1F5B, 130, 2), (0x1F5D, 130, 2), (0x1F5F, 130, 2), (0x1F60, 146, 2), (0x1F61, 146, 2),
    (0x1F62, 146, 2), (0x1F63, 146, 2), (0x1F64, 146, 2), (0x1F65, 146, 2), (0x1F66, 146, 2),
    (0x1F67, 146, 2), (0x1F68, 132, 2), (0x1F69, 132, 2), (0x1F6A, 132, 2), (0x1F6B, 132, 2),
    (0x1F6C, 132, 2), (0x1F6D, 132, 2), (0x1F6E, 132, 2), (0x1F6F, 132, 2), (0x1F70, 136, 2),
    (0x1F71, 136, 2), (0x1F72, 138, 2), (0x1F73, 138, 2), (0x1F74, 140, 2), (0x1F75, 140, 2),
    (0x1F76, 134, 2), (0x1F77, 134, 2), (0x1F78, 144, 2), (0x1F79, 144, 2), (0x1F7A, 142, 2),
    (0x1F7B, 142, 2), (0x1F7C, 146, 2), (0x1F7D, 146, 2), (0x1F80, 136, 2), (0x1F81, 136, 2),
    (0x1F82, 136, 2), (0x1F83, 136, 2), (0x1F84, 136, 2), (0x1F85, 136, 2), (0x1F86, 136, 2),
    (0x1F87, 136, 2), (0x1F88, 118, 2), (0x1F89, 118, 2), (0x1F8A, 118, 2), (0x1F8B, 118, 2),
    (0x1F8C, 118, 2), (0x1F8D, 118, 2), (0x1F8E, 118, 2), (0x1F8F, 118, 2), (0x1F90, 140, 2),
    (0x1F91, 140, 2), (0x1F92, 140, 2), (0x1F93, 140, 2), (0x1F94, 140, 2), (0x1F95, 140, 2),
    (0x1F96, 140, 2), (0x1F97, 140, 2), (0x1F98, 124, 2), (0x1F99, 124, 2), (0x1F9A, 124, 2),
    (0x1F9B, 124, 2), (0x1F9C, 124, 2), (0x1F9D, 124, 2), (0x1F9E, 124, 2), (0x1F9F, 124, 2),
    (0x1FA0, 146, 2), (0x1FA1, 146, 2), (0x1FA2, 146, 2), (0x1FA3, 146, 2), (0x1FA4, 146, 2),
    (0x1FA5, 146, 2), (0x1FA6, 146, 2), (0x1FA7, 146, 2), (0x1FA8, 132, 2), (0x1FA9, 132, 2),
    (0x1FAA, 132, 2), (0x1FAB, 132, 2), (0x1FAC, 132, 2), (0x1FAD, 132, 2), (0x1FAE, 132, 2),
    (0x1FAF, 132, 2), (0x1FB0, 136, 2), (0x1FB1, 136, 2), (0x1FB2, 136, 2), (0x1FB3, 136, 2),
    (0x1FB4, 136, 2), (0x1FB6, 136, 2), (0x1FB7, 136, 2), (0x1FB8, 118, 2), (0x1FB9, 118, 2),
    (0x1FBA, 118, 2), (0x1FBB, 118, 2), (0x1FBC, 118, 2), (0x1FBD, 0, 1), (0x1FBE, 134, 2),
    (0x1FBF, 0, 1), (0x1FC0, 0, 1), (0x1FC1, 0, 1), (0x1FC2, 140, 2), (0x1FC3, 140, 2),
    (0x1FC4, 140, 2), (0x1FC6, 140, 2), (0x1FC7, 140, 2), (0x1FC8, 122, 2), (0x1FC9, 122, 2),
    (0x1FCA, 124, 2), (0x1FCB, 124, 2), (0x1FCC, 124, 2), (0x1FCD, 0, 1), (0x1FCE, 0, 1),
    (0x1FCF, 0, 1), (0x1FD0, 134, 2), (0x1FD1, 134, 2), (0x1FD2, 134, 2), (0x1FD3, 134, 2),
    (0x1FD6, 134, 2), (0x1FD7, 134, 2), (0x1FD8, 126, 2), (0x1FD9, 126, 2), (0x1FDA, 126, 2),
    (0x1FDB, 126, 2), (0x1FDD, 0, 1), (0x1FDE, 0, 1), (0x1FDF, 0, 1), (0x1FE0, 142, 2),
    (0x1FE1, 142, 2), (0x1FE2, 142, 2), (0x1FE3, 142, 2), (0x1FE4, 158, 2), (0x1FE5, 158, 2),
    (0x1FE6, 142, 2), (0x1FE7, 142, 2), (0x1FE8, 130, 2), (0x1FE9, 130, 2), (0x1FEA, 130, 2),
    (0x1FEB, 130, 2), (0x1FEC, 516, 2), (0x1FED, 0, 1), (0x1FEE, 0, 1), (0x1FEF, 518, 1),
    (0x1FF2, 146, 2), (0x1FF3, 146, 2), (0x1FF4, 146, 2), (0x1FF6, 146, 2), (0x1FF7, 146, 2),
    (0x1FF8, 128, 2), (0x1FF9, 128, 2), (0x1FFA, 132, 2), (0x1FFB, 132, 2), (0x1FFC, 132, 2),
    (0x1FFD, 0, 1), (0x1FFE, 0, 1), (0x2000, 0, 1), (0x2001, 0, 1), (0x2002, 0, 1),
    (0x2003, 0, 1), (0x2004, 0, 1), (0x2005, 0, 1), (0x2006, 0, 1), (0x2007, 0, 1),
    (0x2008, 0, 1), (0x2009, 0, 1), (0x200A, 0, 1), (0x2011, 519, 3), (0x2017, 0, 1),
    (0x2024, 522, 1), (0x2025, 523, 2), (0x2026, 525, 3), (0x202F, 0, 1), (0x2033, 528, 6),
    (0x2034, 534, 9), (0x2036, 543, 6), (0x2037, 549, 9), (0x203C, 558, 2), (0x203E, 0, 1),
    (0x2047, 560, 2), (0x2048, 562, 2), (0x2049, 564, 2), (0x2057, 566, 12), (0x205F, 0, 1),
    (0x2070, 578, 1), (0x2071, 33, 1), (0x2074, 579, 1), (0x2075, 580, 1), (0x2076, 581, 1),
    (0x2077, 582, 1), (0x2078, 583, 1), (0x2079, 584, 1), (0x207A, 585, 1), (0x207B, 586, 3),
    (0x207C, 589, 1), (0x207D, 590, 1), (0x207E, 591, 1), (0x207F, 34, 1), (0x2080, 578, 1),
    (0x2081, 6, 1), (0x2082, 2, 1), (0x2083, 3, 1), (0x2084, 579, 1), (0x2085, 580, 1),
    (0x2086, 581, 1), (0x2087, 582, 1), (0x2088, 583, 1), (0x2089, 584, 1), (0x208A, 585, 1),
    (0x208B, 586, 3), (0x208C, 589, 1), (0x208D, 590, 1), (0x208E, 591, 1), (0x2090, 1, 1),
    (0x2091, 32, 1), (0x2092, 7, 1), (0x2093, 112, 1), (0x2094, 409, 2), (0x2095, 42, 1),
    (0x2096, 50, 1), (0x2097, 52, 1), (0x2098, 415, 1), (0x2099, 34, 1), (0x209A, 426, 1),
    (0x209B, 65, 1), (0x209C, 67, 1), (0x20A8, 592, 2), (0x2100, 594, 3), (0x2101, 597, 3),
    (0x2102, 24, 1), (0x2103, 600, 3), (0x2105, 603, 3), (0x2106, 606, 3), (0x2107, 609, 2),
    (0x2109, 611, 3), (0x210A, 40, 1), (0x210B, 41, 1), (0x210C, 41, 1), (0x210D, 41, 1),
    (0x210E, 42, 1), (0x210F, 614, 2), (0x2110, 26, 1), (0x2111, 26, 1), (0x2112, 51, 1),
    (0x2113, 52, 1), (0x2115, 27, 1), (0x2116, 616, 2), (0x2119, 400, 1), (0x211A, 618, 1),
    (0x211B, 62, 1), (0x211C, 62, 1), (0x211D, 62, 1), (0x2120, 619, 2), (0x2121, 621, 3),
    (0x2122, 624, 2), (0x2124, 70, 1), (0x2126, 132, 2), (0x2128, 70, 1), (0x212A, 49, 1),
    (0x212B, 23, 1), (0x212C, 394, 1), (0x212D, 24, 1), (0x212F, 32, 1), (0x2130, 25, 1),
    (0x2131, 510, 1), (0x2133, 397, 1), (0x2134, 7, 1), (0x2135, 626, 2), (0x2136, 628, 2),
    (0x2137, 630, 2), (0x2138, 632, 2), (0x2139, 33, 1), (0x213B, 634, 3), (0x213C, 154, 2),
    (0x213D, 436, 2), (0x213E, 637, 2), (0x213F, 639, 2), (0x2140, 641, 3), (0x2145, 37, 1),
    (0x2146, 38, 1), (0x2147, 32, 1), (0x2148, 33, 1), (0x2149, 48, 1), (0x2150, 644, 5),
    (0x2151, 649, 5), (0x2152, 654, 6), (0x2153, 660, 5), (0x2154, 665, 5), (0x2155, 670, 5),
    (0x2156, 675, 5), (0x2157, 680, 5), (0x2158, 685, 5), (0x2159, 690, 5), (0x215A, 695, 5),
    (0x215B, 700, 5), (0x215C, 705, 5), (0x215D, 710, 5), (0x215E, 715, 5), (0x215F, 720, 4),
    (0x2160, 26, 1), (0x2161, 724, 2), (0x2162, 726, 3), (0x2163, 729, 2), (0x2164, 511, 1),
    (0x2165, 731, 2), (0x2166, 733, 3), (0x2167, 736, 4), (0x2168, 740, 2), (0x2169, 512, 1),
    (0x216A, 742, 2), (0x216B, 744, 3), (0x216C, 51, 1), (0x216D, 24, 1), (0x216E, 37, 1),
    (0x216F, 397, 1), (0x2170, 33, 1), (0x2171, 747, 2), (0x2172, 749, 3), (0x2173, 752, 2),
    (0x2174, 432, 1), (0x2175, 754, 2), (0x2176, 756, 3), (0x2177, 759, 4), (0x2178, 763, 2),
    (0x2179, 112, 1), (0x217A, 765, 2), (0x217B, 767, 3), (0x217C, 52, 1), (0x217D, 31, 1),
    (0x217E, 38, 1), (0x217F, 415, 1), (0x2189, 770, 5), (0x219A, 775, 3), (0x219B, 778, 3),
    (0x21AE, 781, 3), (0x21CD, 784, 3), (0x21CE, 787, 3), (0x21CF, 790, 3), (0x2204, 793, 3),
    (0x2209, 796, 3), (0x220C, 799, 3), (0x2224, 802, 3), (0x2226, 805, 3), (0x222C, 808, 6),
    (0x222D, 814, 9), (0x222F, 823, 6), (0x2230, 829, 9), (0x2241, 838, 3), (0x2244, 841, 3),
    (0x2247, 844, 3), (0x2249, 847, 3), (0x2260, 589, 1), (0x2262, 850, 3), (0x226D, 853, 3),
    (0x226E, 856, 1), (0x226F, 857, 1), (0x2270, 858, 3), (0x2271, 861, 3), (0x2274, 864, 3),
    (0x2275, 867, 3), (0x2278, 870, 3), (0x2279, 873, 3), (0x2280, 876, 3), (0x2281, 879, 3),
    (0x2284, 882, 3), (0x2285, 885, 3), (0x2288, 888, 3), (0x2289, 891, 3), (0x22AC, 894, 3),
    (0x22AD, 897, 3), (0x22AE, 900, 3), (0x22AF, 903, 3), (0x22E0, 906, 3), (0x22E1, 909, 3),
    (0x22E2, 912, 3), (0x22E3, 915, 3), (0x22EA, 918, 3), (0x22EB, 921, 3), (0x22EC, 924, 3),
    (0x22ED, 927, 3), (0x2329, 930, 3), (0x232A, 933, 3), (0x2460, 6, 1), (0x2461, 2, 1),
    (0x2462, 3, 1), (0x2463, 579, 1), (0x2464, 580, 1), (0x2465, 581, 1), (0x2466, 582, 1),
    (0x2467, 583, 1), (0x2468, 584, 1), (0x2469, 936, 2), (0x246A, 938, 2), (0x246B, 940, 2),
    (0x246C, 942, 2), (0x246D, 944, 2), (0x246E, 946, 2), (0x246F, 948, 2), (0x2470, 950, 2),
    (0x2471, 952, 2), (0x2472, 954, 2), (0x2473, 956, 2), (0x2474, 958, 3), (0x2475, 961, 3),
    (0x2476, 964, 3), (0x2477, 967, 3), (0x2478, 970, 3), (0x2479, 973, 3), (0x247A, 976, 3),
    (0x247B, 979, 3), (0x247C, 982, 3), (0x247D, 985, 4), (0x247E, 989, 4), (0x247F, 993, 4),
    (0x2480, 997, 4), (0x2481, 1001, 4), (0x2482, 1005, 4), (0x2483, 1009, 4), (0x2484, 1013, 4),
    (0x2485, 1017, 4), (0x2486, 1021, 4), (0x2487, 1025, 4), (0x2488, 1029, 2), (0x2489, 1031, 2),
    (0x248A, 1033, 2), (0x248B, 1035, 2), (0x248C, 1037, 2), (0x248D, 1039, 2), (0x248E, 1041, 2),
    (0x248F, 1043, 2), (0x2490, 1045, 2), (0x2491, 1047, 3), (0x2492, 1050, 3), (0x2493, 1053, 3),
    (0x2494, 1056, 3), (0x2495, 1059, 3), (0x2496, 1062, 3), (0x2497, 1065, 3), (0x2498, 1068, 3),
    (0x2499, 1071, 3), (0x249A, 1074, 3), (0x249B, 1077, 3), (0x249C, 1080, 3), (0x249D, 1083, 3),
    (0x249E, 1086, 3), (0x249F, 1089, 3), (0x24A0, 1092, 3), (0x24A1, 1095, 3), (0x24A2, 1098, 3),
    (0x24A3, 1101, 3), (0x24A4, 1104, 3), (0x24A5, 1107, 3), (0x24A6, 1110, 3), (0x24A7, 1113, 3),
    (0x24A8, 1116, 3), (0x24A9, 1119, 3), (0x24AA, 1122, 3), (0x24AB, 1125, 3), (0x24AC, 1128, 3),
    (0x24AD, 1131, 3), (0x24AE, 1134, 3), (0x24AF, 1137, 3), (0x24B0, 1140, 3), (0x24B1, 1143, 3),
    (0x24B2, 1146, 3), (0x24B3, 1149, 3), (0x24B4, 1152, 3), (0x24B5, 1155, 3), (0x24B6, 23, 1),
    (0x24B7, 394, 1), (0x24B8, 24, 1), (0x24B9, 37, 1), (0x24BA, 25, 1), (0x24BB, 510, 1),
    (0x24BC, 39, 1), (0x24BD, 41, 1), (0x24BE, 26, 1), (0x24BF, 47, 1), (0x24C0, 49, 1),
    (0x24C1, 51, 1), (0x24C2, 397, 1), (0x24C3, 27, 1), (0x24C4, 28, 1), (0x24C5, 400, 1),
    (0x24C6, 618, 1), (0x24C7, 62, 1), (0x24C8, 64, 1), (0x24C9, 66, 1), (0x24CA, 29, 1),
    (0x24CB, 511, 1), (0x24CC, 68, 1), (0x24CD, 512, 1), (0x24CE, 30, 1), (0x24CF, 70, 1),
    (0x24D0, 1, 1), (0x24D1, 408, 1), (0x24D2, 31, 1), (0x24D3, 38, 1), (0x24D4, 32, 1),
    (0x24D5, 450, 1), (0x24D6, 40, 1), (0x24D7, 42, 1), (0x24D8, 33, 1), (0x24D9, 48, 1),
    (0x24DA, 50, 1), (0x24DB, 52, 1), (0x24DC, 415, 1), (0x24DD, 34, 1), (0x24DE, 7, 1),
    (0x24DF, 426, 1), (0x24E0, 1158, 1), (0x24E1, 63, 1), (0x24E2, 65, 1), (0x24E3, 67, 1),
    (0x24E4, 35, 1), (0x24E5, 432, 1), (0x24E6, 69, 1), (0x24E7, 112, 1), (0x24E8, 36, 1),
    (0x24E9, 71, 1), (0x24EA, 578, 1), (0x2A0C, 1159, 12), (0x2A74, 1171, 3), (0x2A75, 1174, 2),
    (0x2A76, 1176, 3), (0x2ADC, 1179, 3), (0x2C7C, 48, 1), (0x2C7D, 511, 1), (0x2D6F, 1182, 3),
    (0x2E9F, 1185, 3), (0x2EF3, 1188, 3), (0x2F00, 1191, 3), (0x2F01, 1194, 3), (0x2F02, 1197, 3),
    (0x2F03, 1200, 3), (0x2F04, 1203, 3), (0x2F05, 1206, 3), (0x2F06, 1209, 3), (0x2F07, 1212, 3),
    (0x2F08, 1215, 3), (0x2F09, 1218, 3), (0x2F0A, 1221, 3), (0x2F0B, 1224, 3), (0x2F0C, 1227, 3),
    (0x2F0D, 1230, 3), (0x2F0E, 1233, 3), (0x2F0F, 1236, 3), (0x2F10, 1239, 3), (0x2F11, 1242, 3),
    (0x2F12, 1245, 3), (0x2F13, 1248, 3), (0x2F14, 1251, 3), (0x2F15, 1254, 3), (0x2F16, 1257, 3),
    (0x2F17, 1260, 3), (0x2F18, 1263, 3), (0x2F19, 1266, 3), (0x2F1A, 1269, 3), (0x2F1B, 1272, 3),
    (0x2F1C, 1275, 3), (0x2F1D, 1278, 3), (0x2F1E, 1281, 3), (0x2F1F, 1284, 3), (0x2F20, 1287, 3),
    (0x2F21, 1290, 3), (0x2F22, 1293, 3), (0x2F23, 1296, 3), (0x2F24, 1299, 3), (0x2F25, 1302, 3),
    (0x2F26, 1305, 3), (0x2F27, 1308, 3), (0x2F28, 1311, 3), (0x2F29, 1314, 3), (0x2F2A, 1317, 3),
    (0x2F2B, 1320, 3), (0x2F2C, 1323, 3), (0x2F2D, 1326, 3), (0x2F2E, 1329, 3), (0x2F2F, 1332, 3),
    (0x2F30, 1335, 3), (0x2F31, 1338, 3), (0x2F32, 1341, 3), (0x2F33, 1344, 3), (0x2F34, 1347, 3),
    (0x2F35, 1350, 3), (0x2F36, 1353, 3), (0x2F37, 1356, 3), (0x2F38, 1359, 3), (0x2F39, 1362, 3),
    (0x2F3A, 1365, 3), (0x2F3B, 1368, 3), (0x2F3C, 1371, 3), (0x2F3D, 1374, 3), (0x2F3E, 1377, 3),
    (0x2F3F, 1380, 3), (0x2F40, 1383, 3), (0x2F41, 1386, 3), (0x2F42, 1389, 3), (0x2F43, 1392, 3),
    (0x2F44, 1395, 3), (0x2F45, 1398, 3), (0x2F46, 1401, 3), (0x2F47, 1404, 3), (0x2F48, 1407, 3),
    (0x2F49, 1410, 3), (0x2F4A, 1413, 3), (0x2F4B, 1416, 3), (0x2F4C, 1419, 3), (0x2F4D, 1422, 3),
    (0x2F4E, 1425, 3), (0x2F4F, 1428, 3), (0x2F50, 1431, 3), (0x2F51, 1434, 3), (0x2F52, 1437, 3),
    (0x2F53, 1440, 3), (0x2F54, 1443, 3), (0x2F55, 1446, 3), (0x2F56, 1449, 3), (0x2F57, 1452, 3),
    (0x2F58, 1455, 3), (0x2F59, 1458, 3), (0x2F5A, 1461, 3), (0x2F5B, 1464, 3), (0x2F5C, 1467, 3),
    (0x2F5D, 1470, 3), (0x2F5E, 1473, 3), (0x2F5F, 1476, 3), (0x2F60, 1479, 3), (0x2F61, 1482, 3),
    (0x2F62, 1485, 3), (0x2F63, 1488, 3), (0x2F64, 1491, 3), (0x2F65, 1494, 3), (0x2F66, 1497, 3),
    (0x2F67, 1500, 3), (0x2F68, 1503, 3), (0x2F69, 1506, 3), (0x2F6A, 1509, 3), (0x2F6B, 1512, 3),
    (0x2F6C, 1515, 3), (0x2F6D, 1518, 3), (0x2F6E, 1521, 3), (0x2F6F, 1524, 3), (0x2F70, 1527, 3),
    (0x2F71, 1530, 3), (0x2F72, 1533, 3), (0x2F73, 1536, 3), (0x2F74, 1539, 3), (0x2F75, 1542, 3),
    (0x2F76, 1545, 3), (0x2F77, 1548, 3), (0x2F78, 1551, 3), (0x2F79, 1554, 3), (0x2F7A, 1557, 3),
    (0x2F7B, 1560, 3), (0x2F7C, 1563, 3), (0x2F7D, 1566, 3), (0x2F7E, 1569, 3), (0x2F7F, 1572, 3),
    (0x2F80, 1575, 3), (0x2F81, 1578, 3), (0x2F82, 1581, 3), (0x2F83, 1584, 3), (0x2F84, 1587, 3),
    (0x2F85, 1590, 3), (0x2F86, 1593, 3), (0x2F87, 1596, 3), (0x2F88, 1599, 3), (0x2F89, 1602, 3),
    (0x2F8A, 1605, 3), (0x2F8B, 1608, 3), (0x2F8C, 1611, 3), (0x2F8D, 1614, 3), (0x2F8E, 1617, 3),
    (0x2F8F, 1620, 3), (0x2F90, 1623, 3), (0x2F91, 1626, 3), (0x2F92, 1629, 3), (0x2F93, 1632, 3),
    (0x2F94, 1635, 3), (0x2F95, 1638, 3), (0x2F96, 1641, 3), (0x2F97, 1644, 3), (0x2F98, 1647, 3),
    (0x2F99, 1650, 3), (0x2F9A, 1653, 3), (0x2F9B, 1656, 3), (0x2F9C, 1659, 3), (0x2F9D, 1662, 3),
    (0x2F9E, 1665, 3), (0x2F9F, 1668, 3), (0x2FA0, 1671, 3), (0x2FA1, 1674, 3), (0x2FA2, 1677, 3),
    (0x2FA3, 1680, 3), (0x2FA4, 1683, 3), (0x2FA5, 1686, 3), (0x2FA6, 1689, 3), (0x2FA7, 1692, 3),
    (0x2FA8, 1695, 3), (0x2FA9, 1698, 3), (0x2FAA, 1701, 3), (0x2FAB, 1704, 3), (0x2FAC, 1707, 3),
    (0x2FAD, 1710, 3), (0x2FAE, 1713, 3), (0x2FAF, 1716, 3), (0x2FB0, 1719, 3), (0x2FB1, 1722, 3),
    (0x2FB2, 1725, 3), (0x2FB3, 1728, 3), (0x2FB4, 1731, 3), (0x2FB5, 1734, 3), (0x2FB6, 1737, 3),
    (0x2FB7, 1740, 3), (0x2FB8, 1743, 3), (0x2FB9, 1746, 3), (0x2FBA, 1749, 3), (0x2FBB, 1752, 3),
    (0x2FBC, 1755, 3), (0x2FBD, 1758, 3), (0x2FBE, 1761, 3), (0x2FBF, 1764, 3), (0x2FC0, 1767, 3),
    (0x2FC1, 1770, 3), (0x2FC2, 1773, 3), (0x2FC3, 1776, 3), (0x2FC4, 1779, 3), (0x2FC5, 1782, 3),
    (0x2FC6, 1785, 3), (0x2FC7, 1788, 3), (0x2FC8, 1791, 3), (0x2FC9, 1794, 3), (0x2FCA, 1797, 3),
    (0x2FCB, 1800, 3), (0x2FCC, 1803, 3), (0x2FCD, 1806, 3), (0x2FCE, 1809, 3), (0x2FCF, 1812, 3),
    (0x2FD0, 1815, 3), (0x2FD1, 1818, 3), (0x2FD2, 1821, 3), (0x2FD3, 1824, 3), (0x2FD4, 1827, 3),
    (0x2FD5, 1830, 3), (0x3000, 0, 1), (0x3036, 1833, 3), (0x3038, 1260, 3), (0x3039, 1836, 3),
    (0x303A, 1839, 3), (0x304C, 1842, 3), (0x304E, 1845, 3), (0x3050, 1848, 3), (0x3052, 1851, 3),
    (0x3054, 1854, 3), (0x3056, 1857, 3), (0x3058, 1860, 3), (0x305A, 1863, 3), (0x305C, 1866, 3),
    (0x305E, 1869, 3), (0x3060, 1872, 3), (0x3062, 1875, 3), (0x3065, 1878, 3), (0x3067, 1881, 3),
    (0x3069, 1884, 3), (0x3070, 1887, 3), (0x3071, 1887, 3), (0x3073, 1890, 3), (0x3074, 1890, 3),
    (0x3076, 1893, 3), (0x3077, 1893, 3), (0x3079, 1896, 3), (0x307A, 1896, 3), (0x307C, 1899, 3),
    (0x307D, 1899, 3), (0x3094, 1902, 3), (0x309B, 0, 1), (0x309C, 0, 1), (0x309E, 1905, 3),
    (0x309F, 1908, 6), (0x30AC, 1914, 3), (0x30AE, 1917, 3), (0x30B0, 1920, 3), (0x30B2, 1923, 3),
    (0x30B4, 1926, 3), (0x30B6, 1929, 3), (0x30B8, 1932, 3), (0x30BA, 1935, 3), (0x30BC, 1938, 3),
    (0x30BE, 1941, 3), (0x30C0, 1944, 3), (0x30C2, 1947, 3), (0x30C5, 1950, 3), (0x30C7, 1953, 3),
    (0x30C9, 1956, 3), (0x30D0, 1959, 3), (0x30D1, 1959, 3), (0x30D3, 1962, 3), (0x30D4, 1962, 3),
    (0x30D6, 1965, 3), (0x30D7, 1965, 3), (0x30D9, 1968, 3), (0x30DA, 1968, 3), (0x30DC, 1971, 3),
    (0x30DD, 1971, 3), (0x30F4, 1974, 3), (0x30F7, 1977, 3), (0x30F8, 1980, 3), (0x30F9, 1983, 3),
    (0x30FA, 1986, 3), (0x30FE, 1989, 3), (0x30FF, 1992, 6), (0x3131, 1998, 3), (0x3132, 2001, 3),
    (0x3133, 2004, 3), (0x3134, 2007, 3), (0x3135, 2010, 3), (0x3136, 2013, 3), (0x3137, 2016, 3),
    (0x3138, 2019, 3), (0x3139, 2022, 3), (0x313A, 2025, 3), (0x313B, 2028, 3), (0x313C, 2031, 3),
    (0x313D, 2034, 3), (0x313E, 2037, 3), (0x313F, 2040, 3), (0x3140, 2043, 3), (0x3141, 2046, 3),
    (0x3142, 2049, 3), (0x3143, 2052, 3), (0x3144, 2055, 3), (0x3145, 2058, 3), (0x3146, 2061, 3),
    (0x3147, 2064, 3), (0x3148, 2067, 3), (0x3149, 2070, 3), (0x314A, 2073, 3), (0x314B, 2076, 3),
    (0x314C, 2079, 3), (0x314D, 2082, 3), (0x314E, 2085, 3), (0x314F, 2088, 3), (0x3150, 2091, 3),
    (0x3151, 2094, 3), (0x3152, 2097, 3), (0x3153, 2100, 3), (0x3154, 2103, 3), (0x3155, 2106, 3),
    (0x3156, 2109, 3), (0x3157, 2112, 3), (0x3158, 2115, 3), (0x3159, 2118, 3), (0x315A, 2121, 3),
    (0x315B, 2124, 3), (0x315C, 2127, 3), (0x315D, 2130, 3), (0x315E, 2133, 3), (0x315F, 2136, 3),
    (0x3160, 2139, 3), (0x3161, 2142, 3), (0x3162, 2145, 3), (0x3163, 2148, 3), (0x3164, 2151, 3),
    (0x3165, 2154, 3), (0x3166, 2157, 3), (0x3167, 2160, 3), (0x3168, 2163, 3), (0x3169, 2166, 3),
    (0x316A, 2169, 3), (0x316B, 2172, 3), (0x316C, 2175, 3), (0x316D, 2178, 3), (0x316E, 2181, 3),
    (0x316F, 2184, 3), (0x3170, 2187, 3), (0x3171, 2190, 3), (0x3172, 2193, 3), (0x3173, 2196, 3),
    (0x3174, 2199, 3), (0x3175, 2202, 3), (0x3176, 2205, 3), (0x3177, 2208, 3), (0x3178, 2211, 3),
    (0x3179, 2214, 3), (0x317A, 2217, 3), (0x317B, 2220, 3), (0x317C, 2223, 3), (0x317D, 2226, 3),
    (0x317E, 2229, 3), (0x317F, 2232, 3), (0x3180, 2235, 3), (0x3181, 2238, 3), (0x3182, 2241, 3),
    (0x3183, 2244, 3), (0x3184, 2247, 3), (0x3185, 2250, 3), (0x3186, 2253, 3), (0x3187, 2256, 3),
    (0x3188, 2259, 3), (0x3189, 2262, 3), (0x318A, 2265, 3), (0x318B, 2268, 3), (0x318C, 2271, 3),
    (0x318D, 2274, 3), (0x318E, 2277, 3), (0x3192, 1191, 3), (0x3193, 1209, 3), (0x3194, 2280, 3),
    (0x3195, 2283, 3), (0x3196, 2286, 3), (0x3197, 2289, 3), (0x3198, 2292, 3), (0x3199, 2295, 3),
    (0x319A, 1203, 3), (0x319B, 2298, 3), (0x319C, 2301, 3), (0x319D, 2304, 3), (0x319E, 2307, 3),
    (0x319F, 1215, 3), (0x3200, 2310, 5), (0x3201, 2315, 5), (0x3202, 2320, 5), (0x3203, 2325, 5),
    (0x3204, 2330, 5), (0x3205, 2335, 5), (0x3206, 2340, 5), (0x3207, 2345, 5), (0x3208, 2350, 5),
    (0x3209, 2355, 5), (0x320A, 2360, 5), (0x320B, 2365, 5), (0x320C, 2370, 5), (0x320D, 2375, 5),
    (0x320E, 2380, 8), (0x320F, 2388, 8), (0x3210, 2396, 8), (0x3211, 2404, 8), (0x3212, 2412, 8),
    (0x3213, 2420, 8), (0x3214, 2428, 8), (0x3215, 2436, 8), (0x3216, 2444, 8), (0x3217, 2452, 8),
    (0x3218, 2460, 8), (0x3219, 2468, 8), (0x321A, 2476, 8), (0x321B, 2484, 8), (0x321C, 2492, 8),
    (0x321D, 2500, 17), (0x321E, 2517, 14), (0x3220, 2531, 5), (0x3221, 2536, 5), (0x3222, 2541, 5),
    (0x3223, 2546, 5), (0x3224, 2551, 5), (0x3225, 2556, 5), (0x3226, 2561, 5), (0x3227, 2566, 5),
    (0x3228, 2571, 5), (0x3229, 2576, 5), (0x322A, 2581, 5), (0x322B, 2586, 5), (0x322C, 2591, 5),
    (0x322D, 2596, 5), (0x322E, 2601, 5), (0x322F, 2606, 5), (0x3230, 2611, 5), (0x3231, 2616, 5),
    (0x3232, 2621, 5), (0x3233, 2626, 5), (0x3234, 2631, 5), (0x3235, 2636, 5), (0x3236, 2641, 5),
    (0x3237, 2646, 5), (0x3238, 2651, 5), (0x3239, 2656, 5), (0x323A, 2661, 5), (0x323B, 2666, 5),
    (0x323C, 2671, 5), (0x323D, 2676, 5), (0x323E, 2681, 5), (0x323F, 2686, 5), (0x3240, 2691, 5),
    (0x3241, 2696, 5), (0x3242, 2701, 5), (0x3243, 2706, 5), (0x3244, 2711, 3), (0x3245, 2714, 3),
    (0x3246, 1389, 3), (0x3247, 2717, 3), (0x3250, 2720, 3), (0x3251, 2723, 2), (0x3252, 2725, 2),
    (0x3253, 2727, 2), (0x3254, 2729, 2), (0x3255, 2731, 2), (0x3256, 2733, 2), (0x3257, 2735, 2),
    (0x3258, 2737, 2), (0x3259, 2739, 2), (0x325A, 2741, 2), (0x325B, 2743, 2), (0x325C, 2745, 2),
    (0x325D, 2747, 2), (0x325E, 2749, 2), (0x325F, 2751, 2), (0x3260, 1998, 3), (0x3261, 2007, 3),
    (0x3262, 2016, 3), (0x3263, 2022, 3), (0x3264, 2046, 3), (0x3265, 2049, 3), (0x3266, 2058, 3),
    (0x3267, 2064, 3), (0x3268, 2067, 3), (0x3269, 2073, 3), (0x326A, 2076, 3), (0x326B, 2079, 3),
    (0x326C, 2082, 3), (0x326D, 2085, 3), (0x326E, 2753, 6), (0x326F, 2759, 6), (0x3270, 2765, 6),
    (0x3271, 2771, 6), (0x3272, 2777, 6), (0x3273, 2783, 6), (0x3274, 2789, 6), (0x3275, 2795, 6),
    (0x3276, 2801, 6), (0x3277, 2807, 6), (0x3278, 2813, 6), (0x3279, 2819, 6), (0x327A, 2825, 6),
    (0x327B, 2831, 6), (0x327C, 2837, 15), (0x327D, 2852, 12), (0x327E, 2864, 6), (0x3280, 1191, 3),
    (0x3281, 1209, 3), (0x3282, 2280, 3), (0x3283, 2283, 3), (0x3284, 2870, 3), (0x3285, 2873, 3),
    (0x3286, 2876, 3), (0x3287, 1224, 3), (0x3288, 2879, 3), (0x3289, 1260, 3), (0x328A, 1410, 3),
    (0x328B, 1446, 3), (0x328C, 1443, 3), (0x328D, 1413, 3), (0x328E, 1689, 3), (0x328F, 1284, 3),
    (0x3290, 1404, 3), (0x3291, 2882, 3), (0x3292, 2885, 3), (0x3293, 2888, 3), (0x3294, 2891, 3),
    (0x3295, 2894, 3), (0x3296, 2897, 3), (0x3297, 2900, 3), (0x3298, 2903, 3), (0x3299, 2906, 3),
    (0x329A, 2909, 3), (0x329B, 1302, 3), (0x329C, 2912, 3), (0x329D, 2915, 3), (0x329E, 2918, 3),
    (0x329F, 2921, 3), (0x32A0, 2924, 3), (0x32A1, 2927, 3), (0x32A2, 2930, 3), (0x32A3, 2933, 3),
    (0x32A4, 2286, 3), (0x32A5, 2289, 3), (0x32A6, 2292, 3), (0x32A7, 2936, 3), (0x32A8, 2939, 3),
    (0x32A9, 2942, 3), (0x32AA, 2945, 3), (0x32AB, 2948, 3), (0x32AC, 2951, 3), (0x32AD, 2954, 3),
    (0x32AE, 2957, 3), (0x32AF, 2960, 3), (0x32B0, 2963, 3), (0x32B1, 2966, 2), (0x32B2, 2968, 2),
    (0x32B3, 2970, 2), (0x32B4, 2972, 2), (0x32B5, 2974, 2), (0x32B6, 2976, 2), (0x32B7, 2978, 2),
    (0x32B8, 2980, 2), (0x32B9, 2982, 2), (0x32BA, 2984, 2), (0x32BB, 2986, 2), (0x32BC, 2988, 2),
    (0x32BD, 2990, 2), (0x32BE, 2992, 2), (0x32BF, 2994, 2), (0x32C0, 2996, 4), (0x32C1, 3000, 4),
    (0x32C2, 3004, 4), (0x32C3, 3008, 4), (0x32C4, 3012, 4), (0x32C5, 3016, 4), (0x32C6, 3020, 4),
    (0x32C7, 3024, 4), (0x32C8, 3028, 4), (0x32C9, 3032, 5), (0x32CA, 3037, 5), (0x32CB, 3042, 5),
    (0x32CC, 3047, 2), (0x32CD, 3049, 3), (0x32CE, 3052, 2), (0x32CF, 3054, 3), (0x32D0, 3057, 3),
    (0x32D1, 3060, 3), (0x32D2, 1974, 3), (0x32D3, 3063, 3), (0x32D4, 3066, 3), (0x32D5, 1914, 3),
    (0x32D6, 1917, 3), (0x32D7, 1920, 3), (0x32D8, 1923, 3), (0x32D9, 1926, 3), (0x32DA, 1929, 3),
    (0x32DB, 1932, 3), (0x32DC, 1935, 3), (0x32DD, 1938, 3), (0x32DE, 1941, 3), (0x32DF, 1944, 3),
    (0x32E0, 1947, 3), (0x32E1, 1950, 3), (0x32E2, 1953, 3), (0x32E3, 1956, 3), (0x32E4, 3069, 3),
    (0x32E5, 3072, 3), (0x32E6, 3075, 3), (0x32E7, 3078, 3), (0x32E8, 3081, 3), (0x32E9, 1959, 3),
    (0x32EA, 1962, 3), (0x32EB, 1965, 3), (0x32EC, 1968, 3), (0x32ED, 1971, 3), (0x32EE, 3084, 3),
    (0x32EF, 3087, 3), (0x32F0, 3090, 3), (0x32F1, 3093, 3), (0x32F2, 3096, 3), (0x32F3, 3099, 3),
    (0x32F4, 3102, 3), (0x32F5, 3105, 3), (0x32F6, 3108, 3), (0x32F7, 3111, 3), (0x32F8, 3114, 3),
    (0x32F9, 3117, 3), (0x32FA, 3120, 3), (0x32FB, 1977, 3), (0x32FC, 1980, 3), (0x32FD, 1983, 3),
    (0x32FE, 1986, 3), (0x32FF, 3123, 6), (0x3300, 3129, 12), (0x3301, 3141, 12), (0x3302, 3153, 12),
    (0x3303, 3165, 9), (0x3304, 3174, 12), (0x3305, 3186, 9), (0x3306, 3195, 9), (0x3307, 3204, 15),
    (0x3308, 3219, 12), (0x3309, 3231, 9), (0x330A, 3240, 9), (0x330B, 3249, 9), (0x330C, 3258, 12),
    (0x330D, 3270, 12), (0x330E, 3282, 9), (0x330F, 3291, 9), (0x3310, 3300, 6), (0x3311, 3306, 9),
    (0x3312, 3315, 12), (0x3313, 3327, 12), (0x3314, 3339, 6), (0x3315, 3345, 15), (0x3316, 3360, 18),
    (0x3317, 3378, 15), (0x3318, 3393, 9), (0x3319, 3402, 15), (0x331A, 3417, 15), (0x331B, 3432, 12),
    (0x331C, 3444, 9), (0x331D, 3453, 9), (0x331E, 3462, 9), (0x331F, 3471, 12), (0x3320, 3483, 15),
    (0x3321, 3498, 12), (0x3322, 3510, 9), (0x3323, 3519, 9), (0x3324, 3528, 9), (0x3325, 3537, 6),
    (0x3326, 3543, 6), (0x3327, 3549, 6), (0x3328, 3555, 6), (0x3329, 3561, 9), (0x332A, 3570, 9),
    (0x332B, 3579, 15), (0x332C, 3594, 9), (0x332D, 3603, 12), (0x332E, 3615, 15), (0x332F, 3630, 9),
    (0x3330, 3639, 6), (0x3331, 3645, 6), (0x3332, 3651, 15), (0x3333, 3666, 12), (0x3334, 3678, 15),
    (0x3335, 3693, 9), (0x3336, 3702, 15), (0x3337, 3717, 6), (0x3338, 3723, 9), (0x3339, 3732, 9),
    (0x333A, 3741, 9), (0x333B, 3750, 9), (0x333C, 3759, 9), (0x333D, 3768, 12), (0x333E, 3780, 9),
    (0x333F, 3789, 6), (0x3340, 3795, 9), (0x3341, 3804, 9), (0x3342, 3813, 9), (0x3343, 3822, 12),
    (0x3344, 3834, 9), (0x3345, 3843, 9), (0x3346, 3852, 9), (0x3347, 3861, 15), (0x3348, 3876, 12),
    (0x3349, 3888, 6), (0x334A, 3894, 15), (0x334B, 3909, 6), (0x334C, 3915, 12), (0x334D, 3927, 12),
    (0x334E, 3939, 9), (0x334F, 3948, 9), (0x3350, 3957, 9), (0x3351, 3966, 12), (0x3352, 3978, 6),
    (0x3353, 3984, 9), (0x3354, 3993, 12), (0x3355, 4005, 6), (0x3356, 4011, 15), (0x3357, 4026, 9),
    (0x3358, 4035, 4), (0x3359, 4039, 4), (0x335A, 4043, 4), (0x335B, 4047, 4), (0x335C, 4051, 4),
    (0x335D, 4055, 4), (0x335E, 4059, 4), (0x335F, 4063, 4), (0x3360, 4067, 4), (0x3361, 4071, 4),
    (0x3362, 4075, 5), (0x3363, 4080, 5), (0x3364, 4085, 5), (0x3365, 4090, 5), (0x3366, 4095, 5),
    (0x3367, 4100, 5), (0x3368, 4105, 5), (0x3369, 4110, 5), (0x336A, 4115, 5), (0x336B, 4120, 5),
    (0x336C, 4125, 5), (0x336D, 4130, 5), (0x336E, 4135, 5), (0x336F, 4140, 5), (0x3370, 4145, 5),
    (0x3371, 4150, 3), (0x3372, 4153, 2), (0x3373, 4155, 2), (0x3374, 4157, 3), (0x3375, 4160, 2),
    (0x3376, 4162, 2), (0x3377, 4164, 2), (0x3378, 4166, 3), (0x3379, 4169, 3), (0x337A, 4172, 2),
    (0x337B, 4174, 6), (0x337C, 4180, 6), (0x337D, 4186, 6), (0x337E, 4192, 6), (0x337F, 4198, 12),
    (0x3380, 4210, 2), (0x3381, 4212, 2), (0x3382, 4214, 3), (0x3383, 4217, 2), (0x3384, 4219, 2),
    (0x3385, 4221, 2), (0x3386, 4223, 2), (0x3387, 4225, 2), (0x3388, 4227, 3), (0x3389, 4230, 4),
    (0x338A, 4234, 2), (0x338B, 4236, 2), (0x338C, 4238, 3), (0x338D, 4241, 3), (0x338E, 4244, 2),
    (0x338F, 4246, 2), (0x3390, 4248, 2), (0x3391, 4250, 3), (0x3392, 4253, 3), (0x3393, 4256, 3),
    (0x3394, 4259, 3), (0x3395, 4262, 3), (0x3396, 4265, 2), (0x3397, 4267, 2), (0x3398, 4269, 2),
    (0x3399, 4271, 2), (0x339A, 4273, 2), (0x339B, 4275, 3), (0x339C, 4278, 2), (0x339D, 4280, 2),
    (0x339E, 4282, 2), (0x339F, 4284, 3), (0x33A0, 4287, 3), (0x33A1, 4290, 2), (0x33A2, 4292, 3),
    (0x33A3, 4295, 3), (0x33A4, 4298, 3), (0x33A5, 4301, 2), (0x33A6, 4303, 3), (0x33A7, 4306, 5),
    (0x33A8, 4311, 6), (0x33A9, 4317, 2), (0x33AA, 4319, 3), (0x33AB, 4322, 3), (0x33AC, 4325, 3),
    (0x33AD, 4328, 3), (0x33AE, 4331, 7), (0x33AF, 4338, 8), (0x33B0, 4346, 2), (0x33B1, 4348, 2),
    (0x33B2, 4350, 3), (0x33B3, 4353, 2), (0x33B4, 4355, 2), (0x33B5, 4357, 2), (0x33B6, 4359, 3),
    (0x33B7, 4362, 2), (0x33B8, 4364, 2), (0x33B9, 4366, 2), (0x33BA, 4368, 2), (0x33BB, 4370, 2),
    (0x33BC, 4372, 3), (0x33BD, 4375, 2), (0x33BE, 4377, 2), (0x33BF, 4379, 2), (0x33C0, 4381, 3),
    (0x33C1, 4384, 3), (0x33C2, 4387, 4), (0x33C3, 4391, 2), (0x33C4, 4393, 2), (0x33C5, 4395, 2),
    (0x33C6, 4397, 6), (0x33C7, 4403, 3), (0x33C8, 4406, 2), (0x33C9, 4408, 2), (0x33CA, 4410, 2),
    (0x33CB, 4412, 2), (0x33CC, 4414, 2), (0x33CD, 4416, 2), (0x33CE, 4418, 2), (0x33CF, 4420, 2),
    (0x33D0, 4422, 2), (0x33D1, 4424, 2), (0x33D2, 4426, 3), (0x33D3, 4429, 2), (0x33D4, 4431, 2),
    (0x33D5, 4433, 3), (0x33D6, 4436, 3), (0x33D7, 4439, 2), (0x33D8, 4441, 4), (0x33D9, 4445, 3),
    (0x33DA, 4448, 2), (0x33DB, 4450, 2), (0x33DC, 4452, 2), (0x33DD, 4454, 2), (0x33DE, 4456, 5),
    (0x33DF, 4461, 5), (0x33E0, 4466, 4), (0x33E1, 4470, 4), (0x33E2, 4474, 4), (0x33E3, 4478, 4),
    (0x33E4, 4482, 4), (0x33E5, 4486, 4), (0x33E6, 4490, 4), (0x33E7, 4494, 4), (0x33E8, 4498, 4),
    (0x33E9, 4502, 5), (0x33EA, 4507, 5), (0x33EB, 4512, 5), (0x33EC, 4517, 5), (0x33ED, 4522, 5),
    (0x33EE, 4527, 5), (0x33EF, 4532, 5), (0x33F0, 4537, 5), (0x33F1, 4542, 5), (0x33F2, 4547, 5),
    (0x33F3, 4552, 5), (0x33F4, 4557, 5), (0x33F5, 4562, 5), (0x33F6, 4567, 5), (0x33F7, 4572, 5),
    (0x33F8, 4577, 5), (0x33F9, 4582, 5), (0x33FA, 4587, 5), (0x33FB, 4592, 5), (0x33FC, 4597, 5),
    (0x33FD, 4602, 5), (0x33FE, 4607, 5), (0x33FF, 4612, 3), (0xA69C, 4615, 2), (0xA69D, 4617, 2),
    (0xA770, 4619, 3), (0xA7F2, 24, 1), (0xA7F3, 510, 1), (0xA7F4, 618, 1), (0xA7F8, 4622, 2),
    (0xA7F9, 4624, 2), (0xAB5C, 4626, 3), (0xAB5D, 4629, 3), (0xAB5E, 4632, 2), (0xAB5F, 4634, 3),
    (0xAB69, 4637, 2), (0xF900, 4639, 3), (0xF901, 4642, 3), (0xF902, 1665, 3), (0xF903, 4645, 3),
    (0xF904, 4648, 3), (0xF905, 4651, 3), (0xF906, 4654, 3), (0xF907, 1827, 3), (0xF908, 1827, 3),
    (0xF909, 4657, 3), (0xF90A, 1689, 3), (0xF90B, 4660, 3), (0xF90C, 4663, 3), (0xF90D, 4666, 3),
    (0xF90E, 4669, 3), (0xF90F, 4672, 3), (0xF910, 4675, 3), (0xF911, 4678, 3), (0xF912, 4681, 3),
    (0xF913, 4684, 3), (0xF914, 4687, 3), (0xF915, 4690, 3), (0xF916, 4693, 3), (0xF917, 4696, 3),
    (0xF918, 4699, 3), (0xF919, 4702, 3), (0xF91A, 4705, 3), (0xF91B, 4708, 3), (0xF91C, 4711, 3),
    (0xF91D, 4714, 3), (0xF91E, 4717, 3), (0xF91F, 4720, 3), (0xF920, 4723, 3), (0xF921, 4726, 3),
    (0xF922, 4729, 3), (0xF923, 4732, 3), (0xF924, 4735, 3), (0xF925, 4738, 3), (0xF926, 4741, 3),
    (0xF927, 4744, 3), (0xF928, 4747, 3), (0xF929, 4750, 3), (0xF92A, 4753, 3), (0xF92B, 4756, 3),
    (0xF92C, 4759, 3), (0xF92D, 4762, 3), (0xF92E, 4765, 3), (0xF92F, 4768, 3), (0xF930, 4771, 3),
    (0xF931, 4774, 3), (0xF932, 4777, 3), (0xF933, 4780, 3), (0xF934, 1563, 3), (0xF935, 4783, 3),
    (0xF936, 4786, 3), (0xF937, 4789, 3), (0xF938, 4792, 3), (0xF939, 4795, 3), (0xF93A, 4798, 3),
    (0xF93B, 4801, 3), (0xF93C, 4804, 3), (0xF93D, 4807, 3), (0xF93E, 4810, 3), (0xF93F, 4813, 3),
    (0xF940, 1782, 3), (0xF941, 4816, 3), (0xF942, 4819, 3), (0xF943, 4822, 3), (0xF944, 4825, 3),
    (0xF945, 4828, 3), (0xF946, 4831, 3), (0xF947, 4834, 3), (0xF948, 4837, 3), (0xF949, 4840, 3),
    (0xF94A, 4843, 3), (0xF94B, 4846, 3), (0xF94C, 4849, 3), (0xF94D, 4852, 3), (0xF94E, 4855, 3),
    (0xF94F, 4858, 3), (0xF950, 4861, 3), (0xF951, 4864, 3), (0xF952, 4867, 3), (0xF953, 4870, 3),
    (0xF954, 4873, 3), (0xF955, 4876, 3), (0xF956, 4879, 3), (0xF957, 4882, 3), (0xF958, 4885, 3),
    (0xF959, 4888, 3), (0xF95A, 4891, 3), (0xF95B, 4894, 3), (0xF95C, 4687, 3), (0xF95D, 4897, 3),
    (0xF95E, 4900, 3), (0xF95F, 4903, 3), (0xF960, 4906, 3), (0xF961, 4909, 3), (0xF962, 4912, 3),
    (0xF963, 4915, 3), (0xF964, 4918, 3), (0xF965, 4921, 3), (0xF966, 4924, 3), (0xF967, 4927, 3),
    (0xF968, 4930, 3), (0xF969, 4933, 3), (0xF96A, 4936, 3), (0xF96B, 4939, 3), (0xF96C, 4942, 3),
    (0xF96D, 4945, 3), (0xF96E, 4948, 3), (0xF96F, 4951, 3), (0xF970, 4954, 3), (0xF971, 1671, 3),
    (0xF972, 4957, 3), (0xF973, 4960, 3), (0xF974, 4963, 3), (0xF975, 4966, 3), (0xF976, 4969, 3),
    (0xF977, 4972, 3), (0xF978, 4975, 3), (0xF979, 4978, 3), (0xF97A, 4981, 3), (0xF97B, 4984, 3),
    (0xF97C, 4987, 3), (0xF97D, 4990, 3), (0xF97E, 4993, 3), (0xF97F, 4996, 3), (0xF980, 4999, 3),
    (0xF981, 1302, 3), (0xF982, 5002, 3), (0xF983, 5005, 3), (0xF984, 5008, 3), (0xF985, 5011, 3),
    (0xF986, 5014, 3), (0xF987, 5017, 3), (0xF988, 5020, 3), (0xF989, 5023, 3), (0xF98A, 1245, 3),
    (0xF98B, 5026, 3), (0xF98C, 5029, 3), (0xF98D, 5032, 3), (0xF98E, 5035, 3), (0xF98F, 5038, 3),
    (0xF990, 5041, 3), (0xF991, 5044, 3), (0xF992, 5047, 3), (0xF993, 5050, 3), (0xF994, 5053, 3),
    (0xF995, 5056, 3), (0xF996, 5059, 3), (0xF997, 5062, 3), (0xF998, 5065, 3), (0xF999, 5068, 3),
    (0xF99A, 5071, 3), (0xF99B, 5074, 3), (0xF99C, 5077, 3), (0xF99D, 5080, 3), (0xF99E, 5083, 3),
    (0xF99F, 5086, 3), (0xF9A0, 5089, 3), (0xF9A1, 4951, 3), (0xF9A2, 5092, 3), (0xF9A3, 5095, 3),
    (0xF9A4, 5098, 3), (0xF9A5, 5101, 3), (0xF9A6, 5104, 3), (0xF9A7, 5107, 3), (0xF9A8, 5110, 3),
    (0xF9A9, 5113, 3), (0xF9AA, 4903, 3), (0xF9AB, 5116, 3), (0xF9AC, 5119, 3), (0xF9AD, 5122, 3),
    (0xF9AE, 5125, 3), (0xF9AF, 5128, 3), (0xF9B0, 5131, 3), (0xF9B1, 5134, 3), (0xF9B2, 5137, 3),
    (0xF9B3, 5140, 3), (0xF9B4, 5143, 3), (0xF9B5, 5146, 3), (0xF9B6, 5149, 3), (0xF9B7, 5152, 3),
    (0xF9B8, 5155, 3), (0xF9B9, 5158, 3), (0xF9BA, 5161, 3), (0xF9BB, 5164, 3), (0xF9BC, 5167, 3),
    (0xF9BD, 5170, 3), (0xF9BE, 5173, 3), (0xF9BF, 4687, 3), (0xF9C0, 5176, 3), (0xF9C1, 5179, 3),
    (0xF9C2, 5182, 3), (0xF9C3, 5185, 3), (0xF9C4, 1824, 3), (0xF9C5, 5188, 3), (0xF9C6, 5191, 3),
    (0xF9C7, 5194, 3), (0xF9C8, 5197, 3), (0xF9C9, 5200, 3), (0xF9CA, 5203, 3), (0xF9CB, 5206, 3),
    (0xF9CC, 5209, 3), (0xF9CD, 5212, 3), (0xF9CE, 5215, 3), (0xF9CF, 5218, 3), (0xF9D0, 5221, 3),
    (0xF9D1, 2873, 3), (0xF9D2, 5224, 3), (0xF9D3, 5227, 3), (0xF9D4, 5230, 3), (0xF9D5, 5233, 3),
    (0xF9D6, 5236, 3), (0xF9D7, 5239, 3), (0xF9D8, 5242, 3), (0xF9D9, 5245, 3), (0xF9DA, 5248, 3),
    (0xF9DB, 4909, 3), (0xF9DC, 5251, 3), (0xF9DD, 5254, 3), (0xF9DE, 5257, 3), (0xF9DF, 5260, 3),
    (0xF9E0, 5263, 3), (0xF9E1, 5266, 3), (0xF9E2, 5269, 3), (0xF9E3, 5272, 3), (0xF9E4, 5275, 3),
    (0xF9E5, 5278, 3), (0xF9E6, 5281, 3), (0xF9E7, 5284, 3), (0xF9E8, 5287, 3), (0xF9E9, 1686, 3),
    (0xF9EA, 5290, 3), (0xF9EB, 5293, 3), (0xF9EC, 5296, 3), (0xF9ED, 5299, 3), (0xF9EE, 5302, 3),
    (0xF9EF, 5305, 3), (0xF9F0, 5308, 3), (0xF9F1, 5311, 3), (0xF9F2, 5314, 3), (0xF9F3, 5317, 3),
    (0xF9F4, 5320, 3), (0xF9F5, 5323, 3), (0xF9F6, 5326, 3), (0xF9F7, 1539, 3), (0xF9F8, 5329, 3),
    (0xF9F9, 5332, 3), (0xF9FA, 5335, 3), (0xF9FB, 5338, 3), (0xF9FC, 5341, 3), (0xF9FD, 5344, 3),
    (0xF9FE, 5347, 3), (0xF9FF, 5350, 3), (0xFA00, 5353, 3), (0xFA01, 5356, 3), (0xFA02, 5359, 3),
    (0xFA03, 5362, 3), (0xFA04, 5365, 3), (0xFA05, 5368, 3), (0xFA06, 5371, 3), (0xFA07, 5374, 3),
    (0xFA08, 1620, 3), (0xFA09, 5377, 3), (0xFA0A, 1629, 3), (0xFA0B, 5380, 3), (0xFA0C, 5383, 3),
    (0xFA0D, 5386, 3), (0xFA10, 5389, 3), (0xFA12, 5392, 3), (0xFA15, 5395, 3), (0xFA16, 5398, 3),
    (0xFA17, 5401, 3), (0xFA18, 5404, 3), (0xFA19, 5407, 3), (0xFA1A, 5410, 3), (0xFA1B, 5413, 3),
    (0xFA1C, 5416, 3), (0xFA1D, 5419, 3), (0xFA1E, 1560, 3), (0xFA20, 5422, 3), (0xFA22, 5425, 3),
    (0xFA25, 5428, 3), (0xFA26, 5431, 3), (0xFA2A, 5434, 3), (0xFA2B, 5437, 3), (0xFA2C, 5440, 3),
    (0xFA2D, 5443, 3), (0xFA2E, 5446, 3), (0xFA2F, 5449, 3), (0xFA30, 5452, 3), (0xFA31, 5455, 3),
    (0xFA32, 5458, 3), (0xFA33, 5461, 3), (0xFA34, 5464, 3), (0xFA35, 5467, 3), (0xFA36, 5470, 3),
    (0xFA37, 5473, 3), (0xFA38, 5476, 3), (0xFA39, 5479, 3), (0xFA3A, 5482, 3), (0xFA3B, 5485, 3),
    (0xFA3C, 1323, 3), (0xFA3D, 5488, 3), (0xFA3E, 5491, 3), (0xFA3F, 5494, 3), (0xFA40, 5497, 3),
    (0xFA41, 5500, 3), (0xFA42, 5503, 3), (0xFA43, 5506, 3), (0xFA44, 5509, 3), (0xFA45, 5512, 3),
    (0xFA46, 5515, 3), (0xFA47, 5518, 3), (0xFA48, 5521, 3), (0xFA49, 5524, 3), (0xFA4A, 5527, 3),
    (0xFA4B, 5530, 3), (0xFA4C, 2888, 3), (0xFA4D, 5533, 3), (0xFA4E, 5536, 3), (0xFA4F, 5539, 3),
    (0xFA50, 5542, 3), (0xFA51, 2900, 3), (0xFA52, 5545, 3), (0xFA53, 5548, 3), (0xFA54, 5551, 3),
    (0xFA55, 5554, 3), (0xFA56, 5557, 3), (0xFA57, 5059, 3), (0xFA58, 5560, 3), (0xFA59, 5563, 3),
    (0xFA5A, 5566, 3), (0xFA5B, 5569, 3), (0xFA5C, 5572, 3), (0xFA5D, 5575, 3), (0xFA5E, 5575, 3),
    (0xFA5F, 5578, 3), (0xFA60, 5581, 3), (0xFA61, 5584, 3), (0xFA62, 5587, 3), (0xFA63, 5590, 3),
    (0xFA64, 5593, 3), (0xFA65, 5596, 3), (0xFA66, 5599, 3), (0xFA67, 5428, 3), (0xFA68, 5602, 3),
    (0xFA69, 5605, 3), (0xFA6A, 5608, 3), (0xFA6B, 5611, 3), (0xFA6C, 5614, 4), (0xFA6D, 5618, 3),
    (0xFA70, 5621, 3), (0xFA71, 5624, 3), (0xFA72, 5627, 3), (0xFA73, 5630, 3), (0xFA74, 5633, 3),
    (0xFA75, 5636, 3), (0xFA76, 5639, 3), (0xFA77, 5642, 3), (0xFA78, 5470, 3), (0xFA79, 5645, 3),
    (0xFA7A, 5648, 3), (0xFA7B, 5651, 3), (0xFA7C, 5389, 3), (0xFA7D, 5654, 3), (0xFA7E, 5657, 3),
    (0xFA7F, 5660, 3), (0xFA80, 5663, 3), (0xFA81, 5666, 3), (0xFA82, 5669, 3), (0xFA83, 5672, 3),
    (0xFA84, 5675, 3), (0xFA85, 5678, 3), (0xFA86, 5681, 3), (0xFA87, 5684, 3), (0xFA88, 5687, 3),
    (0xFA89, 5494, 3), (0xFA8A, 5690, 3), (0xFA8B, 5497, 3), (0xFA8C, 5693, 3), (0xFA8D, 5696, 3),
    (0xFA8E, 5699, 3), (0xFA8F, 5702, 3), (0xFA90, 5705, 3), (0xFA91, 5392, 3), (0xFA92, 4750, 3),
    (0xFA93, 5708, 3), (0xFA94, 5711, 3), (0xFA95, 1422, 3), (0xFA96, 4954, 3), (0xFA97, 5203, 3),
    (0xFA98, 5714, 3), (0xFA99, 5717, 3), (0xFA9A, 5518, 3), (0xFA9B, 5720, 3), (0xFA9C, 5521, 3),
    (0xFA9D, 5723, 3), (0xFA9E, 5726, 3), (0xFA9F, 5729, 3), (0xFAA0, 5398, 3), (0xFAA1, 5732, 3),
    (0xFAA2, 5735, 3), (0xFAA3, 5738, 3), (0xFAA4, 5741, 3), (0xFAA5, 5744, 3), (0xFAA6, 5401, 3),
    (0xFAA7, 5747, 3), (0xFAA8, 5750, 3), (0xFAA9, 5753, 3), (0xFAAA, 5756, 3), (0xFAAB, 5759, 3),
    (0xFAAC, 5762, 3), (0xFAAD, 5557, 3), (0xFAAE, 5765, 3), (0xFAAF, 5768, 3), (0xFAB0, 5059, 3),
    (0xFAB1, 5771, 3), (0xFAB2, 5569, 3), (0xFAB3, 5774, 3), (0xFAB4, 5777, 3), (0xFAB5, 5780, 3),
    (0xFAB6, 5783, 3), (0xFAB7, 5786, 3), (0xFAB8, 5584, 3), (0xFAB9, 5789, 3), (0xFABA, 5425, 3),
    (0xFABB, 5792, 3), (0xFABC, 5587, 3), (0xFABD, 4897, 3), (0xFABE, 5795, 3), (0xFABF, 5590, 3),
    (0xFAC0, 5798, 3), (0xFAC1, 5596, 3), (0xFAC2, 5801, 3), (0xFAC3, 5804, 3), (0xFAC4, 5807, 3),
    (0xFAC5, 5810, 3), (0xFAC6, 5813, 3), (0xFAC7, 5602, 3), (0xFAC8, 5416, 3), (0xFAC9, 5816, 3),
    (0xFACA, 5605, 3), (0xFACB, 5819, 3), (0xFACC, 5608, 3), (0xFACD, 5822, 3), (0xFACE, 1827, 3),
    (0xFACF, 5825, 4), (0xFAD0, 5829, 4), (0xFAD1, 5833, 4), (0xFAD2, 5837, 3), (0xFAD3, 5840, 3),
    (0xFAD4, 5843, 3), (0xFAD5, 5846, 4), (0xFAD6, 5850, 4), (0xFAD7, 5854, 4), (0xFAD8, 5858, 3),
    (0xFAD9, 5861, 3), (0xFB00, 5864, 2), (0xFB01, 5866, 2), (0xFB02, 5868, 2), (0xFB03, 5870, 3),
    (0xFB04, 5873, 3), (0xFB05, 5876, 2), (0xFB06, 5876, 2), (0xFB13, 5878, 4), (0xFB14, 5882, 4),
    (0xFB15, 5886, 4), (0xFB16, 5890, 4), (0xFB17, 5894, 4), (0xFB1D, 5898, 2), (0xFB1F, 5900, 2),
    (0xFB20, 5902, 2), (0xFB21, 626, 2), (0xFB22, 632, 2), (0xFB23, 5904, 2), (0xFB24, 5906, 2),
    (0xFB25, 5908, 2), (0xFB26, 5910, 2), (0xFB27, 5912, 2), (0xFB28, 5914, 2), (0xFB29, 585, 1),
    (0xFB2A, 5916, 2), (0xFB2B, 5916, 2), (0xFB2C, 5916, 2), (0xFB2D, 5916, 2), (0xFB2E, 626, 2),
    (0xFB2F, 626, 2), (0xFB30, 626, 2), (0xFB31, 628, 2), (0xFB32, 630, 2), (0xFB33, 632, 2),
    (0xFB34, 5904, 2), (0xFB35, 5918, 2), (0xFB36, 5920, 2), (0xFB38, 5922, 2), (0xFB39, 5898, 2),
    (0xFB3A, 5924, 2), (0xFB3B, 5906, 2), (0xFB3C, 5908, 2), (0xFB3E, 5926, 2), (0xFB40, 5928, 2),
    (0xFB41, 5930, 2), (0xFB43, 5932, 2), (0xFB44, 5934, 2), (0xFB46, 5936, 2), (0xFB47, 5938, 2),
    (0xFB48, 5912, 2), (0xFB49, 5916, 2), (0xFB4A, 5914, 2), (0xFB4B, 5918, 2), (0xFB4C, 628, 2),
    (0xFB4D, 5906, 2), (0xFB4E, 5934, 2), (0xFB4F, 5940, 4), (0xFB50, 5944, 2), (0xFB51, 5944, 2),
    (0xFB52, 5946, 2), (0xFB53, 5946, 2), (0xFB54, 5946, 2), (0xFB55, 5946, 2), (0xFB56, 5948, 2),
    (0xFB57, 5948, 2), (0xFB58, 5948, 2), (0xFB59, 5948, 2), (0xFB5A, 5950, 2), (0xFB5B, 5950, 2),
    (0xFB5C, 5950, 2), (0xFB5D, 5950, 2), (0xFB5E, 5952, 2), (0xFB5F, 5952, 2), (0xFB60, 5952, 2),
    (0xFB61, 5952, 2), (0xFB62, 5954, 2), (0xFB63, 5954, 2), (0xFB64, 5954, 2), (0xFB65, 5954, 2),
    (0xFB66, 5956, 2), (0xFB67, 5956, 2), (0xFB68, 5956, 2), (0xFB69, 5956, 2), (0xFB6A, 5958, 2),
    (0xFB6B, 5958, 2), (0xFB6C, 5958, 2), (0xFB6D, 5958, 2), (0xFB6E, 5960, 2), (0xFB6F, 5960, 2),
    (0xFB70, 5960, 2), (0xFB71, 5960, 2), (0xFB72, 5962, 2), (0xFB73, 5962, 2), (0xFB74, 5962, 2),
    (0xFB75, 5962, 2), (0xFB76, 5964, 2), (0xFB77, 5964, 2), (0xFB78, 5964, 2), (0xFB79, 5964, 2),
    (0xFB7A, 5966, 2), (0xFB7B, 5966, 2), (0xFB7C, 5966, 2), (0xFB7D, 5966, 2), (0xFB7E, 5968, 2),
    (0xFB7F, 5968, 2), (0xFB80, 5968, 2), (0xFB81, 5968, 2), (0xFB82, 5970, 2), (0xFB83, 5970, 2),
    (0xFB84, 5972, 2), (0xFB85, 5972, 2), (0xFB86, 5974, 2), (0xFB87, 5974, 2), (0xFB88, 5976, 2),
    (0xFB89, 5976, 2), (0xFB8A, 5978, 2), (0xFB8B, 5978, 2), (0xFB8C, 5980, 2), (0xFB8D, 5980, 2),
    (0xFB8E, 5982, 2), (0xFB8F, 5982, 2), (0xFB90, 5982, 2), (0xFB91, 5982, 2), (0xFB92, 5984, 2),
    (0xFB93, 5984, 2), (0xFB94, 5984, 2), (0xFB95, 5984, 2), (0xFB96, 5986, 2), (0xFB97, 5986, 2),
    (0xFB98, 5986, 2), (0xFB99, 5986, 2), (0xFB9A, 5988, 2), (0xFB9B, 5988, 2), (0xFB9C, 5988, 2),
    (0xFB9D, 5988, 2), (0xFB9E, 5990, 2), (0xFB9F, 5990, 2), (0xFBA0, 5992, 2), (0xFBA1, 5992, 2),
    (0xFBA2, 5992, 2), (0xFBA3, 5992, 2), (0xFBA4, 256, 2), (0xFBA5, 256, 2), (0xFBA6, 258, 2),
    (0xFBA7, 258, 2), (0xFBA8, 258, 2), (0xFBA9, 258, 2), (0xFBAA, 5994, 2), (0xFBAB, 5994, 2),
    (0xFBAC, 5994, 2), (0xFBAD, 5994, 2), (0xFBAE, 260, 2), (0xFBAF, 260, 2), (0xFBB0, 260, 2),
    (0xFBB1, 260, 2), (0xFBD3, 5996, 2), (0xFBD4, 5996, 2), (0xFBD5, 5996, 2), (0xFBD6, 5996, 2),
    (0xFBD7, 5998, 2), (0xFBD8, 5998, 2), (0xFBD9, 6000, 2), (0xFBDA, 6000, 2), (0xFBDB, 6002, 2),
    (0xFBDC, 6002, 2), (0xFBDD, 248, 4), (0xFBDE, 6004, 2), (0xFBDF, 6004, 2), (0xFBE0, 6006, 2),
    (0xFBE1, 6006, 2), (0xFBE2, 6008, 2), (0xFBE3, 6008, 2), (0xFBE4, 6010, 2), (0xFBE5, 6010, 2),
    (0xFBE6, 6010, 2), (0xFBE7, 6010, 2), (0xFBE8, 6012, 2), (0xFBE9, 6012, 2), (0xFBEA, 6014, 4),
    (0xFBEB, 6014, 4), (0xFBEC, 6018, 4), (0xFBED, 6018, 4), (0xFBEE, 6022, 4), (0xFBEF, 6022, 4),
    (0xFBF0, 6026, 4), (0xFBF1, 6026, 4), (0xFBF2, 6030, 4), (0xFBF3, 6030, 4), (0xFBF4, 6034, 4),
    (0xFBF5, 6034, 4), (0xFBF6, 6038, 4), (0xFBF7, 6038, 4), (0xFBF8, 6038, 4), (0xFBF9, 6042, 4),
    (0xFBFA, 6042, 4), (0xFBFB, 6042, 4), (0xFBFC, 6046, 2), (0xFBFD, 6046, 2), (0xFBFE, 6046, 2),
    (0xFBFF, 6046, 2), (0xFC00, 6048, 4), (0xFC01, 6052, 4), (0xFC02, 6056, 4), (0xFC03, 6042, 4),
    (0xFC04, 6060, 4), (0xFC05, 6064, 4), (0xFC06, 6068, 4), (0xFC07, 6072, 4), (0xFC08, 6076, 4),
    (0xFC09, 6080, 4), (0xFC0A, 6084, 4), (0xFC0B, 6088, 4), (0xFC0C, 6092, 4), (0xFC0D, 6096, 4),
    (0xFC0E, 6100, 4), (0xFC0F, 6104, 4), (0xFC10, 6108, 4), (0xFC11, 6112, 4), (0xFC12, 6116, 4),
    (0xFC13, 6120, 4), (0xFC14, 6124, 4), (0xFC15, 6128, 4), (0xFC16, 6132, 4), (0xFC17, 6136, 4),
    (0xFC18, 6140, 4), (0xFC19, 6144, 4), (0xFC1A, 6148, 4), (0xFC1B, 6152, 4), (0xFC1C, 6156, 4),
    (0xFC1D, 6160, 4), (0xFC1E, 6164, 4), (0xFC1F, 6168, 4), (0xFC20, 6172, 4), (0xFC21, 6176, 4),
    (0xFC22, 6180, 4), (0xFC23, 6184, 4), (0xFC24, 6188, 4), (0xFC25, 6192, 4), (0xFC26, 6196, 4),
    (0xFC27, 6200, 4), (0xFC28, 6204, 4), (0xFC29, 6208, 4), (0xFC2A, 6212, 4), (0xFC2B, 6216, 4),
    (0xFC2C, 6220, 4), (0xFC2D, 6224, 4), (0xFC2E, 6228, 4), (0xFC2F, 6232, 4), (0xFC30, 6236, 4),
    (0xFC31, 6240, 4), (0xFC32, 6244, 4), (0xFC33, 6248, 4), (0xFC34, 6252, 4), (0xFC35, 6256, 4),
    (0xFC36, 6260, 4), (0xFC37, 6264, 4), (0xFC38, 6268, 4), (0xFC39, 6272, 4), (0xFC3A, 6276, 4),
    (0xFC3B, 6280, 4), (0xFC3C, 6284, 4), (0xFC3D, 6288, 4), (0xFC3E, 6292, 4), (0xFC3F, 6296, 4),
    (0xFC40, 6300, 4), (0xFC41, 6304, 4), (0xFC42, 6308, 4), (0xFC43, 6312, 4), (0xFC44, 6316, 4),
    (0xFC45, 6320, 4), (0xFC46, 6324, 4), (0xFC47, 6328, 4), (0xFC48, 6332, 4), (0xFC49, 6336, 4),
    (0xFC4A, 6340, 4), (0xFC4B, 6344, 4), (0xFC4C, 6348, 4), (0xFC4D, 6352, 4), (0xFC4E, 6356, 4),
    (0xFC4F, 6360, 4), (0xFC50, 6364, 4), (0xFC51, 6368, 4), (0xFC52, 6372, 4), (0xFC53, 6376, 4),
    (0xFC54, 6380, 4), (0xFC55, 6048, 4), (0xFC56, 6052, 4), (0xFC57, 6384, 4), (0xFC58, 6056, 4),
    (0xFC59, 6042, 4), (0xFC5A, 6060, 4), (0xFC5B, 6388, 2), (0xFC5C, 6390, 2), (0xFC5D, 6012, 2),
    (0xFC5E, 0, 1), (0xFC5F, 0, 1), (0xFC60, 0, 1), (0xFC61, 0, 1), (0xFC62, 0, 1),
    (0xFC63, 0, 1), (0xFC64, 6392, 4), (0xFC65, 6396, 4), (0xFC66, 6056, 4), (0xFC67, 6400, 4),
    (0xFC68, 6042, 4), (0xFC69, 6060, 4), (0xFC6A, 6404, 4), (0xFC6B, 6408, 4), (0xFC6C, 6076, 4),
    (0xFC6D, 6412, 4), (0xFC6E, 6080, 4), (0xFC6F, 6084, 4), (0xFC70, 6416, 4), (0xFC71, 6420, 4),
    (0xFC72, 6100, 4), (0xFC73, 6424, 4), (0xFC74, 6104, 4), (0xFC75, 6108, 4), (0xFC76, 6428, 4),
    (0xFC77, 6432, 4), (0xFC78, 6116, 4), (0xFC79, 6436, 4), (0xFC7A, 6120, 4), (0xFC7B, 6124, 4),
    (0xFC7C, 6240, 4), (0xFC7D, 6244, 4), (0xFC7E, 6256, 4), (0xFC7F, 6260, 4), (0xFC80, 6264, 4),
    (0xFC81, 6280, 4), (0xFC82, 6284, 4), (0xFC83, 6288, 4), (0xFC84, 6292, 4), (0xFC85, 6308, 4),
    (0xFC86, 6312, 4), (0xFC87, 6316, 4), (0xFC88, 6440, 4), (0xFC89, 6332, 4), (0xFC8A, 6444, 4),
    (0xFC8B, 6448, 4), (0xFC8C, 6356, 4), (0xFC8D, 6452, 4), (0xFC8E, 6360, 4), (0xFC8F, 6364, 4),
    (0xFC90, 6012, 2), (0xFC91, 6392, 4), (0xFC92, 6396, 4), (0xFC93, 6056, 4), (0xFC94, 6400, 4),
    (0xFC95, 6042, 4), (0xFC96, 6060, 4), (0xFC97, 6048, 4), (0xFC98, 6052, 4), (0xFC99, 6384, 4),
    (0xFC9A, 6056, 4), (0xFC9B, 6456, 4), (0xFC9C, 6064, 4), (0xFC9D, 6068, 4), (0xFC9E, 6072, 4),
    (0xFC9F, 6076, 4), (0xFCA0, 6460, 4), (0xFCA1, 6088, 4), (0xFCA2, 6092, 4), (0xFCA3, 6096, 4),
    (0xFCA4, 6100, 4), (0xFCA5, 6464, 4), (0xFCA6, 6116, 4), (0xFCA7, 6128, 4), (0xFCA8, 6132, 4),
    (0xFCA9, 6136, 4), (0xFCAA, 6140, 4), (0xFCAB, 6144, 4), (0xFCAC, 6152, 4), (0xFCAD, 6156, 4),
    (0xFCAE, 6160, 4), (0xFCAF, 6164, 4), (0xFCB0, 6168, 4), (0xFCB1, 6172, 4), (0xFCB2, 6468, 4),
    (0xFCB3, 6176, 4), (0xFCB4, 6180, 4), (0xFCB5, 6184, 4), (0xFCB6, 6188, 4), (0xFCB7, 6192, 4),
    (0xFCB8, 6196, 4), (0xFCB9, 6204, 4), (0xFCBA, 6208, 4), (0xFCBB, 6212, 4), (0xFCBC, 6216, 4),
    (0xFCBD, 6220, 4), (0xFCBE, 6224, 4), (0xFCBF, 6228, 4), (0xFCC0, 6232, 4), (0xFCC1, 6236, 4),
    (0xFCC2, 6248, 4), (0xFCC3, 6252, 4), (0xFCC4, 6268, 4), (0xFCC5, 6272, 4), (0xFCC6, 6276, 4),
    (0xFCC7, 6280, 4), (0xFCC8, 6284, 4), (0xFCC9, 6296, 4), (0xFCCA, 6300, 4), (0xFCCB, 6304, 4),
    (0xFCCC, 6308, 4), (0xFCCD, 6472, 4), (0xFCCE, 6320, 4), (0xFCCF, 6324, 4), (0xFCD0, 6328, 4),
    (0xFCD1, 6332, 4), (0xFCD2, 6344, 4), (0xFCD3, 6348, 4), (0xFCD4, 6352, 4), (0xFCD5, 6356, 4),
    (0xFCD6, 6476, 4), (0xFCD7, 6368, 4), (0xFCD8, 6372, 4), (0xFCD9, 6480, 2), (0xFCDA, 6048, 4),
    (0xFCDB, 6052, 4), (0xFCDC, 6384, 4), (0xFCDD, 6056, 4), (0xFCDE, 6456, 4), (0xFCDF, 6056, 4),
    (0xFCE0, 6456, 4), (0xFCE1, 6076, 4), (0xFCE2, 6460, 4), (0xFCE3, 6100, 4), (0xFCE4, 6464, 4),
    (0xFCE5, 6116, 4), (0xFCE6, 6482, 4), (0xFCE7, 6168, 4), (0xFCE8, 6486, 4), (0xFCE9, 6490, 4),
    (0xFCEA, 6494, 4), (0xFCEB, 6280, 4), (0xFCEC, 6284, 4), (0xFCED, 6308, 4), (0xFCEE, 6356, 4),
    (0xFCEF, 6476, 4), (0xFCF0, 6056, 4), (0xFCF1, 6456, 4), (0xFCF2, 6498, 2), (0xFCF3, 6498, 2),
    (0xFCF4, 6498, 2), (0xFCF5, 6500, 4), (0xFCF6, 6504, 4), (0xFCF7, 6508, 4), (0xFCF8, 6512, 4),
    (0xFCF9, 6516, 4), (0xFCFA, 6520, 4), (0xFCFB, 6524, 4), (0xFCFC, 6528, 4), (0xFCFD, 6532, 4),
    (0xFCFE, 6536, 4), (0xFCFF, 6540, 4), (0xFD00, 6544, 4), (0xFD01, 6548, 4), (0xFD02, 6552, 4),
    (0xFD03, 6556, 4), (0xFD04, 6560, 4), (0xFD05, 6564, 4), (0xFD06, 6568, 4), (0xFD07, 6572, 4),
    (0xFD08, 6576, 4), (0xFD09, 6580, 4), (0xFD0A, 6584, 4), (0xFD0B, 6588, 4), (0xFD0C, 6490, 4),
    (0xFD0D, 6592, 4), (0xFD0E, 6596, 4), (0xFD0F, 6600, 4), (0xFD10, 6604, 4), (0xFD11, 6500, 4),
    (0xFD12, 6504, 4), (0xFD13, 6508, 4), (0xFD14, 6512, 4), (0xFD15, 6516, 4), (0xFD16, 6520, 4),
    (0xFD17, 6524, 4), (0xFD18, 6528, 4), (0xFD19, 6532, 4), (0xFD1A, 6536, 4), (0xFD1B, 6540, 4),
    (0xFD1C, 6544, 4), (0xFD1D, 6548, 4), (0xFD1E, 6552, 4), (0xFD1F, 6556, 4), (0xFD20, 6560, 4),
    (0xFD21, 6564, 4), (0xFD22, 6568, 4), (0xFD23, 6572, 4), (0xFD24, 6576, 4), (0xFD25, 6580, 4),
    (0xFD26, 6584, 4), (0xFD27, 6588, 4), (0xFD28, 6490, 4), (0xFD29, 6592, 4), (0xFD2A, 6596, 4),
    (0xFD2B, 6600, 4), (0xFD2C, 6604, 4), (0xFD2D, 6580, 4), (0xFD2E, 6584, 4), (0xFD2F, 6588, 4),
    (0xFD30, 6490, 4), (0xFD31, 6486, 4), (0xFD32, 6494, 4), (0xFD33, 6200, 4), (0xFD34, 6156, 4),
    (0xFD35, 6160, 4), (0xFD36, 6164, 4), (0xFD37, 6580, 4), (0xFD38, 6584, 4), (0xFD39, 6588, 4),
    (0xFD3A, 6200, 4), (0xFD3B, 6204, 4), (0xFD3C, 234, 2), (0xFD3D, 234, 2), (0xFD50, 6608, 6),
    (0xFD51, 6614, 6), (0xFD52, 6614, 6), (0xFD53, 6620, 6), (0xFD54, 6626, 6), (0xFD55, 6632, 6),
    (0xFD56, 6638, 6), (0xFD57, 6644, 6), (0xFD58, 6650, 6), (0xFD59, 6650, 6), (0xFD5A, 6656, 6),
    (0xFD5B, 6662, 6), (0xFD5C, 6668, 6), (0xFD5D, 6674, 6), (0xFD5E, 6680, 6), (0xFD5F, 6686, 6),
    (0xFD60, 6686, 6), (0xFD61, 6692, 6), (0xFD62, 6698, 6), (0xFD63, 6698, 6), (0xFD64, 6704, 6),
    (0xFD65, 6704, 6), (0xFD66, 6710, 6), (0xFD67, 6716, 6), (0xFD68, 6716, 6), (0xFD69, 6722, 6),
    (0xFD6A, 6728, 6), (0xFD6B, 6728, 6), (0xFD6C, 6734, 6), (0xFD6D, 6734, 6), (0xFD6E, 6740, 6),
    (0xFD6F, 6746, 6), (0xFD70, 6746, 6), (0xFD71, 6752, 6), (0xFD72, 6752, 6), (0xFD73, 6758, 6),
    (0xFD74, 6764, 6), (0xFD75, 6770, 6), (0xFD76, 6776, 6), (0xFD77, 6776, 6), (0xFD78, 6782, 6),
    (0xFD79, 6788, 6), (0xFD7A, 6794, 6), (0xFD7B, 6800, 6), (0xFD7C, 6806, 6), (0xFD7D, 6806, 6),
    (0xFD7E, 6812, 6), (0xFD7F, 6818, 6), (0xFD80, 6824, 6), (0xFD81, 6830, 6), (0xFD82, 6836, 6),
    (0xFD83, 6842, 6), (0xFD84, 6842, 6), (0xFD85, 6848, 6), (0xFD86, 6848, 6), (0xFD87, 6854, 6),
    (0xFD88, 6854, 6), (0xFD89, 6860, 6), (0xFD8A, 6866, 6), (0xFD8B, 6872, 6), (0xFD8C, 6878, 6),
    (0xFD8D, 6884, 6), (0xFD8E, 6890, 6), (0xFD8F, 6896, 6), (0xFD92, 6902, 6), (0xFD93, 6908, 6),
    (0xFD94, 6914, 6), (0xFD95, 6920, 6), (0xFD96, 6926, 6), (0xFD97, 6932, 6), (0xFD98, 6932, 6),
    (0xFD99, 6938, 6), (0xFD9A, 6944, 6), (0xFD9B, 6950, 6), (0xFD9C, 6956, 6), (0xFD9D, 6956, 6),
    (0xFD9E, 6962, 6), (0xFD9F, 6968, 6), (0xFDA0, 6974, 6), (0xFDA1, 6980, 6), (0xFDA2, 6986, 6),
    (0xFDA3, 6992, 6), (0xFDA4, 6998, 6), (0xFDA5, 7004, 6), (0xFDA6, 7010, 6), (0xFDA7, 7016, 6),
    (0xFDA8, 7022, 6), (0xFDA9, 7028, 6), (0xFDAA, 7034, 6), (0xFDAB, 7040, 6), (0xFDAC, 7046, 6),
    (0xFDAD, 7052, 6), (0xFDAE, 7058, 6), (0xFDAF, 7064, 6), (0xFDB0, 7070, 6), (0xFDB1, 7076, 6),
    (0xFDB2, 7082, 6), (0xFDB3, 7088, 6), (0xFDB4, 6812, 6), (0xFDB5, 6824, 6), (0xFDB6, 7094, 6),
    (0xFDB7, 7100, 6), (0xFDB8, 7106, 6), (0xFDB9, 7112, 6), (0xFDBA, 7118, 6), (0xFDBB, 7124, 6),
    (0xFDBC, 7118, 6), (0xFDBD, 7106, 6), (0xFDBE, 7130, 6), (0xFDBF, 7136, 6), (0xFDC0, 7142, 6),
    (0xFDC1, 7148, 6), (0xFDC2, 7154, 6), (0xFDC3, 7124, 6), (0xFDC4, 6770, 6), (0xFDC5, 6710, 6),
    (0xFDC6, 7160, 6), (0xFDC7, 7166, 6), (0xFDF0, 7172, 6), (0xFDF1, 7178, 6), (0xFDF2, 7184, 8),
    (0xFDF3, 7192, 8), (0xFDF4, 7200, 8), (0xFDF5, 7208, 8), (0xFDF6, 7216, 8), (0xFDF7, 7224, 8),
    (0xFDF8, 7232, 8), (0xFDF9, 7240, 6), (0xFDFA, 7246, 33), (0xFDFB, 7279, 15), (0xFDFC, 7294, 8),
    (0xFE10, 7302, 1), (0xFE11, 7303, 3), (0xFE12, 7306, 3), (0xFE13, 7309, 1), (0xFE14, 117, 1),
    (0xFE15, 7310, 1), (0xFE16, 7311, 1), (0xFE17, 7312, 3), (0xFE18, 7315, 3), (0xFE19, 525, 3),
    (0xFE30, 523, 2), (0xFE31, 7318, 3), (0xFE32, 7321, 3), (0xFE33, 7324, 1), (0xFE34, 7324, 1),
    (0xFE35, 590, 1), (0xFE36, 591, 1), (0xFE37, 7325, 1), (0xFE38, 7326, 1), (0xFE39, 7327, 3),
    (0xFE3A, 7330, 3), (0xFE3B, 7333, 3), (0xFE3C, 7336, 3), (0xFE3D, 7339, 3), (0xFE3E, 7342, 3),
    (0xFE3F, 930, 3), (0xFE40, 933, 3), (0xFE41, 7345, 3), (0xFE42, 7348, 3), (0xFE43, 7351, 3),
    (0xFE44, 7354, 3), (0xFE47, 7357, 1), (0xFE48, 7358, 1), (0xFE49, 0, 1), (0xFE4A, 0, 1),
    (0xFE4B, 0, 1), (0xFE4C, 0, 1), (0xFE4D, 7324, 1), (0xFE4E, 7324, 1), (0xFE4F, 7324, 1),
    (0xFE50, 7302, 1), (0xFE51, 7303, 3), (0xFE52, 522, 1), (0xFE54, 117, 1), (0xFE55, 7309, 1),
    (0xFE56, 7311, 1), (0xFE57, 7310, 1), (0xFE58, 7318, 3), (0xFE59, 590, 1), (0xFE5A, 591, 1),
    (0xFE5B, 7325, 1), (0xFE5C, 7326, 1), (0xFE5D, 7327, 3), (0xFE5E, 7330, 3), (0xFE5F, 7359, 1),
    (0xFE60, 7360, 1), (0xFE61, 7361, 1), (0xFE62, 585, 1), (0xFE63, 7362, 1), (0xFE64, 856, 1),
    (0xFE65, 857, 1), (0xFE66, 589, 1), (0xFE68, 7363, 1), (0xFE69, 7364, 1), (0xFE6A, 7365, 1),
    (0xFE6B, 7366, 1), (0xFE70, 0, 1), (0xFE71, 6498, 2), (0xFE72, 0, 1), (0xFE74, 0, 1),
    (0xFE76, 0, 1), (0xFE77, 6498, 2), (0xFE78, 0, 1), (0xFE79, 6498, 2), (0xFE7A, 0, 1),
    (0xFE7B, 6498, 2), (0xFE7C, 0, 1), (0xFE7D, 6498, 2), (0xFE7E, 0, 1), (0xFE7F, 6498, 2),
    (0xFE80, 7367, 2), (0xFE81, 234, 2), (0xFE82, 234, 2), (0xFE83, 234, 2), (0xFE84, 234, 2),
    (0xFE85, 236, 2), (0xFE86, 236, 2), (0xFE87, 234, 2), (0xFE88, 234, 2), (0xFE89, 238, 2),
    (0xFE8A, 238, 2), (0xFE8B, 238, 2), (0xFE8C, 238, 2), (0xFE8D, 234, 2), (0xFE8E, 234, 2),
    (0xFE8F, 7369, 2), (0xFE90, 7369, 2), (0xFE91, 7369, 2), (0xFE92, 7369, 2), (0xFE93, 7371, 2),
    (0xFE94, 7371, 2), (0xFE95, 7373, 2), (0xFE96, 7373, 2), (0xFE97, 7373, 2), (0xFE98, 7373, 2),
    (0xFE99, 7375, 2), (0xFE9A, 7375, 2), (0xFE9B, 7375, 2), (0xFE9C, 7375, 2), (0xFE9D, 7377, 2),
    (0xFE9E, 7377, 2), (0xFE9F, 7377, 2), (0xFEA0, 7377, 2), (0xFEA1, 7379, 2), (0xFEA2, 7379, 2),
    (0xFEA3, 7379, 2), (0xFEA4, 7379, 2), (0xFEA5, 7381, 2), (0xFEA6, 7381, 2), (0xFEA7, 7381, 2),
    (0xFEA8, 7381, 2), (0xFEA9, 7383, 2), (0xFEAA, 7383, 2), (0xFEAB, 6388, 2), (0xFEAC, 6388, 2),
    (0xFEAD, 6390, 2), (0xFEAE, 6390, 2), (0xFEAF, 7385, 2), (0xFEB0, 7385, 2), (0xFEB1, 7387, 2),
    (0xFEB2, 7387, 2), (0xFEB3, 7387, 2), (0xFEB4, 7387, 2), (0xFEB5, 7389, 2), (0xFEB6, 7389, 2),
    (0xFEB7, 7389, 2), (0xFEB8, 7389, 2), (0xFEB9, 7391, 2), (0xFEBA, 7391, 2), (0xFEBB, 7391, 2),
    (0xFEBC, 7391, 2), (0xFEBD, 7393, 2), (0xFEBE, 7393, 2), (0xFEBF, 7393, 2), (0xFEC0, 7393, 2),
    (0xFEC1, 7395, 2), (0xFEC2, 7395, 2), (0xFEC3, 7395, 2), (0xFEC4, 7395, 2), (0xFEC5, 7397, 2),
    (0xFEC6, 7397, 2), (0xFEC7, 7397, 2), (0xFEC8, 7397, 2), (0xFEC9, 7399, 2), (0xFECA, 7399, 2),
    (0xFECB, 7399, 2), (0xFECC, 7399, 2), (0xFECD, 7401, 2), (0xFECE, 7401, 2), (0xFECF, 7401, 2),
    (0xFED0, 7401, 2), (0xFED1, 7403, 2), (0xFED2, 7403, 2), (0xFED3, 7403, 2), (0xFED4, 7403, 2),
    (0xFED5, 7405, 2), (0xFED6, 7405, 2), (0xFED7, 7405, 2), (0xFED8, 7405, 2), (0xFED9, 7407, 2),
    (0xFEDA, 7407, 2), (0xFEDB, 7407, 2), (0xFEDC, 7407, 2), (0xFEDD, 7409, 2), (0xFEDE, 7409, 2),
    (0xFEDF, 7409, 2), (0xFEE0, 7409, 2), (0xFEE1, 7411, 2), (0xFEE2, 7411, 2), (0xFEE3, 7411, 2),
    (0xFEE4, 7411, 2), (0xFEE5, 7413, 2), (0xFEE6, 7413, 2), (0xFEE7, 7413, 2), (0xFEE8, 7413, 2),
    (0xFEE9, 6480, 2), (0xFEEA, 6480, 2), (0xFEEB, 6480, 2), (0xFEEC, 6480, 2), (0xFEED, 236, 2),
    (0xFEEE, 236, 2), (0xFEEF, 6012, 2), (0xFEF0, 6012, 2), (0xFEF1, 238, 2), (0xFEF2, 238, 2),
    (0xFEF3, 238, 2), (0xFEF4, 238, 2), (0xFEF5, 7415, 4), (0xFEF6, 7415, 4), (0xFEF7, 7415, 4),
    (0xFEF8, 7415, 4), (0xFEF9, 7415, 4), (0xFEFA, 7415, 4), (0xFEFB, 7415, 4), (0xFEFC, 7415, 4),
    (0xFF01, 7310, 1), (0xFF02, 7419, 1), (0xFF03, 7359, 1), (0xFF04, 7364, 1), (0xFF05, 7365, 1),
    (0xFF06, 7360, 1), (0xFF07, 7420, 1), (0xFF08, 590, 1), (0xFF09, 591, 1), (0xFF0A, 7361, 1),
    (0xFF0B, 585, 1), (0xFF0C, 7302, 1), (0xFF0D, 7362, 1), (0xFF0E, 522, 1), (0xFF0F, 7421, 1),
    (0xFF10, 578, 1), (0xFF11, 6, 1), (0xFF12, 2, 1), (0xFF13, 3, 1), (0xFF14, 579, 1),
    (0xFF15, 580, 1), (0xFF16, 581, 1), (0xFF17, 582, 1), (0xFF18, 583, 1), (0xFF19, 584, 1),
    (0xFF1A, 7309, 1), (0xFF1B, 117, 1), (0xFF1C, 856, 1), (0xFF1D, 589, 1), (0xFF1E, 857, 1),
    (0xFF1F, 7311, 1), (0xFF20, 7366, 1), (0xFF21, 23, 1), (0xFF22, 394, 1), (0xFF23, 24, 1),
    (0xFF24, 37, 1), (0xFF25, 25, 1), (0xFF26, 510, 1), (0xFF27, 39, 1), (0xFF28, 41, 1),
    (0xFF29, 26, 1), (0xFF2A, 47, 1), (0xFF2B, 49, 1), (0xFF2C, 51, 1), (0xFF2D, 397, 1),
    (0xFF2E, 27, 1), (0xFF2F, 28, 1), (0xFF30, 400, 1), (0xFF31, 618, 1), (0xFF32, 62, 1),
    (0xFF33, 64, 1), (0xFF34, 66, 1), (0xFF35, 29, 1), (0xFF36, 511, 1), (0xFF37, 68, 1),
    (0xFF38, 512, 1), (0xFF39, 30, 1), (0xFF3A, 70, 1), (0xFF3B, 7357, 1), (0xFF3C, 7363, 1),
    (0xFF3D, 7358, 1), (0xFF3E, 7422, 1), (0xFF3F, 7324, 1), (0xFF40, 518, 1), (0xFF41, 1, 1),
    (0xFF42, 408, 1), (0xFF43, 31, 1), (0xFF44, 38, 1), (0xFF45, 32, 1), (0xFF46, 450, 1),
    (0xFF47, 40, 1), (0xFF48, 42, 1), (0xFF49, 33, 1), (0xFF4A, 48, 1), (0xFF4B, 50, 1),
    (0xFF4C, 52, 1), (0xFF4D, 415, 1), (0xFF4E, 34, 1), (0xFF4F, 7, 1), (0xFF50, 426, 1),
    (0xFF51, 1158, 1), (0xFF52, 63, 1), (0xFF53, 65, 1), (0xFF54, 67, 1), (0xFF55, 35, 1),
    (0xFF56, 432, 1), (0xFF57, 69, 1), (0xFF58, 112, 1), (0xFF59, 36, 1), (0xFF5A, 71, 1),
    (0xFF5B, 7325, 1), (0xFF5C, 7423, 1), (0xFF5D, 7326, 1), (0xFF5E, 7424, 1), (0xFF5F, 7425, 3),
    (0xFF60, 7428, 3), (0xFF61, 7306, 3), (0xFF62, 7345, 3), (0xFF63, 7348, 3), (0xFF64, 7303, 3),
    (0xFF65, 7431, 3), (0xFF66, 1986, 3), (0xFF67, 7434, 3), (0xFF68, 7437, 3), (0xFF69, 7440, 3),
    (0xFF6A, 7443, 3), (0xFF6B, 7446, 3), (0xFF6C, 7449, 3), (0xFF6D, 7452, 3), (0xFF6E, 7455, 3),
    (0xFF6F, 7458, 3), (0xFF70, 7461, 3), (0xFF71, 3057, 3), (0xFF72, 3060, 3), (0xFF73, 1974, 3),
    (0xFF74, 3063, 3), (0xFF75, 3066, 3), (0xFF76, 1914, 3), (0xFF77, 1917, 3), (0xFF78, 1920, 3),
    (0xFF79, 1923, 3), (0xFF7A, 1926, 3), (0xFF7B, 1929, 3), (0xFF7C, 1932, 3), (0xFF7D, 1935, 3),
    (0xFF7E, 1938, 3), (0xFF7F, 1941, 3), (0xFF80, 1944, 3), (0xFF81, 1947, 3), (0xFF82, 1950, 3),
    (0xFF83, 1953, 3), (0xFF84, 1956, 3), (0xFF85, 3069, 3), (0xFF86, 3072, 3), (0xFF87, 3075, 3),
    (0xFF88, 3078, 3), (0xFF89, 3081, 3), (0xFF8A, 1959, 3), (0xFF8B, 1962, 3), (0xFF8C, 1965, 3),
    (0xFF8D, 1968, 3), (0xFF8E, 1971, 3), (0xFF8F, 3084, 3), (0xFF90, 3087, 3), (0xFF91, 3090, 3),
    (0xFF92, 3093, 3), (0xFF93, 3096, 3), (0xFF94, 3099, 3), (0xFF95, 3102, 3), (0xFF96, 3105, 3),
    (0xFF97, 3108, 3), (0xFF98, 3111, 3), (0xFF99, 3114, 3), (0xFF9A, 3117, 3), (0xFF9B, 3120, 3),
    (0xFF9C, 1977, 3), (0xFF9D, 7464, 3), (0xFF9E, 7467, 0), (0xFF9F, 7467, 0), (0xFFA0, 2151, 3),
    (0xFFA1, 1998, 3), (0xFFA2, 2001, 3), (0xFFA3, 2004, 3), (0xFFA4, 2007, 3), (0xFFA5, 2010, 3),
    (0xFFA6, 2013, 3), (0xFFA7, 2016, 3), (0xFFA8, 2019, 3), (0xFFA9, 2022, 3), (0xFFAA, 2025, 3),
    (0xFFAB, 2028, 3), (0xFFAC, 2031, 3), (0xFFAD, 2034, 3), (0xFFAE, 2037, 3), (0xFFAF, 2040, 3),
    (0xFFB0, 2043, 3), (0xFFB1, 2046, 3), (0xFFB2, 2049, 3), (0xFFB3, 2052, 3), (0xFFB4, 2055, 3),
    (0xFFB5, 2058, 3), (0xFFB6, 2061, 3), (0xFFB7, 2064, 3), (0xFFB8, 2067, 3), (0xFFB9, 2070, 3),
    (0xFFBA, 2073, 3), (0xFFBB, 2076, 3), (0xFFBC, 2079, 3), (0xFFBD, 2082, 3), (0xFFBE, 2085, 3),
    (0xFFC2, 2088, 3), (0xFFC3, 2091, 3), (0xFFC4, 2094, 3), (0xFFC5, 2097, 3), (0xFFC6, 2100, 3),
    (0xFFC7, 2103, 3), (0xFFCA, 2106, 3), (0xFFCB, 2109, 3), (0xFFCC, 2112, 3), (0xFFCD, 2115, 3),
    (0xFFCE, 2118, 3), (0xFFCF, 2121, 3), (0xFFD2, 2124, 3), (0xFFD3, 2127, 3), (0xFFD4, 2130, 3),
    (0xFFD5, 2133, 3), (0xFFD6, 2136, 3), (0xFFD7, 2139, 3), (0xFFDA, 2142, 3), (0xFFDB, 2145, 3),
    (0xFFDC, 2148, 3), (0xFFE0, 7467, 2), (0xFFE1, 7469, 2), (0xFFE2, 7471, 2), (0xFFE3, 0, 1),
    (0xFFE4, 7473, 2), (0xFFE5, 7475, 2), (0xFFE6, 7477, 3), (0xFFE8, 7480, 3), (0xFFE9, 775, 3),
    (0xFFEA, 7483, 3), (0xFFEB, 778, 3), (0xFFEC, 7486, 3), (0xFFED, 7489, 3), (0xFFEE, 7492, 3),
    (0x10781, 7495, 2), (0x10782, 7497, 2), (0x10783, 92, 2), (0x10784, 7499, 2), (0x10785, 7501, 2),
    (0x10787, 7503, 2), (0x10788, 7505, 3), (0x10789, 7508, 2), (0x1078A, 7510, 2), (0x1078B, 7512, 2),
    (0x1078C, 7514, 2), (0x1078D, 7516, 3), (0x1078E, 7519, 2), (0x1078F, 7521, 2), (0x10790, 7523, 2),
    (0x10791, 7525, 2), (0x10792, 7527, 2), (0x10793, 7529, 2), (0x10794, 7531, 2), (0x10795, 614, 2),
    (0x10796, 7533, 2), (0x10797, 7535, 2), (0x10798, 7537, 2), (0x10799, 7539, 2), (0x1079A, 7541, 2),
    (0x1079B, 7543, 2), (0x1079C, 7545, 4), (0x1079D, 7549, 3), (0x1079E, 7552, 2), (0x1079F, 7554, 4),
    (0x107A0, 7558, 2), (0x107A1, 7560, 4), (0x107A2, 100, 2), (0x107A3, 7564, 2), (0x107A4, 7566, 2),
    (0x107A5, 1158, 1), (0x107A6, 7568, 2), (0x107A7, 7570, 4), (0x107A8, 7574, 2), (0x107A9, 7576, 2),
    (0x107AA, 7578, 2), (0x107AB, 7580, 2), (0x107AC, 7582, 2), (0x107AD, 7584, 3), (0x107AE, 7587, 2),
    (0x107AF, 7589, 2), (0x107B0, 7591, 3), (0x107B2, 7594, 2), (0x107B3, 7596, 2), (0x107B4, 7598, 2),
    (0x107B5, 7600, 2), (0x107B6, 7602, 2), (0x107B7, 7604, 2), (0x107B8, 7606, 2), (0x107B9, 7608, 4),
    (0x107BA, 7612, 4), (0x1109A, 7616, 4), (0x1109C, 7620, 4), (0x110AB, 7624, 4), (0x1D15E, 7628, 4),
    (0x1D15F, 7632, 4), (0x1D160, 7632, 4), (0x1D161, 7632, 4), (0x1D162, 7632, 4), (0x1D163, 7632, 4),
    (0x1D164, 7632, 4), (0x1D1BB, 7636, 4), (0x1D1BC, 7640, 4), (0x1D1BD, 7636, 4), (0x1D1BE, 7640, 4),
    (0x1D1BF, 7636, 4), (0x1D1C0, 7640, 4), (0x1D400, 23, 1), (0x1D401, 394, 1), (0x1D402, 24, 1),
    (0x1D403, 37, 1), (0x1D404, 25, 1), (0x1D405, 510, 1), (0x1D406, 39, 1), (0x1D407, 41, 1),
    (0x1D408, 26, 1), (0x1D409, 47, 1), (0x1D40A, 49, 1), (0x1D40B, 51, 1), (0x1D40C, 397, 1),
    (0x1D40D, 27, 1), (0x1D40E, 28, 1), (0x1D40F, 400, 1), (0x1D410, 618, 1), (0x1D411, 62, 1),
    (0x1D412, 64, 1), (0x1D413, 66, 1), (0x1D414, 29, 1), (0x1D415, 511, 1), (0x1D416, 68, 1),
    (0x1D417, 512, 1), (0x1D418, 30, 1), (0x1D419, 70, 1), (0x1D41A, 1, 1), (0x1D41B, 408, 1),
    (0x1D41C, 31, 1), (0x1D41D, 38, 1), (0x1D41E, 32, 1), (0x1D41F, 450, 1), (0x1D420, 40, 1),
    (0x1D421, 42, 1), (0x1D422, 33, 1), (0x1D423, 48, 1), (0x1D424, 50, 1), (0x1D425, 52, 1),
    (0x1D426, 415, 1), (0x1D427, 34, 1), (0x1D428, 7, 1), (0x1D429, 426, 1), (0x1D42A, 1158, 1),
    (0x1D42B, 63, 1), (0x1D42C, 65, 1), (0x1D42D, 67, 1), (0x1D42E, 35, 1), (0x1D42F, 432, 1),
    (0x1D430, 69, 1), (0x1D431, 112, 1), (0x1D432, 36, 1), (0x1D433, 71, 1), (0x1D434, 23, 1),
    (0x1D435, 394, 1), (0x1D436, 24, 1), (0x1D437, 37, 1), (0x1D438, 25, 1), (0x1D439, 510, 1),
    (0x1D43A, 39, 1), (0x1D43B, 41, 1), (0x1D43C, 26, 1), (0x1D43D, 47, 1), (0x1D43E, 49, 1),
    (0x1D43F, 51, 1), (0x1D440, 397, 1), (0x1D441, 27, 1), (0x1D442, 28, 1), (0x1D443, 400, 1),
    (0x1D444, 618, 1), (0x1D445, 62, 1), (0x1D446, 64, 1), (0x1D447, 66, 1), (0x1D448, 29, 1),
    (0x1D449, 511, 1), (0x1D44A, 68, 1), (0x1D44B, 512, 1), (0x1D44C, 30, 1), (0x1D44D, 70, 1),
    (0x1D44E, 1, 1), (0x1D44F, 408, 1), (0x1D450, 31, 1), (0x1D451, 38, 1), (0x1D452, 32, 1),
    (0x1D453, 450, 1), (0x1D454, 40, 1), (0x1D456, 33, 1), (0x1D457, 48, 1), (0x1D458, 50, 1),
    (0x1D459, 52, 1), (0x1D45A, 415, 1), (0x1D45B, 34, 1), (0x1D45C, 7, 1), (0x1D45D, 426, 1),
    (0x1D45E, 1158, 1), (0x1D45F, 63, 1), (0x1D460, 65, 1), (0x1D461, 67, 1), (0x1D462, 35, 1),
    (0x1D463, 432, 1), (0x1D464, 69, 1), (0x1D465, 112, 1), (0x1D466, 36, 1), (0x1D467, 71, 1),
    (0x1D468, 23, 1), (0x1D469, 394, 1), (0x1D46A, 24, 1), (0x1D46B, 37, 1), (0x1D46C, 25, 1),
    (0x1D46D, 510, 1), (0x1D46E, 39, 1), (0x1D46F, 41, 1), (0x1D470, 26, 1), (0x1D471, 47, 1),
    (0x1D472, 49, 1), (0x1D473, 51, 1), (0x1D474, 397, 1), (0x1D475, 27, 1), (0x1D476, 28, 1),
    (0x1D477, 400, 1), (0x1D478, 618, 1), (0x1D479, 62, 1), (0x1D47A, 64, 1), (0x1D47B, 66, 1),
    (0x1D47C, 29, 1), (0x1D47D, 511, 1), (0x1D47E, 68, 1), (0x1D47F, 512, 1), (0x1D480, 30, 1),
    (0x1D481, 70, 1), (0x1D482, 1, 1), (0x1D483, 408, 1), (0x1D484, 31, 1), (0x1D485, 38, 1),
    (0x1D486, 32, 1), (0x1D487, 450, 1), (0x1D488, 40, 1), (0x1D489, 42, 1), (0x1D48A, 33, 1),
    (0x1D48B, 48, 1), (0x1D48C, 50, 1), (0x1D48D, 52, 1), (0x1D48E, 415, 1), (0x1D48F, 34, 1),
    (0x1D490, 7, 1), (0x1D491, 426, 1), (0x1D492, 1158, 1), (0x1D493, 63, 1), (0x1D494, 65, 1),
    (0x1D495, 67, 1), (0x1D496, 35, 1), (0x1D497, 432, 1), (0x1D498, 69, 1), (0x1D499, 112, 1),
    (0x1D49A, 36, 1), (0x1D49B, 71, 1), (0x1D49C, 23, 1), (0x1D49E, 24, 1), (0x1D49F, 37, 1),
    (0x1D4A2, 39, 1), (0x1D4A5, 47, 1), (0x1D4A6, 49, 1), (0x1D4A9, 27, 1), (0x1D4AA, 28, 1),
    (0x1D4AB, 400, 1), (0x1D4AC, 618, 1), (0x1D4AE, 64, 1), (0x1D4AF, 66, 1), (0x1D4B0, 29, 1),
    (0x1D4B1, 511, 1), (0x1D4B2, 68, 1), (0x1D4B3, 512, 1), (0x1D4B4, 30, 1), (0x1D4B5, 70, 1),
    (0x1D4B6, 1, 1), (0x1D4B7, 408, 1), (0x1D4B8, 31, 1), (0x1D4B9, 38, 1), (0x1D4BB, 450, 1),
    (0x1D4BD, 42, 1), (0x1D4BE, 33, 1), (0x1D4BF, 48, 1), (0x1D4C0, 50, 1), (0x1D4C1, 52, 1),
    (0x1D4C2, 415, 1), (0x1D4C3, 34, 1), (0x1D4C5, 426, 1), (0x1D4C6, 1158, 1), (0x1D4C7, 63, 1),
    (0x1D4C8, 65, 1), (0x1D4C9, 67, 1), (0x1D4CA, 35, 1), (0x1D4CB, 432, 1), (0x1D4CC, 69, 1),
    (0x1D4CD, 112, 1), (0x1D4CE, 36, 1), (0x1D4CF, 71, 1), (0x1D4D0, 23, 1), (0x1D4D1, 394, 1),
    (0x1D4D2, 24, 1), (0x1D4D3, 37, 1), (0x1D4D4, 25, 1), (0x1D4D5, 510, 1), (0x1D4D6, 39, 1),
    (0x1D4D7, 41, 1), (0x1D4D8, 26, 1), (0x1D4D9, 47, 1), (0x1D4DA, 49, 1), (0x1D4DB, 51, 1),
    (0x1D4DC, 397, 1), (0x1D4DD, 27, 1), (0x1D4DE, 28, 1), (0x1D4DF, 400, 1), (0x1D4E0, 618, 1),
    (0x1D4E1, 62, 1), (0x1D4E2, 64, 1), (0x1D4E3, 66, 1), (0x1D4E4, 29, 1), (0x1D4E5, 511, 1),
    (0x1D4E6, 68, 1), (0x1D4E7, 512, 1), (0x1D4E8, 30, 1), (0x1D4E9, 70, 1), (0x1D4EA, 1, 1),
    (0x1D4EB, 408, 1), (0x1D4EC, 31, 1), (0x1D4ED, 38, 1), (0x1D4EE, 32, 1), (0x1D4EF, 450, 1),
    (0x1D4F0, 40, 1), (0x1D4F1, 42, 1), (0x1D4F2, 33, 1), (0x1D4F3, 48, 1), (0x1D4F4, 50, 1),
    (0x1D4F5, 52, 1), (0x1D4F6, 415, 1), (0x1D4F7, 34, 1), (0x1D4F8, 7, 1), (0x1D4F9, 426, 1),
    (0x1D4FA, 1158, 1), (0x1D4FB, 63, 1), (0x1D4FC, 65, 1), (0x1D4FD, 67, 1), (0x1D4FE, 35, 1),
    (0x1D4FF, 432, 1), (0x1D500, 69, 1), (0x1D501, 112, 1), (0x1D502, 36, 1), (0x1D503, 71, 1),
    (0x1D504, 23, 1), (0x1D505, 394, 1), (0x1D507, 37, 1), (0x1D508, 25, 1), (0x1D509, 510, 1),
    (0x1D50A, 39, 1), (0x1D50D, 47, 1), (0x1D50E, 49, 1), (0x1D50F, 51, 1), (0x1D510, 397, 1),
    (0x1D511, 27, 1), (0x1D512, 28, 1), (0x1D513, 400, 1), (0x1D514, 618, 1), (0x1D516, 64, 1),
    (0x1D517, 66, 1), (0x1D518, 29, 1), (0x1D519, 511, 1), (0x1D51A, 68, 1), (0x1D51B, 512, 1),
    (0x1D51C, 30, 1), (0x1D51E, 1, 1), (0x1D51F, 408, 1), (0x1D520, 31, 1), (0x1D521, 38, 1),
    (0x1D522, 32, 1), (0x1D523, 450, 1), (0x1D524, 40, 1), (0x1D525, 42, 1), (0x1D526, 33, 1),
    (0x1D527, 48, 1), (0x1D528, 50, 1), (0x1D529, 52, 1), (0x1D52A, 415, 1), (0x1D52B, 34, 1),
    (0x1D52C, 7, 1), (0x1D52D, 426, 1), (0x1D52E, 1158, 1), (0x1D52F, 63, 1), (0x1D530, 65, 1),
    (0x1D531, 67, 1), (0x1D532, 35, 1), (0x1D533, 432, 1), (0x1D534, 69, 1), (0x1D535, 112, 1),
    (0x1D536, 36, 1), (0x1D537, 71, 1), (0x1D538, 23, 1), (0x1D539, 394, 1), (0x1D53B, 37, 1),
    (0x1D53C, 25, 1), (0x1D53D, 510, 1), (0x1D53E, 39, 1), (0x1D540, 26, 1), (0x1D541, 47, 1),
    (0x1D542, 49, 1), (0x1D543, 51, 1), (0x1D544, 397, 1), (0x1D546, 28, 1), (0x1D54A, 64, 1),
    (0x1D54B, 66, 1), (0x1D54C, 29, 1), (0x1D54D, 511, 1), (0x1D54E, 68, 1), (0x1D54F, 512, 1),
    (0x1D550, 30, 1), (0x1D552, 1, 1), (0x1D553, 408, 1), (0x1D554, 31, 1), (0x1D555, 38, 1),
    (0x1D556, 32, 1), (0x1D557, 450, 1), (0x1D558, 40, 1), (0x1D559, 42, 1), (0x1D55A, 33, 1),
    (0x1D55B, 48, 1), (0x1D55C, 50, 1), (0x1D55D, 52, 1), (0x1D55E, 415, 1), (0x1D55F, 34, 1),
    (0x1D560, 7, 1), (0x1D561, 426, 1), (0x1D562, 1158, 1), (0x1D563, 63, 1), (0x1D564, 65, 1),
    (0x1D565, 67, 1), (0x1D566, 35, 1), (0x1D567, 432, 1), (0x1D568, 69, 1), (0x1D569, 112, 1),
    (0x1D56A, 36, 1), (0x1D56B, 71, 1), (0x1D56C, 23, 1), (0x1D56D, 394, 1), (0x1D56E, 24, 1),
    (0x1D56F, 37, 1), (0x1D570, 25, 1), (0x1D571, 510, 1), (0x1D572, 39, 1), (0x1D573, 41, 1),
    (0x1D574, 26, 1), (0x1D575, 47, 1), (0x1D576, 49, 1), (0x1D577, 51, 1), (0x1D578, 397, 1),
    (0x1D579, 27, 1), (0x1D57A, 28, 1), (0x1D57B, 400, 1), (0x1D57C, 618, 1), (0x1D57D, 62, 1),
    (0x1D57E, 64, 1), (0x1D57F, 66, 1), (0x1D580, 29, 1), (0x1D581, 511, 1), (0x1D582, 68, 1),
    (0x1D583, 512, 1), (0x1D584, 30, 1), (0x1D585, 70, 1), (0x1D586, 1, 1), (0x1D587, 408, 1),
    (0x1D588, 31, 1), (0x1D589, 38, 1), (0x1D58A, 32, 1), (0x1D58B, 450, 1), (0x1D58C, 40, 1),
    (0x1D58D, 42, 1), (0x1D58E, 33, 1), (0x1D58F, 48, 1), (0x1D590, 50, 1), (0x1D591, 52, 1),
    (0x1D592, 415, 1), (0x1D593, 34, 1), (0x1D594, 7, 1), (0x1D595, 426, 1), (0x1D596, 1158, 1),
    (0x1D597, 63, 1), (0x1D598, 65, 1), (0x1D599, 67, 1), (0x1D59A, 35, 1), (0x1D59B, 432, 1),
    (0x1D59C, 69, 1), (0x1D59D, 112, 1), (0x1D59E, 36, 1), (0x1D59F, 71, 1), (0x1D5A0, 23, 1),
    (0x1D5A1, 394, 1), (0x1D5A2, 24, 1), (0x1D5A3, 37, 1), (0x1D5A4, 25, 1), (0x1D5A5, 510, 1),
    (0x1D5A6, 39, 1), (0x1D5A7, 41, 1), (0x1D5A8, 26, 1), (0x1D5A9, 47, 1), (0x1D5AA, 49, 1),
    (0x1D5AB, 51, 1), (0x1D5AC, 397, 1), (0x1D5AD, 27, 1), (0x1D5AE, 28, 1), (0x1D5AF, 400, 1),
    (0x1D5B0, 618, 1), (0x1D5B1, 62, 1), (0x1D5B2, 64, 1), (0x1D5B3, 66, 1), (0x1D5B4, 29, 1),
    (0x1D5B5, 511, 1), (0x1D5B6, 68, 1), (0x1D5B7, 512, 1), (0x1D5B8, 30, 1), (0x1D5B9, 70, 1),
    (0x1D5BA, 1, 1), (0x1D5BB, 408, 1), (0x1D5BC, 31, 1), (0x1D5BD, 38, 1), (0x1D5BE, 32, 1),
    (0x1D5BF, 450, 1), (0x1D5C0, 40, 1), (0x1D5C1, 42, 1), (0x1D5C2, 33, 1), (0x1D5C3, 48, 1),
    (0x1D5C4, 50, 1), (0x1D5C5, 52, 1), (0x1D5C6, 415, 1), (0x1D5C7, 34, 1), (0x1D5C8, 7, 1),
    (0x1D5C9, 426, 1), (0x1D5CA, 1158, 1), (0x1D5CB, 63, 1), (0x1D5CC, 65, 1), (0x1D5CD, 67, 1),
    (0x1D5CE, 35, 1), (0x1D5CF, 432, 1), (0x1D5D0, 69, 1), (0x1D5D1, 112, 1), (0x1D5D2, 36, 1),
    (0x1D5D3, 71, 1), (0x1D5D4, 23, 1), (0x1D5D5, 394, 1), (0x1D5D6, 24, 1), (0x1D5D7, 37, 1),
    (0x1D5D8, 25, 1), (0x1D5D9, 510, 1), (0x1D5DA, 39, 1), (0x1D5DB, 41, 1), (0x1D5DC, 26, 1),
    (0x1D5DD, 47, 1), (0x1D5DE, 49, 1), (0x1D5DF, 51, 1), (0x1D5E0, 397, 1), (0x1D5E1, 27, 1),
    (0x1D5E2, 28, 1), (0x1D5E3, 400, 1), (0x1D5E4, 618, 1), (0x1D5E5, 62, 1), (0x1D5E6, 64, 1),
    (0x1D5E7, 66, 1), (0x1D5E8, 29, 1), (0x1D5E9, 511, 1), (0x1D5EA, 68, 1), (0x1D5EB, 512, 1),
    (0x1D5EC, 30, 1), (0x1D5ED, 70, 1), (0x1D5EE, 1, 1), (0x1D5EF, 408, 1), (0x1D5F0, 31, 1),
    (0x1D5F1, 38, 1), (0x1D5F2, 32, 1), (0x1D5F3, 450, 1), (0x1D5F4, 40, 1), (0x1D5F5, 42, 1),
    (0x1D5F6, 33, 1), (0x1D5F7, 48, 1), (0x1D5F8, 50, 1), (0x1D5F9, 52, 1), (0x1D5FA, 415, 1),
    (0x1D5FB, 34, 1), (0x1D5FC, 7, 1), (0x1D5FD, 426, 1), (0x1D5FE, 1158, 1), (0x1D5FF, 63, 1),
    (0x1D600, 65, 1), (0x1D601, 67, 1), (0x1D602, 35, 1), (0x1D603, 432, 1), (0x1D604, 69, 1),
    (0x1D605, 112, 1), (0x1D606, 36, 1), (0x1D607, 71, 1), (0x1D608, 23, 1), (0x1D609, 394, 1),
    (0x1D60A, 24, 1), (0x1D60B, 37, 1), (0x1D60C, 25, 1), (0x1D60D, 510, 1), (0x1D60E, 39, 1),
    (0x1D60F, 41, 1), (0x1D610, 26, 1), (0x1D611, 47, 1), (0x1D612, 49, 1), (0x1D613, 51, 1),
    (0x1D614, 397, 1), (0x1D615, 27, 1), (0x1D616, 28, 1), (0x1D617, 400, 1), (0x1D618, 618, 1),
    (0x1D619, 62, 1), (0x1D61A, 64, 1), (0x1D61B, 66, 1), (0x1D61C, 29, 1), (0x1D61D, 511, 1),
    (0x1D61E, 68, 1), (0x1D61F, 512, 1), (0x1D620, 30, 1), (0x1D621, 70, 1), (0x1D622, 1, 1),
    (0x1D623, 408, 1), (0x1D624, 31, 1), (0x1D625, 38, 1), (0x1D626, 32, 1), (0x1D627, 450, 1),
    (0x1D628, 40, 1), (0x1D629, 42, 1), (0x1D62A, 33, 1), (0x1D62B, 48, 1), (0x1D62C, 50, 1),
    (0x1D62D, 52, 1), (0x1D62E, 415, 1), (0x1D62F, 34, 1), (0x1D630, 7, 1), (0x1D631, 426, 1),
    (0x1D632, 1158, 1), (0x1D633, 63, 1), (0x1D634, 65, 1), (0x1D635, 67, 1), (0x1D636, 35, 1),
    (0x1D637, 432, 1), (0x1D638, 69, 1), (0x1D639, 112, 1), (0x1D63A, 36, 1), (0x1D63B, 71, 1),
    (0x1D63C, 23, 1), (0x1D63D, 394, 1), (0x1D63E, 24, 1), (0x1D63F, 37, 1), (0x1D640, 25, 1),
    (0x1D641, 510, 1), (0x1D642, 39, 1), (0x1D643, 41, 1), (0x1D644, 26, 1), (0x1D645, 47, 1),
    (0x1D646, 49, 1), (0x1D647, 51, 1), (0x1D648, 397, 1), (0x1D649, 27, 1), (0x1D64A, 28, 1),
    (0x1D64B, 400, 1), (0x1D64C, 618, 1), (0x1D64D, 62, 1), (0x1D64E, 64, 1), (0x1D64F, 66, 1),
    (0x1D650, 29, 1), (0x1D651, 511, 1), (0x1D652, 68, 1), (0x1D653, 512, 1), (0x1D654, 30, 1),
    (0x1D655, 70, 1), (0x1D656, 1, 1), (0x1D657, 408, 1), (0x1D658, 31, 1), (0x1D659, 38, 1),
    (0x1D65A, 32, 1), (0x1D65B, 450, 1), (0x1D65C, 40, 1), (0x1D65D, 42, 1), (0x1D65E, 33, 1),
    (0x1D65F, 48, 1), (0x1D660, 50, 1), (0x1D661, 52, 1), (0x1D662, 415, 1), (0x1D663, 34, 1),
    (0x1D664, 7, 1), (0x1D665, 426, 1), (0x1D666, 1158, 1), (0x1D667, 63, 1), (0x1D668, 65, 1),
    (0x1D669, 67, 1), (0x1D66A, 35, 1), (0x1D66B, 432, 1), (0x1D66C, 69, 1), (0x1D66D, 112, 1),
    (0x1D66E, 36, 1), (0x1D66F, 71, 1), (0x1D670, 23, 1), (0x1D671, 394, 1), (0x1D672, 24, 1),
    (0x1D673, 37, 1), (0x1D674, 25, 1), (0x1D675, 510, 1), (0x1D676, 39, 1), (0x1D677, 41, 1),
    (0x1D678, 26, 1), (0x1D679, 47, 1), (0x1D67A, 49, 1), (0x1D67B, 51, 1), (0x1D67C, 397, 1),
    (0x1D67D, 27, 1), (0x1D67E, 28, 1), (0x1D67F, 400, 1), (0x1D680, 618, 1), (0x1D681, 62, 1),
    (0x1D682, 64, 1), (0x1D683, 66, 1), (0x1D684, 29, 1), (0x1D685, 511, 1), (0x1D686, 68, 1),
    (0x1D687, 512, 1), (0x1D688, 30, 1), (0x1D689, 70, 1), (0x1D68A, 1, 1), (0x1D68B, 408, 1),
    (0x1D68C, 31, 1), (0x1D68D, 38, 1), (0x1D68E, 32, 1), (0x1D68F, 450, 1), (0x1D690, 40, 1),
    (0x1D691, 42, 1), (0x1D692, 33, 1), (0x1D693, 48, 1), (0x1D694, 50, 1), (0x1D695, 52, 1),
    (0x1D696, 415, 1), (0x1D697, 34, 1), (0x1D698, 7, 1), (0x1D699, 426, 1), (0x1D69A, 1158, 1),
    (0x1D69B, 63, 1), (0x1D69C, 65, 1), (0x1D69D, 67, 1), (0x1D69E, 35, 1), (0x1D69F, 432, 1),
    (0x1D6A0, 69, 1), (0x1D6A1, 112, 1), (0x1D6A2, 36, 1), (0x1D6A3, 71, 1), (0x1D6A4, 7644, 2),
    (0x1D6A5, 7646, 2), (0x1D6A8, 118, 2), (0x1D6A9, 7648, 2), (0x1D6AA, 637, 2), (0x1D6AB, 7650, 2),
    (0x1D6AC, 122, 2), (0x1D6AD, 7652, 2), (0x1D6AE, 124, 2), (0x1D6AF, 162, 2), (0x1D6B0, 126, 2),
    (0x1D6B1, 7654, 2), (0x1D6B2, 7656, 2), (0x1D6B3, 7658, 2), (0x1D6B4, 7660, 2), (0x1D6B5, 7662, 2),
    (0x1D6B6, 128, 2), (0x1D6B7, 639, 2), (0x1D6B8, 516, 2), (0x1D6B9, 162, 2), (0x1D6BA, 164, 2),
    (0x1D6BB, 7664, 2), (0x1D6BC, 130, 2), (0x1D6BD, 7666, 2), (0x1D6BE, 7668, 2), (0x1D6BF, 7670, 2),
    (0x1D6C0, 132, 2), (0x1D6C1, 7672, 3), (0x1D6C2, 136, 2), (0x1D6C3, 148, 2), (0x1D6C4, 436, 2),
    (0x1D6C5, 438, 2), (0x1D6C6, 138, 2), (0x1D6C7, 7675, 2), (0x1D6C8, 140, 2), (0x1D6C9, 150, 2),
    (0x1D6CA, 134, 2), (0x1D6CB, 156, 2), (0x1D6CC, 7677, 2), (0x1D6CD, 4, 2), (0x1D6CE, 7679, 2),
    (0x1D6CF, 7681, 2), (0x1D6D0, 144, 2), (0x1D6D1, 154, 2), (0x1D6D2, 158, 2), (0x1D6D3, 160, 2),
    (0x1D6D4, 7683, 2), (0x1D6D5, 7685, 2), (0x1D6D6, 142, 2), (0x1D6D7, 152, 2), (0x1D6D8, 440, 2),
    (0x1D6D9, 7687, 2), (0x1D6DA, 146, 2), (0x1D6DB, 7689, 3), (0x1D6DC, 138, 2), (0x1D6DD, 150, 2),
    (0x1D6DE, 156, 2), (0x1D6DF, 152, 2), (0x1D6E0, 158, 2), (0x1D6E1, 154, 2), (0x1D6E2, 118, 2),
    (0x1D6E3, 7648, 2), (0x1D6E4, 637, 2), (0x1D6E5, 7650, 2), (0x1D6E6, 122, 2), (0x1D6E7, 7652, 2),
    (0x1D6E8, 124, 2), (0x1D6E9, 162, 2), (0x1D6EA, 126, 2), (0x1D6EB, 7654, 2), (0x1D6EC, 7656, 2),
    (0x1D6ED, 7658, 2), (0x1D6EE, 7660, 2), (0x1D6EF, 7662, 2), (0x1D6F0, 128, 2), (0x1D6F1, 639, 2),
    (0x1D6F2, 516, 2), (0x1D6F3, 162, 2), (0x1D6F4, 164, 2), (0x1D6F5, 7664, 2), (0x1D6F6, 130, 2),
    (0x1D6F7, 7666, 2), (0x1D6F8, 7668, 2), (0x1D6F9, 7670, 2), (0x1D6FA, 132, 2), (0x1D6FB, 7672, 3),
    (0x1D6FC, 136, 2), (0x1D6FD, 148, 2), (0x1D6FE, 436, 2), (0x1D6FF, 438, 2), (0x1D700, 138, 2),
    (0x1D701, 7675, 2), (0x1D702, 140, 2), (0x1D703, 150, 2), (0x1D704, 134, 2), (0x1D705, 156, 2),
    (0x1D706, 7677, 2), (0x1D707, 4, 2), (0x1D708, 7679, 2), (0x1D709, 7681, 2), (0x1D70A, 144, 2),
    (0x1D70B, 154, 2), (0x1D70C, 158, 2), (0x1D70D, 160, 2), (0x1D70E, 7683, 2), (0x1D70F, 7685, 2),
    (0x1D710, 142, 2), (0x1D711, 152, 2), (0x1D712, 440, 2), (0x1D713, 7687, 2), (0x1D714, 146, 2),
    (0x1D715, 7689, 3), (0x1D716, 138, 2), (0x1D717, 150, 2), (0x1D718, 156, 2), (0x1D719, 152, 2),
    (0x1D71A, 158, 2), (0x1D71B, 154, 2), (0x1D71C, 118, 2), (0x1D71D, 7648, 2), (0x1D71E, 637, 2),
    (0x1D71F, 7650, 2), (0x1D720, 122, 2), (0x1D721, 7652, 2), (0x1D722, 124, 2), (0x1D723, 162, 2),
    (0x1D724, 126, 2), (0x1D725, 7654, 2), (0x1D726, 7656, 2), (0x1D727, 7658, 2), (0x1D728, 7660, 2),
    (0x1D729, 7662, 2), (0x1D72A, 128, 2), (0x1D72B, 639, 2), (0x1D72C, 516, 2), (0x1D72D, 162, 2),
    (0x1D72E, 164, 2), (0x1D72F, 7664, 2), (0x1D730, 130, 2), (0x1D731, 7666, 2), (0x1D732, 7668, 2),
    (0x1D733, 7670, 2), (0x1D734, 132, 2), (0x1D735, 7672, 3), (0x1D736, 136, 2), (0x1D737, 148, 2),
    (0x1D738, 436, 2), (0x1D739, 438, 2), (0x1D73A, 138, 2), (0x1D73B, 7675, 2), (0x1D73C, 140, 2),
    (0x1D73D, 150, 2), (0x1D73E, 134, 2), (0x1D73F, 156, 2), (0x1D740, 7677, 2), (0x1D741, 4, 2),
    (0x1D742, 7679, 2), (0x1D743, 7681, 2), (0x1D744, 144, 2), (0x1D745, 154, 2), (0x1D746, 158, 2),
    (0x1D747, 160, 2), (0x1D748, 7683, 2), (0x1D749, 7685, 2), (0x1D74A, 142, 2), (0x1D74B, 152, 2),
    (0x1D74C, 440, 2), (0x1D74D, 7687, 2), (0x1D74E, 146, 2), (0x1D74F, 7689, 3), (0x1D750, 138, 2),
    (0x1D751, 150, 2), (0x1D752, 156, 2), (0x1D753, 152, 2), (0x1D754, 158, 2), (0x1D755, 154, 2),
    (0x1D756, 118, 2), (0x1D757, 7648, 2), (0x1D758, 637, 2), (0x1D759, 7650, 2), (0x1D75A, 122, 2),
    (0x1D75B, 7652, 2), (0x1D75C, 124, 2), (0x1D75D, 162, 2), (0x1D75E, 126, 2), (0x1D75F, 7654, 2),
    (0x1D760, 7656, 2), (0x1D761, 7658, 2), (0x1D762, 7660, 2), (0x1D763, 7662, 2), (0x1D764, 128, 2),
    (0x1D765, 639, 2), (0x1D766, 516, 2), (0x1D767, 162, 2), (0x1D768, 164, 2), (0x1D769, 7664, 2),
    (0x1D76A, 130, 2), (0x1D76B, 7666, 2), (0x1D76C, 7668, 2), (0x1D76D, 7670, 2), (0x1D76E, 132, 2),
    (0x1D76F, 7672, 3), (0x1D770, 136, 2), (0x1D771, 148, 2), (0x1D772, 436, 2), (0x1D773, 438, 2),
    (0x1D774, 138, 2), (0x1D775, 7675, 2), (0x1D776, 140, 2), (0x1D777, 150, 2), (0x1D778, 134, 2),
    (0x1D779, 156, 2), (0x1D77A, 7677, 2), (0x1D77B, 4, 2), (0x1D77C, 7679, 2), (0x1D77D, 7681, 2),
    (0x1D77E, 144, 2), (0x1D77F, 154, 2), (0x1D780, 158, 2), (0x1D781, 160, 2), (0x1D782, 7683, 2),
    (0x1D783, 7685, 2), (0x1D784, 142, 2), (0x1D785, 152, 2), (0x1D786, 440, 2), (0x1D787, 7687, 2),
    (0x1D788, 146, 2), (0x1D789, 7689, 3), (0x1D78A, 138, 2), (0x1D78B, 150, 2), (0x1D78C, 156, 2),
    (0x1D78D, 152, 2), (0x1D78E, 158, 2), (0x1D78F, 154, 2), (0x1D790, 118, 2), (0x1D791, 7648, 2),
    (0x1D792, 637, 2), (0x1D793, 7650, 2), (0x1D794, 122, 2), (0x1D795, 7652, 2), (0x1D796, 124, 2),
    (0x1D797, 162, 2), (0x1D798, 126, 2), (0x1D799, 7654, 2), (0x1D79A, 7656, 2), (0x1D79B, 7658, 2),
    (0x1D79C, 7660, 2), (0x1D79D, 7662, 2), (0x1D79E, 128, 2), (0x1D79F, 639, 2), (0x1D7A0, 516, 2),
    (0x1D7A1, 162, 2), (0x1D7A2, 164, 2), (0x1D7A3, 7664, 2), (0x1D7A4, 130, 2), (0x1D7A5, 7666, 2),
    (0x1D7A6, 7668, 2), (0x1D7A7, 7670, 2), (0x1D7A8, 132, 2), (0x1D7A9, 7672, 3), (0x1D7AA, 136, 2),
    (0x1D7AB, 148, 2), (0x1D7AC, 436, 2), (0x1D7AD, 438, 2), (0x1D7AE, 138, 2), (0x1D7AF, 7675, 2),
    (0x1D7B0, 140, 2), (0x1D7B1, 150, 2), (0x1D7B2, 134, 2), (0x1D7B3, 156, 2), (0x1D7B4, 7677, 2),
    (0x1D7B5, 4, 2), (0x1D7B6, 7679, 2), (0x1D7B7, 7681, 2), (0x1D7B8, 144, 2), (0x1D7B9, 154, 2),
    (0x1D7BA, 158, 2), (0x1D7BB, 160, 2), (0x1D7BC, 7683, 2), (0x1D7BD, 7685, 2), (0x1D7BE, 142, 2),
    (0x1D7BF, 152, 2), (0x1D7C0, 440, 2), (0x1D7C1, 7687, 2), (0x1D7C2, 146, 2), (0x1D7C3, 7689, 3),
    (0x1D7C4, 138, 2), (0x1D7C5, 150, 2), (0x1D7C6, 156, 2), (0x1D7C7, 152, 2), (0x1D7C8, 158, 2),
    (0x1D7C9, 154, 2), (0x1D7CA, 7692, 2), (0x1D7CB, 7694, 2), (0x1D7CE, 578, 1), (0x1D7CF, 6, 1),
    (0x1D7D0, 2, 1), (0x1D7D1, 3, 1), (0x1D7D2, 579, 1), (0x1D7D3, 580, 1), (0x1D7D4, 581, 1),
    (0x1D7D5, 582, 1), (0x1D7D6, 583, 1), (0x1D7D7, 584, 1), (0x1D7D8, 578, 1), (0x1D7D9, 6, 1),
    (0x1D7DA, 2, 1), (0x1D7DB, 3, 1), (0x1D7DC, 579, 1), (0x1D7DD, 580, 1), (0x1D7DE, 581, 1),
    (0x1D7DF, 582, 1), (0x1D7E0, 583, 1), (0x1D7E1, 584, 1), (0x1D7E2, 578, 1), (0x1D7E3, 6, 1),
    (0x1D7E4, 2, 1), (0x1D7E5, 3, 1), (0x1D7E6, 579, 1), (0x1D7E7, 580, 1), (0x1D7E8, 581, 1),
    (0x1D7E9, 582, 1), (0x1D7EA, 583, 1), (0x1D7EB, 584, 1), (0x1D7EC, 578, 1), (0x1D7ED, 6, 1),
    (0x1D7EE, 2, 1), (0x1D7EF, 3, 1), (0x1D7F0, 579, 1), (0x1D7F1, 580, 1), (0x1D7F2, 581, 1),
    (0x1D7F3, 582, 1), (0x1D7F4, 583, 1), (0x1D7F5, 584, 1), (0x1D7F6, 578, 1), (0x1D7F7, 6, 1),
    (0x1D7F8, 2, 1), (0x1D7F9, 3, 1), (0x1D7FA, 579, 1), (0x1D7FB, 580, 1), (0x1D7FC, 581, 1),
    (0x1D7FD, 582, 1), (0x1D7FE, 583, 1), (0x1D7FF, 584, 1), (0x1E030, 200, 2), (0x1E031, 7696, 2),
    (0x1E032, 7698, 2), (0x1E033, 182, 2), (0x1E034, 7700, 2), (0x1E035, 180, 2), (0x1E036, 196, 2),
    (0x1E037, 208, 2), (0x1E038, 178, 2), (0x1E039, 186, 2), (0x1E03A, 7702, 2), (0x1E03B, 7704, 2),
    (0x1E03C, 212, 2), (0x1E03D, 7706, 2), (0x1E03E, 7708, 2), (0x1E03F, 7710, 2), (0x1E040, 7712, 2),
    (0x1E041, 188, 2), (0x1E042, 7714, 2), (0x1E043, 7716, 2), (0x1E044, 7718, 2), (0x1E045, 224, 2),
    (0x1E046, 7720, 2), (0x1E047, 228, 2), (0x1E048, 220, 2), (0x1E049, 7722, 2), (0x1E04A, 7724, 3),
    (0x1E04B, 204, 2), (0x1E04C, 184, 2), (0x1E04D, 7727, 2), (0x1E04E, 216, 2), (0x1E04F, 7729, 2),
    (0x1E050, 7731, 2), (0x1E051, 200, 2), (0x1E052, 7696, 2), (0x1E053, 7698, 2), (0x1E054, 182, 2),
    (0x1E055, 7700, 2), (0x1E056, 180, 2), (0x1E057, 196, 2), (0x1E058, 208, 2), (0x1E059, 178, 2),
    (0x1E05A, 186, 2), (0x1E05B, 7702, 2), (0x1E05C, 212, 2), (0x1E05D, 7706, 2), (0x1E05E, 7710, 2),
    (0x1E05F, 188, 2), (0x1E060, 7714, 2), (0x1E061, 7716, 2), (0x1E062, 7718, 2), (0x1E063, 224, 2),
    (0x1E064, 7720, 2), (0x1E065, 4615, 2), (0x1E066, 228, 2), (0x1E067, 7733, 2), (0x1E068, 184, 2),
    (0x1E069, 7735, 2), (0x1E06A, 7737, 2), (0x1E06B, 7739, 2), (0x1E06C, 7741, 3), (0x1E06D, 7744, 2),
    (0x1EE00, 234, 2), (0x1EE01, 7369, 2), (0x1EE02, 7377, 2), (0x1EE03, 7383, 2), (0x1EE05, 236, 2),
    (0x1EE06, 7385, 2), (0x1EE07, 7379, 2), (0x1EE08, 7395, 2), (0x1EE09, 238, 2), (0x1EE0A, 7407, 2),
    (0x1EE0B, 7409, 2), (0x1EE0C, 7411, 2), (0x1EE0D, 7413, 2), (0x1EE0E, 7387, 2), (0x1EE0F, 7399, 2),
    (0x1EE10, 7403, 2), (0x1EE11, 7391, 2), (0x1EE12, 7405, 2), (0x1EE13, 6390, 2), (0x1EE14, 7389, 2),
    (0x1EE15, 7373, 2), (0x1EE16, 7375, 2), (0x1EE17, 7381, 2), (0x1EE18, 6388, 2), (0x1EE19, 7393, 2),
    (0x1EE1A, 7397, 2), (0x1EE1B, 7401, 2), (0x1EE1C, 7746, 2), (0x1EE1D, 5990, 2), (0x1EE1E, 7748, 2),
    (0x1EE1F, 7750, 2), (0x1EE21, 7369, 2), (0x1EE22, 7377, 2), (0x1EE24, 6480, 2), (0x1EE27, 7379, 2),
    (0x1EE29, 238, 2), (0x1EE2A, 7407, 2), (0x1EE2B, 7409, 2), (0x1EE2C, 7411, 2), (0x1EE2D, 7413, 2),
    (0x1EE2E, 7387, 2), (0x1EE2F, 7399, 2), (0x1EE30, 7403, 2), (0x1EE31, 7391, 2), (0x1EE32, 7405, 2),
    (0x1EE34, 7389, 2), (0x1EE35, 7373, 2), (0x1EE36, 7375, 2), (0x1EE37, 7381, 2), (0x1EE39, 7393, 2),
    (0x1EE3B, 7401, 2), (0x1EE42, 7377, 2), (0x1EE47, 7379, 2), (0x1EE49, 238, 2), (0x1EE4B, 7409, 2),
    (0x1EE4D, 7413, 2), (0x1EE4E, 7387, 2), (0x1EE4F, 7399, 2), (0x1EE51, 7391, 2), (0x1EE52, 7405, 2),
    (0x1EE54, 7389, 2), (0x1EE57, 7381, 2), (0x1EE59, 7393, 2), (0x1EE5B, 7401, 2), (0x1EE5D, 5990, 2),
    (0x1EE5F, 7750, 2), (0x1EE61, 7369, 2), (0x1EE62, 7377, 2), (0x1EE64, 6480, 2), (0x1EE67, 7379, 2),
    (0x1EE68, 7395, 2), (0x1EE69, 238, 2), (0x1EE6A, 7407, 2), (0x1EE6C, 7411, 2), (0x1EE6D, 7413, 2),
    (0x1EE6E, 7387, 2), (0x1EE6F, 7399, 2), (0x1EE70, 7403, 2), (0x1EE71, 7391, 2), (0x1EE72, 7405, 2),
    (0x1EE74, 7389, 2), (0x1EE75, 7373, 2), (0x1EE76, 7375, 2), (0x1EE77, 7381, 2), (0x1EE79, 7393, 2),
    (0x1EE7A, 7397, 2), (0x1EE7B, 7401, 2), (0x1EE7C, 7746, 2), (0x1EE7E, 7748, 2), (0x1EE80, 234, 2),
    (0x1EE81, 7369, 2), (0x1EE82, 7377, 2), (0x1EE83, 7383, 2), (0x1EE84, 6480, 2), (0x1EE85, 236, 2),
    (0x1EE86, 7385, 2), (0x1EE87, 7379, 2), (0x1EE88, 7395, 2), (0x1EE89, 238, 2), (0x1EE8B, 7409, 2),
    (0x1EE8C, 7411, 2), (0x1EE8D, 7413, 2), (0x1EE8E, 7387, 2), (0x1EE8F, 7399, 2), (0x1EE90, 7403, 2),
    (0x1EE91, 7391, 2), (0x1EE92, 7405, 2), (0x1EE93, 6390, 2), (0x1EE94, 7389, 2), (0x1EE95, 7373, 2),
    (0x1EE96, 7375, 2), (0x1EE97, 7381, 2), (0x1EE98, 6388, 2), (0x1EE99, 7393, 2), (0x1EE9A, 7397, 2),
    (0x1EE9B, 7401, 2), (0x1EEA1, 7369, 2), (0x1EEA2, 7377, 2), (0x1EEA3, 7383, 2), (0x1EEA5, 236, 2),
    (0x1EEA6, 7385, 2), (0x1EEA7, 7379, 2), (0x1EEA8, 7395, 2), (0x1EEA9, 238, 2), (0x1EEAB, 7409, 2),
    (0x1EEAC, 7411, 2), (0x1EEAD, 7413, 2), (0x1EEAE, 7387, 2), (0x1EEAF, 7399, 2), (0x1EEB0, 7403, 2),
    (0x1EEB1, 7391, 2), (0x1EEB2, 7405, 2), (0x1EEB3, 6390, 2), (0x1EEB4, 7389, 2), (0x1EEB5, 7373, 2),
    (0x1EEB6, 7375, 2), (0x1EEB7, 7381, 2), (0x1EEB8, 6388, 2), (0x1EEB9, 7393, 2), (0x1EEBA, 7397, 2),
    (0x1EEBB, 7401, 2), (0x1F100, 7752, 2), (0x1F101, 7754, 2), (0x1F102, 7756, 2), (0x1F103, 7758, 2),
    (0x1F104, 7760, 2), (0x1F105, 7762, 2), (0x1F106, 7764, 2), (0x1F107, 7766, 2), (0x1F108, 7768, 2),
    (0x1F109, 7770, 2), (0x1F10A, 7772, 2), (0x1F110, 7774, 3), (0x1F111, 7777, 3), (0x1F112, 7780, 3),
    (0x1F113, 7783, 3), (0x1F114, 7786, 3), (0x1F115, 7789, 3), (0x1F116, 7792, 3), (0x1F117, 7795, 3),
    (0x1F118, 7798, 3), (0x1F119, 7801, 3), (0x1F11A, 7804, 3), (0x1F11B, 7807, 3), (0x1F11C, 7810, 3),
    (0x1F11D, 7813, 3), (0x1F11E, 7816, 3), (0x1F11F, 7819, 3), (0x1F120, 7822, 3), (0x1F121, 7825, 3),
    (0x1F122, 7828, 3), (0x1F123, 7831, 3), (0x1F124, 7834, 3), (0x1F125, 7837, 3), (0x1F126, 7840, 3),
    (0x1F127, 7843, 3), (0x1F128, 7846, 3), (0x1F129, 7849, 3), (0x1F12A, 7852, 7), (0x1F12B, 24, 1),
    (0x1F12C, 62, 1), (0x1F12D, 7859, 2), (0x1F12E, 7861, 2), (0x1F130, 23, 1), (0x1F131, 394, 1),
    (0x1F132, 24, 1), (0x1F133, 37, 1), (0x1F134, 25, 1), (0x1F135, 510, 1), (0x1F136, 39, 1),
    (0x1F137, 41, 1), (0x1F138, 26, 1), (0x1F139, 47, 1), (0x1F13A, 49, 1), (0x1F13B, 51, 1),
    (0x1F13C, 397, 1), (0x1F13D, 27, 1), (0x1F13E, 28, 1), (0x1F13F, 400, 1), (0x1F140, 618, 1),
    (0x1F141, 62, 1), (0x1F142, 64, 1), (0x1F143, 66, 1), (0x1F144, 29, 1), (0x1F145, 511, 1),
    (0x1F146, 68, 1), (0x1F147, 512, 1), (0x1F148, 30, 1), (0x1F149, 70, 1), (0x1F14A, 7863, 2),
    (0x1F14B, 4366, 2), (0x1F14C, 7865, 2), (0x1F14D, 7867, 2), (0x1F14E, 7869, 3), (0x1F14F, 7872, 2),
    (0x1F16A, 7874, 2), (0x1F16B, 7876, 2), (0x1F16C, 7878, 2), (0x1F190, 7880, 2), (0x1F200, 7882, 6),
    (0x1F201, 7888, 6), (0x1F202, 1929, 3), (0x1F210, 1380, 3), (0x1F211, 7894, 3), (0x1F212, 7897, 3),
    (0x1F213, 1953, 3), (0x1F214, 1209, 3), (0x1F215, 7900, 3), (0x1F216, 7903, 3), (0x1F217, 2304, 3),
    (0x1F218, 7906, 3), (0x1F219, 7909, 3), (0x1F21A, 7912, 3), (0x1F21B, 5173, 3), (0x1F21C, 7915, 3),
    (0x1F21D, 7918, 3), (0x1F21E, 7921, 3), (0x1F21F, 7924, 3), (0x1F220, 7927, 3), (0x1F221, 7930, 3),
    (0x1F222, 1488, 3), (0x1F223, 7933, 3), (0x1F224, 7936, 3), (0x1F225, 7939, 3), (0x1F226, 7942, 3),
    (0x1F227, 7945, 3), (0x1F228, 7948, 3), (0x1F229, 1191, 3), (0x1F22A, 2280, 3), (0x1F22B, 7951, 3),
    (0x1F22C, 2936, 3), (0x1F22D, 2289, 3), (0x1F22E, 2939, 3), (0x1F22F, 7954, 3), (0x1F230, 1656, 3),
    (0x1F231, 7957, 3), (0x1F232, 7960, 3), (0x1F233, 7963, 3), (0x1F234, 7966, 3), (0x1F235, 7969, 3),
    (0x1F236, 2885, 3), (0x1F237, 1410, 3), (0x1F238, 7972, 3), (0x1F239, 7975, 3), (0x1F23A, 7978, 3),
    (0x1F23B, 7981, 3), (0x1F240, 7984, 9), (0x1F241, 7993, 9), (0x1F242, 8002, 9), (0x1F243, 8011, 9),
    (0x1F244, 8020, 9), (0x1F245, 8029, 9), (0x1F246, 8038, 9), (0x1F247, 8047, 9), (0x1F248, 8056, 9),
    (0x1F250, 8065, 3), (0x1F251, 8068, 3), (0x1FBF0, 578, 1), (0x1FBF1, 6, 1), (0x1FBF2, 2, 1),
    (0x1FBF3, 3, 1), (0x1FBF4, 579, 1), (0x1FBF5, 580, 1), (0x1FBF6, 581, 1), (0x1FBF7, 582, 1),
    (0x1FBF8, 583, 1), (0x1FBF9, 584, 1), (0x2F800, 8071, 3), (0x2F801, 8074, 3), (0x2F802, 8077, 3),
    (0x2F803, 8080, 4), (0x2F804, 8084, 3), (0x2F805, 5452, 3), (0x2F806, 8087, 3), (0x2F807, 8090, 3),
    (0x2F808, 8093, 3), (0x2F809, 8096, 3), (0x2F80A, 5455, 3), (0x2F80B, 8099, 3), (0x2F80C, 8102, 3),
    (0x2F80D, 8105, 4), (0x2F80E, 5458, 3), (0x2F80F, 8109, 3), (0x2F810, 8112, 3), (0x2F811, 8115, 3),
    (0x2F812, 8118, 4), (0x2F813, 8122, 3), (0x2F814, 8125, 3), (0x2F815, 7921, 3), (0x2F816, 8128, 4),
    (0x2F817, 8132, 3), (0x2F818, 8135, 3), (0x2F819, 8138, 3), (0x2F81A, 8141, 3), (0x2F81B, 5624, 3),
    (0x2F81C, 8144, 4), (0x2F81D, 1239, 3), (0x2F81E, 8148, 3), (0x2F81F, 8151, 3), (0x2F820, 8154, 3),
    (0x2F821, 8157, 3), (0x2F822, 7975, 3), (0x2F823, 8160, 3), (0x2F824, 8163, 3), (0x2F825, 5639, 3),
    (0x2F826, 5461, 3), (0x2F827, 5464, 3), (0x2F828, 5642, 3), (0x2F829, 8166, 3), (0x2F82A, 8169, 3),
    (0x2F82B, 4915, 3), (0x2F82C, 8172, 3), (0x2F82D, 5467, 3), (0x2F82E, 8175, 3), (0x2F82F, 8178, 3),
    (0x2F830, 8181, 3), (0x2F831, 8184, 3), (0x2F832, 8184, 3), (0x2F833, 8184, 3), (0x2F834, 8187, 4),
    (0x2F835, 8191, 3), (0x2F836, 8194, 3), (0x2F837, 8197, 3), (0x2F838, 8200, 4), (0x2F839, 8204, 3),
    (0x2F83A, 8207, 3), (0x2F83B, 8210, 3), (0x2F83C, 8213, 3), (0x2F83D, 8216, 3), (0x2F83E, 8219, 3),
    (0x2F83F, 8222, 3), (0x2F840, 8225, 3), (0x2F841, 8228, 3), (0x2F842, 8231, 3), (0x2F843, 8234, 3),
    (0x2F844, 8237, 3), (0x2F845, 8240, 3), (0x2F846, 8240, 3), (0x2F847, 5648, 3), (0x2F848, 8243, 3),
    (0x2F849, 8246, 3), (0x2F84A, 8249, 3), (0x2F84B, 8252, 3), (0x2F84C, 5473, 3), (0x2F84D, 8255, 3),
    (0x2F84E, 8258, 3), (0x2F84F, 8261, 3), (0x2F850, 5353, 3), (0x2F851, 8264, 3), (0x2F852, 8267, 3),
    (0x2F853, 8270, 3), (0x2F854, 8273, 3), (0x2F855, 8276, 3), (0x2F856, 8279, 3), (0x2F857, 8282, 3),
    (0x2F858, 8285, 3), (0x2F859, 8288, 4), (0x2F85A, 8292, 3), (0x2F85B, 8295, 3), (0x2F85C, 8298, 3),
    (0x2F85D, 7900, 3), (0x2F85E, 8301, 3), (0x2F85F, 8304, 3), (0x2F860, 8307, 4), (0x2F861, 8311, 4),
    (0x2F862, 8315, 3), (0x2F863, 8318, 3), (0x2F864, 8321, 3), (0x2F865, 8324, 3), (0x2F866, 8327, 3),
    (0x2F867, 8330, 3), (0x2F868, 8333, 3), (0x2F869, 8336, 3), (0x2F86A, 8339, 3), (0x2F86B, 8339, 3),
    (0x2F86C, 8342, 4), (0x2F86D, 8346, 3), (0x2F86E, 8349, 3), (0x2F86F, 4903, 3), (0x2F870, 8352, 3),
    (0x2F871, 8355, 4), (0x2F872, 8359, 3), (0x2F873, 8362, 3), (0x2F874, 8365, 3), (0x2F875, 1317, 3),
    (0x2F876, 8368, 3), (0x2F877, 8371, 3), (0x2F878, 1323, 3), (0x2F879, 8374, 3), (0x2F87A, 8377, 3),
    (0x2F87B, 8380, 4), (0x2F87C, 8384, 3), (0x2F87D, 8387, 4), (0x2F87E, 8391, 3), (0x2F87F, 8394, 3),
    (0x2F880, 8397, 3), (0x2F881, 8400, 3), (0x2F882, 8403, 3), (0x2F883, 8406, 3), (0x2F884, 8409, 3),
    (0x2F885, 8412, 3), (0x2F886, 8415, 3), (0x2F887, 8418, 3), (0x2F888, 8421, 3), (0x2F889, 8424, 4),
    (0x2F88A, 8428, 3), (0x2F88B, 8431, 3), (0x2F88C, 8434, 3), (0x2F88D, 8437, 3), (0x2F88E, 4747, 3),
    (0x2F88F, 8440, 4), (0x2F890, 1353, 3), (0x2F891, 8444, 4), (0x2F892, 8444, 4), (0x2F893, 8448, 3),
    (0x2F894, 8451, 3), (0x2F895, 8451, 3), (0x2F896, 8454, 3), (0x2F897, 8457, 4), (0x2F898, 8461, 4),
    (0x2F899, 8465, 3), (0x2F89A, 8468, 3), (0x2F89B, 8471, 3), (0x2F89C, 8474, 3), (0x2F89D, 8477, 3),
    (0x2F89E, 8480, 3), (0x2F89F, 8483, 3), (0x2F8A0, 8486, 3), (0x2F8A1, 8489, 3), (0x2F8A2, 8492, 3),
    (0x2F8A3, 5488, 3), (0x2F8A4, 8495, 4), (0x2F8A5, 8499, 3), (0x2F8A6, 8502, 3), (0x2F8A7, 8505, 3),
    (0x2F8A8, 5684, 3), (0x2F8A9, 8505, 3), (0x2F8AA, 8508, 3), (0x2F8AB, 5494, 3), (0x2F8AC, 8511, 3),
    (0x2F8AD, 8514, 3), (0x2F8AE, 8517, 3), (0x2F8AF, 8520, 3), (0x2F8B0, 5497, 3), (0x2F8B1, 4666, 3),
    (0x2F8B2, 8523, 3), (0x2F8B3, 8526, 3), (0x2F8B4, 8529, 3), (0x2F8B5, 8532, 3), (0x2F8B6, 8535, 3),
    (0x2F8B7, 8538, 3), (0x2F8B8, 8541, 4), (0x2F8B9, 8545, 3), (0x2F8BA, 8548, 3), (0x2F8BB, 8551, 3),
    (0x2F8BC, 8554, 3), (0x2F8BD, 8557, 3), (0x2F8BE, 8560, 4), (0x2F8BF, 8564, 3), (0x2F8C0, 8567, 3),
    (0x2F8C1, 8570, 3), (0x2F8C2, 8573, 3), (0x2F8C3, 8576, 3), (0x2F8C4, 8579, 3), (0x2F8C5, 8582, 3),
    (0x2F8C6, 8585, 3), (0x2F8C7, 8588, 3), (0x2F8C8, 5500, 3), (0x2F8C9, 8591, 3), (0x2F8CA, 8594, 4),
    (0x2F8CB, 8598, 3), (0x2F8CC, 8601, 3), (0x2F8CD, 8604, 3), (0x2F8CE, 8607, 3), (0x2F8CF, 5506, 3),
    (0x2F8D0, 8610, 3), (0x2F8D1, 8613, 3), (0x2F8D2, 8616, 3), (0x2F8D3, 8619, 3), (0x2F8D4, 8622, 3),
    (0x2F8D5, 8625, 3), (0x2F8D6, 8628, 3), (0x2F8D7, 8631, 3), (0x2F8D8, 4750, 3), (0x2F8D9, 5708, 3),
    (0x2F8DA, 8634, 3), (0x2F8DB, 8637, 3), (0x2F8DC, 8640, 3), (0x2F8DD, 8643, 4), (0x2F8DE, 8647, 3),
    (0x2F8DF, 8650, 3), (0x2F8E0, 8653, 3), (0x2F8E1, 8656, 3), (0x2F8E2, 5509, 3), (0x2F8E3, 8659, 4),
    (0x2F8E4, 8663, 3), (0x2F8E5, 8666, 3), (0x2F8E6, 8669, 3), (0x2F8E7, 5837, 3), (0x2F8E8, 8672, 3),
    (0x2F8E9, 8675, 3), (0x2F8EA, 8678, 3), (0x2F8EB, 8681, 3), (0x2F8EC, 8684, 4), (0x2F8ED, 8688, 3),
    (0x2F8EE, 8691, 3), (0x2F8EF, 8694, 3), (0x2F8F0, 8697, 4), (0x2F8F1, 8701, 3), (0x2F8F2, 8704, 3),
    (0x2F8F3, 8707, 3), (0x2F8F4, 8710, 3), (0x2F8F5, 4954, 3), (0x2F8F6, 8713, 3), (0x2F8F7, 8716, 4),
    (0x2F8F8, 8720, 4), (0x2F8F9, 8724, 4), (0x2F8FA, 8728, 3), (0x2F8FB, 8731, 4), (0x2F8FC, 8735, 3),
    (0x2F8FD, 8738, 3), (0x2F8FE, 8741, 3), (0x2F8FF, 8744, 3), (0x2F900, 8747, 3), (0x2F901, 5512, 3),
    (0x2F902, 5203, 3), (0x2F903, 8750, 3), (0x2F904, 8753, 3), (0x2F905, 8756, 3), (0x2F906, 8759, 4),
    (0x2F907, 8763, 3), (0x2F908, 8766, 3), (0x2F909, 8769, 3), (0x2F90A, 8772, 3), (0x2F90B, 5717, 3),
    (0x2F90C, 8775, 3), (0x2F90D, 8778, 4), (0x2F90E, 8782, 3), (0x2F90F, 8785, 3), (0x2F910, 8788, 4),
    (0x2F911, 8792, 4), (0x2F912, 8796, 3), (0x2F913, 8799, 3), (0x2F914, 5720, 3), (0x2F915, 8802, 3),
    (0x2F916, 8805, 3), (0x2F917, 8808, 3), (0x2F918, 8811, 3), (0x2F919, 8814, 3), (0x2F91A, 8817, 3),
    (0x2F91B, 8820, 4), (0x2F91C, 8824, 3), (0x2F91D, 8827, 4), (0x2F91E, 8831, 3), (0x2F91F, 8834, 4),
    (0x2F920, 8838, 3), (0x2F921, 5726, 3), (0x2F922, 8841, 3), (0x2F923, 8844, 4), (0x2F924, 8848, 3),
    (0x2F925, 8851, 3), (0x2F926, 8854, 4), (0x2F927, 8858, 4), (0x2F928, 8862, 3), (0x2F929, 8865, 3),
    (0x2F92A, 8868, 3), (0x2F92B, 8871, 3), (0x2F92C, 8874, 3), (0x2F92D, 8874, 3), (0x2F92E, 8877, 3),
    (0x2F92F, 8880, 3), (0x2F930, 5732, 3), (0x2F931, 8883, 3), (0x2F932, 8886, 3), (0x2F933, 8889, 3),
    (0x2F934, 8892, 3), (0x2F935, 8895, 4), (0x2F936, 8899, 3), (0x2F937, 8902, 4), (0x2F938, 4912, 3),
    (0x2F939, 8906, 4), (0x2F93A, 8910, 3), (0x2F93B, 8913, 4), (0x2F93C, 8917, 4), (0x2F93D, 8921, 4),
    (0x2F93E, 8925, 3), (0x2F93F, 8928, 3), (0x2F940, 5750, 3), (0x2F941, 8931, 4), (0x2F942, 8935, 4),
    (0x2F943, 8939, 4), (0x2F944, 8943, 4), (0x2F945, 8947, 3), (0x2F946, 8950, 3), (0x2F947, 8950, 3),
    (0x2F948, 5753, 3), (0x2F949, 5843, 3), (0x2F94A, 8953, 3), (0x2F94B, 8956, 3), (0x2F94C, 8959, 3),
    (0x2F94D, 8962, 4), (0x2F94E, 8966, 3), (0x2F94F, 4801, 3), (0x2F950, 5759, 3), (0x2F951, 8969, 3),
    (0x2F952, 8972, 4), (0x2F953, 5542, 3), (0x2F954, 8976, 4), (0x2F955, 8980, 4), (0x2F956, 5413, 3),
    (0x2F957, 8984, 3), (0x2F958, 8987, 3), (0x2F959, 5551, 3), (0x2F95A, 8990, 3), (0x2F95B, 8993, 3),
    (0x2F95C, 8996, 4), (0x2F95D, 9000, 4), (0x2F95E, 9000, 4), (0x2F95F, 9004, 3), (0x2F960, 9007, 3),
    (0x2F961, 9010, 4), (0x2F962, 9014, 3), (0x2F963, 9017, 3), (0x2F964, 9020, 3), (0x2F965, 9023, 4),
    (0x2F966, 9027, 3), (0x2F967, 9030, 3), (0x2F968, 9033, 3), (0x2F969, 9036, 3), (0x2F96A, 9039, 3),
    (0x2F96B, 9042, 4), (0x2F96C, 9046, 3), (0x2F96D, 9049, 3), (0x2F96E, 9052, 3), (0x2F96F, 9055, 3),
    (0x2F970, 9058, 3), (0x2F971, 9061, 3), (0x2F972, 9064, 4), (0x2F973, 9068, 4), (0x2F974, 9072, 3),
    (0x2F975, 9075, 4), (0x2F976, 9079, 3), (0x2F977, 9082, 4), (0x2F978, 9086, 3), (0x2F979, 9089, 3),
    (0x2F97A, 5569, 3), (0x2F97B, 9092, 4), (0x2F97C, 9096, 4), (0x2F97D, 9100, 3), (0x2F97E, 9103, 4),
    (0x2F97F, 9107, 3), (0x2F980, 9110, 4), (0x2F981, 9114, 3), (0x2F982, 9117, 3), (0x2F983, 9120, 3),
    (0x2F984, 9123, 3), (0x2F985, 9126, 3), (0x2F986, 9129, 3), (0x2F987, 9132, 4), (0x2F988, 9136, 4),
    (0x2F989, 9140, 4), (0x2F98A, 9144, 4), (0x2F98B, 8448, 3), (0x2F98C, 9148, 3), (0x2F98D, 9151, 3),
    (0x2F98E, 9154, 3), (0x2F98F, 9157, 3), (0x2F990, 9160, 3), (0x2F991, 9163, 3), (0x2F992, 9166, 3),
    (0x2F993, 9169, 3), (0x2F994, 9172, 3), (0x2F995, 9175, 3), (0x2F996, 9178, 3), (0x2F997, 9181, 4),
    (0x2F998, 4963, 3), (0x2F999, 9185, 3), (0x2F99A, 9188, 3), (0x2F99B, 9191, 3), (0x2F99C, 9194, 3),
    (0x2F99D, 9197, 3), (0x2F99E, 9200, 3), (0x2F99F, 5578, 3), (0x2F9A0, 9203, 3), (0x2F9A1, 9206, 3),
    (0x2F9A2, 9209, 3), (0x2F9A3, 9212, 3), (0x2F9A4, 9215, 4), (0x2F9A5, 9219, 4), (0x2F9A6, 9223, 4),
    (0x2F9A7, 9227, 3), (0x2F9A8, 9230, 3), (0x2F9A9, 9233, 3), (0x2F9AA, 9236, 3), (0x2F9AB, 9239, 4),
    (0x2F9AC, 9243, 3), (0x2F9AD, 9246, 4), (0x2F9AE, 9250, 3), (0x2F9AF, 9253, 3), (0x2F9B0, 9256, 4),
    (0x2F9B1, 9260, 4), (0x2F9B2, 9264, 3), (0x2F9B3, 9267, 3), (0x2F9B4, 4786, 3), (0x2F9B5, 9270, 3),
    (0x2F9B6, 9273, 3), (0x2F9B7, 9276, 3), (0x2F9B8, 9279, 3), (0x2F9B9, 9282, 3), (0x2F9BA, 9285, 3),
    (0x2F9BB, 5780, 3), (0x2F9BC, 9288, 3), (0x2F9BD, 9291, 3), (0x2F9BE, 9294, 3), (0x2F9BF, 9297, 3),
    (0x2F9C0, 9300, 3), (0x2F9C1, 9303, 3), (0x2F9C2, 9306, 3), (0x2F9C3, 9309, 3), (0x2F9C4, 1623, 3),
    (0x2F9C5, 9312, 4), (0x2F9C6, 9316, 3), (0x2F9C7, 9319, 3), (0x2F9C8, 9322, 3), (0x2F9C9, 9325, 3),
    (0x2F9CA, 9328, 3), (0x2F9CB, 9331, 4), (0x2F9CC, 9335, 4), (0x2F9CD, 9339, 3), (0x2F9CE, 9342, 3),
    (0x2F9CF, 9345, 3), (0x2F9D0, 5795, 3), (0x2F9D1, 5798, 3), (0x2F9D2, 1644, 3), (0x2F9D3, 9348, 4),
    (0x2F9D4, 9352, 3), (0x2F9D5, 9355, 3), (0x2F9D6, 9358, 3), (0x2F9D7, 9361, 3), (0x2F9D8, 9364, 4),
    (0x2F9D9, 9368, 4), (0x2F9DA, 9372, 3), (0x2F9DB, 9375, 3), (0x2F9DC, 9378, 3), (0x2F9DD, 9381, 4),
    (0x2F9DE, 9385, 3), (0x2F9DF, 5801, 3), (0x2F9E0, 9388, 4), (0x2F9E1, 9392, 4), (0x2F9E2, 9396, 3),
    (0x2F9E3, 9399, 3), (0x2F9E4, 9402, 3), (0x2F9E5, 9405, 4), (0x2F9E6, 9409, 3), (0x2F9E7, 9412, 3),
    (0x2F9E8, 9415, 3), (0x2F9E9, 9418, 3), (0x2F9EA, 9421, 3), (0x2F9EB, 9424, 3), (0x2F9EC, 9427, 3),
    (0x2F9ED, 9430, 4), (0x2F9EE, 9434, 3), (0x2F9EF, 9437, 3), (0x2F9F0, 9440, 3), (0x2F9F1, 9443, 4),
    (0x2F9F2, 9447, 3), (0x2F9F3, 9450, 3), (0x2F9F4, 9453, 3), (0x2F9F5, 9456, 3), (0x2F9F6, 9459, 4),
    (0x2F9F7, 9463, 4), (0x2F9F8, 9467, 3), (0x2F9F9, 9470, 3), (0x2F9FA, 9473, 3), (0x2F9FB, 9476, 4),
    (0x2F9FC, 9480, 3), (0x2F9FD, 9483, 4), (0x2F9FE, 5819, 3), (0x2F9FF, 5819, 3), (0x2FA00, 9487, 3),
    (0x2FA01, 9490, 4), (0x2FA02, 9494, 3), (0x2FA03, 9497, 3), (0x2FA04, 9500, 3), (0x2FA05, 9503, 3),
    (0x2FA06, 9506, 3), (0x2FA07, 9509, 3), (0x2FA08, 9512, 3), (0x2FA09, 9515, 4), (0x2FA0A, 5822, 3),
    (0x2FA0B, 9519, 3), (0x2FA0C, 9522, 3), (0x2FA0D, 9525, 3), (0x2FA0E, 9528, 3), (0x2FA0F, 9531, 3),
    (0x2FA10, 9534, 4), (0x2FA11, 9538, 3), (0x2FA12, 9541, 4), (0x2FA13, 9545, 4), (0x2FA14, 9549, 4),
    (0x2FA15, 1788, 3), (0x2FA16, 9553, 3), (0x2FA17, 1800, 3), (0x2FA18, 9556, 3), (0x2FA19, 9559, 3),
    (0x2FA1A, 9562, 3), (0x2FA1B, 9565, 3), (0x2FA1C, 1815, 3), (0x2FA1D, 9568, 4),
];

#[inline]
fn is_unicode_mark(cp: u32) -> bool {
    UNICODE_MARK_RANGES
        .binary_search_by(|&(lo, hi)| {
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// Exact DeepSeek-V4.1 Engram normalizer matching `inference/engram.py`:
/// `NFKC -> NFD -> StripAccents(Mn|Mc|Me) -> Lowercase -> Replace([ \t\r\n]+, " ") -> Strip (preserving single " ")`.
pub fn engram_normalize_token(text: &str) -> String {
    let mut decomp = String::with_capacity(text.len());
    for ch in text.chars() {
        let cp = ch as u32;
        if cp < 0x80 {
            decomp.push(ch);
            continue;
        }
        if is_unicode_mark(cp) {
            continue;
        }
        if (0xAC00..=0xD7A3).contains(&cp) {
            let s_idx = cp - 0xAC00;
            let l = 0x1100 + s_idx / 588;
            let v = 0x1161 + (s_idx % 588) / 28;
            let t = s_idx % 28;
            if let Some(c) = char::from_u32(l) { decomp.push(c); }
            if let Some(c) = char::from_u32(v) { decomp.push(c); }
            if t > 0 {
                if let Some(c) = char::from_u32(0x11A7 + t) { decomp.push(c); }
            }
            continue;
        }
        if let Ok(idx) = UNICODE_NFKC_MAP.binary_search_by_key(&cp, |&(k, _, _)| k) {
            let (_, off, ln) = UNICODE_NFKC_MAP[idx];
            let s = &UNICODE_NFKC_POOL[off as usize..(off as usize + ln as usize)];
            decomp.push_str(s);
        } else {
            decomp.push(ch);
        }
    }
    let lowered = decomp.to_lowercase();
    let mut norm = String::with_capacity(lowered.len());
    let mut prev_sp = false;
    for ch in lowered.chars() {
        if matches!(ch, ' ' | '\t' | '\r' | '\n') {
            if !prev_sp {
                norm.push(' ');
                prev_sp = true;
            }
        } else {
            prev_sp = false;
            norm.push(ch);
        }
    }
    let trimmed = if norm == " " {
        " ".to_string()
    } else {
        norm.trim().to_string()
    };
    if trimmed.is_empty() {
        text.to_string()
    } else {
        trimmed
    }
}


/// Wave J-N1 (Lean 4 Spark Theorem 33.1): Single scatter-gather direct read request for `UringDirectBatchReader`.
#[derive(Clone, Copy)]
pub struct UringReadOp {
    pub shard_idx: usize,
    pub file_offset: u64,
    pub dst_ptr: usize,
    pub len: usize,
}

#[cfg(target_os = "linux")]
mod uring_impl {
    use super::*;
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicU32, Ordering};

    const SYS_IO_URING_SETUP: isize = 425;
    const SYS_IO_URING_ENTER: isize = 426;
    const IORING_OP_READ: u8 = 22;
    const IORING_ENTER_GETEVENTS: u32 = 1;
    const IORING_FEAT_SINGLE_MMAP: u32 = 1;
    const IORING_SETUP_COOP_TASKRUN: u32 = 1 << 8;
    const IORING_SETUP_SINGLE_ISSUER: u32 = 1 << 12;
    const IORING_SETUP_DEFER_TASKRUN: u32 = 1 << 13;
    const IORING_OFF_SQ_RING: i64 = 0;
    const IORING_OFF_CQ_RING: i64 = 0x0800_0000;
    const IORING_OFF_SQES: i64 = 0x1000_0000;
    const PROT_RW: i32 = 0x3;
    const MAP_SHARED_POPULATE: i32 = 0x01 | 0x8000;
    const EINTR: i32 = 4;
    const SLOT_BYTES: usize = 8192;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoSqringOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        flags: u32,
        dropped: u32,
        array: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoCqringOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        overflow: u32,
        cqes: u32,
        flags: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringParams {
        sq_entries: u32,
        cq_entries: u32,
        flags: u32,
        sq_thread_cpu: u32,
        sq_thread_idle: u32,
        features: u32,
        wq_fd: u32,
        resv: [u32; 3],
        sq_off: IoSqringOffsets,
        cq_off: IoCqringOffsets,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringSqe {
        opcode: u8,
        flags: u8,
        ioprio: u16,
        fd: i32,
        off: u64,
        addr: u64,
        len: u32,
        rw_flags: u32,
        user_data: u64,
        buf_index: u16,
        personality: u16,
        splice_fd_in: i32,
        addr3: u64,
        pad2: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringCqe {
        user_data: u64,
        res: i32,
        flags: u32,
    }

    const _: () = assert!(std::mem::size_of::<IoUringParams>() == 120);
    const _: () = assert!(std::mem::size_of::<IoUringSqe>() == 64);
    const _: () = assert!(std::mem::size_of::<IoUringCqe>() == 16);

    extern "C" {
        fn syscall(num: isize, ...) -> isize;
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn close(fd: i32) -> i32;
        fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> i32;
        fn free(ptr: *mut c_void);
        fn __errno_location() -> *mut i32;
    }

    /// Wave J-N1 (Lean 4 Spark Theorem 33.1): Zero-dependency Linux `io_uring + O_DIRECT` batch reader!
    /// Submits up to `qd = 128` 4K-aligned unbuffered NVMe reads per `io_uring_enter` syscall with `0 B`
    /// Linux page-cache growth (`155.9 us` for 48 Engram decode reads, `25.6 ms` for 24,000 8K prefill reads!).
    pub struct UringDirectBatchReader {
        ring_fd: i32,
        sq_ptr: *mut u8,
        sq_sz: usize,
        cq_ptr: *mut u8,
        cq_sz: usize,
        single_mmap: bool,
        sqes: *mut IoUringSqe,
        sqes_sz: usize,
        sq_tail: *const AtomicU32,
        sq_mask: u32,
        sq_arr: *mut u32,
        cq_head: *const AtomicU32,
        cq_tail: *const AtomicU32,
        cq_mask: u32,
        cqes: *const IoUringCqe,
        bounce: *mut u8,
        qd: usize,
        free_slots: Vec<usize>,
        slot_meta: Vec<(usize, usize, usize)>,
        direct_list: Vec<(usize, i32, u64, usize, usize)>,
    }

    unsafe impl Send for UringDirectBatchReader {}

    impl UringDirectBatchReader {
        pub fn new(entries: u32) -> Option<Self> {
            // Wave J-X3: Prefer zero-IPI Linux 6.1+ single-issuer deferred taskrun, with clean fallback.
            let mut p = IoUringParams {
                flags: IORING_SETUP_COOP_TASKRUN | IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN,
                ..IoUringParams::default()
            };
            let mut ring_fd = unsafe { syscall(SYS_IO_URING_SETUP, entries as usize, &mut p as *mut IoUringParams) } as i32;
            if ring_fd < 0 {
                p = IoUringParams::default();
                ring_fd = unsafe { syscall(SYS_IO_URING_SETUP, entries as usize, &mut p as *mut IoUringParams) } as i32;
            }
            if ring_fd < 0 {
                return None;
            }
            let mut sq_sz = p.sq_off.array as usize + p.sq_entries as usize * std::mem::size_of::<u32>();
            let mut cq_sz = p.cq_off.cqes as usize + p.cq_entries as usize * std::mem::size_of::<IoUringCqe>();
            let single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
            if single_mmap {
                let m = sq_sz.max(cq_sz);
                sq_sz = m;
                cq_sz = m;
            }
            let map_failed = usize::MAX as *mut c_void;
            let sq_raw = unsafe {
                mmap(std::ptr::null_mut(), sq_sz, PROT_RW, MAP_SHARED_POPULATE, ring_fd, IORING_OFF_SQ_RING)
            };
            if sq_raw == map_failed {
                unsafe { close(ring_fd); }
                return None;
            }
            let cq_raw = if single_mmap {
                sq_raw
            } else {
                let r = unsafe {
                    mmap(std::ptr::null_mut(), cq_sz, PROT_RW, MAP_SHARED_POPULATE, ring_fd, IORING_OFF_CQ_RING)
                };
                if r == map_failed {
                    unsafe {
                        munmap(sq_raw, sq_sz);
                        close(ring_fd);
                    }
                    return None;
                }
                r
            };
            let sqes_sz = p.sq_entries as usize * std::mem::size_of::<IoUringSqe>();
            let sqes_raw = unsafe {
                mmap(std::ptr::null_mut(), sqes_sz, PROT_RW, MAP_SHARED_POPULATE, ring_fd, IORING_OFF_SQES)
            };
            if sqes_raw == map_failed {
                unsafe {
                    if !single_mmap {
                        munmap(cq_raw, cq_sz);
                    }
                    munmap(sq_raw, sq_sz);
                    close(ring_fd);
                }
                return None;
            }
            // Wave J-P2 (Lean 4 Spark Theorem 35.2): Allow QD up to 512 so 8-token Engram bursts
            // (`8 * 24 * 2 = 384 <= 512` ops) complete in ONE single `io_uring_enter` batch!
            let qd = (p.sq_entries as usize / 2).clamp(16, 512);
            let mut bounce_raw: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { posix_memalign(&mut bounce_raw, 4096, qd * SLOT_BYTES) };
            if rc != 0 || bounce_raw.is_null() {
                unsafe {
                    munmap(sqes_raw, sqes_sz);
                    if !single_mmap {
                        munmap(cq_raw, cq_sz);
                    }
                    munmap(sq_raw, sq_sz);
                    close(ring_fd);
                }
                return None;
            }
            let sq_ptr = sq_raw as *mut u8;
            let cq_ptr = cq_raw as *mut u8;
            let (sq_tail, sq_mask, sq_arr, cq_head, cq_tail, cq_mask, cqes) = unsafe {
                (
                    sq_ptr.add(p.sq_off.tail as usize) as *const AtomicU32,
                    *(sq_ptr.add(p.sq_off.ring_mask as usize) as *const u32),
                    sq_ptr.add(p.sq_off.array as usize) as *mut u32,
                    cq_ptr.add(p.cq_off.head as usize) as *const AtomicU32,
                    cq_ptr.add(p.cq_off.tail as usize) as *const AtomicU32,
                    *(cq_ptr.add(p.cq_off.ring_mask as usize) as *const u32),
                    cq_ptr.add(p.cq_off.cqes as usize) as *const IoUringCqe,
                )
            };
            Some(Self {
                ring_fd,
                sq_ptr,
                sq_sz,
                cq_ptr,
                cq_sz,
                single_mmap,
                sqes: sqes_raw as *mut IoUringSqe,
                sqes_sz,
                sq_tail,
                sq_mask,
                sq_arr,
                cq_head,
                cq_tail,
                cq_mask,
                cqes,
                bounce: bounce_raw as *mut u8,
                qd,
                free_slots: (0..qd).collect(),
                slot_meta: vec![(0, 0, 0); qd],
                direct_list: Vec::with_capacity(256),
            })
        }

        pub fn read_batch(&mut self, store: &DirectShardStore, ops: &[UringReadOp]) -> Result<(), FormatError> {
            if ops.is_empty() {
                return Ok(());
            }
            self.direct_list.clear();
            for (oi, op) in ops.iter().enumerate() {
                if op.len == 0 {
                    continue;
                }
                if op.len <= 4096 {
                    if let Some(fd) = store.direct_fd(op.shard_idx) {
                        let a_off = op.file_offset & !4095u64;
                        let head_skip = (op.file_offset - a_off) as usize;
                        let a_len = (head_skip + op.len + 4095) & !4095usize;
                        let flen = store.file_len(op.shard_idx);
                        if a_len <= SLOT_BYTES && a_off.saturating_add(a_len as u64) <= flen {
                            self.direct_list.push((oi, fd, a_off, head_skip, a_len));
                            continue;
                        }
                    }
                }
                let dst = unsafe { std::slice::from_raw_parts_mut(op.dst_ptr as *mut u8, op.len) };
                store.read_lane_at(op.shard_idx, 0, op.file_offset, dst)?;
            }
            let total = self.direct_list.len();
            if total == 0 {
                return Ok(());
            }
            self.free_slots.clear();
            for s in (0..self.qd).rev() {
                self.free_slots.push(s);
            }
            let mut issued = 0usize;
            let mut done = 0usize;
            let mut inflight = 0usize;
            let mut first_err: Option<i32> = None;
            while done < total {
                let mut sub = 0u32;
                while issued < total && !self.free_slots.is_empty() {
                    let slot = self.free_slots.pop().unwrap();
                    let (oi, fd, a_off, head_skip, a_len) = self.direct_list[issued];
                    let op = &ops[oi];
                    self.slot_meta[slot] = (oi, head_skip, op.len);
                    unsafe {
                        let t = (*self.sq_tail).load(Ordering::Relaxed);
                        let idx = (t & self.sq_mask) as usize;
                        let sqe = &mut *self.sqes.add(idx);
                        *sqe = IoUringSqe {
                            opcode: IORING_OP_READ,
                            flags: 0,
                            ioprio: 0,
                            fd,
                            off: a_off,
                            addr: self.bounce.add(slot * SLOT_BYTES) as u64,
                            len: a_len as u32,
                            rw_flags: 0,
                            user_data: slot as u64,
                            buf_index: 0,
                            personality: 0,
                            splice_fd_in: 0,
                            addr3: 0,
                            pad2: 0,
                        };
                        *self.sq_arr.add(idx) = idx as u32;
                        (*self.sq_tail).store(t.wrapping_add(1), Ordering::Release);
                    }
                    issued += 1;
                    inflight += 1;
                    sub += 1;
                }
                let want = if issued == total {
                    inflight as u32
                } else {
                    (self.qd / 4).max(1).min(inflight) as u32
                };
                loop {
                    let rc = unsafe {
                        syscall(
                            SYS_IO_URING_ENTER,
                            self.ring_fd as usize,
                            sub as usize,
                            want as usize,
                            IORING_ENTER_GETEVENTS as usize,
                            0usize,
                            0usize,
                        )
                    };
                    if rc >= 0 {
                        break;
                    }
                    let err = unsafe { *__errno_location() };
                    if err == EINTR {
                        sub = 0;
                        continue;
                    }
                    return Err(FormatError::Io(std::io::Error::from_raw_os_error(err)));
                }
                unsafe {
                    let mut h = (*self.cq_head).load(Ordering::Relaxed);
                    let ct = (*self.cq_tail).load(Ordering::Acquire);
                    while h != ct {
                        let cqe = &*self.cqes.add((h & self.cq_mask) as usize);
                        let slot = cqe.user_data as usize;
                        let (oi, head_skip, len) = self.slot_meta[slot];
                        if cqe.res < (head_skip + len) as i32 {
                            if first_err.is_none() {
                                first_err = Some(if cqe.res < 0 { -cqe.res } else { 5 });
                            }
                        } else {
                            let src = self.bounce.add(slot * SLOT_BYTES + head_skip);
                            let dst = ops[oi].dst_ptr as *mut u8;
                            std::ptr::copy_nonoverlapping(src, dst, len);
                        }
                        self.free_slots.push(slot);
                        h = h.wrapping_add(1);
                        done += 1;
                        inflight -= 1;
                    }
                    (*self.cq_head).store(h, Ordering::Release);
                }
            }
            if let Some(code) = first_err {
                return Err(FormatError::Io(std::io::Error::from_raw_os_error(code)));
            }
            Ok(())
        }
    }

    impl Drop for UringDirectBatchReader {
        fn drop(&mut self) {
            unsafe {
                free(self.bounce as *mut c_void);
                munmap(self.sqes as *mut c_void, self.sqes_sz);
                if !self.single_mmap {
                    munmap(self.cq_ptr as *mut c_void, self.cq_sz);
                }
                munmap(self.sq_ptr as *mut c_void, self.sq_sz);
                close(self.ring_fd);
            }
        }
    }
}

#[cfg(target_os = "linux")]
pub use uring_impl::UringDirectBatchReader;

#[cfg(not(target_os = "linux"))]
pub struct UringDirectBatchReader;

#[cfg(not(target_os = "linux"))]
impl UringDirectBatchReader {
    pub fn new(_entries: u32) -> Option<Self> {
        None
    }

    pub fn read_batch(&mut self, store: &DirectShardStore, ops: &[UringReadOp]) -> Result<(), FormatError> {
        for op in ops {
            if op.len > 0 {
                let dst = unsafe { std::slice::from_raw_parts_mut(op.dst_ptr as *mut u8, op.len) };
                store.read_lane_at(op.shard_idx, 0, op.file_offset, dst)?;
            }
        }
        Ok(())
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

    #[test]
    fn simd_hadamard_and_exl3_chunk128_match_reference_and_k1_eq_k8_bit_exact() {
        // 1. Verify SIMD H_128 matches scalar reference
        let mut a: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.37).sin() * 2.5).collect();
        let mut b = a.clone();
        hadamard_128_chunks_inplace(&mut a);
        hadamard_128_chunks_inplace_fast(&mut b);
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!((x - y).abs() < 1e-5, "H128 fast mismatch at {i}: {x} vs {y}");
        }

        // 2. Verify exl3_mul1_chunk128_matmat_cpu across int + half-int bitrates and M=1,6,8!
        let k_blocks = 16usize; // in_dim = 256
        let n_blocks = 16usize; // out_dim = 256 (test nb_start = 8)
        let in_dim = k_blocks * 16;
        let nb_start = 8usize;
        let mut x_rot = vec![0.0f32; 8 * in_dim];
        let mut st = 0x1234_5678_9ABC_DEF0u64;
        for v in &mut x_rot {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = (((st >> 40) as f32) / (1u32 << 24) as f32) * 2.0 - 1.0;
        }
        round_f32_to_f16_inplace(&mut x_rot);

        for packed_u16 in [24usize, 32, 40, 48, 56, 64] {
            let plan = Exl3TileBitPlan::new(packed_u16);
            let n_u16 = k_blocks * n_blocks * packed_u16;
            let mut tr_bytes = vec![0u8; n_u16 * 2];
            for i in 0..n_u16 {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = (st >> 48) as u16;
                tr_bytes[2 * i] = (v & 0xFF) as u8;
                tr_bytes[2 * i + 1] = (v >> 8) as u8;
            }

            let mut out_scalar = vec![0.0f32; 8 * 128];
            exl3_mul1_chunk128_scalar(
                &tr_bytes,
                &x_rot,
                &mut out_scalar,
                k_blocks,
                n_blocks,
                nb_start,
                &plan,
                8,
            );
            let mut out_m8 = vec![0.0f32; 8 * 128];
            exl3_mul1_chunk128_matmat_cpu(
                &tr_bytes,
                &x_rot,
                &mut out_m8,
                k_blocks,
                n_blocks,
                nb_start,
                &plan,
                8,
            );
            let mut out_m6 = vec![0.0f32; 6 * 128];
            exl3_mul1_chunk128_matmat_cpu(
                &tr_bytes,
                &x_rot[..6 * in_dim],
                &mut out_m6,
                k_blocks,
                n_blocks,
                nb_start,
                &plan,
                6,
            );

            // Check accuracy vs exact scalar reference (f32 algebraic decode matches f16-rounded
            // scalar within < 5e-3, cos > 0.99999) AND exact 0-ULP K1 == K8 identity!
            let mut max_diff = 0.0f32;
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for i in 0..8 * 128 {
                let d = (out_m8[i] - out_scalar[i]).abs();
                if d > max_diff {
                    max_diff = d;
                }
                dot += (out_m8[i] as f64) * (out_scalar[i] as f64);
                na += (out_m8[i] as f64).powi(2);
                nb += (out_scalar[i] as f64).powi(2);
            }
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
            assert!(
                max_diff < 1e-2 && cos > 0.999999,
                "packed_u16={packed_u16} max_diff={max_diff} cos={cos}"
            );
            for m in 0..8usize {
                let mut out_m1 = vec![0.0f32; 128];
                exl3_mul1_chunk128_matmat_cpu(
                    &tr_bytes,
                    &x_rot[m * in_dim..(m + 1) * in_dim],
                    &mut out_m1,
                    k_blocks,
                    n_blocks,
                    nb_start,
                    &plan,
                    1,
                );
                for c in 0..128 {
                    assert_eq!(
                        out_m1[c].to_bits(),
                        out_m8[m * 128 + c].to_bits(),
                        "0-ULP K1 vs K8 mismatch at packed_u16={packed_u16} m={m} c={c}"
                    );
                    if m < 6 {
                        assert_eq!(
                            out_m1[c].to_bits(),
                            out_m6[m * 128 + c].to_bits(),
                            "0-ULP K1 vs K6 mismatch at packed_u16={packed_u16} m={m} c={c}"
                        );
                    }
                }
            }
            // Verify linear-streaming `exl3_mul1_strip_matmat_cpu` matches `chunk128` 0-ULP bit-for-bit!
            let out_dim = n_blocks * 16;
            let mut out_strip8 = vec![0.0f32; 8 * out_dim];
            exl3_mul1_strip_matmat_cpu(&tr_bytes, &x_rot, &mut out_strip8, out_dim, k_blocks, n_blocks, 0, n_blocks, &plan, 8);
            for m in 0..8usize {
                for c in 0..128 {
                    assert_eq!(
                        out_strip8[m * out_dim + nb_start * 16 + c].to_bits(),
                        out_m8[m * 128 + c].to_bits(),
                        "0-ULP strip vs chunk128 mismatch at packed_u16={packed_u16} m={m} c={c}"
                    );
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_i14_strip_matches_exact_reference_0ulp_all_bitrates() {
        if !(std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c"))
        {
            return;
        }
        let k_blocks = 32usize; // in_dim = 512 (b_q = 2 -> tests multi-block accumulation!)
        let n_blocks = 16usize; // out_dim = 256 (tests nb_start = 8 and full strip)
        let in_dim = k_blocks * 16;
        let out_dim = n_blocks * 16;
        let mut x_rot = vec![0.0f32; 8 * in_dim];
        let mut st = 0xCAFE_BABE_1357_2468u64;
        for v in &mut x_rot {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = (((st >> 40) as f32) / (1u32 << 24) as f32) * 3.0 - 1.5;
        }
        round_f32_to_f16_inplace(&mut x_rot);

        // Scalar exact EXACT-I14 reference (exact same math as GPU `ptx_dsv41_exact.rs`)
        let k_inv = f16_to_f32(0x1EEEu16);
        let k_bias = f16_to_f32(0xC931u16);
        let c0 = 1024.0f32 * k_inv + k_bias;
        let n_blk = k_blocks / 2;
        let b_q = k_blocks / 16;
        let mut q_ref = vec![0i32; 8 * n_blk * 32];
        let mut sc_ref = vec![0.0f32; 8 * n_blk];
        let mut xsum_ref = [0.0f32; 8];
        for m in 0..8usize {
            let mut s_tot = 0.0f32;
            for q in 0..8usize {
                let mut xs_q = 0.0f32;
                for b in (q * b_q)..((q + 1) * b_q) {
                    let (sc, qsum_f) = unsafe {
                        quantize_x32_i14_scalar(
                            x_rot.as_ptr().add(m * in_dim + b * 32),
                            q_ref.as_mut_ptr().add((m * n_blk + b) * 32),
                        )
                    };
                    let mut q_avx2 = [0i32; 32];
                    let (sc2, qsum2) = unsafe {
                        quantize_x32_i14_avx2(
                            x_rot.as_ptr().add(m * in_dim + b * 32),
                            q_avx2.as_mut_ptr(),
                        )
                    };
                    assert_eq!(sc.to_bits(), sc2.to_bits(), "quantize sc mismatch m={m} b={b}");
                    assert_eq!(qsum_f.to_bits(), qsum2.to_bits(), "quantize qsum mismatch m={m} b={b}");
                    assert_eq!(&q_ref[(m * n_blk + b) * 32..(m * n_blk + b + 1) * 32], &q_avx2[..]);
                    sc_ref[m * n_blk + b] = sc;
                    xs_q = qsum_f.mul_add(sc, xs_q);
                }
                s_tot += xs_q;
            }
            xsum_ref[m] = s_tot * c0;
        }

        for packed_u16 in [16usize, 24, 32, 40, 48, 56, 64] {
            let plan = Exl3TileBitPlan::new(packed_u16);
            let tile_bytes = packed_u16 * 2;
            let n_u16 = k_blocks * n_blocks * packed_u16;
            let mut tr_bytes = vec![0u8; n_u16 * 2];
            for i in 0..n_u16 {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = (st >> 48) as u16;
                tr_bytes[2 * i] = (v & 0xFF) as u8;
                tr_bytes[2 * i + 1] = (v >> 8) as u8;
            }

            // Build exact scalar `EXACT-I14` output using exact decoded `w_int in [0..=1020]`
            let mut y_ref = vec![0.0f32; 8 * out_dim];
            let mut tile_u16 = [0u16; 64];
            let mut w_int = [0i32; 256];
            for nb in 0..n_blocks {
                let mut tot = [[0.0f32; 16]; 8];
                for q in 0..8usize {
                    let mut acc = [[0.0f32; 16]; 8];
                    for b in (q * b_q)..((q + 1) * b_q) {
                        let mut iacc = [[0i32; 16]; 8];
                        for kh in 0..2usize {
                            let kb = b * 2 + kh;
                            let off = (kb * n_blocks + nb) * tile_bytes;
                            for i in 0..packed_u16 {
                                tile_u16[i] = u16::from_le_bytes([tr_bytes[off + 2 * i], tr_bytes[off + 2 * i + 1]]);
                            }
                            let words = packed_u16 / 2;
                            let mut w32 = [0u32; 32];
                            for wi in 0..words {
                                w32[wi] = (tile_u16[2 * wi] as u32) | ((tile_u16[2 * wi + 1] as u32) << 16);
                            }
                            for g in 0..4usize {
                                for c in 0..8usize {
                                    let idx = g * 8 + c;
                                    let p01 = ((w32[plan.i0[idx] as usize] as u64) << 32) | (w32[plan.i1[idx] as usize] as u64);
                                    let p12 = ((w32[plan.i1[idx] as usize] as u64) << 32) | (w32[plan.i2[idx] as usize] as u64);
                                    let sh = plan.s[idx] as u32;
                                    let mut vh = ((p01 << sh) >> 32) as u32;
                                    let mut vl = ((p12 << sh) >> 32) as u32;
                                    let rows = [g * 2, g * 2 + 1, g * 2 + 8, g * 2 + 9];
                                    for step in 0..8usize {
                                        let cw = (vh >> 16) as u32;
                                        let prod = cw.wrapping_mul(EXL3_MUL1_MULT);
                                        let bsum = ((prod & 0xFF)
                                            + ((prod >> 8) & 0xFF)
                                            + ((prod >> 16) & 0xFF)
                                            + ((prod >> 24) & 0xFF)) as i32;
                                        let r = rows[step & 3];
                                        let col = if step < 4 { c } else { c + 8 };
                                        w_int[r * 16 + col] = bsum;
                                        let s = if (step & 1) == 0 { plan.r9 } else { plan.r8 };
                                        vh = (vh << s) | (vl >> (32 - s));
                                        vl <<= s;
                                    }
                                }
                            }
                            for m in 0..8usize {
                                let qbase = (m * n_blk + b) * 32 + kh * 16;
                                for r in 0..16usize {
                                    let qv = q_ref[qbase + r];
                                    for c in 0..16usize {
                                        iacc[m][c] += qv * w_int[r * 16 + c];
                                    }
                                }
                            }
                        }
                        for m in 0..8usize {
                            let sc = sc_ref[m * n_blk + b];
                            for c in 0..16usize {
                                acc[m][c] = (iacc[m][c] as f32).mul_add(sc, acc[m][c]);
                            }
                        }
                    }
                    for m in 0..8usize {
                        for c in 0..16usize {
                            tot[m][c] += acc[m][c];
                        }
                    }
                }
                for m in 0..8usize {
                    for c in 0..16usize {
                        y_ref[m * out_dim + nb * 16 + c] = tot[m][c].mul_add(k_inv, xsum_ref[m]);
                    }
                }
            }

            // Test AVX2 EXACT-I14 strip directly across M=1, M=6, M=8 (full strip AND nb_start=8 sub-strip!)
            for batch_m in [1usize, 6, 8] {
                let mut y_avx2 = vec![0.0f32; batch_m * out_dim];
                unsafe {
                    exl3_mul1_strip_avx2_i14_dispatch(
                        tr_bytes.as_ptr(),
                        x_rot.as_ptr(),
                        y_avx2.as_mut_ptr(),
                        out_dim,
                        k_blocks,
                        n_blocks,
                        0,
                        n_blocks,
                        &plan,
                        batch_m,
                    );
                }
                for m in 0..batch_m {
                    for c in 0..out_dim {
                        assert_eq!(
                            y_avx2[m * out_dim + c].to_bits(),
                            y_ref[m * out_dim + c].to_bits(),
                            "AVX2 EXACT-I14 mismatch packed_u16={packed_u16} M={batch_m} m={m} c={c}: got={} ref={}",
                            y_avx2[m * out_dim + c],
                            y_ref[m * out_dim + c]
                        );
                    }
                }
                // Sub-strip at nb_start=8, nb_count=8 (chunk128 layout)
                let mut y_sub = vec![0.0f32; batch_m * 128];
                unsafe {
                    exl3_mul1_strip_avx2_i14_dispatch(
                        tr_bytes.as_ptr(),
                        x_rot.as_ptr(),
                        y_sub.as_mut_ptr(),
                        128,
                        k_blocks,
                        n_blocks,
                        8,
                        8,
                        &plan,
                        batch_m,
                    );
                }
                for m in 0..batch_m {
                    for c in 0..128 {
                        assert_eq!(
                            y_sub[m * 128 + c].to_bits(),
                            y_ref[m * out_dim + 128 + c].to_bits(),
                            "AVX2 EXACT-I14 sub-strip mismatch packed_u16={packed_u16} M={batch_m} m={m} c={c}"
                        );
                    }
                }
                // If this host ALSO has AVX-512 VNNI, assert 0-ULP identity against AVX-512 VNNI too!
                if std::is_x86_feature_detected!("avx512f")
                    && std::is_x86_feature_detected!("avx512bw")
                    && std::is_x86_feature_detected!("avx512vbmi2")
                    && std::is_x86_feature_detected!("avx512vnni")
                {
                    let mut y_512 = vec![0.0f32; batch_m * out_dim];
                    unsafe {
                        exl3_mul1_strip_avx512_vbmi2_vnni_dispatch(
                            tr_bytes.as_ptr(),
                            x_rot.as_ptr(),
                            y_512.as_mut_ptr(),
                            out_dim,
                            k_blocks,
                            n_blocks,
                            0,
                            n_blocks,
                            &plan,
                            batch_m,
                        );
                    }
                    for m in 0..batch_m {
                        for c in 0..out_dim {
                            assert_eq!(
                                y_avx2[m * out_dim + c].to_bits(),
                                y_512[m * out_dim + c].to_bits(),
                                "AVX2 vs AVX-512 VNNI 0-ULP mismatch packed_u16={packed_u16} M={batch_m} m={m} c={c}"
                            );
                        }
                    }
                }
            }
            // Verify big-M (`batch_m = 17` and `batch_m = 32`) 0-ULP bit-for-bit against `M = 1`!
            let mut x_big = vec![0.0f32; 32 * in_dim];
            for m in 0..32usize {
                x_big[m * in_dim..(m + 1) * in_dim].copy_from_slice(&x_rot[(m & 7) * in_dim..((m & 7) + 1) * in_dim]);
            }
            for big_m in [17usize, 32] {
                let mut y_big = vec![0.0f32; big_m * out_dim];
                unsafe {
                    exl3_mul1_strip_avx2_i14_dispatch(
                        tr_bytes.as_ptr(),
                        x_big.as_ptr(),
                        y_big.as_mut_ptr(),
                        out_dim,
                        k_blocks,
                        n_blocks,
                        0,
                        n_blocks,
                        &plan,
                        big_m,
                    );
                }
                for m in 0..big_m {
                    for c in 0..out_dim {
                        assert_eq!(
                            y_big[m * out_dim + c].to_bits(),
                            y_ref[(m & 7) * out_dim + c].to_bits(),
                            "AVX2 bigm mismatch packed_u16={packed_u16} M={big_m} m={m} c={c}"
                        );
                    }
                }
                if std::is_x86_feature_detected!("avx512f")
                    && std::is_x86_feature_detected!("avx512bw")
                    && std::is_x86_feature_detected!("avx512vbmi2")
                    && std::is_x86_feature_detected!("avx512vnni")
                {
                    let mut y_big512 = vec![0.0f32; big_m * out_dim];
                    unsafe {
                        exl3_mul1_strip_avx512_vbmi2_vnni_dispatch(
                            tr_bytes.as_ptr(),
                            x_big.as_ptr(),
                            y_big512.as_mut_ptr(),
                            out_dim,
                            k_blocks,
                            n_blocks,
                            0,
                            n_blocks,
                            &plan,
                            big_m,
                        );
                    }
                    for m in 0..big_m {
                        for c in 0..out_dim {
                            assert_eq!(
                                y_big512[m * out_dim + c].to_bits(),
                                y_ref[(m & 7) * out_dim + c].to_bits(),
                                "AVX512 bigm mismatch packed_u16={packed_u16} M={big_m} m={m} c={c}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn exact_qsplit_0ulp_parity_all_bitrates_and_m() {
        let k_blocks = 32usize;
        let n_blocks = 24usize;
        let in_dim = k_blocks * 16;
        let out_dim = n_blocks * 16;
        let n_blk = k_blocks / 2;
        let qp_stride = n_blk * 16;
        let x: Vec<f32> = (0..8 * in_dim)
            .map(|i| ((i as f32) * 0.037).sin() * 0.7 - 0.12)
            .collect();
        let mut sc = vec![0.0f32; 8 * n_blk];
        let mut qp = vec![0i32; 8 * qp_stride];
        let mut xs = vec![0.0f32; 8];
        unsafe {
            exl3_quantize_x_i14_pairs_raw(
                x.as_ptr(),
                sc.as_mut_ptr(),
                n_blk,
                qp.as_mut_ptr(),
                qp_stride,
                xs.as_mut_ptr(),
                k_blocks,
                8,
            );
        }
        for &packed_u16 in &[16usize, 24, 32, 40, 48, 56, 64] {
            if !exl3_cpu_supports_qsplit(packed_u16) {
                continue;
            }
            let plan = Exl3TileBitPlan::new(packed_u16);
            let tr_len = k_blocks * n_blocks * packed_u16 * 2;
            let tr: Vec<u8> = (0..tr_len)
                .map(|i| ((i.wrapping_mul(131) ^ (packed_u16 * 37)) & 0xFF) as u8)
                .collect();
            for &batch_m in &[1usize, 2, 3, 4, 5, 8] {
                let mut y_ref = vec![0.0f32; batch_m * out_dim];
                let mut q_buf = vec![0.0f32; 8 * 8 * out_dim];
                let mut y_qs = vec![0.0f32; batch_m * out_dim];
                unsafe {
                    exl3_mul1_strip_preq_matmat_cpu_raw(
                        &tr,
                        &x[..batch_m * in_dim],
                        sc.as_ptr(),
                        n_blk,
                        qp.as_ptr(),
                        qp_stride,
                        xs.as_ptr(),
                        y_ref.as_mut_ptr(),
                        out_dim,
                        k_blocks,
                        n_blocks,
                        0,
                        n_blocks,
                        &plan,
                        batch_m,
                    );
                    for q in 0..8usize {
                        // Exercise BOTH full-width AND 2-strip split (`0..8`, `8..24`)!
                        for &(ns, nc) in &[(0usize, 8usize), (8usize, 16usize)] {
                            let ok = exl3_mul1_strip_preq_qslice_cpu_raw(
                                &tr,
                                sc.as_ptr(),
                                n_blk,
                                qp.as_ptr(),
                                qp_stride,
                                q_buf.as_mut_ptr().add(q * 8 * out_dim),
                                out_dim,
                                k_blocks,
                                n_blocks,
                                ns,
                                nc,
                                &plan,
                                batch_m,
                                q,
                            );
                            assert!(ok, "qslice unexpectedly returned false for packed={packed_u16}");
                        }
                    }
                    for m in 0..batch_m {
                        exl3_reduce_q8_finalize_f32(
                            q_buf.as_ptr().add(m * out_dim),
                            8 * out_dim,
                            y_qs.as_mut_ptr().add(m * out_dim),
                            out_dim,
                            xs[m],
                        );
                    }
                }
                for m in 0..batch_m {
                    for c in 0..out_dim {
                        assert_eq!(
                            y_qs[m * out_dim + c].to_bits(),
                            y_ref[m * out_dim + c].to_bits(),
                            "Q-Split 0-ULP mismatch packed={packed_u16} M={batch_m} m={m} c={c}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn exact_swiglu_and_unscaled_had128_parity() {
        for i in -200..=200 {
            let g = i as f32 * 0.08f32;
            let u = (i as f32 * 0.11f32).sin() * 14.0f32;
            let got = dsv41_clamped_swiglu_f32(g, u, 10.0);
            let gc = g.min(10.0);
            let uc = u.clamp(-10.0, 10.0);
            let ref_v = (gc / (1.0f32 + (-gc).clamp(-87.0, 87.0).exp())) * uc;
            let err = (got - ref_v).abs();
            assert!(
                err <= 1e-5 * ref_v.abs().max(1.0),
                "g={g} u={u} got={got} ref={ref_v} err={err}"
            );
        }
        let mut a = vec![0.0f32; 256];
        for (i, v) in a.iter_mut().enumerate() {
            *v = ((i as f32 * 0.37).sin()) * 2.5 - 0.1;
        }
        let mut b = a.clone();
        hadamard_128_chunks_inplace_fast(&mut a);
        hadamard_128_chunks_inplace_unscaled_fast(&mut b);
        for i in 0..256 {
            assert_eq!(a[i].to_bits(), (b[i] * HAD128_RSCALE).to_bits(), "idx={i}");
        }
    }

    #[test]
    fn bench_exl3_cpu_gbps() {
        if std::env::var("COCOON_BENCH_EXL3_CPU").ok().as_deref() != Some("1") {
            return;
        }
        let n_threads = std::env::var("COCOON_BENCH_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(16);
        let dram_mode = std::env::var("COCOON_BENCH_DRAM").ok().as_deref() == Some("1");
        let k_blocks = 320usize; // 5120
        let n_blocks = 144usize; // 2304 (18 chunks of 128)
        let in_dim = k_blocks * 16;
        let out_dim = n_blocks * 16;
        let x_rot = vec![0.125f32; in_dim];
        for (label, packed_u16) in [("2.0bpw", 32usize), ("2.5bpw", 40usize), ("3.0bpw", 48usize)] {
            let plan = Exl3TileBitPlan::new(packed_u16);
            let mat_bytes = k_blocks * n_blocks * packed_u16 * 2;
            let n_mats = if dram_mode { 128usize } else { 8usize };
            let iters = if dram_mode { 4usize } else { 64usize };
            let mats: Vec<Vec<u8>> = (0..n_mats)
                .map(|mi| (0..mat_bytes).map(|i| ((i.wrapping_mul(31) ^ (mi * 17)) & 0xFF) as u8).collect())
                .collect();
            for mode in ["chunk128", "strip144"] {
                let next_task = std::sync::atomic::AtomicUsize::new(0);
                let chunks_per_mat = if mode == "chunk128" { n_blocks / 8 } else { 1 };
                let total_tasks = iters * n_mats * chunks_per_mat;
                let t0 = std::time::Instant::now();
                std::thread::scope(|s| {
                    for _ in 0..n_threads {
                        let nt = &next_task;
                        let ms = &mats;
                        let xr = &x_rot;
                        let pl = &plan;
                        s.spawn(move || {
                            let mut y = vec![0.0f32; out_dim];
                            loop {
                                let tid = nt.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if tid >= total_tasks {
                                    break;
                                }
                                let mat_idx = (tid / chunks_per_mat) % n_mats;
                                if mode == "chunk128" {
                                    let ch = tid % chunks_per_mat;
                                    exl3_mul1_chunk128_matmat_cpu(
                                        &ms[mat_idx],
                                        xr,
                                        &mut y[..128],
                                        k_blocks,
                                        n_blocks,
                                        ch * 8,
                                        pl,
                                        1,
                                    );
                                } else {
                                    exl3_mul1_strip_matmat_cpu(
                                        &ms[mat_idx],
                                        xr,
                                        &mut y,
                                        out_dim,
                                        k_blocks,
                                        n_blocks,
                                        0,
                                        n_blocks,
                                        pl,
                                        1,
                                    );
                                }
                                std::hint::black_box(y[0]);
                            }
                        });
                    }
                });
                let dt = t0.elapsed().as_secs_f64();
                let total_gb = (iters * n_mats * mat_bytes) as f64 / 1e9;
                println!(
                    "[bench_exl3_cpu_gbps] {mode:8} {label} ({n_threads}T, {} MB pool): {:.2} GB/s ({:.3} ms/5120x2304)",
                    (n_mats * mat_bytes) / (1024 * 1024),
                    total_gb / dt,
                    (dt * 1000.0) / (iters * n_mats) as f64
                );
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_uring_direct_batch_reader_parity() {
        let dir = std::env::temp_dir().join(format!("cocoon_uring_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join("model-00001-of-00001.safetensors");
        let payload_len = 256 * 1024usize;
        let hdr = format!(
            r#"{{"t":{{"dtype":"U8","shape":[{}],"data_offsets":[0,{}]}}}}"#,
            payload_len, payload_len
        );
        let mut file_bytes = Vec::with_capacity(8 + hdr.len() + payload_len);
        file_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(hdr.as_bytes());
        for i in 0..payload_len {
            file_bytes.push(((i.wrapping_mul(131) ^ (i >> 7)) & 0xFF) as u8);
        }
        std::fs::write(&p, &file_bytes).unwrap();
        let store = DirectShardStore::open_files(std::slice::from_ref(&p)).unwrap();
        let mut reader = match UringDirectBatchReader::new(64) {
            Some(r) => r,
            None => {
                let _ = std::fs::remove_dir_all(&dir);
                return;
            }
        };
        let offsets = [8usize, 4090, 4095, 4096, 8185, 65530, 131071, 200000];
        let lens = [8usize, 256, 256, 256, 300, 1024, 256, 8];
        let mut bufs: Vec<Vec<u8>> = lens.iter().map(|&l| vec![0u8; l]).collect();
        let ops: Vec<UringReadOp> = offsets
            .iter()
            .zip(lens.iter())
            .enumerate()
            .map(|(i, (&off, &len))| UringReadOp {
                shard_idx: 0,
                file_offset: off as u64,
                dst_ptr: bufs[i].as_mut_ptr() as usize,
                len,
            })
            .collect();
        reader.read_batch(&store, &ops).unwrap();
        for (i, (&off, &len)) in offsets.iter().zip(lens.iter()).enumerate() {
            assert_eq!(&bufs[i][..], &file_bytes[off..off + len], "uring parity mismatch at op {i}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
