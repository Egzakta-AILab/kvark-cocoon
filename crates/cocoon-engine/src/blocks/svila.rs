//! Svila: exact tiered KV for the full-attention (QSA) layers.
//!
//! The model's own sparse index decides which history a token may read (512 blocks of 4 tokens per
//! layer), so the KV store does not have to live in VRAM. Svila keeps the complete K/V history in
//! pinned host memory and owns ONE VRAM buffer with two lives:
//!
//! * prefill: a window that holds one layer at a time. Real traces show that a 2K-token prefill
//!   chunk touches 45-85% of the whole history, so caching cannot help there. The next layer is
//!   streamed in while the layers in between (three DeltaNet layers plus their experts) compute.
//! * decode: the same bytes are split into a per-layer cache of 4-token blocks. Misses are copied
//!   from host memory by the GPU itself, inside the captured CUDA graph, without a CPU round trip.
//!
//! Exactness: the attention kernels are Cocoon's own and stay untouched. Only the addresses change:
//! the selected block ids are rewritten to cache slots in the same order, so every floating-point
//! operation happens on the same bytes in the same order.
//!
//! Hardened from the standalone prototype:
//! - PTX kernels live in `cocoon_nv::ptx_svila` and `cocoon_nv::ptx_svila_scan` (covered by CI
//!   `check_ptxas_all.py` and Rule 5 `ptx_module_hashes`).
//! - Pinned host buffers are owned per engine instance via `ClaimedHostKv` -> `Svila` (zero
//!   process-global `static Mutex` leaks); `Svila::destroy()` releases all VRAM, modules, stream,
//!   events, and pinned host allocations cleanly on `Qwen4Engine::drop`.
//! - Formally verified in `proofs/svila_tiered_kv_safety.lean`.

use cocoon_core::BackendError;
use cocoon_nv::driver::{CuDevicePtr, CuEvent, CuFunction, CuModule, CuStream, CudaDriver, PinnedHostBuf};
use cocoon_nv::CocoonNvBackend;
use std::cell::RefCell;
use std::ffi::c_void;

pub const PAGE_TOK: usize = 64;
pub const ROW: usize = 512; // FP8 K (or V) bytes per token: 2 KV heads x 256
pub const SC: usize = 8; // f32 scale per KV head
pub const PAGE_BYTES: usize = PAGE_TOK * 2 * (ROW + SC);
/// Smallest useful decode cache: 6,656 blocks (26,624 tokens) per layer.
pub const MIN_HOT_PAGES: usize = 416;
/// Below this position every block is selected by definition and the id list is not used by the kernel.
pub const DENSE_POS: usize = 2052;
/// Survivors kept per row in parallel selector (`svila_sel_*`).
pub const CAP: u32 = 16_384;
/// Below this many blocks Cocoon's single-group selector is faster.
pub const SEL_MIN: u32 = 16_384;
/// Prefix-cache snapshots kept on small cards when Svila is active.
pub const PREFIX_SLOTS: usize = 2;
/// Rows per tile of the guided selector and survivors kept per row.
pub const GUIDED_ROWS: usize = 256;
pub const GUIDED_CAP: u32 = 4096;
/// Stratified sample rank target matching `RANK = 80` in `ptx_svila_scan.rs`.
pub const GUIDED_RANK: usize = 80;
/// Maximum concurrent multi-user batch size admitted by Svila (`B > 1`, formally verified in
/// `proofs/svila_batched_chunked_rope_safety.lean`).
pub const MAX_SVILA_BATCH: usize = 8;
/// Chunk granularity (tokens) for lazy zero-VRAM `ChunkedRopeTable` materialization
/// (reclaims exact `256 MiB` VRAM at `1M` sequence length).
pub const ROPE_CHUNK_TOK: usize = 16_384;

/// Opt-in switch: with `COCOON_SVILA` / `HIVE_SVILA` unset every code path is identical to stock.
#[inline]
pub fn enabled() -> bool {
    cocoon_nv::svila_mode() >= 2
}

#[inline]
pub fn direct_only() -> bool {
    cocoon_nv::svila_mode() == 2
}

/// Releases the double-booked single-stream KV that long-context boots allocate and later free.
#[inline]
pub fn no_double_booking() -> bool {
    cocoon_nv::svila_mode() >= 1
}

/// Pure helper determining whether zero-VRAM lazy `ChunkedRopeTable` should be used.
/// Completely inert when both `SVILA` and `CHUNKED_ROPE` are unset.
#[inline]
pub fn parse_chunked_rope_enabled(svila_mode: u8, max_seq: usize, explicit_val: Option<&str>) -> bool {
    match explicit_val {
        Some("1") | Some("true") | Some("TRUE") => true,
        Some("0") | Some("false") | Some("FALSE") => false,
        _ => svila_mode >= 1 && max_seq >= 65_536,
    }
}

/// Process-level `HIVE_CHUNKED_ROPE` / `COCOON_CHUNKED_ROPE` (or automatic under Svila `>= 64K`).
#[inline]
pub fn chunked_rope_enabled(max_seq: usize) -> bool {
    let explicit = std::env::var("HIVE_CHUNKED_ROPE")
        .ok()
        .or_else(|| std::env::var("COCOON_CHUNKED_ROPE").ok());
    parse_chunked_rope_enabled(cocoon_nv::svila_mode(), max_seq, explicit.as_deref())
}

/// Pure helper sizing the safe Svila batch cap (`B >= 1`).
/// Preserves `B = 1` default on `< 10 GiB` cards unless explicitly requested, and unlocks up to
/// `MAX_SVILA_BATCH` (`8`) concurrent users on `>= 10 GiB` workstation/datacenter GPUs.
pub fn svila_max_batch_cap_from(
    tot_vram: usize,
    base_hard_cap: usize,
    req_max_batch: usize,
    env_svila_max_batch: Option<usize>,
) -> usize {
    let upper = base_hard_cap.clamp(1, MAX_SVILA_BATCH);
    if let Some(ov) = env_svila_max_batch.filter(|&v| v > 0) {
        return ov.clamp(1, upper);
    }
    if req_max_batch > 1 {
        return req_max_batch.clamp(1, upper);
    }
    if tot_vram > 0 && tot_vram < 10 * 1024 * 1024 * 1024 {
        1
    } else {
        upper
    }
}

pub fn svila_max_batch_cap(tot_vram: usize, base_hard_cap: usize, req_max_batch: usize) -> usize {
    let env_ov = cocoon_nv::svila_env_var("_MAX_BATCH").and_then(|v| v.parse::<usize>().ok());
    svila_max_batch_cap_from(tot_vram, base_hard_cap, req_max_batch, env_ov)
}

#[derive(Clone, Copy, Debug)]
pub struct Host {
    pub cpu: *mut u8,
    pub dev: CuDevicePtr,
}

// SAFETY: pointers refer to `PinnedHostBuf` allocations owned alongside them in `ClaimedHostKv`/`Svila`,
// with cross-thread / GPU ordering enforced by CUDA streams.
unsafe impl Send for Host {}

/// Instance-owned pinned host KV memory claimed at load time before expert pool sizing.
/// Dropping `ClaimedHostKv` (or `Svila` after transfer) releases all pinned host RAM cleanly.
pub struct ClaimedHostKv {
    pages: usize,
    layers: Vec<[Host; 4]>,
    bufs: Vec<PinnedHostBuf>,
}

impl ClaimedHostKv {
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    pub fn pages(&self) -> usize {
        self.pages
    }

    /// Take ownership of host layer descriptors and backing pinned buffers when `pages` matches.
    pub fn take_if_matching(&mut self, pages: usize) -> Option<(Vec<[Host; 4]>, Vec<PinnedHostBuf>)> {
        if self.pages != pages || self.layers.is_empty() {
            return None;
        }
        Some((std::mem::take(&mut self.layers), std::mem::take(&mut self.bufs)))
    }
}

/// Claims GPU-visible pinned host KV for as many of the `nf` full-attention layers as the driver
/// can map. Windows caps GPU-visible pinned memory at roughly 40% of RAM; layers beyond that stay
/// in VRAM and are accounted for explicitly in `batch_prepare_with_cap`.
pub fn claim_host(nv: &CocoonNvBackend, max_tok: usize, nf: usize) -> ClaimedHostKv {
    let pages = max_tok.div_ceil(PAGE_TOK);
    let mut layers: Vec<[Host; 4]> = Vec::new();
    let mut bufs: Vec<PinnedHostBuf> = Vec::new();
    for _ in 0..nf {
        let mut layer_bufs: Vec<PinnedHostBuf> = Vec::with_capacity(4);
        let mut layer_hosts: Vec<Host> = Vec::with_capacity(4);
        let mut ok = true;
        for unit in [ROW, ROW, SC, SC] {
            let bytes = pages * PAGE_TOK * unit;
            match nv.drv.alloc_pinned_host_mapped(bytes) {
                Ok(mut b) if b.dev_ptr() != 0 => {
                    let h = Host {
                        cpu: b.as_mut_ptr() as *mut u8,
                        dev: b.dev_ptr(),
                    };
                    layer_hosts.push(h);
                    layer_bufs.push(b);
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            if let Ok(arr) = <[Host; 4]>::try_from(layer_hosts) {
                layers.push(arr);
                bufs.extend(layer_bufs);
                continue;
            }
        }
        // Any partial `layer_bufs` drop immediately here, releasing pinned memory cleanly.
        break;
    }
    ClaimedHostKv { pages, layers, bufs }
}

/// VRAM of one full-attention layer that could not be tiered to host memory.
pub fn resident_layer_bytes(max_tok: usize) -> usize {
    max_tok.div_ceil(PAGE_TOK) * PAGE_BYTES
}

/// Exact per-block VRAM bytes in `batch_prepare_with_cap` when `fit <= n_full` main QSA layers are
/// tiered to host memory and `has_mtp_kv` allocates an additional full KV layer in VRAM.
/// Formally verified in `proofs/svila_tiered_kv_safety.lean::partial_fit_accounts_all_vram_kv`.
pub fn eff_kv_blk_bytes(
    n_full: usize,
    fit: usize,
    has_mtp_kv: bool,
    qsa_blk_bytes_one: usize,
    kv_pair_blk_bytes_one: usize,
) -> usize {
    let clamped_fit = fit.min(n_full);
    let mtp_layers = if has_mtp_kv { 1 } else { 0 };
    let total_qsa_layers = n_full + mtp_layers;
    let vram_kv_layers = (n_full - clamped_fit) + mtp_layers;
    total_qsa_layers * qsa_blk_bytes_one + vram_kv_layers * kv_pair_blk_bytes_one
}

/// Pure hot-page count required per layer so `m * 512 < hot_pages * 16` for every `m <= max_verify_m`.
/// Matches `MIN_HOT_PAGES` (`416`) identically when `max_verify_m <= 8` (`B = 1`).
/// Formally verified in `proofs/svila_batched_chunked_rope_safety.lean::svila_batched_decode_misses_fit_cache`.
#[inline]
pub fn want_hot_pages_batched(max_verify_m: usize) -> usize {
    MIN_HOT_PAGES.max(max_verify_m.saturating_mul(32).saturating_add(32))
}

/// Pure dual-life VRAM buffer sizing for multi-user Svila (`slot_alloc = max_batch + 1`,
/// covering `0..=dummy_sid`). Guarantees:
/// - 1-layer logical prefill window (`max_seq_tok * 2 * (ROW + SC)`),
/// - per-layer decode cache with `hot_pages >= want_hot_pages_batched(max_verify_m)` plus
///   `slot_alloc` disjoint per-slot tail pages (`lp = hot_pages + slot_alloc`),
/// - `region >= (slot_alloc + 1) * PAGE_BYTES` even under tiny `_HOT_MIB` overrides.
pub fn buf_bytes_batched(
    max_seq_tok: usize,
    nf: usize,
    slot_alloc: usize,
    max_verify_m: usize,
    hot_mib_override: Option<usize>,
) -> usize {
    let nf = nf.max(1);
    let slot_alloc = slot_alloc.max(1);
    let want_hot_pages = want_hot_pages_batched(max_verify_m);
    let min_floor = nf * ((slot_alloc + 1) * PAGE_BYTES + 4096);
    let hot = hot_mib_override.map(|m| m << 20);
    let want_hot = hot.unwrap_or(nf * (want_hot_pages + slot_alloc) * PAGE_BYTES + nf * 4096);
    (max_seq_tok * 2 * (ROW + SC)).max(want_hot).max(min_floor)
}

/// Single-stream dual-life VRAM buffer sizing (`slot_alloc = 1, max_verify_m = 8`); preserved for
/// backward compatibility with existing callers and unit tests.
pub fn buf_bytes_with_override(max_tok: usize, nf: usize, hot_mib_override: Option<usize>) -> usize {
    let nf = nf.max(1);
    let min_floor = nf * (2 * PAGE_BYTES + 4096);
    let hot = hot_mib_override.map(|m| m << 20);
    let want_hot = hot.unwrap_or(nf * (MIN_HOT_PAGES + 1) * PAGE_BYTES);
    (max_tok * 2 * (ROW + SC)).max(want_hot).max(min_floor)
}

fn buf_bytes(max_seq_tok: usize, nf: usize, slot_alloc: usize, max_verify_m: usize) -> usize {
    let hot = cocoon_nv::svila_env_var("_HOT_MIB").and_then(|v| v.parse::<usize>().ok());
    if slot_alloc <= 1 && max_verify_m <= 8 {
        buf_bytes_with_override(max_seq_tok, nf, hot)
    } else {
        buf_bytes_batched(max_seq_tok, nf, slot_alloc, max_verify_m, hot)
    }
}

/// VRAM that multi-user Svila needs for `max_seq_tok` per-sequence tokens, `pool_tok` pooled host
/// tokens across `slot_alloc` slots, and `nf` tiered layers (without the block index).
pub fn vram_bytes_batched(
    max_seq_tok: usize,
    pool_tok: usize,
    nf: usize,
    slot_alloc: usize,
    max_verify_m: usize,
) -> usize {
    if direct_only() || nf == 0 {
        return 0;
    }
    let win_tok = max_seq_tok.div_ceil(PAGE_TOK) * PAGE_TOK;
    let map_tok = pool_tok.max(max_seq_tok).div_ceil(PAGE_TOK) * PAGE_TOK;
    buf_bytes(win_tok, nf, slot_alloc, max_verify_m)
        + nf * (map_tok + 64)
        + 2 * nf * 128 * 1024
        + 28 * 1024 * 1024
        + GUIDED_ROWS * max_seq_tok.div_ceil(128) * 4
        + slot_alloc * (max_seq_tok.div_ceil(PAGE_TOK) * 8 + 16_384)
}

/// VRAM that Svila needs for `max_tok` tokens of context and `nf` tiered layers (single-stream helper).
pub fn vram_bytes(max_tok: usize, nf: usize) -> usize {
    if direct_only() || nf == 0 {
        return 0;
    }
    buf_bytes(max_tok.div_ceil(PAGE_TOK) * PAGE_TOK, nf, 1, 8)
        + nf * (max_tok + 64)
        + 2 * nf * 128 * 1024
        + 28 * 1024 * 1024
        + GUIDED_ROWS * max_tok.div_ceil(128) * 4
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Life {
    Idle,
    /// Window holds logical pages covering `[0, .2)` of slot `.0`, full-attention layer `.1`.
    Window(usize, usize, usize),
    Cache,
}

/// Scratch of the exact parallel top-k (`svila_sel_*`), sized for 64 query rows.
struct Select {
    on: bool,
    f: [CuFunction; 5],
    hist: CuDevicePtr,
    cut: CuDevicePtr,
    cnt: CuDevicePtr,
    cs: CuDevicePtr,
    ci: CuDevicePtr,
    tmp: CuDevicePtr,
    pa: CuDevicePtr,
    pb: CuDevicePtr,
    thr: CuDevicePtr,
}

/// One-pass exact top-k for prefill (`ptx_svila_scan.rs`).
struct Guided {
    on: bool,
    f: [CuFunction; 6],
    thr: CuDevicePtr,
    cnt: CuDevicePtr,
    dir: CuDevicePtr,
    list: CuDevicePtr,
    tmp: CuDevicePtr,
    out: CuDevicePtr,
    pa: CuDevicePtr,
    pb: CuDevicePtr,
    stat: CuDevicePtr,
    words: u32,
}

pub struct Svila {
    nf: usize,
    host: Vec<[Host; 4]>, // K, V, K scale, V scale per layer (indexed by physical pool page)
    host_bufs: Vec<PinnedHostBuf>,
    win: [CuDevicePtr; 4], // 1-layer logical prefill window (`max_blocks_per_seq` pages)
    hot: Vec<[CuDevicePtr; 4]>,
    d_ctl: CuDevicePtr,
    d_map: CuDevicePtr,
    map_stride: usize,
    d_owner: CuDevicePtr,
    d_stamp: CuDevicePtr,
    d_miss: CuDevicePtr,
    d_slot: CuDevicePtr,
    pub d_topk_hot: CuDevicePtr,
    pub d_table: CuDevicePtr,
    pub d_win_table: CuDevicePtr,
    table_stride: u32,
    max_blocks_per_seq: usize,
    slot_alloc: usize,
    hot_pages: u32,
    slots: u32,
    age: u32,
    v0: u32,
    nb4: u32,
    mod_svila: Option<CuModule>,
    mod_svila_scan: Option<CuModule>,
    owned_vram: Vec<CuDevicePtr>,
    f: [CuFunction; 5],
    sel: Select,
    gd: Guided,
    copy: CuStream,
    ev_in: CuEvent,
    ev_use: CuEvent,
    life: RefCell<Life>,
    direct: RefCell<Option<bool>>,
    destroyed: bool,
}

// SAFETY: raw pointers refer to `host_bufs` owned by `Svila` and VRAM allocations owned by `owned_vram`;
// access is ordered by CUDA streams.
unsafe impl Send for Svila {}

impl Svila {
    pub fn new(
        nv: &CocoonNvBackend,
        host: Vec<[Host; 4]>,
        host_bufs: Vec<PinnedHostBuf>,
        num_pool_pages: usize,
        max_blocks_per_seq: usize,
        slot_alloc: usize,
        max_verify_m: usize,
    ) -> Result<Self, BackendError> {
        let nf = host.len();
        if nf == 0 {
            return Err(BackendError::Shape("svila: cannot initialize with 0 tiered layers".into()));
        }
        let slot_alloc = slot_alloc.max(1);
        let max_blocks_per_seq = max_blocks_per_seq.max(1);
        let mut owned_vram: Vec<CuDevicePtr> = Vec::with_capacity(28);
        let mut mod_svila: Option<CuModule> = None;
        let mut mod_svila_scan: Option<CuModule> = None;
        let mut copy_opt: Option<CuStream> = None;
        let mut ev_in_opt: Option<CuEvent> = None;
        let mut ev_use_opt: Option<CuEvent> = None;

        let init_res = (|| -> Result<Self, BackendError> {
            fn track_alloc(
                nv: &CocoonNvBackend,
                owned: &mut Vec<CuDevicePtr>,
                bytes: usize,
            ) -> Result<CuDevicePtr, BackendError> {
                let p = nv.drv.alloc(bytes)?;
                owned.push(p);
                Ok(p)
            }
            fn track_upload<T>(
                nv: &CocoonNvBackend,
                owned: &mut Vec<CuDevicePtr>,
                data: &[T],
            ) -> Result<CuDevicePtr, BackendError> {
                let p = nv.drv.upload(data)?;
                owned.push(p);
                Ok(p)
            }

            let win_tok = max_blocks_per_seq * PAGE_TOK;
            let pool_tok = num_pool_pages * PAGE_TOK;
            let bytes = buf_bytes(win_tok, nf, slot_alloc, max_verify_m);
            let w = track_alloc(nv, &mut owned_vram, bytes)?;
            let wt = win_tok as u64;
            let win = [w, w + wt * 512, w + wt * 1024, w + wt * 1032];
            // Second life: per layer (`hot_pages + slot_alloc` pages), where pages `0..hot_pages`
            // are the shared VRAM decode cache and page `hot_pages + sid` is slot `sid`'s disjoint tail page.
            let region = bytes / nf / 4096 * 4096;
            let lp = region / PAGE_BYTES;
            if lp <= slot_alloc {
                return Err(BackendError::Shape(format!(
                    "svila: VRAM region too small for decode cache + {slot_alloc} per-slot tail pages (lp={lp})"
                )));
            }
            let hot_pages = lp - slot_alloc;
            let hot = (0..nf)
                .map(|l| {
                    let b = w + (l * region) as u64;
                    let p = (lp * PAGE_TOK) as u64;
                    [b, b + p * 512, b + p * 1024, b + p * 1032]
                })
                .collect();
            let slots = (hot_pages * 16) as u32;
            let nb4 = (num_pool_pages * 16) as u32;
            let map_stride = pool_tok; // 4 bytes per physical 4-token block (`num_pool_pages * 16 * 4`)
            let d_map = track_alloc(nv, &mut owned_vram, nf * map_stride)?;
            let d_owner = track_upload(nv, &mut owned_vram, &vec![u32::MAX; nf * slots as usize])?;
            let d_stamp = track_alloc(nv, &mut owned_vram, nf * slots as usize * 4)?;
            let d_miss = track_alloc(nv, &mut owned_vram, nf * 32768 * 4)?;
            let d_slot = track_alloc(nv, &mut owned_vram, nf * 32768 * 4)?;
            let d_ctl = track_alloc(nv, &mut owned_vram, nf * 32)?;
            let d_topk_hot = track_alloc(nv, &mut owned_vram, 64 * 512 * 4)?;

            // Batched 2D virtual page table `[slot_alloc][max_blocks_per_seq + hot_pages]`:
            // - logical pages `0..max_blocks_per_seq` resolve to slot `sid`'s dedicated tail page `hot_pages + sid`
            // - virtual cache pages `max_blocks_per_seq..table_stride` resolve to shared hot pages `0..hot_pages`.
            // Formally proved in `proofs/svila_batched_chunked_rope_safety.lean::svila_batched_vtable_cache_and_tail_disjoint`.
            let table_stride_usize = max_blocks_per_seq + hot_pages;
            let mut table = Vec::with_capacity(slot_alloc * table_stride_usize);
            for sid in 0..slot_alloc {
                let tail_page = (hot_pages + sid) as u32;
                table.extend(std::iter::repeat_n(tail_page, max_blocks_per_seq));
                table.extend(0..hot_pages as u32);
            }
            let d_table = track_upload(nv, &mut owned_vram, &table)?;

            // Identity logical-page window block table `[slot_alloc][max_blocks_per_seq]` for prefill:
            // allows the 1-layer prefill window to stay sized to `max_seq` even when `num_pool_pages > max_blocks_per_seq`.
            let mut win_table = Vec::with_capacity(slot_alloc * max_blocks_per_seq);
            for _ in 0..slot_alloc {
                win_table.extend(0..max_blocks_per_seq as u32);
            }
            let d_win_table = track_upload(nv, &mut owned_vram, &win_table)?;

            let m = nv.drv.load_ptx(cocoon_nv::ptx_svila::PTX_SVILA_SRC)?;
            mod_svila = Some(m);
            let mut f = [CuFunction::null(); 5];
            for (i, n) in ["svila_begin", "svila_probe", "svila_assign", "svila_copy", "svila_remap"]
                .iter()
                .enumerate()
            {
                f[i] = nv.drv.get_function(m, n)?;
            }
            let g = |n: &str| nv.drv.get_function(m, n);
            let hist = track_upload(nv, &mut owned_vram, &vec![0u32; 64 * 256])?;
            let sel = Select {
                on: cocoon_nv::svila_env_var("_SELECT").as_deref() != Some("0"),
                f: [
                    g("svila_sel_hist")?,
                    g("svila_sel_cut")?,
                    g("svila_sel_count")?,
                    g("svila_sel_compact")?,
                    g("svila_sel_map")?,
                ],
                hist,
                cut: track_alloc(nv, &mut owned_vram, 64 * 4)?,
                cnt: track_alloc(nv, &mut owned_vram, 64 * 512 * 4)?,
                cs: track_alloc(nv, &mut owned_vram, 64 * CAP as usize * 4)?,
                ci: track_alloc(nv, &mut owned_vram, 64 * CAP as usize * 4)?,
                tmp: track_alloc(nv, &mut owned_vram, 64 * 512 * 4)?,
                pa: track_alloc(nv, &mut owned_vram, 64 * 4)?,
                pb: track_alloc(nv, &mut owned_vram, 64 * 4)?,
                thr: track_upload(nv, &mut owned_vram, &vec![1.0f32; 64])?,
            };

            let m2 = nv.drv.load_ptx(cocoon_nv::ptx_svila_scan::PTX_SVILA_SCAN_SRC)?;
            mod_svila_scan = Some(m2);
            let g2 = |n: &str| nv.drv.get_function(m2, n);
            let words = ((max_blocks_per_seq * 16) as u32).div_ceil(32);
            let gd = Guided {
                on: cocoon_nv::svila_env_var("_GUIDED").as_deref() != Some("0"),
                f: [
                    g2("svila_sample")?,
                    g2("svila_guess")?,
                    g2("svila_scan")?,
                    g2("svila_order")?,
                    g2("svila_pick")?,
                    g2("svila_rescore")?,
                ],
                thr: track_alloc(nv, &mut owned_vram, GUIDED_ROWS * 4)?,
                cnt: track_alloc(nv, &mut owned_vram, GUIDED_ROWS * 4)?,
                dir: track_alloc(nv, &mut owned_vram, GUIDED_ROWS * words as usize * 4)?,
                list: track_alloc(nv, &mut owned_vram, GUIDED_ROWS * GUIDED_CAP as usize * 8)?,
                tmp: track_alloc(nv, &mut owned_vram, GUIDED_ROWS * 512 * 4)?,
                out: track_alloc(nv, &mut owned_vram, GUIDED_ROWS * 512 * 4)?,
                pa: track_alloc(nv, &mut owned_vram, GUIDED_ROWS * 4)?,
                pb: track_alloc(nv, &mut owned_vram, GUIDED_ROWS * 4)?,
                stat: track_upload(nv, &mut owned_vram, &[0u32; 4])?,
                words,
            };

            let copy = nv.drv.create_stream()?;
            copy_opt = Some(copy);
            let ev_in = nv.drv.create_event()?;
            ev_in_opt = Some(ev_in);
            let ev_use = nv.drv.create_event()?;
            ev_use_opt = Some(ev_use);

            eprintln!(
                "[svila] exact tiered KV: {} layers, {} pooled tokens ({} max_seq, {} slots) | host {:.2} GiB | VRAM buffer {:.0} MiB = 1-layer prefill window / {} cached tokens per layer in decode",
                nf,
                pool_tok,
                win_tok,
                slot_alloc,
                (nf * pool_tok * 2 * (ROW + SC)) as f64 / (1u64 << 30) as f64,
                bytes as f64 / 1048576.0,
                slots * 4
            );

            Ok(Svila {
                nf,
                host,
                host_bufs,
                win,
                hot,
                d_ctl,
                d_map,
                map_stride,
                d_owner,
                d_stamp,
                d_miss,
                d_slot,
                d_topk_hot,
                d_table,
                d_win_table,
                table_stride: table_stride_usize as u32,
                max_blocks_per_seq,
                slot_alloc,
                hot_pages: hot_pages as u32,
                slots,
                age: (slots / 104).max(4),
                v0: (max_blocks_per_seq * 16) as u32,
                nb4,
                mod_svila: mod_svila.take(),
                mod_svila_scan: mod_svila_scan.take(),
                owned_vram: std::mem::take(&mut owned_vram),
                f,
                sel,
                gd,
                copy: copy_opt.take().unwrap(),
                ev_in: ev_in_opt.take().unwrap(),
                ev_use: ev_use_opt.take().unwrap(),
                life: RefCell::new(Life::Idle),
                direct: RefCell::new(None),
                destroyed: false,
            })
        })();

        if init_res.is_err() {
            if let Some(ev) = ev_use_opt {
                nv.drv.destroy_event(ev);
            }
            if let Some(ev) = ev_in_opt {
                nv.drv.destroy_event(ev);
            }
            if let Some(st) = copy_opt {
                nv.drv.destroy_stream(st);
            }
            if let Some(m) = mod_svila_scan {
                nv.drv.unload_module(m);
            }
            if let Some(m) = mod_svila {
                nv.drv.unload_module(m);
            }
            for ptr in owned_vram {
                if ptr != 0 {
                    nv.drv.free(ptr);
                }
            }
        }
        init_res
    }

    /// Release all VRAM allocations, PTX modules, CUDA stream/events, and pinned host buffers.
    pub fn destroy(&mut self, drv: &CudaDriver) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        let _ = drv.sync_stream(self.copy);
        drv.destroy_event(self.ev_use);
        drv.destroy_event(self.ev_in);
        drv.destroy_stream(self.copy);
        if let Some(m) = self.mod_svila_scan.take() {
            drv.unload_module(m);
        }
        if let Some(m) = self.mod_svila.take() {
            drv.unload_module(m);
        }
        for ptr in self.owned_vram.drain(..) {
            if ptr != 0 {
                drv.free(ptr);
            }
        }
        self.host.clear();
        self.host_bufs.clear();
    }

    /// Layers `0..tiered()` live in host memory; the rest are ordinary VRAM layers.
    pub fn tiered(&self) -> usize {
        self.nf
    }
    pub fn window(&self) -> [CuDevicePtr; 4] {
        self.win
    }
    pub fn hot(&self, fi: usize) -> [CuDevicePtr; 4] {
        self.hot[fi]
    }
    /// Stride (`max_blocks_per_seq + hot_pages`) of the batched 2D virtual page table `d_table`.
    pub fn table_stride(&self) -> u32 {
        self.table_stride
    }
    /// Number of hot cache pages per layer (`tail_page(sid) = hot_pages + sid`).
    pub fn hot_pages(&self) -> u32 {
        self.hot_pages
    }
    pub fn slots(&self) -> u32 {
        self.slots
    }
    pub fn slot_alloc(&self) -> usize {
        self.slot_alloc
    }
    pub fn max_blocks_per_seq(&self) -> usize {
        self.max_blocks_per_seq
    }
    /// Virtual base block id `v0 = max_blocks_per_seq * 16`.
    pub fn v0(&self) -> u32 {
        self.v0
    }
    /// True while decode must read host memory directly (first 2K positions or mixed short+long batch).
    pub fn direct(&self) -> bool {
        self.direct.borrow().unwrap_or(true)
    }

    /// Copies logical pages `lp_start..lp_end` of layer `fi` between physical host store (`blocks[lp]`)
    /// and logical prefill window (`win[lp]`) on the copy stream.
    fn dma_logical(
        &self,
        nv: &CocoonNvBackend,
        fi: usize,
        blocks: &[u32],
        lp_start: usize,
        lp_end: usize,
        to_gpu: bool,
    ) -> Result<(), BackendError> {
        let lp_end = lp_end.min(blocks.len()).min(self.max_blocks_per_seq);
        if lp_start >= lp_end {
            return Ok(());
        }
        for (lp0, pp0, n) in runs_logical(blocks, lp_start, lp_end) {
            for (k, unit) in [ROW, ROW, SC, SC].into_iter().enumerate() {
                let d_off = lp0 as usize * PAGE_TOK * unit;
                let h_off = pp0 as usize * PAGE_TOK * unit;
                let bytes = n as usize * PAGE_TOK * unit;
                let d = self.win[k] + d_off as u64;
                // SAFETY: `lp0 + n <= max_blocks_per_seq` and `pp0 + n <= num_pool_pages` (proved in
                // `proofs/svila_batched_chunked_rope_safety.lean::svila_logical_window_in_bounds`);
                // host buffers are owned by `self.host_bufs` and synchronized via `self.copy` + events.
                unsafe {
                    let h = self.host[fi][k].cpu.add(h_off) as *mut c_void;
                    if to_gpu {
                        nv.drv.upload_async_raw(d, h, bytes, self.copy)?;
                    } else {
                        nv.drv.download_async_raw(h, d, bytes, self.copy)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Forget what the VRAM buffer holds (slot reset or prefix restore).
    pub fn invalidate(&self) {
        *self.life.borrow_mut() = Life::Idle;
    }

    /// Before layer `fi` of a prefill chunk for slot `sid`: the window must hold its history `[0, start)`.
    pub fn prefill_before(
        &self,
        nv: &CocoonNvBackend,
        sid: usize,
        fi: usize,
        start: usize,
        blocks: &[u32],
        s: CuStream,
    ) -> Result<(), BackendError> {
        let mut life = self.life.borrow_mut();
        if *life != Life::Window(sid, fi, start) {
            nv.drv.record_event_on_stream(self.ev_use, s)?;
            nv.drv.stream_wait_event(self.copy, self.ev_use)?;
            self.dma_logical(nv, fi, blocks, 0, start.div_ceil(PAGE_TOK), true)?;
            nv.drv.record_event_on_stream(self.ev_in, self.copy)?;
            *life = Life::Window(sid, fi, start);
        }
        nv.drv.stream_wait_event(s, self.ev_in)
    }

    /// After layer `fi` of slot `sid`: save the new logical rows to physical host pages, then stream
    /// the next layer's history in behind the compute.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_after(
        &self,
        nv: &CocoonNvBackend,
        sid: usize,
        fi: usize,
        start: usize,
        m: usize,
        blocks: &[u32],
        s: CuStream,
    ) -> Result<(), BackendError> {
        nv.drv.record_event_on_stream(self.ev_use, s)?;
        nv.drv.stream_wait_event(self.copy, self.ev_use)?;
        self.dma_logical(nv, fi, blocks, start / PAGE_TOK, (start + m).div_ceil(PAGE_TOK), false)?;
        let (nx, have) = if fi + 1 < self.nf { (fi + 1, start) } else { (0, start + m) };
        self.dma_logical(nv, nx, blocks, 0, have.div_ceil(PAGE_TOK), true)?;
        nv.drv.record_event_on_stream(self.ev_in, self.copy)?;
        *self.life.borrow_mut() = Life::Window(sid, nx, have);
        Ok(())
    }

    /// Before a batched decode/verify step where `min_pos` is the minimum position across all active slots.
    /// Switches to `direct = true` whenever ANY active slot has `pos < DENSE_POS` so dense short-context
    /// slots read exact host KV directly, and activates the shared VRAM hot block cache once all active
    /// slots are in sparse QSA regime (`min_pos >= DENSE_POS`). Returns true when graphs must be rebuilt.
    pub fn enter_decode(&self, nv: &CocoonNvBackend, min_pos: usize, s: CuStream) -> Result<bool, BackendError> {
        let d = direct_only() || min_pos < DENSE_POS;
        let changed = self.direct.borrow().is_some_and(|x| x != d);
        *self.direct.borrow_mut() = Some(d);
        let mut life = self.life.borrow_mut();
        if *life != Life::Cache {
            if self.gd.on && cocoon_nv::svila_env_var("_STATS").is_some() {
                nv.drv.sync_stream(s)?;
                let (rows, full) = self.guided_stats(nv)?;
                eprintln!("[svila] guided selector: {rows} rows, {full} needed the full scan");
            }
            // The window's last write-back must be on the host before anything reads it.
            nv.drv.sync_stream(self.copy)?;
            nv.drv.sync_stream(s)?;
            nv.drv.memset_zero_async(self.d_map, self.nf * self.map_stride, s)?;
            nv.drv.memset_zero_async(self.d_stamp, self.nf * self.slots as usize * 4, s)?;
            let ctl: Vec<u32> = (0..self.nf).flat_map(|_| [1u32 << 20, 0, 0, 0, 0, 0, 0, 0]).collect();
            nv.drv.upload_into(self.d_ctl, &ctl)?;
            *life = Life::Cache;
        }
        Ok(changed)
    }

    /// Once per batched step (`m <= 64` rows across `B >= 1` slots): advance the clock and drop cache
    /// entries for the physical 4-token blocks written by every row `0..m` (covers rollback & `B > 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn begin(
        &self,
        nv: &CocoonNvBackend,
        d_pos: CuDevicePtr,
        d_sids: CuDevicePtr,
        d_bt: CuDevicePtr,
        max_blocks: u32,
        m: u32,
        s: CuStream,
    ) -> Result<(), BackendError> {
        if m > 64 {
            return Err(BackendError::Shape(format!(
                "svila: begin rows m={m} exceed kernel block width 64"
            )));
        }
        let (mut a, mut b, mut c, mut d) = (self.d_ctl, self.d_map, self.map_stride as u64, d_pos);
        let (mut sids, mut bt, mut mb, mut e, mut f) = (d_sids, d_bt, max_blocks, m, self.nb4);
        let mut args = [
            p(&mut a), p(&mut b), p(&mut c), p(&mut d),
            p(&mut sids), p(&mut bt), p(&mut mb), p(&mut e), p(&mut f),
        ];
        // SAFETY: argument order and types match `svila_begin` in `ptx_svila.rs`.
        unsafe { nv.drv.launch_2d_on_stream(self.f[0], self.nf as u32, 1, 64, s, &mut args) }
    }

    /// Makes every selected physical block of layer `fi` across all `m` rows (`B >= 1` slots) resident
    /// in VRAM, writes rewritten virtual ids `v0 + slot` to `d_topk_hot`, and copies each row's 0-3 tail
    /// tokens into slot `sid`'s disjoint tail page `hot_pages + sid`.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve(
        &self,
        nv: &CocoonNvBackend,
        fi: usize,
        d_topk: CuDevicePtr,
        d_pos: CuDevicePtr,
        d_sids: CuDevicePtr,
        d_host_bt: CuDevicePtr,
        max_blocks: u32,
        m: u32,
        s: CuStream,
    ) -> Result<(), BackendError> {
        if (m as usize) * 512 > self.slots as usize || m > 64 {
            return Err(BackendError::Shape(format!(
                "svila: decode/verify rows m={m} exceed cache capacity ({} slots)",
                self.slots
            )));
        }
        let l = fi as u64;
        let mut ctl = self.d_ctl + l * 32;
        let mut map = self.d_map + l * self.map_stride as u64;
        let mut own = self.d_owner + l * self.slots as u64 * 4;
        let mut stp = self.d_stamp + l * self.slots as u64 * 4;
        let mut mis = self.d_miss + l * 32768 * 4;
        let mut slt = self.d_slot + l * 32768 * 4;
        let (mut topk, mut pos, mut sids, mut bt, mut out) =
            (d_topk, d_pos, d_sids, d_host_bt, self.d_topk_hot);
        let (mut mb, mut nb4) = (max_blocks, self.nb4);
        let mut h = self.host[fi].map(|x| x.dev);
        let mut g = self.hot[fi];
        let (mut slots, mut age, mut v0, mut hp) =
            (self.slots, (self.age * 2 / (m + 1)).max(2), self.v0, self.hot_pages);
        // SAFETY: argument order and types match the kernels in `ptx_svila.rs`.
        unsafe {
            let mut a = [
                p(&mut topk), p(&mut map), p(&mut stp), p(&mut mis),
                p(&mut ctl), p(&mut pos), p(&mut sids), p(&mut bt), p(&mut mb), p(&mut nb4),
            ];
            nv.drv.launch_2d_on_stream(self.f[1], m, 1, 512, s, &mut a)?;
            let mut a = [p(&mut map), p(&mut own), p(&mut stp), p(&mut mis), p(&mut slt), p(&mut ctl), p(&mut slots), p(&mut age)];
            nv.drv.launch_2d_on_stream(self.f[2], 1, 1, 512, s, &mut a)?;
            let [h0, h1, h2, h3] = &mut h;
            let [g0, g1, g2, g3] = &mut g;
            let mut a = [p(&mut mis), p(&mut slt), p(&mut ctl), p(h0), p(h1), p(h2), p(h3), p(g0), p(g1), p(g2), p(g3)];
            nv.drv.launch_2d_on_stream(self.f[3], 512 * m, 1, 128, s, &mut a)?;
            let mut a = [
                p(&mut topk), p(&mut map), p(&mut out), p(&mut pos), p(&mut sids), p(&mut bt), p(&mut mb),
                p(h0), p(h1), p(h2), p(h3), p(g0), p(g1), p(g2), p(g3), p(&mut v0), p(&mut hp),
            ];
            nv.drv.launch_2d_on_stream(self.f[4], m, 1, 512, s, &mut a)
        }
    }

    /// True when the exact parallel selector should replace the single-group one.
    pub fn selects(&self, rows: u32, stride: u32) -> bool {
        self.sel.on && rows <= 64 && stride > SEL_MIN && stride <= 262_144
    }

    /// Exact top-512 over `scores[rows][stride]`; same result as `q4_qsa_topk_radix`, ties included.
    #[allow(clippy::too_many_arguments)]
    pub fn select(
        &self,
        nv: &CocoonNvBackend,
        fi: usize,
        d_scores: CuDevicePtr,
        d_topk: CuDevicePtr,
        d_pos: CuDevicePtr,
        row_off: u32,
        rows: u32,
        stride: u32,
        batched: bool,
        s: CuStream,
    ) -> Result<(), BackendError> {
        let q = &self.sel;
        let (mut sc, mut out, mut pos) = (d_scores, d_topk, d_pos);
        let (mut hist, mut cut, mut cnt, mut cs, mut ci) = (q.hist, q.cut, q.cnt, q.cs, q.ci);
        let (mut tmp, mut pa, mut pb, mut thr) = (q.tmp, q.pa, q.pb, q.thr + fi as u64 * 4);
        let (mut st, mut off, mut bat, mut cap) = (stride, row_off, batched as u32, CAP);
        let (mut zero, mut one, mut k) = (0u32, 1u32, 512u32);
        let gx = stride.div_ceil(1024);
        // SAFETY: argument order and types match the kernels in ptx_svila.rs and Cocoon's q4_qsa_topk_radix_f32.
        unsafe {
            let mut a = [p(&mut sc), p(&mut pos), p(&mut hist), p(&mut thr), p(&mut st), p(&mut off), p(&mut bat)];
            nv.drv.launch_2d_on_stream(q.f[0], gx, rows, 256, s, &mut a)?;
            let mut a = [p(&mut hist), p(&mut cut)];
            nv.drv.launch_2d_on_stream(q.f[1], rows, 1, 256, s, &mut a)?;
            let mut a = [p(&mut sc), p(&mut pos), p(&mut cut), p(&mut cnt), p(&mut thr), p(&mut st), p(&mut off), p(&mut bat)];
            nv.drv.launch_2d_on_stream(q.f[2], gx, rows, 256, s, &mut a)?;
            let mut a = [
                p(&mut sc), p(&mut pos), p(&mut cut), p(&mut cnt), p(&mut thr), p(&mut cs), p(&mut ci), p(&mut pa), p(&mut pb),
                p(&mut st), p(&mut off), p(&mut bat), p(&mut cap),
            ];
            nv.drv.launch_2d_on_stream(q.f[3], gx, rows, 256, s, &mut a)?;
            let mut a = [p(&mut cs), p(&mut tmp), p(&mut pa), p(&mut zero), p(&mut cap), p(&mut k), p(&mut one)];
            nv.drv.launch_2d_on_stream(nv.fn_q4_qsa_topk_radix, rows, 1, 256, s, &mut a)?;
            let mut a = [p(&mut sc), p(&mut out), p(&mut pb), p(&mut zero), p(&mut st), p(&mut k), p(&mut one)];
            nv.drv.launch_2d_on_stream(nv.fn_q4_qsa_topk_radix, rows, 1, 256, s, &mut a)?;
            let mut a = [
                p(&mut sc), p(&mut cs), p(&mut ci), p(&mut tmp), p(&mut pa), p(&mut pb), p(&mut out), p(&mut thr), p(&mut st), p(&mut cap),
            ];
            nv.drv.launch_2d_on_stream(q.f[4], rows, 1, 512, s, &mut a)
        }
    }

    /// True when a prefill tile that sees `blocks` index entries should use the guided selector.
    pub fn guided(&self, blocks: usize) -> bool {
        self.gd.on && blocks > SEL_MIN as usize && blocks <= 262_144
    }

    /// Exact top-512 for `rows <= 256` consecutive prefill rows. `d_scratch` needs room for 64 full score rows.
    /// Returns the id matrix `[rows][512]`, 0-ULP identical to `sm120_qsa_scores_bf16_tc_f32` + `q4_qsa_topk_radix`.
    #[allow(clippy::too_many_arguments)]
    pub fn guided_select(
        &self,
        nv: &CocoonNvBackend,
        d_q: CuDevicePtr,
        d_k: CuDevicePtr,
        d_bt: CuDevicePtr,
        d_sids: CuDevicePtr,
        d_pos: CuDevicePtr,
        d_scratch: CuDevicePtr,
        row_off: u32,
        rows: u32,
        stride: u32,
        max_blocks: u32,
        s: CuStream,
    ) -> Result<CuDevicePtr, BackendError> {
        let g = &self.gd;
        let (mut q, mut k, mut bt, mut sid, mut pos, mut scr) = (d_q, d_k, d_bt, d_sids, d_pos, d_scratch);
        let (mut off, mut tm, mut mb, mut topk) = (row_off, rows, max_blocks, 512u32);
        let mut sst = stride.div_ceil(512) * 32; // columns of the sample matrix
        let (mut thr, mut cnt, mut dir, mut list, mut words) = (g.thr, g.cnt, g.dir, g.list, g.words);
        let (mut cs, mut ci, mut tmp, mut out, mut pa, mut pb, mut stat) =
            (self.sel.cs, self.sel.ci, g.tmp, g.out, g.pa, g.pb, g.stat);
        let (mut zero, mut one, mut cap) = (0u32, 1u32, GUIDED_CAP);
        let gx = rows.div_ceil(16);
        // SAFETY: argument order and types match ptx_svila_scan.rs and Cocoon's q4_qsa_topk_radix_f32.
        unsafe {
            let mut a = [
                p(&mut q), p(&mut k), p(&mut bt), p(&mut sid), p(&mut pos), p(&mut scr),
                p(&mut off), p(&mut tm), p(&mut sst), p(&mut mb), p(&mut topk),
            ];
            nv.drv.launch_2d_on_stream(g.f[0], gx, stride.div_ceil(4096), 128, s, &mut a)?;
            let mut a = [p(&mut scr), p(&mut pos), p(&mut thr), p(&mut cnt), p(&mut off), p(&mut sst)];
            nv.drv.launch_2d_on_stream(g.f[1], rows, 1, 256, s, &mut a)?;
            let mut a = [
                p(&mut q), p(&mut k), p(&mut bt), p(&mut sid), p(&mut pos), p(&mut scr),
                p(&mut off), p(&mut tm), p(&mut sst), p(&mut mb), p(&mut topk),
                p(&mut thr), p(&mut cnt), p(&mut dir), p(&mut list), p(&mut words),
            ];
            nv.drv.launch_2d_on_stream(g.f[2], gx, stride.div_ceil(256), 128, s, &mut a)?;
            let mut a = [
                p(&mut pos), p(&mut cnt), p(&mut dir), p(&mut list), p(&mut cs), p(&mut ci),
                p(&mut pa), p(&mut pb), p(&mut stat), p(&mut off), p(&mut words),
            ];
            nv.drv.launch_2d_on_stream(g.f[3], rows, 1, 512, s, &mut a)?;
            let mut a = [p(&mut cs), p(&mut tmp), p(&mut pa), p(&mut zero), p(&mut cap), p(&mut topk), p(&mut one)];
            nv.drv.launch_2d_on_stream(nv.fn_q4_qsa_topk_radix, rows, 1, 256, s, &mut a)?;
            let mut a = [p(&mut ci), p(&mut tmp), p(&mut pa), p(&mut out)];
            nv.drv.launch_2d_on_stream(g.f[4], rows, 1, 512, s, &mut a)?;
            let mut st = stride;
            for r0 in (0..rows).step_by(64) {
                let (mut o2, mut m2) = (row_off + r0, (rows - r0).min(64));
                let (mut fl, mut out2) = (g.pb + r0 as u64 * 4, g.out + r0 as u64 * 2048);
                let mut a = [
                    p(&mut q), p(&mut k), p(&mut bt), p(&mut sid), p(&mut pos), p(&mut scr),
                    p(&mut o2), p(&mut m2), p(&mut st), p(&mut mb), p(&mut topk), p(&mut fl),
                ];
                nv.drv.launch_2d_on_stream(g.f[5], stride.div_ceil(256), m2.div_ceil(16), 128, s, &mut a)?;
                let mut a = [p(&mut scr), p(&mut out2), p(&mut fl), p(&mut zero), p(&mut st), p(&mut topk), p(&mut one)];
                nv.drv.launch_2d_on_stream(nv.fn_q4_qsa_topk_radix, m2, 1, 256, s, &mut a)?;
            }
        }
        Ok(g.out)
    }

    /// `(rows, rows that needed the full selector)` handled by the guided selector so far.
    pub fn guided_stats(&self, nv: &CocoonNvBackend) -> Result<(u32, u32), BackendError> {
        let mut c = [0u32; 4];
        nv.drv.download(self.gd.stat, &mut c)?;
        Ok((c[0], c[1]))
    }

    /// `(steps, misses per layer, overflow flags)` since decode started.
    pub fn stats(&self, nv: &CocoonNvBackend) -> Result<(u32, Vec<u32>, u32), BackendError> {
        let mut c = vec![0u32; self.nf * 8];
        nv.drv.download(self.d_ctl, &mut c)?;
        Ok((c[6], c.chunks(8).map(|x| x[4]).collect(), c.chunks(8).map(|x| x[3]).sum()))
    }
}

/// Groups pages into contiguous runs `(first page, count)`.
pub fn runs(pages: &[u32]) -> Vec<(u32, u32)> {
    let mut v = pages.to_vec();
    v.sort_unstable();
    let mut out: Vec<(u32, u32)> = Vec::new();
    for p in v {
        match out.last_mut() {
            Some((a, n)) if *a + *n == p => *n += 1,
            _ => out.push((p, 1)),
        }
    }
    out
}

/// Coalesces logical->physical page mappings `blocks[lp_start..lp_end]` into contiguous
/// `(lp0, pp0, count)` DMA runs where both logical and physical page indices step by `+1`.
pub fn runs_logical(blocks: &[u32], lp_start: usize, lp_end: usize) -> Vec<(u32, u32, u32)> {
    let lp_end = lp_end.min(blocks.len());
    let mut out: Vec<(u32, u32, u32)> = Vec::new();
    for (offset, &pp) in blocks[lp_start..lp_end].iter().enumerate() {
        let lp = (lp_start + offset) as u32;
        match out.last_mut() {
            Some((l0, p0, n)) if *l0 + *n == lp && *p0 + *n == pp => *n += 1,
            _ => out.push((lp, pp, 1)),
        }
    }
    out
}

// ============================================================================
// Chunked Zero-VRAM RoPE Table (reclaims 256 MiB VRAM at 1M context, 0-ULP)
// ============================================================================

/// Exact VRAM bytes of a full resident F32 `[max_seq, rot_half]` cos + sin RoPE table.
#[inline]
pub fn full_rope_vram_bytes(max_seq: usize, rot_half: usize) -> usize {
    2 * max_seq * rot_half * std::mem::size_of::<f32>()
}

/// Next chunk-aligned populated length covering `[0, need)` without exceeding `max_seq`.
/// Formally verified in `proofs/svila_batched_chunked_rope_safety.lean::chunked_rope_ensure_len_monotonic_and_covers`.
#[inline]
pub fn next_rope_populated(need: usize, max_seq: usize) -> usize {
    if need == 0 {
        return 0;
    }
    need.div_ceil(ROPE_CHUNK_TOK)
        .saturating_mul(ROPE_CHUNK_TOK)
        .min(max_seq)
}

/// Zero-VRAM GPU-visible pinned host RoPE table materialized lazily in `ROPE_CHUNK_TOK` (16,384)
/// token chunks using exact `f64` trig (0-ULP bit-identical to full VRAM precomputation, stable
/// device pointers for CUDA Graphs, supports arbitrary mixed `B > 1` positions, reclaims 256 MiB
/// VRAM at `max_seq = 1_048_576, rot_half = 32`).
pub struct ChunkedRopeTable {
    cos_buf: PinnedHostBuf,
    sin_buf: PinnedHostBuf,
    cos_dev: CuDevicePtr,
    sin_dev: CuDevicePtr,
    max_seq: usize,
    rot_half: usize,
    inv_freqs: Vec<f64>,
    populated_len: usize,
}

// SAFETY: `cos_buf`/`sin_buf` own the pinned mapped allocations for the lifetime of `ChunkedRopeTable`;
// `ensure_len` always writes strictly beyond `populated_len` before any GPU kernel accesses those positions.
unsafe impl Send for ChunkedRopeTable {}

impl ChunkedRopeTable {
    pub fn new(
        nv: &CocoonNvBackend,
        max_seq: usize,
        rot_half: usize,
        rope_theta: f64,
    ) -> Result<Self, BackendError> {
        if max_seq == 0 || rot_half == 0 {
            return Err(BackendError::Shape(format!(
                "chunked_rope: invalid dimensions max_seq={max_seq}, rot_half={rot_half}"
            )));
        }
        let bytes = max_seq
            .checked_mul(rot_half)
            .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| BackendError::Shape("chunked_rope: byte size overflow".into()))?;
        let cos_buf = nv.drv.alloc_pinned_host_mapped(bytes)?;
        let sin_buf = nv.drv.alloc_pinned_host_mapped(bytes)?;
        let cos_dev = cos_buf.dev_ptr();
        let sin_dev = sin_buf.dev_ptr();
        if cos_dev == 0 || sin_dev == 0 {
            return Err(BackendError::Device(
                "chunked_rope: GPU-visible mapped pinned host pointer unavailable".into(),
            ));
        }
        let inv_freqs: Vec<f64> = (0..rot_half)
            .map(|j| 1.0f64 / rope_theta.powf((2 * j) as f64 / (rot_half * 2) as f64))
            .collect();
        let mut table = Self {
            cos_buf,
            sin_buf,
            cos_dev,
            sin_dev,
            max_seq,
            rot_half,
            inv_freqs,
            populated_len: 0,
        };
        // Materialize only chunk 0 at boot (~2 ms instead of ~150 ms at 1M context).
        table.ensure_len(ROPE_CHUNK_TOK.min(max_seq))?;
        eprintln!(
            "[svila] chunked RoPE active: max_seq={max_seq}, rot_half={rot_half}, initial_chunk={} tok, reclaimed {:.1} MiB VRAM",
            table.populated_len,
            table.vram_saved_bytes() as f64 / 1_048_576.0
        );
        Ok(table)
    }

    #[inline]
    pub fn cos_dev(&self) -> CuDevicePtr {
        self.cos_dev
    }

    #[inline]
    pub fn sin_dev(&self) -> CuDevicePtr {
        self.sin_dev
    }

    #[inline]
    pub fn populated_len(&self) -> usize {
        self.populated_len
    }

    #[inline]
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    #[inline]
    pub fn vram_saved_bytes(&self) -> usize {
        full_rope_vram_bytes(self.max_seq, self.rot_half)
    }

    /// Lazily materialize any uncomputed chunks up to `needed_len` (0-ULP identical to full table).
    #[inline]
    pub fn ensure_len(&mut self, needed_len: usize) -> Result<(), BackendError> {
        if needed_len <= self.populated_len {
            return Ok(());
        }
        if needed_len > self.max_seq {
            return Err(BackendError::Shape(format!(
                "chunked_rope: requested len {needed_len} exceeds max_seq {}",
                self.max_seq
            )));
        }
        let target = next_rope_populated(needed_len, self.max_seq);
        let start = self.populated_len;
        let rh = self.rot_half;
        // SAFETY: `cos_buf` and `sin_buf` are allocated for `max_seq * rh * 4` bytes and `target <= max_seq`.
        unsafe {
            let cos_ptr = self.cos_buf.as_mut_ptr() as *mut f32;
            let sin_ptr = self.sin_buf.as_mut_ptr() as *mut f32;
            for p in start..target {
                let base = p * rh;
                let pf = p as f64;
                for (j, &freq) in self.inv_freqs.iter().enumerate() {
                    let ang = pf * freq;
                    *cos_ptr.add(base + j) = ang.cos() as f32;
                    *sin_ptr.add(base + j) = ang.sin() as f32;
                }
            }
        }
        self.populated_len = target;
        Ok(())
    }
}

fn p<T>(x: &mut T) -> *mut c_void {
    x as *mut T as *mut c_void
}

// ============================================================================
// Pure-CPU Reference Models of Guided & Parallel Exact Top-512 Selectors
// (1:1 mirror of `ptx_svila.rs` and `ptx_svila_scan.rs` for adversarial tests)
// ============================================================================

/// Exact reference top-512 over non-negative ReLU QSA scores, breaking ties by ascending block id
/// (identical to `q4_qsa_topk_radix`).
pub fn exact_topk_512_ref(scores: &[f32]) -> Vec<u32> {
    let mut pairs: Vec<(u32, f32)> = scores
        .iter()
        .enumerate()
        .map(|(i, &s)| (i as u32, s))
        .collect();
    pairs.sort_by(|a, b| {
        b.1.to_bits()
            .cmp(&a.1.to_bits())
            .then_with(|| a.0.cmp(&b.0))
    });
    let mut out: Vec<u32> = pairs.into_iter().take(512.min(scores.len())).map(|(i, _)| i).collect();
    out.sort_unstable();
    out
}

/// Exact CPU mirror of `svila_sample` + `svila_guess` in `ptx_svila_scan.rs`.
pub fn svila_guess_threshold_cpu(scores: &[f32]) -> f32 {
    let vis = scores.len();
    let n_groups = vis.div_ceil(512);
    let mut fine = [0u32; 4096];
    let mut coarse = [0u32; 64];
    for g in 0..n_groups {
        let off = ((g as u32).wrapping_mul(2_654_435_761) >> 28) << 5;
        let base = (g << 9) + (off as usize);
        for j in 0..32 {
            let blk = base + j;
            if blk >= vis {
                continue;
            }
            let bits = scores[blk].to_bits();
            let bin = ((bits >> 15).max(32512) - 32512).min(4095) as usize;
            fine[bin] += 1;
            coarse[bin >> 6] += 1;
        }
    }
    let mut acc = 0usize;
    let mut chosen: usize = 0;
    let mut found = false;
    for c in (0..64).rev() {
        if acc + (coarse[c] as usize) >= GUIDED_RANK {
            for f in (c * 64..(c + 1) * 64).rev() {
                acc += fine[f] as usize;
                if acc >= GUIDED_RANK {
                    chosen = f;
                    found = true;
                    break;
                }
            }
            break;
        }
        acc += coarse[c] as usize;
    }
    if !found || chosen == 0 {
        0.0f32
    } else {
        f32::from_bits(((chosen as u32) + 32512) << 15)
    }
}

/// Exact CPU mirror of `svila_sample` + `svila_guess` + `svila_scan` + `svila_order` + `svila_pick`/`svila_rescore`.
/// Returns `(selected_512_ids_sorted, used_full_fallback)`.
pub fn svila_guided_select_cpu(scores: &[f32]) -> (Vec<u32>, bool) {
    let thr = svila_guess_threshold_cpu(scores);
    let mut survivors: Vec<(u32, f32)> = Vec::new();
    for (idx, &s) in scores.iter().enumerate() {
        if s >= thr {
            survivors.push((idx as u32, s));
        }
    }
    if survivors.len() < 512 || survivors.len() > GUIDED_CAP as usize {
        // Exact full fallback (`svila_rescore` + `q4_qsa_topk_radix`)
        return (exact_topk_512_ref(scores), true);
    }
    // `svila_order` preserves ascending index order, then `q4_qsa_topk_radix` picks exact top-512
    survivors.sort_by(|a, b| {
        b.1.to_bits()
            .cmp(&a.1.to_bits())
            .then_with(|| a.0.cmp(&b.0))
    });
    let mut out: Vec<u32> = survivors.into_iter().take(512).map(|(i, _)| i).collect();
    out.sort_unstable();
    (out, false)
}

/// Exact CPU mirror of `svila_sel_hist` + `svila_sel_cut` + `svila_sel_count` + `svila_sel_compact` + `svila_sel_map`.
/// Returns `(selected_512_ids_sorted, used_full_fallback, next_thr)`.
pub fn svila_parallel_select_cpu(scores: &[f32], init_thr: f32) -> (Vec<u32>, bool, f32) {
    let vis = scores.len();
    if vis <= 512 {
        return ((0..vis as u32).collect(), false, init_thr);
    }
    let lo = init_thr * 0.5f32;
    let sc = 256.0f32 / (init_thr * 1.5f32);
    let to_bin = |v: f32| -> usize { ((v - lo) * sc).clamp(0.0, 255.0) as usize };
    let mut hist = [0u32; 256];
    for &s in scores {
        hist[to_bin(s)] += 1;
    }
    let mut acc = 0u32;
    let mut cut = 0usize;
    for b in (0..256).rev() {
        acc += hist[b];
        if acc >= 512 {
            cut = b;
            break;
        }
    }
    let mut survivors: Vec<(u32, f32)> = Vec::new();
    for (idx, &s) in scores.iter().enumerate() {
        if to_bin(s) >= cut {
            survivors.push((idx as u32, s));
        }
    }
    let (out, used_fb) = if survivors.len() > CAP as usize {
        (exact_topk_512_ref(scores), true)
    } else {
        survivors.sort_by(|a, b| {
            b.1.to_bits()
                .cmp(&a.1.to_bits())
                .then_with(|| a.0.cmp(&b.0))
        });
        let mut ids: Vec<u32> = survivors.into_iter().take(512).map(|(i, _)| i).collect();
        ids.sort_unstable();
        (ids, false)
    };
    let min_sc = out
        .iter()
        .map(|&id| scores[id as usize])
        .fold(f32::INFINITY, f32::min);
    let next_thr = min_sc.max(f32::from_bits(0x3A83_126F));
    (out, used_fb, next_thr)
}
