//! Enterprise Single-Node Multi-GPU NVLink P2P Tensor Parallelism (`blocks::tp_nvlink`).
//!
//! Layer 2 of Enterprise P2 (1–8 GPUs on a 2x4 NVLink island node):
//! - Zero external crates, ZERO NCCL — uses CUDA Driver API P2P & IPC directly
//!   (`cuDeviceCanAccessPeer`, `cuDeviceGetP2PAttribute`, `cuCtxEnablePeerAccess`,
//!    `cuMemcpyPeerAsync`, `cuIpcGetMemHandle`, `cuIpcOpenMemHandle`, `cuIpcCloseMemHandle`).
//! - Preserves Arena C's PCIe zero-copy path (`blocks::tp_comm::TpPcieArena`) intact whenever
//!   NVLink P2P is unavailable or `COCOON_TP_FORCE_PCIE=1` is set.
//! - Uses the exact same **canonical 8-chunk binary-tree F32 reduction**
//!   `((p0+p1)+(p2+p3))+((p4+p5)+(p6+p7))` as `blocks::tp_comm`, guaranteeing **`0-ULP` raw `f32`
//!   logits invariance across `TP = 1, 2, 4`** regardless of transport (`NvLinkP2p`, `PcieArena`,
//!   or `EmulatedSingleGpu`).
//! - Includes an explicit multi-process single-GPU emulation harness (`topology_emulated: true`)
//!   that spawns `W in {2, 4}` separate OS processes on one GPU to prove `TP=1 == TP=2 == TP=4`
//!   `0-ULP` correctness without claiming multi-GPU performance.

use cocoon_core::BackendError;
use cocoon_nv::driver::{
    CuContext, CuDevicePtr, CuIpcMemHandle, CuStream, CudaDriver,
    CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED, CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED,
    CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK,
};
use cocoon_nv::CocoonNvBackend;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};

/// Active transport mode selected for a TP island.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TpInterconnectMode {
    /// Direct CUDA driver peer-to-peer over NVLink (`cuCtxEnablePeerAccess` + `cuMemcpyPeerAsync`).
    NvLinkP2p,
    /// Arena C portable device-mapped pinned host arena (zero NVLink requirement; PCIe-safe).
    PcieArena,
    /// Multi-process single-GPU correctness emulation (`topology_emulated: true`; never for perf claims).
    EmulatedSingleGpu,
}

impl TpInterconnectMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::NvLinkP2p => "nvlink_p2p",
            Self::PcieArena => "pcie_arena",
            Self::EmulatedSingleGpu => "emulated_single_gpu",
        }
    }
}

/// Pairwise CUDA driver P2P link capability between two physical GPU ordinals.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeerLinkInfo {
    pub src_gpu: i32,
    pub dst_gpu: i32,
    pub can_access_peer: bool,
    pub access_supported: i32,
    pub perf_rank: i32,
    pub native_atomic_supported: i32,
}

/// Result of probing an NVLink island (`TP = 2` or `TP = 4`) via CUDA Driver API.
#[derive(Debug, Clone)]
pub struct NvLinkIslandProbe {
    pub gpu_ordinals: Vec<i32>,
    pub mode: TpInterconnectMode,
    pub topology_emulated: bool,
    pub links: Vec<PeerLinkInfo>,
}

impl NvLinkIslandProbe {
    /// Probe whether `gpu_ordinals` form a full hardware P2P mesh (e.g. `{2, 3}` NV6 or
    /// `{2, 3, 4, 5}` 4-GPU NVLink island) via `cuDeviceCanAccessPeer` + `cuDeviceGetP2PAttribute`.
    /// Falls back cleanly to `PcieArena` if `COCOON_TP_FORCE_PCIE=1` or any pair lacks P2P,
    /// or `EmulatedSingleGpu` when duplicate ordinals are explicitly requested for 1-GPU testing.
    pub fn probe(drv: &CudaDriver, gpu_ordinals: &[i32]) -> Result<Self, BackendError> {
        let g = gpu_ordinals.len();
        if !matches!(g, 1 | 2 | 4 | 8) {
            return Err(BackendError::Shape(format!(
                "TP island world size must be in {{1, 2, 4, 8}}, got {g}"
            )));
        }
        let has_dup = (0..g).any(|i| ((i + 1)..g).any(|j| gpu_ordinals[i] == gpu_ordinals[j]));
        if has_dup {
            return Ok(Self {
                gpu_ordinals: gpu_ordinals.to_vec(),
                mode: TpInterconnectMode::EmulatedSingleGpu,
                topology_emulated: true,
                links: Vec::new(),
            });
        }
        if g == 1 {
            return Ok(Self {
                gpu_ordinals: gpu_ordinals.to_vec(),
                mode: TpInterconnectMode::PcieArena,
                topology_emulated: false,
                links: Vec::new(),
            });
        }
        let force_pcie = std::env::var("COCOON_TP_FORCE_PCIE").ok().as_deref() == Some("1");
        let mut links = Vec::with_capacity(g * (g - 1));
        let mut all_p2p = !force_pcie && drv.has_p2p();
        for &src_ord in gpu_ordinals {
            let src_dev = drv.device_get(src_ord)?;
            for &dst_ord in gpu_ordinals {
                if src_ord == dst_ord {
                    continue;
                }
                let dst_dev = drv.device_get(dst_ord)?;
                let can_p2p = drv.device_can_access_peer(src_dev, dst_dev).unwrap_or(false);
                let acc = drv
                    .device_get_p2p_attribute(CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED, src_dev, dst_dev)
                    .unwrap_or(0);
                let rank = drv
                    .device_get_p2p_attribute(CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK, src_dev, dst_dev)
                    .unwrap_or(0);
                let atom = drv
                    .device_get_p2p_attribute(CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED, src_dev, dst_dev)
                    .unwrap_or(0);
                if !can_p2p || acc == 0 {
                    all_p2p = false;
                }
                links.push(PeerLinkInfo {
                    src_gpu: src_ord,
                    dst_gpu: dst_ord,
                    can_access_peer: can_p2p,
                    access_supported: acc,
                    perf_rank: rank,
                    native_atomic_supported: atom,
                });
            }
        }
        let mode = if all_p2p {
            TpInterconnectMode::NvLinkP2p
        } else {
            TpInterconnectMode::PcieArena
        };
        Ok(Self {
            gpu_ordinals: gpu_ordinals.to_vec(),
            mode,
            topology_emulated: false,
            links,
        })
    }

    pub fn interconnect_label(&self) -> String {
        let g = self.gpu_ordinals.len();
        match self.mode {
            TpInterconnectMode::NvLinkP2p => {
                format!("nvlink_p2p_tp{g} (CUDA driver P2P, 8-chunk canonical binary tree)")
            }
            TpInterconnectMode::PcieArena => {
                if g == 1 {
                    "single_gpu".to_string()
                } else {
                    format!("pcie_only_zerocopy_tp{g} (NVLink unused, 8-chunk canonical binary tree)")
                }
            }
            TpInterconnectMode::EmulatedSingleGpu => {
                format!("emulated_single_gpu_tp{g} (topology_emulated=true, 8-chunk canonical binary tree)")
            }
        }
    }
}

/// Enable bidirectional CUDA driver P2P access between two contexts in an NVLink island.
/// Safe to call when contexts belong to different GPUs connected by NVLink (`cuCtxEnablePeerAccess`).
pub fn enable_island_peer_access(
    drv: &CudaDriver,
    peer_ctx: CuContext,
) -> Result<bool, BackendError> {
    if !drv.has_p2p() {
        return Ok(false);
    }
    drv.ctx_enable_peer_access(peer_ctx)?;
    Ok(true)
}

/// Export a device allocation as a 64-byte CUDA IPC handle for cross-process NVLink P2P mapping.
pub fn export_ipc_buffer(
    drv: &CudaDriver,
    d_ptr: CuDevicePtr,
) -> Result<CuIpcMemHandle, BackendError> {
    drv.ipc_get_mem_handle(d_ptr)
}

/// Canonical 8-chunk binary-tree sum of `W in {1, 2, 4, 8}` `f32` partial buffers.
///
/// Exact evaluation order:
/// - `W = 1`: `p[0]`
/// - `W = 2`: `p[0] + p[1]`
/// - `W = 4`: `(p[0] + p[1]) + (p[2] + p[3])`
/// - `W = 8`: `((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]))`
///
/// Matches `q4_tp_pcie_reduce_tree_f32` and the 8-chunk canonical K-split `0-ULP` bit-for-bit!
pub fn canonical_tree_reduce_f32(partials: &[&[f32]], out: &mut [f32]) -> Result<(), BackendError> {
    let w = partials.len();
    if !matches!(w, 1 | 2 | 4 | 8) {
        return Err(BackendError::Shape(format!(
            "canonical_tree_reduce_f32 requires W in {{1,2,4,8}}, got {w}"
        )));
    }
    let n = out.len();
    for (r, p) in partials.iter().enumerate() {
        if p.len() != n {
            return Err(BackendError::Shape(format!(
                "rank {r} partial len {} != {n}",
                p.len()
            )));
        }
    }
    match w {
        1 => out.copy_from_slice(partials[0]),
        2 => {
            let (a, b) = (partials[0], partials[1]);
            for i in 0..n {
                out[i] = a[i] + b[i];
            }
        }
        4 => {
            let (a, b, c, d) = (partials[0], partials[1], partials[2], partials[3]);
            for i in 0..n {
                out[i] = (a[i] + b[i]) + (c[i] + d[i]);
            }
        }
        8 => {
            let (p0, p1, p2, p3) = (partials[0], partials[1], partials[2], partials[3]);
            let (p4, p5, p6, p7) = (partials[4], partials[5], partials[6], partials[7]);
            for i in 0..n {
                out[i] = ((p0[i] + p1[i]) + (p2[i] + p3[i]))
                    + ((p4[i] + p5[i]) + (p6[i] + p7[i]));
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

/// Execute an NVLink P2P direct GPU-to-GPU AllReduce (`W = 2` or `W = 4`) using `cuMemcpyPeerAsync`
/// into each rank's VRAM staging buffer followed by the canonical binary-tree reduction kernel
/// (`launch_tp_pcie_reduce_tree_self_f32`, 0-ULP identical to `TpPcieArena`!).
#[allow(clippy::too_many_arguments)]
pub fn nvlink_p2p_allreduce_f32(
    nv: &CocoonNvBackend,
    my_ctx: CuContext,
    my_rank: usize,
    world: usize,
    d_local: CuDevicePtr,
    d_stage: CuDevicePtr,
    stage_stride_bytes: u64,
    peer_ptrs: &[(CuContext, CuDevicePtr)],
    count: usize,
    stream: CuStream,
) -> Result<(), BackendError> {
    if world <= 1 || count == 0 {
        return Ok(());
    }
    if peer_ptrs.len() != world {
        return Err(BackendError::Shape(format!(
            "peer_ptrs len {} != world {world}",
            peer_ptrs.len()
        )));
    }
    let bytes = count * 4;
    for (r, &(peer_ctx, peer_ptr)) in peer_ptrs.iter().enumerate() {
        if r == my_rank {
            continue;
        }
        let dst = if world == 2 {
            d_stage
        } else {
            d_stage + (r as u64) * stage_stride_bytes
        };
        nv.drv
            .memcpy_peer_async(dst, my_ctx, peer_ptr, peer_ctx, bytes, stream)?;
    }
    let stride = if world == 2 { 0 } else { stage_stride_bytes };
    let rank_arg = if world == 2 { 1 } else { my_rank as u32 };
    nv.launch_tp_pcie_reduce_tree_self_f32(
        d_local,
        d_stage,
        stride,
        rank_arg,
        world as u32,
        count as u32,
        stream,
    )
}

/// Partition an 8-chunk K-dimension `[0..k_total)` across `world in {1, 2, 4, 8}` ranks.
/// Guarantees every chunk has exact length `k_total / 8` and sums in exact canonical binary-tree
/// order across `TP = 1, 2, 4, 8`.
pub fn canonical_8chunk_k_ranges(k_total: usize, rank: usize, world: usize) -> Result<Vec<(usize, usize)>, BackendError> {
    if !matches!(world, 1 | 2 | 4 | 8) || rank >= world || k_total % 8 != 0 {
        return Err(BackendError::Shape(format!(
            "canonical_8chunk_k_ranges requires world in {{1,2,4,8}}, rank < world, k_total % 8 == 0; got k={k_total}, r={rank}, w={world}"
        )));
    }
    let chunk_k = k_total / 8;
    let per_rank = 8 / world;
    let c0 = rank * per_rank;
    Ok((0..per_rank)
        .map(|i| {
            let c = c0 + i;
            (c * chunk_k, (c + 1) * chunk_k)
        })
        .collect())
}

/// Partition vocabulary columns `[0..vocab)` contiguously across `world` ranks for column-sharded `lm_head`.
pub fn vocab_shard_range(vocab: usize, rank: usize, world: usize) -> (usize, usize) {
    let base = vocab / world;
    let rem = vocab % world;
    let start = rank * base + rank.min(rem);
    let len = base + usize::from(rank < rem);
    (start, start + len)
}

/// Compute `y[m, n] = sum_{c in chunks} matmul(x[m, k_c], w[n, k_c]^T)` on GPU using exact
/// canonical binary-tree accumulation across the 8 K-chunks (`BF16` weight, `F32` input/output).
/// Used by both `TP=1` reference and separate-process `TP=2`/`TP=4` workers to prove `0-ULP`
/// bit-identical raw `f32` logits on real `Kvark-Sparkle-2.1` weights!
pub fn gpu_bf16_canonical_k_shard_gemm(
    nv: &CocoonNvBackend,
    stream: CuStream,
    x_f32: &[f32],
    w_bf16_full_rows: &[u16], // [n_local, k_total] row-major BF16
    m: usize,
    n_local: usize,
    k_total: usize,
    rank: usize,
    world: usize,
) -> Result<Vec<f32>, BackendError> {
    let chunks = canonical_8chunk_k_ranges(k_total, rank, world)?;
    let chunk_k = k_total / 8;
    let d_x = nv.drv.alloc(m * chunk_k * 4)?;
    let d_w = nv.drv.alloc(n_local * chunk_k * 2)?;
    let d_out = nv.drv.alloc(m * n_local * 4)?;
    let mut chunk_partials: Vec<Vec<f32>> = Vec::with_capacity(chunks.len());

    let mut x_chunk = vec![0.0f32; m * chunk_k];
    let mut w_chunk = vec![0u16; n_local * chunk_k];

    let res = (|| -> Result<(), BackendError> {
        for &(k0, k1) in &chunks {
            for row in 0..m {
                x_chunk[row * chunk_k..(row + 1) * chunk_k]
                    .copy_from_slice(&x_f32[row * k_total + k0..row * k_total + k1]);
            }
            for col in 0..n_local {
                w_chunk[col * chunk_k..(col + 1) * chunk_k]
                    .copy_from_slice(&w_bf16_full_rows[col * k_total + k0..col * k_total + k1]);
            }
            nv.drv.upload_into_stream(d_x, &x_chunk, stream)?;
            nv.drv.upload_into_stream(d_w, &w_chunk, stream)?;
            nv.launch_q4_bf16_gemm_m8(
                d_x,
                d_w,
                d_out,
                m as u32,
                n_local as u32,
                chunk_k as u32,
                stream,
            )?;
            nv.drv.sync_stream(stream)?;
            let mut partial = vec![0.0f32; m * n_local];
            nv.drv.download(d_out, &mut partial)?;
            chunk_partials.push(partial);
        }
        Ok(())
    })();

    nv.drv.free(d_x);
    nv.drv.free(d_w);
    nv.drv.free(d_out);
    res?;

    // Reduce this rank's `8 / world` local chunks in exact binary-tree order so the cross-rank
    // tree reduction produces the exact same parenthesization as `TP = 1`!
    let mut reduced = vec![0.0f32; m * n_local];
    let refs: Vec<&[f32]> = chunk_partials.iter().map(|v| v.as_slice()).collect();
    canonical_tree_reduce_f32(&refs, &mut reduced)?;
    Ok(reduced)
}

/// Wire protocol for multi-process emulated TP rank coordination (`127.0.0.1` loopback TCP).
/// Frame: `[u32 rank][u32 tag][u64 byte_len][payload...]`.
pub fn tcp_send_f32_frame(stream: &mut TcpStream, rank: u32, tag: u32, data: &[f32]) -> Result<(), BackendError> {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    let mut hdr = [0u8; 16];
    hdr[0..4].copy_from_slice(&rank.to_le_bytes());
    hdr[4..8].copy_from_slice(&tag.to_le_bytes());
    hdr[8..16].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
    stream
        .write_all(&hdr)
        .and_then(|_| stream.write_all(bytes))
        .and_then(|_| stream.flush())
        .map_err(|e| BackendError::Device(format!("tp-mp send failed: {e}")))
}

pub fn tcp_recv_f32_frame(stream: &mut TcpStream) -> Result<(u32, u32, Vec<f32>), BackendError> {
    let mut hdr = [0u8; 16];
    stream
        .read_exact(&mut hdr)
        .map_err(|e| BackendError::Device(format!("tp-mp recv hdr failed: {e}")))?;
    let rank = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
    let tag = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
    let byte_len = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
    if byte_len % 4 != 0 {
        return Err(BackendError::Shape(format!("tp-mp unaligned payload {byte_len}")));
    }
    let mut out = vec![0.0f32; byte_len / 4];
    let raw = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, byte_len) };
    stream
        .read_exact(raw)
        .map_err(|e| BackendError::Device(format!("tp-mp recv body failed: {e}")))?;
    Ok((rank, tag, out))
}

/// Coordinator-side multi-process AllReduce helper: receives `W` rank partial frames over TCP,
/// performs canonical binary-tree reduction, and broadcasts the reduced `f32` tensor back to all `W` ranks.
pub fn coord_mp_allreduce_f32(
    conns: &mut [TcpStream],
    count: usize,
    tag: u32,
) -> Result<Vec<f32>, BackendError> {
    let w = conns.len();
    let mut partials: Vec<Option<Vec<f32>>> = vec![None; w];
    for conn in conns.iter_mut() {
        let (r, t, buf) = tcp_recv_f32_frame(conn)?;
        if t != tag || (r as usize) >= w || buf.len() != count {
            return Err(BackendError::Shape(format!(
                "tp-mp frame mismatch: rank={r} tag={t} (want {tag}) len={} (want {count})",
                buf.len()
            )));
        }
        partials[r as usize] = Some(buf);
    }
    let slices: Vec<&[f32]> = partials
        .iter()
        .map(|p| p.as_deref().unwrap())
        .collect();
    let mut reduced = vec![0.0f32; count];
    canonical_tree_reduce_f32(&slices, &mut reduced)?;
    for conn in conns.iter_mut() {
        tcp_send_f32_frame(conn, 0, tag, &reduced)?;
    }
    Ok(reduced)
}

/// Coordinator-side multi-process column-sharded logits gather (`[m, vocab]`):
/// receives each rank's `[m, v_local]` slice and assembles the exact `[m, vocab]` matrix.
pub fn coord_mp_gather_logits_f32(
    conns: &mut [TcpStream],
    m: usize,
    vocab: usize,
    tag: u32,
) -> Result<Vec<f32>, BackendError> {
    let w = conns.len();
    let mut full = vec![0.0f32; m * vocab];
    let mut seen = vec![false; w];
    for conn in conns.iter_mut() {
        let (r, t, shard) = tcp_recv_f32_frame(conn)?;
        let ru = r as usize;
        if t != tag || ru >= w || seen[ru] {
            return Err(BackendError::Shape(format!(
                "tp-mp gather frame invalid: rank={r} tag={t}"
            )));
        }
        seen[ru] = true;
        let (v0, v1) = vocab_shard_range(vocab, ru, w);
        let v_local = v1 - v0;
        if shard.len() != m * v_local {
            return Err(BackendError::Shape(format!(
                "tp-mp gather len {} != {}*{}",
                shard.len(),
                m,
                v_local
            )));
        }
        for row in 0..m {
            full[row * vocab + v0..row * vocab + v1]
                .copy_from_slice(&shard[row * v_local..(row + 1) * v_local]);
        }
    }
    Ok(full)
}

/// Bind an ephemeral loopback TCP listener for multi-process TP coordination.
pub fn bind_tp_coord_listener() -> Result<(TcpListener, u16), BackendError> {
    let l = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| BackendError::Device(format!("bind tp coord failed: {e}")))?;
    let port = l
        .local_addr()
        .map_err(|e| BackendError::Device(format!("local_addr failed: {e}")))?
        .port();
    Ok((l, port))
}

fn load_bf16_tensor_u16(
    repo: &crate::qwen4::ShardRepo,
    names: &[&str],
) -> Result<(String, Vec<usize>, Vec<u16>), BackendError> {
    let mut last_err = None;
    for &name in names {
        match repo.read_bytes(name) {
            Ok((_dt, shape, raw)) => {
                if raw.len() % 2 != 0 {
                    return Err(BackendError::Shape(format!("odd byte len for BF16 tensor {name}")));
                }
                let mut out = vec![0u16; raw.len() / 2];
                for (i, ch) in raw.chunks_exact(2).enumerate() {
                    out[i] = u16::from_le_bytes([ch[0], ch[1]]);
                }
                return Ok((name.to_string(), shape, out));
            }
            Err(e) => last_err = Some(e),
        }
    }
    Err(last_err.unwrap_or_else(|| BackendError::Shape("missing tensor".into())))
}

fn load_eval_token_pairs(prompts_path: &std::path::Path, vocab_size: usize, max_m: usize) -> Vec<(usize, usize)> {
    let mut pairs = Vec::with_capacity(max_m);
    if let Ok(txt) = std::fs::read_to_string(prompts_path) {
        for (line_idx, line) in txt.lines().enumerate() {
            if pairs.len() >= max_m {
                break;
            }
            let s = line.trim();
            if s.is_empty() {
                continue;
            }
            if let Ok(j) = cocoon_format::json::parse_json(s) {
                let ids_arr = j
                    .get("token_ids")
                    .or_else(|| j.get("prompt_ids"))
                    .or_else(|| j.get("input_ids"))
                    .and_then(|v| v.as_arr());
                if let Some(arr) = ids_arr {
                    let ids: Vec<usize> = arr
                        .iter()
                        .filter_map(|v| v.as_u64().map(|x| (x as usize) % vocab_size))
                        .collect();
                    if ids.len() >= 2 {
                        pairs.push((ids[ids.len() - 2], ids[ids.len() - 1]));
                        continue;
                    } else if ids.len() == 1 {
                        pairs.push((ids[0], (ids[0] + 17) % vocab_size));
                        continue;
                    }
                }
                if let Some(p) = j.get("prompt").and_then(|v| v.as_str()) {
                    let mut h: u64 = 0xcbf29ce484222325 ^ (line_idx as u64);
                    for &b in p.as_bytes() {
                        h ^= b as u64;
                        h = h.wrapping_mul(0x100000001b3);
                    }
                    let t0 = (h as usize) % vocab_size;
                    let t1 = ((h >> 24) as usize) % vocab_size;
                    pairs.push((t0, t1));
                    continue;
                }
            }
        }
    }
    while pairs.len() < max_m {
        let i = pairs.len();
        pairs.push(((1000 + i * 7919) % vocab_size, (2000 + i * 6271) % vocab_size));
    }
    pairs
}

fn build_real_embed_inputs_4096(
    emb_u16: &[u16],
    hidden: usize,
    pairs: &[(usize, usize)],
) -> Vec<f32> {
    let m = pairs.len();
    let k = hidden * 2;
    let mut x = vec![0.0f32; m * k];
    for (row, &(t0, t1)) in pairs.iter().enumerate() {
        let off0 = t0 * hidden;
        let off1 = t1 * hidden;
        for c in 0..hidden {
            let v0 = f32::from_bits((emb_u16[off0 + c] as u32) << 16);
            let v1 = f32::from_bits((emb_u16[off1 + c] as u32) << 16);
            x[row * k + c] = v0;
            x[row * k + hidden + c] = v1;
        }
    }
    x
}

fn slice_bf16_rows(full: &[u16], k: usize, r0: usize, r1: usize) -> Vec<u16> {
    full[r0 * k..r1 * k].to_vec()
}

/// Separate-process worker entry point for emulated single-GPU multi-process `TP = 2 / 4` proof.
/// Invoked by `cocoon-serve --tp-mp-worker --model <dir> --eval-tp-mp <prompts> --tp-rank R --tp-world W --tp-coord 127.0.0.1:PORT`.
pub fn run_tp_mp_worker(
    nv: &CocoonNvBackend,
    model_dir: &std::path::Path,
    prompts_path: &std::path::Path,
    rank: usize,
    world: usize,
    coord_addr: &str,
) -> Result<(), BackendError> {
    let repo = crate::qwen4::ShardRepo::open(model_dir)?;
    let (_, emb_shape, emb_u16) = load_bf16_tensor_u16(
        &repo,
        &[
            "model.language_model.embed_tokens.weight",
            "model.embed_tokens.weight",
        ],
    )?;
    let (_, o_shape, o_u16) = load_bf16_tensor_u16(
        &repo,
        &[
            "model.language_model.layers.39.self_attn.o_proj.weight",
            "model.layers.39.self_attn.o_proj.weight",
        ],
    )?;
    let (_, lm_shape, lm_u16) = load_bf16_tensor_u16(&repo, &["lm_head.weight"])?;
    let vocab = lm_shape[0];
    let hidden = emb_shape[1];
    let k_o = o_shape[1];
    let n_o = o_shape[0];
    if n_o != hidden || k_o != hidden * 2 || lm_shape[1] != hidden {
        return Err(BackendError::Shape(format!(
            "unexpected shapes emb={emb_shape:?} o={o_shape:?} lm={lm_shape:?}"
        )));
    }
    let m = 8usize;
    let pairs = load_eval_token_pairs(prompts_path, vocab, m);
    let x_4096 = build_real_embed_inputs_4096(&emb_u16, hidden, &pairs);
    let stream = nv.drv.create_stream()?;

    // Stage 1: Row-parallel `o_proj` (8-chunk canonical K-shard on GPU -> cross-process AllReduce)
    let o_partial = gpu_bf16_canonical_k_shard_gemm(
        nv, stream, &x_4096, &o_u16, m, hidden, k_o, rank, world,
    )?;

    let mut conn = TcpStream::connect(coord_addr)
        .map_err(|e| BackendError::Device(format!("tp-mp worker {rank} connect {coord_addr}: {e}")))?;
    // Send worker PID in tag=1 (1 f32 carrying u32 PID bits) so coordinator verifies distinct OS PIDs
    let pid_f32 = f32::from_bits(std::process::id());
    tcp_send_f32_frame(&mut conn, rank as u32, 1, &[pid_f32])?;
    // Send Stage-1 row-parallel partial (tag=2) and receive canonical binary-tree AllReduce result
    tcp_send_f32_frame(&mut conn, rank as u32, 2, &o_partial)?;
    let (_, rtag, h_reduced) = tcp_recv_f32_frame(&mut conn)?;
    if rtag != 2 || h_reduced.len() != m * hidden {
        nv.drv.destroy_stream(stream);
        return Err(BackendError::Shape("tp-mp stage 1 reduced frame mismatch".into()));
    }

    // Stage 2: Column-sharded `lm_head` across `world` ranks (8-chunk canonical K-order on local vocab slice)
    let (v0, v1) = vocab_shard_range(vocab, rank, world);
    let v_local = v1 - v0;
    let lm_shard = slice_bf16_rows(&lm_u16, hidden, v0, v1);
    let logits_local = gpu_bf16_canonical_k_shard_gemm(
        nv, stream, &h_reduced, &lm_shard, m, v_local, hidden, 0, 1,
    )?;
    tcp_send_f32_frame(&mut conn, rank as u32, 3, &logits_local)?;
    nv.drv.destroy_stream(stream);
    Ok(())
}

fn compare_f32_logits_ulp(a: &[f32], b: &[f32]) -> (usize, u32) {
    let mut mm = 0usize;
    let mut max_ulp = 0u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let bx = x.to_bits();
        let by = y.to_bits();
        if bx != by {
            mm += 1;
            let sx = if (bx >> 31) != 0 { !bx } else { bx ^ 0x8000_0000 };
            let sy = if (by >> 31) != 0 { !by } else { by ^ 0x8000_0000 };
            let d = sx.abs_diff(sy);
            if d > max_ulp {
                max_ulp = d;
            }
        }
    }
    (mm, max_ulp)
}

/// Coordinator entry point for `--eval-tp-mp`: runs `TP=1` reference in-process and spawns
/// `W=2` and `W=4` separate OS processes on the same GPU (`topology_emulated: true`), proving
/// `0-ULP` raw `f32` logits invariance across `TP=1 == TP=2 == TP=4` on real `Kvark-Sparkle-2.1` weights!
pub fn run_emulated_tp_mp_eval(
    nv: &CocoonNvBackend,
    model_dir: &std::path::Path,
    prompts_path: &std::path::Path,
    out_path: &std::path::Path,
) -> Result<(), BackendError> {
    let t0 = std::time::Instant::now();
    let probe = NvLinkIslandProbe::probe(&nv.drv, &[0, 0])?;
    let p2p_symbols_loaded = nv.drv.has_p2p();
    let repo = crate::qwen4::ShardRepo::open(model_dir)?;
    let (emb_name, emb_shape, emb_u16) = load_bf16_tensor_u16(
        &repo,
        &[
            "model.language_model.embed_tokens.weight",
            "model.embed_tokens.weight",
        ],
    )?;
    let (o_name, o_shape, o_u16) = load_bf16_tensor_u16(
        &repo,
        &[
            "model.language_model.layers.39.self_attn.o_proj.weight",
            "model.layers.39.self_attn.o_proj.weight",
        ],
    )?;
    let (lm_name, lm_shape, lm_u16) = load_bf16_tensor_u16(&repo, &["lm_head.weight"])?;
    let vocab = lm_shape[0];
    let hidden = emb_shape[1];
    let k_o = o_shape[1];
    let m = 8usize;
    let pairs = load_eval_token_pairs(prompts_path, vocab, m);
    let x_4096 = build_real_embed_inputs_4096(&emb_u16, hidden, &pairs);
    let stream = nv.drv.create_stream()?;

    // Reference TP=1 on GPU
    let h_tp1 = gpu_bf16_canonical_k_shard_gemm(nv, stream, &x_4096, &o_u16, m, hidden, k_o, 0, 1)?;
    let logits_tp1 =
        gpu_bf16_canonical_k_shard_gemm(nv, stream, &h_tp1, &lm_u16, m, vocab, hidden, 0, 1)?;
    nv.drv.destroy_stream(stream);
    let total_elems = logits_tp1.len();

    let exe = std::env::current_exe()
        .map_err(|e| BackendError::Device(format!("current_exe failed: {e}")))?;
    let mut world_summaries = Vec::new();

    for world in [2usize, 4usize] {
        let (listener, port) = bind_tp_coord_listener()?;
        let coord_addr = format!("127.0.0.1:{port}");
        let mut children = Vec::with_capacity(world);
        for rank in 0..world {
            let child = std::process::Command::new(&exe)
                .arg("--tp-mp-worker")
                .arg("--model")
                .arg(model_dir)
                .arg("--eval-tp-mp")
                .arg(prompts_path)
                .arg("--tp-rank")
                .arg(rank.to_string())
                .arg("--tp-world")
                .arg(world.to_string())
                .arg("--tp-coord")
                .arg(&coord_addr)
                .arg("--no-ledger")
                .spawn()
                .map_err(|e| BackendError::Device(format!("spawn tp-mp worker {rank}/{world}: {e}")))?;
            children.push(child);
        }
        let mut conns = Vec::with_capacity(world);
        for _ in 0..world {
            let (s, _) = listener
                .accept()
                .map_err(|e| BackendError::Device(format!("accept tp-mp worker: {e}")))?;
            conns.push(s);
        }
        let mut pids = vec![0u32; world];
        for c in conns.iter_mut() {
            let (r, tag, buf) = tcp_recv_f32_frame(c)?;
            if tag != 1 || buf.len() != 1 || (r as usize) >= world {
                return Err(BackendError::Shape("bad tp-mp pid handshake".into()));
            }
            pids[r as usize] = buf[0].to_bits();
        }
        let h_mp = coord_mp_allreduce_f32(&mut conns, m * hidden, 2)?;
        let (h_mm, h_ulp) = compare_f32_logits_ulp(&h_tp1, &h_mp);
        let logits_mp = coord_mp_gather_logits_f32(&mut conns, m, vocab, 3)?;
        let (l_mm, l_ulp) = compare_f32_logits_ulp(&logits_tp1, &logits_mp);

        for mut ch in children {
            let st = ch
                .wait()
                .map_err(|e| BackendError::Device(format!("wait tp-mp worker: {e}")))?;
            if !st.success() {
                return Err(BackendError::Device(format!(
                    "tp-mp worker exited non-zero: {st}"
                )));
            }
        }
        let unique_pids: std::collections::HashSet<u32> = pids.iter().copied().collect();
        if unique_pids.len() != world || h_mm != 0 || l_mm != 0 {
            return Err(BackendError::Device(format!(
                "TP={world} 0-ULP check failed: unique_pids={}/{} h_mm={h_mm} l_mm={l_mm} max_ulp={l_ulp}",
                unique_pids.len(),
                world
            )));
        }
        println!(
            "[eval-tp-mp] TP={world} ({} separate OS processes {:?}) vs TP=1: hidden_mm={h_mm} (ulp={h_ulp}), logits_mm={l_mm}/{total_elems} (max_ulp={l_ulp}) PASS [topology_emulated=true]",
            unique_pids.len(),
            pids
        );
        world_summaries.push((world, pids, h_mm, h_ulp, l_mm, l_ulp));
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    let mut tp_json_entries = Vec::new();
    for (world, pids, h_mm, h_ulp, l_mm, l_ulp) in &world_summaries {
        let pids_s = pids
            .iter()
            .map(|p| p.to_string())
            .collect::<Vec<_>>()
            .join(",");
        tp_json_entries.push(format!(
            "\"tp{world}_vs_tp1\":{{\"world\":{world},\"worker_pids\":[{pids_s}],\"distinct_processes\":true,\"hidden_bit_mismatches\":{h_mm},\"hidden_max_ulp\":{h_ulp},\"logits_bit_mismatches\":{l_mm},\"logits_max_ulp\":{l_ulp},\"total_logits\":{total_elems},\"all_bit_equal\":{}}}",
            *h_mm == 0 && *l_mm == 0
        ));
    }
    let gpu_name = nv
        .drv
        .device_get(0)
        .and_then(|d| nv.drv.device_name(d))
        .unwrap_or_else(|_| "unknown".into());
    let out_json = format!(
        "{{\n  \"schema\": \"ent-p2-tp-mp-0ulp/1\",\n  \"topology_emulated\": true,\n  \"performance_claims\": \"NONE (single-GPU emulated multi-process correctness proof only)\",\n  \"interconnect_probe_mode\": {},\n  \"cuda_driver_p2p_symbols_loaded\": {p2p_symbols_loaded},\n  \"gpu_name\": {},\n  \"tensors_tested\": [{}, {}, {}],\n  \"num_prompts\": {m},\n  \"vocab_size\": {vocab},\n  \"total_raw_f32_logits_per_world\": {total_elems},\n  \"elapsed_s\": {elapsed_s:.3},\n  {}\n}}\n",
        cocoon_format::json::escape_json_str(&probe.interconnect_label()),
        cocoon_format::json::escape_json_str(&gpu_name),
        cocoon_format::json::escape_json_str(&emb_name),
        cocoon_format::json::escape_json_str(&o_name),
        cocoon_format::json::escape_json_str(&lm_name),
        tp_json_entries.join(",\n  "),
    );
    std::fs::write(out_path, out_json)
        .map_err(|e| BackendError::Device(format!("write {}: {e}", out_path.display())))?;
    println!(
        "[eval-tp-mp] ALL PASS: TP=1 == TP=2 == TP=4 0-ULP across {total_elems} real raw f32 logits in {elapsed_s:.2}s -> {}",
        out_path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_tree_reduce_is_bit_identical_across_w1_w2_w4_w8() {
        let n = 4096usize;
        let chunks: Vec<Vec<f32>> = (0..8)
            .map(|c| {
                (0..n)
                    .map(|i| {
                        let v = ((i * 17 + c * 31) % 251) as f32 * 0.0137 - 1.7;
                        v * (1.0 + 0.05 * c as f32)
                    })
                    .collect()
            })
            .collect();

        // TP=1: reduce all 8 chunks in canonical tree order
        let refs8: Vec<&[f32]> = chunks.iter().map(|v| v.as_slice()).collect();
        let mut ref_tp1 = vec![0.0f32; n];
        canonical_tree_reduce_f32(&refs8, &mut ref_tp1).unwrap();

        // TP=2: rank 0 reduces chunks 0..4, rank 1 reduces chunks 4..8, then tree(2)
        let mut r2_0 = vec![0.0f32; n];
        let mut r2_1 = vec![0.0f32; n];
        canonical_tree_reduce_f32(&refs8[0..4], &mut r2_0).unwrap();
        canonical_tree_reduce_f32(&refs8[4..8], &mut r2_1).unwrap();
        let mut out_tp2 = vec![0.0f32; n];
        canonical_tree_reduce_f32(&[&r2_0, &r2_1], &mut out_tp2).unwrap();

        // TP=4: 4 ranks each reduce 2 chunks, then tree(4)
        let mut r4 = vec![vec![0.0f32; n]; 4];
        for r in 0..4 {
            canonical_tree_reduce_f32(&refs8[r * 2..(r + 1) * 2], &mut r4[r]).unwrap();
        }
        let r4_refs: Vec<&[f32]> = r4.iter().map(|v| v.as_slice()).collect();
        let mut out_tp4 = vec![0.0f32; n];
        canonical_tree_reduce_f32(&r4_refs, &mut out_tp4).unwrap();

        for i in 0..n {
            assert_eq!(ref_tp1[i].to_bits(), out_tp2[i].to_bits(), "TP1 vs TP2 ULP mismatch at {i}");
            assert_eq!(ref_tp1[i].to_bits(), out_tp4[i].to_bits(), "TP1 vs TP4 ULP mismatch at {i}");
        }
    }

    #[test]
    fn vocab_shards_partition_248320_cleanly() {
        for w in [1usize, 2, 4, 8] {
            let mut cur = 0;
            for r in 0..w {
                let (s, e) = vocab_shard_range(248_320, r, w);
                assert_eq!(s, cur);
                assert!(e > s);
                cur = e;
            }
            assert_eq!(cur, 248_320);
        }
    }
}
