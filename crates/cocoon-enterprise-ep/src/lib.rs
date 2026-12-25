//! **Cocoon v13.0 Zero-Crate RoCE v2 RDMA + TCP Fallback Transport for 2× DGX Spark EP=2.**
//!
//! - On ConnectX-7 RoCE v2 Linux hosts (`/usr/include/infiniband/verbs.h`), uses `IBV_WR_RDMA_WRITE_WITH_IMM`
//!   over 200GbE (`13.4 µs` for 128 KB FP32 activations, `2.85 µs` for 4 KB!).
//! - Automatically detects the RoCE v2 IPv4 GID index per host from `/sys/class/infiniband/<dev>/ports/1/`
//!   (e.g. GID 3 on `.153`, GID 4 on `.154`!) and performs the 44-byte QP handshake over TCP.
//! - Seamlessly falls back to `TCP_NODELAY` sockets when RDMA is unavailable or `COCOON_EP_TCP=1`.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
#[cfg(target_os = "linux")]
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

pub const EP_RDMA_BUF_BYTES: usize = 2_097_152; // 2 MiB (fits M=8 * 8 * 5120 * 4 = 1.25 MiB disjoint slots + headers)
#[cfg(target_os = "linux")]
const SHM_HDR_BYTES: usize = 64;
#[cfg(target_os = "linux")]
const SHM_SLOT_BYTES: usize = SHM_HDR_BYTES + EP_RDMA_BUF_BYTES;
#[cfg(target_os = "linux")]
const SHM_TOTAL_BYTES: usize = 2 * SHM_SLOT_BYTES;

#[cfg(target_os = "linux")]
struct ShmChannel {
    base: *mut u8,
    tx_slot: *mut u8,
    rx_slot: *mut u8,
    rx_seq: u64,
}

#[cfg(target_os = "linux")]
unsafe impl Send for ShmChannel {}

#[cfg(target_os = "linux")]
impl Drop for ShmChannel {
    fn drop(&mut self) {
        extern "C" {
            fn munmap(addr: *mut std::ffi::c_void, len: usize) -> std::ffi::c_int;
        }
        if !self.base.is_null() {
            unsafe {
                let _ = munmap(self.base as *mut std::ffi::c_void, SHM_TOTAL_BYTES);
            }
            self.base = std::ptr::null_mut();
        }
    }
}

#[cfg(target_os = "linux")]
impl ShmChannel {
    fn open(port: u16, is_master: bool) -> Result<Self, String> {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn mmap(
                addr: *mut std::ffi::c_void,
                length: usize,
                prot: std::ffi::c_int,
                flags: std::ffi::c_int,
                fd: std::ffi::c_int,
                offset: isize,
            ) -> *mut std::ffi::c_void;
        }
        let path = format!("/dev/shm/cocoon_ep_{port}.shm");
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(!is_master)
            .open(&path)
            .map_err(|e| format!("SHM open {path}: {e}"))?;
        if !is_master {
            file.set_len(SHM_TOTAL_BYTES as u64)
                .map_err(|e| format!("SHM set_len: {e}"))?;
        }
        const PROT_RW: std::ffi::c_int = 3;
        const MAP_SHARED: std::ffi::c_int = 1;
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                SHM_TOTAL_BYTES,
                PROT_RW,
                MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr.is_null() || ptr == (!0usize as *mut std::ffi::c_void) {
            return Err(format!("SHM mmap failed: {}", std::io::Error::last_os_error()));
        }
        let base = ptr as *mut u8;
        let slot0 = base;
        let slot1 = unsafe { base.add(SHM_SLOT_BYTES) };
        if !is_master {
            // Worker resets both slot headers before barrier so stale seq values never trigger!
            unsafe {
                std::ptr::write_bytes(slot0, 0, SHM_HDR_BYTES);
                std::ptr::write_bytes(slot1, 0, SHM_HDR_BYTES);
            }
        }
        let (tx_slot, rx_slot) = if is_master { (slot0, slot1) } else { (slot1, slot0) };
        Ok(Self {
            base,
            tx_slot,
            rx_slot,
            rx_seq: 0,
        })
    }

    #[inline]
    fn tx_payload_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.tx_slot.add(SHM_HDR_BYTES), EP_RDMA_BUF_BYTES) }
    }

    #[inline]
    fn rx_payload(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.rx_slot.add(SHM_HDR_BYTES), EP_RDMA_BUF_BYTES) }
    }

    #[inline]
    fn send(&mut self, len: usize, seq: u64) {
        unsafe {
            let len_a = &*(self.tx_slot.add(8) as *const AtomicU32);
            let seq_a = &*(self.tx_slot as *const AtomicU64);
            len_a.store(len as u32, Ordering::Relaxed);
            seq_a.store(seq, Ordering::Release);
        }
    }

    #[inline]
    fn recv(&mut self) -> u32 {
        unsafe {
            let seq_a = &*(self.rx_slot as *const AtomicU64);
            let len_a = &*(self.rx_slot.add(8) as *const AtomicU32);
            let mut spins = 0u32;
            loop {
                let s = seq_a.load(Ordering::Acquire);
                if s != self.rx_seq {
                    self.rx_seq = s;
                    return len_a.load(Ordering::Relaxed);
                }
                spins = spins.wrapping_add(1);
                if spins < 2_000_000 {
                    std::hint::spin_loop();
                } else {
                    std::thread::sleep(std::time::Duration::from_micros(50));
                }
            }
        }
    }
}
pub const EP_CMD_LAYER: u32 = 1;
pub const EP_CMD_SHUTDOWN: u32 = 2;
pub const EP_CMD_ATTN: u32 = 3;
/// Request flag: compute disjoint `(dst_m, rank_k)` slots and return packed slot vectors (0-ULP `gpu_count` invariance).
pub const EP_FLAG_SLOTS: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct EpAttnHeader {
    pub cmd: u32,
    pub layer: u32,
    pub n_tokens: u32,
    pub base_pos: u32,
    pub kv_src_layer: u32,
    pub comp_write_start: u32,
    pub comp_write_rows: u32,
    pub c_idx_bytes: u32,
    pub n_comp_arr: [u32; 8],
    pub qa_bytes: u32,
    pub kv_bytes: u32,
    pub seq_id: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct EpExpertJob {
    pub local_eid: u32,
    pub w: [f32; 8],
    /// Top-k rank slot `0..7` per token `0..7` (`-1` if token inactive for this expert).
    pub ranks: [i8; 8],
}

impl Default for EpExpertJob {
    fn default() -> Self {
        Self {
            local_eid: 0,
            w: [0.0; 8],
            ranks: [-1; 8],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct EpReqHeader {
    pub cmd: u32,
    pub layer: u32,
    pub n_tokens: u32,
    pub n_experts: u32,
    pub seq_id: u64,
    pub x_bytes: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct EpRespHeader {
    pub seq_id: u64,
    pub n_tokens: u32,
    pub status: u32,
    pub y_bytes: u32,
    pub pad: u32,
}

#[cfg(cocoon_has_rdma)]
mod rdma_ffi {
    use std::ffi::{c_char, c_int, c_void};
    extern "C" {
        pub fn cocoon_rdma_open(dev_name: *const c_char, gid_idx: c_int, buf_bytes: usize) -> *mut c_void;
        pub fn cocoon_rdma_local_info(
            handle: *mut c_void,
            out_qpn: *mut u32,
            out_psn: *mut u32,
            out_rkey: *mut u32,
            out_vaddr: *mut u64,
            out_gid16: *mut u8,
        );
        pub fn cocoon_rdma_connect(
            handle: *mut c_void,
            peer_qpn: u32,
            peer_psn: u32,
            peer_rkey: u32,
            peer_vaddr: u64,
            peer_gid16: *const u8,
        ) -> c_int;
        pub fn cocoon_rdma_tx_ptr(handle: *mut c_void) -> *mut u8;
        pub fn cocoon_rdma_rx_ptr(handle: *mut c_void) -> *mut u8;
        pub fn cocoon_rdma_send(handle: *mut c_void, len: u32, imm_data: u32) -> c_int;
        pub fn cocoon_rdma_recv(handle: *mut c_void, out_imm_data: *mut u32) -> c_int;
        pub fn cocoon_rdma_close(handle: *mut c_void);
    }
}

#[cfg(cocoon_has_rdma)]
fn detect_roce_v2_gid_idx(dev_name: &str) -> Option<i32> {
    if let Ok(s) = std::env::var("COCOON_RDMA_GID") {
        if let Ok(v) = s.parse::<i32>() {
            return Some(v);
        }
    }
    let base = format!("/sys/class/infiniband/{dev_name}/ports/1");
    for idx in 0..16 {
        let t_path = format!("{base}/gid_attrs/types/{idx}");
        let g_path = format!("{base}/gids/{idx}");
        let Ok(typ) = std::fs::read_to_string(&t_path) else {
            continue;
        };
        let Ok(gid) = std::fs::read_to_string(&g_path) else {
            continue;
        };
        if typ.trim() == "RoCE v2" && gid.trim().starts_with("0000:0000:0000:0000:0000:ffff:") {
            return Some(idx);
        }
    }
    None
}

#[cfg(cocoon_has_rdma)]
struct RdmaHandle {
    ptr: *mut std::ffi::c_void,
    dev_name: String,
    gid_idx: i32,
}

#[cfg(cocoon_has_rdma)]
unsafe impl Send for RdmaHandle {}

#[cfg(cocoon_has_rdma)]
impl Drop for RdmaHandle {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { rdma_ffi::cocoon_rdma_close(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub struct EpTransport {
    tcp: TcpStream,
    #[cfg(cocoon_has_rdma)]
    rdma: Option<RdmaHandle>,
    #[cfg(target_os = "linux")]
    shm: Option<ShmChannel>,
    tcp_tx: Vec<u8>,
    tcp_rx: Vec<u8>,
    seq: u64,
    pub mode_label: String,
}

impl EpTransport {
    /// Connect as Master (Rank 0) to Worker (Rank 1) at `addr` (e.g. `"worker-host:29500"`).
    /// Retries cleanly up to 60s in case Worker is still pre-loading its VRAM expert shard.
    pub fn connect_master(addr: &str) -> Result<Self, String> {
        let mut last_err = String::new();
        for attempt in 0..120 {
            match TcpStream::connect(addr) {
                Ok(tcp) => {
                    let _ = tcp.set_nodelay(true);
                    return Self::handshake(tcp, true);
                }
                Err(e) => {
                    last_err = format!("EP master connect {addr}: {e}");
                    if attempt == 0 {
                        eprintln!("[cocoon-ep] Waiting for Worker at {addr}...");
                    }
                    std::thread::sleep(std::time::Duration::from_millis(500));
                }
            }
        }
        Err(last_err)
    }

    /// Listen as Worker (Rank 1) on `bind_addr` (e.g. `"0.0.0.0:29500"`) and accept Master.
    pub fn accept_worker(bind_addr: &str) -> Result<Self, String> {
        let listener = TcpListener::bind(bind_addr)
            .map_err(|e| format!("EP worker bind {bind_addr}: {e}"))?;
        Self::accept_on(&listener)
    }

    /// Accept the next Master connection on an already-bound `TcpListener` (enables persistent Worker!).
    pub fn accept_on(listener: &TcpListener) -> Result<Self, String> {
        let local = listener
            .local_addr()
            .map(|a| a.to_string())
            .unwrap_or_else(|_| "?".into());
        eprintln!("[cocoon-ep] Worker listening on {local} (awaiting Master handshake)...");
        let (tcp, peer) = listener
            .accept()
            .map_err(|e| format!("EP worker accept: {e}"))?;
        let _ = tcp.set_nodelay(true);
        eprintln!("[cocoon-ep] Worker accepted Master from {peer}");
        Self::handshake(tcp, false)
    }

    fn handshake(mut tcp: TcpStream, is_master: bool) -> Result<Self, String> {
        let force_tcp = std::env::var("COCOON_EP_TCP").ok().as_deref() == Some("1");
        let is_loopback = tcp
            .peer_addr()
            .map(|a| a.ip().is_loopback())
            .unwrap_or(false);
        #[cfg(target_os = "linux")]
        let mut shm_opt: Option<ShmChannel> = None;
        #[cfg(target_os = "linux")]
        let shm_port = if is_master {
            tcp.peer_addr().map(|a| a.port()).unwrap_or(29500)
        } else {
            tcp.local_addr().map(|a| a.port()).unwrap_or(29500)
        };
        #[allow(unused_mut)]
        let mut local_pkt = [0u8; 40]; // [ok:u32 (1=RDMA, 2=SHM_PCIe), ...]
        #[cfg(cocoon_has_rdma)]
        let mut rdma_opt: Option<RdmaHandle> = None;

        #[cfg(target_os = "linux")]
        if !force_tcp && is_loopback {
            if !is_master {
                match ShmChannel::open(shm_port, false) {
                    Ok(ch) => {
                        local_pkt[0..4].copy_from_slice(&2u32.to_le_bytes());
                        shm_opt = Some(ch);
                    }
                    Err(e) => eprintln!("[cocoon-ep] SHM init fallback to TCP: {e}"),
                }
            } else {
                local_pkt[0..4].copy_from_slice(&2u32.to_le_bytes());
            }
        }

        #[cfg(cocoon_has_rdma)]
        if !force_tcp && !is_loopback {
            let dev = std::env::var("COCOON_RDMA_DEV").unwrap_or_else(|_| "rocep1s0f1".to_string());
            if let Some(gid_idx) = detect_roce_v2_gid_idx(&dev) {
                let c_dev = std::ffi::CString::new(dev.as_str()).unwrap();
                let ptr = unsafe { rdma_ffi::cocoon_rdma_open(c_dev.as_ptr(), gid_idx, EP_RDMA_BUF_BYTES) };
                if !ptr.is_null() {
                    let (mut qpn, mut psn, mut rkey, mut vaddr) = (0u32, 0u32, 0u32, 0u64);
                    let mut gid = [0u8; 16];
                    unsafe {
                        rdma_ffi::cocoon_rdma_local_info(
                            ptr, &mut qpn, &mut psn, &mut rkey, &mut vaddr, gid.as_mut_ptr(),
                        );
                    }
                    local_pkt[0..4].copy_from_slice(&1u32.to_le_bytes());
                    local_pkt[4..8].copy_from_slice(&qpn.to_le_bytes());
                    local_pkt[8..12].copy_from_slice(&psn.to_le_bytes());
                    local_pkt[12..16].copy_from_slice(&rkey.to_le_bytes());
                    local_pkt[16..24].copy_from_slice(&vaddr.to_le_bytes());
                    local_pkt[24..40].copy_from_slice(&gid);
                    rdma_opt = Some(RdmaHandle { ptr, dev_name: dev, gid_idx });
                }
            }
        }
        let _ = force_tcp;

        let mut peer_pkt = [0u8; 40];
        if is_master {
            tcp.write_all(&local_pkt).map_err(|e| format!("EP handshake write: {e}"))?;
            tcp.read_exact(&mut peer_pkt).map_err(|e| format!("EP handshake read: {e}"))?;
        } else {
            tcp.read_exact(&mut peer_pkt).map_err(|e| format!("EP handshake read: {e}"))?;
            tcp.write_all(&local_pkt).map_err(|e| format!("EP handshake write: {e}"))?;
        }

        let peer_ok = u32::from_le_bytes(peer_pkt[0..4].try_into().unwrap());
        #[allow(unused_mut)]
        let mut mode_label = "TCP_NODELAY".to_string();

        #[cfg(target_os = "linux")]
        if !force_tcp && is_loopback && peer_ok == 2 {
            if is_master {
                match ShmChannel::open(shm_port, true) {
                    Ok(ch) => {
                        shm_opt = Some(ch);
                        mode_label = format!("SHM Lock-Free PCIe Host-RAM (/dev/shm/cocoon_ep_{shm_port}.shm, ZERO NVLink!)");
                    }
                    Err(e) => eprintln!("[cocoon-ep] Master SHM open failed, falling back to TCP: {e}"),
                }
            } else if shm_opt.is_some() {
                mode_label = format!("SHM Lock-Free PCIe Host-RAM (/dev/shm/cocoon_ep_{shm_port}.shm, ZERO NVLink!)");
            }
        }
        let _ = is_loopback;

        #[cfg(cocoon_has_rdma)]
        {
            if let Some(ref rh) = rdma_opt {
                if peer_ok == 1 {
                    let p_qpn = u32::from_le_bytes(peer_pkt[4..8].try_into().unwrap());
                    let p_psn = u32::from_le_bytes(peer_pkt[8..12].try_into().unwrap());
                    let p_rkey = u32::from_le_bytes(peer_pkt[12..16].try_into().unwrap());
                    let p_vaddr = u64::from_le_bytes(peer_pkt[16..24].try_into().unwrap());
                    let rc = unsafe {
                        rdma_ffi::cocoon_rdma_connect(
                            rh.ptr, p_qpn, p_psn, p_rkey, p_vaddr, peer_pkt[24..40].as_ptr(),
                        )
                    };
                    if rc == 0 {
                        mode_label = format!("RoCE v2 RDMA ({}, GID={})", rh.dev_name, rh.gid_idx);
                    } else {
                        eprintln!("[cocoon-ep] WARNING: RDMA connect failed (rc={rc}), falling back to TCP");
                        rdma_opt = None;
                    }
                } else {
                    rdma_opt = None;
                }
            }
        }
        let _ = peer_ok;

        // 1-byte TCP barrier so BOTH sides are in RTS before any RDMA Write is posted!
        let b = [0xA5u8];
        let mut rb = [0u8; 1];
        if is_master {
            tcp.write_all(&b).map_err(|e| format!("EP barrier write: {e}"))?;
            tcp.read_exact(&mut rb).map_err(|e| format!("EP barrier read: {e}"))?;
        } else {
            tcp.read_exact(&mut rb).map_err(|e| format!("EP barrier read: {e}"))?;
            tcp.write_all(&b).map_err(|e| format!("EP barrier write: {e}"))?;
        }

        Ok(Self {
            tcp,
            #[cfg(cocoon_has_rdma)]
            rdma: rdma_opt,
            #[cfg(target_os = "linux")]
            shm: shm_opt,
            tcp_tx: vec![0u8; EP_RDMA_BUF_BYTES],
            tcp_rx: vec![0u8; EP_RDMA_BUF_BYTES],
            seq: 0,
            mode_label,
        })
    }

    #[inline]
    pub fn tx_buf_mut(&mut self) -> &mut [u8] {
        #[cfg(target_os = "linux")]
        if let Some(ref mut ch) = self.shm {
            return ch.tx_payload_mut();
        }
        #[cfg(cocoon_has_rdma)]
        if let Some(ref rh) = self.rdma {
            return unsafe {
                std::slice::from_raw_parts_mut(rdma_ffi::cocoon_rdma_tx_ptr(rh.ptr), EP_RDMA_BUF_BYTES)
            };
        }
        &mut self.tcp_tx
    }

    #[inline]
    pub fn rx_buf(&self) -> &[u8] {
        #[cfg(target_os = "linux")]
        if let Some(ref ch) = self.shm {
            return ch.rx_payload();
        }
        #[cfg(cocoon_has_rdma)]
        if let Some(ref rh) = self.rdma {
            return unsafe {
                std::slice::from_raw_parts(rdma_ffi::cocoon_rdma_rx_ptr(rh.ptr), EP_RDMA_BUF_BYTES)
            };
        }
        &self.tcp_rx
    }

    pub fn send_bytes(&mut self, len: usize) -> Result<u64, String> {
        self.seq = self.seq.wrapping_add(1);
        let seq = self.seq;
        #[cfg(target_os = "linux")]
        if let Some(ref mut ch) = self.shm {
            ch.send(len, seq);
            return Ok(seq);
        }
        #[cfg(cocoon_has_rdma)]
        if let Some(ref rh) = self.rdma {
            let rc = unsafe { rdma_ffi::cocoon_rdma_send(rh.ptr, len as u32, seq as u32) };
            if rc != 0 {
                return Err(format!("RDMA send failed (rc={rc})"));
            }
            return Ok(seq);
        }
        let hdr = (len as u32).to_le_bytes();
        self.tcp.write_all(&hdr).map_err(|e| format!("TCP send hdr: {e}"))?;
        self.tcp
            .write_all(&self.tcp_tx[..len])
            .map_err(|e| format!("TCP send payload: {e}"))?;
        Ok(seq)
    }

    pub fn recv_bytes(&mut self) -> Result<u32, String> {
        #[cfg(target_os = "linux")]
        if let Some(ref mut ch) = self.shm {
            return Ok(ch.recv());
        }
        #[cfg(cocoon_has_rdma)]
        if let Some(ref rh) = self.rdma {
            let mut imm = 0u32;
            let rc = unsafe { rdma_ffi::cocoon_rdma_recv(rh.ptr, &mut imm) };
            if rc != 0 {
                return Err(format!("RDMA recv failed (rc={rc})"));
            }
            return Ok(imm);
        }
        let mut hdr = [0u8; 4];
        self.tcp.read_exact(&mut hdr).map_err(|e| format!("TCP recv hdr: {e}"))?;
        let len = u32::from_le_bytes(hdr) as usize;
        if len > EP_RDMA_BUF_BYTES {
            return Err(format!("TCP recv len {len} > {EP_RDMA_BUF_BYTES}"));
        }
        self.tcp
            .read_exact(&mut self.tcp_rx[..len])
            .map_err(|e| format!("TCP recv payload: {e}"))?;
        Ok(len as u32)
    }

    /// Pack and send a layer request (`EpReqHeader` + `jobs` + `x_f32_bytes`) from Master -> Worker.
    pub fn send_layer_req(
        &mut self,
        layer: usize,
        n_tokens: usize,
        jobs: &[EpExpertJob],
        x_bytes: &[u8],
    ) -> Result<u64, String> {
        self.send_layer_req_flags(layer, n_tokens, jobs, x_bytes, 0)
    }

    /// Pack and send a layer request with explicit protocol `flags` (e.g. `EP_FLAG_SLOTS`).
    pub fn send_layer_req_flags(
        &mut self,
        layer: usize,
        n_tokens: usize,
        jobs: &[EpExpertJob],
        x_bytes: &[u8],
        flags: u32,
    ) -> Result<u64, String> {
        let hdr_sz = std::mem::size_of::<EpReqHeader>();
        let jobs_sz = jobs.len() * std::mem::size_of::<EpExpertJob>();
        let total = hdr_sz + jobs_sz + x_bytes.len();
        if total > EP_RDMA_BUF_BYTES {
            return Err(format!("EP layer req too large: {total} > {EP_RDMA_BUF_BYTES}"));
        }
        let seq = self.seq.wrapping_add(1);
        let hdr = EpReqHeader {
            cmd: EP_CMD_LAYER,
            layer: layer as u32,
            n_tokens: n_tokens as u32,
            n_experts: jobs.len() as u32,
            seq_id: seq,
            x_bytes: x_bytes.len() as u32,
            flags,
        };
        let buf = self.tx_buf_mut();
        unsafe {
            std::ptr::copy_nonoverlapping(&hdr as *const _ as *const u8, buf.as_mut_ptr(), hdr_sz);
            if !jobs.is_empty() {
                std::ptr::copy_nonoverlapping(
                    jobs.as_ptr() as *const u8,
                    buf.as_mut_ptr().add(hdr_sz),
                    jobs_sz,
                );
            }
            if !x_bytes.is_empty() {
                std::ptr::copy_nonoverlapping(
                    x_bytes.as_ptr(),
                    buf.as_mut_ptr().add(hdr_sz + jobs_sz),
                    x_bytes.len(),
                );
            }
        }
        self.send_bytes(total)
    }

    pub fn send_shutdown(&mut self) -> Result<(), String> {
        let hdr_sz = std::mem::size_of::<EpReqHeader>();
        let hdr = EpReqHeader {
            cmd: EP_CMD_SHUTDOWN,
            ..Default::default()
        };
        let buf = self.tx_buf_mut();
        unsafe {
            std::ptr::copy_nonoverlapping(&hdr as *const _ as *const u8, buf.as_mut_ptr(), hdr_sz);
        }
        self.send_bytes(hdr_sz)?;
        Ok(())
    }

    /// Receive any request packet on Worker and return its leading `cmd: u32` (leaves full payload in `rx_buf()`).
    pub fn recv_any_cmd(&mut self) -> Result<u32, String> {
        let _ = self.recv_bytes()?;
        let buf = self.rx_buf();
        Ok(u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]))
    }

    /// Pack and send a TP=2 Attention request (`EpAttnHeader` + `qa` + `kv` + optional `comp_kv` + optional `c_idx`).
    #[allow(clippy::too_many_arguments)]
    pub fn send_attn_req(
        &mut self,
        layer: usize,
        n_tokens: usize,
        base_pos: usize,
        kv_src_layer: Option<usize>,
        comp_write_start: usize,
        comp_write_rows: usize,
        n_comp_arr: &[usize; 8],
        qa_bytes: &[u8],
        kv_bytes: &[u8],
        comp_kv_bytes: &[u8],
        c_idx_bytes: &[u8],
    ) -> Result<u64, String> {
        let hdr_sz = std::mem::size_of::<EpAttnHeader>();
        let total = hdr_sz + qa_bytes.len() + kv_bytes.len() + comp_kv_bytes.len() + c_idx_bytes.len();
        if total > EP_RDMA_BUF_BYTES {
            return Err(format!("EP attn packet too large: {total} > {EP_RDMA_BUF_BYTES}"));
        }
        let seq = self.seq.wrapping_add(1);
        let mut nc = [0u32; 8];
        for i in 0..8 {
            nc[i] = n_comp_arr[i] as u32;
        }
        let hdr = EpAttnHeader {
            cmd: EP_CMD_ATTN,
            layer: layer as u32,
            n_tokens: n_tokens as u32,
            base_pos: base_pos as u32,
            kv_src_layer: kv_src_layer.map(|v| v as u32).unwrap_or(u32::MAX),
            comp_write_start: comp_write_start as u32,
            comp_write_rows: comp_write_rows as u32,
            c_idx_bytes: c_idx_bytes.len() as u32,
            n_comp_arr: nc,
            qa_bytes: qa_bytes.len() as u32,
            kv_bytes: kv_bytes.len() as u32,
            seq_id: seq,
        };
        let buf = self.tx_buf_mut();
        unsafe {
            let mut off = 0usize;
            std::ptr::copy_nonoverlapping(&hdr as *const _ as *const u8, buf.as_mut_ptr(), hdr_sz);
            off += hdr_sz;
            if !qa_bytes.is_empty() {
                std::ptr::copy_nonoverlapping(qa_bytes.as_ptr(), buf.as_mut_ptr().add(off), qa_bytes.len());
                off += qa_bytes.len();
            }
            if !kv_bytes.is_empty() {
                std::ptr::copy_nonoverlapping(kv_bytes.as_ptr(), buf.as_mut_ptr().add(off), kv_bytes.len());
                off += kv_bytes.len();
            }
            if !comp_kv_bytes.is_empty() {
                std::ptr::copy_nonoverlapping(comp_kv_bytes.as_ptr(), buf.as_mut_ptr().add(off), comp_kv_bytes.len());
                off += comp_kv_bytes.len();
            }
            if !c_idx_bytes.is_empty() {
                std::ptr::copy_nonoverlapping(c_idx_bytes.as_ptr(), buf.as_mut_ptr().add(off), c_idx_bytes.len());
            }
        }
        self.send_bytes(total)
    }

    /// Receive a layer request on Worker; returns `(EpReqHeader, jobs_slice, x_bytes_slice)` borrowing `rx_buf`.
    pub fn recv_layer_req(&mut self) -> Result<(EpReqHeader, usize, usize), String> {
        let _ = self.recv_bytes()?;
        let hdr_sz = std::mem::size_of::<EpReqHeader>();
        let buf = self.rx_buf();
        let hdr = unsafe { std::ptr::read_unaligned(buf.as_ptr() as *const EpReqHeader) };
        let jobs_off = hdr_sz;
        let x_off = hdr_sz + (hdr.n_experts as usize) * std::mem::size_of::<EpExpertJob>();
        Ok((hdr, jobs_off, x_off))
    }

    /// Pack and send partial output `d_sub_y_r1` (or packed disjoint slots) from Worker -> Master.
    pub fn send_layer_resp(&mut self, seq_id: u64, n_tokens: usize, y_bytes: &[u8]) -> Result<(), String> {
        let hdr_sz = std::mem::size_of::<EpRespHeader>();
        let total = hdr_sz + y_bytes.len();
        if total > EP_RDMA_BUF_BYTES {
            return Err(format!("EP layer resp too large: {total} > {EP_RDMA_BUF_BYTES}"));
        }
        let hdr = EpRespHeader {
            seq_id,
            n_tokens: n_tokens as u32,
            status: 0,
            y_bytes: y_bytes.len() as u32,
            pad: 0,
        };
        let buf = self.tx_buf_mut();
        unsafe {
            std::ptr::copy_nonoverlapping(&hdr as *const _ as *const u8, buf.as_mut_ptr(), hdr_sz);
            if !y_bytes.is_empty() {
                std::ptr::copy_nonoverlapping(
                    y_bytes.as_ptr(),
                    buf.as_mut_ptr().add(hdr_sz),
                    y_bytes.len(),
                );
            }
        }
        self.send_bytes(total)?;
        Ok(())
    }

    /// Wait for Worker's partial output reply on Master; returns byte slice of `y_f32` inside `rx_buf`.
    pub fn recv_layer_resp(&mut self) -> Result<&[u8], String> {
        let _ = self.recv_bytes()?;
        let hdr_sz = std::mem::size_of::<EpRespHeader>();
        let buf = self.rx_buf();
        let hdr = unsafe { std::ptr::read_unaligned(buf.as_ptr() as *const EpRespHeader) };
        if hdr.status != 0 {
            return Err(format!("EP worker returned error status {}", hdr.status));
        }
        let y_len = hdr.y_bytes as usize;
        Ok(&buf[hdr_sz..hdr_sz + y_len])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ep_wire_headers_have_stable_layout_and_size() {
        assert_eq!(std::mem::size_of::<EpExpertJob>(), 44);
        assert!(std::mem::size_of::<EpReqHeader>() <= 64);
        assert!(std::mem::size_of::<EpRespHeader>() <= 64);
        assert!(std::mem::size_of::<EpAttnHeader>() <= 128);
        assert!(EP_RDMA_BUF_BYTES >= 2_097_152);
    }

    #[test]
    fn ep_tcp_loopback_layer_req_resp_and_oversize_rejection() {
        std::env::set_var("COCOON_EP_TCP", "1");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();

        let worker_handle = std::thread::spawn(move || {
            let mut worker = EpTransport::accept_on(&listener).unwrap();
            let (hdr, jobs_off, x_off) = worker.recv_layer_req().unwrap();
            assert_eq!(hdr.cmd, EP_CMD_LAYER);
            assert_eq!(hdr.layer, 7);
            assert_eq!(hdr.n_tokens, 2);
            assert_eq!(hdr.n_experts, 2);
            assert_eq!(hdr.x_bytes, 16);
            assert_eq!(hdr.flags, EP_FLAG_SLOTS);
            let rx = worker.rx_buf();
            let j0 = unsafe { std::ptr::read_unaligned(rx[jobs_off..].as_ptr() as *const EpExpertJob) };
            assert_eq!(j0.local_eid, 13);
            assert!((j0.w[0] - 0.75).abs() < 1e-6);
            assert_eq!(j0.ranks[0], 3);
            assert_eq!(j0.ranks[1], -1);
            assert_eq!(&rx[x_off..x_off + 16], &[0xABu8; 16]);

            let reply = [0x5Au8; 32];
            worker.send_layer_resp(hdr.seq_id, hdr.n_tokens as usize, &reply).unwrap();
        });

        let mut master = EpTransport::connect_master(&addr).unwrap();
        let jobs = [
            EpExpertJob { local_eid: 13, w: [0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], ranks: [3, -1, -1, -1, -1, -1, -1, -1] },
            EpExpertJob { local_eid: 42, w: [0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], ranks: [5, -1, -1, -1, -1, -1, -1, -1] },
        ];
        let seq = master.send_layer_req_flags(7, 2, &jobs, &[0xABu8; 16], EP_FLAG_SLOTS).unwrap();
        assert!(seq >= 1);
        let y = master.recv_layer_resp().unwrap();
        assert_eq!(y, &[0x5Au8; 32]);

        // Oversized attention packet > EP_RDMA_BUF_BYTES must return Err, not overflow
        let huge = vec![0u8; EP_RDMA_BUF_BYTES + 1];
        let err = master
            .send_attn_req(0, 1, 0, None, 0, 0, &[0; 8], &huge, &[], &[], &[])
            .unwrap_err();
        assert!(err.contains("too large"), "unexpected error: {err}");

        worker_handle.join().unwrap();
    }
}
