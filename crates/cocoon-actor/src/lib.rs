//! Cocoon Weight-Stationary Actor Fabric (`cocoon-actor`):
//! - Encapsulates routed activations as **3,648-byte LatentMoE MTU Token Packets**
//!   (64-byte header + 3,584 FP8 latent dims — fits in ONE single 4 KB InfiniBand/RDMA frame!).
//! - Implements an **Elevator Micro-Batcher** per Expert Actor to lift sparse MoE GEMM
//!   density from `M=1` to `M>=32..64` without global All-to-All layer barriers.
//! - Abstracts intra-node (Laptop RTX 5070 + Arc 140T + CPU + NVMe) and inter-node
//!   (LAN RTX 4090 + 2x cable-connected DGX Spark GB10 RDMA) behind ONE `PacketTransport` trait!

use cocoon_core::MemoryTier;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

/// 64-byte aligned routing header for a LatentMoE activation packet.
/// Paired with Kimi K3.1's 3,584-byte FP8 latent activation = **3,648 bytes (< 4 KB RDMA MTU)**.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub struct TokenPacketHeader {
    pub req_id: u64,
    pub token_pos: u32,
    pub layer_id: u16,
    pub target_expert_id: u16,
    pub qos_deadline_us: u32,
    pub payload_bytes: u32,
    pub flags: u32,
    pub router_weight_bits: u32,
    pub reserved: [u8; 32],
}

#[derive(Debug, Clone)]
pub struct TokenPacket {
    pub header: TokenPacketHeader,
    pub latent_payload: Vec<u8>,
}

impl TokenPacket {
    pub fn new(req_id: u64, token_pos: u32, layer_id: u16, expert_id: u16, payload: Vec<u8>) -> Self {
        let len = payload.len() as u32;
        Self {
            header: TokenPacketHeader {
                req_id,
                token_pos,
                layer_id,
                target_expert_id: expert_id,
                qos_deadline_us: 150,
                payload_bytes: len,
                flags: 0,
                router_weight_bits: 1.0f32.to_bits(),
                reserved: [0; 32],
            },
            latent_payload: payload,
        }
    }

    pub fn wire_bytes(&self) -> usize {
        std::mem::size_of::<TokenPacketHeader>() + self.latent_payload.len()
    }
}

/// Transport trait decoupling single-node lock-free queues from future multi-node RDMA/Perseus
/// links (e.g., connecting Laptop + LAN RTX 4090 + 2x cable-linked DGX Sparks).
pub trait PacketTransport: Send + Sync {
    fn send(&self, target_actor: u32, pkt: TokenPacket);
    fn recv_batch(&self, actor_id: u32, max_packets: usize) -> Vec<TokenPacket>;
}

/// Single-node in-memory transport (Phase 1); swap in `RdmaPerseusTransport` for Phase 3 clusters.
#[derive(Default, Clone)]
pub struct LocalRingTransport {
    queues: Arc<Mutex<HashMap<u32, VecDeque<TokenPacket>>>>,
}

impl LocalRingTransport {
    pub fn new() -> Self {
        Self::default()
    }
}

impl PacketTransport for LocalRingTransport {
    fn send(&self, target_actor: u32, pkt: TokenPacket) {
        let mut map = self.queues.lock().unwrap();
        map.entry(target_actor).or_default().push_back(pkt);
    }

    fn recv_batch(&self, actor_id: u32, max_packets: usize) -> Vec<TokenPacket> {
        let mut map = self.queues.lock().unwrap();
        let Some(q) = map.get_mut(&actor_id) else {
            return Vec::new();
        };
        let n = q.len().min(max_packets);
        q.drain(..n).collect()
    }
}

/// Weight-Stationary Expert Actor pinned to a specific `MemoryTier` with an **Elevator Micro-Batcher**.
#[derive(Debug, Clone)]
pub struct ExpertActor {
    pub actor_id: u32,
    pub layer_id: u16,
    pub expert_id: u16,
    pub tier: MemoryTier,
    pub target_tile_m: usize,
    pending: Vec<TokenPacket>,
}

impl ExpertActor {
    pub fn new(actor_id: u32, layer_id: u16, expert_id: u16, tier: MemoryTier, target_tile_m: usize) -> Self {
        Self {
            actor_id,
            layer_id,
            expert_id,
            tier,
            target_tile_m,
            pending: Vec::with_capacity(target_tile_m),
        }
    }

    /// Pull arriving token packets from transport and fire a micro-batch when the elevator hits
    /// `target_tile_m` (or `force_flush` is triggered by SLA deadline).
    pub fn poll_elevator(
        &mut self,
        transport: &dyn PacketTransport,
        force_flush: bool,
    ) -> Option<Vec<TokenPacket>> {
        let room = self.target_tile_m.saturating_sub(self.pending.len());
        if room > 0 {
            let mut arrived = transport.recv_batch(self.actor_id, room);
            self.pending.append(&mut arrived);
        }
        if self.pending.len() >= self.target_tile_m || (force_flush && !self.pending.is_empty()) {
            let batch = std::mem::take(&mut self.pending);
            self.pending.reserve(self.target_tile_m);
            Some(batch)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kimi_k3_latent_packet_fits_inside_single_4kb_rdma_mtu() {
        let pkt = TokenPacket::new(1, 42, 0, 17, vec![0u8; 3584]);
        assert_eq!(std::mem::size_of::<TokenPacketHeader>(), 64);
        assert_eq!(pkt.wire_bytes(), 3648);
        assert!(pkt.wire_bytes() <= 4096);
    }

    #[test]
    fn elevator_micro_batcher_coalesces_across_requests() {
        let transport = LocalRingTransport::new();
        let mut actor = ExpertActor::new(7, 0, 7, MemoryTier::Tier0Vram, 4);

        for req in 0..3 {
            transport.send(7, TokenPacket::new(req, 0, 0, 7, vec![1u8; 64]));
        }
        assert!(actor.poll_elevator(&transport, false).is_none());

        // 4th packet fills target tile M=4 and fires immediately!
        transport.send(7, TokenPacket::new(3, 0, 0, 7, vec![1u8; 64]));
        let batch = actor.poll_elevator(&transport, false).expect("elevator should fire at M=4");
        assert_eq!(batch.len(), 4);
    }
}
