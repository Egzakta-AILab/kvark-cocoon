//! Work Order #3 (W4 / Arena C) — Reusable Multi-GPU Pipeline Parallelism Block (`blocks::pp_stage`).
//!
//! Provides deterministic, 0-ULP `gpu_count`-invariant (`1 == 2 == 4 == 6 == 8`) layer-partitioned
//! pipeline parallelism across PCIe-only multi-GPU workstations (`2x/4x/6x/8x RTX 5090` and
//! `2x/4x/8x RTX PRO 6000 96 GB`) with ZERO NVLink requirement and ZERO external crates.
//!
//! Why Pipeline Parallelism guarantees 0-ULP `gpu_count` invariance by construction:
//! - Every transformer layer `l in 0..L` executes the exact same kernels on the exact same `f32`
//!   hidden state tensor in the exact same order regardless of `gpu_count` (`1, 2, 4, 6, 8`).
//! - Stage boundaries transfer only `[M, state_dim]` `f32` activations over PCIe host RAM
//!   (`G - 1` transfers per forward step instead of `2 * L` all-reduces).
//! - At concurrency `B >= 2`, deterministic micro-batching splits active slots across stages so
//!   all `G` GPUs execute simultaneously while preserving row-independent 0-ULP bit identity.

use std::sync::mpsc::{self, Receiver, Sender};

/// Parsed multi-GPU pipeline configuration (from `--gpus 0,1,...` or `COCOON_PP_GPUS=0,1,...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PpTopology {
    /// Physical CUDA device ordinals in stage order (`len >= 1`).
    pub gpu_ordinals: Vec<i32>,
    /// Inclusive-start, exclusive-end physical layer range `[start, end)` per stage.
    pub stage_ranges: Vec<(usize, usize)>,
    /// Interconnect label recorded in `/health` and Schema v3 evidence (Amendment 5 B4).
    pub interconnect_label: String,
    /// Whether NVLink P2P is explicitly disabled (forced PCIe host-RAM staging for Arena C proof).
    pub force_pcie_only: bool,
}

impl PpTopology {
    /// Parse `COCOON_PP_GPUS` (e.g. `"0,1"`, `"0,1,2,3"`, `"0,1,2,3,4,5,6,7"`) or fallback to single GPU.
    pub fn from_env_or_single(
        default_ordinal: i32,
        num_layers: usize,
        min_stage0_layers: usize,
    ) -> Result<Self, String> {
        let raw = std::env::var("COCOON_PP_GPUS").ok().unwrap_or_default();
        let trimmed = raw.trim();
        let ordinals = if trimmed.is_empty() {
            vec![default_ordinal]
        } else {
            let mut out = Vec::new();
            for part in trimmed.split(',') {
                let p = part.trim();
                if p.is_empty() {
                    continue;
                }
                let ord = p
                    .parse::<i32>()
                    .map_err(|_| format!("invalid GPU ordinal '{p}' in COCOON_PP_GPUS='{trimmed}'"))?;
                if ord < 0 {
                    return Err(format!("negative GPU ordinal {ord} in COCOON_PP_GPUS"));
                }
                out.push(ord);
            }
            if out.is_empty() {
                vec![default_ordinal]
            } else {
                out
            }
        };
        Self::new(ordinals, num_layers, min_stage0_layers)
    }

    /// Build a balanced deterministic layer partition across `gpu_ordinals`.
    /// `min_stage0_layers` guarantees prelude layers (e.g. Qwen4 PLE at layer 2 -> `min_stage0_layers = 3`)
    /// always reside on Stage 0 alongside `embed_tokens`.
    pub fn new(
        gpu_ordinals: Vec<i32>,
        num_layers: usize,
        min_stage0_layers: usize,
    ) -> Result<Self, String> {
        let g = gpu_ordinals.len();
        if g == 0 {
            return Err("PpTopology requires at least 1 GPU ordinal".into());
        }
        if g > num_layers {
            return Err(format!(
                "PpTopology gpu_count ({g}) exceeds num_layers ({num_layers})"
            ));
        }
        // Reject duplicate ordinals so two stages never contend on one CUDA device by accident.
        for i in 0..g {
            for j in (i + 1)..g {
                if gpu_ordinals[i] == gpu_ordinals[j] {
                    return Err(format!(
                        "duplicate GPU ordinal {} in PpTopology {:?}",
                        gpu_ordinals[i], gpu_ordinals
                    ));
                }
            }
        }
        let stage_ranges = Self::partition_layers(num_layers, g, min_stage0_layers)?;
        let force_pcie_only = std::env::var("COCOON_PP_ALLOW_P2P").ok().as_deref() != Some("1");
        let interconnect_label = if g == 1 {
            "single_gpu".to_string()
        } else if force_pcie_only {
            format!("pcie_only_host_staged_pp{g} (NVLink unused)")
        } else {
            format!("pp{g}_peer_or_pcie")
        };
        Ok(Self {
            gpu_ordinals,
            stage_ranges,
            interconnect_label,
            force_pcie_only,
        })
    }

    /// Deterministic balanced layer partition across `num_gpus` stages.
    /// Extra remainder layers are assigned to earlier stages (`0..rem`) unless `min_stage0_layers`
    /// requires shifting layers into Stage 0.
    pub fn partition_layers(
        num_layers: usize,
        num_gpus: usize,
        min_stage0_layers: usize,
    ) -> Result<Vec<(usize, usize)>, String> {
        if num_gpus == 0 || num_gpus > num_layers {
            return Err(format!(
                "invalid layer partition: num_layers={num_layers}, num_gpus={num_gpus}"
            ));
        }
        if num_gpus == 1 {
            return Ok(vec![(0, num_layers)]);
        }
        let base_first = (num_layers / num_gpus) + usize::from(num_layers % num_gpus != 0);
        let stage0_len = base_first.max(min_stage0_layers);
        let rem_layers = num_layers.saturating_sub(stage0_len);
        let rem_gpus = num_gpus - 1;
        if rem_layers < rem_gpus {
            return Err(format!(
                "cannot satisfy min_stage0_layers={min_stage0_layers} with num_layers={num_layers}, num_gpus={num_gpus}"
            ));
        }
        let mut ranges = Vec::with_capacity(num_gpus);
        ranges.push((0, stage0_len));
        let q = rem_layers / rem_gpus;
        let r = rem_layers % rem_gpus;
        let mut cur = stage0_len;
        for i in 0..rem_gpus {
            let take = q + usize::from(i < r);
            ranges.push((cur, cur + take));
            cur += take;
        }
        debug_assert_eq!(cur, num_layers);
        Ok(ranges)
    }

    #[inline]
    pub fn gpu_count(&self) -> usize {
        self.gpu_ordinals.len()
    }

    #[inline]
    pub fn is_distributed(&self) -> bool {
        self.gpu_ordinals.len() > 1
    }
}

/// Deterministic micro-batch split for pipelining `B` concurrent slots across `G` pipeline stages.
/// Preserves exact slot ordering so batched decode remains 0-ULP identical to `G = 1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PpMicroBatchSchedule {
    /// Non-empty contiguous index ranges `(start_idx, end_idx)` into the caller's `sids` slice.
    pub micro_ranges: Vec<(usize, usize)>,
}

impl PpMicroBatchSchedule {
    /// Partition `batch_size` slots into up to `num_stages` balanced micro-batches.
    /// - For `num_stages <= 1` or `batch_size <= 1`: single range `(0, batch_size)`.
    /// - For `batch_size >= num_stages`: exactly `num_stages` micro-batches (all GPUs busy!).
    /// - For `1 < batch_size < num_stages`: `batch_size` micro-batches of 1 slot each.
    pub fn plan(batch_size: usize, num_stages: usize) -> Self {
        if batch_size == 0 {
            return Self { micro_ranges: Vec::new() };
        }
        if num_stages <= 1 || batch_size == 1 {
            return Self { micro_ranges: vec![(0, batch_size)] };
        }
        let n_mb = batch_size.min(num_stages);
        let q = batch_size / n_mb;
        let r = batch_size % n_mb;
        let mut ranges = Vec::with_capacity(n_mb);
        let mut cur = 0usize;
        for i in 0..n_mb {
            let take = q + usize::from(i < r);
            ranges.push((cur, cur + take));
            cur += take;
        }
        debug_assert_eq!(cur, batch_size);
        Self { micro_ranges: ranges }
    }
}

/// Host-staged activation packet transferred over PCIe between adjacent pipeline stages (`r -> r+1`).
#[derive(Debug, Clone)]
pub struct PpActivationPacket {
    /// Micro-batch index within the current decode/prefill step (`0..n_mb`).
    pub micro_idx: usize,
    /// Number of token rows `M` in `hidden_f32`.
    pub m: usize,
    /// Stride in `f32` elements per token row (e.g. `H` for Qwen3.8, `hc_count * H` for Qwen4).
    pub state_dim: usize,
    /// Active batch slot IDs (empty for single-stream prefill/decode).
    pub sids: Vec<usize>,
    /// Sequence position per slot (or base position for single-stream).
    pub positions: Vec<usize>,
    /// Whether this packet is in prefill phase (drives phase-keyed kernel dispatch on every stage!).
    pub is_prefill: bool,
    /// Flat row-major `f32` hidden-state payload (`len == m * state_dim`), bit-exact over PCIe RAM.
    pub hidden_f32: Vec<f32>,
}

/// Generic multi-thread pipeline harness for executing any stage-partitioned model across `G`
/// dedicated OS threads (one per CUDA device ordinal) with pipelined micro-batch overlap.
///
/// Each worker thread owns its isolated CUDA context (`CocoonNvBackend::init(ordinal)`) and
/// executes `stage_fn(&mut state, pkt) -> Result<PpActivationPacket, String>`.
pub struct PpPipelineRunner {
    tx_in: Sender<Option<PpActivationPacket>>,
    rx_out: Receiver<Result<PpActivationPacket, String>>,
    handles: Vec<std::thread::JoinHandle<()>>,
    pub num_stages: usize,
}

impl PpPipelineRunner {
    /// Spawn `stages.len()` dedicated OS worker threads wired in a linear chain `0 -> 1 -> ... -> G-1`.
    pub fn spawn<S, F>(stages: Vec<(S, F)>) -> Self
    where
        S: Send + 'static,
        F: FnMut(&mut S, PpActivationPacket) -> Result<PpActivationPacket, String> + Send + 'static,
    {
        let num_stages = stages.len();
        assert!(num_stages >= 1, "PpPipelineRunner requires at least 1 stage");
        let (tx_head, mut cur_rx) = mpsc::channel::<Option<PpActivationPacket>>();
        let (tx_final, rx_final) = mpsc::channel::<Result<PpActivationPacket, String>>();
        let mut handles = Vec::with_capacity(num_stages);

        for (idx, (mut state, mut func)) in stages.into_iter().enumerate() {
            let is_last = idx + 1 == num_stages;
            let (next_tx_opt, next_rx_opt) = if is_last {
                (None, None)
            } else {
                let (t, r) = mpsc::channel::<Option<PpActivationPacket>>();
                (Some(t), Some(r))
            };
            let rx_me = cur_rx;
            let tx_done = tx_final.clone();
            let h = std::thread::Builder::new()
                .name(format!("cocoon-pp-stage-{idx}"))
                .spawn(move || {
                    while let Ok(Some(pkt)) = rx_me.recv() {
                        match func(&mut state, pkt) {
                            Ok(out_pkt) => {
                                if let Some(ref ntx) = next_tx_opt {
                                    if ntx.send(Some(out_pkt)).is_err() {
                                        break;
                                    }
                                } else {
                                    let _ = tx_done.send(Ok(out_pkt));
                                }
                            }
                            Err(e) => {
                                let _ = tx_done.send(Err(e));
                            }
                        }
                    }
                    if let Some(ntx) = next_tx_opt {
                        let _ = ntx.send(None);
                    }
                })
                .expect("failed to spawn cocoon-pp-stage worker thread");
            handles.push(h);
            if let Some(nrx) = next_rx_opt {
                cur_rx = nrx;
            } else {
                // Dummy receiver never used after loop terminates on is_last
                let (_dt, dr) = mpsc::channel();
                cur_rx = dr;
            }
        }
        Self {
            tx_in: tx_head,
            rx_out: rx_final,
            handles,
            num_stages,
        }
    }

    /// Push all micro-batches into Stage 0 (so all `G` stages overlap in flight!) and collect
    /// the completed outputs from Stage `G-1` in exact `micro_idx` order.
    pub fn run_micro_batches(
        &self,
        packets: Vec<PpActivationPacket>,
    ) -> Result<Vec<PpActivationPacket>, String> {
        let n = packets.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        for pkt in packets {
            self.tx_in
                .send(Some(pkt))
                .map_err(|_| "PP pipeline stage 0 channel closed".to_string())?;
        }
        let mut results = Vec::with_capacity(n);
        for _ in 0..n {
            let res = self
                .rx_out
                .recv()
                .map_err(|_| "PP pipeline final stage channel closed".to_string())??;
            results.push(res);
        }
        results.sort_by_key(|p| p.micro_idx);
        Ok(results)
    }
}

impl Drop for PpPipelineRunner {
    fn drop(&mut self) {
        let _ = self.tx_in.send(None);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pp_layer_partitions_cover_all_target_models_and_gpu_counts() {
        for &(layers, min_s0) in &[(40usize, 3usize), (48, 3), (60, 1), (64, 1)] {
            for &g in &[1usize, 2, 4, 6, 8] {
                let parts = PpTopology::partition_layers(layers, g, min_s0).unwrap();
                assert_eq!(parts.len(), g);
                assert_eq!(parts[0].0, 0);
                assert!(parts[0].1 - parts[0].0 >= min_s0 || g == 1);
                assert_eq!(parts[g - 1].1, layers);
                for i in 1..g {
                    assert_eq!(parts[i].0, parts[i - 1].1, "gap/overlap at stage {i}");
                    assert!(parts[i].1 > parts[i].0, "empty stage {i}");
                }
            }
        }
    }

    #[test]
    fn pp_gpu_count_invariance_zero_ulp_1_vs_2_vs_4_vs_6_vs_8() {
        // Prove mathematically and operationally that splitting a 48-layer non-linear f32 network
        // across 1, 2, 4, 6, and 8 dedicated pipeline threads with micro-batching B=1, 8, 32
        // produces 0-ULP bit-identical outputs on every element.
        let num_layers = 48usize;
        const DIM: usize = 16;
        let dim = DIM;
        let mut weights = vec![0.0f32; num_layers * DIM];
        let mut biases = vec![0.0f32; num_layers * DIM];
        let mut seed = 0xC0C0_0A48_2026_1213u64;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 32) as u32 % 2000) as f32 / 1000.0) - 1.0
        };
        for w in &mut weights { *w = 0.5 + 0.25 * next_f32(); }
        for b in &mut biases { *b = 0.1 * next_f32(); }

        fn apply_range(buf: &mut [f32], m: usize, r: (usize, usize), ws: &[f32], bs: &[f32]) {
            for l in r.0..r.1 {
                for row in 0..m {
                    let mut sum = 0.0f32;
                    for d in 0..DIM {
                        let v = buf[row * DIM + d];
                        sum += v * v;
                    }
                    let inv = 1.0f32 / (sum / (DIM as f32) + 1e-6).sqrt();
                    for d in 0..DIM {
                        let idx = row * DIM + d;
                        let x = buf[idx] * inv * ws[l * DIM + d] + bs[l * DIM + d];
                        let silu = x / (1.0f32 + (-x).exp());
                        buf[idx] += silu * 0.125;
                    }
                }
            }
        }

        for &batch in &[1usize, 8, 32] {
            let mut input = vec![0.0f32; batch * dim];
            for v in &mut input { *v = next_f32(); }

            // Single-GPU reference (G = 1)
            let mut ref_out = input.clone();
            apply_range(&mut ref_out, batch, (0, num_layers), &weights, &biases);

            for &g in &[1usize, 2, 4, 6, 8] {
                let parts = PpTopology::partition_layers(num_layers, g, 3).unwrap();
                let stages: Vec<_> = parts
                    .into_iter()
                    .map(|rng| {
                        let ws = weights.clone();
                        let bs = biases.clone();
                        (
                            (rng, ws, bs),
                            move |st: &mut ((usize, usize), Vec<f32>, Vec<f32>),
                                  mut pkt: PpActivationPacket|
                                  -> Result<PpActivationPacket, String> {
                                apply_range(&mut pkt.hidden_f32, pkt.m, st.0, &st.1, &st.2);
                                Ok(pkt)
                            },
                        )
                    })
                    .collect();
                let runner = PpPipelineRunner::spawn(stages);
                let sched = PpMicroBatchSchedule::plan(batch, g);
                let packets: Vec<_> = sched
                    .micro_ranges
                    .iter()
                    .enumerate()
                    .map(|(mi, &(s, e))| PpActivationPacket {
                        micro_idx: mi,
                        m: e - s,
                        state_dim: dim,
                        sids: (s..e).collect(),
                        positions: vec![0; e - s],
                        is_prefill: false,
                        hidden_f32: input[s * dim..e * dim].to_vec(),
                    })
                    .collect();
                let outs = runner.run_micro_batches(packets).unwrap();
                let mut flat = Vec::with_capacity(batch * dim);
                for o in outs {
                    flat.extend_from_slice(&o.hidden_f32);
                }
                assert_eq!(flat.len(), ref_out.len());
                for i in 0..ref_out.len() {
                    assert_eq!(
                        flat[i].to_bits(),
                        ref_out[i].to_bits(),
                        "gpu_count={g} B={batch} mismatch at elem {i}"
                    );
                }
            }
        }
    }
}
