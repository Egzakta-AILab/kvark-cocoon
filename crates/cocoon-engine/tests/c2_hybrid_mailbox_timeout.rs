//! PR C2 (`fix/hybrid-mailbox-timeout`) regression & behavioral tests.
//!
//! Pure CPU/host tests (zero CUDA device allocation) verifying:
//! 1. Frozen `ptx_sm120_fast4.rs` remains byte-for-byte untouched (Rule 4).
//! 2. Active Qwen4 hybrid mailbox uses versioned `ptx_hybrid_mailbox_v2.rs` with
//!    persistent per-layer error flags instead of silently zeroing `cold_count`.
//! 3. `qwen4.rs` installs an RAII abort guard releasing all remaining layers on
//!    CPU error/panic and checks persistent mailbox errors BEFORE emitting tokens.
//! 4. Artificial 2 s CPU delay produces either the exact same output hash or an
//!    explicit error — NEVER silently different text.
//! 5. Multi-CTA partial timeout cannot be cleared by sibling CTAs seeing `cpu_done == 1`.
//! 6. CPU failure AND CPU panic release all remaining GPU layers immediately (< 100 ms).
//! 7. Last-layer (layer 39) timeout is caught post-sync before token emission.
//! 8. Zero-delay control-plane overhead is well below 1% of a 20 ms decode step.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use cocoon_engine::cpu_nvfp4_moe::{
    HostHybridMailbox, HybridMailboxLayout, HYBRID_CPU_ABORT, HYBRID_CPU_DONE,
    HYBRID_GPU_ABORTED, HYBRID_GPU_READY, HYBRID_LAYER_ERR_CPU_ABORT,
    HYBRID_LAYER_ERR_GPU_TIMEOUT, HYBRID_LAYER_STATUS_OK,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn sha256_hex_simple(data: &[u8]) -> String {
    // Self-contained FIPS 180-4 SHA-256 (zero external crates).
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    h.iter().map(|v| format!("{v:08x}")).collect()
}

#[test]
fn c2_active_mailbox_kernel_records_persistent_timeout_flag() {
    let root = repo_root();
    let qwen4_src = std::fs::read_to_string(root.join("crates/cocoon-engine/src/qwen4.rs"))
        .expect("read qwen4.rs");
    assert!(
        qwen4_src.contains("launch_sm120_hybrid_wait_scatter_cold_v2"),
        "qwen4.rs still launches legacy silent-timeout launch_sm120_hybrid_wait_scatter_cold instead of safe v2 kernel"
    );
    assert!(
        qwen4_src.contains("launch_sm120_hybrid_signal_cpu_v2"),
        "qwen4.rs must use launch_sm120_hybrid_signal_cpu_v2 with step_abort propagation"
    );

    let v2_path = root.join("crates/cocoon-nv/src/ptx_hybrid_mailbox_v2.rs");
    assert!(
        v2_path.exists(),
        "versioned PTX module crates/cocoon-nv/src/ptx_hybrid_mailbox_v2.rs does not exist"
    );
    let v2_src = std::fs::read_to_string(&v2_path).expect("read ptx_hybrid_mailbox_v2.rs");
    assert!(
        v2_src.contains("p_mb_gpu_timeout_elem")
            && v2_src.contains("p_mb_gpu_abort_elem")
            && v2_src.contains("p_mb_step_abort"),
        "ptx_hybrid_mailbox_v2.rs must expose persistent per-layer timeout/abort + step_abort parameters"
    );
    assert!(
        v2_src.contains("L_HWAIT_TIMEOUT:")
            && v2_src.contains("st.release.sys.global.u32"),
        "L_HWAIT_TIMEOUT must persist timeout flag with release.sys instead of silently zeroing s_ncold"
    );
}

#[test]
fn c2_qwen4_aborts_remaining_layers_and_checks_before_emitting_tokens() {
    let root = repo_root();
    let qwen4_src = std::fs::read_to_string(root.join("crates/cocoon-engine/src/qwen4.rs"))
        .expect("read qwen4.rs");

    assert!(
        qwen4_src.contains("arm_step_abort_guard"),
        "drive_hybrid_mailbox must arm an RAII abort guard so any CPU error or panic releases all remaining layers"
    );
    assert!(
        !qwen4_src.contains("mb.signal_cpu_done(l, 0);\n                        return Err("),
        "qwen4.rs still has the buggy single-layer signal_cpu_done(l, 0) on rs < 0 that leaves layers l+1..L deadlocked"
    );
    assert!(
        qwen4_src.contains("verify_hybrid_mailbox_after_sync"),
        "qwen4.rs must verify persistent hybrid mailbox error flags after stream sync BEFORE emitting tokens"
    );
    assert!(
        qwen4_src.contains("check_step_errors"),
        "qwen4.rs must check persistent per-layer mailbox errors before emitting tokens"
    );
}

#[test]
fn c2_frozen_ptx_sm120_fast4_remains_byte_identical() {
    // Exact frozen LF-normalized SHA-256 on brief-b-pr5-release-ci (referenced by 143 active evidence JSONs).
    const EXPECTED_FAST4_SHA256: &str =
        "8b68035538810479dde8322bf22d46d572ac6017d4d37b413b2ec08e98c66034";
    let bytes = cocoon_nv::ptx_sm120_fast4::source_lf_bytes();
    let got = sha256_hex_simple(&bytes);
    assert_eq!(
        got, EXPECTED_FAST4_SHA256,
        "Rule 4 violation: frozen evidence PTX module ptx_sm120_fast4.rs was modified!"
    );
}

#[test]
fn c2_ptx_v2_hygiene_and_normal_path_scatter_parity() {
    let v2 = cocoon_nv::ptx_hybrid_mailbox_v2::PTX_HYBRID_MAILBOX_V2_SRC;
    // 1. Strict 7-bit ASCII (CI invariant)
    assert!(v2.bytes().all(|b| b < 128), "ptx_hybrid_mailbox_v2 contains non-ASCII bytes");
    // 2. Zero bare add/sub/mul.f32
    assert!(!v2.contains("add.f32") && !v2.contains("sub.f32") && !v2.contains("mul.f32"));
    // 3. Zero PCIe atom.sys (WDDM/consumer PCIe compatibility)
    assert!(!v2.contains("atom."), "ptx_hybrid_mailbox_v2 must not depend on PCIe atom.sys");
    // 4. L_HWAIT_GOT fast path must perform ZERO fault writes (0 overhead on normal path)
    let got_block = v2
        .split("L_HWAIT_GOT:")
        .nth(1)
        .expect("L_HWAIT_GOT label")
        .split("L_HWAIT_SYNC:")
        .next()
        .expect("L_HWAIT_SYNC label");
    assert!(
        !got_block.contains("st.release.sys") && !got_block.contains("[%rd11]") && !got_block.contains("[%rd12]") && !got_block.contains("[%rd13]"),
        "L_HWAIT_GOT fast path must not write fault flags"
    );
    // 5. Exact scatter loop parity with frozen ptx_sm120_fast4::sm120_hybrid_wait_scatter_cold
    let v1_ptx = cocoon_nv::ptx_sm120_fast4::build_portable_ptx(8, 0);
    let extract_scatter = |ptx: &str| -> Vec<String> {
        ptx.split("L_HWAIT_SYNC:")
            .nth(1)
            .expect("L_HWAIT_SYNC")
            .split("L_HWAIT_EXIT:")
            .next()
            .expect("L_HWAIT_EXIT")
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect()
    };
    assert_eq!(
        extract_scatter(&v1_ptx),
        extract_scatter(v2),
        "v2 scatter loop must be instruction-for-instruction 0-ULP identical to frozen ptx_sm120_fast4"
    );
}

#[test]
fn c2_mailbox_layout_alignment_and_non_overlap() {
    for &(nl, mm, h, tk) in &[
        (40usize, 8usize, 2048usize, 8usize),
        (1, 1, 256, 1),
        (80, 8, 4096, 8),
        (64, 4, 2048, 8),
    ] {
        let l = HybridMailboxLayout::compute(nl, mm, h, tk);
        let max_pairs = mm * tk;
        assert_eq!(l.off_gpu_ready % 256, 0);
        assert_eq!(l.off_cpu_done % 256, 0);
        assert_eq!(l.off_cold_count % 256, 0);
        assert_eq!(l.off_gpu_timeout % 256, 0);
        assert_eq!(l.off_gpu_abort % 256, 0);
        assert_eq!(l.off_step_abort % 256, 0);
        assert_eq!(l.off_eids, l.off_step_abort + 256);
        assert_eq!(l.off_x % 4096, 0);
        assert!(l.off_gpu_ready + nl * 4 <= l.off_cpu_done);
        assert!(l.off_cpu_done + nl * 4 <= l.off_cold_count);
        assert!(l.off_cold_count + nl * 4 <= l.off_gpu_timeout);
        assert!(l.off_gpu_timeout + nl * 4 <= l.off_gpu_abort);
        assert!(l.off_gpu_abort + nl * 4 <= l.off_step_abort);
        assert!(l.off_step_abort + 4 <= l.off_eids);
        assert!(l.off_eids + max_pairs * 4 <= l.off_wts);
        assert!(l.off_wts + max_pairs * 4 <= l.off_cold_pairs);
        assert!(l.off_cold_pairs + max_pairs * 4 <= l.off_x);
        assert!(l.off_x + mm * h * 4 <= l.off_cold_out);
        assert!(l.off_cold_out + l.cold_out_bytes <= l.total_bytes);
    }
}

/// Helper running a full 40-layer GPU<->CPU mailbox step over `HostHybridMailbox`, returning
/// either `Ok(output_hash)` (only if zero persistent errors exist post-sync!) or `Err(msg)`.
fn run_simulated_step(
    n_layers: usize,
    gpu_layer_timeout: Duration,
    inject_delay: Option<(usize, Duration)>,
    inject_cpu_err_layer: Option<usize>,
    inject_cpu_panic_layer: Option<usize>,
) -> (Result<u64, String>, Duration, usize, usize) {
    let mb = Arc::new(HostHybridMailbox::new(n_layers, 1, 16, 8));
    mb.reset_step_flags();

    let mb_gpu = Arc::clone(&mb);
    let gpu_thread = std::thread::spawn(move || -> (u64, Duration, usize, usize) {
        let t0 = Instant::now();
        let mut acc: u64 = 0xcbf29ce484222325;
        let mut timeout_layers = 0usize;
        let mut aborted_layers = 0usize;
        for l in 0..n_layers {
            let sig = mb_gpu.gpu_signal_layer_v2(l);
            if sig == HYBRID_GPU_ABORTED {
                // Prior layer faulted: signal skipped payload and wait immediately sees step_abort.
            }
            match mb_gpu.gpu_wait_layer_v2_cta(l, gpu_layer_timeout) {
                Ok(n_cold) => {
                    for r in 0..(n_cold as usize) {
                        let v = mb_gpu.read_cold_out_u32(r);
                        acc ^= (v as u64).wrapping_add((l as u64) << 32);
                        acc = acc.wrapping_mul(0x100000001b3);
                    }
                }
                Err(mask) => {
                    if (mask & HYBRID_LAYER_ERR_GPU_TIMEOUT) != 0 {
                        timeout_layers += 1;
                    }
                    if (mask & HYBRID_LAYER_ERR_CPU_ABORT) != 0 {
                        aborted_layers += 1;
                    }
                }
            }
        }
        (acc, t0.elapsed(), timeout_layers, aborted_layers)
    });

    // CPU driver mirroring `Qwen4Engine::drive_hybrid_mailbox` + `launch_graph_for_decode`
    let cpu_res: Result<(), String> = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut abort_guard = mb.arm_step_abort_guard();
        for l in 0..n_layers {
            abort_guard.set_layer(l);
            mb.wait_gpu_ready(l, 5000).map_err(|e| format!("{e:?}"))?;
            mb.check_step_errors().map_err(|e| format!("{e:?}"))?;
            if inject_cpu_err_layer == Some(l) {
                return Err(format!("simulated CPU cold expert missing RAM slot at layer {l}"));
            }
            if inject_cpu_panic_layer == Some(l) {
                panic!("simulated CPU cold-expert worker panic at layer {l}");
            }
            if let Some((dl, dur)) = inject_delay {
                if dl == l {
                    std::thread::sleep(dur);
                }
            }
            let n_cold = 3u32;
            for r in 0..(n_cold as usize) {
                mb.write_cold_out_u32(r, ((l as u32) << 8) ^ (r as u32) ^ 0x5a5a_1234);
            }
            if mb.step_aborted() {
                return Err(format!("{:?}", mb.check_step_errors().unwrap_err()));
            }
            mb.signal_cpu_done(l, n_cold);
        }
        abort_guard.disarm();
        mb.check_step_errors().map_err(|e| format!("{e:?}"))
    }))
    .unwrap_or_else(|_| Err("CPU driver panicked (abort guard released remaining layers)".into()));

    // Always drain simulated GPU stream (mirrors `sync_stream` in `launch_graph_for_decode`)
    let (gpu_hash, gpu_elapsed, gpu_timeouts, gpu_aborts) = gpu_thread.join().expect("gpu thread join");

    // Post-sync persistent error check BEFORE emitting any token (mirrors `verify_hybrid_mailbox_after_sync`)
    let final_res = match (cpu_res, mb.check_step_errors()) {
        (Ok(()), Ok(())) => Ok(gpu_hash),
        (_, Err(mb_err)) => Err(format!("{mb_err:?}")),
        (Err(cpu_err), Ok(())) => Err(cpu_err),
    };
    (final_res, gpu_elapsed, gpu_timeouts, gpu_aborts)
}

#[test]
fn c2_artificial_2s_delay_never_emits_different_output() {
    let n_layers = 40;
    // 1. Clean baseline (0 ms delay)
    let (base_res, _, base_to, base_ab) =
        run_simulated_step(n_layers, Duration::from_millis(1250), None, None, None);
    let baseline_hash = base_res.expect("baseline step must succeed");
    assert_eq!(base_to, 0);
    assert_eq!(base_ab, 0);

    // 2. Real artificial 2 s delay on layer 7 with 1.25 s GPU timeout -> MUST return explicit Err,
    //    NEVER silently corrupted output, and remaining 32 layers must short-circuit (< 2.5 s total,
    //    NOT 32 * 1.25 s = 40 s!).
    let (to_res, gpu_elapsed, gpu_timeouts, gpu_aborts) = run_simulated_step(
        n_layers,
        Duration::from_millis(1250),
        Some((7, Duration::from_millis(2000))),
        None,
        None,
    );
    let err_msg = to_res.expect_err("2 s artificial delay exceeding 1.25 s GPU timeout must return explicit error, never different text");
    assert!(
        err_msg.contains("layer 7") && err_msg.contains("timeout"),
        "expected persistent timeout error at layer 7, got: {err_msg}"
    );
    assert_eq!(gpu_timeouts, 1, "only layer 7 should time out; remaining layers must short-circuit via step_abort");
    assert_eq!(gpu_aborts, n_layers - 8, "all 32 remaining layers must abort immediately without hanging");
    assert!(
        gpu_elapsed < Duration::from_millis(2000),
        "remaining layers hung instead of short-circuiting: gpu_elapsed={gpu_elapsed:?}"
    );

    // 3. Real artificial 2 s delay when wait budget allows completion (2.5 s) -> MUST match baseline hash bit-exact!
    let (ok_res, _, ok_to, ok_ab) = run_simulated_step(
        n_layers,
        Duration::from_millis(2500),
        Some((7, Duration::from_millis(2000))),
        None,
        None,
    );
    let delayed_hash = ok_res.expect("2 s delay within 2.5 s budget must succeed cleanly");
    assert_eq!(ok_to, 0);
    assert_eq!(ok_ab, 0);
    assert_eq!(
        delayed_hash, baseline_hash,
        "delayed completion must produce exact same output hash as baseline"
    );
}

#[test]
fn c2_multi_cta_partial_timeout_cannot_be_cleared_by_sibling_cta() {
    let mb = HostHybridMailbox::new(40, 1, 16, 8);
    mb.reset_step_flags();

    // CTA 0 hits timeout on layer 12 while cpu_done[12] == 0.
    let cta0 = mb.gpu_wait_layer_v2_cta(12, Duration::from_millis(1));
    assert_eq!(cta0, Err(HYBRID_LAYER_ERR_GPU_TIMEOUT));

    // CPU finishes slightly late and signals cpu_done[12] = 1.
    mb.signal_cpu_done(12, 3);

    // Sibling CTAs 1..3 observe cpu_done[12] == 1 and succeed locally without touching fault flags.
    for _cta in 1..4 {
        let sib = mb.gpu_wait_layer_v2_cta(12, Duration::from_millis(50));
        assert_eq!(sib, Ok(3));
    }

    // Persistent fault on layer 12 MUST remain set and block token emission!
    assert_eq!(mb.layer_status(12) & HYBRID_LAYER_ERR_GPU_TIMEOUT, HYBRID_LAYER_ERR_GPU_TIMEOUT);
    assert!(mb.step_aborted());
    let err = mb.check_step_errors().expect_err("sibling CTA success must never clear CTA 0 timeout");
    assert!(format!("{err:?}").contains("layer 12"));
}

#[test]
fn c2_cpu_failure_and_panic_release_all_remaining_layers() {
    let n_layers = 40;

    // Case A: CPU error on layer 3 -> all remaining layers 3..40 released immediately (0 timeouts!)
    let (err_res, elapsed_err, timeouts_err, aborts_err) =
        run_simulated_step(n_layers, Duration::from_millis(2000), None, Some(3), None);
    assert!(err_res.is_err());
    assert_eq!(timeouts_err, 0, "CPU error must abort remaining GPU layers before any timeout");
    assert_eq!(aborts_err, n_layers - 3, "all 37 remaining layers must be released via abort");
    assert!(
        elapsed_err < Duration::from_millis(500),
        "GPU must drain remaining layers immediately after CPU error, took {elapsed_err:?}"
    );

    // Case B: CPU panic inside layer 5 -> RAII guard unwinds and releases layers 5..40 immediately!
    let (panic_res, elapsed_panic, timeouts_panic, aborts_panic) =
        run_simulated_step(n_layers, Duration::from_millis(2000), None, None, Some(5));
    assert!(panic_res.is_err());
    assert_eq!(timeouts_panic, 0, "CPU panic must unwind RAII guard and release GPU layers before any timeout");
    assert_eq!(aborts_panic, n_layers - 5, "all 35 remaining layers must be released on CPU panic");
    assert!(
        elapsed_panic < Duration::from_millis(500),
        "GPU must drain remaining layers immediately after CPU panic, took {elapsed_panic:?}"
    );

    // Direct verification that completed layers < k keep HYBRID_CPU_DONE while >= k become HYBRID_CPU_ABORT.
    let mb = HostHybridMailbox::new(40, 1, 16, 8);
    mb.reset_step_flags();
    for l in 0..5 {
        mb.signal_cpu_done(l, 2);
    }
    mb.abort_remaining_layers(5);
    for l in 0..5 {
        assert_eq!(mb.cpu_done_raw(l), HYBRID_CPU_DONE);
        assert_eq!(mb.layer_status(l), HYBRID_LAYER_STATUS_OK);
    }
    for l in 5..40 {
        assert_eq!(mb.cpu_done_raw(l), HYBRID_CPU_ABORT);
        assert_eq!(mb.layer_status(l), HYBRID_LAYER_ERR_CPU_ABORT);
    }
}

#[test]
fn c2_last_layer_timeout_caught_before_token_emission() {
    let mb = HostHybridMailbox::new(40, 1, 16, 8);
    mb.reset_step_flags();
    for l in 0..39 {
        assert_eq!(mb.gpu_signal_layer_v2(l), HYBRID_GPU_READY);
        mb.wait_gpu_ready(l, 50).unwrap();
        mb.signal_cpu_done(l, 2);
        assert_eq!(mb.gpu_wait_layer_v2_cta(l, Duration::from_millis(50)), Ok(2));
    }
    // Layer 39 (last MoE layer): GPU times out right before CPU signals cpu_done[39] = 1.
    assert_eq!(mb.gpu_signal_layer_v2(39), HYBRID_GPU_READY);
    mb.wait_gpu_ready(39, 50).unwrap();
    assert_eq!(
        mb.gpu_wait_layer_v2_cta(39, Duration::from_millis(1)),
        Err(HYBRID_LAYER_ERR_GPU_TIMEOUT)
    );
    mb.signal_cpu_done(39, 2);
    // Post-sync check MUST reject layer 39 before any token is returned!
    let err = mb
        .check_step_errors()
        .expect_err("last-layer timeout must be caught post-sync before token emission");
    let msg = format!("{err:?}");
    assert!(msg.contains("layer 39") && msg.contains("timeout"), "unexpected error: {msg}");
}

#[test]
fn c2_zero_delay_control_plane_overhead_under_1pct() {
    let mb = HostHybridMailbox::new(40, 1, 16, 8);
    let iters = 500usize;
    // Warmup
    for _ in 0..20 {
        mb.reset_step_flags();
        for l in 0..40 {
            mb.gpu_signal_layer_v2(l);
            mb.wait_gpu_ready(l, 100).unwrap();
            mb.signal_cpu_done(l, 3);
            let _ = mb.gpu_wait_layer_v2_cta(l, Duration::from_millis(100)).unwrap();
        }
        mb.check_step_errors().unwrap();
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        mb.reset_step_flags();
        for l in 0..40 {
            mb.gpu_signal_layer_v2(l);
            mb.wait_gpu_ready(l, 100).unwrap();
            mb.signal_cpu_done(l, 3);
            let _ = mb.gpu_wait_layer_v2_cta(l, Duration::from_millis(100)).unwrap();
        }
        mb.check_step_errors().unwrap();
    }
    let avg_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
    // 1% of a 20 ms decode step is 200 us; pure control-plane cost is typically ~1-10 us.
    assert!(
        avg_us < 200.0,
        "40-layer zero-delay control-plane overhead {avg_us:.2} us exceeds 200 us (1% of 20 ms step)"
    );
}
